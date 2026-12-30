# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""DeepSeek-V4.1-Flash DSpark Track 2 optimizations for vLLM 0.35.0 on 2x A100 80 GB PCIe (TP=2, sm_80).

Installed into ``vllm/models/deepseek_v41/nvidia/dspark_opt.py`` by ``patch_dspark_opt.py``.
All three optimizations are gated by environment variables (default OFF = zero regression risk):

Phase 2a — Adaptive DSpark Depth & Confidence Row-Masking:
  - ``VLLM_DSV41_DSPARK_ADAPTIVE_K=1``
    Selects per-batch active draft depth ``k`` from a configurable load schedule
    (``VLLM_DSV41_DSPARK_ADAPTIVE_K_SCHEDULE``, default ``7,5,5,5,5,4,4,3``: ``k=7`` solo,
    ``k=5`` at ``batch=2..5``, stepping down to ``4`` at ``batch=6..7`` and ``3`` at ``batch>=8``),
    clamped to ``speculative_config.num_speculative_tokens``. Also provides exact conversion to
    vLLM 0.35.0's native ``num_speculative_tokens_per_batch_size`` ranges so target verification
    CUDA graphs are captured per ``k``, plus optional acceptance-aware depth refinement
    (``VLLM_DSV41_DSPARK_ADAPTIVE_K_ACCEPT=1``).
  - ``VLLM_DSV41_DSPARK_CONFIDENCE_MASK=1``
    Evaluates DSpark's trained ``confidence_head`` (``sigmoid(W @ [h_i, markov_embed(d_{i-1})])``)
    and masks trailing low-survival draft tokens to ``-1`` (and publishes ``row_live`` into a
    persistent CUDA-graph-safe ``DSparkRowMaskState`` so target FITQ 2.0 MoE kernels skip expert
    weight loads on masked rows via ``topk_ids = -1``).
    Default mode ``causal_survival`` uses the strictly causal cumulative survival rule
    ``prod_{m<=i} p_m >= tau_b`` which depends ONLY on prefix ``d_{<i}`` (predictable stopping
    time), preserving the EXACT target distribution at ALL temperatures ``T >= 0`` (including
    ``T=1.0, top_p=1.0``). Optional greedy-only ``cost_ratio`` mode guards against stochastic
    drafts.

Phase 2b — Keyed INT8 Shortlist DSpark Rollout (``DRAFT_1AG`` generalized for TP=2):
  - ``VLLM_DSV41_DSPARK_INT8_SHORTLIST=1``
    Replaces full-vocab draft AllGather (129.3 KiB/row/rank) + ``k`` full-vocab BF16 Markov
    GEMMs (66 MiB x k HBM reads) with:
      1. Per-rank local top-K selection (``K=128`` per rank at TP=2 -> 1.0 KiB/row/rank,
         126x PCIe reduction).
      2. Single AllGather of ``2 x 128 = 256`` candidate ``(logit, token_id)`` pairs.
      3. Symmetric per-row INT8 ``W1``/``W2`` ``__dp4a`` Markov rollout + keyed FP64
         Gumbel-Max sampling (``T >= 0``, ``top_k``, ``top_p``, ``min_p``) + fused confidence
         head in a single CUDA-graph-safe launch (``csrc_v2/dsv41_dspark_shortlist_tp2.cu``).
    VRAM overhead: ~48.1 MiB/GPU weights (~51.9 MiB w/ scratch) in sharded-W2 mode, or
    ~64.1 MiB/GPU weights (~68.0 MiB w/ scratch) in replicated-W2 mode.
    Exactness: draft proposals alter ONLY acceptance rate, NEVER target output distribution
    (in greedy-draft mode, one-hot target rejection sampling is exact for any proposal; in
    probabilistic-draft mode, exact shortlist logits with ``-inf`` outside the 256 live
    candidates are scattered into ``spec.draft_logits`` so ``q(x)`` matches identically).

This module also contains pure-NumPy reference implementations of all algorithms so CPU-only
conformance tests run without requiring CUDA or PyTorch.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - pure-CPU environments without torch
    torch = None  # type: ignore[assignment]

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - standalone CPU import
    logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Env Var Names
# ---------------------------------------------------------------------------

ENV_ADAPTIVE_K = "VLLM_DSV41_DSPARK_ADAPTIVE_K"
ENV_ADAPTIVE_K_SCHEDULE = "VLLM_DSV41_DSPARK_ADAPTIVE_K_SCHEDULE"
ENV_ADAPTIVE_K_ACCEPT = "VLLM_DSV41_DSPARK_ADAPTIVE_K_ACCEPT"
ENV_CONFIDENCE_MASK = "VLLM_DSV41_DSPARK_CONFIDENCE_MASK"
ENV_CONFIDENCE_TAU = "VLLM_DSV41_DSPARK_CONFIDENCE_TAU"
ENV_CONFIDENCE_MIN_KEEP = "VLLM_DSV41_DSPARK_CONFIDENCE_MIN_KEEP"
ENV_CONFIDENCE_MODE = "VLLM_DSV41_DSPARK_CONFIDENCE_MODE"
ENV_INT8_SHORTLIST = "VLLM_DSV41_DSPARK_INT8_SHORTLIST"
ENV_SHORTLIST_K = "VLLM_DSV41_DSPARK_SHORTLIST_K"
ENV_SHORTLIST_W2_MODE = "VLLM_DSV41_DSPARK_SHORTLIST_W2_MODE"
ENV_SHORTLIST_EXT = "VLLM_DSV41_DSPARK_SHORTLIST_EXT"
ENV_CAUSAL_PREFIX = "VLLM_DSPARK_CAUSAL_PREFIX"

# Default load schedule: k=7 solo (batch=1), k=5 concurrent (batch=2..5),
# stepping down to k=4 (batch=6..7) and k=3 (batch>=8), matching max budget k=7.
DEFAULT_BY_LOAD: tuple[int, ...] = (7, 5, 5, 5, 5, 4, 4, 3)

# Default causal survival thresholds per batch size 1..8 (tightening under load
# because every masked row on one request delays all b requests in the batch).
DEFAULT_CONFIDENCE_TAU: tuple[float, ...] = (
    0.16,
    0.20,
    0.22,
    0.25,
    0.28,
    0.30,
    0.33,
    0.35,
)

# Relative verify step costs for k = 0..7 on 2x A100 80GB PCIe (normalized to k=0 = 1.0),
# extrapolated from our SWEEP_RESULTS.md measurements (k=5: 17.4 ms, k=6: 18.1 ms).
DEFAULT_A100_RELATIVE_COSTS: tuple[float, ...] = (
    1.000,
    1.050,
    1.095,
    1.138,
    1.180,
    1.220,
    1.270,
    1.320,
)

DSPARK_TRAINED_BLOCK_SIZE = 5
DSPARK_MARKOV_RANK = 256
SHORTLIST_PACKET_WORDS = DSPARK_MARKOV_RANK // 4 + 3  # 67 float32 words / candidate
PROB_EPS = 1e-6


def _parse_bool_env(name: str, env: Mapping[str, str] | None = None) -> bool:
    src = os.environ if env is None else env
    raw = src.get(name, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _parse_int_list(raw: str, *, name: str, min_val: int = 1) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must be a non-empty comma-separated list of integers")
    out: list[int] = []
    for p in parts:
        try:
            val = int(p)
        except ValueError as exc:
            raise ValueError(f"{name}: invalid integer {p!r}") from exc
        if val < min_val:
            raise ValueError(f"{name}: value {val} < minimum {min_val}")
        out.append(val)
    return tuple(out)


def _parse_float_list(raw: str, *, name: str) -> tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must be a non-empty comma-separated list of floats")
    out: list[float] = []
    for p in parts:
        try:
            val = float(p)
        except ValueError as exc:
            raise ValueError(f"{name}: invalid float {p!r}") from exc
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(f"{name}: threshold {val} must be in (0, 1]")
        out.append(val)
    return tuple(out)


def any_opt_enabled(env: Mapping[str, str] | None = None) -> bool:
    return (
        _parse_bool_env(ENV_ADAPTIVE_K, env)
        or _parse_bool_env(ENV_CONFIDENCE_MASK, env)
        or _parse_bool_env(ENV_INT8_SHORTLIST, env)
    )


# ---------------------------------------------------------------------------
# Phase 2a: Adaptive DSpark Depth (AdaptiveKSchedule + Acceptance Tracker)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdaptiveKSchedule:
    """Host-side load-adaptive DSpark depth schedule.

    ``by_load[b - 1]`` is the target draft depth ``k`` for ``b`` active requests;
    the last entry covers all larger batch sizes. All values are clamped to
    ``[1, max_spec_tokens]`` (where ``max_spec_tokens`` is ``num_speculative_tokens``).
    """

    by_load: tuple[int, ...] = DEFAULT_BY_LOAD
    max_spec_tokens: int = 7

    def __post_init__(self) -> None:
        if self.max_spec_tokens <= 0:
            raise ValueError(f"max_spec_tokens must be > 0, got {self.max_spec_tokens}")
        if not self.by_load:
            raise ValueError("by_load must be non-empty")
        for k in self.by_load:
            if k < 0:
                raise ValueError(f"by_load entries must be >= 0, got {k}")

    def select_k(self, batch_size: int) -> int:
        """Select active draft depth ``k`` for ``batch_size`` (>= 1)."""
        idx = min(max(int(batch_size), 1), len(self.by_load)) - 1
        return min(self.by_load[idx], self.max_spec_tokens)

    def effective_by_load(self, max_batch_size: int | None = None) -> tuple[int, ...]:
        n = len(self.by_load) if max_batch_size is None else max(1, int(max_batch_size))
        return tuple(self.select_k(b) for b in range(1, n + 1))

    @property
    def allowed_ks(self) -> tuple[int, ...]:
        return tuple(sorted({min(k, self.max_spec_tokens) for k in self.by_load if k > 0}))

    def to_vllm_dynamic_sd_ranges(self, max_num_seqs: int = 8) -> list[tuple[int, int, int]]:
        """Convert ``by_load`` to vLLM 0.35.0 ``num_speculative_tokens_per_batch_size``
        inclusive ``(range_start, range_end, k)`` tuples.

        Example for default ``(7, 5, 5, 5, 5, 4, 4, 3)`` with ``max_num_seqs=8``:
            ``[(1, 1, 7), (2, 5, 5), (6, 7, 4), (8, 8, 3)]``
        """
        if max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be > 0, got {max_num_seqs}")
        ranges: list[tuple[int, int, int]] = []
        start = 1
        cur_k = self.select_k(1)
        for b in range(2, max_num_seqs + 1):
            k = self.select_k(b)
            if k != cur_k:
                ranges.append((start, b - 1, cur_k))
                start = b
                cur_k = k
        ranges.append((start, max_num_seqs, cur_k))
        return ranges

    def decode_cudagraph_query_lens(
        self, max_num_seqs: int, num_bonus_tokens: int = 1
    ) -> dict[int, int]:
        """Exact ``{query_len: max_reqs}`` dict matching vLLM 0.35.0's
        ``VllmConfig.get_decode_cudagraph_query_lens`` for this schedule."""
        out: dict[int, int] = {}
        for b in range(1, max_num_seqs + 1):
            k = self.select_k(b)
            out[k + num_bonus_tokens] = b
        return out


@dataclass
class AdaptiveKAcceptanceTracker:
    """Optional acceptance-aware depth refinement within the load cap.

    Ported cleanly from ``Morrowmake/vllm-cmp170hx`` ``adaptive_k.py``:
    tracks per-request decayed accepted/rejected counts, ignores padded ``[-1]``
    steps (``mark_padded``), and selects ``k <= k_load`` maximizing
    ``sum_r E[tokens | p_r, k] / cost[k]`` with hysteresis.
    """

    schedule: AdaptiveKSchedule
    relative_costs: tuple[float, ...] = DEFAULT_A100_RELATIVE_COSTS
    prior: float = 0.75
    decay: float = 0.90
    strength: float = 2.0
    hysteresis: float = 0.03
    _pending_padded: dict[str, int] = field(default_factory=dict)
    _acc_s: dict[str, float] = field(default_factory=dict)
    _acc_f: dict[str, float] = field(default_factory=dict)
    _last_k: dict[str, int] = field(default_factory=dict)

    def mark_padded(self, req_id: str) -> None:
        self._pending_padded[req_id] = self._pending_padded.get(req_id, 0) + 1

    def observe(self, req_id: str, num_draft_tokens: int, num_accepted: int) -> None:
        if num_draft_tokens <= 0:
            return
        pending = self._pending_padded.get(req_id, 0)
        if pending > 0:
            if pending == 1:
                del self._pending_padded[req_id]
            else:
                self._pending_padded[req_id] = pending - 1
            return
        accepted = float(min(max(num_accepted, 0), num_draft_tokens))
        rejected = 1.0 if accepted < num_draft_tokens else 0.0
        self._acc_s[req_id] = self.decay * self._acc_s.get(req_id, 0.0) + accepted
        self._acc_f[req_id] = self.decay * self._acc_f.get(req_id, 0.0) + rejected

    def forget(self, req_id: str) -> None:
        self._pending_padded.pop(req_id, None)
        self._acc_s.pop(req_id, None)
        self._acc_f.pop(req_id, None)
        self._last_k.pop(req_id, None)

    def accept_rate(self, req_id: str) -> float:
        s = self._acc_s.get(req_id, 0.0)
        f = self._acc_f.get(req_id, 0.0)
        return (s + self.strength * self.prior) / (s + f + self.strength)

    @staticmethod
    def expected_tokens(p: float, k: int) -> float:
        p = min(max(p, 0.0), 0.999)
        return (1.0 - (p ** (k + 1))) / (1.0 - p)

    def select_k(self, req_ids: Sequence[str], *, min_k: int = 1) -> int:
        batch_size = max(len(req_ids), 1)
        cap = self.schedule.select_k(batch_size)
        if not req_ids or cap <= min_k:
            return cap
        lo_k = max(min_k, 1)
        rates = [self.accept_rate(r) for r in req_ids]
        scores: dict[int, float] = {}
        for k in range(lo_k, cap + 1):
            cost = self.relative_costs[min(k, len(self.relative_costs) - 1)]
            scores[k] = sum(self.expected_tokens(p, k) for p in rates) / cost
        best = max(scores, key=lambda k: (scores[k], -k))
        lasts = {self._last_k.get(r) for r in req_ids}
        last = lasts.pop() if len(lasts) == 1 else None
        if (
            last is not None
            and last in scores
            and last != best
            and scores[best] <= scores[last] * (1.0 + self.hysteresis)
        ):
            best = last
        for r in req_ids:
            self._last_k[r] = best
        return best


def check_k7_vllm035_safety(
    hf_config: Any,
    num_speculative_tokens: int,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Audit vLLM 0.35.0 DSpark configuration when serving with ``num_speculative_tokens > 5``.

    Returns a list of advisory warning strings (empty when everything is optimal).
    vLLM 0.35.0's ``DSparkDeepseekV4Model`` uses 3 parallel non-causal decoder layers plus
    position-independent ``markov_head`` (rank 256) and ``confidence_head``, and
    ``get_dspark_swa_index_width(128, k) == 192`` for all ``k <= 64``, so ``k=7`` is
    structurally supported without architecture changes. However, because DeepSeek-V4.1-Flash
    was trained at ``dspark_block_size=5``, running ``k=7`` without ``VLLM_DSPARK_CAUSAL_PREFIX=5``
    allows queries 0..4 to attend to mask tokens 5..6, slightly perturbing early-position acceptance.
    """
    warnings_out: list[str] = []
    trained_block = int(
        getattr(hf_config, "dspark_block_size", None)
        or getattr(hf_config, "block_size", None)
        or DSPARK_TRAINED_BLOCK_SIZE
    )
    markov_rank = int(getattr(hf_config, "dspark_markov_rank", DSPARK_MARKOV_RANK))
    if markov_rank != DSPARK_MARKOV_RANK:
        warnings_out.append(
            f"DSpark markov_rank={markov_rank} != {DSPARK_MARKOV_RANK}: "
            "INT8 shortlist CUDA kernels require rank=256 and will fall back."
        )
    if num_speculative_tokens > trained_block:
        src = os.environ if env is None else env
        raw_prefix = src.get(ENV_CAUSAL_PREFIX, "").strip()
        try:
            causal_prefix = int(raw_prefix) if raw_prefix else 0
        except ValueError:
            causal_prefix = 0
        if causal_prefix != trained_block:
            warnings_out.append(
                f"DSpark num_speculative_tokens={num_speculative_tokens} exceeds trained "
                f"block size ({trained_block}) while {ENV_CAUSAL_PREFIX}={raw_prefix or 'unset'}. "
                f"Set {ENV_CAUSAL_PREFIX}={trained_block} (via patch_dspark_causal_prefix.py) "
                f"to keep positions 1..{trained_block} exact."
            )
    return warnings_out


# ---------------------------------------------------------------------------
# Phase 2a: Confidence Row-Masking (Pure-NumPy Reference + PyTorch GPU State)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceMaskPolicy:
    """Confidence-threshold masking policy for trailing DSpark draft tokens.

    Modes:
      - ``"causal_survival"`` (default):
          Keeps position ``i`` (0-based) iff ``i < min_keep`` or
          ``prod_{m=0..i} p_m >= tau(batch_size)``, where ``p_m = sigmoid(bias_m + w_m * logit(c_m))``
          (identity ``p_m = c_m`` when ``weights is None``).
          Because ``c_m = sigmoid(confidence_head(h_m, markov_embed(d_{m-1})))`` depends ONLY
          on the preceding prefix ``d_{<m}`` (never on ``d_m``), the keep indicator is strictly
          causal (F_{m-1}-measurable) and preserves the EXACT target distribution at ALL
          temperatures ``T >= 0`` (including ``T=1.0, top_p=1.0``).
      - ``"cost_ratio"`` (greedy drafts ONLY):
          Computes ``live_len = argmax_{k=0..K} (1 + sum_{i=1..k} S_i) / cost_r(k)`` with
          ``cost_r(k) = T_b(K) - (T_b(K) - T_b(k)) / b`` (mirrors ``vllm-cmp170hx``
          ``dspark_row_mask_kernel.py``). Refused under stochastic drafts because looking ahead
          at ``p_{k+1}`` depends on sampled ``d_k``.
    """

    tau_by_batch: tuple[float, ...] = DEFAULT_CONFIDENCE_TAU
    min_keep: int = 0
    mode: str = "causal_survival"
    # Optional per-position calibration weights: shape [max_depth, 2] -> (bias, w_logit_conf)
    calibration_weights: tuple[tuple[float, float], ...] | None = None
    # Relative verify step costs for cost_ratio mode: T(k) for k = 0..max_depth
    relative_costs: tuple[float, ...] = DEFAULT_A100_RELATIVE_COSTS

    def __post_init__(self) -> None:
        if self.mode not in ("causal_survival", "cost_ratio"):
            raise ValueError(
                f"Invalid confidence mask mode {self.mode!r}; "
                "expected 'causal_survival' or 'cost_ratio'"
            )
        if self.min_keep < 0:
            raise ValueError(f"min_keep must be >= 0, got {self.min_keep}")
        if not self.tau_by_batch:
            raise ValueError("tau_by_batch must be non-empty")
        for t in self.tau_by_batch:
            if not (0.0 < t <= 1.0):
                raise ValueError(f"tau values must be in (0, 1], got {t}")

    def tau_for_batch(self, batch_size: int) -> float:
        idx = min(max(int(batch_size), 1), len(self.tau_by_batch)) - 1
        return self.tau_by_batch[idx]

    def validate_sampling_compatibility(self, draft_sample_method: str) -> None:
        if self.mode == "cost_ratio" and draft_sample_method != "greedy":
            raise ValueError(
                "VLLM_DSV41_DSPARK_CONFIDENCE_MODE='cost_ratio' requires "
                f"draft_sample_method='greedy' (got {draft_sample_method!r}): "
                "lookahead cost maximization depends on sampled drafts and biases "
                "probabilistic verification. Use mode='causal_survival' for T > 0."
            )


def _log_odds_np(q: np.ndarray) -> np.ndarray:
    qc = np.clip(q.astype(np.float64, copy=False), PROB_EPS, 1.0 - PROB_EPS)
    return np.log(qc) - np.log(1.0 - qc)


def _calibrate_probs_np(conf: np.ndarray, policy: ConfidenceMaskPolicy) -> np.ndarray:
    c = np.clip(np.asarray(conf, dtype=np.float64), 0.0, 1.0)
    if policy.calibration_weights is None:
        return c
    depth = c.shape[-1]
    out = np.empty_like(c, dtype=np.float64)
    for i in range(depth):
        w_idx = min(i, len(policy.calibration_weights) - 1)
        b0, w1 = policy.calibration_weights[w_idx]
        z = b0 + w1 * _log_odds_np(c[..., i])
        out[..., i] = 1.0 / (1.0 + np.exp(-z))
    return out


def compute_confidence_mask_np(
    confidences: np.ndarray,
    policy: ConfidenceMaskPolicy,
    *,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-request ``live_len``, per-draft ``keep_mask``, and target ``row_live``.

    Args:
        confidences: ``[B, K]`` float array in ``[0, 1]`` of per-position draft confidences.
        policy: :class:`ConfidenceMaskPolicy`.
        batch_size: Optional effective batch size ``b`` (defaults to ``B``).

    Returns:
        live_len:  ``[B]`` int32 in ``[0, K]``.
        keep_mask: ``[B, K]`` bool (contiguous prefix of length ``live_len[r]``).
        row_live:  ``[B * (K + 1)]`` int8 where row ``r*(K+1) + j`` is 1 iff ``j <= live_len[r]``.
                   Row ``j = 0`` (target anchor/bonus row) is ALWAYS 1.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    if conf.ndim != 2:
        raise ValueError(f"confidences must be 2D [B, K], got shape {conf.shape}")
    B, K = conf.shape
    b = B if batch_size is None else max(int(batch_size), 1)
    probs = _calibrate_probs_np(conf, policy)
    survival = np.cumprod(probs, axis=1)  # [B, K]

    if policy.mode == "causal_survival":
        tau = policy.tau_for_batch(b)
        pos = np.arange(K)[None, :]
        raw_keep = (pos < policy.min_keep) | (survival >= tau)
        # Enforce strict contiguous prefix (monotonicity guaranteed for p in [0,1],
        # explicit cummin guards min_keep transitions and numerical edge cases).
        keep_mask = np.minimum.accumulate(raw_keep.astype(np.int8), axis=1).astype(np.bool_)
        live_len = keep_mask.sum(axis=1, dtype=np.int32)
    else:
        # Greedy-only cost-ratio rule: argmax_{k=0..K} E(k) / cost_r(k) (ties -> larger k).
        costs = policy.relative_costs
        if K >= len(costs):
            raise ValueError(
                f"cost_ratio mode requires relative_costs for k=0..{K}, got len={len(costs)}"
            )
        t_full = float(costs[K])
        live_len = np.zeros(B, dtype=np.int32)
        for r in range(B):
            best_k = min(policy.min_keep, K)
            t_k0 = t_full - (t_full - float(costs[best_k])) / float(b)
            e_k0 = 1.0 + float(survival[r, :best_k].sum()) if best_k > 0 else 1.0
            best_score = e_k0 / t_k0
            for k in range(best_k + 1, K + 1):
                e_k = 1.0 + float(survival[r, :k].sum())
                cost_r = t_full - (t_full - float(costs[k])) / float(b)
                score = e_k / cost_r
                if score >= best_score:
                    best_score = score
                    best_k = k
            live_len[r] = best_k
        keep_mask = np.arange(K)[None, :] < live_len[:, None]

    j = np.arange(K + 1, dtype=np.int32)[None, :]
    row_live = (j <= live_len[:, None]).astype(np.int8).reshape(-1)
    return live_len, keep_mask, row_live


def apply_draft_mask_np(draft_tokens: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """Mask trailing draft tokens to ``-1`` (vLLM 0.35.0 RejectionSampler stop sentinel)."""
    tokens = np.asarray(draft_tokens, dtype=np.int64)
    return np.where(keep_mask, tokens, -1)


def apply_row_mask_to_topk_ids_np(topk_ids: np.ndarray, row_live: np.ndarray) -> np.ndarray:
    """Set ``topk_ids[row, :] = -1`` on masked rows so FITQ 2.0 MoE skips routed experts."""
    ids = np.asarray(topk_ids, dtype=np.int32).copy()
    mask = np.asarray(row_live[: ids.shape[0]], dtype=np.int8) == 0
    ids[mask] = -1
    return ids


class DSparkRowMaskState:
    """Persistent CUDA-graph-safe row-mask state shared between draft and target steps.

    Fixed-address device tensors allow FULL CUDA graphs to read ``row_live`` in place
    without reallocating or host-synchronizing. On target MoE routing, calling
    ``mask_topk_ids_inplace(topk_ids)`` sets ``topk_ids[row_live == 0] = -1``, which
    ``csrc_v2/fitq2_fast.cu`` natively skips without loading routed expert weights.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_num_tokens: int,
        max_draft: int,
        device: Any,
        policy: ConfidenceMaskPolicy,
    ) -> None:
        assert torch is not None
        self.max_num_reqs = int(max_num_reqs)
        self.max_num_tokens = int(max_num_tokens)
        self.max_draft = int(max_draft)
        self.device = torch.device(device)
        self.policy = policy
        self.conf_by_slot = torch.ones(
            self.max_num_reqs, self.max_draft, dtype=torch.float32, device=self.device
        )
        self.live_len_by_slot = torch.full(
            (self.max_num_reqs,), self.max_draft, dtype=torch.int32, device=self.device
        )
        self.live_len = torch.full(
            (self.max_num_reqs,), self.max_draft, dtype=torch.int32, device=self.device
        )
        self.row_live = torch.ones(self.max_num_tokens, dtype=torch.int8, device=self.device)
        self.active = False

    def publish_from_draft(
        self,
        confidences: Any,
        live_len: Any,
        sample_idx_mapping: Any,
        num_reqs: int,
        stride_depth: int,
    ) -> None:
        """Publish per-request draft confidences and live_len keyed by request-state slot.

        100% branchless tensor ops (CUDA-graph capturable, zero host sync).
        """
        assert torch is not None
        if num_reqs <= 0:
            return
        slots = sample_idx_mapping[: num_reqs * stride_depth : stride_depth]
        valid = (slots >= 0) & (slots < self.max_num_reqs)
        safe_slots = torch.where(valid, slots, torch.zeros_like(slots))
        # Preserve existing slot content for padding rows (valid == False).
        cur_conf = self.conf_by_slot.index_select(0, safe_slots)
        width = min(confidences.shape[1], self.max_draft)
        padded_conf = cur_conf.clone()
        padded_conf[:, :width] = torch.where(
            valid.unsqueeze(-1), confidences[:num_reqs, :width].float(), cur_conf[:, :width]
        )
        if width < self.max_draft:
            padded_conf[:, width:] = torch.where(
                valid.unsqueeze(-1),
                torch.zeros_like(cur_conf[:, width:]),
                cur_conf[:, width:],
            )
        self.conf_by_slot.index_copy_(0, safe_slots, padded_conf)

        cur_len = self.live_len_by_slot.index_select(0, safe_slots)
        new_len = torch.where(valid, live_len[:num_reqs].to(torch.int32), cur_len)
        self.live_len_by_slot.index_copy_(0, safe_slots, new_len)

    def begin_target_verify_step(
        self,
        idx_mapping: Any,
        num_reqs: int,
        num_drafts: int,
    ) -> None:
        """Materialize token-order ``row_live`` for a uniform decode verify step."""
        assert torch is not None
        if num_reqs <= 0 or num_drafts <= 0:
            self.reset_live()
            return
        slots = idx_mapping[:num_reqs].long().clamp(min=0, max=self.max_num_reqs - 1)
        lens = self.live_len_by_slot.index_select(0, slots).clamp(min=0, max=num_drafts)
        self.live_len[:num_reqs].copy_(lens)
        rows_per_req = num_drafts + 1
        end = min(num_reqs * rows_per_req, self.max_num_tokens)
        j = torch.arange(rows_per_req, device=self.device, dtype=torch.int32)
        mask = (j.unsqueeze(0) <= lens.unsqueeze(1)).to(torch.int8).reshape(-1)
        self.row_live[:end].copy_(mask[:end])
        span = min(self.max_num_reqs * (self.max_draft + 1), self.max_num_tokens)
        if end < span:
            self.row_live[end:span].fill_(1)
        self.active = True

    def mask_topk_ids_inplace(self, topk_ids: Any) -> Any:
        """Zero out routed MoE dispatch for masked verify rows by writing ``-1``."""
        assert torch is not None
        if not self.active:
            return topk_ids
        n = min(topk_ids.shape[0], self.row_live.shape[0])
        dead = self.row_live[:n].eq(0).unsqueeze(-1)
        topk_ids[:n].masked_fill_(dead, -1)
        return topk_ids

    def reset_live(self) -> None:
        if self.active:
            self.row_live.fill_(1)
            self.live_len.fill_(self.max_draft)
            self.active = False


_GLOBAL_ROW_MASK_STATE: DSparkRowMaskState | None = None


def get_row_mask_state() -> DSparkRowMaskState | None:
    return _GLOBAL_ROW_MASK_STATE


def set_row_mask_state(state: DSparkRowMaskState | None) -> None:
    global _GLOBAL_ROW_MASK_STATE
    _GLOBAL_ROW_MASK_STATE = state


# ---------------------------------------------------------------------------
# Phase 2b: Keyed INT8 Shortlist DSpark Rollout (Pure-NumPy Reference + Math)
# ---------------------------------------------------------------------------


def f32_to_bf16_round_np(x: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 (returned as FP32 with low 16 bits zero)."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32).astype(np.uint32, copy=True)
    nan_mask = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    # RNE rounding bias: 0x7FFF + LSB of kept mantissa bit
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = (u + bias) & np.uint32(0xFFFF0000)
    rounded = np.where(nan_mask, np.uint32(0x7FC00000), rounded)
    return rounded.view(np.float32)


def quantize_rows_int8_np(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy mirror of ``dsv41_dspark_quant_tp2`` / ``ds_quant_pair``.

    Args:
        weights: ``[rows, R]`` float32 (or BF16-rounded) array.

    Returns:
        q:      ``[rows, R]`` int8 symmetric quantized weights in ``[-127, 127]``.
        scales: ``[rows]`` float32 per-row scales (``max(|x|)/127.0``; ``0.0`` for zero rows;
                ``NaN`` if any entry in the row is non-finite).
    """
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"weights must be 2D [rows, R], got {w.shape}")
    nonfinite = ~np.isfinite(w)
    bad_rows = nonfinite.any(axis=1)
    safe_w = np.where(nonfinite, np.float32(0.0), w)
    peak = np.max(np.abs(safe_w), axis=1).astype(np.float32)
    scales = (peak / np.float32(127.0)).astype(np.float32)
    scales = np.where(bad_rows, np.float32(np.nan), scales)

    q = np.zeros(w.shape, dtype=np.int8)
    pos = (~bad_rows) & (scales > np.float32(0.0))
    if np.any(pos):
        scaled = safe_w[pos] / scales[pos, None]
        # numpy.rint matches CUDA __float2int_rn (round-to-nearest-even)
        q_pos = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
        q[pos] = q_pos
    return q, scales


def vs_mix64_scalar(x: int) -> int:
    """Exact SplitMix64 bijective finalizer matching CUDA ``vs_mix64``."""
    m = 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
    return (x ^ (x >> 31)) & m


def vs_uniform_scalar(seed: int, pos: int, token: int) -> float:
    """Exact keyed U(0, 1) in ``[2^-54, 1 - 2^-54]`` matching CUDA ``vs_uniform``."""
    m = 0xFFFFFFFFFFFFFFFF
    s1 = vs_mix64_scalar((seed + 0x9E3779B97F4A7C15) & m)
    s2 = vs_mix64_scalar(s1 ^ ((pos * 0xD1B54A32D192ED03) & m))
    u_bits = vs_mix64_scalar(s2 ^ (token & m)) >> 11
    return float(u_bits) * (2.0**-53) + (2.0**-54)


def shortlist_select_topk_np(
    local_logits: np.ndarray,
    k: int,
    vocab_lo: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-rank top-K selection: descending logit, ascending global token ID.

    Mirrors ``dsv41_dspark_select_tp2``. NaNs sort below ``-inf``; ``-0.0`` equals ``+0.0``.
    """
    lg = np.asarray(local_logits, dtype=np.float32)
    if lg.ndim != 2:
        raise ValueError(f"local_logits must be 2D [rows, local_vocab], got {lg.shape}")
    rows, local_v = lg.shape
    eff_k = min(k, local_v)
    out_vals = np.full((rows, k), -np.inf, dtype=np.float32)
    out_ids = np.full((rows, k), -1, dtype=np.int32)
    cols = np.arange(local_v, dtype=np.int32)
    for r in range(rows):
        row = lg[r]
        # Canonicalize -0.0 -> +0.0 and NaN -> -inf sentinel for ordering
        clean = np.where(row == 0.0, np.float32(0.0), row)
        is_nan = np.isnan(clean)
        # Lexicographic sort: primary (-clean) ascending (so clean descending),
        # secondary cols ascending, with NaN always last.
        sort_val = np.where(is_nan, np.float32(np.inf), -clean)
        order = np.lexsort((cols, is_nan.astype(np.int8), sort_val))
        top = order[:eff_k]
        out_vals[r, :eff_k] = row[top]
        out_ids[r, :eff_k] = vocab_lo + top
    return out_vals, out_ids


def shortlist_sample_step_np(
    scores: np.ndarray,
    ids: np.ndarray,
    *,
    temperature: float,
    seed: int = 0,
    pos: int = 0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact single-step shortlist selection (greedy or keyed FP64 Gumbel-Max).

    Mirrors ``ds_sample_shortlist`` in ``csrc_v2/dsv41_dspark_shortlist_tp2.cu``.

    Returns:
        chosen_id:         selected global token ID
        chosen_mass:       exact normalized proposal probability ``q(chosen_id)``
        sorted_ids:        ``[N]`` int32 candidate IDs in descending score, ascending ID order
        sorted_probs:      ``[N]`` float64 normalized proposal distribution (sums to 1.0)
        sorted_live_score: ``[N]`` float32 candidate score if in live nucleus else ``-inf``
    """
    sc = np.asarray(scores, dtype=np.float32)
    cand_ids = np.asarray(ids, dtype=np.int32)
    n = sc.shape[0]
    clean = np.where(sc == 0.0, np.float32(0.0), sc)
    is_nan = np.isnan(clean)
    sort_val = np.where(is_nan, np.float32(np.inf), -clean)
    order = np.lexsort((cand_ids, is_nan.astype(np.int8), sort_val))

    s_ids = cand_ids[order]
    s_sc = sc[order]
    if temperature <= 0.0:
        probs = np.zeros(n, dtype=np.float64)
        probs[0] = 1.0
        return int(s_ids[0]), 1.0, s_ids, probs, s_sc.copy()

    temp = max(float(temperature), 1e-6)
    top_val = float(s_sc[0])
    z = (s_sc.astype(np.float64) - top_val) / temp
    idx = np.arange(n)
    in_k = np.ones(n, dtype=np.bool_) if top_k <= 0 else (idx < top_k)
    weights = np.where(in_k & np.isfinite(s_sc), np.exp(z), 0.0)
    cdf = np.cumsum(weights)
    total = float(cdf[-1])
    nucleus = 0.0 < top_p < 1.0
    prev_cdf = np.concatenate(([0.0], cdf[:-1]))
    live = (
        in_k
        & ((not nucleus) | (idx == 0) | (prev_cdf < top_p * total))
        & (weights >= min_p)
        & (weights > 0.0)
    )
    keep = int(np.count_nonzero(live))
    denom = float(cdf[keep - 1]) if keep > 0 else 1.0
    probs = np.where(live, weights / denom, 0.0)
    live_scores = np.where(live, s_sc, np.float32(-np.inf))

    best_noisy = -math.inf
    best_idx = 0
    for i in range(n):
        if not live[i]:
            continue
        u = vs_uniform_scalar(seed, pos, int(s_ids[i]))
        noisy = float(z[i]) - math.log(-math.log(u))
        if noisy > best_noisy:
            best_noisy = noisy
            best_idx = i
    return int(s_ids[best_idx]), float(probs[best_idx]), s_ids, probs, live_scores


def shortlist_rollout_tp2_np(
    base_logits_full: np.ndarray,
    anchor_ids: np.ndarray,
    w1_bf16: np.ndarray,
    w2_bf16: np.ndarray,
    *,
    tp_size: int = 2,
    k_per_rank: int = 128,
    depth: int | None = None,
    temperatures: np.ndarray | None = None,
    seeds: np.ndarray | None = None,
    pos0: np.ndarray | None = None,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    head_hidden: np.ndarray | None = None,
    conf_weight: np.ndarray | None = None,
    conf_policy: ConfidenceMaskPolicy | None = None,
) -> dict[str, np.ndarray]:
    """End-to-end pure-NumPy reference of TP=2 INT8 shortlist rollout (DRAFT_1AG).

    Simulates rank sharding across ``tp_size`` ranks, per-rank top-``k_per_rank`` selection,
    single AllGather of ``tp_size * k_per_rank`` candidates, symmetric INT8 ``W1``/``W2``
    Markov scoring, greedy or keyed Gumbel-Max sampling across ``T >= 0``, optional fused
    ``confidence_head`` evaluation, and optional causal confidence masking.
    """
    logits = np.asarray(base_logits_full, dtype=np.float32)
    if logits.ndim != 3:
        raise ValueError(f"base_logits_full must be [B, K_max, V], got {logits.shape}")
    B, stride_depth, V = logits.shape
    active_depth = stride_depth if depth is None else min(int(depth), stride_depth)
    if V % tp_size != 0:
        raise ValueError(f"vocab_size={V} not divisible by tp_size={tp_size}")
    local_v = V // tp_size

    w1_r = f32_to_bf16_round_np(w1_bf16)
    w2_r = f32_to_bf16_round_np(w2_bf16)
    w1_q, w1_s = quantize_rows_int8_np(w1_r)
    w2_q, w2_s = quantize_rows_int8_np(w2_r)

    # Step 1+2: Per-rank top-k selection + single AllGather -> [B, active_depth, tp_size * k_per_rank]
    flat_logits = logits[:, :active_depth, :].reshape(B * active_depth, V)
    gathered_vals_list: list[np.ndarray] = []
    gathered_ids_list: list[np.ndarray] = []
    for r in range(tp_size):
        lo = r * local_v
        hi = lo + local_v
        vals_r, ids_r = shortlist_select_topk_np(flat_logits[:, lo:hi], k_per_rank, lo)
        gathered_vals_list.append(vals_r)
        gathered_ids_list.append(ids_r)
    gathered_vals = np.concatenate(gathered_vals_list, axis=1).reshape(
        B, active_depth, tp_size * k_per_rank
    )
    gathered_ids = np.concatenate(gathered_ids_list, axis=1).reshape(
        B, active_depth, tp_size * k_per_rank
    )

    # Step 3: Sequential INT8 Markov rollout per request
    out_tokens = np.full((B, stride_depth), -1, dtype=np.int64)
    out_conf = np.zeros((B, stride_depth), dtype=np.float32)
    out_mass = np.ones((B, stride_depth), dtype=np.float64)
    out_live_len = np.full((B,), active_depth, dtype=np.int32)
    total_cands = tp_size * k_per_rank
    out_sorted_ids = np.zeros((B, active_depth, total_cands), dtype=np.int32)
    out_sorted_probs = np.zeros((B, active_depth, total_cands), dtype=np.float64)
    out_sorted_scores = np.full((B, active_depth, total_cands), -np.inf, dtype=np.float32)

    anchors = np.asarray(anchor_ids, dtype=np.int64)
    temps = (
        np.zeros(B, dtype=np.float32)
        if temperatures is None
        else np.asarray(temperatures, dtype=np.float32)
    )
    seed_arr = np.zeros(B, dtype=np.int64) if seeds is None else np.asarray(seeds, dtype=np.int64)
    pos_arr = np.zeros(B, dtype=np.int64) if pos0 is None else np.asarray(pos0, dtype=np.int64)

    for b in range(B):
        prev = int(anchors[b])
        temp = float(temps[b])
        seed = int(seed_arr[b])
        p0 = int(pos_arr[b])
        for step in range(active_depth):
            c_ids = gathered_ids[b, step]
            c_base = gathered_vals[b, step]
            # Exact int32 inner product matching SM80 __dp4a
            dots = (
                w2_q[c_ids].astype(np.int32) @ w1_q[prev].astype(np.int32)
            ).astype(np.float32)
            scale_prod = np.float32(w1_s[prev]) * w2_s[c_ids]
            scores = (c_base + dots * scale_prod).astype(np.float32)

            if head_hidden is not None and conf_weight is not None:
                h_row = f32_to_bf16_round_np(head_hidden[b, step]).astype(np.float64)
                e_row = w1_r[prev].astype(np.float64)
                cw = np.asarray(conf_weight, dtype=np.float64)
                z_conf = float(np.dot(h_row, cw[: h_row.shape[0]]) + np.dot(e_row, cw[h_row.shape[0] :]))
                out_conf[b, step] = np.float32(1.0 / (1.0 + math.exp(-z_conf)))
            else:
                out_conf[b, step] = np.float32(1.0)

            tok, mass, s_ids, s_probs, s_live = shortlist_sample_step_np(
                scores,
                c_ids,
                temperature=temp,
                seed=seed,
                pos=p0 + step,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
            )
            out_tokens[b, step] = tok
            out_mass[b, step] = mass
            out_sorted_ids[b, step] = s_ids
            out_sorted_probs[b, step] = s_probs
            out_sorted_scores[b, step] = s_live
            prev = tok

    if conf_policy is not None and active_depth > 0:
        live_len, keep_mask, _row_live = compute_confidence_mask_np(
            out_conf[:, :active_depth], conf_policy, batch_size=B
        )
        out_live_len = live_len
        out_tokens[:, :active_depth] = apply_draft_mask_np(
            out_tokens[:, :active_depth], keep_mask
        )

    return {
        "tokens": out_tokens,
        "conf": out_conf,
        "mass": out_mass,
        "live_len": out_live_len,
        "sorted_ids": out_sorted_ids,
        "sorted_probs": out_sorted_probs,
        "sorted_scores": out_sorted_scores,
    }


def verify_rejection_sampler_exactness_np(
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
) -> dict[str, float]:
    """Verify exact speculative rejection-sampling marginal identity for ANY draft law ``q``.

    For target distribution ``p`` and ANY valid proposal distribution ``q`` (e.g., an INT8
    256-token shortlist where ``q(x) = 0`` for all ``V - 256`` excluded tokens, OR a one-hot
    greedy draft):
        ``alpha      = sum_x min(p(x), q(x))``
        ``residual_x = max(0, p(x) - q(x))``
        ``Z          = sum_x residual_x  (= 1 - alpha)``
        ``emitted_x  = min(p(x), q(x)) + (1 - alpha) * (residual_x / Z)``

    Returns diagnostics proving ``max_abs_err = max_x |emitted_x - p(x)| == 0`` (up to FP64 ulp).
    """
    p = np.asarray(target_probs, dtype=np.float64)
    q = np.asarray(draft_probs, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    accepted = np.minimum(p, q)
    alpha = float(accepted.sum())
    residual = np.maximum(0.0, p - q)
    z = float(residual.sum())
    emitted = accepted + ((1.0 - alpha) * residual / z if z > 0.0 else 0.0)
    return {
        "acceptance_prob": alpha,
        "max_abs_err": float(np.max(np.abs(emitted - p))),
        "l1_err": float(np.sum(np.abs(emitted - p))),
        "tv_draft_vs_target": 0.5 * float(np.sum(np.abs(q - p))),
    }


def estimate_shortlist_vram_bytes(
    *,
    vocab_size: int = 129_280,
    markov_rank: int = DSPARK_MARKOV_RANK,
    tp_size: int = 2,
    k_per_rank: int = 128,
    max_num_seqs: int = 8,
    max_depth: int = 7,
    w2_mode: str = "sharded",
) -> dict[str, int]:
    """Exact per-GPU VRAM breakdown (bytes) for INT8 shortlist rollout."""
    row_bytes = markov_rank + 4  # int8[R] + fp32 scale
    w1_bytes = vocab_size * row_bytes
    local_vocab = vocab_size // tp_size if w2_mode == "sharded" else vocab_size
    w2_bytes = local_vocab * row_bytes
    max_rows = max_num_seqs * max_depth
    local_picks_bytes = max_rows * 2 * k_per_rank * 4
    gathered_picks_bytes = tp_size * local_picks_bytes
    packets_bytes = tp_size * max_rows * (markov_rank // 4 + 3) * k_per_rank * 4
    outputs_bytes = max_rows * (8 + 4 + 8) + max_num_seqs * 4
    scratch_bytes = local_picks_bytes + gathered_picks_bytes + packets_bytes + outputs_bytes
    return {
        "w1_bytes": w1_bytes,
        "w2_bytes": w2_bytes,
        "weights_bytes": w1_bytes + w2_bytes,
        "scratch_bytes": scratch_bytes,
        "total_bytes": w1_bytes + w2_bytes + scratch_bytes,
    }


# ---------------------------------------------------------------------------
# Unified Configuration & Runtime Controller (vLLM 0.35.0 Integration)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DSparkOptConfig:
    adaptive_k_enabled: bool = False
    adaptive_k_schedule: AdaptiveKSchedule = field(default_factory=AdaptiveKSchedule)
    adaptive_k_accept_enabled: bool = False
    confidence_mask_enabled: bool = False
    confidence_policy: ConfidenceMaskPolicy = field(default_factory=ConfidenceMaskPolicy)
    int8_shortlist_enabled: bool = False
    shortlist_k_per_rank: int | None = None
    shortlist_w2_mode: str = "sharded"
    shortlist_ext_path: str | None = None

    @property
    def any_enabled(self) -> bool:
        return (
            self.adaptive_k_enabled
            or self.confidence_mask_enabled
            or self.int8_shortlist_enabled
        )

    def resolved_shortlist_k(self, tp_size: int) -> int:
        if self.shortlist_k_per_rank is not None:
            return self.shortlist_k_per_rank
        if tp_size == 1:
            return 256
        if tp_size == 2:
            return 128
        if tp_size == 4:
            return 64
        return max(32, 256 // max(tp_size, 1))

    @classmethod
    def from_env(
        cls,
        *,
        max_spec_tokens: int = 7,
        env: Mapping[str, str] | None = None,
    ) -> DSparkOptConfig:
        src = os.environ if env is None else env
        adaptive_on = _parse_bool_env(ENV_ADAPTIVE_K, src)
        raw_sched = src.get(ENV_ADAPTIVE_K_SCHEDULE, "").strip()
        by_load = (
            _parse_int_list(raw_sched, name=ENV_ADAPTIVE_K_SCHEDULE, min_val=0)
            if raw_sched
            else DEFAULT_BY_LOAD
        )
        schedule = AdaptiveKSchedule(by_load=by_load, max_spec_tokens=max_spec_tokens)

        accept_on = _parse_bool_env(ENV_ADAPTIVE_K_ACCEPT, src)

        conf_on = _parse_bool_env(ENV_CONFIDENCE_MASK, src)
        raw_tau = src.get(ENV_CONFIDENCE_TAU, "").strip()
        tau_by_batch = (
            _parse_float_list(raw_tau, name=ENV_CONFIDENCE_TAU)
            if raw_tau
            else DEFAULT_CONFIDENCE_TAU
        )
        raw_min_keep = src.get(ENV_CONFIDENCE_MIN_KEEP, "").strip()
        min_keep = int(raw_min_keep) if raw_min_keep else 0
        conf_mode = src.get(ENV_CONFIDENCE_MODE, "causal_survival").strip() or "causal_survival"
        conf_policy = ConfidenceMaskPolicy(
            tau_by_batch=tau_by_batch,
            min_keep=min_keep,
            mode=conf_mode,
        )

        shortlist_on = _parse_bool_env(ENV_INT8_SHORTLIST, src)
        raw_k = src.get(ENV_SHORTLIST_K, "").strip()
        shortlist_k = int(raw_k) if raw_k else None
        if shortlist_k is not None and not (1 <= shortlist_k <= 256):
            raise ValueError(f"{ENV_SHORTLIST_K} must be in [1, 256], got {shortlist_k}")
        w2_mode = src.get(ENV_SHORTLIST_W2_MODE, "sharded").strip() or "sharded"
        if w2_mode not in ("sharded", "replicated"):
            raise ValueError(
                f"{ENV_SHORTLIST_W2_MODE} must be 'sharded' or 'replicated', got {w2_mode!r}"
            )
        ext_path = src.get(ENV_SHORTLIST_EXT, "").strip() or None

        return cls(
            adaptive_k_enabled=adaptive_on,
            adaptive_k_schedule=schedule,
            adaptive_k_accept_enabled=accept_on,
            confidence_mask_enabled=conf_on,
            confidence_policy=conf_policy,
            int8_shortlist_enabled=shortlist_on,
            shortlist_k_per_rank=shortlist_k,
            shortlist_w2_mode=w2_mode,
            shortlist_ext_path=ext_path,
        )


def _try_load_shortlist_ops(explicit_path: str | None = None) -> Any:
    """Load compiled ``_dspark_shortlist_C`` torch op library if present, else None."""
    if torch is None:
        return None
    existing = getattr(torch.ops, "_dspark_shortlist_C", None)
    if existing is not None and hasattr(existing, "dspark_shortlist_rollout"):
        return existing
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "_dspark_shortlist_C.so",
            Path("/fitq/_dspark_shortlist_C.so"),
            Path("/opt/fitq-serve/_dspark_shortlist_C.so"),
        ]
    )
    for path in candidates:
        if path.is_file():
            torch.ops.load_library(str(path))
            ops = getattr(torch.ops, "_dspark_shortlist_C", None)
            if ops is not None and hasattr(ops, "dspark_shortlist_rollout"):
                logger.info_once("DSpark INT8 shortlist CUDA extension loaded: %s", path)
                return ops
    return None


class DSparkOptSampler:
    """Unified ``DSparkDeepseekV4ForCausalLM.sample_sequential`` hook for vLLM 0.35.0.

    Replaces or wraps vLLM's ``FusedMarkovSampler`` / stock loop when any of:
      - ``VLLM_DSV41_DSPARK_ADAPTIVE_K=1``
      - ``VLLM_DSV41_DSPARK_CONFIDENCE_MASK=1``
      - ``VLLM_DSV41_DSPARK_INT8_SHORTLIST=1``
    is enabled. Preserves CUDA graph capture compatibility (all persistent scratch buffers
    are pre-allocated once at model init / post-weight-load with fixed addresses).
    """

    def __init__(
        self,
        draft_model: Any,
        vllm_config: Any,
        config: DSparkOptConfig,
        fallback: Any = None,
    ) -> None:
        assert torch is not None
        self.draft_model = draft_model
        self.vllm_config = vllm_config
        self.config = config
        self.fallback = fallback

        spec_cfg = vllm_config.speculative_config
        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.max_num_tokens = int(vllm_config.scheduler_config.max_num_batched_tokens)
        self.max_spec_steps = int(spec_cfg.num_speculative_tokens)
        self.vocab_size = int(draft_model.config.vocab_size)
        self.markov_rank = int(draft_model.config.dspark_markov_rank)
        self.draft_sample_method = str(getattr(spec_cfg, "draft_sample_method", "greedy"))

        if config.confidence_mask_enabled:
            config.confidence_policy.validate_sampling_compatibility(self.draft_sample_method)

        # Resolve TP topology
        try:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
            self.tp_size = int(tp_group.world_size)
            self.tp_rank = int(tp_group.rank_in_group)
            self._tp_group = tp_group
        except Exception:
            self.tp_size = 1
            self.tp_rank = 0
            self._tp_group = None

        self.k_per_rank = config.resolved_shortlist_k(self.tp_size)
        self._ops = _try_load_shortlist_ops(config.shortlist_ext_path) if config.int8_shortlist_enabled else None

        # Populated in on_weights_loaded() (or lazily on first call)
        self._quantized = False
        self._w1_q: Any = None
        self._w1_scales: Any = None
        self._w2_q: Any = None
        self._w2_scales: Any = None
        self._vocab_lo = 0
        self._local_vocab = self.vocab_size

        # Persistent CUDA-graph-safe scratch buffers (allocated on device upon weight load)
        self._local_picks: Any = None
        self._gathered_picks: Any = None
        self._packets: Any = None
        self._out_conf: Any = None
        self._out_mass: Any = None
        self._out_live_len: Any = None
        self._out_cand_ids: Any = None
        self._out_cand_scores: Any = None
        self._row_mask_state: DSparkRowMaskState | None = None

        # Emit k=7 safety advisory once at init
        for msg in check_k7_vllm035_safety(draft_model.config, self.max_spec_steps):
            logger.warning_once("DSpark opt advisory: %s", msg)

    def active_depth(self, num_reqs: int) -> int:
        if not self.config.adaptive_k_enabled:
            return self.max_spec_steps
        return self.config.adaptive_k_schedule.select_k(num_reqs)

    def on_weights_loaded(self) -> None:
        """Quantize W1/W2 to symmetric INT8 and allocate fixed-address scratch buffers."""
        assert torch is not None
        markov = self.draft_model.model.markov_head
        w1 = markov.markov_w1.weight.detach()
        w2 = markov.markov_w2.weight.detach()
        device = w1.device

        if self.config.confidence_mask_enabled and self._row_mask_state is None:
            if getattr(self.draft_model.model, "confidence_head", None) is None:
                raise ValueError(
                    f"{ENV_CONFIDENCE_MASK}=1 requires confidence_head, "
                    "but DSparkDeepseekV4Model.confidence_head is None"
                )
            self._row_mask_state = DSparkRowMaskState(
                max_num_reqs=self.max_num_reqs,
                max_num_tokens=self.max_num_tokens,
                max_draft=self.max_spec_steps,
                device=device,
                policy=self.config.confidence_policy,
            )
            set_row_mask_state(self._row_mask_state)

        if not self.config.int8_shortlist_enabled:
            self._quantized = True
            return

        if self.markov_rank != DSPARK_MARKOV_RANK:
            logger.warning_once(
                "DSpark INT8 shortlist disabled: markov_rank=%d != %d",
                self.markov_rank,
                DSPARK_MARKOV_RANK,
            )
            return

        shard = None
        if hasattr(self.draft_model, "draft_logits_shard") and self.draft_model.lm_head is not None:
            shard = self.draft_model.draft_logits_shard()
        if shard is not None:
            self._vocab_lo, self._local_vocab = shard
        else:
            self._local_vocab = self.vocab_size // self.tp_size
            self._vocab_lo = self.tp_rank * self._local_vocab

        w2_local_lo = self._vocab_lo if self.config.shortlist_w2_mode == "sharded" else 0
        w2_local_len = self._local_vocab if self.config.shortlist_w2_mode == "sharded" else self.vocab_size
        w2_slice = w2[w2_local_lo : w2_local_lo + w2_local_len].contiguous()
        w1_contig = w1.contiguous()

        self._w1_q = torch.empty(
            (self.vocab_size, DSPARK_MARKOV_RANK // 4), dtype=torch.int32, device=device
        )
        self._w1_scales = torch.empty((self.vocab_size,), dtype=torch.float32, device=device)
        self._w2_q = torch.empty(
            (w2_local_len, DSPARK_MARKOV_RANK // 4), dtype=torch.int32, device=device
        )
        self._w2_scales = torch.empty((w2_local_len,), dtype=torch.float32, device=device)

        if self._ops is not None and device.type == "cuda" and w1_contig.dtype == torch.bfloat16:
            self._ops.dspark_quant_rows(w1_contig, self._w1_q, self._w1_scales)
            self._ops.dspark_quant_rows(w2_slice, self._w2_q, self._w2_scales)
        else:
            # Exact PyTorch fallback quantization (also works on non-CUDA / FP16 weights)
            self._quantize_torch_into(w1_contig, self._w1_q, self._w1_scales)
            self._quantize_torch_into(w2_slice, self._w2_q, self._w2_scales)

        max_rows = self.max_num_reqs * self.max_spec_steps
        total_cands = self.tp_size * self.k_per_rank
        self._local_picks = torch.empty(
            (max_rows, 2 * self.k_per_rank), dtype=torch.float32, device=device
        )
        self._gathered_picks = torch.empty(
            (self.tp_size, max_rows, 2 * self.k_per_rank), dtype=torch.float32, device=device
        )
        self._packets = torch.empty(
            (self.tp_size * max_rows, SHORTLIST_PACKET_WORDS * self.k_per_rank),
            dtype=torch.float32,
            device=device,
        )
        self._out_conf = torch.ones(
            (self.max_num_reqs, self.max_spec_steps), dtype=torch.float32, device=device
        )
        self._out_mass = torch.ones(
            (self.max_num_reqs, self.max_spec_steps), dtype=torch.float64, device=device
        )
        self._out_live_len = torch.full(
            (self.max_num_reqs,), self.max_spec_steps, dtype=torch.int32, device=device
        )
        if self.draft_sample_method == "probabilistic":
            self._out_cand_ids = torch.zeros(
                (max_rows, total_cands), dtype=torch.int32, device=device
            )
            self._out_cand_scores = torch.full(
                (max_rows, total_cands), float("-inf"), dtype=torch.float32, device=device
            )

        vram = estimate_shortlist_vram_bytes(
            vocab_size=self.vocab_size,
            markov_rank=self.markov_rank,
            tp_size=self.tp_size,
            k_per_rank=self.k_per_rank,
            max_num_seqs=self.max_num_reqs,
            max_depth=self.max_spec_steps,
            w2_mode=self.config.shortlist_w2_mode,
        )
        logger.info_once(
            "DSpark INT8 shortlist ready (TP=%d, k=%d/rank -> %d cands, W2=%s, ext=%s, "
            "VRAM=%.1f MiB/GPU: weights=%.1f MiB + scratch=%.1f MiB)",
            self.tp_size,
            self.k_per_rank,
            total_cands,
            self.config.shortlist_w2_mode,
            "cuda_ext" if self._ops is not None else "torch_fallback",
            vram["total_bytes"] / (1024.0 * 1024.0),
            vram["weights_bytes"] / (1024.0 * 1024.0),
            vram["scratch_bytes"] / (1024.0 * 1024.0),
        )
        conf_head = getattr(self.draft_model.model, "confidence_head", None)
        if conf_head is not None and hasattr(conf_head, "proj"):
            self._conf_weight_f32 = conf_head.proj.weight.squeeze(0).float().contiguous().to(device)
        else:
            self._conf_weight_f32 = None
        self._quantized = True

    @staticmethod
    def _quantize_torch_into(src: Any, q_i32_out: Any, scale_out: Any) -> None:
        assert torch is not None
        x = src.float()
        bad = ~torch.isfinite(x)
        bad_rows = bad.any(dim=1)
        safe = torch.where(bad, torch.zeros_like(x), x)
        scale = safe.abs().amax(dim=1) / 127.0
        scale = torch.where(bad_rows, torch.full_like(scale, float("nan")), scale)
        scale_out.copy_(scale)
        inv = torch.where((~bad_rows) & (scale > 0.0), 1.0 / scale.clamp(min=1e-38), torch.zeros_like(scale))
        q_i8 = torch.round(safe * inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        q_i32_out.copy_(q_i8.view(torch.int32))

    def _run_shortlist_cuda(self, spec: Any, num_reqs: int, head_hidden: Any, depth: int) -> None:
        assert torch is not None
        n_spec = int(spec.num_speculative_steps)
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        # Local vocab shard logits only — skips full-vocab AllGather!
        local_logits = self.draft_model.compute_draft_logits_local(sample_hidden)

        picks = self._local_picks[:num_sample]
        self._ops.dspark_select_topk(local_logits, self.k_per_rank, self._vocab_lo, picks)

        # Single AllGather of [tp_size, num_sample, 2 * k_per_rank] (~1 KiB/row/rank)
        if self.tp_size > 1 and self._tp_group is not None:
            gathered = self._tp_group.all_gather(picks, dim=0)
            gathered_view = gathered.view(self.tp_size * num_sample, 2 * self.k_per_rank)
        else:
            gathered_view = picks

        w2_bf16 = self.draft_model.model.markov_head.markov_w2.weight
        w2_lo = self._vocab_lo if self.config.shortlist_w2_mode == "sharded" else 0
        w2_len = self._local_vocab if self.config.shortlist_w2_mode == "sharded" else self.vocab_size
        packets = self._packets[: self.tp_size * num_sample]
        self._ops.dspark_build_packets(
            gathered_view,
            self._w2_q,
            self._w2_scales,
            w2_bf16,
            self.k_per_rank,
            w2_lo,
            w2_len,
            self.vocab_size,
            packets,
        )

        conf_weight = (
            getattr(self, "_conf_weight_f32", None)
            if self.config.confidence_mask_enabled
            else None
        )
        conf_tau = (
            self.config.confidence_policy.tau_for_batch(num_reqs)
            if self.config.confidence_mask_enabled
            else 0.0
        )
        min_keep = self.config.confidence_policy.min_keep if self.config.confidence_mask_enabled else 0
        anchor_ids = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]].to(torch.int64)
        out_tokens = spec.draft_tokens[:num_reqs]
        out_conf = self._out_conf[:num_reqs]
        out_mass = self._out_mass[:num_reqs]
        out_live_len = self._out_live_len[:num_reqs]
        cand_ids = self._out_cand_ids[:num_sample] if self._out_cand_ids is not None else None
        cand_scores = self._out_cand_scores[:num_sample] if self._out_cand_scores is not None else None

        # Zero-temp tensor for greedy mode; spec.temperature for probabilistic mode
        temps = spec.temperature if self.draft_sample_method == "probabilistic" else None
        seeds = spec.seeds if self.draft_sample_method == "probabilistic" else None
        idx_map_i64 = spec.sample_idx_mapping[:num_sample].to(torch.int64).contiguous()
        sample_pos_i64 = spec.sample_pos[:num_sample].to(torch.int64).contiguous()

        self._ops.dspark_shortlist_rollout(
            packets.contiguous(),
            anchor_ids.contiguous(),
            idx_map_i64,
            self._w1_q,
            self._w1_scales,
            self.draft_model.model.markov_head.markov_w1.weight.contiguous(),
            sample_hidden.contiguous() if conf_weight is not None else None,
            conf_weight,
            temps,
            seeds,
            sample_pos_i64,
            self.tp_size,
            depth,
            n_spec,
            self.k_per_rank,
            self.vocab_size,
            0,      # top_k (unfiltered shortlist so draft_logits matches vLLM RejectionSampler)
            1.0,    # top_p
            0.0,    # min_p
            conf_tau,
            min_keep,
            out_tokens,
            out_conf,
            out_mass,
            out_live_len,
            cand_ids,
            cand_scores,
        )

        # In probabilistic mode, scatter exact shortlist logits (-inf elsewhere) into
        # spec.draft_logits.values so vLLM's RejectionSampler computes the exact q(x).
        if spec.draft_logits is not None and cand_ids is not None and cand_scores is not None:
            self._scatter_shortlist_draft_logits(
                spec, num_reqs, depth, n_spec, cand_ids, cand_scores
            )

        if self._row_mask_state is not None:
            self._row_mask_state.publish_from_draft(
                out_conf, out_live_len, spec.sample_idx_mapping, num_reqs, n_spec
            )

    def _scatter_shortlist_draft_logits(
        self,
        spec: Any,
        num_reqs: int,
        depth: int,
        n_spec: int,
        cand_ids: Any,
        cand_scores: Any,
    ) -> None:
        assert torch is not None
        cache = spec.draft_logits.values  # [max_num_reqs, n_spec, vocab_size]
        row_mapping = getattr(spec.draft_logits, "row_mapping", None)
        row_buf = getattr(self, "_neg_inf_row_buf", None)
        if row_buf is None or row_buf.dtype != cache.dtype or row_buf.shape[0] != cache.shape[2]:
            row_buf = torch.empty((cache.shape[2],), dtype=cache.dtype, device=cache.device)
            self._neg_inf_row_buf = row_buf
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec : n_spec].long()
        if row_mapping is not None:
            safe_idx = idx_map.clamp(min=0, max=row_mapping.shape[0] - 1)
            mapped = row_mapping[safe_idx].long()
            valid = (idx_map >= 0) & (idx_map < row_mapping.shape[0]) & (mapped >= 0) & (mapped < cache.shape[0])
            slot_vec = mapped
        else:
            valid = (idx_map >= 0) & (idx_map < cache.shape[0])
            slot_vec = idx_map
        c_ids = cand_ids.view(num_reqs, n_spec, -1).long().clamp(0, cache.shape[2] - 1)
        c_sc = cand_scores.view(num_reqs, n_spec, -1).to(cache.dtype)
        # Branchless per-request scatter (CUDA-graph-safe for small num_reqs <= 8)
        for r in range(num_reqs):
            slot = slot_vec[r]
            safe_slot = slot.clamp(min=0, max=cache.shape[0] - 1)
            is_valid = valid[r]
            for s in range(depth):
                row_buf.fill_(float("-inf"))
                row_buf.scatter_(0, c_ids[r, s], c_sc[r, s])
                cur = cache[safe_slot, s]
                cache[safe_slot, s] = torch.where(is_valid, row_buf, cur)

    def _run_adaptive_or_masked_torch(
        self, spec: Any, num_reqs: int, head_hidden: Any, depth: int
    ) -> bool:
        """Pure-PyTorch adaptive-k + causal confidence masking path (no CUDA ext needed)."""
        assert torch is not None
        n_spec = int(spec.num_speculative_steps)
        num_sample = num_reqs * n_spec

        # If ONLY adaptive_k is enabled (no confidence mask, no shortlist) and a fallback
        # FusedMarkovSampler exists, run it when depth == n_spec for zero overhead.
        if (
            not self.config.confidence_mask_enabled
            and not self.config.int8_shortlist_enabled
            and depth >= n_spec
        ):
            if self.fallback is not None:
                return bool(self.fallback(spec, num_reqs, head_hidden))
            return False

        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        base_logits = self.draft_model.compute_draft_logits(sample_hidden).view(
            num_reqs, n_spec, -1
        )
        idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
        prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
        out_tokens = spec.draft_tokens[:num_reqs]
        markov_embeds: list[Any] = []

        for step in range(depth):
            embed = self.draft_model.markov_embed(prev)
            if self.config.confidence_mask_enabled:
                markov_embeds.append(embed)
            bias = self.draft_model.markov_bias(embed)
            logits_i = base_logits[:, step] + bias
            sampled_i = spec._sample_logits(
                logits_i, idx_map[:, step], sample_pos[:, step], step
            )
            out_tokens[:, step] = sampled_i
            prev = sampled_i

        if depth < n_spec:
            out_tokens[:, depth:n_spec] = -1

        if self.config.confidence_mask_enabled and depth > 0:
            hidden_active = sample_hidden.view(num_reqs, n_spec, -1)[:, :depth, :].reshape(
                num_reqs * depth, -1
            )
            embeds_active = torch.stack(markov_embeds, dim=1).reshape(num_reqs * depth, -1)
            conf = self.draft_model.compute_confidence(hidden_active, embeds_active).view(
                num_reqs, depth
            )
            survival = torch.cumprod(conf.float(), dim=1)
            tau = self.config.confidence_policy.tau_for_batch(num_reqs)
            pos = torch.arange(depth, device=conf.device).unsqueeze(0)
            raw_keep = (pos < self.config.confidence_policy.min_keep) | (survival >= tau)
            keep = torch.cummin(raw_keep.to(torch.int8), dim=1).values.to(torch.bool)
            live_len = keep.sum(dim=1, dtype=torch.int32)
            out_tokens[:, :depth] = torch.where(
                keep, out_tokens[:, :depth], torch.full_like(out_tokens[:, :depth], -1)
            )
            if self._row_mask_state is not None:
                self._row_mask_state.publish_from_draft(
                    conf, live_len, spec.sample_idx_mapping, num_reqs, n_spec
                )
        return True

    def _run_shortlist_torch(
        self, spec: Any, num_reqs: int, head_hidden: Any, depth: int
    ) -> None:
        """Pure-PyTorch INT8 shortlist fallback (TP=2 top-128 + single AllGather) when
        ``_dspark_shortlist_C.so`` is not loaded."""
        assert torch is not None
        n_spec = int(spec.num_speculative_steps)
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        local_logits = self.draft_model.compute_draft_logits_local(sample_hidden).float()
        top_vals, top_local_idx = torch.topk(local_logits, self.k_per_rank, dim=-1)
        top_ids = top_local_idx.to(torch.int32) + self._vocab_lo

        if self.tp_size > 1 and self._tp_group is not None:
            packed = torch.cat([top_vals, top_ids.view(torch.float32)], dim=-1).contiguous()
            gathered = self._tp_group.all_gather(packed, dim=0).view(
                self.tp_size, num_sample, 2 * self.k_per_rank
            )
            all_vals = gathered[:, :, : self.k_per_rank].permute(1, 0, 2).reshape(
                num_reqs, n_spec, -1
            )
            all_ids = (
                gathered[:, :, self.k_per_rank :]
                .contiguous()
                .view(torch.int32)
                .permute(1, 0, 2)
                .reshape(num_reqs, n_spec, -1)
            )
        else:
            all_vals = top_vals.view(num_reqs, n_spec, -1)
            all_ids = top_ids.view(num_reqs, n_spec, -1)

        w1_i8 = self._w1_q.view(torch.int8)
        w2_bf16 = self.draft_model.model.markov_head.markov_w2.weight
        w2_full_i8 = self._w2_q.view(torch.int8) if self.config.shortlist_w2_mode == "replicated" else None
        out_tokens = spec.draft_tokens[:num_reqs]
        idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
        prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]].to(torch.int64)
        markov_embeds: list[Any] = []

        for step in range(depth):
            c_ids = all_ids[:, step].long().clamp(0, self.vocab_size - 1)
            c_base = all_vals[:, step]
            q1 = w1_i8[prev].float()  # [B, 256]
            s1 = self._w1_scales[prev]  # [B]
            if w2_full_i8 is not None:
                q2 = w2_full_i8[c_ids].float()  # [B, C, 256]
                s2 = self._w2_scales[c_ids]  # [B, C]
            else:
                w2_sel = w2_bf16[c_ids].float()
                s2 = w2_sel.abs().amax(dim=-1) / 127.0
                inv = torch.where(s2 > 0, 1.0 / s2.clamp(min=1e-38), torch.zeros_like(s2))
                q2 = torch.round(w2_sel * inv.unsqueeze(-1)).clamp(-127.0, 127.0)
            dots = torch.bmm(q2, q1.unsqueeze(-1)).squeeze(-1)
            scores = c_base + dots * (s1.unsqueeze(-1) * s2)
            if self.config.confidence_mask_enabled:
                markov_embeds.append(self.draft_model.markov_embed(prev))

            if spec.draft_logits is not None:
                dense = torch.full(
                    (num_reqs, self.vocab_size),
                    float("-inf"),
                    dtype=scores.dtype,
                    device=scores.device,
                )
                dense.scatter_(1, c_ids, scores)
                sampled_i = spec._sample_logits(
                    dense, idx_map[:, step], sample_pos[:, step], step
                )
            else:
                best_idx = scores.argmax(dim=-1, keepdim=True)
                sampled_i = c_ids.gather(1, best_idx).squeeze(-1)
            out_tokens[:, step] = sampled_i
            prev = sampled_i

        if depth < n_spec:
            out_tokens[:, depth:n_spec] = -1

        if self.config.confidence_mask_enabled and depth > 0:
            hidden_active = sample_hidden.view(num_reqs, n_spec, -1)[:, :depth, :].reshape(
                num_reqs * depth, -1
            )
            embeds_active = torch.stack(markov_embeds, dim=1).reshape(num_reqs * depth, -1)
            conf = self.draft_model.compute_confidence(hidden_active, embeds_active).view(
                num_reqs, depth
            )
            survival = torch.cumprod(conf.float(), dim=1)
            tau = self.config.confidence_policy.tau_for_batch(num_reqs)
            pos = torch.arange(depth, device=conf.device).unsqueeze(0)
            raw_keep = (pos < self.config.confidence_policy.min_keep) | (survival >= tau)
            keep = torch.cummin(raw_keep.to(torch.int8), dim=1).values.to(torch.bool)
            live_len = keep.sum(dim=1, dtype=torch.int32)
            out_tokens[:, :depth] = torch.where(
                keep, out_tokens[:, :depth], torch.full_like(out_tokens[:, :depth], -1)
            )
            if self._row_mask_state is not None:
                self._row_mask_state.publish_from_draft(
                    conf, live_len, spec.sample_idx_mapping, num_reqs, n_spec
                )

    def __call__(self, spec: Any, num_reqs: int, head_hidden: Any) -> bool:
        if not self._quantized:
            self.on_weights_loaded()
        depth = self.active_depth(num_reqs)
        if self.config.int8_shortlist_enabled and self._w1_q is not None:
            if self._ops is not None:
                self._run_shortlist_cuda(spec, num_reqs, head_hidden, depth)
            else:
                self._run_shortlist_torch(spec, num_reqs, head_hidden, depth)
            return True
        return self._run_adaptive_or_masked_torch(spec, num_reqs, head_hidden, depth)


# ---------------------------------------------------------------------------
# Entry Points Called by patch_dspark_opt.py inside nvidia/dspark.py
# ---------------------------------------------------------------------------


def attach_dspark_opt(draft_model: Any, vllm_config: Any) -> DSparkOptSampler | None:
    """Attach Track 2 DSpark optimizations to ``DSparkDeepseekV4ForCausalLM``."""
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    max_spec = int(getattr(spec_cfg, "num_speculative_tokens", 7) or 7)
    config = DSparkOptConfig.from_env(max_spec_tokens=max_spec)
    if not config.any_enabled:
        return None
    existing = getattr(draft_model, "sample_sequential", None)
    sampler = DSparkOptSampler(draft_model, vllm_config, config, fallback=existing)
    draft_model._dspark_opt = sampler
    draft_model.sample_sequential = sampler
    logger.info_once(
        "DSpark Track 2 opt attached: adaptive_k=%s(schedule=%s), conf_mask=%s(mode=%s), "
        "int8_shortlist=%s(k=%d/rank)",
        config.adaptive_k_enabled,
        tuple(config.adaptive_k_schedule.effective_by_load()),
        config.confidence_mask_enabled,
        config.confidence_policy.mode,
        config.int8_shortlist_enabled,
        sampler.k_per_rank,
    )
    return sampler


def preserve_dspark_opt_after_specialized_decode(draft_model: Any) -> None:
    """Re-wrap ``sample_sequential`` if ``build_specialized_decode`` swapped it."""
    opt = getattr(draft_model, "_dspark_opt", None)
    if opt is None:
        return
    current = getattr(draft_model, "sample_sequential", None)
    if current is not opt:
        opt.fallback = current
        draft_model.sample_sequential = opt


def on_dspark_weights_loaded(draft_model: Any) -> None:
    """Quantize INT8 Markov weights once ``DSparkDeepseekV4ForCausalLM.load_weights`` finishes."""
    opt = getattr(draft_model, "_dspark_opt", None)
    if opt is not None:
        opt.on_weights_loaded()
