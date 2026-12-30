# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Zero-cost Hybrid Prompt / Edit-Copy Lookup Drafter (PLD) for DeepSeek-V4.1 DSpark.

Environment-gated (default OFF: ``VLLM_DSV41_PLD_ENABLED=0``).

Before invoking a DSpark neural draft pass (3 MoE decoder layers + Markov head), runs an
O(1) pure-Python / NumPy suffix-ring & edit-window n-gram matcher (``n=3..8``) over each
request's prompt + generated token history to propose exact continuations (up to
``k=5..7`` tokens) in ``<50 us``:

  - **Zero target distribution change**: every proposed draft token is verified by the
    exact same target model & rejection sampler (greedy or unrestricted sampling).
  - **Bounded host RAM (``<64 MiB`` hard cap)**: fixed-capacity per-request ring buffers
    with lazy stale-slot eviction and global LRU request eviction.
  - **Edit-window locality + single-token rename learner**: once a prompt copy hits, tracks
    a sliding source cursor ``[cursor - 16, cursor + 96]`` so code edits, diffs, file
    rewrites, and repeated JSON keys immediately re-lock after local edits, plus a
    shadow-verified 1-token rename rule (e.g. identifier refactors) requiring zero
    tokenizer round-trips.
  - **Adaptive acceptance gate**: tracks per-request consecutive low-acceptance PLD steps
    and applies a short cooldown (bypassable only by strong ``>=6``-gram matches) so
    non-repetitive free-form generation seamlessly falls back to DSpark.

Environment variables:
  - ``VLLM_DSV41_PLD_ENABLED`` (default ``0``): enable hybrid PLD front-end for DSpark.
  - ``VLLM_DSV41_PLD_MIN_NGRAM`` (default ``3``): minimum n-gram match length (3..8).
  - ``VLLM_DSV41_PLD_MAX_NGRAM`` (default ``8``): target max n-gram extension (3..16).
  - ``VLLM_DSV41_PLD_MAX_DRAFT_K`` (default ``7``): cap on PLD continuation length (5..7).
  - ``VLLM_DSV41_PLD_RING_CAPACITY`` (default ``32768``): tokens retained per request.
  - ``VLLM_DSV41_PLD_MAX_HOST_MIB`` (default ``64``): hard host-RAM budget across all requests.
  - ``VLLM_DSV41_PLD_GREEDY_ONLY`` (default ``0``): restrict PLD to ``temperature == 0``.
  - ``VLLM_DSV41_PLD_PARTIAL_SPLICE`` (default ``1``): splice strong PLD hits on mixed batches.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)


ENV_PLD_ENABLED = "VLLM_DSV41_PLD_ENABLED"
ENV_PLD_MIN_NGRAM = "VLLM_DSV41_PLD_MIN_NGRAM"
ENV_PLD_MAX_NGRAM = "VLLM_DSV41_PLD_MAX_NGRAM"
ENV_PLD_MAX_DRAFT_K = "VLLM_DSV41_PLD_MAX_DRAFT_K"
ENV_PLD_RING_CAPACITY = "VLLM_DSV41_PLD_RING_CAPACITY"
ENV_PLD_MAX_HOST_MIB = "VLLM_DSV41_PLD_MAX_HOST_MIB"
ENV_PLD_GREEDY_ONLY = "VLLM_DSV41_PLD_GREEDY_ONLY"
ENV_PLD_PARTIAL_SPLICE = "VLLM_DSV41_PLD_PARTIAL_SPLICE"

DEFAULT_MIN_NGRAM = 3
DEFAULT_MAX_NGRAM = 8
DEFAULT_MAX_DRAFT_K = 7
DEFAULT_RING_CAPACITY = 32768
DEFAULT_MAX_HOST_MIB = 64
DEFAULT_MAX_CHAIN = 8
DEFAULT_EDIT_WINDOW_BACK = 16
DEFAULT_EDIT_WINDOW_AHEAD = 96
DEFAULT_STRONG_MATCH_LEN = 6


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def pld_enabled() -> bool:
    return _env_flag(ENV_PLD_ENABLED, False)


@dataclasses.dataclass(frozen=True)
class PLDConfig:
    """Validated runtime configuration for ``HybridPLDDrafter``."""

    min_ngram: int = DEFAULT_MIN_NGRAM
    max_ngram: int = DEFAULT_MAX_NGRAM
    max_draft_k: int = DEFAULT_MAX_DRAFT_K
    ring_capacity: int = DEFAULT_RING_CAPACITY
    max_chain: int = DEFAULT_MAX_CHAIN
    max_host_bytes: int = DEFAULT_MAX_HOST_MIB * 1024 * 1024
    greedy_only: bool = False
    partial_splice: bool = True
    edit_window_back: int = DEFAULT_EDIT_WINDOW_BACK
    edit_window_ahead: int = DEFAULT_EDIT_WINDOW_AHEAD
    strong_match_len: int = DEFAULT_STRONG_MATCH_LEN

    def __post_init__(self) -> None:
        if not (2 <= self.min_ngram <= self.max_ngram <= 32):
            raise ValueError(
                f"Invalid n-gram bounds: min_ngram={self.min_ngram}, max_ngram={self.max_ngram}"
            )
        if not (1 <= self.max_draft_k <= 16):
            raise ValueError(f"max_draft_k must be in [1, 16], got {self.max_draft_k}")
        if self.ring_capacity < 64:
            raise ValueError(f"ring_capacity must be >= 64, got {self.ring_capacity}")
        if self.max_chain < 1 or self.max_chain > 64:
            raise ValueError(f"max_chain must be in [1, 64], got {self.max_chain}")
        if self.max_host_bytes < 1024 * 1024:
            raise ValueError(f"max_host_bytes must be >= 1 MiB, got {self.max_host_bytes}")

    @classmethod
    def from_env(cls) -> "PLDConfig":
        min_n = max(3, min(8, _env_int(ENV_PLD_MIN_NGRAM, DEFAULT_MIN_NGRAM)))
        max_n = max(min_n, min(16, _env_int(ENV_PLD_MAX_NGRAM, DEFAULT_MAX_NGRAM)))
        max_k = max(1, min(16, _env_int(ENV_PLD_MAX_DRAFT_K, DEFAULT_MAX_DRAFT_K)))
        ring_cap = max(256, _env_int(ENV_PLD_RING_CAPACITY, DEFAULT_RING_CAPACITY))
        max_mib = max(4, min(64, _env_int(ENV_PLD_MAX_HOST_MIB, DEFAULT_MAX_HOST_MIB)))
        return cls(
            min_ngram=min_n,
            max_ngram=max_n,
            max_draft_k=max_k,
            ring_capacity=ring_cap,
            max_host_bytes=max_mib * 1024 * 1024,
            greedy_only=_env_flag(ENV_PLD_GREEDY_ONLY, False),
            partial_splice=_env_flag(ENV_PLD_PARTIAL_SPLICE, True),
        )


def is_sampling_eligible(
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    *,
    greedy_only: bool = False,
) -> bool:
    """Whether PLD drafts preserve the target sampling distribution cleanly.

    Greedy (``temperature == 0``) is always eligible. Unrestricted stochastic sampling
    (``temperature > 0``, finite, ``top_p == 1.0``, ``top_k <= 0``) is also eligible
    unless ``greedy_only=True``.
    """
    if not math.isfinite(temperature) or temperature < 0.0:
        return False
    if temperature == 0.0:
        return True
    if greedy_only:
        return False
    return math.isfinite(top_p) and top_p == 1.0 and int(top_k) <= 0


@dataclasses.dataclass(frozen=True)
class SuffixMatch:
    """Result of a suffix-ring lookup."""

    found: bool
    match_len: int = 0
    src_pos: int = -1          # absolute end position of matched n-gram in ring
    continuation: tuple[int, ...] = ()
    from_edit_window: bool = False
    from_rewrite: bool = False


class SuffixRingIndex:
    """O(1) bounded ring-buffer suffix matcher anchored on ``min_ngram``-grams.

    Indexes only the trailing ``ring_capacity`` tokens of a request using a single
    anchor dictionary keyed by ``min_ngram``-tuples (default 3-grams), each storing
    a bounded chain of up to ``max_chain`` most recent absolute end positions.
    Queries perform ONE O(1) dict lookup and backward-extend up to ``max_ngram``
    tokens to prefer the longest exact match (and most recent match on ties), with
    an edit-window locality preference when actively copying/editing a region.

    Memory footprint per instance at ``ring_capacity=32768``:
      - ``int32`` token ring: ``128 KiB``
      - bounded anchor table (pruned on wrap): ``~1.5-2.5 MiB`` worst case.
    """

    __slots__ = (
        "ring_capacity",
        "min_ngram",
        "max_ngram",
        "max_chain",
        "_ring",
        "_buckets",
        "total_len",
        "retained_start",
        "_prune_threshold",
        "_last_bucket_prune_len",
    )

    def __init__(
        self,
        *,
        ring_capacity: int = DEFAULT_RING_CAPACITY,
        min_ngram: int = DEFAULT_MIN_NGRAM,
        max_ngram: int = DEFAULT_MAX_NGRAM,
        max_chain: int = DEFAULT_MAX_CHAIN,
    ) -> None:
        self.ring_capacity = int(ring_capacity)
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        self.max_chain = int(max_chain)
        self._ring = np.zeros((self.ring_capacity,), dtype=np.int32)
        self._buckets: dict[tuple[int, ...], list[int]] = {}
        self.total_len: int = 0
        self.retained_start: int = 0
        self._prune_threshold = max(self.ring_capacity, 4096)
        self._last_bucket_prune_len = 0

    def estimated_bytes(self) -> int:
        """Conservative host-RAM estimate (bytes) for budget enforcement."""
        # Ring array + ~128 bytes per dict entry (tuple key + small list of ints + hash slot).
        return int(self._ring.nbytes) + len(self._buckets) * 128

    def _token_at(self, abs_pos: int) -> int:
        return int(self._ring[abs_pos % self.ring_capacity])

    def append_tokens(self, tokens: Sequence[int] | np.ndarray) -> None:
        """Append tokens to the ring and index their ``min_ngram``-grams."""
        n = len(tokens)
        if n == 0:
            return
        cap = self.ring_capacity
        mn = self.min_ngram
        mc = self.max_chain
        ring = self._ring
        buckets = self._buckets

        # If a single prompt exceeds ring_capacity, jump directly to its retained suffix
        # (matching TensorFold suffix_index.zig optimization: zero wasted work on evicted prefix).
        if n > cap:
            drop = n - cap
            self.total_len += drop
            self.retained_start = self.total_len
            buckets.clear()
            tokens = tokens[drop:]
            n = cap

        # Fast bulk copy into circular buffer.
        if isinstance(tokens, np.ndarray):
            arr = tokens.astype(np.int32, copy=False)
            tok_list = arr.tolist()
        else:
            tok_list = [int(t) for t in tokens]
            arr = np.asarray(tok_list, dtype=np.int32)

        start_abs = self.total_len
        start_slot = start_abs % cap
        first_chunk = min(n, cap - start_slot)
        ring[start_slot : start_slot + first_chunk] = arr[:first_chunk]
        if first_chunk < n:
            ring[: n - first_chunk] = arr[first_chunk:]

        new_total = start_abs + n
        new_retained = max(self.retained_start, new_total - cap)

        # Index every min_ngram ending at abs_pos in [max(start_abs, new_retained + mn - 1) .. new_total - 1].
        idx_from = max(start_abs, new_retained + mn - 1)
        if idx_from < new_total:
            # Build a small contiguous Python list covering the needed lookback + new tokens
            # so inner indexing loop runs in pure CPython tuple creation (zero numpy scalar overhead).
            lb = mn - 1
            prefix_start = max(new_retained, idx_from - lb)
            if prefix_start < start_abs:
                pre_len = start_abs - prefix_start
                pre = [int(ring[(prefix_start + j) % cap]) for j in range(pre_len)]
                seq = pre + tok_list
                seq_base = prefix_start
            else:
                seq = tok_list
                seq_base = start_abs

            # Specialized fast path for mn == 3 (default).
            if mn == 3:
                for pos in range(idx_from, new_total):
                    o = pos - seq_base
                    key: tuple[int, ...] = (seq[o - 2], seq[o - 1], seq[o])
                    chain = buckets.get(key)
                    if chain is None:
                        buckets[key] = [pos]
                    else:
                        chain.append(pos)
                        if len(chain) > mc:
                            del chain[0]
            else:
                for pos in range(idx_from, new_total):
                    o = pos - seq_base
                    key = tuple(seq[o - mn + 1 : o + 1])
                    chain = buckets.get(key)
                    if chain is None:
                        buckets[key] = [pos]
                    else:
                        chain.append(pos)
                        if len(chain) > mc:
                            del chain[0]

        self.total_len = new_total
        self.retained_start = new_retained

        # Bounded memory: prune evicted keys when ring has wrapped and dict grew past threshold.
        if (
            self.retained_start > 0
            and len(buckets) > self._prune_threshold
            and (self.total_len - self._last_bucket_prune_len) >= (cap // 2)
        ):
            self._prune_evicted()

    def _prune_evicted(self) -> None:
        floor = self.retained_start + self.min_ngram - 1
        dead_keys: list[tuple[int, ...]] = []
        for k, chain in self._buckets.items():
            if chain[-1] < floor:
                dead_keys.append(k)
            elif chain[0] < floor:
                self._buckets[k] = [p for p in chain if p >= floor]
        for k in dead_keys:
            del self._buckets[k]
        self._last_bucket_prune_len = self.total_len

    def tail_tokens(self, count: int) -> list[int]:
        """Return up to the last ``count`` tokens currently retained in the ring."""
        avail = self.total_len - self.retained_start
        take = min(int(count), avail)
        if take <= 0:
            return []
        cap = self.ring_capacity
        ring = self._ring
        start = self.total_len - take
        s_slot = start % cap
        if s_slot + take <= cap:
            return ring[s_slot : s_slot + take].tolist()
        first = cap - s_slot
        return ring[s_slot:].tolist() + ring[: take - first].tolist()

    def find(
        self,
        pending_token: int,
        k: int,
        *,
        edit_cursor: int = -1,
        edit_window_back: int = DEFAULT_EDIT_WINDOW_BACK,
        edit_window_ahead: int = DEFAULT_EDIT_WINDOW_AHEAD,
        min_match_override: int | None = None,
    ) -> SuffixMatch:
        """Find best exact n-gram continuation (up to ``k`` tokens) ending with ``pending_token``.

        Assumes ``pending_token`` is the latest token NOT YET appended to the ring (or, if
        already appended as the final token, use ``find_from_tail``).
        """
        mn = self.min_ngram
        mx = self.max_ngram
        min_req = mn if min_match_override is None else max(mn, int(min_match_override))
        avail_hist = self.total_len - self.retained_start
        if avail_hist < mn - 1 or k <= 0:
            return SuffixMatch(found=False)

        cap = self.ring_capacity
        ring = self._ring
        tot = self.total_len
        ret = self.retained_start

        # Build anchor key of length mn ending at pending_token.
        if mn == 3:
            key: tuple[int, ...] = (
                int(ring[(tot - 2) % cap]),
                int(ring[(tot - 1) % cap]),
                int(pending_token),
            )
        else:
            key = tuple(
                [int(ring[(tot - mn + 1 + j) % cap]) for j in range(mn - 1)]
                + [int(pending_token)]
            )

        chain = self._buckets.get(key)
        if not chain:
            return SuffixMatch(found=False)

        # Cache up to mx - mn prior tokens before the anchor for fast backward extension.
        extra_needed = min(mx - mn, avail_hist - (mn - 1))
        extra_query: list[int] = (
            [int(ring[(tot - mn - j) % cap]) for j in range(extra_needed)]
            if extra_needed > 0
            else []
        )

        win_lo = edit_cursor - edit_window_back if edit_cursor >= 0 else -1
        win_hi = edit_cursor + edit_window_ahead if edit_cursor >= 0 else -1

        best_pos = -1
        best_len = 0
        best_avail = 0
        best_in_win = False
        best_score = (-1, -1, -1, -1)

        # Scan most-recent candidate positions first.
        for pos in reversed(chain):
            # Must still be retained, have at least 1 continuation token, and not overlap
            # the current pending tail itself.
            if pos < ret + mn - 1 or pos + 1 >= tot:
                continue
            avail = tot - (pos + 1)
            if avail <= 0:
                continue

            mlen = mn
            max_back = min(extra_needed, pos - ret - (mn - 1))
            for d in range(max_back):
                if int(ring[(pos - mn - d) % cap]) != extra_query[d]:
                    break
                mlen += 1

            if mlen < min_req:
                continue

            in_win = win_lo <= pos <= win_hi if edit_cursor >= 0 else False
            take = k if avail >= k else avail
            # Prefer: (1) full-k availability when match is strong, (2) edit-window locality
            # boost (+2 effective match len), (3) longer match, (4) more recent position.
            eff_len = mlen + (2 if in_win else 0)
            score = (eff_len, take, 1 if in_win else 0, pos)
            if score > best_score:
                best_score = score
                best_pos = pos
                best_len = mlen
                best_avail = take
                best_in_win = in_win
                # Early exit when we hit a max_ngram match with full k tokens (and in window if active).
                if mlen >= mx and take >= k and (edit_cursor < 0 or in_win):
                    break

        if best_pos < 0:
            return SuffixMatch(found=False)

        cont = tuple(int(ring[(best_pos + 1 + j) % cap]) for j in range(best_avail))
        return SuffixMatch(
            found=True,
            match_len=best_len,
            src_pos=best_pos,
            continuation=cont,
            from_edit_window=best_in_win,
        )


class _TokenRewriteTracker:
    """Shadow-verified 1-token rename learner for local code-edit rewrites.

    Detects consistent single-token substitutions (e.g. renaming an identifier token
    ``old_tok -> new_tok`` across lines in an edit window) with zero tokenizer overhead.
    A rule is only promoted after ``>= 2`` consecutive verified occurrences; any single
    contradiction immediately revokes it.
    """

    __slots__ = ("old_tok", "new_tok", "confirmations")

    def __init__(self) -> None:
        self.old_tok: int = -1
        self.new_tok: int = -1
        self.confirmations: int = 0

    def observe_pair(self, expected_src_tok: int, actual_out_tok: int) -> None:
        if expected_src_tok == actual_out_tok:
            # If the model reverted to the original identifier, revoke the rename rule.
            if self.old_tok >= 0 and actual_out_tok == self.old_tok:
                self.reset()
            return
        if expected_src_tok == self.old_tok and actual_out_tok == self.new_tok:
            self.confirmations = min(self.confirmations + 1, 8)
        else:
            self.old_tok = expected_src_tok
            self.new_tok = actual_out_tok
            self.confirmations = 1

    def reset(self) -> None:
        self.old_tok = -1
        self.new_tok = -1
        self.confirmations = 0

    @property
    def is_confident(self) -> bool:
        return self.old_tok >= 0 and self.confirmations >= 2

    def apply(self, tokens: tuple[int, ...]) -> tuple[int, ...]:
        if not self.is_confident or self.old_tok not in tokens:
            return tokens
        old_t = self.old_tok
        new_t = self.new_tok
        return tuple(new_t if t == old_t else t for t in tokens)


class _PLDGate:
    """Per-request adaptive acceptance gate (cooldown after consecutive low-accept PLD steps)."""

    __slots__ = ("bad_streak", "cooldown", "neural_ema", "last_used_pld")

    def __init__(self) -> None:
        self.bad_streak: int = 0
        self.cooldown: int = 0
        self.neural_ema: float = 3.5
        self.last_used_pld: bool = False

    def observe(self, accepted: int, used_pld: bool | None = None) -> None:
        was_pld = self.last_used_pld if used_pld is None else bool(used_pld)
        if was_pld:
            if accepted < 2:
                self.bad_streak += 1
                if self.bad_streak >= 2:
                    self.bad_streak = 0
                    self.cooldown = 2
            else:
                self.bad_streak = 0
        elif accepted > 0:
            self.neural_ema = 0.8 * self.neural_ema + 0.2 * float(accepted)
        self.last_used_pld = False

    def allow(self, match_len: int, strong_match_len: int) -> bool:
        blocked = self.cooldown > 0 and match_len < strong_match_len
        if self.cooldown > 0:
            self.cooldown -= 1
        return not blocked


class _RequestPLDState:
    """Per-request PLD state (ring index + edit cursor + rename tracker + adaptive gate)."""

    __slots__ = (
        "req_id",
        "index",
        "gate",
        "rewrite",
        "edit_cursor",
        "last_match_src_pos",
        "last_proposed",
    )

    def __init__(self, req_id: Any, cfg: PLDConfig) -> None:
        self.req_id = req_id
        self.index = SuffixRingIndex(
            ring_capacity=cfg.ring_capacity,
            min_ngram=cfg.min_ngram,
            max_ngram=cfg.max_ngram,
            max_chain=cfg.max_chain,
        )
        self.gate = _PLDGate()
        self.rewrite = _TokenRewriteTracker()
        self.edit_cursor: int = -1
        self.last_match_src_pos: int = -1
        self.last_proposed: tuple[int, ...] = ()

    def estimated_bytes(self) -> int:
        return self.index.estimated_bytes() + 512


@dataclasses.dataclass
class PLDDrafterStats:
    """Telemetry counters for ``HybridPLDDrafter``."""

    total_steps: int = 0
    pld_full_bypass_steps: int = 0
    dspark_fallback_steps: int = 0
    pld_req_hits: int = 0
    pld_req_misses: int = 0
    pld_tokens_proposed: int = 0
    pld_tokens_accepted: int = 0
    pld_rewrite_hits: int = 0
    evicted_requests: int = 0
    total_lookup_ns: int = 0

    @property
    def hit_rate(self) -> float:
        denom = self.pld_req_hits + self.pld_req_misses
        return (self.pld_req_hits / float(denom)) if denom > 0 else 0.0

    @property
    def avg_lookup_us(self) -> float:
        return (self.total_lookup_ns / 1000.0 / float(self.total_steps)) if self.total_steps > 0 else 0.0


@dataclasses.dataclass
class PLDBatchResult:
    """Output of one hybrid PLD + DSpark drafting step."""

    draft_tokens: np.ndarray        # [B, k] int32 (padded with -1 for unused tail slots)
    hit_mask: np.ndarray            # [B] bool: True where request used PLD tokens
    match_lens: np.ndarray          # [B] int32: matched n-gram length (0 on miss)
    used_dspark: bool               # False iff PLD bypassed DSpark completely
    lookup_us: float                # wall-clock microseconds spent in PLD lookup


class HybridPLDDrafter:
    """Zero-cost Hybrid Prompt/Edit-Copy Lookup Drafter fronting DSpark.

    Maintains per-request bounded suffix rings under a strict ``<64 MiB`` host-RAM
    budget. On each decode step:
      1. Ingests any newly committed tokens per request into its suffix ring.
      2. Queries exact n-gram continuations (``n=3..8``, up to ``k=5..7`` tokens) in
         ``<50 us``.
      3. If EVERY active request hits PLD (and is sampling-eligible), bypasses DSpark
         completely (``used_dspark=False``).
      4. Otherwise invokes ``fallback_fn`` (DSpark neural draft) and optionally splices
         high-confidence PLD continuations for hitting requests.
    """

    def __init__(self, config: PLDConfig | None = None) -> None:
        self.config = config if config is not None else PLDConfig.from_env()
        self._states: OrderedDict[Any, _RequestPLDState] = OrderedDict()
        self.stats = PLDDrafterStats()

    def host_ram_bytes(self) -> int:
        return sum(st.estimated_bytes() for st in self._states.values())

    def num_active_requests(self) -> int:
        return len(self._states)

    def _get_or_create_state(self, req_id: Any) -> _RequestPLDState:
        st = self._states.get(req_id)
        if st is not None:
            self._states.move_to_end(req_id)
            return st
        st = _RequestPLDState(req_id, self.config)
        self._states[req_id] = st
        self._enforce_ram_budget(keep_req_id=req_id)
        return st

    def _enforce_ram_budget(self, keep_req_id: Any = None) -> None:
        limit = self.config.max_host_bytes
        if len(self._states) <= 1:
            return
        total = self.host_ram_bytes()
        while total > limit and len(self._states) > 1:
            oldest_key = next(iter(self._states))
            if oldest_key == keep_req_id:
                break
            removed = self._states.pop(oldest_key)
            total -= removed.estimated_bytes()
            self.stats.evicted_requests += 1

    def ingest_tokens(self, req_id: Any, tokens: Sequence[int] | np.ndarray) -> None:
        """Append prompt or committed tokens for ``req_id`` into its suffix ring."""
        st = self._get_or_create_state(req_id)
        st.index.append_tokens(tokens)
        self._enforce_ram_budget(keep_req_id=req_id)

    def finish_requests(self, req_ids: Sequence[Any]) -> None:
        """Release per-request state when requests complete or abort."""
        for rid in req_ids:
            self._states.pop(rid, None)

    def observe_verification(
        self,
        req_ids: Sequence[Any],
        accepted_counts: Sequence[int] | np.ndarray,
        used_pld_mask: Sequence[bool] | np.ndarray | None = None,
        actual_first_rejected: Sequence[int | None] | None = None,
    ) -> None:
        """Update per-request adaptive gate, edit cursor, and rename learner after verify."""
        for i, rid in enumerate(req_ids):
            st = self._states.get(rid)
            if st is None:
                continue
            acc = int(accepted_counts[i])
            was_pld = (
                bool(used_pld_mask[i])
                if used_pld_mask is not None
                else st.gate.last_used_pld
            )
            st.gate.observe(acc, used_pld=was_pld)
            if was_pld:
                self.stats.pld_tokens_accepted += max(0, acc)
                if acc >= 2 and st.last_match_src_pos >= 0:
                    st.edit_cursor = st.last_match_src_pos + 1 + acc
                elif acc == 0:
                    # Check if a single-token substitution happened at position 0.
                    if (
                        actual_first_rejected is not None
                        and actual_first_rejected[i] is not None
                        and len(st.last_proposed) > 0
                    ):
                        st.rewrite.observe_pair(st.last_proposed[0], int(actual_first_rejected[i]))
                    if st.gate.cooldown > 0:
                        st.edit_cursor = -1
                if (
                    actual_first_rejected is not None
                    and actual_first_rejected[i] is not None
                    and 0 < acc < len(st.last_proposed)
                ):
                    st.rewrite.observe_pair(st.last_proposed[acc], int(actual_first_rejected[i]))

    def _lookup_one(
        self,
        st: _RequestPLDState,
        pending_token: int,
        k: int,
        eligible: bool,
    ) -> SuffixMatch:
        if not eligible or k <= 0:
            return SuffixMatch(found=False)

        cfg = self.config
        eff_k = min(int(k), cfg.max_draft_k)
        match = st.index.find(
            pending_token=int(pending_token),
            k=eff_k,
            edit_cursor=st.edit_cursor,
            edit_window_back=cfg.edit_window_back,
            edit_window_ahead=cfg.edit_window_ahead,
        )
        if not match.found:
            return match

        if not st.gate.allow(match.match_len, cfg.strong_match_len):
            return SuffixMatch(found=False)

        cont = match.continuation
        from_rewrite = False
        if match.from_edit_window and st.rewrite.is_confident:
            rewritten = st.rewrite.apply(cont)
            if rewritten != cont:
                cont = rewritten
                from_rewrite = True

        return SuffixMatch(
            found=True,
            match_len=match.match_len,
            src_pos=match.src_pos,
            continuation=cont,
            from_edit_window=match.from_edit_window,
            from_rewrite=from_rewrite,
        )

    def try_draft_batch(
        self,
        req_ids: Sequence[Any],
        new_tokens_per_req: Sequence[Sequence[int] | np.ndarray] | None,
        pending_tokens: Sequence[int] | np.ndarray,
        num_draft_tokens: int,
        *,
        sampling_metas: Sequence[Any] | None = None,
        fallback_fn: Callable[[], np.ndarray] | None = None,
    ) -> PLDBatchResult:
        """Attempt zero-cost PLD drafting for a batch before calling DSpark ``fallback_fn``.

        Args:
          req_ids: Request identifiers for the ``B`` active decode rows.
          new_tokens_per_req: Newly committed tokens since the previous step (excluding
            ``pending_tokens[i]``), or ``None`` if caller already invoked ``ingest_tokens``.
          pending_tokens: Current anchor token ID for each request (length ``B``).
          num_draft_tokens: Requested draft width ``k`` (typically 5..7 for DSpark).
          sampling_metas: Optional per-request objects/dicts exposing ``temperature``,
            ``top_p``, ``top_k`` for eligibility checks.
          fallback_fn: Optional zero-arg callable invoking DSpark neural drafting and
            returning a ``[B, k]`` array (or tensor) of draft token IDs when PLD misses.

        Returns:
          ``PLDBatchResult`` with ``draft_tokens: [B, k] int32``, ``hit_mask``,
          ``match_lens``, ``used_dspark``, and ``lookup_us``.
        """
        t0 = time.perf_counter_ns()
        batch_size = len(req_ids)
        k = int(num_draft_tokens)
        drafts = np.full((batch_size, k), -1, dtype=np.int32)
        hit_mask = np.zeros((batch_size,), dtype=np.bool_)
        match_lens = np.zeros((batch_size,), dtype=np.int32)

        if batch_size == 0 or k <= 0:
            elapsed_ns = time.perf_counter_ns() - t0
            return PLDBatchResult(
                draft_tokens=drafts,
                hit_mask=hit_mask,
                match_lens=match_lens,
                used_dspark=False,
                lookup_us=elapsed_ns / 1000.0,
            )

        cfg = self.config
        matches: list[SuffixMatch] = []
        states: list[_RequestPLDState] = []

        for i, rid in enumerate(req_ids):
            st = self._get_or_create_state(rid)
            if new_tokens_per_req is not None and new_tokens_per_req[i] is not None:
                st.index.append_tokens(new_tokens_per_req[i])
            eligible = True
            if sampling_metas is not None and sampling_metas[i] is not None:
                sm = sampling_metas[i]
                if isinstance(sm, dict):
                    temp = float(sm.get("temperature", 0.0))
                    top_p = float(sm.get("top_p", 1.0))
                    top_k = int(sm.get("top_k", 0))
                else:
                    temp = float(getattr(sm, "temperature", 0.0))
                    top_p = float(getattr(sm, "top_p", 1.0))
                    top_k = int(getattr(sm, "top_k", 0))
                eligible = is_sampling_eligible(
                    temp, top_p, top_k, greedy_only=cfg.greedy_only
                )

            pend = int(pending_tokens[i])
            match = self._lookup_one(st, pend, k, eligible)
            states.append(st)
            matches.append(match)

            if match.found and len(match.continuation) > 0:
                take = min(k, len(match.continuation))
                drafts[i, :take] = match.continuation[:take]
                hit_mask[i] = True
                match_lens[i] = match.match_len
                st.last_match_src_pos = match.src_pos
                st.last_proposed = match.continuation[:take]
                st.gate.last_used_pld = True
                self.stats.pld_req_hits += 1
                self.stats.pld_tokens_proposed += take
                if match.from_rewrite:
                    self.stats.pld_rewrite_hits += 1
            else:
                st.last_proposed = ()
                st.gate.last_used_pld = False
                self.stats.pld_req_misses += 1

        self._enforce_ram_budget()
        elapsed_ns = time.perf_counter_ns() - t0
        self.stats.total_steps += 1
        self.stats.total_lookup_ns += elapsed_ns

        # Full bypass iff EVERY request hit PLD with full k tokens (no -1 holes when
        # bypassing DSpark's fixed-width verification batch). When fallback_fn is None
        # (standalone PLD mode), accept any valid >=1-token hit cleanly.
        min_bypass_len = k if fallback_fn is not None else 1
        all_hit = bool(hit_mask.all()) and all(
            len(m.continuation) >= min_bypass_len for m in matches
        )
        if all_hit:
            self.stats.pld_full_bypass_steps += 1
            return PLDBatchResult(
                draft_tokens=drafts,
                hit_mask=hit_mask,
                match_lens=match_lens,
                used_dspark=False,
                lookup_us=elapsed_ns / 1000.0,
            )

        used_dspark = False
        if fallback_fn is not None:
            neural_raw = fallback_fn()
            used_dspark = True
            self.stats.dspark_fallback_steps += 1
            if hasattr(neural_raw, "detach"):
                neural_np = neural_raw.detach().cpu().numpy().astype(np.int32, copy=False)
            elif hasattr(neural_raw, "numpy"):
                neural_np = np.asarray(neural_raw.numpy(), dtype=np.int32)
            else:
                neural_np = np.asarray(neural_raw, dtype=np.int32)

            if neural_np.shape != (batch_size, k):
                raise ValueError(
                    f"DSpark fallback_fn returned shape {neural_np.shape}, expected {(batch_size, k)}"
                )

            if cfg.partial_splice:
                # Keep strong PLD hits (full k or strong match), fill misses/tails from DSpark!
                for i in range(batch_size):
                    if hit_mask[i]:
                        cont_len = len(matches[i].continuation)
                        if cont_len < k:
                            drafts[i, cont_len:k] = neural_np[i, cont_len:k]
                    else:
                        drafts[i] = neural_np[i]
            else:
                drafts = neural_np.copy()
                hit_mask[:] = False
                match_lens[:] = 0
                for st in states:
                    st.gate.last_used_pld = False

        return PLDBatchResult(
            draft_tokens=drafts,
            hit_mask=hit_mask,
            match_lens=match_lens,
            used_dspark=used_dspark,
            lookup_us=elapsed_ns / 1000.0,
        )


def maybe_create_pld_drafter(vllm_config: Any = None) -> HybridPLDDrafter | None:
    """Create a ``HybridPLDDrafter`` iff ``VLLM_DSV41_PLD_ENABLED=1`` (else ``None``)."""
    if not pld_enabled():
        return None
    cfg = PLDConfig.from_env()
    if vllm_config is not None:
        spec = getattr(vllm_config, "speculative_config", None)
        if spec is not None:
            k = int(getattr(spec, "num_speculative_tokens", 0) or 0)
            if k > 0:
                cfg = dataclasses.replace(cfg, max_draft_k=min(cfg.max_draft_k, max(k, 5)))
    drafter = HybridPLDDrafter(cfg)
    log_fn = getattr(logger, "info_once", logger.info)
    log_fn(
        "DSV4.1 Hybrid PLD edit-copy drafter enabled (VLLM_DSV41_PLD_ENABLED=1): "
        "ngram=%d..%d, max_k=%d, ring=%d, max_ram=%d MiB, greedy_only=%s",
        cfg.min_ngram,
        cfg.max_ngram,
        cfg.max_draft_k,
        cfg.ring_capacity,
        cfg.max_host_bytes // (1024 * 1024),
        cfg.greedy_only,
    )
    return drafter
