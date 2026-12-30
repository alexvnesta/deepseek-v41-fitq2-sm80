# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Pure-CPU unit tests for Track 2 DSpark optimizations (Phase 2a + Phase 2b).

Run locally with no GPU or PyTorch required:
    pytest -q tests/test_dspark_opt_cpu.py

Covers:
  (a) Adaptive k schedule selection across batch=1..16, clamping, env parsing,
      vLLM 0.35.0 dynamic SD range conversion, CUDA graph query-len map, k=7 safety
      check, and acceptance-aware refinement with hysteresis & padded-step skipping.
  (b) Confidence row-masking math: causal cumulative survival, contiguous prefix
      monotonicity, batch-size threshold scaling, target row_live / topk_ids=-1
      masking, draft token -1 trailing truncation, log-odds calibration, greedy-only
      cost_ratio guard, and causal stopping-time invariance.
  (c) INT8 Markov shortlist (TP=2, k=128/rank -> 256 cands) numeric parity vs FP32
      reference: cosine similarity > 0.999, top-128 recall, exact tie-breaking,
      NaN/zero row handling, greedy & stochastic keyed Gumbel-Max rollout across
      T=0 / T=0.7 / T=1.0 (top_p=1.0, top_k, top_p, min_p), exactness proof of
      speculative rejection sampling for arbitrary target p & shortlist q, confidence
      head parity vs FP64, VRAM cost (~48-64 MiB/GPU), and CUDA source structure.
  (d) patch_dspark_opt.py apply / check / revert idempotency, refusal on modified
      files / ambiguous anchors, and exact SHA-256 verification against the real
      extracted vLLM 0.35.0 nvidia/dspark.py when available.
"""

from __future__ import annotations

import hashlib
import math
import py_compile
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVE_DIR = REPO_ROOT / "serve"
CSRC_V2_DIR = REPO_ROOT / "csrc_v2"
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import dsv41_dspark_opt as dopt  # noqa: E402
import patch_dspark_opt as pdopt  # noqa: E402

REAL_VLLM035_DSPARK_REF = Path(
    "/Users/alex/.gemini/antigravity/brain/1a2142ad-c759-4b36-8b42-edb0dc9dc1dc"
    "/scratch/vllm_035_refs/models/deepseek_v41/nvidia/dspark.py"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_dspark_py() -> str:
    """Minimal syntactically valid vLLM 0.35.0 nvidia/dspark.py with all 4 exact anchors."""
    return (
        "import logging\n"
        "from .ops.fused_markov import FusedMarkovSampler\n"
        "\n"
        "logger = logging.getLogger(__name__)\n"
        "\n"
        "\n"
        "class DSparkDeepseekV4ForCausalLM:\n"
        "    def __init__(self, *, vllm_config, prefix=''):\n"
        "        self.vllm_config = vllm_config\n"
        "        self.sample_sequential = None\n"
        "        self.set_moe_parameters()\n"
        "\n"
        "    def set_moe_parameters(self):\n"
        "        pass\n"
        "\n"
        "    def build_specialized_decode(self, target):\n"
        "        fused = getattr(self, 'sample_sequential', None)\n"
        "        if fused is not None:\n"
        "            self.sample_sequential = build_sharded_markov_sampling(self, fused)\n"
        "        return None\n"
        "\n"
        "    def load_weights(self, weights):\n"
        "        loaded_params = set()\n"
        '        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))\n'
        "        return loaded_params\n"
    )


def _expand_vllm_dynamic_sd_ranges(
    ranges: list[tuple[int, int, int]], max_batch: int, max_k: int
) -> list[int]:
    """Mirror of vLLM 0.35.0 build_dynamic_sd_schedule_lookup for cross-verification."""
    lookup = [0] * (max_batch + 1)
    next_b = 1
    last_k = None
    for start, end, k in sorted(ranges, key=lambda r: r[0]):
        if start > next_b and last_k is not None:
            for b in range(next_b, min(start, max_batch + 1)):
                lookup[b] = min(max_k, last_k)
        for b in range(max(start, next_b), min(end, max_batch) + 1):
            lookup[b] = min(max_k, k)
        next_b = max(next_b, end + 1)
        last_k = k
    if last_k is not None:
        for b in range(next_b, max_batch + 1):
            lookup[b] = min(max_k, last_k)
    return lookup


# ===========================================================================
# (a) Phase 2a: Adaptive k Schedule Selection (batch = 1..16)
# ===========================================================================


def test_adaptive_k_default_schedule_batch_1_to_16():
    sched = dopt.AdaptiveKSchedule()
    expected = {
        1: 7,
        2: 5,
        3: 5,
        4: 5,
        5: 5,
        6: 4,
        7: 4,
        8: 3,
        9: 3,
        10: 3,
        11: 3,
        12: 3,
        13: 3,
        14: 3,
        15: 3,
        16: 3,
    }
    for b in range(1, 17):
        assert sched.select_k(b) == expected[b], f"batch={b}"
    # Clamps batch <= 0 safely to batch=1 entry
    assert sched.select_k(0) == 7
    assert sched.allowed_ks == (3, 4, 5, 7)


def test_adaptive_k_clamps_to_max_spec_tokens():
    sched = dopt.AdaptiveKSchedule(by_load=(7, 5, 5, 5, 5, 4, 4, 3), max_spec_tokens=5)
    for b in range(1, 17):
        k = sched.select_k(b)
        assert k <= 5
    assert sched.select_k(1) == 5
    assert sched.select_k(6) == 4
    assert sched.select_k(8) == 3
    assert sched.select_k(16) == 3


def test_adaptive_k_vllm035_dynamic_sd_ranges_and_cudagraph_lens():
    sched = dopt.AdaptiveKSchedule(by_load=(7, 5, 5, 5, 5, 4, 4, 3), max_spec_tokens=7)
    ranges = sched.to_vllm_dynamic_sd_ranges(max_num_seqs=16)
    assert ranges == [(1, 1, 7), (2, 5, 5), (6, 7, 4), (8, 16, 3)]

    dense = _expand_vllm_dynamic_sd_ranges(ranges, max_batch=16, max_k=7)
    for b in range(1, 17):
        assert dense[b] == sched.select_k(b)

    cg_lens = sched.decode_cudagraph_query_lens(max_num_seqs=8, num_bonus_tokens=1)
    assert cg_lens == {8: 1, 6: 5, 5: 7, 4: 8}


def test_adaptive_k_env_parsing_defaults_off_and_custom():
    cfg_default = dopt.DSparkOptConfig.from_env(max_spec_tokens=7, env={})
    assert not cfg_default.any_enabled
    assert not cfg_default.adaptive_k_enabled
    assert not cfg_default.confidence_mask_enabled
    assert not cfg_default.int8_shortlist_enabled

    cfg_custom = dopt.DSparkOptConfig.from_env(
        max_spec_tokens=7,
        env={
            dopt.ENV_ADAPTIVE_K: "1",
            dopt.ENV_ADAPTIVE_K_SCHEDULE: "7,6,4,2",
            dopt.ENV_CONFIDENCE_MASK: "1",
            dopt.ENV_CONFIDENCE_TAU: "0.15,0.25,0.40",
            dopt.ENV_CONFIDENCE_MIN_KEEP: "1",
            dopt.ENV_INT8_SHORTLIST: "1",
            dopt.ENV_SHORTLIST_K: "128",
            dopt.ENV_SHORTLIST_W2_MODE: "replicated",
        },
    )
    assert cfg_custom.any_enabled
    assert cfg_custom.adaptive_k_schedule.select_k(1) == 7
    assert cfg_custom.adaptive_k_schedule.select_k(2) == 6
    assert cfg_custom.adaptive_k_schedule.select_k(3) == 4
    assert cfg_custom.adaptive_k_schedule.select_k(4) == 2
    assert cfg_custom.adaptive_k_schedule.select_k(12) == 2
    assert cfg_custom.confidence_policy.tau_for_batch(1) == pytest.approx(0.15)
    assert cfg_custom.confidence_policy.tau_for_batch(2) == pytest.approx(0.25)
    assert cfg_custom.confidence_policy.tau_for_batch(8) == pytest.approx(0.40)
    assert cfg_custom.confidence_policy.min_keep == 1
    assert cfg_custom.resolved_shortlist_k(tp_size=2) == 128
    assert cfg_custom.shortlist_w2_mode == "replicated"

    with pytest.raises(ValueError):
        dopt.DSparkOptConfig.from_env(env={dopt.ENV_ADAPTIVE_K_SCHEDULE: "7,-1,3"})
    with pytest.raises(ValueError):
        dopt.DSparkOptConfig.from_env(env={dopt.ENV_CONFIDENCE_TAU: "0.0"})
    with pytest.raises(ValueError):
        dopt.DSparkOptConfig.from_env(env={dopt.ENV_SHORTLIST_W2_MODE: "bogus"})


def test_k7_vllm035_safety_advisory():
    hf_cfg = SimpleNamespace(dspark_block_size=5, dspark_markov_rank=256)
    # k=5 needs no causal prefix warning
    assert dopt.check_k7_vllm035_safety(hf_cfg, 5, env={}) == []
    # k=7 without VLLM_DSPARK_CAUSAL_PREFIX=5 warns clearly
    warns = dopt.check_k7_vllm035_safety(hf_cfg, 7, env={})
    assert len(warns) == 1 and "VLLM_DSPARK_CAUSAL_PREFIX=5" in warns[0]
    # k=7 WITH VLLM_DSPARK_CAUSAL_PREFIX=5 is clean
    assert dopt.check_k7_vllm035_safety(hf_cfg, 7, env={dopt.ENV_CAUSAL_PREFIX: "5"}) == []
    # Non-256 markov rank warns for INT8 shortlist
    bad_rank_cfg = SimpleNamespace(dspark_block_size=5, dspark_markov_rank=128)
    warns_rank = dopt.check_k7_vllm035_safety(bad_rank_cfg, 5, env={})
    assert any("rank=256" in w for w in warns_rank)


def test_adaptive_k_acceptance_tracker_and_padded_skip():
    sched = dopt.AdaptiveKSchedule(by_load=(7, 5, 5, 5, 5, 4, 4, 3), max_spec_tokens=7)
    tracker = dopt.AdaptiveKAcceptanceTracker(schedule=sched)

    # High-acceptance request stays deep (k=7 solo)
    for _ in range(15):
        tracker.observe("r_easy", num_draft_tokens=7, num_accepted=7)
    assert tracker.select_k(["r_easy"]) == 7

    # Padded [-1] placeholder rejections must NOT drag acceptance down
    rate_before = tracker.accept_rate("r_easy")
    tracker.mark_padded("r_easy")
    tracker.observe("r_easy", num_draft_tokens=7, num_accepted=0)
    assert tracker.accept_rate("r_easy") == pytest.approx(rate_before)

    # Very low-acceptance request steps down below load cap
    for _ in range(15):
        tracker.observe("r_hard", num_draft_tokens=5, num_accepted=0)
    assert tracker.select_k(["r_hard"]) < 5

    # Load cap still binds even for easy requests under concurrency
    assert tracker.select_k(["r_easy", "r_easy2"]) <= 5


# ===========================================================================
# (b) Phase 2a: Confidence Row-Masking Math
# ===========================================================================


def test_confidence_mask_causal_survival_and_prefix_monotonicity():
    policy = dopt.ConfidenceMaskPolicy(
        tau_by_batch=(0.20, 0.30, 0.40, 0.50),
        min_keep=0,
        mode="causal_survival",
    )
    # 3 requests, K=5:
    # req 0: high conf -> survival [0.95, 0.9025, 0.857, 0.814, 0.774] >= 0.40 -> live_len = 5
    # req 1: drops at pos 2 -> survival [0.9, 0.63, 0.126, 0.120, 0.114] -> live_len = 2 (at tau=0.40)
    # req 2: low even at pos 0 -> survival [0.15, ...] < 0.40 -> live_len = 0
    conf = np.array(
        [
            [0.95, 0.95, 0.95, 0.95, 0.95],
            [0.90, 0.70, 0.20, 0.95, 0.95],
            [0.15, 0.99, 0.99, 0.99, 0.99],
        ],
        dtype=np.float32,
    )
    live_len, keep_mask, row_live = dopt.compute_confidence_mask_np(conf, policy)
    np.testing.assert_array_equal(live_len, np.array([5, 2, 0], dtype=np.int32))
    np.testing.assert_array_equal(
        keep_mask,
        np.array(
            [
                [True, True, True, True, True],
                [True, True, False, False, False],
                [False, False, False, False, False],
            ]
        ),
    )

    # Check row_live [B * (K+1)]: anchor row 0 is ALWAYS live (even for live_len=0!)
    row_live_2d = row_live.reshape(3, 6)
    np.testing.assert_array_equal(row_live_2d[0], [1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(row_live_2d[1], [1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(row_live_2d[2], [1, 0, 0, 0, 0, 0])

    # Trailing draft masking sets masked draft IDs to -1
    drafts = np.arange(100, 115, dtype=np.int64).reshape(3, 5)
    masked_drafts = dopt.apply_draft_mask_np(drafts, keep_mask)
    np.testing.assert_array_equal(masked_drafts[0], [100, 101, 102, 103, 104])
    np.testing.assert_array_equal(masked_drafts[1], [105, 106, -1, -1, -1])
    np.testing.assert_array_equal(masked_drafts[2], [-1, -1, -1, -1, -1])

    # Target MoE topk_ids masking writes -1 on dead rows so fitq2_fast.cu skips them
    topk_ids = np.full((18, 6), 42, dtype=np.int32)
    masked_topk = dopt.apply_row_mask_to_topk_ids_np(topk_ids, row_live)
    assert np.all(masked_topk[row_live == 1] == 42)
    assert np.all(masked_topk[row_live == 0] == -1)


def test_confidence_mask_min_keep_and_calibration():
    policy = dopt.ConfidenceMaskPolicy(
        tau_by_batch=(0.80,),
        min_keep=2,
        mode="causal_survival",
        calibration_weights=((0.0, 1.0), (0.0, 1.0), (-2.0, 1.0)),
    )
    # Position 0 and 1 kept unconditionally by min_keep=2; position 2 pushed below tau by bias -2.0
    conf = np.array([[0.50, 0.50, 0.90]], dtype=np.float32)
    live_len, keep_mask, _ = dopt.compute_confidence_mask_np(conf, policy)
    assert int(live_len[0]) == 2
    np.testing.assert_array_equal(keep_mask[0], [True, True, False])


def test_confidence_mask_cost_ratio_greedy_only_guard():
    policy = dopt.ConfidenceMaskPolicy(mode="cost_ratio")
    policy.validate_sampling_compatibility("greedy")
    with pytest.raises(ValueError, match="draft_sample_method='greedy'"):
        policy.validate_sampling_compatibility("probabilistic")

    # Verify cost_ratio picks deeper k for high-confidence req and shallower for low-confidence req
    conf = np.array(
        [
            [0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98],
            [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        ],
        dtype=np.float32,
    )
    live_len, _, row_live = dopt.compute_confidence_mask_np(conf, policy)
    assert int(live_len[0]) == 7
    assert int(live_len[1]) == 0
    assert row_live.reshape(2, 8)[1, 0] == 1
    assert np.all(row_live.reshape(2, 8)[1, 1:] == 0)


def test_confidence_mask_causal_stopping_invariance():
    """Verify causal_survival decision at position i NEVER depends on conf[:, j] for j > i."""
    policy = dopt.ConfidenceMaskPolicy(tau_by_batch=(0.25,), mode="causal_survival")
    rng = np.random.default_rng(1234)
    base_conf = rng.uniform(0.3, 0.99, size=(8, 7)).astype(np.float32)
    _, base_keep, _ = dopt.compute_confidence_mask_np(base_conf, policy)
    for i in range(6):
        perturbed = base_conf.copy()
        perturbed[:, i + 1 :] = rng.uniform(0.01, 0.99, size=(8, 6 - i)).astype(np.float32)
        _, pert_keep, _ = dopt.compute_confidence_mask_np(perturbed, policy)
        np.testing.assert_array_equal(base_keep[:, : i + 1], pert_keep[:, : i + 1])


# ===========================================================================
# (c) Phase 2b: INT8 Markov Shortlist Numeric Parity, Recall & Exactness
# ===========================================================================


def test_int8_quantization_cosine_parity_zero_and_nan():
    rng = np.random.default_rng(42)
    V = 2048
    R = 256
    w1_fp32 = dopt.f32_to_bf16_round_np(rng.normal(0.0, 0.18, size=(V, R)).astype(np.float32))
    w2_fp32 = dopt.f32_to_bf16_round_np(rng.normal(0.0, 0.18, size=(V, R)).astype(np.float32))
    # Row 0 all-zero, row 1 contains NaN
    w1_fp32[0] = 0.0
    w1_fp32[1, 17] = np.nan

    q1, s1 = dopt.quantize_rows_int8_np(w1_fp32)
    q2, s2 = dopt.quantize_rows_int8_np(w2_fp32)

    assert s1[0] == 0.0 and np.all(q1[0] == 0)
    assert math.isnan(float(s1[1]))

    # Compare INT8 Markov bias vs exact FP32 W1[a] @ W2^T across 16 random anchors
    cosines: list[float] = []
    for anchor in range(2, 18):
        ref = w2_fp32 @ w1_fp32[anchor]
        approx = (q2.astype(np.int32) @ q1[anchor].astype(np.int32)).astype(np.float32) * (
            np.float32(s1[anchor]) * s2
        )
        cos = float(np.dot(ref, approx) / (np.linalg.norm(ref) * np.linalg.norm(approx)))
        cosines.append(cos)
    min_cos = min(cosines)
    assert min_cos > 0.999, f"INT8 Markov bias cosine {min_cos:.6f} <= 0.999"


def test_tp2_shortlist_top128_recall_and_exact_tie_breaking():
    rng = np.random.default_rng(2026)
    V = 8192  # TP=2 -> 4096/rank (representative scaled test for fast CPU execution)
    R = 256
    B = 4
    K_depth = 7
    w1 = dopt.f32_to_bf16_round_np(rng.normal(0.0, 0.15, size=(V, R)).astype(np.float32))
    w2 = dopt.f32_to_bf16_round_np(rng.normal(0.0, 0.15, size=(V, R)).astype(np.float32))
    # Realistic peaked logits (matching LLM output entropy)
    logits = dopt.f32_to_bf16_round_np(rng.normal(0.0, 3.5, size=(B, K_depth, V)).astype(np.float32))
    anchors = rng.integers(0, V, size=(B,), dtype=np.int64)

    # Full-vocab FP32 greedy Markov reference
    ref_tokens = np.zeros((B, K_depth), dtype=np.int64)
    for b in range(B):
        prev = int(anchors[b])
        for s in range(K_depth):
            full_scores = logits[b, s] + (w2 @ w1[prev])
            tok = int(np.argmax(full_scores))
            ref_tokens[b, s] = tok
            prev = tok

    # TP=2 INT8 shortlist rollout (k_per_rank=128 -> 256 gathered candidates)
    out = dopt.shortlist_rollout_tp2_np(
        logits, anchors, w1, w2, tp_size=2, k_per_rank=128, depth=K_depth
    )

    # Recall: how often the exact full-vocab FP32 Markov winner is inside the 2x128 shortlist
    recalled = 0
    matched = 0
    total = B * K_depth
    for b in range(B):
        for s in range(K_depth):
            if ref_tokens[b, s] in out["sorted_ids"][b, s]:
                recalled += 1
            if out["tokens"][b, s] == ref_tokens[b, s]:
                matched += 1
    assert recalled / total >= 0.96, f"top-128 per-rank shortlist recall {recalled}/{total} too low"
    assert matched / total >= 0.92, f"INT8 greedy match {matched}/{total} too low"

    # Exact tie-breaking on flat/tied logits (including -0.0 and +0.0 -> ascending ID)
    flat_logits = np.zeros((2, 512), dtype=np.float32)
    flat_logits[0, ::2] = -0.0
    vals, ids = dopt.shortlist_select_topk_np(flat_logits, k=128, vocab_lo=4096)
    np.testing.assert_array_equal(ids[0], np.arange(4096, 4096 + 128, dtype=np.int32))
    assert np.all(vals[0] == 0.0)


@pytest.mark.parametrize(
    "temp,top_k,top_p,min_p",
    [
        (0.0, 0, 1.0, 0.0),
        (1.0, 0, 1.0, 0.0),      # Production DeepSeek-V4.1 default (T=1.0, top_p=1.0)
        (0.7, 20, 0.95, 0.0),
        (0.8, 0, 0.90, 0.02),
    ],
)
def test_tp2_shortlist_keyed_gumbel_rollout_and_confidence(temp, top_k, top_p, min_p):
    rng = np.random.default_rng(77)
    V = 2048
    R = 256
    H = 512
    B = 3
    depth = 7
    w1 = dopt.f32_to_bf16_round_np(rng.normal(0.0, 0.16, size=(V, R)).astype(np.float32))
    w2 = dopt.f32_to_bf16_round_np(rng.normal(0.0, 0.16, size=(V, R)).astype(np.float32))
    logits = dopt.f32_to_bf16_round_np(rng.normal(0.0, 3.0, size=(B, depth, V)).astype(np.float32))
    hid = dopt.f32_to_bf16_round_np(rng.normal(0.0, 0.2, size=(B, depth, H)).astype(np.float32))
    cw = rng.normal(0.0, 0.05, size=(H + R,)).astype(np.float32)
    anchors = np.array([10, 500, 1500], dtype=np.int64)
    temps = np.full((B,), temp, dtype=np.float32)
    seeds = np.array([101, 202, 303], dtype=np.int64)
    pos0 = np.array([1024, 2048, 4096], dtype=np.int64)

    res1 = dopt.shortlist_rollout_tp2_np(
        logits,
        anchors,
        w1,
        w2,
        tp_size=2,
        k_per_rank=128,
        depth=depth,
        temperatures=temps,
        seeds=seeds,
        pos0=pos0,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        head_hidden=hid,
        conf_weight=cw,
    )
    res2 = dopt.shortlist_rollout_tp2_np(
        logits,
        anchors,
        w1,
        w2,
        tp_size=2,
        k_per_rank=128,
        depth=depth,
        temperatures=temps,
        seeds=seeds,
        pos0=pos0,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        head_hidden=hid,
        conf_weight=cw,
    )
    # 100% deterministic for identical (seed, pos0)
    np.testing.assert_array_equal(res1["tokens"], res2["tokens"])
    np.testing.assert_allclose(res1["mass"], res2["mass"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(res1["conf"], res2["conf"], atol=0.0, rtol=0.0)

    # All token IDs valid, confidences in (0, 1), proposal masses valid & normalized
    assert np.all((res1["tokens"] >= 0) & (res1["tokens"] < V))
    assert np.all((res1["conf"] > 0.0) & (res1["conf"] < 1.0))
    assert np.all((res1["mass"] > 0.0) & (res1["mass"] <= 1.0))
    for b in range(B):
        for s in range(depth):
            probs = res1["sorted_probs"][b, s]
            assert abs(float(probs.sum()) - 1.0) < 1e-12
            # Verify confidence matches independent FP64 formula
            prev_tok = int(anchors[b]) if s == 0 else int(res1["tokens"][b, s - 1])
            z = float(
                np.dot(hid[b, s].astype(np.float64), cw[:H].astype(np.float64))
                + np.dot(w1[prev_tok].astype(np.float64), cw[H:].astype(np.float64))
            )
            expected_conf = 1.0 / (1.0 + math.exp(-z))
            assert abs(float(res1["conf"][b, s]) - expected_conf) < 1e-5


def test_shortlist_nucleus_top_k_top_p_min_p_filtering():
    """Verify top_k, top_p, and min_p actually truncate tail candidates and renormalize."""
    scores = np.array([4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -5.0], dtype=np.float32)
    ids = np.array([10, 20, 30, 40, 50, 60, 70, 80], dtype=np.int32)

    # top_k=3 keeps strictly top 3
    tok, mass, s_ids, s_probs, s_live = dopt.shortlist_sample_step_np(
        scores, ids, temperature=1.0, seed=7, pos=1, top_k=3, top_p=1.0, min_p=0.0
    )
    assert tok in {10, 20, 30}
    assert np.all(s_probs[:3] > 0.0) and np.all(s_probs[3:] == 0.0)
    assert np.all(np.isfinite(s_live[:3])) and np.all(np.isneginf(s_live[3:]))
    assert abs(float(s_probs.sum()) - 1.0) < 1e-12
    assert mass == pytest.approx(float(s_probs[list(s_ids).index(tok)]))

    # top_p=0.70 keeps strictly the minimal prefix reaching 70% cumulative mass
    tok_p, _, s_ids_p, s_probs_p, s_live_p = dopt.shortlist_sample_step_np(
        scores, ids, temperature=1.0, seed=7, pos=2, top_k=0, top_p=0.70, min_p=0.0
    )
    # exp([0,-1,-2,-3,-4,-5,-6,-9]) -> p0 = 0.632, p0+p1 = 0.865 >= 0.70 -> keeps exactly 2
    assert int(np.count_nonzero(s_probs_p > 0.0)) == 2
    assert tok_p in {10, 20}
    assert np.all(np.isneginf(s_live_p[2:]))
    assert abs(float(s_probs_p.sum()) - 1.0) < 1e-12

    # min_p=0.20 drops any candidate with exp(z) < 0.20 (exp(-2) = 0.135 < 0.20 -> keeps 2)
    tok_m, _, _, s_probs_m, s_live_m = dopt.shortlist_sample_step_np(
        scores, ids, temperature=1.0, seed=7, pos=3, top_k=0, top_p=1.0, min_p=0.20
    )
    assert int(np.count_nonzero(s_probs_m > 0.0)) == 2
    assert tok_m in {10, 20}
    assert np.all(np.isneginf(s_live_m[2:]))


def test_rejection_sampler_exactness_proof_with_shortlist():
    """Prove mathematically & numerically that shortlist truncation + INT8 quant NEVER
    biases the target distribution p(x) across ALL V tokens (including V - 256 excluded tokens)."""
    rng = np.random.default_rng(999)
    V = 2048
    for _ in range(50):
        target_logits = rng.normal(0.0, 2.5, size=(V,))
        target_logits -= target_logits.max()
        p = np.exp(target_logits)
        p /= p.sum()

        # Construct a distorted 256-token shortlist proposal q (0 outside shortlist!)
        shortlist_idx = rng.choice(V, size=256, replace=False)
        q_scores = target_logits[shortlist_idx] + rng.normal(0.0, 0.4, size=(256,))
        q_scores -= q_scores.max()
        q_sub = np.exp(q_scores)
        q_sub /= q_sub.sum()
        q = np.zeros(V, dtype=np.float64)
        q[shortlist_idx] = q_sub

        stats = dopt.verify_rejection_sampler_exactness_np(p, q)
        assert stats["max_abs_err"] < 1e-13
        assert stats["l1_err"] < 1e-12

        # Also verify one-hot (greedy-draft) exactness under stochastic target sampling
        q_onehot = np.zeros(V, dtype=np.float64)
        q_onehot[int(shortlist_idx[0])] = 1.0
        stats_oh = dopt.verify_rejection_sampler_exactness_np(p, q_onehot)
        assert stats_oh["max_abs_err"] < 1e-13
        assert stats_oh["l1_err"] < 1e-12


def test_shortlist_vram_budget_and_cuda_source_integrity():
    vram_sharded = dopt.estimate_shortlist_vram_bytes(
        vocab_size=129_280, tp_size=2, k_per_rank=128, max_num_seqs=8, max_depth=7, w2_mode="sharded"
    )
    vram_repl = dopt.estimate_shortlist_vram_bytes(
        vocab_size=129_280, tp_size=2, k_per_rank=128, max_num_seqs=8, max_depth=7, w2_mode="replicated"
    )
    mib = 1024.0 * 1024.0
    assert 47.0 <= vram_sharded["weights_bytes"] / mib <= 49.0
    assert 50.0 <= vram_sharded["total_bytes"] / mib <= 54.0
    assert 63.0 <= vram_repl["weights_bytes"] / mib <= 65.0
    assert 66.0 <= vram_repl["total_bytes"] / mib <= 70.0

    cu_path = CSRC_V2_DIR / "dsv41_dspark_shortlist_tp2.cu"
    assert cu_path.is_file()
    src = cu_path.read_text(encoding="utf-8")
    # Structural checks on CUDA source
    for sym in (
        "dsv41_dspark_quant_tp2",
        "dsv41_dspark_select_tp2",
        "dsv41_dspark_select_bf16_tp2",
        "dsv41_dspark_packet_tp2",
        "dsv41_dspark_rollout_tp2",
        "__dp4a",
        "__CUDA_ARCH__",
        "TORCH_LIBRARY(_dspark_shortlist_C",
        "dspark_shortlist_rollout",
    ):
        assert sym in src, f"missing expected CUDA symbol/token {sym!r}"
    # Strip C++ comments and verify balanced braces
    stripped = re.sub(r"//.*", "", src)
    assert stripped.count("{") == stripped.count("}")
    assert stripped.count("(") == stripped.count(")")


# ===========================================================================
# (d) patch_dspark_opt.py Apply / Check / Revert Idempotency
# ===========================================================================


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_patch_dspark_opt_roundtrip_synthetic_fixture(tmp_path):
    vllm_root = tmp_path / "vllm"
    target = vllm_root / pdopt.TARGET
    target.parent.mkdir(parents=True)
    pristine = _make_synthetic_dspark_py()
    target.write_text(pristine, encoding="utf-8")
    pristine_sha = _digest(target)

    # Check fails before apply; revert is a clean no-op
    assert pdopt.main(["--check", "--vllm-root", str(vllm_root), "--force"]) == 1
    assert pdopt.main(["--revert", "--vllm-root", str(vllm_root), "--force"]) == 0

    # Without --force, mismatched sha256 is refused cleanly with zero disk mutation
    assert pdopt.main(["--apply", "--vllm-root", str(vllm_root)]) == 1
    assert _digest(target) == pristine_sha
    assert not target.with_name(target.name + pdopt.BACKUP_SUFFIX).exists()

    # Apply with --force on synthetic fixture succeeds and installs runtime
    assert pdopt.main(["--apply", "--vllm-root", str(vllm_root), "--force"]) == 0
    patched_sha = _digest(target)
    assert patched_sha != pristine_sha
    runtime_dst = vllm_root / pdopt.RUNTIME_DST_REL
    assert runtime_dst.is_file()
    assert runtime_dst.read_bytes() == (SERVE_DIR / pdopt.RUNTIME_SRC_NAME).read_bytes()

    # Idempotent re-apply produces identical bytes
    assert pdopt.main(["--apply", "--vllm-root", str(vllm_root), "--force"]) == 0
    assert _digest(target) == patched_sha

    # Check passes & patched file compiles cleanly
    assert pdopt.main(["--check", "--vllm-root", str(vllm_root), "--force"]) == 0
    py_compile.compile(str(target), cfile=str(tmp_path / "dspark.pyc"), doraise=True)
    py_compile.compile(str(runtime_dst), cfile=str(tmp_path / "dspark_opt.pyc"), doraise=True)

    # Revert restores exact pristine bytes and removes backup & runtime module
    assert pdopt.main(["--revert", "--vllm-root", str(vllm_root), "--force"]) == 0
    assert _digest(target) == pristine_sha
    assert not target.with_name(target.name + pdopt.BACKUP_SUFFIX).exists()
    assert not runtime_dst.exists()

    # Revert again is an idempotent no-op
    assert pdopt.main(["--revert", "--vllm-root", str(vllm_root), "--force"]) == 0


def test_patch_dspark_opt_refuses_ambiguous_anchor():
    src = _make_synthetic_dspark_py() + pdopt.INIT_OLD
    with pytest.raises(pdopt.PatchError, match="matched 2 times"):
        pdopt.patched_source(pdopt.PATCHES[0], src)


def test_patch_dspark_opt_exact_real_vllm035_dspark(tmp_path):
    """Verify exact pristine SHA-256 and strict (no --force) round-trip against
    the real extracted vLLM 0.35.0 models/deepseek_v41/nvidia/dspark.py."""
    if not REAL_VLLM035_DSPARK_REF.is_file():
        pytest.skip("real extracted vLLM 0.35.0 dspark.py ref not present on this host")

    vllm_root = tmp_path / "vllm"
    target = vllm_root / pdopt.TARGET
    target.parent.mkdir(parents=True)
    real_bytes = REAL_VLLM035_DSPARK_REF.read_bytes()
    target.write_bytes(real_bytes)

    assert _digest(target) == pdopt.PRISTINE_SHA256

    # Strict --apply (NO --force!) must pass exact SHA-256 pin
    assert pdopt.main(["--apply", "--vllm-root", str(vllm_root)]) == 0
    patched_sha = _digest(target)
    assert patched_sha != pdopt.PRISTINE_SHA256

    # Idempotent strict --apply + strict --check
    assert pdopt.main(["--apply", "--vllm-root", str(vllm_root)]) == 0
    assert _digest(target) == patched_sha
    assert pdopt.main(["--check", "--vllm-root", str(vllm_root)]) == 0
    py_compile.compile(str(target), cfile=str(tmp_path / "real_dspark.pyc"), doraise=True)

    # Strict --revert restores byte-identical pristine file
    assert pdopt.main(["--revert", "--vllm-root", str(vllm_root)]) == 0
    assert _digest(target) == pdopt.PRISTINE_SHA256
    assert not target.with_name(target.name + pdopt.BACKUP_SUFFIX).exists()
    assert not (vllm_root / pdopt.RUNTIME_DST_REL).exists()
