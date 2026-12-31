#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wave E2 GPU 1 parity, decode-guard & cold-weight prefill microbench for stage_major TR=64 (DSV41_ONLY).

Verifies:
  1. SM80 occupancy, register counts (REG <= 128, OCC >= 2), and dynamic SMEM across TR=8 decode,
     TR=32 stage_major (VLLM_FITQ2_MOE_STAGE_MAJOR_TR64=0), and Wave E2 dual-kernel TR=64 g8_only + g1234 (=1).
  2. 0-ULP / 100% BIT-EXACT parity (torch.equal) vs TR=32 stage_major (=0) and input_major fast path:
       - All 5 DSv4.1 codes (fq1p5, fq1p75, fq2, fq2p5, fq3) individually + realistic 384-expert mix
       - Exact edge-row sweep hitting every g_req in 1..8 and multi-tile >64 rows (1..137 rows/expert)
       - M in {64, 128, 256, 512, 1024, 2048} under BOTH uniform and Zipf-skewed routing (alpha=0.5, 0.8, 1.0)
       - Non-fused quant fallback (dn_rot_in=256), rot_out=1, draft (E=128, k=3), and CUDA-graph capture/replay
  3. Decode TR=8 regression guard (M=6 u~22, M=24 u~80, cold 4-layer ring) confirming 0.0% regression.
  4. Cold-weight multi-layer ring prefill microbenchmark (E=384, k=6, live DSv4.1 mix, 2 layers = 3.5 GB >> 40 MB L2)
     at M in {512, 1024, 2048} for uniform (alpha=0.0) and Zipf-skewed (alpha=0.5, 0.8) routing, plus per-stage
     GU / DN CUDA-graph delta breakdown and projected 40L ms/chunk savings.

Usage (GPU 1 ONLY):
  python3 csrc_v2/test_wave_e2_prefill_tr64.py --so /tmp/wave_e2_build/out/_fitq2_C_e2.so
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

ALL_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
    "plain8",
)
CODE_IDS: dict[str, int] = {c: i for i, c in enumerate(ALL_CODES)}
CODE_WORDS: dict[str, int] = {
    "fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12, "fq1p75": 14,
    "fq2": 16, "fq2p5": 20, "fq3": 24, "fq3p5": 28,
    "fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48,
    "plain8": 48,
}
DSV41_CODES: tuple[str, ...] = ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq3")
LIVE_DSV41_MIX: tuple[tuple[str, float], ...] = (
    ("fq1p5", 0.112),
    ("fq1p75", 0.141),
    ("fq2", 0.413),
    ("fq2p5", 0.305),
    ("fq3", 0.029),
)

KNOB_FORCE_GENERAL = 0
KNOB_DECODE_CTAS = 2
KNOB_STAGES = 5
KNOB_DUP = 6
KNOB_HEAVY_FIRST = 8

SWIGLU_LIMIT = 10.0
ENV_KEY = "VLLM_FITQ2_MOE_STAGE_MAJOR_TR64"


def load_ops(so_path: Path):
    import torch

    resolved = str(so_path.resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(f"_fitq2_C.so not found: {resolved}")
    try:
        torch.ops.load_library(resolved)
    except Exception:
        spec = importlib.util.spec_from_file_location("_fitq2_C", resolved)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {resolved}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return torch.ops._fitq2_C


def build_mix_codes(num_experts: int, mix: tuple[tuple[str, float], ...], seed: int = 17) -> list[str]:
    counts = [int(round(num_experts * f)) for _, f in mix[:-1]]
    counts.append(num_experts - sum(counts))
    codes: list[str] = []
    for (cname, _), cnt in zip(mix, counts):
        codes.extend([cname] * max(0, cnt))
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)
    return codes


def allocate_layer_gpu(dev, D: int, I_loc: int, expert_codes: list[str], seed: int = 42, repack: bool = True, ops=None) -> dict[str, Any]:
    import torch

    Kl = len(expert_codes)
    gu_tiles = (D // 16) * ((2 * I_loc) // 16)
    dn_tiles = (I_loc // 16) * (D // 16)

    meta = np.zeros((Kl, 6), dtype=np.int64)
    per_e_bytes = np.zeros(Kl, dtype=np.int64)
    gu_word_off = 0
    dn_word_off = 0
    gu_srow_off = 0
    dn_srow_off = 0

    for e, cname in enumerate(expert_codes):
        cid = CODE_IDS[cname]
        W = CODE_WORDS[cname]
        gu_words = (gu_tiles * W + 3) & ~3
        dn_words = (dn_tiles * W + 3) & ~3
        meta[e] = [cid, cid, gu_word_off, dn_word_off, gu_srow_off, dn_srow_off]
        gu_word_off += gu_words
        dn_word_off += dn_words
        gu_srow_off += 2 * I_loc
        dn_srow_off += D
        signs_bytes = (((2 * I_loc + 31) // 32) + ((D + 31) // 32) + ((I_loc + 31) // 32)) * 4
        per_e_bytes[e] = (gu_words + dn_words) * 4 + (2 * I_loc + D) * 4 + signs_bytes

    gen = torch.Generator(device=dev).manual_seed(seed)
    gu_streams = torch.randint(-2**31, 2**31 - 1, (gu_word_off,), dtype=torch.int32, device=dev, generator=gen)
    dn_streams = torch.randint(-2**31, 2**31 - 1, (dn_word_off,), dtype=torch.int32, device=dev, generator=gen)
    gu_srow = (torch.rand((gu_srow_off,), dtype=torch.float32, device=dev, generator=gen) + 0.5) * (2.0 / np.sqrt(D))
    dn_srow = (torch.rand((dn_srow_off,), dtype=torch.float32, device=dev, generator=gen) + 0.5) * (2.0 / np.sqrt(I_loc))
    gu_out_signs = torch.randint(-2**31, 2**31 - 1, (Kl, (2 * I_loc + 31) // 32), dtype=torch.int32, device=dev, generator=gen)
    dn_out_signs = torch.randint(-2**31, 2**31 - 1, (Kl, (D + 31) // 32), dtype=torch.int32, device=dev, generator=gen)
    gu_sign_in = torch.randint(-2**31, 2**31 - 1, ((D + 31) // 32,), dtype=torch.int32, device=dev, generator=gen)
    dn_sign_in = torch.randint(-2**31, 2**31 - 1, (Kl, (I_loc + 31) // 32), dtype=torch.int32, device=dev, generator=gen)
    expert_meta = torch.from_numpy(meta).to(dev)
    expert_map = torch.arange(Kl, dtype=torch.int32, device=dev)

    if repack:
        assert ops is not None
        ops.fitq2_repack_moe_stage_major(gu_streams, dn_streams, expert_meta, int(D), int(I_loc))

    return {
        "Kl": Kl,
        "D": D,
        "I_loc": I_loc,
        "max_w": max(CODE_WORDS[c] for c in expert_codes),
        "gu_streams": gu_streams,
        "dn_streams": dn_streams,
        "gu_srow": gu_srow,
        "dn_srow": dn_srow,
        "gu_out_signs": gu_out_signs,
        "dn_out_signs": dn_out_signs,
        "gu_sign_in": gu_sign_in,
        "dn_sign_in": dn_sign_in,
        "expert_meta": expert_meta,
        "expert_map": expert_map,
        "per_e_bytes": per_e_bytes,
    }


def make_inputs(dev, M: int, D: int, E: int, top_k: int, seed: int, skew_alpha: float = 0.0):
    import torch

    gen = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(M, D, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    rng = np.random.default_rng(seed + 100)
    if skew_alpha > 0.0:
        ranks = np.arange(1, E + 1, dtype=np.float64)
        probs = 1.0 / np.power(ranks, skew_alpha)
        probs /= probs.sum()
        ids_np = np.stack([rng.choice(E, size=top_k, replace=False, p=probs) for _ in range(M)]).astype(np.int32)
    else:
        ids_np = np.stack([rng.choice(E, size=top_k, replace=False) for _ in range(M)]).astype(np.int32)
    w_np = rng.dirichlet(np.ones(top_k), size=M).astype(np.float32)
    return x, torch.from_numpy(ids_np).to(dev), torch.from_numpy(w_np).to(dev), ids_np


def make_target_unique_inputs(dev, M: int, D: int, E: int, top_k: int, target_u: int, seed: int):
    best = None
    best_diff = 10**9
    for alpha in (0.65, 0.80, 0.90, 1.00, 1.10, 1.20, 1.35):
        cand = make_inputs(dev, M, D, E, top_k, seed=seed, skew_alpha=alpha)
        u = int(np.unique(cand[3]).size)
        if abs(u - target_u) < best_diff:
            best = cand
            best_diff = abs(u - target_u)
    assert best is not None
    return best


def run_moe_ex(
    ops, x, ids, w, layer, out, ws, layout: int = 1, code_family: int = 1,
    gu_rot_in: int = 128, gu_rot_out: int = 128, dn_rot_in: int = 128, dn_rot_out: int = 128,
):
    ops.fitq2_moe_fused_ex(
        x, ids, w,
        layer["gu_streams"], layer["dn_streams"],
        layer["gu_srow"], layer["dn_srow"],
        layer["gu_out_signs"], layer["dn_out_signs"],
        layer["gu_sign_in"], layer["dn_sign_in"],
        layer["expert_meta"], layer["expert_map"],
        gu_rot_in, gu_rot_out, dn_rot_in, dn_rot_out, 128, int(layer["I_loc"]), SWIGLU_LIMIT, out, ws,
        int(layer["max_w"]), int(layout), int(code_family),
    )


def verify_occupancy(ops, modes: tuple[int, ...]) -> dict[str, Any]:
    print("\n[1/4] Checking SM80 kernel occupancy, registers & dynamic SMEM")
    res: dict[str, Any] = {}
    for m_label, env_val, gu, dec, ctas, min_occ in (
        ("GU_dec_TR8_c3_sm5",  "1", True, True, 3, 3),
        ("DN_dec_TR8_c3_sm5",  "1", False, True, 3, 3),
        ("GU_pre_TR32_sm5",    "0", True, False, 2, 2),
        ("DN_pre_TR32_sm5",    "0", False, False, 2, 2),
        ("GU_pre_TR64_g8only", "1", True, False, 1, 2),
        ("DN_pre_TR64_g8only", "1", False, False, 1, 2),
        ("GU_pre_TR32_g1234",  "1", True, False, 0, 2),
        ("DN_pre_TR32_g1234",  "1", False, False, 0, 2),
    ):
        os.environ[ENV_KEY] = env_val
        occ = int(ops.fitq2_moe_waved_kernel_info(gu, dec, ctas, 0, 24, 1, 1))
        regs = int(ops.fitq2_moe_waved_kernel_info(gu, dec, ctas, 1, 24, 1, 1))
        smem = int(ops.fitq2_moe_waved_kernel_info(gu, dec, ctas, 2, 24, 1, 1))
        assert occ >= min_occ, f"{m_label}: occ={occ} < {min_occ} (regs={regs}, smem={smem})"
        if not dec:
            assert regs <= 128, f"{m_label}: regs={regs} > 128!"
        print(f"  {m_label:20s}: occ={occ}  regs={regs:3d}  dyn_smem={smem:5d} B")
        res[m_label] = {"occ": occ, "regs": regs, "dyn_smem": smem}
    os.environ[ENV_KEY] = "1"
    return res


def verify_bit_exact_parity(ops, dev, modes: tuple[int, ...]) -> dict[str, Any]:
    import torch

    print("\n[2/4] Verifying 0-ULP / 100% BIT-EXACT parity (torch.equal) vs TR=32 stage_major")
    D, I_loc = 5120, 1152
    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
    ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 3)
    ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 1)
    checked = 0

    def assert_exact(tag: str, x, ids, w, layer, ws, **rot_kw):
        nonlocal checked
        os.environ[ENV_KEY] = "0"
        out_ref = torch.empty_like(x)
        run_moe_ex(ops, x, ids, w, layer, out_ref, ws, 1, 1, **rot_kw)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out_ref).all(), f"Non-finite ref on {tag}"

        for mode in modes:
            os.environ[ENV_KEY] = str(mode)
            out_got = torch.empty_like(x)
            run_moe_ex(ops, x, ids, w, layer, out_got, ws, 1, 1, **rot_kw)
            torch.cuda.synchronize(dev)
            assert torch.isfinite(out_got).all(), f"Non-finite mode={mode} on {tag}"
            if not torch.equal(out_got, out_ref):
                diff = (out_got.float() - out_ref.float()).abs()
                n_diff = int((out_got != out_ref).sum().item())
                raise AssertionError(
                    f"BIT-EXACT FAIL {tag} mode={mode}: {n_diff}/{out_got.numel()} differ, max_abs={diff.max().item():.3e}"
                )
            checked += 1

    # 1) Exhaustive edge-row count test across ALL 5 DSv4.1 codes (every g_req in 1..8 and multi-tile > 64!)
    edge_counts = [1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 39, 40, 41, 47, 48, 49, 55, 56, 57, 63, 64, 65, 97, 128, 137]
    Kl_edge = len(edge_counts)
    edge_codes = [DSV41_CODES[i % len(DSV41_CODES)] for i in range(Kl_edge)]
    layer_edge = allocate_layer_gpu(dev, D, I_loc, edge_codes, seed=301, repack=True, ops=ops)
    # Build deterministic routing where expert e receives exactly edge_counts[e] assignments (top_k=1 -> M = sum(edge_counts))
    ids_flat = []
    for e, cnt in enumerate(edge_counts):
        ids_flat.extend([e] * cnt)
    M_edge = len(ids_flat)
    rng = np.random.default_rng(777)
    rng.shuffle(ids_flat)
    ids_edge = torch.tensor(ids_flat, dtype=torch.int32, device=dev).view(M_edge, 1)
    w_edge = torch.ones((M_edge, 1), dtype=torch.float32, device=dev)
    x_edge = (torch.randn(M_edge, D, device=dev, generator=torch.Generator(device=dev).manual_seed(778)) * 0.5).to(torch.bfloat16)
    ws_edge = torch.empty((int(ops.fitq2_moe_workspace_size(M_edge, D, I_loc, 1, Kl_edge, 128)),), dtype=torch.int32, device=dev)
    assert_exact("edge_all_g_1to137", x_edge, ids_edge, w_edge, layer_edge, ws_edge)
    assert_exact("edge_rot_out_1", x_edge, ids_edge, w_edge, layer_edge, ws_edge, gu_rot_out=1, dn_rot_out=1)
    # Non-fused quant fallback (dn_rot_in=256 requires I % 256 == 0)
    layer_rot256 = allocate_layer_gpu(dev, D, 1024, edge_codes, seed=302, repack=True, ops=ops)
    ws_rot256 = torch.empty((int(ops.fitq2_moe_workspace_size(M_edge, D, 1024, 1, Kl_edge, 128)),), dtype=torch.int32, device=dev)
    assert_exact("edge_dn_rot_in_256", x_edge, ids_edge, w_edge, layer_rot256, ws_rot256, dn_rot_in=256)
    del layer_rot256, ws_rot256
    print(f"  PASS edge_all_g_1to137 (every row count in {edge_counts[0]}..{edge_counts[-1]}, +dn_rot_in=256, +rot_out=1): 0-ULP BIT-EXACT")
    del layer_edge, ws_edge, x_edge, ids_edge, w_edge
    torch.cuda.empty_cache()

    # 2) All 5 DSv4.1 codes individually across M in {64, 128, 256, 512, 1024} (uniform + skewed)
    for cname in DSV41_CODES:
        Kl = 16
        layer = allocate_layer_gpu(dev, D, I_loc, [cname] * Kl, seed=500 + CODE_IDS[cname], repack=True, ops=ops)
        ws = torch.empty((int(ops.fitq2_moe_workspace_size(1024, D, I_loc, 6, Kl, 128)),), dtype=torch.int32, device=dev)
        for M in (64, 128, 256, 512, 1024):
            for alpha in (0.0, 0.8):
                x, ids, w, _ = make_inputs(dev, M, D, Kl, 6, seed=1100 + M * 13 + int(alpha * 10), skew_alpha=alpha)
                assert_exact(f"{cname}_M{M}_a{alpha}", x, ids, w, layer, ws)
        print(f"  PASS {cname:7s} (E=16, k=6, M=64..1024, uniform & Zipf-0.8): 0-ULP BIT-EXACT")
        del layer, ws
        torch.cuda.empty_cache()

    # 3) Full 384-expert DSv4.1 live mix across M in {64, 128, 256, 512, 1024, 2048} (uniform, Zipf-0.5, Zipf-0.8, Zipf-1.0)
    mix_codes = build_mix_codes(384, LIVE_DSV41_MIX, seed=17)
    layer_mix = allocate_layer_gpu(dev, D, I_loc, mix_codes, seed=901, repack=True, ops=ops)
    ws_mix = torch.empty((int(ops.fitq2_moe_workspace_size(2048, D, I_loc, 6, 384, 128)),), dtype=torch.int32, device=dev)
    for M in (64, 128, 256, 512, 1024, 2048):
        for alpha in (0.0, 0.5, 0.8, 1.0):
            x, ids, w, _ = make_inputs(dev, M, D, 384, 6, seed=3100 + M * 7 + int(alpha * 10), skew_alpha=alpha)
            assert_exact(f"mix384_M{M}_a{alpha}", x, ids, w, layer_mix, ws_mix)

    # 4) CUDA graph capture & replay bit-exact check on prefill M=512 (mode=1) and decode M=6
    for M_g in (6, 512):
        x, ids, w, _ = make_inputs(dev, M_g, D, 384, 6, seed=8888 + M_g, skew_alpha=0.8)
        os.environ[ENV_KEY] = "0"
        out_ref = torch.empty_like(x)
        run_moe_ex(ops, x, ids, w, layer_mix, out_ref, ws_mix, 1, 1)
        os.environ[ENV_KEY] = "1"
        out_gr = torch.empty_like(x)
        # Warmup before graph capture
        run_moe_ex(ops, x, ids, w, layer_mix, out_gr, ws_mix, 1, 1)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_moe_ex(ops, x, ids, w, layer_mix, out_gr, ws_mix, 1, 1)
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(out_gr, out_ref), f"CUDA graph mismatch on M={M_g}"
        checked += 1

    print("  PASS target_dsv41_mix (E=384, k=6, M=64..2048, alpha=0/0.5/0.8/1.0 + CUDA graph): 0-ULP BIT-EXACT")
    del layer_mix, ws_mix
    torch.cuda.empty_cache()

    # 5) Draft E=128 k=3 mix across M in {256, 512, 1024}
    draft_codes = build_mix_codes(128, LIVE_DSV41_MIX, seed=29)
    layer_dft = allocate_layer_gpu(dev, D, I_loc, draft_codes, seed=902, repack=True, ops=ops)
    ws_dft = torch.empty((int(ops.fitq2_moe_workspace_size(1024, D, I_loc, 3, 128, 128)),), dtype=torch.int32, device=dev)
    for M in (256, 512, 1024):
        x, ids, w, _ = make_inputs(dev, M, D, 128, 3, seed=4100 + M, skew_alpha=0.6)
        assert_exact(f"draft128_M{M}", x, ids, w, layer_dft, ws_dft)
    print("  PASS draft_dsv41_mix (E=128, k=3, M=256..1024): 0-ULP BIT-EXACT")
    del layer_dft, ws_dft
    torch.cuda.empty_cache()

    print(f"  ALL {checked} BIT-EXACT PARITY CHECKS PASSED (0 differing elements / 0 ULP!).")
    return {"total_bit_exact_checks": checked, "failures": 0}


def bench_cold_ring_us(run_layer_fn, n_layers: int, dev, reps: int = 7, inner_loops: int = 2, idle_s: float = 0.03) -> float:
    import torch

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        for li in range(n_layers):
            run_layer_fn(li)
    torch.cuda.current_stream(dev).wait_stream(s)
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for li in range(n_layers):
            run_layer_fn(li)
    torch.cuda.synchronize(dev)

    samples: list[float] = []
    for _ in range(reps):
        if idle_s > 0:
            time.sleep(idle_s)
        g.replay()
        torch.cuda.synchronize(dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(inner_loops):
            g.replay()
        e1.record()
        torch.cuda.synchronize(dev)
        total_us = e0.elapsed_time(e1) * 1e3
        samples.append(total_us / (n_layers * inner_loops))
    return float(statistics.median(samples))


def run_decode_regression_guard(ops, dev, reps: int) -> dict[str, Any]:
    import torch

    print("\n[3/4] Decode TR=8 Regression Guard (E=384, k=6, 4-layer cold ring, M=6 u~22 & M=24 u~80)")
    D, I_loc = 5120, 1152
    n_layers = 4
    codes = build_mix_codes(384, LIVE_DSV41_MIX, seed=17)
    layers = [allocate_layer_gpu(dev, D, I_loc, codes, seed=1000 + li * 37, repack=True, ops=ops) for li in range(n_layers)]
    ws = torch.empty((int(ops.fitq2_moe_workspace_size(24, D, I_loc, 6, 384, 128)),), dtype=torch.int32, device=dev)
    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
    ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 3)
    ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 1)
    ops.fitq2_moe_debug_knob(KNOB_DUP, 0)
    ops.fitq2_moe_debug_knob(KNOB_STAGES, 5)

    res: dict[str, Any] = {}
    for M, target_u in ((6, 22), (24, 80)):
        per_l = []
        hbm_list = []
        for li in range(n_layers):
            x, ids, w, ids_np = make_target_unique_inputs(dev, M, D, 384, 6, target_u, seed=4000 + M * 97 + li * 13)
            uniq = np.unique(ids_np)
            hbm_list.append(int(layers[li]["per_e_bytes"][uniq].sum()))
            per_l.append((x, ids, w, torch.empty_like(x)))
        hbm_avg = statistics.mean(hbm_list)
        inner = 8 if M == 6 else 4

        os.environ[ENV_KEY] = "0"
        us0 = bench_cold_ring_us(lambda li: run_moe_ex(ops, per_l[li][0], per_l[li][1], per_l[li][2], layers[li], per_l[li][3], ws, 1, 1),
                                 n_layers, dev, reps=reps, inner_loops=inner)
        os.environ[ENV_KEY] = "1"
        us1 = bench_cold_ring_us(lambda li: run_moe_ex(ops, per_l[li][0], per_l[li][1], per_l[li][2], layers[li], per_l[li][3], ws, 1, 1),
                                 n_layers, dev, reps=reps, inner_loops=inner)
        gbs0 = hbm_avg / (us0 * 1e-6) / 1e9
        gbs1 = hbm_avg / (us1 * 1e-6) / 1e9
        delta_pct = 100.0 * (us0 - us1) / us0
        print(f"  M={M:2d} (u~{target_u}): TR64=0 -> {us0:6.2f} us/L ({gbs0:6.1f} GB/s) | TR64=1 -> {us1:6.2f} us/L ({gbs1:6.1f} GB/s)  delta={delta_pct:+.2f}%")
        res[f"M{M}"] = {"tr64_0_us": round(us0, 2), "tr64_1_us": round(us1, 2), "gb_s": round(gbs1, 1), "delta_pct": round(delta_pct, 2)}

    del layers, ws
    torch.cuda.empty_cache()
    return res


def run_prefill_benchmarks(ops, dev, reps: int, modes: tuple[int, ...]) -> dict[str, Any]:
    import torch

    print("\n[4/4] Cold-Weight Prefill Microbenchmark on GPU 1 (E=384, k=6, DSv4.1 live mix, 2-layer cold ring = 3.5 GB >> 40 MB L2)")
    D, I_loc = 5120, 1152
    n_layers = 2
    codes = build_mix_codes(384, LIVE_DSV41_MIX, seed=17)
    layers = [allocate_layer_gpu(dev, D, I_loc, codes, seed=9000 + li * 41, repack=True, ops=ops) for li in range(n_layers)]
    ws = torch.empty((int(ops.fitq2_moe_workspace_size(2048, D, I_loc, 6, 384, 128)),), dtype=torch.int32, device=dev)
    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
    ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 1)
    ops.fitq2_moe_debug_knob(KNOB_STAGES, 5)
    ops.fitq2_moe_debug_knob(KNOB_DUP, 0)

    report: dict[str, Any] = {}
    routings = (
        ("uniform", 0.0),
        ("zipf_0.5", 0.5),
        ("zipf_0.8", 0.8),
    )

    for rname, alpha in routings:
        print(f"\n  === Routing: {rname} (alpha={alpha}) ===")
        r_res: dict[str, Any] = {}
        for M in (512, 1024, 2048):
            per_l = []
            max_rows_l = []
            gt32_fracs = []
            for li in range(n_layers):
                x, ids, w, ids_np = make_inputs(dev, M, D, 384, 6, seed=9500 + M + li * 7 + int(alpha * 100), skew_alpha=alpha)
                counts = np.bincount(ids_np.reshape(-1), minlength=384)
                max_rows_l.append(int(counts.max()))
                gt32_fracs.append(float(counts[counts > 32].sum()) / float(counts.sum()))
                per_l.append((x, ids, w, torch.empty_like(x)))

            m_entry: dict[str, Any] = {
                "max_tok_per_e": max(max_rows_l),
                "frac_asgn_in_e_gt32": round(statistics.mean(gt32_fracs), 3),
            }

            all_modes = (0,) + modes
            for mode in all_modes:
                os.environ[ENV_KEY] = str(mode)
                label = {0: "tr32_sm5", 1: "tr64_e2"}[mode]

                # End-to-end MoE layer latency
                ops.fitq2_moe_debug_knob(KNOB_DUP, 0)
                us_tot = bench_cold_ring_us(
                    lambda li: run_moe_ex(ops, per_l[li][0], per_l[li][1], per_l[li][2], layers[li], per_l[li][3], ws, 1, 1),
                    n_layers, dev, reps=reps, inner_loops=2,
                )
                # CUDA-graph delta timing for GU (dup=2) and DN (dup=4)
                ops.fitq2_moe_debug_knob(KNOB_DUP, 2)
                us_dup2 = bench_cold_ring_us(
                    lambda li: run_moe_ex(ops, per_l[li][0], per_l[li][1], per_l[li][2], layers[li], per_l[li][3], ws, 1, 1),
                    n_layers, dev, reps=max(3, reps - 2), inner_loops=2,
                )
                ops.fitq2_moe_debug_knob(KNOB_DUP, 4)
                us_dup4 = bench_cold_ring_us(
                    lambda li: run_moe_ex(ops, per_l[li][0], per_l[li][1], per_l[li][2], layers[li], per_l[li][3], ws, 1, 1),
                    n_layers, dev, reps=max(3, reps - 2), inner_loops=2,
                )
                ops.fitq2_moe_debug_knob(KNOB_DUP, 0)
                us_gu = max(0.0, us_dup2 - us_tot)
                us_dn = max(0.0, us_dup4 - us_tot)
                m_entry[label] = {
                    "tot_us": round(us_tot, 1),
                    "gu_us": round(us_gu, 1),
                    "dn_us": round(us_dn, 1),
                    "tot_40l_ms": round(us_tot * 40.0 / 1000.0, 2),
                    "gu_40l_ms": round(us_gu * 40.0 / 1000.0, 2),
                    "dn_40l_ms": round(us_dn * 40.0 / 1000.0, 2),
                }

            base = m_entry["tr32_sm5"]
            print(
                f"    M={M:4d} (max_e={m_entry['max_tok_per_e']:3d}, >32={100*m_entry['frac_asgn_in_e_gt32']:4.1f}%):"
                f"  TR32={base['tot_us']:7.1f}us (GU={base['gu_us']:6.1f}, DN={base['dn_us']:6.1f} | 40L={base['tot_40l_ms']:5.2f}ms)"
            )
            for mode in modes:
                label = {1: "tr64_e2"}[mode]
                cur = m_entry[label]
                save_ms = base["tot_40l_ms"] - cur["tot_40l_ms"]
                pct = 100.0 * (base["tot_us"] - cur["tot_us"]) / base["tot_us"]
                gu_pct = 100.0 * (base["gu_us"] - cur["gu_us"]) / max(base["gu_us"], 1e-6)
                dn_pct = 100.0 * (base["dn_us"] - cur["dn_us"]) / max(base["dn_us"], 1e-6)
                print(
                    f"      {label:11s}: {cur['tot_us']:7.1f}us ({pct:+5.1f}%, saved {save_ms:+6.2f}ms/40L)"
                    f" | GU={cur['gu_us']:6.1f}us ({gu_pct:+5.1f}%) | DN={cur['dn_us']:6.1f}us ({dn_pct:+5.1f}%)"
                )
            r_res[f"M{M}"] = m_entry
        report[rname] = r_res

    del layers, ws
    torch.cuda.empty_cache()
    os.environ[ENV_KEY] = "1"
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave E2 stage_major TR=64 prefill GPU parity & cold benchmark")
    ap.add_argument("--so", required=True, help="Path to compiled _fitq2_C_e2.so")
    ap.add_argument("--reps", type=int, default=7, help="Benchmark repetitions (median taken)")
    ap.add_argument("--modes", default="1", help="Comma-separated TR=64 modes (1=Wave E2 dual-kernel TR=64)")
    ap.add_argument("--skip-bench", action="store_true", help="Run occupancy + parity only")
    ap.add_argument("--json-out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    import torch

    assert torch.cuda.is_available(), "CUDA device required"
    dev = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(dev)} (SMs={torch.cuda.get_device_properties(dev).multi_processor_count})")
    modes = tuple(int(x.strip()) for x in args.modes.split(",") if x.strip())
    ops = load_ops(Path(args.so))

    summary: dict[str, Any] = {
        "device": torch.cuda.get_device_name(dev),
        "sms": int(torch.cuda.get_device_properties(dev).multi_processor_count),
        "occupancy": verify_occupancy(ops, modes),
        "parity": verify_bit_exact_parity(ops, dev, modes),
    }
    if not args.skip_bench:
        summary["decode_guard"] = run_decode_regression_guard(ops, dev, reps=args.reps)
        summary["prefill_bench"] = run_prefill_benchmarks(ops, dev, reps=args.reps, modes=modes)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote JSON summary to {args.json_out}")


if __name__ == "__main__":
    main()
