#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Track 3 GPU Parity, CUDA-Graph & Microbenchmark Harness for `_fitq2_C.so` (SM80 A100).

Verifies all three Track 3 SM80 CUDA upgrades in `csrc_v2/fitq2_grouped_woa_and_prefill.cu`
against existing `_fitq2_C.so` references (`fitq2_linear_a8`, `fitq2_moe_fused`):

  1. Kernel A (`fitq2_grouped_woa_a8`):
       - Batched grouped `wo_a` taking contiguous `x [M, G, K]` (or `[M, G*K]`) and writing
         contiguous `out [M, G, N_g]` with zero input/output transposes.
       - Parity vs 4-launch `fitq2_linear_a8` reference (`apply_fitq2_grouped_wo_a` semantics)
         across all 15 packed codes (`fq0p5..fq6`) + `plain8` (`code_id=15`), shared & per-group
         `sign_in`, pre-zeroed `ws` (single-launch self-resetting Split-K) & empty `ws` fallback,
         decode (`M=1..16`) & prefill (`M=32..256`), `bf16` & `fp32`, and CUDA Graph replay.
       - Microbenchmark on DeepSeek-V4.1 TP=2 `wo_a` (`G=4, N_g=1024, K=4096`) reporting us/call,
         speedup vs 4-call reference, and 43-layer per-step us savings.

  2. Kernel B (`fitq2_shared_mlp_a8`):
       - Fused shared-expert SwiGLU MLP generalizing TensorFold `fitq2_dec_fused_mlp.cuh` to
         arbitrary `H_local % 128 == 0` (including DeepSeek-V4.1 TP=2 `H_local=1152, D=5120`).
       - Parity vs 2-launch `fitq2_linear_a8` + clamped SwiGLU reference across
         `H_local in {512, 640, 768, 1152, 1536}`, all 15 packed codes + `plain8`, mixed
         `gu_code != dn_code`, `swiglu_limit in {0.0, 10.0}`, cooperative decode (`M=1..32`)
         & fused TR=64 prefill (`M=64..128`), and CUDA Graph capture/replay.
       - Microbenchmark on DeepSeek-V4.1 TP=2 (`D=5120, H_local=1152`) reporting us/call,
         speedup vs unfused `fitq2_linear_a8` MLP, and 43-layer per-step us savings.

  3. Kernel C (`fitq2_linear_prefill_a8` & `fitq2_moe_prefill_a8`):
       - C1 Dense Prefill (`TR=64` direct + `PreDec + 128x96` 6-warp Tensor-Core engine) vs
         `fitq2_linear_a8` across all 15 packed codes + `plain8`, `M in {32, 37, 64, 96, 97,
         128, 256, 259, 512, 1024, 2048}`, and CUDA Graph replay.
       - C2 MoE Prefill (`TR=64` GU `j=0-then-j=1` + `128`-output DN `by_block`) vs
         `fitq2_moe_fused` across all 15 packed codes + tiled `plain8` + realistic 3-code
         heterogeneous mix on DeepSeek-V4.1 (`D=5120, I_loc=1152, top_k=6, E_loc=384`) at
         `M in {16, 64, 256, 512, 1024, 2048}`, and CUDA Graph replay.
       - Prefill microbenchmarks reporting us/call, achieved INT8 TOPS / tok/s, and speedup.

Usage:
  python3 tests/test_fitq2_track3_gpu.py --so /path/to/_fitq2_C.so
  python3 tests/test_fitq2_track3_gpu.py --so /path/to/_fitq2_C.so --skip-bench
  python3 tests/test_fitq2_track3_gpu.py --so /path/to/_fitq2_C.so --only kernel-a
  python3 tests/test_fitq2_track3_gpu.py --cpu-check
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- Normative FITQ 2.0 tables
ALL_15_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
ALL_16_CODES: tuple[str, ...] = ALL_15_CODES + ("plain8",)
CODE_IDS: dict[str, int] = {c: i for i, c in enumerate(ALL_16_CODES)}
CODE_WORDS: dict[str, int] = {
    "fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12, "fq1p75": 14,
    "fq2": 16, "fq2p5": 20, "fq3": 24, "fq3p5": 28,
    "fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48,
    "plain8": 48,
}
CODE_CENTRE: dict[str, float] = {
    "fq0p5": 1.5, "fq0p75": 1.0, "fq1": 7.5, "fq1p25": 15.0, "fq1p5": 15.0,
    "fq1p75": 15.0, "fq2": 22.5, "fq2p5": 22.5, "fq3": 19.0, "fq3p5": 21.0,
    "fq4": 28.5, "fq4p5": 28.5, "fq5": 114.5, "fq5p5": 97.5, "fq6": 120.0,
    "plain8": 128.0,
}
CODE_UNIT_HEX: dict[str, int] = {
    "fq0p5": 0x3F40BFF2, "fq0p75": 0x3FA43882, "fq1": 0x3E56958A, "fq1p25": 0x3E18AD25,
    "fq1p5": 0x3E19EED5, "fq1p75": 0x3E24ED9B, "fq2": 0x3E004030, "fq2p5": 0x3E05617A,
    "fq3": 0x3E18A01C, "fq3p5": 0x3E14F4B8, "fq4": 0x3DF62ACF, "fq4p5": 0x3DFCE181,
    "fq5": 0x3D073D59, "fq5p5": 0x3D1DDC2B, "fq6": 0x3D116618, "plain8": 0x3F800000,
}

DSV41_NUM_LAYERS = 43
DSV41_D = 5120
DSV41_H_LOCAL = 1152
DSV41_TOP_K = 6
DSV41_E_LOCAL = 384
DSV41_WOA_G = 4
DSV41_WOA_NG = 1024
DSV41_WOA_K = 4096
A100_TUNED_PEAK_GBS = 2367.0
BF16_MAX_ABS_TOL = 1e-2
FP32_MAX_ABS_TOL = 5e-4


def code_unit(cname: str) -> float:
    return float(struct.unpack(">f", struct.pack(">I", CODE_UNIT_HEX[cname]))[0])


def code_centre(cname: str) -> float:
    return float(CODE_CENTRE[cname])


def code_bytes_matrix(cname: str, N: int, K: int) -> int:
    if cname == "plain8":
        return N * K
    return (K // 16) * (N // 16) * CODE_WORDS[cname] * 4


def load_ops(so_path: Path):
    import torch

    resolved = str(so_path.resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(f"Shared library not found: {resolved}")
    if hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_grouped_woa_a8"):
        return torch.ops._fitq2_C
    try:
        torch.ops.load_library(resolved)
    except Exception:
        pass
    if not (hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_grouped_woa_a8")):
        spec = importlib.util.spec_from_file_location("_fitq2_C", resolved)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {resolved}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    ops = torch.ops._fitq2_C
    required = (
        "fitq2_linear_a8",
        "fitq2_moe_fused",
        "fitq2_moe_workspace_size",
        "fitq2_grouped_woa_workspace_size",
        "fitq2_grouped_woa_a8",
        "fitq2_shared_mlp_workspace_size",
        "fitq2_shared_mlp_a8",
        "fitq2_linear_prefill_a8",
        "fitq2_moe_prefill_a8",
    )
    missing = [name for name in required if not hasattr(ops, name)]
    if missing:
        raise RuntimeError(f"_fitq2_C.so at {resolved} is missing Track 3 ops: {missing}")
    return ops


# --------------------------------------------------------------------------- GPU Synthetic Tensor Builders
def make_linear_weights_gpu(
    dev,
    N: int,
    K: int,
    cname: str,
    rot_in: int = 128,
    rot_out: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    import torch

    cid = CODE_IDS[cname]
    gen = torch.Generator(device=dev).manual_seed(seed)
    if cid == 15:
        streams = torch.randint(0, 256, (N, K), dtype=torch.uint8, device=dev, generator=gen)
    else:
        W = CODE_WORDS[cname]
        streams = torch.randint(
            -2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device=dev, generator=gen
        )
    # Realistic scale keeping dot products well-behaved in BF16 (output std ~ O(1))
    s_row = (torch.rand((N,), dtype=torch.float32, device=dev, generator=gen) + 0.5) * (1.0 / math.sqrt(K))
    if cid == 15:
        s_row = s_row * (1.0 / 64.0)
    sign_in = (
        torch.randint(-2**31, 2**31 - 1, (K // 32,), dtype=torch.int32, device=dev, generator=gen)
        if rot_in > 1
        else torch.empty((0,), dtype=torch.int32, device=dev)
    )
    out_signs = (
        torch.randint(-2**31, 2**31 - 1, (N // 32,), dtype=torch.int32, device=dev, generator=gen)
        if rot_out > 1
        else torch.empty((0,), dtype=torch.int32, device=dev)
    )
    return {
        "code_id": cid,
        "cname": cname,
        "streams": streams,
        "s_row": s_row,
        "sign_in": sign_in,
        "out_signs": out_signs,
        "rot_in": rot_in,
        "rot_out": rot_out,
        "unit": code_unit(cname),
        "centre": code_centre(cname),
    }


def make_grouped_woa_weights_gpu(
    dev,
    G: int,
    N_g: int,
    K: int,
    cname: str,
    rot_in: int = 128,
    rot_out: int = 128,
    per_group_sign_in: bool = False,
    seed: int = 101,
) -> dict[str, Any]:
    import torch

    cid = CODE_IDS[cname]
    gen = torch.Generator(device=dev).manual_seed(seed)
    if cid == 15:
        streams = torch.randint(0, 256, (G, N_g, K), dtype=torch.uint8, device=dev, generator=gen)
    else:
        W = CODE_WORDS[cname]
        streams = torch.randint(
            -2**31, 2**31 - 1, (G, K // 16, N_g // 16, W), dtype=torch.int32, device=dev, generator=gen
        )
    s_row = (torch.rand((G, N_g), dtype=torch.float32, device=dev, generator=gen) + 0.5) * (1.0 / math.sqrt(K))
    if cid == 15:
        s_row = s_row * (1.0 / 64.0)
    if rot_in > 1:
        si_shape = (G, K // 32) if per_group_sign_in else (K // 32,)
        sign_in = torch.randint(-2**31, 2**31 - 1, si_shape, dtype=torch.int32, device=dev, generator=gen)
    else:
        sign_in = torch.empty((0,), dtype=torch.int32, device=dev)
    out_signs = (
        torch.randint(-2**31, 2**31 - 1, (G, N_g // 32), dtype=torch.int32, device=dev, generator=gen)
        if rot_out > 1
        else torch.empty((0,), dtype=torch.int32, device=dev)
    )
    return {
        "code_id": cid,
        "cname": cname,
        "G": G,
        "N_g": N_g,
        "K": K,
        "streams": streams,
        "s_row": s_row,
        "sign_in": sign_in,
        "out_signs": out_signs,
        "per_group_sign_in": per_group_sign_in,
        "rot_in": rot_in,
        "rot_out": rot_out,
        "unit": code_unit(cname),
        "centre": code_centre(cname),
    }


def make_moe_layer_gpu(dev, D: int, I_loc: int, expert_codes: list[str], seed: int = 42) -> dict[str, Any]:
    import torch

    Kl = len(expert_codes)
    gu_tiles = (D // 16) * ((2 * I_loc) // 16)
    dn_tiles = (I_loc // 16) * (D // 16)
    meta = np.zeros((Kl, 6), dtype=np.int64)
    per_e_bytes = np.zeros(Kl, dtype=np.int64)
    gu_word_off = dn_word_off = gu_srow_off = dn_srow_off = 0

    for e, cname in enumerate(expert_codes):
        cid = CODE_IDS[cname]
        if cid == 15:
            gu_words = ((2 * I_loc * D) // 4 + 3) & ~3
            dn_words = ((D * I_loc) // 4 + 3) & ~3
        else:
            W = CODE_WORDS[cname]
            gu_words = (gu_tiles * W + 3) & ~3
            dn_words = (dn_tiles * W + 3) & ~3
        meta[e] = [cid, cid, gu_word_off, dn_word_off, gu_srow_off, dn_srow_off]
        gu_word_off += gu_words
        dn_word_off += dn_words
        gu_srow_off += 2 * I_loc
        dn_srow_off += D
        per_e_bytes[e] = (gu_words + dn_words) * 4 + (2 * I_loc + D) * 4

    gen = torch.Generator(device=dev).manual_seed(seed)
    gu_streams = torch.randint(-2**31, 2**31 - 1, (gu_word_off,), dtype=torch.int32, device=dev, generator=gen)
    dn_streams = torch.randint(-2**31, 2**31 - 1, (dn_word_off,), dtype=torch.int32, device=dev, generator=gen)
    gu_srow = (torch.rand((gu_srow_off,), dtype=torch.float32, device=dev, generator=gen) + 0.5) * (1.0 / math.sqrt(D))
    dn_srow = (torch.rand((dn_srow_off,), dtype=torch.float32, device=dev, generator=gen) + 0.5) * (
        1.0 / math.sqrt(I_loc)
    )
    for e, cname in enumerate(expert_codes):
        if cname == "plain8":
            gu_srow[meta[e, 4] : meta[e, 4] + 2 * I_loc] *= 1.0 / 64.0
            dn_srow[meta[e, 5] : meta[e, 5] + D] *= 1.0 / 64.0
    gu_out_signs = torch.randint(
        -2**31, 2**31 - 1, (Kl, (2 * I_loc + 31) // 32), dtype=torch.int32, device=dev, generator=gen
    )
    dn_out_signs = torch.randint(
        -2**31, 2**31 - 1, (Kl, (D + 31) // 32), dtype=torch.int32, device=dev, generator=gen
    )
    gu_sign_in = torch.randint(-2**31, 2**31 - 1, ((D + 31) // 32,), dtype=torch.int32, device=dev, generator=gen)
    dn_sign_in = torch.randint(
        -2**31, 2**31 - 1, (Kl, (I_loc + 31) // 32), dtype=torch.int32, device=dev, generator=gen
    )
    return {
        "Kl": Kl,
        "max_w": max(CODE_WORDS[c] for c in expert_codes),
        "gu_streams": gu_streams,
        "dn_streams": dn_streams,
        "gu_srow": gu_srow,
        "dn_srow": dn_srow,
        "gu_out_signs": gu_out_signs,
        "dn_out_signs": dn_out_signs,
        "gu_sign_in": gu_sign_in,
        "dn_sign_in": dn_sign_in,
        "expert_meta": torch.from_numpy(meta).to(dev),
        "expert_map": torch.arange(Kl, dtype=torch.int32, device=dev),
        "per_e_bytes": per_e_bytes,
    }


# --------------------------------------------------------------------------- Reference Wrappers & Checks
def ref_grouped_woa_via_linear(ops, x, wdict):
    """Exact reference matching serve/dsv41_fitq2_moe.py::apply_fitq2_grouped_wo_a."""
    import torch

    G, N_g, K = wdict["G"], wdict["N_g"], wdict["K"]
    M = x.shape[0]
    x_grp = x.reshape(M, G, K).transpose(0, 1).contiguous()
    out_grp = torch.empty((G, M, N_g), dtype=x.dtype, device=x.device)
    for g in range(G):
        sin_g = wdict["sign_in"][g] if (wdict["per_group_sign_in"] and wdict["rot_in"] > 1) else wdict["sign_in"]
        os_g = wdict["out_signs"][g] if wdict["rot_out"] > 1 else wdict["out_signs"]
        ops.fitq2_linear_a8(
            x_grp[g],
            wdict["streams"][g],
            wdict["s_row"][g],
            sin_g,
            os_g,
            wdict["code_id"],
            wdict["rot_in"],
            wdict["rot_out"],
            128,
            wdict["unit"],
            wdict["centre"],
            out_grp[g],
        )
    return out_grp.transpose(0, 1).contiguous().reshape(M, G, N_g)


def ref_shared_mlp_via_linear(ops, x, gu, dn, swiglu_limit: float):
    """Exact unfused reference: fitq2_linear_a8(gate_up) -> clamped SwiGLU -> fitq2_linear_a8(down)."""
    import torch

    M = x.shape[0]
    H = gu["s_row"].numel() // 2
    D = dn["s_row"].numel()
    # Compute gate_up in FP32 to match the fused epilogue's FP32 SwiGLU precision (zero extra BF16 rounding)
    gu_out = torch.empty((M, 2 * H), dtype=torch.float32, device=x.device)
    ops.fitq2_linear_a8(
        x,
        gu["streams"],
        gu["s_row"],
        gu["sign_in"],
        gu["out_signs"],
        gu["code_id"],
        gu["rot_in"],
        gu["rot_out"],
        128,
        gu["unit"],
        gu["centre"],
        gu_out,
    )
    g = gu_out[:, :H]
    u = gu_out[:, H:]
    if swiglu_limit > 0.0:
        g = g.clamp(max=swiglu_limit)
        u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
    act = (g / (1.0 + torch.exp(-g))) * u
    out = torch.empty((M, D), dtype=x.dtype, device=x.device)
    ops.fitq2_linear_a8(
        act.contiguous(),
        dn["streams"],
        dn["s_row"],
        dn["sign_in"],
        dn["out_signs"],
        dn["code_id"],
        dn["rot_in"],
        dn["rot_out"],
        128,
        dn["unit"],
        dn["centre"],
        out,
    )
    return out


def assert_parity(label: str, got, ref, tol: float) -> float:
    import torch

    assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
    assert torch.isfinite(got).all(), f"{label}: non-finite values detected in output!"
    diff = (got.float() - ref.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    assert max_abs <= tol, f"{label}: max_abs_diff={max_abs:.6g} > tol={tol:.6g}"
    return max_abs


def verify_cuda_graph_replay(label: str, fn, out_tensor, ref_tensor, dev, replays: int = 5) -> None:
    import torch

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream(dev).wait_stream(s)
    torch.cuda.synchronize(dev)

    out_tensor.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(dev)

    for r in range(replays):
        out_tensor.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out_tensor).all(), f"{label} graph replay {r}: non-finite values"
        assert torch.equal(out_tensor, ref_tensor), (
            f"{label} graph replay {r}: mismatch vs eager "
            f"(max_abs={(out_tensor.float() - ref_tensor.float()).abs().max().item():.6g})"
        )


def bench_graph_us(fn, dev, iters: int = 80, reps: int = 5, idle_s: float = 0.05) -> float:
    import torch

    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream(dev).wait_stream(s)
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(dev)

    samples: list[float] = []
    for _ in range(reps):
        if idle_s > 0:
            time.sleep(idle_s)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize(dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize(dev)
        samples.append(e0.elapsed_time(e1) * 1e3 / iters)
    return float(statistics.median(samples))


# --------------------------------------------------------------------------- Suite 1: Kernel A (Grouped wo_a)
def test_kernel_a(ops, dev, run_bench: bool, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n================ [Kernel A] Batched Grouped wo_a (fitq2_grouped_woa_a8) ================")
    checks = 0
    worst_bf16 = 0.0
    worst_fp32 = 0.0
    empty_ws = torch.empty((0,), dtype=torch.int32, device=dev)

    # 1. All 16 codes (fq0p5..fq6 + plain8), small shape across decode + prefill M
    G, N_g, K = 4, 256, 512
    ws_words = int(ops.fitq2_grouped_woa_workspace_size(16, G, N_g, K))
    ws_zero = torch.zeros((ws_words,), dtype=torch.int32, device=dev)
    for cname in ALL_16_CODES:
        wd = make_grouped_woa_weights_gpu(dev, G, N_g, K, cname, rot_in=128, rot_out=128, seed=200 + CODE_IDS[cname])
        for M in (1, 7, 8, 13, 16, 32, 64, 97):
            gen = torch.Generator(device=dev).manual_seed(300 + M + CODE_IDS[cname])
            x = (torch.randn((M, G, K), device=dev, generator=gen) * 0.4).to(torch.bfloat16)
            ref = ref_grouped_woa_via_linear(ops, x, wd)

            # With pre-zeroed ws (single-launch fused split-K for decode)
            out_ws = torch.empty((M, G, N_g), dtype=torch.bfloat16, device=dev)
            ops.fitq2_grouped_woa_a8(
                x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                wd["code_id"], wd["rot_in"], wd["rot_out"], 128, wd["unit"], wd["centre"], out_ws, ws_zero,
            )
            # With empty ws (fallback split-K epilogue)
            out_no_ws = torch.empty((M, G, N_g), dtype=torch.bfloat16, device=dev)
            ops.fitq2_grouped_woa_a8(
                x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                wd["code_id"], wd["rot_in"], wd["rot_out"], 128, wd["unit"], wd["centre"], out_no_ws, empty_ws,
            )
            torch.cuda.synchronize(dev)
            worst_bf16 = max(worst_bf16, assert_parity(f"KernelA/{cname}/M={M}/ws", out_ws, ref, BF16_MAX_ABS_TOL))
            worst_bf16 = max(worst_bf16, assert_parity(f"KernelA/{cname}/M={M}/no_ws", out_no_ws, ref, BF16_MAX_ABS_TOL))
            checks += 2
    print(f"  PASS all 16 codes (fq0p5..fq6 + plain8) x 8 batch sizes (max_abs_bf16={worst_bf16:.6g})")

    # 2. Real DeepSeek-V4.1 wo_a shape (4 x [1024, 4096]), 2D view, per-group sign_in, rot variants, fp32, CUDA Graph
    G_r, Ng_r, K_r = DSV41_WOA_G, DSV41_WOA_NG, DSV41_WOA_K
    ws_r = torch.zeros((int(ops.fitq2_grouped_woa_workspace_size(16, G_r, Ng_r, K_r)),), dtype=torch.int32, device=dev)
    for cname in ("fq4", "fq6", "plain8"):
        for rot_in, rot_out, per_g in ((128, 128, False), (1, 1, False), (128, 128, True), (256, 128, False)):
            wd = make_grouped_woa_weights_gpu(
                dev, G_r, Ng_r, K_r, cname, rot_in=rot_in, rot_out=rot_out, per_group_sign_in=per_g, seed=400 + rot_in
            )
            for M, dtype in ((1, torch.bfloat16), (8, torch.bfloat16), (16, torch.float32), (128, torch.bfloat16)):
                gen = torch.Generator(device=dev).manual_seed(500 + M + CODE_IDS[cname])
                x = (torch.randn((M, G_r * K_r), device=dev, generator=gen) * 0.35).to(dtype)
                ref = ref_grouped_woa_via_linear(ops, x, wd).reshape(M, G_r * Ng_r)
                out = torch.empty((M, G_r * Ng_r), dtype=dtype, device=dev)
                ops.fitq2_grouped_woa_a8(
                    x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                    wd["code_id"], wd["rot_in"], wd["rot_out"], 128, wd["unit"], wd["centre"], out, ws_r,
                )
                torch.cuda.synchronize(dev)
                tol = BF16_MAX_ABS_TOL if dtype == torch.bfloat16 else FP32_MAX_ABS_TOL
                err = assert_parity(f"KernelA/DSV41/{cname}/rot=({rot_in},{rot_out})/pg={per_g}/M={M}", out, ref, tol)
                if dtype == torch.bfloat16:
                    worst_bf16 = max(worst_bf16, err)
                else:
                    worst_fp32 = max(worst_fp32, err)
                checks += 1
                if rot_in == 128 and rot_out == 128 and not per_g and M in (1, 8, 128) and dtype == torch.bfloat16:
                    ref_eager = out.clone()
                    verify_cuda_graph_replay(
                        f"KernelA/Graph/{cname}/M={M}",
                        lambda: ops.fitq2_grouped_woa_a8(
                            x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                            wd["code_id"], wd["rot_in"], wd["rot_out"], 128, wd["unit"], wd["centre"], out, ws_r,
                        ),
                        out,
                        ref_eager,
                        dev,
                    )
                    checks += 1
    print(
        f"  PASS DSV4.1 wo_a (4x[1024,4096]) parity + CUDA Graph ({checks} checks, "
        f"max_bf16={worst_bf16:.6g}, max_fp32={worst_fp32:.6g})"
    )

    report: dict[str, Any] = {
        "checks": checks,
        "worst_bf16_err": worst_bf16,
        "worst_fp32_err": worst_fp32,
        "bench": {},
    }
    if not run_bench:
        return report

    print("\n  [Benchmark A] DSV4.1 TP=2 wo_a (G=4, N_g=1024, K=4096): Batched Kernel A vs 4x fitq2_linear_a8")
    print(
        f"  {'code':7s} | {'M':>4s} | {'ref_4x_us':>9s} | {'batched_us':>10s} | "
        f"{'speedup':>7s} | {'GB/s':>7s} | {'43L_save_us':>11s}"
    )
    print(f"  {'-'*7}-+-{'-'*4}-+-{'-'*9}-+-{'-'*10}-+-{'-'*7}-+-{'-'*7}-+-{'-'*11}")
    for cname in ("fq4", "fq6", "plain8"):
        wd = make_grouped_woa_weights_gpu(dev, G_r, Ng_r, K_r, cname, 128, 128, seed=777 + CODE_IDS[cname])
        w_bytes = G_r * code_bytes_matrix(cname, Ng_r, K_r)
        report["bench"][cname] = {}
        for M in (1, 4, 8, 16, 64, 256):
            x = (torch.randn((M, G_r, K_r), device=dev) * 0.35).to(torch.bfloat16)
            out_a = torch.empty((M, G_r, Ng_r), dtype=torch.bfloat16, device=dev)
            iters = 100 if M <= 16 else 40
            ref_us = bench_graph_us(lambda: ref_grouped_woa_via_linear(ops, x, wd), dev, iters=iters, reps=reps, idle_s=idle_s)
            new_us = bench_graph_us(
                lambda: ops.fitq2_grouped_woa_a8(
                    x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                    wd["code_id"], 128, 128, 128, wd["unit"], wd["centre"], out_a, ws_r,
                ),
                dev,
                iters=iters,
                reps=reps,
                idle_s=idle_s,
            )
            spd = ref_us / max(new_us, 1e-6)
            gbs = w_bytes / (new_us * 1e-6) / 1e9
            save_43 = (ref_us - new_us) * DSV41_NUM_LAYERS
            print(
                f"  {cname:7s} | {M:4d} | {ref_us:9.2f} | {new_us:10.2f} | "
                f"{spd:6.2f}x | {gbs:7.1f} | {save_43:11.1f}"
            )
            report["bench"][cname][str(M)] = {
                "ref_us": round(ref_us, 2),
                "batched_us": round(new_us, 2),
                "speedup": round(spd, 3),
                "gb_s": round(gbs, 1),
                "save_43_layers_us": round(save_43, 1),
            }
    return report


# --------------------------------------------------------------------------- Suite 2: Kernel B (Fused Shared MLP)
def test_kernel_b(ops, dev, run_bench: bool, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n================ [Kernel B] Fused Shared-Expert SwiGLU MLP (fitq2_shared_mlp_a8) ================")
    checks = 0
    worst_bf16 = 0.0
    empty_ws = torch.empty((0,), dtype=torch.int32, device=dev)

    # 1. Generalization across H_local in {512, 640, 768, 1152, 1536} (both even and odd nb_H!)
    for H_loc in (512, 640, 768, 1152, 1536):
        D = 1024 if H_loc != 1152 else DSV41_D
        ws = torch.empty((int(ops.fitq2_shared_mlp_workspace_size(32, D, H_loc)),), dtype=torch.int32, device=dev)
        gu = make_linear_weights_gpu(dev, 2 * H_loc, D, "fq4", 128, 128, seed=1000 + H_loc)
        dn = make_linear_weights_gpu(dev, D, H_loc, "fq4", 128, 128, seed=2000 + H_loc)
        for M in (1, 7, 8, 15, 16, 29, 32, 64):
            gen = torch.Generator(device=dev).manual_seed(3000 + H_loc + M)
            x = (torch.randn((M, D), device=dev, generator=gen) * 0.3).to(torch.bfloat16)
            ref = ref_shared_mlp_via_linear(ops, x, gu, dn, swiglu_limit=10.0)
            out = torch.empty_like(x)
            ops.fitq2_shared_mlp_a8(
                x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                gu["code_id"], dn["code_id"], 128, 128, 128, 128, 128,
                gu["unit"], gu["centre"], dn["unit"], dn["centre"], 10.0, out, ws,
            )
            torch.cuda.synchronize(dev)
            worst_bf16 = max(worst_bf16, assert_parity(f"KernelB/H={H_loc}/M={M}", out, ref, BF16_MAX_ABS_TOL))
            checks += 1
    print(f"  PASS H_local in {{512, 640, 768, 1152, 1536}} x M=1..64 (max_abs_bf16={worst_bf16:.6g})")

    # 2. All 16 codes (fq0p5..fq6 + plain8) + mixed gu/dn codes + swiglu_limit=0.0 + empty ws
    D_s, H_s = 512, 384  # odd nb_H = 3
    ws_s = torch.empty((int(ops.fitq2_shared_mlp_workspace_size(32, D_s, H_s)),), dtype=torch.int32, device=dev)
    for cname in ALL_16_CODES:
        gu = make_linear_weights_gpu(dev, 2 * H_s, D_s, cname, 128, 128, seed=4000 + CODE_IDS[cname])
        dn = make_linear_weights_gpu(dev, D_s, H_s, cname, 128, 128, seed=4100 + CODE_IDS[cname])
        for M in (1, 8, 24, 64):
            x = (torch.randn((M, D_s), device=dev) * 0.3).to(torch.bfloat16)
            ref = ref_shared_mlp_via_linear(ops, x, gu, dn, swiglu_limit=0.0)
            out = torch.empty_like(x)
            ops.fitq2_shared_mlp_a8(
                x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                gu["code_id"], dn["code_id"], 128, 128, 128, 128, 128,
                gu["unit"], gu["centre"], dn["unit"], dn["centre"], 0.0, out,
                ws_s if (M <= 16) else empty_ws,
            )
            torch.cuda.synchronize(dev)
            worst_bf16 = max(worst_bf16, assert_parity(f"KernelB/{cname}/M={M}", out, ref, BF16_MAX_ABS_TOL))
            checks += 1
    for gu_c, dn_c in (("fq4", "fq5p5"), ("fq6", "plain8"), ("plain8", "fq3")):
        gu = make_linear_weights_gpu(dev, 2 * H_s, D_s, gu_c, 128, 128, seed=4200 + CODE_IDS[gu_c])
        dn = make_linear_weights_gpu(dev, D_s, H_s, dn_c, 128, 128, seed=4300 + CODE_IDS[dn_c])
        x = (torch.randn((8, D_s), device=dev) * 0.3).to(torch.bfloat16)
        ref = ref_shared_mlp_via_linear(ops, x, gu, dn, swiglu_limit=10.0)
        out = torch.empty_like(x)
        ops.fitq2_shared_mlp_a8(
            x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
            dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
            gu["code_id"], dn["code_id"], 128, 128, 128, 128, 128,
            gu["unit"], gu["centre"], dn["unit"], dn["centre"], 10.0, out, ws_s,
        )
        torch.cuda.synchronize(dev)
        worst_bf16 = max(worst_bf16, assert_parity(f"KernelB/mix({gu_c},{dn_c})", out, ref, BF16_MAX_ABS_TOL))
        checks += 1
    print(f"  PASS all 16 codes + mixed gu/dn codes (max_abs_bf16={worst_bf16:.6g})")

    # 3. CUDA Graph capture/replay on DeepSeek-V4.1 TP=2 (D=5120, H_local=1152) — verifies cooperative launch inside graph!
    ws_r = torch.empty((int(ops.fitq2_shared_mlp_workspace_size(32, DSV41_D, DSV41_H_LOCAL)),), dtype=torch.int32, device=dev)
    for cname in ("fq4", "fq6", "plain8"):
        gu = make_linear_weights_gpu(dev, 2 * DSV41_H_LOCAL, DSV41_D, cname, 128, 128, seed=5000 + CODE_IDS[cname])
        dn = make_linear_weights_gpu(dev, DSV41_D, DSV41_H_LOCAL, cname, 128, 128, seed=5100 + CODE_IDS[cname])
        for M in (1, 8, 32):
            x = (torch.randn((M, DSV41_D), device=dev) * 0.3).to(torch.bfloat16)
            out = torch.empty_like(x)
            def _call():
                ops.fitq2_shared_mlp_a8(
                    x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                    dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                    gu["code_id"], dn["code_id"], 128, 128, 128, 128, 128,
                    gu["unit"], gu["centre"], dn["unit"], dn["centre"], 10.0, out, ws_r,
                )
            _call()
            torch.cuda.synchronize(dev)
            ref_eager = out.clone()
            verify_cuda_graph_replay(f"KernelB/Graph/{cname}/M={M}", _call, out, ref_eager, dev)
            checks += 1
    print(f"  PASS DSV4.1 TP=2 (D=5120, H=1152) cooperative CUDA Graph replay ({checks} total checks)")

    report: dict[str, Any] = {"checks": checks, "worst_bf16_err": worst_bf16, "bench": {}}
    if not run_bench:
        return report

    print("\n  [Benchmark B] DSV4.1 TP=2 Shared-Expert MLP (D=5120, H_local=1152): Fused Coop vs Unfused 2x linear_a8")
    print(
        f"  {'code':7s} | {'M':>4s} | {'unfused_us':>10s} | {'fused_us':>9s} | "
        f"{'speedup':>7s} | {'GB/s':>7s} | {'43L_save_us':>11s}"
    )
    print(f"  {'-'*7}-+-{'-'*4}-+-{'-'*10}-+-{'-'*9}-+-{'-'*7}-+-{'-'*7}-+-{'-'*11}")
    for cname in ("fq4", "fq6", "plain8"):
        gu = make_linear_weights_gpu(dev, 2 * DSV41_H_LOCAL, DSV41_D, cname, 128, 128, seed=6000 + CODE_IDS[cname])
        dn = make_linear_weights_gpu(dev, DSV41_D, DSV41_H_LOCAL, cname, 128, 128, seed=6100 + CODE_IDS[cname])
        w_bytes = code_bytes_matrix(cname, 2 * DSV41_H_LOCAL, DSV41_D) + code_bytes_matrix(
            cname, DSV41_D, DSV41_H_LOCAL
        )
        report["bench"][cname] = {}
        for M in (1, 4, 8, 16, 32, 64):
            x = (torch.randn((M, DSV41_D), device=dev) * 0.3).to(torch.bfloat16)
            out_f = torch.empty_like(x)
            iters = 100 if M <= 16 else 40
            ref_us = bench_graph_us(
                lambda: ref_shared_mlp_via_linear(ops, x, gu, dn, 10.0), dev, iters=iters, reps=reps, idle_s=idle_s
            )
            new_us = bench_graph_us(
                lambda: ops.fitq2_shared_mlp_a8(
                    x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                    dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                    gu["code_id"], dn["code_id"], 128, 128, 128, 128, 128,
                    gu["unit"], gu["centre"], dn["unit"], dn["centre"], 10.0, out_f, ws_r,
                ),
                dev,
                iters=iters,
                reps=reps,
                idle_s=idle_s,
            )
            spd = ref_us / max(new_us, 1e-6)
            gbs = w_bytes / (new_us * 1e-6) / 1e9
            save_43 = (ref_us - new_us) * DSV41_NUM_LAYERS
            print(
                f"  {cname:7s} | {M:4d} | {ref_us:10.2f} | {new_us:9.2f} | "
                f"{spd:6.2f}x | {gbs:7.1f} | {save_43:11.1f}"
            )
            report["bench"][cname][str(M)] = {
                "unfused_us": round(ref_us, 2),
                "fused_us": round(new_us, 2),
                "speedup": round(spd, 3),
                "gb_s": round(gbs, 1),
                "save_43_layers_us": round(save_43, 1),
            }
    return report


# --------------------------------------------------------------------------- Suite 3: Kernel C (Prefill Dense & MoE)
def test_kernel_c(ops, dev, run_bench: bool, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n================ [Kernel C] High-Occupancy IMMA Prefill (Dense + MoE) ================")
    checks = 0
    worst_lin_bf16 = 0.0
    worst_moe_bf16 = 0.0

    # ---- C1: Dense Linear Prefill parity (all 16 codes, TR=32/64 + PreDec 128x96 + plain8 128x96)
    N_s, K_s = 512, 512
    for cname in ALL_16_CODES:
        w = make_linear_weights_gpu(dev, N_s, K_s, cname, 128, 128, seed=7000 + CODE_IDS[cname])
        for M in (32, 37, 96, 97, 256, 259):
            x = (torch.randn((M, K_s), device=dev) * 0.35).to(torch.bfloat16)
            ref = torch.empty((M, N_s), dtype=torch.bfloat16, device=dev)
            got = torch.empty((M, N_s), dtype=torch.bfloat16, device=dev)
            ops.fitq2_linear_a8(
                x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                w["code_id"], 128, 128, 128, w["unit"], w["centre"], ref,
            )
            ops.fitq2_linear_prefill_a8(
                x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                w["code_id"], 128, 128, 128, w["unit"], w["centre"], got,
            )
            torch.cuda.synchronize(dev)
            worst_lin_bf16 = max(worst_lin_bf16, assert_parity(f"KernelC1/{cname}/M={M}", got, ref, BF16_MAX_ABS_TOL))
            checks += 1
    # CUDA Graph replay on PreDec 128x96 (M=512) and plain8 128x96 (M=512)
    for cname in ("fq4", "fq6", "plain8"):
        w = make_linear_weights_gpu(dev, 1024, 1024, cname, 128, 128, seed=7500 + CODE_IDS[cname])
        x = (torch.randn((512, 1024), device=dev) * 0.35).to(torch.bfloat16)
        got = torch.empty((512, 1024), dtype=torch.bfloat16, device=dev)
        def _c1():
            ops.fitq2_linear_prefill_a8(
                x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                w["code_id"], 128, 128, 128, w["unit"], w["centre"], got,
            )
        _c1()
        torch.cuda.synchronize(dev)
        ref_e = got.clone()
        verify_cuda_graph_replay(f"KernelC1/Graph/{cname}/M=512", _c1, got, ref_e, dev)
        checks += 1
    print(f"  PASS Kernel C1 dense prefill across all 16 codes + non-tile-aligned tails + CUDA Graph (max_bf16={worst_lin_bf16:.6g})")

    # ---- C2: MoE Prefill TR=64 (GU j=0-then-j=1 + 128-out DN) parity vs fitq2_moe_fused
    D_m, I_m, T_m, Kl_m = 768, 384, 4, 8
    ws_m = torch.empty((int(ops.fitq2_moe_workspace_size(256, D_m, I_m, T_m, Kl_m, 128)),), dtype=torch.int32, device=dev)
    for cname in ALL_16_CODES:
        layer = make_moe_layer_gpu(dev, D_m, I_m, [cname] * Kl_m, seed=8000 + CODE_IDS[cname])
        for M in (16, 64, 192):
            x = (torch.randn((M, D_m), device=dev) * 0.3).to(torch.bfloat16)
            rng = np.random.default_rng(8100 + M + CODE_IDS[cname])
            ids = torch.from_numpy(
                np.stack([rng.choice(Kl_m, size=T_m, replace=False) for _ in range(M)]).astype(np.int32)
            ).to(dev)
            wt = torch.from_numpy(rng.dirichlet(np.ones(T_m), size=M).astype(np.float32)).to(dev)
            ref = torch.empty_like(x)
            got = torch.empty_like(x)
            args_common = (
                x, ids, wt, layer["gu_streams"], layer["dn_streams"], layer["gu_srow"], layer["dn_srow"],
                layer["gu_out_signs"], layer["dn_out_signs"], layer["gu_sign_in"], layer["dn_sign_in"],
                layer["expert_meta"], layer["expert_map"], 128, 128, 128, 128, 128, I_m, 10.0,
            )
            ops.fitq2_moe_fused(*args_common, ref, ws_m, layer["max_w"])
            ops.fitq2_moe_prefill_a8(*args_common, got, ws_m, layer["max_w"])
            torch.cuda.synchronize(dev)
            worst_moe_bf16 = max(worst_moe_bf16, assert_parity(f"KernelC2/{cname}/M={M}", got, ref, BF16_MAX_ABS_TOL))
            checks += 1
        del layer

    # Heterogeneous mix + DeepSeek-V4.1 shape (D=5120, I=1152, top_k=6, E_loc=384) at M=512 + CUDA Graph
    palette = ["fq1p5", "fq2p5", "fq3p5", "fq4"]
    het_codes = [palette[i % len(palette)] for i in range(64)]
    layer_dsv = make_moe_layer_gpu(dev, DSV41_D, DSV41_H_LOCAL, het_codes, seed=8500)
    ws_dsv = torch.empty(
        (int(ops.fitq2_moe_workspace_size(512, DSV41_D, DSV41_H_LOCAL, DSV41_TOP_K, 64, 128)),),
        dtype=torch.int32,
        device=dev,
    )
    x_dsv = (torch.randn((512, DSV41_D), device=dev) * 0.3).to(torch.bfloat16)
    rng = np.random.default_rng(8501)
    ids_dsv = torch.from_numpy(
        np.stack([rng.choice(64, size=DSV41_TOP_K, replace=False) for _ in range(512)]).astype(np.int32)
    ).to(dev)
    wt_dsv = torch.from_numpy(rng.dirichlet(np.ones(DSV41_TOP_K), size=512).astype(np.float32)).to(dev)
    ref_dsv = torch.empty_like(x_dsv)
    got_dsv = torch.empty_like(x_dsv)
    args_dsv = (
        x_dsv, ids_dsv, wt_dsv, layer_dsv["gu_streams"], layer_dsv["dn_streams"],
        layer_dsv["gu_srow"], layer_dsv["dn_srow"], layer_dsv["gu_out_signs"], layer_dsv["dn_out_signs"],
        layer_dsv["gu_sign_in"], layer_dsv["dn_sign_in"], layer_dsv["expert_meta"], layer_dsv["expert_map"],
        128, 128, 128, 128, 128, DSV41_H_LOCAL, 10.0,
    )
    ops.fitq2_moe_fused(*args_dsv, ref_dsv, ws_dsv, layer_dsv["max_w"])
    ops.fitq2_moe_prefill_a8(*args_dsv, got_dsv, ws_dsv, layer_dsv["max_w"])
    torch.cuda.synchronize(dev)
    worst_moe_bf16 = max(worst_moe_bf16, assert_parity("KernelC2/DSV41_het/M=512", got_dsv, ref_dsv, BF16_MAX_ABS_TOL))
    ref_eager_m = got_dsv.clone()
    verify_cuda_graph_replay(
        "KernelC2/Graph/DSV41_het/M=512",
        lambda: ops.fitq2_moe_prefill_a8(*args_dsv, got_dsv, ws_dsv, layer_dsv["max_w"]),
        got_dsv,
        ref_eager_m,
        dev,
    )
    checks += 2
    del layer_dsv, ws_dsv, ws_m
    torch.cuda.empty_cache()
    print(f"  PASS Kernel C2 MoE TR=64 prefill across all 16 codes + DSV4.1 het + CUDA Graph (max_bf16={worst_moe_bf16:.6g})")

    report: dict[str, Any] = {
        "checks": checks,
        "worst_lin_bf16_err": worst_lin_bf16,
        "worst_moe_bf16_err": worst_moe_bf16,
        "bench_dense": {},
        "bench_moe": {},
    }
    if not run_bench:
        return report

    # ---- Dense Prefill Microbenchmark ([5120, 4096], M=64..2048)
    print("\n  [Benchmark C1] Dense Linear Prefill ([5120, 4096]): fitq2_linear_prefill_a8 vs fitq2_linear_a8")
    print(f"  {'code':7s} | {'M':>4s} | {'old_us':>8s} | {'new_us':>8s} | {'speedup':>7s} | {'TOPS':>6s}")
    print(f"  {'-'*7}-+-{'-'*4}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*6}")
    N_b, K_b = 5120, 4096
    for cname in ("fq4", "fq6", "plain8"):
        w = make_linear_weights_gpu(dev, N_b, K_b, cname, 128, 128, seed=9000 + CODE_IDS[cname])
        report["bench_dense"][cname] = {}
        for M in (64, 256, 1024, 2048):
            x = (torch.randn((M, K_b), device=dev) * 0.35).to(torch.bfloat16)
            out = torch.empty((M, N_b), dtype=torch.bfloat16, device=dev)
            iters = 40 if M <= 256 else 15
            old_us = bench_graph_us(
                lambda: ops.fitq2_linear_a8(
                    x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                    w["code_id"], 128, 128, 128, w["unit"], w["centre"], out,
                ),
                dev, iters=iters, reps=reps, idle_s=idle_s,
            )
            new_us = bench_graph_us(
                lambda: ops.fitq2_linear_prefill_a8(
                    x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                    w["code_id"], 128, 128, 128, w["unit"], w["centre"], out,
                ),
                dev, iters=iters, reps=reps, idle_s=idle_s,
            )
            spd = old_us / max(new_us, 1e-6)
            tops = (2.0 * M * N_b * K_b) / (new_us * 1e-6) / 1e12
            print(f"  {cname:7s} | {M:4d} | {old_us:8.1f} | {new_us:8.1f} | {spd:6.2f}x | {tops:6.1f}")
            report["bench_dense"][cname][str(M)] = {
                "old_us": round(old_us, 1),
                "new_us": round(new_us, 1),
                "speedup": round(spd, 3),
                "tops": round(tops, 1),
            }

    # ---- MoE Prefill Microbenchmark (DSV4.1 D=5120, I=1152, top_k=6, E_loc=384, M=512..2048)
    print("\n  [Benchmark C2] DSV4.1 MoE Prefill (D=5120, I=1152, top_k=6, E=384): TR=64 vs fitq2_moe_fused TR=32")
    print(f"  {'config':14s} | {'M':>4s} | {'old_us':>8s} | {'new_us':>8s} | {'speedup':>7s} | {'tok/s/L':>9s}")
    print(f"  {'-'*14}-+-{'-'*4}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*9}")
    moe_bench_ms = (512, 1024, 2048)
    ws_b = torch.empty(
        (int(ops.fitq2_moe_workspace_size(max(moe_bench_ms), DSV41_D, DSV41_H_LOCAL, DSV41_TOP_K, DSV41_E_LOCAL, 128)),),
        dtype=torch.int32,
        device=dev,
    )
    mix_codes = (["fq1p5"] * 192) + (["fq2p5"] * 115) + (["fq3p5"] * 77)
    np.random.default_rng(17).shuffle(mix_codes)
    for cfg_name, codes in (("fq2", ["fq2"] * DSV41_E_LOCAL), ("fq3", ["fq3"] * DSV41_E_LOCAL), ("mix_2p2", mix_codes)):
        layer = make_moe_layer_gpu(dev, DSV41_D, DSV41_H_LOCAL, codes, seed=9500 + len(cfg_name))
        report["bench_moe"][cfg_name] = {}
        for M in moe_bench_ms:
            x = (torch.randn((M, DSV41_D), device=dev) * 0.3).to(torch.bfloat16)
            rng = np.random.default_rng(9600 + M)
            ids = torch.from_numpy(
                np.stack([rng.choice(DSV41_E_LOCAL, size=DSV41_TOP_K, replace=False) for _ in range(M)]).astype(np.int32)
            ).to(dev)
            wt = torch.from_numpy(rng.dirichlet(np.ones(DSV41_TOP_K), size=M).astype(np.float32)).to(dev)
            out = torch.empty_like(x)
            iters = 20 if M <= 1024 else 10
            args_b = (
                x, ids, wt, layer["gu_streams"], layer["dn_streams"], layer["gu_srow"], layer["dn_srow"],
                layer["gu_out_signs"], layer["dn_out_signs"], layer["gu_sign_in"], layer["dn_sign_in"],
                layer["expert_meta"], layer["expert_map"], 128, 128, 128, 128, 128, DSV41_H_LOCAL, 10.0,
                out, ws_b, layer["max_w"],
            )
            old_us = bench_graph_us(lambda: ops.fitq2_moe_fused(*args_b), dev, iters=iters, reps=reps, idle_s=idle_s)
            new_us = bench_graph_us(lambda: ops.fitq2_moe_prefill_a8(*args_b), dev, iters=iters, reps=reps, idle_s=idle_s)
            spd = old_us / max(new_us, 1e-6)
            toks_s = M / (new_us * 1e-6)
            print(f"  {cfg_name:14s} | {M:4d} | {old_us:8.1f} | {new_us:8.1f} | {spd:6.2f}x | {toks_s:9.0f}")
            report["bench_moe"][cfg_name][str(M)] = {
                "old_us": round(old_us, 1),
                "new_us": round(new_us, 1),
                "speedup": round(spd, 3),
                "layer_tok_s": round(toks_s, 1),
            }
        del layer
        torch.cuda.empty_cache()
    del ws_b
    return report


def run_cpu_check() -> int:
    assert len(ALL_15_CODES) == 15 and len(ALL_16_CODES) == 16
    for cname in ALL_16_CODES:
        assert cname in CODE_IDS and cname in CODE_WORDS and cname in CODE_CENTRE and cname in CODE_UNIT_HEX
        assert code_unit(cname) > 0.0
    assert code_bytes_matrix("fq6", 1024, 4096) == (4096 // 16) * (1024 // 16) * 48 * 4
    assert code_bytes_matrix("plain8", 1024, 4096) == 1024 * 4096
    print("test_fitq2_track3_gpu: CPU table & helper self-check PASSED (16 codes verified).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Track 3 SM80 FITQ 2.0 GPU parity & microbenchmark harness")
    ap.add_argument("--so", type=Path, default=None, help="Path to built _fitq2_C.so")
    ap.add_argument("--cpu-check", action="store_true", help="Run CPU-only metadata/helper check and exit")
    ap.add_argument("--only", choices=("all", "kernel-a", "kernel-b", "kernel-c"), default="all")
    ap.add_argument("--skip-bench", action="store_true", help="Run parity & CUDA Graph checks only")
    ap.add_argument("--reps", type=int, default=5, help="Timed repetitions per benchmark point")
    ap.add_argument("--idle-s", type=float, default=0.05, help="Cool-down sleep between timed windows")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    if args.cpu_check:
        return run_cpu_check()
    if args.so is None:
        ap.error("--so /path/to/_fitq2_C.so is required unless --cpu-check is specified")

    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required for test_fitq2_track3_gpu.py", file=sys.stderr)
        return 2

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    ops = load_ops(args.so)
    print(f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Extension: {args.so.resolve()}")

    report: dict[str, Any] = {
        "device": {"name": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count},
        "so": str(args.so.resolve()),
    }
    run_bench = not args.skip_bench
    if args.only in ("all", "kernel-a"):
        report["kernel_a"] = test_kernel_a(ops, dev, run_bench=run_bench, reps=args.reps, idle_s=args.idle_s)
    if args.only in ("all", "kernel-b"):
        report["kernel_b"] = test_kernel_b(ops, dev, run_bench=run_bench, reps=args.reps, idle_s=args.idle_s)
    if args.only in ("all", "kernel-c"):
        report["kernel_c"] = test_kernel_c(ops, dev, run_bench=run_bench, reps=args.reps, idle_s=args.idle_s)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json}")

    print("\nTRACK3_GPU_SUITE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
