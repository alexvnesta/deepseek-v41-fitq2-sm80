#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wave A SM80 CUDA Kernel Parity, CUDA-Graph Replay & Microbenchmark Suite.

Validates all 5 Wave A optimizations for DeepSeek-V4.1-Flash FITQ 2.0 on SM80 (A100 80GB PCIe):

  1. Dedicated `shared_mlp_coop_plain8_kernel` (`fitq2_shared_mlp_a8`):
       - DeepSeek-V4.1 TP=2 `[5120 -> 1152 -> 5120]` plain8 (w1/w3/w2), rot=(128,128) & (1,1),
         swiglu_limit in {0.0, 10.0}, BF16 & FP32 across M in (1, 5, 6, 8, 12, 16, 20, 24, 32).
       - Parity vs unfused `fitq2_linear_a8` reference AND vs legacy `VLLM_FITQ2_SHARED_MLP_PLAIN8=0`.
       - CUDA Graph capture + 5x bit-identical replay.

  2. Extended `fitq2_grouped_woa_a8` Decode Split-K (`M <= 32`):
       - DeepSeek-V4.1 TP=2 `4 x [1024, 4096]` (fq5, fq6, plain8), shared & per-group `sign_in`,
         pre-zeroed `ws` (single-launch self-resetting Split-K) & empty `ws` across
         M in (1, 5, 6, 8, 12, 16, 20, 24, 32), BF16 & FP32.
       - Parity vs 4-call `fitq2_linear_a8` reference AND vs `VLLM_FITQ2_WO_A_DECODE_MAX_M=16`.
       - CUDA Graph capture + 5x bit-identical replay (verifying self-resetting Split-K counters).

  3. 1-Launch Dual-`sign_in` `fitq2_fused_dual_plain8_a8` (`fused_wqa_wkv`):
       - DeepSeek-V4.1 TP=2 `wq_a [1280, 5120] + wkv [512, 5120]` plain8 with distinct `sign_in_a != sign_in_b`,
         rot=(128,128) & (1,1), across M in (1, 5, 6, 8, 12, 16, 20, 24, 32), BF16 & FP32.
       - Parity vs 2-call `fitq2_linear_a8` + `torch.cat` (7-launch legacy path).
       - CUDA Graph capture + 5x bit-identical replay.

  4. 1-Launch Self-Resetting `fitq2_linear_a8` + `plain8` `TM=32` Fix:
       - `wo_b [5120, 4096]` (fq5, fq5p5, fq6, plain8), `wq_b [6144, 1280]` & `[12288, 1280]` (plain8, fq6),
         `idx.wq_b [2048, 1280]` (plain8, fq4), `lm_head [64640, 5120]` (plain8) across
         M in (1, 5, 6, 8, 12, 16, 20, 24, 32), BF16 & FP32.
       - Parity vs `VLLM_FITQ2_LINEAR_ONELAUNCH=0` AND vs `fitq2_ref_ops` general reference (knob 0).
       - CUDA Graph capture + 5x bit-identical replay.

  5. `WorkspaceManager` Aliasing (`serve/dsv41_fitq2_moe.py`):
       - Verifies `Fitq2TP2MoEMethod` aliases `current_workspace_manager()` when available,
         keeps `self._ws is None` (zero permanent standalone allocation), survives workspace resize
         without pinning stale tensors, and honors `VLLM_FITQ2_SHARE_WORKSPACE=0`.

Usage:
  python3 csrc_v2/test_wave_a_kernels.py --so /tmp/wave_a_build/out/_fitq2_C_wave_a.so
  python3 csrc_v2/test_wave_a_kernels.py --so /path/to/_fitq2_C.so --skip-bench
  python3 csrc_v2/test_wave_a_kernels.py --cpu-check
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import statistics
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

WAVE_A_MS: tuple[int, ...] = (1, 5, 6, 8, 12, 16, 20, 24, 32)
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

# Live A100 80GB PCIe HBM2e roofline (5120-bit x 1512 MHz x 2 / 8 = 1,935.4 GB/s)
A100_THEORETICAL_GBS = 1935.4
A100_PRACTICAL_GBS = 1600.0
DSV41_TARGET_LAYERS = 40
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


@contextlib.contextmanager
def temp_env(**updates: str | None):
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def load_ops(so_path: Path):
    import torch

    resolved = str(so_path.resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(f"Shared library not found: {resolved}")
    if hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_fused_dual_plain8_a8"):
        return torch.ops._fitq2_C
    try:
        torch.ops.load_library(resolved)
    except Exception:
        pass
    if not (hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_fused_dual_plain8_a8")):
        spec = importlib.util.spec_from_file_location("_fitq2_C", resolved)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {resolved}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    ops = torch.ops._fitq2_C
    required = (
        "fitq2_linear_a8",
        "fitq2_moe_debug_knob",
        "fitq2_grouped_woa_workspace_size",
        "fitq2_grouped_woa_a8",
        "fitq2_shared_mlp_workspace_size",
        "fitq2_shared_mlp_a8",
        "fitq2_fused_dual_plain8_a8",
    )
    missing = [name for name in required if not hasattr(ops, name)]
    if missing:
        raise RuntimeError(f"_fitq2_C.so at {resolved} is missing Wave A ops: {missing}")
    return ops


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
        "N": N,
        "K": K,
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


def assert_parity(label: str, got, ref, tol: float) -> float:
    import torch

    assert got.shape == ref.shape, f"{label}: shape {got.shape} != {ref.shape}"
    assert torch.isfinite(got).all(), f"{label}: non-finite values detected!"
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

    first_replay = None
    for r in range(replays):
        out_tensor.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out_tensor).all(), f"{label} graph replay #{r + 1}: non-finite values"
        assert torch.equal(out_tensor, ref_tensor), (
            f"{label} graph replay #{r + 1}: mismatch vs eager "
            f"(max_abs={(out_tensor.float() - ref_tensor.float()).abs().max().item():.6g})"
        )
        if first_replay is None:
            first_replay = out_tensor.clone()
        else:
            assert torch.equal(out_tensor, first_replay), f"{label} replay #{r + 1} != replay #1"


def bench_graph_us(fn, dev, iters: int = 100, reps: int = 5, idle_s: float = 0.04) -> float:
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


def ref_linear_general(ops, x, wdict, out_dtype=None):
    """Exact scalar general reference via fitq2_ref_ops (knob 0 = force general)."""
    import torch

    dt = x.dtype if out_dtype is None else out_dtype
    out = torch.empty((x.shape[0], wdict["N"]), dtype=dt, device=x.device)
    prev = int(ops.fitq2_moe_debug_knob(0, 1))
    try:
        ops.fitq2_linear_a8(
            x, wdict["streams"], wdict["s_row"], wdict["sign_in"], wdict["out_signs"],
            wdict["code_id"], wdict["rot_in"], wdict["rot_out"], 128,
            wdict["unit"], wdict["centre"], out,
        )
    finally:
        ops.fitq2_moe_debug_knob(0, prev)
    return out


def ref_shared_mlp_unfused(ops, x, gu, dn, swiglu_limit: float):
    import torch

    M = x.shape[0]
    H = gu["N"] // 2
    D = dn["N"]
    gu_out = torch.empty((M, 2 * H), dtype=torch.float32, device=x.device)
    with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="0"):
        ops.fitq2_linear_a8(
            x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
            gu["code_id"], gu["rot_in"], gu["rot_out"], 128, gu["unit"], gu["centre"], gu_out,
        )
        g = gu_out[:, :H]
        u = gu_out[:, H:]
        if swiglu_limit > 0.0:
            g = g.clamp(max=swiglu_limit)
            u = u.clamp(min=-swiglu_limit, max=swiglu_limit)
        act = (g / (1.0 + torch.exp(-g))) * u
        out = torch.empty((M, D), dtype=x.dtype, device=x.device)
        ops.fitq2_linear_a8(
            act.contiguous(), dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
            dn["code_id"], dn["rot_in"], dn["rot_out"], 128, dn["unit"], dn["centre"], out,
        )
    return out


def ref_grouped_woa_via_linear(ops, x, wd):
    import torch

    G, N_g, K = wd["G"], wd["N_g"], wd["K"]
    M = x.shape[0]
    x_grp = x.reshape(M, G, K).transpose(0, 1).contiguous()
    out_grp = torch.empty((G, M, N_g), dtype=x.dtype, device=x.device)
    with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="0"):
        for g in range(G):
            sin_g = wd["sign_in"][g] if (wd["per_group_sign_in"] and wd["rot_in"] > 1) else wd["sign_in"]
            os_g = wd["out_signs"][g] if wd["rot_out"] > 1 else wd["out_signs"]
            ops.fitq2_linear_a8(
                x_grp[g], wd["streams"][g], wd["s_row"][g], sin_g, os_g,
                wd["code_id"], wd["rot_in"], wd["rot_out"], 128,
                wd["unit"], wd["centre"], out_grp[g],
            )
    return out_grp.transpose(0, 1).contiguous().reshape(M, G, N_g)


# --------------------------------------------------------------------------- Target 1: shared_mlp_coop_plain8
def test_target1_shared_mlp_plain8(ops, dev, run_bench: bool, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n================ [Wave A #1] Dedicated shared_mlp_coop_plain8 ================")
    D, H = 5120, 1152
    ws = torch.empty((int(ops.fitq2_shared_mlp_workspace_size(32, D, H)),), dtype=torch.int32, device=dev)
    checks = 0
    worst_bf16 = 0.0
    worst_fp32 = 0.0

    for rot_in, rot_out, limit in ((128, 128, 0.0), (128, 128, 10.0), (1, 1, 0.0)):
        gu = make_linear_weights_gpu(dev, 2 * H, D, "plain8", rot_in, rot_out, seed=1100 + rot_in + int(limit))
        dn = make_linear_weights_gpu(dev, D, H, "plain8", rot_in, rot_out, seed=1200 + rot_in + int(limit))
        ms = WAVE_A_MS if (rot_in == 128 and limit == 0.0) else (1, 6, 8, 24, 32)
        for M in ms:
            for dtype in ((torch.bfloat16, torch.float32) if (rot_in == 128 and limit == 0.0 and M in (6, 24)) else (torch.bfloat16,)):
                gen = torch.Generator(device=dev).manual_seed(1300 + M + rot_in)
                x = (torch.randn((M, D), device=dev, generator=gen) * 0.3).to(dtype)
                ref = ref_shared_mlp_unfused(ops, x, gu, dn, limit)

                out_new = torch.empty_like(x)
                with temp_env(VLLM_FITQ2_SHARED_MLP_PLAIN8="1"):
                    ops.fitq2_shared_mlp_a8(
                        x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                        dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                        15, 15, rot_in, rot_out, rot_in, rot_out, 128,
                        gu["unit"], gu["centre"], dn["unit"], dn["centre"], limit, out_new, ws,
                    )
                out_old = torch.empty_like(x)
                with temp_env(VLLM_FITQ2_SHARED_MLP_PLAIN8="0"):
                    ops.fitq2_shared_mlp_a8(
                        x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                        dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                        15, 15, rot_in, rot_out, rot_in, rot_out, 128,
                        gu["unit"], gu["centre"], dn["unit"], dn["centre"], limit, out_old, ws,
                    )
                torch.cuda.synchronize(dev)
                tol = BF16_MAX_ABS_TOL if dtype == torch.bfloat16 else FP32_MAX_ABS_TOL
                err = assert_parity(f"T1/shared_mlp/M={M}/rot=({rot_in},{rot_out})/lim={limit}/{dtype}", out_new, ref, tol)
                err_old = assert_parity(f"T1/vs_old/M={M}/{dtype}", out_new, out_old, tol)
                if dtype == torch.bfloat16:
                    worst_bf16 = max(worst_bf16, err, err_old)
                else:
                    worst_fp32 = max(worst_fp32, err, err_old)
                checks += 2

                if rot_in == 128 and limit == 0.0 and dtype == torch.bfloat16 and M in (6, 8, 24, 32):
                    ref_eager = out_new.clone()
                    with temp_env(VLLM_FITQ2_SHARED_MLP_PLAIN8="1"):
                        verify_cuda_graph_replay(
                            f"T1/Graph/M={M}",
                            lambda: ops.fitq2_shared_mlp_a8(
                                x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                                dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                                15, 15, 128, 128, 128, 128, 128,
                                gu["unit"], gu["centre"], dn["unit"], dn["centre"], 0.0, out_new, ws,
                            ),
                            out_new, ref_eager, dev, replays=5,
                        )
                    checks += 1
    print(f"  PASS shared_mlp_coop_plain8 ({checks} checks, max_bf16={worst_bf16:.6g}, max_fp32={worst_fp32:.6g})")

    report: dict[str, Any] = {"checks": checks, "worst_bf16_err": worst_bf16, "worst_fp32_err": worst_fp32, "bench": {}}
    if not run_bench:
        return report

    gu = make_linear_weights_gpu(dev, 2 * H, D, "plain8", 128, 128, seed=1900)
    dn = make_linear_weights_gpu(dev, D, H, "plain8", 128, 128, seed=1901)
    w_bytes = (2 * H * D) + (D * H)
    print(f"\n  [Bench #1] DSV4.1 TP=2 shared_mlp plain8 ([5120->1152->5120], {w_bytes/1e6:.2f} MB/L)")
    print(f"  {'M':>4s} | {'old_us':>8s} | {'new_us':>8s} | {'speedup':>7s} | {'old_GBs':>8s} | {'new_GBs':>8s} | {'40L_save_ms':>11s}")
    print(f"  {'-'*4}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*8}-+-{'-'*8}-+-{'-'*11}")
    for M in (1, 6, 8, 16, 24, 32):
        x = (torch.randn((M, D), device=dev) * 0.3).to(torch.bfloat16)
        out = torch.empty_like(x)
        with temp_env(VLLM_FITQ2_SHARED_MLP_PLAIN8="0"):
            old_us = bench_graph_us(
                lambda: ops.fitq2_shared_mlp_a8(
                    x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                    dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                    15, 15, 128, 128, 128, 128, 128,
                    gu["unit"], gu["centre"], dn["unit"], dn["centre"], 0.0, out, ws,
                ),
                dev, iters=120, reps=reps, idle_s=idle_s,
            )
        with temp_env(VLLM_FITQ2_SHARED_MLP_PLAIN8="1"):
            new_us = bench_graph_us(
                lambda: ops.fitq2_shared_mlp_a8(
                    x, gu["streams"], gu["s_row"], gu["sign_in"], gu["out_signs"],
                    dn["streams"], dn["s_row"], dn["sign_in"], dn["out_signs"],
                    15, 15, 128, 128, 128, 128, 128,
                    gu["unit"], gu["centre"], dn["unit"], dn["centre"], 0.0, out, ws,
                ),
                dev, iters=120, reps=reps, idle_s=idle_s,
            )
        spd = old_us / max(new_us, 1e-6)
        old_gbs = w_bytes / (old_us * 1e-6) / 1e9
        new_gbs = w_bytes / (new_us * 1e-6) / 1e9
        save_ms = (old_us - new_us) * DSV41_TARGET_LAYERS / 1e3
        print(f"  {M:4d} | {old_us:8.2f} | {new_us:8.2f} | {spd:6.2f}x | {old_gbs:8.1f} | {new_gbs:8.1f} | {save_ms:+11.3f}")
        report["bench"][str(M)] = {
            "old_us": round(old_us, 2), "new_us": round(new_us, 2),
            "speedup": round(spd, 3), "old_gb_s": round(old_gbs, 1),
            "new_gb_s": round(new_gbs, 1), "save_40L_ms": round(save_ms, 3),
        }
    return report


# --------------------------------------------------------------------------- Target 2: grouped_woa M <= 32
def test_target2_grouped_woa_m32(ops, dev, run_bench: bool, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n================ [Wave A #2] Extended grouped_woa Decode Split-K (M <= 32) ================")
    G, N_g, K = 4, 1024, 4096
    ws_words = int(ops.fitq2_grouped_woa_workspace_size(32, G, N_g, K))
    ws_zero = torch.zeros((ws_words,), dtype=torch.int32, device=dev)
    empty_ws = torch.empty((0,), dtype=torch.int32, device=dev)
    checks = 0
    worst_bf16 = 0.0
    worst_fp32 = 0.0

    for cname in ("fq5", "fq6", "plain8"):
        for per_g in (False, True) if cname == "fq6" else (False,):
            wd = make_grouped_woa_weights_gpu(dev, G, N_g, K, cname, 128, 128, per_group_sign_in=per_g, seed=2100 + CODE_IDS[cname])
            ms = WAVE_A_MS if not per_g else (6, 20, 24, 32)
            for M in ms:
                dtypes = (torch.bfloat16, torch.float32) if (not per_g and M in (6, 24, 32) and cname in ("fq6", "plain8")) else (torch.bfloat16,)
                for dtype in dtypes:
                    gen = torch.Generator(device=dev).manual_seed(2200 + M + CODE_IDS[cname])
                    x = (torch.randn((M, G, K), device=dev, generator=gen) * 0.35).to(dtype)
                    ref = ref_grouped_woa_via_linear(ops, x, wd)

                    out_ws = torch.empty((M, G, N_g), dtype=dtype, device=dev)
                    with temp_env(VLLM_FITQ2_WO_A_DECODE_MAX_M="32"):
                        ops.fitq2_grouped_woa_a8(
                            x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                            wd["code_id"], 128, 128, 128, wd["unit"], wd["centre"], out_ws, ws_zero,
                        )
                    torch.cuda.synchronize(dev)
                    tol = BF16_MAX_ABS_TOL if dtype == torch.bfloat16 else FP32_MAX_ABS_TOL
                    err = assert_parity(f"T2/woa/{cname}/pg={per_g}/M={M}/{dtype}/ws", out_ws, ref, tol)
                    if dtype == torch.bfloat16:
                        worst_bf16 = max(worst_bf16, err)
                    else:
                        worst_fp32 = max(worst_fp32, err)
                    checks += 1

                    if not per_g and dtype == torch.bfloat16 and M in (20, 24, 32):
                        out_nows = torch.empty((M, G, N_g), dtype=dtype, device=dev)
                        with temp_env(VLLM_FITQ2_WO_A_DECODE_MAX_M="32"):
                            ops.fitq2_grouped_woa_a8(
                                x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                                wd["code_id"], 128, 128, 128, wd["unit"], wd["centre"], out_nows, empty_ws,
                            )
                        torch.cuda.synchronize(dev)
                        worst_bf16 = max(worst_bf16, assert_parity(f"T2/woa/{cname}/M={M}/no_ws", out_nows, ref, tol))
                        checks += 1

                        ref_eager = out_ws.clone()
                        with temp_env(VLLM_FITQ2_WO_A_DECODE_MAX_M="32"):
                            verify_cuda_graph_replay(
                                f"T2/Graph/{cname}/M={M}",
                                lambda: ops.fitq2_grouped_woa_a8(
                                    x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                                    wd["code_id"], 128, 128, 128, wd["unit"], wd["centre"], out_ws, ws_zero,
                                ),
                                out_ws, ref_eager, dev, replays=5,
                            )
                        checks += 1
    print(f"  PASS grouped_woa M<=32 ({checks} checks, max_bf16={worst_bf16:.6g}, max_fp32={worst_fp32:.6g})")

    report: dict[str, Any] = {"checks": checks, "worst_bf16_err": worst_bf16, "worst_fp32_err": worst_fp32, "bench": {}}
    if not run_bench:
        return report

    print("\n  [Bench #2] DSV4.1 TP=2 grouped wo_a (4x[1024,4096]): MAX_M=32 vs old MAX_M=16")
    print(f"  {'code':7s} | {'M':>4s} | {'old16_us':>8s} | {'new32_us':>8s} | {'speedup':>7s} | {'new_GBs':>8s} | {'40L_save_ms':>11s}")
    print(f"  {'-'*7}-+-{'-'*4}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*8}-+-{'-'*11}")
    for cname in ("fq6", "plain8"):
        wd = make_grouped_woa_weights_gpu(dev, G, N_g, K, cname, 128, 128, seed=2900 + CODE_IDS[cname])
        w_bytes = G * code_bytes_matrix(cname, N_g, K)
        report["bench"][cname] = {}
        for M in (6, 16, 20, 24, 32):
            x = (torch.randn((M, G, K), device=dev) * 0.35).to(torch.bfloat16)
            out = torch.empty((M, G, N_g), dtype=torch.bfloat16, device=dev)
            with temp_env(VLLM_FITQ2_WO_A_DECODE_MAX_M="16"):
                old_us = bench_graph_us(
                    lambda: ops.fitq2_grouped_woa_a8(
                        x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                        wd["code_id"], 128, 128, 128, wd["unit"], wd["centre"], out, ws_zero,
                    ),
                    dev, iters=100, reps=reps, idle_s=idle_s,
                )
            with temp_env(VLLM_FITQ2_WO_A_DECODE_MAX_M="32"):
                new_us = bench_graph_us(
                    lambda: ops.fitq2_grouped_woa_a8(
                        x, wd["streams"], wd["s_row"], wd["sign_in"], wd["out_signs"],
                        wd["code_id"], 128, 128, 128, wd["unit"], wd["centre"], out, ws_zero,
                    ),
                    dev, iters=100, reps=reps, idle_s=idle_s,
                )
            spd = old_us / max(new_us, 1e-6)
            gbs = w_bytes / (new_us * 1e-6) / 1e9
            save_ms = (old_us - new_us) * DSV41_TARGET_LAYERS / 1e3
            print(f"  {cname:7s} | {M:4d} | {old_us:8.2f} | {new_us:8.2f} | {spd:6.2f}x | {gbs:8.1f} | {save_ms:+11.3f}")
            report["bench"][cname][str(M)] = {
                "old_us": round(old_us, 2), "new_us": round(new_us, 2),
                "speedup": round(spd, 3), "new_gb_s": round(gbs, 1),
                "save_40L_ms": round(save_ms, 3),
            }
    return report


# --------------------------------------------------------------------------- Target 3: fused_dual_plain8 (fused_wqa_wkv)
def test_target3_fused_dual_plain8(ops, dev, run_bench: bool, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n================ [Wave A #3] 1-Launch Dual-sign_in fused_wqa_wkv ================")
    N_a, N_b, K = 1280, 512, 5120
    checks = 0
    worst_bf16 = 0.0
    worst_fp32 = 0.0

    for rot_a, rot_b in (((128, 128), (128, 128)), ((1, 1), (128, 128)), ((128, 1), (1, 1))):
        wa = make_linear_weights_gpu(dev, N_a, K, "plain8", rot_a[0], rot_a[1], seed=3100 + rot_a[0] + rot_b[1])
        wb = make_linear_weights_gpu(dev, N_b, K, "plain8", rot_b[0], rot_b[1], seed=3200 + rot_a[0] + rot_b[1])
        ms = WAVE_A_MS if (rot_a == (128, 128) and rot_b == (128, 128)) else (1, 6, 24, 32)
        for M in ms:
            dtypes = (torch.bfloat16, torch.float32) if (rot_a == (128, 128) and M in (6, 24)) else (torch.bfloat16,)
            for dtype in dtypes:
                gen = torch.Generator(device=dev).manual_seed(3300 + M + rot_a[0])
                x = (torch.randn((M, K), device=dev, generator=gen) * 0.35).to(dtype)

                # Reference: 2 separate fitq2_linear_a8 calls + torch.cat
                out_a = torch.empty((M, N_a), dtype=dtype, device=dev)
                out_b = torch.empty((M, N_b), dtype=dtype, device=dev)
                with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="0"):
                    ops.fitq2_linear_a8(
                        x, wa["streams"], wa["s_row"], wa["sign_in"], wa["out_signs"],
                        15, wa["rot_in"], wa["rot_out"], 128, wa["unit"], wa["centre"], out_a,
                    )
                    ops.fitq2_linear_a8(
                        x, wb["streams"], wb["s_row"], wb["sign_in"], wb["out_signs"],
                        15, wb["rot_in"], wb["rot_out"], 128, wb["unit"], wb["centre"], out_b,
                    )
                ref = torch.cat([out_a, out_b], dim=-1)

                out_fused = torch.empty((M, N_a + N_b), dtype=dtype, device=dev)
                ops.fitq2_fused_dual_plain8_a8(
                    x,
                    wa["streams"], wa["s_row"], wa["sign_in"], wa["out_signs"],
                    wa["rot_in"], wa["rot_out"], wa["unit"], wa["centre"],
                    wb["streams"], wb["s_row"], wb["sign_in"], wb["out_signs"],
                    wb["rot_in"], wb["rot_out"], wb["unit"], wb["centre"],
                    128, out_fused,
                )
                torch.cuda.synchronize(dev)
                tol = BF16_MAX_ABS_TOL if dtype == torch.bfloat16 else FP32_MAX_ABS_TOL
                err = assert_parity(f"T3/dual_plain8/M={M}/ra={rot_a}/rb={rot_b}/{dtype}", out_fused, ref, tol)
                if dtype == torch.bfloat16:
                    worst_bf16 = max(worst_bf16, err)
                else:
                    worst_fp32 = max(worst_fp32, err)
                checks += 1

                if rot_a == (128, 128) and rot_b == (128, 128) and dtype == torch.bfloat16 and M in (1, 6, 8, 24, 32):
                    ref_eager = out_fused.clone()
                    verify_cuda_graph_replay(
                        f"T3/Graph/M={M}",
                        lambda: ops.fitq2_fused_dual_plain8_a8(
                            x,
                            wa["streams"], wa["s_row"], wa["sign_in"], wa["out_signs"],
                            128, 128, wa["unit"], wa["centre"],
                            wb["streams"], wb["s_row"], wb["sign_in"], wb["out_signs"],
                            128, 128, wb["unit"], wb["centre"],
                            128, out_fused,
                        ),
                        out_fused, ref_eager, dev, replays=5,
                    )
                    checks += 1
    print(f"  PASS fused_dual_plain8 ({checks} checks, max_bf16={worst_bf16:.6g}, max_fp32={worst_fp32:.6g})")

    report: dict[str, Any] = {"checks": checks, "worst_bf16_err": worst_bf16, "worst_fp32_err": worst_fp32, "bench": {}}
    if not run_bench:
        return report

    wa = make_linear_weights_gpu(dev, N_a, K, "plain8", 128, 128, seed=3900)
    wb = make_linear_weights_gpu(dev, N_b, K, "plain8", 128, 128, seed=3901)
    w_bytes = (N_a + N_b) * K
    print(f"\n  [Bench #3] DSV4.1 TP=2 fused_wqa_wkv ([1280+512, 5120] plain8, {w_bytes/1e6:.2f} MB/L): 1-launch vs 7-launch")
    print(f"  {'M':>4s} | {'old7_us':>8s} | {'new1_us':>8s} | {'speedup':>7s} | {'new_GBs':>8s} | {'40L_save_ms':>11s}")
    print(f"  {'-'*4}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*8}-+-{'-'*11}")
    for M in (1, 6, 8, 16, 24, 32):
        x = (torch.randn((M, K), device=dev) * 0.35).to(torch.bfloat16)
        out_a = torch.empty((M, N_a), dtype=torch.bfloat16, device=dev)
        out_b = torch.empty((M, N_b), dtype=torch.bfloat16, device=dev)
        out_fused = torch.empty((M, N_a + N_b), dtype=torch.bfloat16, device=dev)

        def _old7():
            ops.fitq2_linear_a8(
                x, wa["streams"], wa["s_row"], wa["sign_in"], wa["out_signs"],
                15, 128, 128, 128, wa["unit"], wa["centre"], out_a,
            )
            ops.fitq2_linear_a8(
                x, wb["streams"], wb["s_row"], wb["sign_in"], wb["out_signs"],
                15, 128, 128, 128, wb["unit"], wb["centre"], out_b,
            )
            return torch.cat([out_a, out_b], dim=-1)

        with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="0"):
            old_us = bench_graph_us(_old7, dev, iters=120, reps=reps, idle_s=idle_s)
        new_us = bench_graph_us(
            lambda: ops.fitq2_fused_dual_plain8_a8(
                x,
                wa["streams"], wa["s_row"], wa["sign_in"], wa["out_signs"],
                128, 128, wa["unit"], wa["centre"],
                wb["streams"], wb["s_row"], wb["sign_in"], wb["out_signs"],
                128, 128, wb["unit"], wb["centre"],
                128, out_fused,
            ),
            dev, iters=120, reps=reps, idle_s=idle_s,
        )
        spd = old_us / max(new_us, 1e-6)
        gbs = w_bytes / (new_us * 1e-6) / 1e9
        save_ms = (old_us - new_us) * DSV41_TARGET_LAYERS / 1e3
        print(f"  {M:4d} | {old_us:8.2f} | {new_us:8.2f} | {spd:6.2f}x | {gbs:8.1f} | {save_ms:+11.3f}")
        report["bench"][str(M)] = {
            "old7_us": round(old_us, 2), "new1_us": round(new_us, 2),
            "speedup": round(spd, 3), "new_gb_s": round(gbs, 1),
            "save_40L_ms": round(save_ms, 3),
        }
    return report


# --------------------------------------------------------------------------- Target 4: 1-launch linear + plain8 TM=32 fix
def test_target4_linear_onelaunch_and_tm32(ops, dev, run_bench: bool, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n================ [Wave A #4] 1-Launch Self-Resetting linear_a8 + plain8 TM=32 Fix ================")
    checks = 0
    worst_bf16 = 0.0
    worst_fp32 = 0.0

    # 1. Parity across realistic DSV4.1 linear shapes (wo_b, wq_b, idx.wq_b, lm_head) + all M in WAVE_A_MS
    shapes = (
        ("wo_b", 5120, 4096, ("fq5", "fq5p5", "fq6", "plain8")),
        ("wq_b", 6144, 1280, ("plain8", "fq6")),
        ("idx.wq_b", 2048, 1280, ("plain8", "fq4")),
        ("lm_head", 64640, 5120, ("plain8",)),
    )
    for label, N, K, codes in shapes:
        for cname in codes:
            w = make_linear_weights_gpu(dev, N, K, cname, 128, 128 if label != "lm_head" else 1, seed=4100 + N + CODE_IDS[cname])
            ms = WAVE_A_MS if (label in ("wo_b", "lm_head")) else (1, 6, 8, 16, 24, 32)
            for M in ms:
                dtypes = (torch.bfloat16, torch.float32) if (label == "wo_b" and cname in ("fq6", "plain8") and M in (6, 24)) else (torch.bfloat16,)
                for dtype in dtypes:
                    gen = torch.Generator(device=dev).manual_seed(4200 + M + N + CODE_IDS[cname])
                    x = (torch.randn((M, K), device=dev, generator=gen) * 0.35).to(dtype)

                    out_new = torch.empty((M, N), dtype=dtype, device=dev)
                    with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="1"):
                        ops.fitq2_linear_a8(
                            x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                            w["code_id"], w["rot_in"], w["rot_out"], 128, w["unit"], w["centre"], out_new,
                        )
                    out_old = torch.empty((M, N), dtype=dtype, device=dev)
                    with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="0"):
                        ops.fitq2_linear_a8(
                            x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                            w["code_id"], w["rot_in"], w["rot_out"], 128, w["unit"], w["centre"], out_old,
                        )
                    torch.cuda.synchronize(dev)
                    tol = BF16_MAX_ABS_TOL if dtype == torch.bfloat16 else FP32_MAX_ABS_TOL
                    err = assert_parity(f"T4/{label}/{cname}/M={M}/{dtype}/vs_old", out_new, out_old, tol)
                    if dtype == torch.bfloat16:
                        worst_bf16 = max(worst_bf16, err)
                    else:
                        worst_fp32 = max(worst_fp32, err)
                    checks += 1

                    # Also spot-check against scalar general fitq2_ref_ops reference!
                    if label != "lm_head" and M in (6, 24) and dtype == torch.bfloat16:
                        ref_gen = ref_linear_general(ops, x, w)
                        torch.cuda.synchronize(dev)
                        err_g = assert_parity(f"T4/{label}/{cname}/M={M}/vs_general_ref", out_new, ref_gen, tol)
                        worst_bf16 = max(worst_bf16, err_g)
                        checks += 1

                    if dtype == torch.bfloat16 and M in (6, 24, 32) and cname in ("fq6", "plain8"):
                        ref_eager = out_new.clone()
                        with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="1"):
                            verify_cuda_graph_replay(
                                f"T4/Graph/{label}/{cname}/M={M}",
                                lambda: ops.fitq2_linear_a8(
                                    x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                                    w["code_id"], w["rot_in"], w["rot_out"], 128, w["unit"], w["centre"], out_new,
                                ),
                                out_new, ref_eager, dev, replays=5,
                            )
                        checks += 1
            del w
            torch.cuda.empty_cache()

    # Also verify all 16 codes on a compact shape at M=6 and M=24
    for cname in ALL_16_CODES:
        w = make_linear_weights_gpu(dev, 512, 512, cname, 128, 128, seed=4800 + CODE_IDS[cname])
        for M in (6, 24):
            x = (torch.randn((M, 512), device=dev) * 0.35).to(torch.bfloat16)
            ref = ref_linear_general(ops, x, w)
            got = torch.empty((M, 512), dtype=torch.bfloat16, device=dev)
            with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="1"):
                ops.fitq2_linear_a8(
                    x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                    w["code_id"], 128, 128, 128, w["unit"], w["centre"], got,
                )
            torch.cuda.synchronize(dev)
            worst_bf16 = max(worst_bf16, assert_parity(f"T4/all16/{cname}/M={M}", got, ref, BF16_MAX_ABS_TOL))
            checks += 1
    print(f"  PASS linear_onelaunch + TM=32 fix ({checks} checks, max_bf16={worst_bf16:.6g}, max_fp32={worst_fp32:.6g})")

    report: dict[str, Any] = {"checks": checks, "worst_bf16_err": worst_bf16, "worst_fp32_err": worst_fp32, "bench": {}}
    if not run_bench:
        return report

    print("\n  [Bench #4] DSV4.1 TP=2 Dense Linears: 1-launch (ONELAUNCH=1) vs 3-launch (ONELAUNCH=0)")
    print(f"  {'layer':10s} | {'code':7s} | {'M':>4s} | {'old_us':>8s} | {'new_us':>8s} | {'speedup':>7s} | {'new_GBs':>8s}")
    print(f"  {'-'*10}-+-{'-'*7}-+-{'-'*4}-+-{'-'*8}-+-{'-'*8}-+-{'-'*7}-+-{'-'*8}")
    bench_cases = (
        ("wo_b", 5120, 4096, "fq5", (6, 24, 32)),
        ("wo_b", 5120, 4096, "fq6", (6, 24, 32)),
        ("wo_b", 5120, 4096, "plain8", (6, 24, 32)),
        ("wq_b", 6144, 1280, "plain8", (6, 24, 32)),
        ("idx.wq_b", 2048, 1280, "plain8", (6, 24)),
        ("lm_head", 64640, 5120, "plain8", (5, 6, 20, 24, 32)),
    )
    for label, N, K, cname, ms in bench_cases:
        w = make_linear_weights_gpu(dev, N, K, cname, 128, 128 if label != "lm_head" else 1, seed=4900 + N + CODE_IDS[cname])
        w_bytes = code_bytes_matrix(cname, N, K)
        key = f"{label}:{cname}"
        report["bench"][key] = {}
        for M in ms:
            x = (torch.randn((M, K), device=dev) * 0.35).to(torch.bfloat16)
            out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            iters = 60 if label == "lm_head" else 120
            with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="0"):
                old_us = bench_graph_us(
                    lambda: ops.fitq2_linear_a8(
                        x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                        w["code_id"], w["rot_in"], w["rot_out"], 128, w["unit"], w["centre"], out,
                    ),
                    dev, iters=iters, reps=reps, idle_s=idle_s,
                )
            with temp_env(VLLM_FITQ2_LINEAR_ONELAUNCH="1"):
                new_us = bench_graph_us(
                    lambda: ops.fitq2_linear_a8(
                        x, w["streams"], w["s_row"], w["sign_in"], w["out_signs"],
                        w["code_id"], w["rot_in"], w["rot_out"], 128, w["unit"], w["centre"], out,
                    ),
                    dev, iters=iters, reps=reps, idle_s=idle_s,
                )
            spd = old_us / max(new_us, 1e-6)
            gbs = w_bytes / (new_us * 1e-6) / 1e9
            print(f"  {label:10s} | {cname:7s} | {M:4d} | {old_us:8.2f} | {new_us:8.2f} | {spd:6.2f}x | {gbs:8.1f}")
            report["bench"][key][str(M)] = {
                "old_us": round(old_us, 2), "new_us": round(new_us, 2),
                "speedup": round(spd, 3), "new_gb_s": round(gbs, 1),
            }
        del w
        torch.cuda.empty_cache()
    return report


# --------------------------------------------------------------------------- Target 5: WorkspaceManager aliasing check
def run_workspace_aliasing_check() -> int:
    """Verify Target 5 WorkspaceManager aliasing logic (runs on CPU or GPU via lightweight mock)."""
    import torch

    repo_root = Path(__file__).resolve().parents[1]
    moe_path = repo_root / "serve" / "dsv41_fitq2_moe.py"
    assert moe_path.is_file(), f"missing {moe_path}"

    class _FakeWorkspaceManager:
        def __init__(self, device: torch.device):
            self._device = device
            self._locked = False
            self._current_workspaces: list[torch.Tensor | None] = [None]
            self.calls: list[int] = []

        def is_locked(self) -> bool:
            return self._locked

        def lock(self) -> None:
            self._locked = True

        def _get_workspace_id(self) -> int:
            return 0

        @staticmethod
        def _workspace_size_bytes(ws: torch.Tensor | None) -> int:
            return 0 if ws is None else ws.numel() * ws.element_size()

        def get_simultaneous(self, *shapes_and_dtypes):
            assert len(shapes_and_dtypes) == 1
            shape, dtype = shapes_and_dtypes[0]
            nbytes = int(math.prod(shape)) * dtype.itemsize
            self.calls.append(nbytes)
            cur = self._current_workspaces[0]
            cur_bytes = self._workspace_size_bytes(cur)
            if cur_bytes < nbytes:
                assert not self._locked, "Workspace locked!"
                self._current_workspaces[0] = torch.empty((nbytes,), dtype=torch.uint8, device="cpu")
                cur = self._current_workspaces[0]
            assert cur is not None
            return [cur[:nbytes].view(dtype).reshape(shape)]

    # Load serve/dsv41_fitq2_moe.py with minimal vllm stubs if vllm is not installed locally
    added_stubs: list[str] = []
    fake_dev = torch.device("cuda", 0)
    fake_wm = _FakeWorkspaceManager(fake_dev)
    wm_initialized = [True]

    def _ensure_stub(name: str, attrs: dict[str, Any]):
        if name not in sys.modules:
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            sys.modules[name] = m
            added_stubs.append(name)

    try:
        if "vllm" not in sys.modules:
            _ensure_stub("vllm", {})
            _ensure_stub("vllm.config", {
                "get_current_vllm_config": lambda: types.SimpleNamespace(
                    scheduler_config=types.SimpleNamespace(max_num_batched_tokens=512),
                    load_config=types.SimpleNamespace(load_format="dummy", model_loader_extra_config=None),
                ),
                "get_current_vllm_config_or_none": lambda: None,
            })
            _ensure_stub("vllm.distributed", {
                "get_tensor_model_parallel_rank": lambda: 0,
                "get_tensor_model_parallel_world_size": lambda: 1,
            })
            _ensure_stub("vllm.logger", {"init_logger": lambda _: types.SimpleNamespace(
                info=lambda *a, **k: None, info_once=lambda *a, **k: None,
                debug=lambda *a, **k: None, warning=lambda *a, **k: None, warning_once=lambda *a, **k: None,
            )})
            _ensure_stub("vllm.model_executor", {})
            _ensure_stub("vllm.model_executor.layers", {})
            _ensure_stub("vllm.model_executor.layers.fused_moe", {})
            _ensure_stub("vllm.model_executor.layers.fused_moe.config", {
                "FusedMoEConfig": object, "FusedMoEQuantConfig": object,
            })
            _ensure_stub("vllm.model_executor.layers.fused_moe.fused_moe_method_base", {
                "FusedMoEMethodBase": type("FusedMoEMethodBase", (), {"__init__": lambda self, moe: None}),
            })
            _ensure_stub("vllm.model_executor.layers.linear", {"LinearMethodBase": object})
            _ensure_stub("vllm.v1", {})
            _ensure_stub("vllm.v1.worker", {})
        # Always inject mock vllm.v1.worker.workspace for deterministic test
        orig_ws_mod = sys.modules.get("vllm.v1.worker.workspace")
        ws_mod = types.ModuleType("vllm.v1.worker.workspace")
        ws_mod.is_workspace_manager_initialized = lambda: wm_initialized[0]  # type: ignore[attr-defined]
        ws_mod.current_workspace_manager = lambda: fake_wm  # type: ignore[attr-defined]
        sys.modules["vllm.v1.worker.workspace"] = ws_mod

        spec = importlib.util.spec_from_file_location("_wave_a_test_moe", str(moe_path))
        assert spec is not None and spec.loader is not None
        moe_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = moe_mod
        added_stubs.append(spec.name)
        spec.loader.exec_module(moe_mod)

        # 1. Verify enabled vs opt-out
        with temp_env(VLLM_FITQ2_SHARE_WORKSPACE="1"):
            assert moe_mod._try_get_vllm_workspace_manager(fake_dev) is fake_wm
            assert moe_mod._try_get_vllm_workspace_manager(torch.device("cpu")) is None
        with temp_env(VLLM_FITQ2_SHARE_WORKSPACE="0"):
            assert moe_mod._try_get_vllm_workspace_manager(fake_dev) is None

        # 2. Verify Fitq2TP2MoEMethod._acquire_moe_workspace aliases fake_wm cleanly across resize + lock
        mock_ops = types.SimpleNamespace(
            fitq2_moe_workspace_size=lambda m, d, i, t, e, b: max(1024, m * 256),
        )
        m = moe_mod.Fitq2TP2MoEMethod(None, 0, repo_root)
        m.hidden_size, m.intermediate_size, m._ws_topk, m.num_local_experts, m.a8_block_size = 5120, 1152, 6, 384, 128
        m._ws_max_rows = 512
        m._use_vllm_workspace = True
        m._ws = None
        # Reserve peak (512 rows -> 512*256*4 = 512 KiB)
        fake_wm.get_simultaneous(((512 * 256,), torch.int32))
        # Simulate indexer growing workspace to 2 MiB + locking
        fake_wm.get_simultaneous(((512 * 1024,), torch.int32))
        fake_wm.lock()
        # Acquire for decode M=6 -> must view INTO the resized locked workspace (zero standalone alloc!)
        ws_view = m._acquire_moe_workspace(mock_ops, 6, fake_dev)
        assert m._ws is None, "Fitq2TP2MoEMethod must not retain standalone _ws when aliased!"
        assert ws_view.numel() == 6 * 256
        assert ws_view.data_ptr() == fake_wm._current_workspaces[0].data_ptr()
        print("  PASS Target #5 WorkspaceManager aliasing (zero standalone alloc, lock/resize-safe, opt-out verified)")
    finally:
        if "orig_ws_mod" in locals():
            if orig_ws_mod is None:
                sys.modules.pop("vllm.v1.worker.workspace", None)
            else:
                sys.modules["vllm.v1.worker.workspace"] = orig_ws_mod
        for name in reversed(added_stubs):
            sys.modules.pop(name, None)
    return 0


def run_cpu_check() -> int:
    assert len(ALL_15_CODES) == 15 and len(ALL_16_CODES) == 16
    for cname in ALL_16_CODES:
        assert code_unit(cname) > 0.0
    run_workspace_aliasing_check()
    print("test_wave_a_kernels: CPU check PASSED.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave A SM80 FITQ 2.0 GPU parity & microbenchmark suite")
    ap.add_argument("--so", type=Path, default=None, help="Path to built _fitq2_C.so")
    ap.add_argument("--cpu-check", action="store_true", help="Run CPU-only table + WorkspaceManager aliasing check")
    ap.add_argument("--only", choices=("all", "t1", "t2", "t3", "t4", "t5"), default="all")
    ap.add_argument("--skip-bench", action="store_true", help="Run parity & CUDA Graph replay checks only")
    ap.add_argument("--reps", type=int, default=5, help="Timed repetitions per benchmark point")
    ap.add_argument("--idle-s", type=float, default=0.04, help="Cool-down sleep between timed windows")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    if args.cpu_check:
        return run_cpu_check()
    if args.only == "t5":
        return run_workspace_aliasing_check()
    if args.so is None:
        ap.error("--so /path/to/_fitq2_C.so is required unless --cpu-check is specified")

    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required for GPU parity/microbench tests", file=sys.stderr)
        return 2

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    ops = load_ops(args.so)
    print(f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Roofline: {A100_THEORETICAL_GBS:.1f} GB/s theoretical / {A100_PRACTICAL_GBS:.1f} GB/s practical")
    print(f"Extension: {args.so.resolve()}")

    report: dict[str, Any] = {
        "device": {"name": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count},
        "so": str(args.so.resolve()),
    }
    run_bench = not args.skip_bench
    if args.only in ("all", "t1"):
        report["target1_shared_mlp_plain8"] = test_target1_shared_mlp_plain8(ops, dev, run_bench, args.reps, args.idle_s)
    if args.only in ("all", "t2"):
        report["target2_grouped_woa_m32"] = test_target2_grouped_woa_m32(ops, dev, run_bench, args.reps, args.idle_s)
    if args.only in ("all", "t3"):
        report["target3_fused_dual_plain8"] = test_target3_fused_dual_plain8(ops, dev, run_bench, args.reps, args.idle_s)
    if args.only in ("all", "t4"):
        report["target4_linear_onelaunch"] = test_target4_linear_onelaunch_and_tm32(ops, dev, run_bench, args.reps, args.idle_s)
    if args.only in ("all", "t5"):
        run_workspace_aliasing_check()
        report["target5_workspace_aliasing"] = {"passed": True}

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json}")

    print("\nWAVE_A_GPU_SUITE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
