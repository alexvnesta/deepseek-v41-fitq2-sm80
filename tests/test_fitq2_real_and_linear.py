#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 Real-Weights Parity & fitq2_linear_a8 SM80 Benchmark / Parity Harness.

Modes (`--mode linear-parity | linear-bench | real-shard | all`):
  1. linear-parity:
       Verifies `torch.ops._fitq2_C.fitq2_linear_a8` fast path (`kKnobForceGeneral=0`) vs
       reference path (`kKnobForceGeneral=1`) AND independent `ref/fitq2/reader2/fitq_golden.py`
       FP64 golden oracle across ALL 15 `fq0p5..fq6` codes + `plain8` (`code_id=15`) on:
         - Real DeepSeek-V4.1 linear shapes:
             * attn.wq_a        [M, 5120] -> [M, 1536], plain8, rot=128/128
             * attn.wo_b        [M, 4096] -> [M, 5120], fq5p5 & fq6, rot=128/128
             * head.weight slice [M, 5120] -> [M, 4096], plain8, rot=128/1 (empty out_signs)
         - Full 16-code matrix (`fq0p5..fq6` from `vectors_v2/e2e_256x512` + `plain8` 256x512)
       across M in (1, 8, 32, 64) in BOTH `bf16` and `fp32` output dtypes, plus determinism
       and CUDA Graph capture/replay.
  2. linear-bench:
       CUDA-Graph microbenchmark comparing `fitq2_linear_a8` fast vs `kKnobForceGeneral=1`
       reference on `plain8`, `fq4`, `fq5`, `fq6` across M in (1, 8, 32, 64), reporting
       median us/call, effective HBM GB/s, % of A100 2,367 GB/s tuned peak, and speedup.
  3. real-shard:
       Loads REAL Morrowmake `DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` Layer 0 & Layer 1
       routed experts from a staged `.safetensors` shard + `fitq_manifest.json` using
       `serve/fitq2_loader.py` (`Fitq2Checkpoint(check_shards=False)`), verifies SHA-256
       digests of activated tensors, runs `fitq2_moe_fused` (fast vs general vs independent
       CPU `reader2` FP64 golden oracle on activated experts), checks CUDA Graph replay,
       and verifies exact TP=2 sharding invariance on real weights.

Pure-CPU dry-run (no GPU / no PyTorch needed):
  python3 tests/test_fitq2_real_and_linear.py --cpu-check

GPU usage:
  python3 tests/test_fitq2_real_and_linear.py --so /out/_fitq2_C.so --mode all \
    --manifest /data/fitq2_real_test/manifests/dsv41_2p60/fitq_manifest.json \
    --shard-dir /data/fitq2_real_test/dsv41_sample
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = ROOT / "serve"
REF_FITQ2 = ROOT / "ref" / "fitq2"
READER2_DIR = REF_FITQ2 / "reader2"
VECTORS_V2 = REF_FITQ2 / "vectors_v2"

for _p in (str(SERVE_DIR), str(READER2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fitq2_loader as fl  # noqa: E402
from fitq_codec import (  # noqa: E402
    CODE_TYPES_V2,
    _fwht,
    decode_rings,
    sign_bits,
)
from fitq_golden import (  # noqa: E402
    E2E_CODES_20,
    a8_quantize_block128,
)
from fitq_read import FitqFile  # noqa: E402

# --------------------------------------------------------------------------- Constants
ALL_15_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
CODE_IDS: dict[str, int] = {c: i for i, c in enumerate(ALL_15_CODES)}
CODE_IDS["plain8"] = 15
CODE_NAMES_BY_ID: dict[int, str] = {v: k for k, v in CODE_IDS.items()}
CODE_WORDS: tuple[int, ...] = (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48)

KNOB_FORCE_GENERAL = 0
KNOB_LAST_PATH = 1
PATH_FAST = 1
PATH_GENERAL = 2

A100_TUNED_PEAK_GBS = 2367.0
SWIGLU_LIMIT = 10.0

DEFAULT_MANIFEST = Path("/data/fitq2_real_test/manifests/dsv41_2p60/fitq_manifest.json")
DEFAULT_SHARD_DIR = Path("/data/fitq2_real_test/dsv41_sample")

LINEAR_PARITY_MS: tuple[int, ...] = (1, 8, 32, 64)
LINEAR_BENCH_MS: tuple[int, ...] = (1, 8, 32, 64)

_LOADED_SO_PATH: str | None = None
_LOADED_OPS: Any = None


def code_unit_f32(code: str) -> float:
    if code == "plain8":
        return 1.0
    ct = CODE_TYPES_V2[code]
    return float(struct.unpack(">f", struct.pack(">I", ct.unit_hex))[0])


def code_centre_f32(code: str) -> float:
    if code == "plain8":
        return 128.0
    return float(CODE_TYPES_V2[code].centre)


def load_fitq2_ops(so_path: str | Path | None = None):
    """Load _fitq2_C.so and return torch.ops._fitq2_C."""
    global _LOADED_SO_PATH, _LOADED_OPS
    import torch

    if so_path is None:
        so_path = os.environ.get("FITQ2_SO") or os.environ.get("VLLM_DSV41_FITQ2_EXT")
    if so_path is None:
        raise RuntimeError("No _fitq2_C.so path specified (pass --so or set FITQ2_SO)")

    resolved = str(Path(so_path).resolve())
    if _LOADED_OPS is not None:
        if _LOADED_SO_PATH != resolved:
            raise RuntimeError(f"_fitq2_C already loaded from {_LOADED_SO_PATH}, cannot reload {resolved}")
        return _LOADED_OPS

    if not Path(resolved).is_file():
        raise FileNotFoundError(f"_fitq2_C shared library not found: {resolved}")

    try:
        torch.ops.load_library(resolved)
    except Exception:
        pass
    if not (hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_linear_a8")):
        spec = importlib.util.spec_from_file_location("_fitq2_C", resolved)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not create module spec for {resolved}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    if not (hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_linear_a8")):
        raise RuntimeError(f"Loaded {resolved}, but torch.ops._fitq2_C ops were not registered")

    _LOADED_SO_PATH = resolved
    _LOADED_OPS = torch.ops._fitq2_C
    return _LOADED_OPS


def decode_input_major_tiles(streams_u32: np.ndarray, N: int, K: int, code: str) -> np.ndarray:
    """Decode FITQ 2.0 input-major streams [K/16, N/16, W] -> uint8 matrix [N, K] via reader2."""
    ct = CODE_TYPES_V2[code]
    arr = np.ascontiguousarray(streams_u32, dtype=np.uint32).reshape(K // 16, N // 16, ct.W)
    q_tiles = decode_rings(arr.reshape(-1, ct.W), 256, ct).reshape(K // 16, N // 16, 16, 16)
    return np.ascontiguousarray(q_tiles.transpose(1, 2, 0, 3).reshape(N, K))


def metrics(got: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    diff = g - r
    max_abs = float(np.abs(diff).max()) if diff.size else 0.0
    gn = float(np.linalg.norm(g))
    rn = float(np.linalg.norm(r))
    rel = float(np.linalg.norm(diff) / max(rn, 1e-30))
    cos = 1.0 if (gn == 0.0 and rn == 0.0) else float(np.dot(g, r) / max(gn * rn, 1e-30))
    return {
        "max_abs_err": max_abs,
        "rel_err": rel,
        "cos": cos,
        "ref_max": float(np.abs(r).max()) if r.size else 0.0,
    }


def linear_a8_reference_fp64(
    x_f32: np.ndarray,
    q_u8: np.ndarray,
    s_row_f32: np.ndarray,
    sig_in_bits: np.ndarray | None,
    sig_out_bits: np.ndarray | None,
    rot_in: int,
    rot_out: int,
    a8_block_size: int,
    unit: float,
    centre: float,
    dev=None,
) -> np.ndarray:
    """Exact FITQ 2.0 linear forward reference matching ref/fitq2/reader2/fitq_golden.py.

    Uses reader2 `_fwht` and `a8_quantize_block128` for exact FP32 ties-to-even block quantization,
    then computes exact block dot sums (in FP64 where integers <= 2^53 are 0-ULP exact — accelerated
    on GPU when `dev` is provided for large 5120x4096 matrices, or NumPy on CPU).
    """
    M, K = x_f32.shape
    N = q_u8.shape[0]
    b_a8 = K if a8_block_size <= 0 else min(a8_block_size, K & -K)

    x64 = x_f32.astype(np.float64)
    if rot_in > 1:
        assert sig_in_bits is not None
        s_in = np.where(sig_in_bits, -1.0, 1.0)
        x_rot = _fwht(x64 * s_in[None, :], rot_in).astype(np.float32)
    else:
        x_rot = x_f32.astype(np.float32)

    x_q, x_scale, x_bsum = a8_quantize_block128(x_rot, block_size=b_a8)
    nb = K // b_a8

    if dev is not None:
        import torch

        # Exact integer dot sums per block b (integers in [-4.1e6, 4.1e6] are exact in FP64!)
        xq_t = torch.from_numpy(x_q.reshape(M, nb, b_a8)).to(dev, dtype=torch.float64)
        xs_t = torch.from_numpy(x_scale.astype(np.float64)).to(dev)  # [M, nb]
        x_eff = (xq_t * xs_t[:, :, None]).reshape(M, K)
        # Process N in chunks of 1024 rows to keep peak GPU FP64 memory tiny (< 40 MiB)
        weighted_acc = np.empty((M, N), dtype=np.float64)
        for n0 in range(0, N, 1024):
            n1 = min(N, n0 + 1024)
            q_blk_t = torch.from_numpy(q_u8[n0:n1]).to(dev, dtype=torch.float64)
            weighted_acc[:, n0:n1] = (x_eff @ q_blk_t.T).cpu().numpy()
            del q_blk_t
        del xq_t, xs_t, x_eff
    else:
        x_q_blk = x_q.reshape(M, nb, b_a8).astype(np.int32)
        q_blk = q_u8.reshape(N, nb, b_a8).astype(np.int32)
        dot_u8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_blk, optimize=True).astype(np.int32)
        weighted_acc = (dot_u8.astype(np.float64) * x_scale[:, None, :].astype(np.float64)).sum(axis=-1)

    weighted_sum_a = (x_bsum.astype(np.float64) * x_scale.astype(np.float64)).sum(axis=-1)
    y_rot = (
        s_row_f32[None, :].astype(np.float64)
        * float(np.float32(unit))
        * (weighted_acc - float(np.float32(centre)) * weighted_sum_a[:, None])
    )
    if rot_out > 1:
        assert sig_out_bits is not None
        s_out = np.where(sig_out_bits, -1.0, 1.0)
        y = _fwht(y_rot, rot_out) * s_out[None, :]
    else:
        y = y_rot
    return y.astype(np.float32)


def _linear_hbm_bytes(N: int, K: int, code: str, rot_in: int, rot_out: int) -> int:
    """Exact HBM bytes read by fitq2_linear_a8 (weights + FP32 s_row + sign bitmasks)."""
    if code == "plain8":
        w_bytes = N * K
    else:
        W = CODE_WORDS[CODE_IDS[code]]
        w_bytes = (K // 16) * (N // 16) * W * 4
    srow_bytes = N * 4
    si_bytes = ((K + 31) // 32) * 4 if rot_in > 1 else 0
    so_bytes = ((N + 31) // 32) * 4 if rot_out > 1 else 0
    return w_bytes + srow_bytes + si_bytes + so_bytes


def _benchmark_linear_fn(fn, dev, iters: int, reps: int, idle_s: float) -> dict[str, float]:
    """CUDA-Graph GPU-event timing for fitq2_linear_a8 with graceful eager fallback."""
    import torch

    use_graph = True
    graph = None
    try:
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize(dev)
    except Exception:
        use_graph = False
        graph = None

    samples: list[float] = []
    for _ in range(reps):
        if idle_s > 0.0:
            time.sleep(idle_s)
        for _ in range(5):
            graph.replay() if (use_graph and graph is not None) else fn()
        torch.cuda.synchronize(dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            graph.replay() if (use_graph and graph is not None) else fn()
        e1.record()
        torch.cuda.synchronize(dev)
        samples.append(e0.elapsed_time(e1) * 1e3 / iters)

    return {
        "us_med": float(statistics.median(samples)),
        "us_min": float(min(samples)),
        "us_max": float(max(samples)),
        "cuda_graph": 1.0 if use_graph else 0.0,
    }


# --------------------------------------------------------------------------- Mode 1: linear-parity
def run_linear_parity(ops, dev, verbose: bool = False) -> tuple[list[str], dict[str, Any]]:
    """Verify fitq2_linear_a8 fast vs kKnobForceGeneral=1 ref AND reader2 FP64 oracle."""
    import torch

    fails: list[str] = []
    summary_rows: list[dict[str, Any]] = []
    print("\n=== [Mode: linear-parity] fitq2_linear_a8 fast vs force_general vs reader2 FP64 ===")

    def record(ok: bool, msg: str) -> None:
        if not ok:
            fails.append(msg)
            print(f"    FAIL: {msg}")

    saved_fg = int(ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, -1))
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)

    def check_linear_case(
        label: str,
        code: str,
        N: int,
        K: int,
        rot_in: int,
        rot_out: int,
        streams_t,
        q_u8: np.ndarray,
        s_row_f32: np.ndarray,
        sign_in_u32: np.ndarray | None,
        out_signs_u32: np.ndarray | None,
        unit: float,
        centre: float,
        ms: tuple[int, ...],
        seed: int,
        check_graph: bool = False,
    ) -> None:
        cid = CODE_IDS[code]
        s_row_t = torch.from_numpy(np.ascontiguousarray(s_row_f32)).to(dev)
        si_t = torch.from_numpy(np.ascontiguousarray(sign_in_u32).view(np.int32)).to(dev) if (rot_in > 1 and sign_in_u32 is not None) else empty_i32
        so_t = torch.from_numpy(np.ascontiguousarray(out_signs_u32).view(np.int32)).to(dev) if (rot_out > 1 and out_signs_u32 is not None) else empty_i32
        si_bits = sign_bits(sign_in_u32, K) if (rot_in > 1 and sign_in_u32 is not None) else None
        so_bits = sign_bits(out_signs_u32, N) if (rot_out > 1 and out_signs_u32 is not None) else None

        for M in ms:
            gen = torch.Generator(device="cpu").manual_seed(seed + M * 31)
            x_f32_cpu = (torch.randn(M, K, generator=gen) * 0.5).to(torch.float32)
            x_bf16_cpu = x_f32_cpu.to(torch.bfloat16)

            for dtype_name, x_in, out_dt in (
                ("bf16", x_bf16_cpu.to(dev), torch.bfloat16),
                ("fp32", x_f32_cpu.to(dev), torch.float32),
            ):
                x_ref_np = x_in.float().cpu().numpy()
                y_ref = linear_a8_reference_fp64(
                    x_ref_np, q_u8, s_row_f32, si_bits, so_bits,
                    rot_in, rot_out, 128, unit, centre, dev=dev,
                )

                out_fast = torch.full((M, N), 7.25, dtype=out_dt, device=dev)
                out_fast2 = torch.full((M, N), -3.5, dtype=out_dt, device=dev)
                out_gen = torch.full((M, N), 5.5, dtype=out_dt, device=dev)

                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                ops.fitq2_linear_a8(x_in, streams_t, s_row_t, si_t, so_t, cid, rot_in, rot_out, 128, unit, centre, out_fast)
                ops.fitq2_linear_a8(x_in, streams_t, s_row_t, si_t, so_t, cid, rot_in, rot_out, 128, unit, centre, out_fast2)

                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
                ops.fitq2_linear_a8(x_in, streams_t, s_row_t, si_t, so_t, cid, rot_in, rot_out, 128, unit, centre, out_gen)
                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                torch.cuda.synchronize(dev)

                det = bool(torch.equal(out_fast, out_fast2))
                f_np = out_fast.float().cpu().numpy()
                g_np = out_gen.float().cpu().numpy()

                m_f_ref = metrics(f_np, y_ref)
                m_g_ref = metrics(g_np, y_ref)
                m_fg = metrics(f_np, g_np)

                if dtype_name == "fp32":
                    f_ref_ok = m_f_ref["rel_err"] < 3e-4 and m_f_ref["cos"] >= 0.999999
                    g_ref_ok = m_g_ref["rel_err"] < 3e-4 and m_g_ref["cos"] >= 0.999999
                    fg_ok = m_fg["rel_err"] < 3e-4 and m_fg["cos"] >= 0.999999
                else:
                    rmax = 3e-3 if M >= 32 else 6e-3
                    cmin = 0.99999 if M >= 32 else 0.99995
                    f_ref_ok = m_f_ref["rel_err"] < rmax and m_f_ref["cos"] >= cmin
                    g_ref_ok = m_g_ref["rel_err"] < rmax and m_g_ref["cos"] >= cmin
                    fg_ok = m_fg["rel_err"] < 3e-3 and m_fg["cos"] >= 0.99999

                graph_ok = True
                if check_graph and M in (1, 32) and dtype_name == "bf16":
                    out_cg = torch.full((M, N), -9.0, dtype=out_dt, device=dev)
                    s_cg = torch.cuda.Stream(device=dev)
                    s_cg.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(s_cg):
                        ops.fitq2_linear_a8(x_in, streams_t, s_row_t, si_t, so_t, cid, rot_in, rot_out, 128, unit, centre, out_cg)
                    torch.cuda.current_stream(dev).wait_stream(s_cg)
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        ops.fitq2_linear_a8(x_in, streams_t, s_row_t, si_t, so_t, cid, rot_in, rot_out, 128, unit, centre, out_cg)
                    out_cg.fill_(11.5)
                    cg.replay()
                    torch.cuda.synchronize(dev)
                    graph_ok = bool(torch.equal(out_cg, out_fast))

                ok = det and graph_ok and bool(np.isfinite(f_np).all()) and f_ref_ok and g_ref_ok and fg_ok
                if verbose or not ok:
                    print(
                        f"    {label:28s} {code:6s} M={M:2d} {dtype_name} | "
                        f"f-ref rel={m_f_ref['rel_err']:.2e} max={m_f_ref['max_abs_err']:.2e} | "
                        f"f-gen rel={m_fg['rel_err']:.2e} | det={det} cg={graph_ok} | {'PASS' if ok else 'FAIL'}"
                    )
                record(
                    ok,
                    f"linear-parity {label} ({code}) M={M} {dtype_name}: "
                    f"f-ref rel={m_f_ref['rel_err']:.3e} max={m_f_ref['max_abs_err']:.3e} "
                    f"g-ref rel={m_g_ref['rel_err']:.3e} f-gen rel={m_fg['rel_err']:.3e} det={det} cg={graph_ok}",
                )
                summary_rows.append({
                    "label": label, "code": code, "N": N, "K": K, "rot": [rot_in, rot_out],
                    "M": M, "dtype": dtype_name, "pass": ok,
                    "fast_vs_ref_rel": round(m_f_ref["rel_err"], 6),
                    "fast_vs_ref_max_abs": round(m_f_ref["max_abs_err"], 6),
                    "fast_vs_gen_rel": round(m_fg["rel_err"], 6),
                    "det": det, "graph_ok": graph_ok,
                })

    try:
        # Part A: Real DeepSeek-V4.1 linear shapes (wq_a, wo_b fq5p5 & fq6, head slice plain8 rot_out=1)
        print("  [Part A] Real DeepSeek-V4.1 linear shapes (wq_a, wo_b fq5p5/fq6, head slice)")
        rng = np.random.default_rng(20261226)
        real_shapes = (
            ("attn.wq_a",  "plain8", 1536, 5120, 128, 128, 1001, True),
            ("attn.wo_b",  "fq5p5",  5120, 4096, 128, 128, 1002, False),
            ("attn.wo_b",  "fq6",    5120, 4096, 128, 128, 1003, True),
            ("head.slice", "plain8", 4096, 5120, 128, 1,   1004, True),
        )
        for label, code, N, K, rin, rout, seed, cg_flag in real_shapes:
            before = len(fails)
            s_row = (rng.uniform(0.5, 1.5, size=N) * (2.0 / math.sqrt(K))).astype(np.float32)
            si = rng.integers(0, 2**32, size=(K + 31) // 32, dtype=np.uint64).astype(np.uint32) if rin > 1 else None
            so = rng.integers(0, 2**32, size=(N + 31) // 32, dtype=np.uint64).astype(np.uint32) if rout > 1 else None
            if code == "plain8":
                q_u8 = rng.integers(0, 256, size=(N, K), dtype=np.uint8)
                streams_t = torch.from_numpy(np.ascontiguousarray(q_u8)).to(dev)
                s_row = (s_row * (1.0 / 32.0)).astype(np.float32)  # realistic plain8 row scale
                unit, centre = 1.0, 128.0
            else:
                W = CODE_WORDS[CODE_IDS[code]]
                st_u32 = rng.integers(0, 2**32, size=(K // 16, N // 16, W), dtype=np.uint64).astype(np.uint32)
                streams_t = torch.from_numpy(np.ascontiguousarray(st_u32).view(np.int32)).to(dev)
                q_u8 = decode_input_major_tiles(st_u32, N, K, code)
                unit, centre = code_unit_f32(code), code_centre_f32(code)

            check_linear_case(
                label, code, N, K, rin, rout, streams_t, q_u8, s_row, si, so,
                unit, centre, LINEAR_PARITY_MS, seed, check_graph=cg_flag,
            )
            del streams_t
            torch.cuda.empty_cache()
            print(f"    {label:12s} [{N}x{K}] {code:6s} rot=({rin},{rout}) M={list(LINEAR_PARITY_MS)} bf16+fp32: "
                  f"{'PASS' if len(fails) == before else 'FAIL'}")

        # Part B: All 15 fq0p5..fq6 codes (from vectors_v2/e2e_256x512) + plain8 at 256x512
        print("  [Part B] All 15 fq0p5..fq6 codes + plain8 (256x512, M=1,8,32,64, bf16+fp32)")
        e2e_dir = VECTORS_V2 / "e2e_256x512"
        exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
        fq = FitqFile(str(e2e_dir))
        N2, K2 = int(exp["shape"][0]), int(exp["shape"][1])
        si_e2e = fq.part(exp["sign_in"], "bits").view("<u4").copy()

        before = len(fails)
        for c_idx, code in enumerate(E2E_CODES_20):
            ct = CODE_TYPES_V2[code]
            tname = exp["codes"][code]["tensor"]
            rec = fq.tensors[tname]
            st_u32 = fq.part(tname, "streams").view("<u4").reshape(K2 // 16, N2 // 16, ct.W)
            sr_f32 = fq.part(tname, "s_row").view("<f4").astype(np.float32)
            so_u32 = fq.part(tname, "out_signs").view("<u4").copy()
            streams_t = torch.from_numpy(np.ascontiguousarray(st_u32).view(np.int32)).to(dev)
            q_u8 = decode_input_major_tiles(st_u32, N2, K2, code)
            check_linear_case(
                "e2e_256x512", code, N2, K2, 128, 128, streams_t, q_u8, sr_f32, si_e2e, so_u32,
                float(rec["unit"]), float(ct.centre), LINEAR_PARITY_MS, 2000 + c_idx * 17,
            )
            del streams_t

        # Also check plain8 at 256x512 (both rotated 128/128 and unrotated 1/1)
        q_p8 = rng.integers(0, 256, size=(N2, K2), dtype=np.uint8)
        sr_p8 = rng.uniform(0.005, 0.02, size=N2).astype(np.float32)
        so_p8 = rng.integers(0, 2**32, size=N2 // 32, dtype=np.uint64).astype(np.uint32)
        st_p8 = torch.from_numpy(np.ascontiguousarray(q_p8)).to(dev)
        check_linear_case(
            "e2e_256x512", "plain8", N2, K2, 128, 128, st_p8, q_p8, sr_p8, si_e2e, so_p8,
            1.0, 128.0, LINEAR_PARITY_MS, 2500,
        )
        check_linear_case(
            "e2e_256x512_unrot", "plain8", N2, K2, 1, 1, st_p8, q_p8, sr_p8, None, None,
            1.0, 128.0, LINEAR_PARITY_MS, 2600,
        )
        del st_p8
        torch.cuda.empty_cache()
        print(f"    All 15 fq codes + plain8 (rot128 & unrot) M={list(LINEAR_PARITY_MS)} bf16+fp32: "
              f"{'PASS' if len(fails) == before else 'FAIL'}")
    finally:
        ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, saved_fg)

    print(f"  [linear-parity] RESULT: {'PASS' if not fails else f'FAIL ({len(fails)} failures)'}")
    return fails, {"pass": not fails, "cases_checked": len(summary_rows), "failures": fails, "rows": summary_rows}


# --------------------------------------------------------------------------- Mode 2: linear-bench
def run_linear_bench(ops, dev, reps: int = 7, idle_s: float = 0.15) -> dict[str, Any]:
    """CUDA-Graph microbenchmark: fitq2_linear_a8 fast vs kKnobForceGeneral=1 on plain8/fq4/fq5/fq6."""
    import torch

    print("\n=== [Mode: linear-bench] fitq2_linear_a8 Fast vs Reference (CUDA Graph, tuned peak 2367 GB/s) ===")
    saved_fg = int(ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, -1))
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)

    bench_matrix = (
        ("attn.wq_a",  5120, 1536, 128, 128, ("plain8",)),
        ("attn.wo_b",  4096, 5120, 128, 128, ("plain8", "fq4", "fq5", "fq6")),
        ("head.slice", 5120, 4096, 128, 1,   ("plain8", "fq6")),
    )
    print(
        f"  {'shape/code':26s} | {'M':>3s} | {'MB/call':>7s} | {'fast_us':>8s} | {'GB/s':>7s} | {'%peak':>6s} | "
        f"{'ref_us':>8s} | {'ref_GB/s':>8s} | {'speedup':>7s}"
    )
    print(
        f"  {'-'*26}-+-{'-'*3}-+-{'-'*7}-+-{'-'*8}-+-{'-'*7}-+-{'-'*6}-+-"
        f"{'-'*8}-+-{'-'*8}-+-{'-'*7}"
    )

    rows_out: list[dict[str, Any]] = []
    try:
        for name, K, N, rin, rout, codes in bench_matrix:
            gen = torch.Generator(device=dev).manual_seed(9000 + K + N)
            si_t = torch.randint(-2**31, 2**31 - 1, ((K + 31) // 32,), dtype=torch.int32, device=dev, generator=gen) if rin > 1 else empty_i32
            so_t = torch.randint(-2**31, 2**31 - 1, ((N + 31) // 32,), dtype=torch.int32, device=dev, generator=gen) if rout > 1 else empty_i32
            s_row_t = (torch.rand((N,), dtype=torch.float32, device=dev, generator=gen) + 0.5) * (2.0 / math.sqrt(K))

            for code in codes:
                cid = CODE_IDS[code]
                unit, centre = code_unit_f32(code), code_centre_f32(code)
                if code == "plain8":
                    streams_t = torch.randint(0, 256, (N, K), dtype=torch.uint8, device=dev, generator=gen)
                else:
                    W = CODE_WORDS[cid]
                    streams_t = torch.randint(-2**31, 2**31 - 1, (K // 16, N // 16, W), dtype=torch.int32, device=dev, generator=gen)

                hbm_bytes = _linear_hbm_bytes(N, K, code, rin, rout)
                tag = f"{name}[{N}x{K}]/{code}"

                for M in LINEAR_BENCH_MS:
                    x_t = (torch.randn(M, K, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
                    out_t = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                    iters = 100 if M <= 8 else 60

                    def fn_lin():
                        ops.fitq2_linear_a8(
                            x_t, streams_t, s_row_t, si_t, so_t,
                            cid, rin, rout, 128, unit, centre, out_t,
                        )

                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                    tm_fast = _benchmark_linear_fn(fn_lin, dev, iters=iters, reps=reps, idle_s=idle_s)

                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
                    tm_ref = _benchmark_linear_fn(fn_lin, dev, iters=max(20, iters // 2), reps=min(reps, 5), idle_s=idle_s)
                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)

                    f_us = tm_fast["us_med"]
                    r_us = tm_ref["us_med"]
                    f_gbs = hbm_bytes / (f_us * 1e-6) / 1e9
                    r_gbs = hbm_bytes / (r_us * 1e-6) / 1e9
                    pct = 100.0 * f_gbs / A100_TUNED_PEAK_GBS
                    spd = r_us / max(f_us, 1e-9)

                    print(
                        f"  {tag:26s} | {M:3d} | {hbm_bytes/1e6:7.2f} | {f_us:8.2f} | {f_gbs:7.1f} | {pct:5.1f}% | "
                        f"{r_us:8.2f} | {r_gbs:8.1f} | {spd:6.2f}x"
                    )
                    rows_out.append({
                        "name": name, "N": N, "K": K, "rot": [rin, rout], "code": code, "M": M,
                        "hbm_mb": round(hbm_bytes / 1e6, 3),
                        "fast_us": round(f_us, 3), "fast_gb_s": round(f_gbs, 1), "fast_pct_peak": round(pct, 2),
                        "ref_us": round(r_us, 3), "ref_gb_s": round(r_gbs, 1),
                        "speedup": round(spd, 3),
                        "fast_cuda_graph": bool(tm_fast["cuda_graph"]),
                    })
                    del x_t, out_t

                del streams_t
                torch.cuda.empty_cache()
    finally:
        ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, saved_fg)

    return {"tuned_peak_gb_s": A100_TUNED_PEAK_GBS, "rows": rows_out}


# --------------------------------------------------------------------------- Mode 3: real-shard
def _parse_single_safetensors_header(shard_path: Path, expected_meta: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Parse one staged FITQ 2.0 .safetensors shard header and verify size/alignment."""
    sz = shard_path.stat().st_size
    if sz != int(expected_meta["bytes"]):
        raise fl.Fitq2FormatError(
            f"staged shard {shard_path.name} size {sz} != manifest {expected_meta['bytes']}"
        )
    with open(shard_path, "rb") as sf:
        (hlen,) = struct.unpack("<Q", sf.read(8))
        doff = 8 + hlen
        if doff != int(expected_meta["data_offset"]) or (doff % fl.FITQ2_ALIGN_BYTES) != 0:
            raise fl.Fitq2FormatError(
                f"staged shard {shard_path.name} data_offset {doff} != manifest {expected_meta['data_offset']}"
            )
        hdr = json.loads(sf.read(hlen).decode("utf-8"))
    return doff, hdr


def open_staged_checkpoint(
    manifest_path: Path,
    shard_dir: Path,
) -> tuple[fl.Fitq2Checkpoint, dict[int, Path], set[str]]:
    """Open a FITQ 2.0 manifest with `check_shards=False` and wire in staged `.safetensors` shard(s).

    Returns `(ckpt, mounted_shards_by_idx, staged_tensor_names)`.
    """
    ckpt = fl.Fitq2Checkpoint(
        manifest_path,
        allow_partial=True,
        allow_trim=True,
        check_index=False,
        check_shards=False,
    )

    available_files: dict[str, Path] = {}
    if shard_dir.is_file() and shard_dir.suffix == ".safetensors":
        available_files[shard_dir.name] = shard_dir.resolve()
    elif shard_dir.is_dir():
        for p in sorted(shard_dir.glob("*.safetensors")):
            available_files[p.name] = p.resolve()
    else:
        raise FileNotFoundError(f"staged shard path not found: {shard_dir}")

    # Also check manifest directory in case extra shards (e.g. signs) sit beside the manifest
    if manifest_path.parent.is_dir():
        for p in sorted(manifest_path.parent.glob("*.safetensors")):
            available_files.setdefault(p.name, p.resolve())

    mounted_shards: dict[int, Path] = {}
    shard_headers: dict[int, tuple[int, dict[str, Any]]] = {}
    for si, sm in enumerate(ckpt.shards):
        fname = sm["file"]
        if fname in available_files:
            sp = available_files[fname]
            doff, hdr = _parse_single_safetensors_header(sp, sm)
            ckpt._shard_paths[si] = sp
            mounted_shards[si] = sp
            shard_headers[si] = (doff, hdr)

    if not mounted_shards:
        raise FileNotFoundError(
            f"None of the manifest's {len(ckpt.shards)} shards were found in {shard_dir} "
            f"(available: {sorted(available_files.keys())[:5]})"
        )

    staged_tensors: set[str] = set()
    for tname, rec in ckpt.tensors.items():
        si = int(rec["shard"])
        if si not in shard_headers:
            continue
        doff, hdr = shard_headers[si]
        locs: dict[str, tuple[int, int]] = {}
        ok = True
        for pn, st_name in rec["parts"].items():
            if st_name not in hdr:
                ok = False
                break
            s0, s1 = hdr[st_name]["data_offsets"]
            locs[pn] = (doff + int(s0), int(s1 - s0))
        if ok:
            ckpt._part_locs[tname] = locs
            staged_tensors.add(tname)

    return ckpt, mounted_shards, staged_tensors


def _attach_synthetic_fallback_signs(
    ckpt: fl.Fitq2Checkpoint,
    missing_sign_names: list[str],
    tmp_dir: Path,
) -> Path:
    """Create a tiny temporary binary file holding deterministic sign bits for unstaged sign shards."""
    # Reserve a dedicated virtual shard index at the end of ckpt._shard_paths
    fake_si = len(ckpt._shard_paths)
    tmp_path = tmp_dir / f"synthetic_fallback_signs_{fake_si}.bin"
    ckpt._shard_paths.append(tmp_path)

    offset = 0
    with open(tmp_path, "wb") as f:
        for sname in sorted(set(missing_sign_names)):
            rec = ckpt.tensors[sname]
            n = int(rec["n"])
            nw = (n + 31) // 32
            seed_bytes = hashlib.sha256(f"fitq2-staged-sign-fallback:{sname}:{n}".encode("ascii")).digest()
            rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "little"))
            words = rng.integers(0, 2**32, size=nw, dtype=np.uint64).astype("<u4")
            if n % 32:
                words[-1] &= np.uint32((1 << (n % 32)) - 1)
            raw = words.tobytes()
            f.write(raw)
            rec["shard"] = fake_si
            ckpt._part_locs[sname] = {"bits": (offset, len(raw))}
            offset += len(raw)
    return tmp_path


def _pack_staged_experts(
    ckpt: fl.Fitq2Checkpoint,
    layer_idx: int,
    staged_tensors: set[str],
    *,
    tp_rank: int,
    tp_size: int,
    max_experts: int,
    tmp_dir: Path,
) -> tuple[fl.PackedMoELayer, list[int], list[str]]:
    """Pack real staged experts of `layer_idx` via `serve/fitq2_loader.py`, handling unstaged sign shards."""
    all_pairs = ckpt.discover_layer_experts(layer_idx)
    if not all_pairs:
        raise fl.Fitq2FormatError(f"layer {layer_idx} has no routed experts in manifest")

    staged_eids = [
        eid for eid, (gu_n, dn_n) in sorted(all_pairs.items())
        if gu_n in staged_tensors and dn_n in staged_tensors
    ]
    if not staged_eids:
        raise fl.Fitq2FormatError(f"layer {layer_idx} has 0 experts resident in the staged shard(s)")

    selected_eids = staged_eids[:max_experts] if (max_experts > 0 and max_experts < len(staged_eids)) else staged_eids

    # Check if any sign_in tensors referenced by selected experts live in an unstaged shard
    missing_signs: list[str] = []
    for eid in selected_eids:
        gu_n, dn_n = all_pairs[eid]
        for tn in (gu_n, dn_n):
            sn = ckpt.tensors[tn].get("sign_in")
            if sn is not None and sn not in ckpt._part_locs:
                missing_signs.append(sn)
    if missing_signs:
        _attach_synthetic_fallback_signs(ckpt, missing_signs, tmp_dir)

    # If all experts of this layer are selected, call production ckpt.pack_moe_layer directly!
    if len(selected_eids) == len(all_pairs):
        packed = ckpt.pack_moe_layer(
            layer_idx,
            tp_rank=tp_rank,
            tp_size=tp_size,
            num_global_experts=max(all_pairs.keys()) + 1,
            threads=8,
            verify_tensor_hashes=False,
        )
        return packed, selected_eids, sorted(set(missing_signs))

    # Otherwise temporarily filter layer discovery to selected_eids so production pack_moe_layer packs them!
    orig_discover = ckpt.discover_layer_experts
    sub_pairs = {eid: all_pairs[eid] for eid in selected_eids}
    ckpt.discover_layer_experts = lambda idx: sub_pairs if int(idx) == int(layer_idx) else orig_discover(idx)  # type: ignore[method-assign]
    try:
        packed = ckpt.pack_moe_layer(
            layer_idx,
            tp_rank=tp_rank,
            tp_size=tp_size,
            num_global_experts=max(all_pairs.keys()) + 1,
            threads=8,
            verify_tensor_hashes=False,
        )
    finally:
        ckpt.discover_layer_experts = orig_discover  # type: ignore[method-assign]
    return packed, selected_eids, sorted(set(missing_signs))


def moe_reader2_fp64_reference(
    ckpt: fl.Fitq2Checkpoint,
    layer_idx: int,
    x_f32: np.ndarray,
    topk_ids: np.ndarray,
    topk_w: np.ndarray,
    *,
    tp_rank: int,
    tp_size: int,
    swiglu_limit: float = SWIGLU_LIMIT,
    staged_tensors: set[str] | None = None,
    verify_hashes: bool = True,
    dev=None,
) -> tuple[np.ndarray, int]:
    """Independent CPU `reader2` FP64 golden oracle on ONLY the activated real experts.

    Reads raw shard bytes for each activated expert (independently of `PackedMoELayer` buffers),
    verifies `meta.tensor_sha256` on real tensors, decodes via `ref/fitq2/reader2/fitq_codec.py`,
    applies exact FORMAT.md §4 block-128 A8 + clamped SwiGLU + TP slicing in FP64.
    """
    pairs = ckpt.discover_layer_experts(layer_idx)
    M, D = x_f32.shape
    a8_bs = 0 if ckpt.a8_block_size is None else int(ckpt.a8_block_size)
    b_d = D if a8_bs <= 0 else min(a8_bs, D & -D)

    # First activated expert determines layer-shared gu_rot_in / gu_sign_in
    active_global_eids = sorted({int(e) for e in topk_ids.reshape(-1).tolist() if int(e) in pairs})
    if not active_global_eids:
        return np.zeros((M, D), dtype=np.float64), 0

    gu0_rec = ckpt.tensors[pairs[active_global_eids[0]][0]]
    gu_rot_in = int(gu0_rec["rot_in"])
    gu_sign_name = gu0_rec["sign_in"]
    if gu_rot_in > 1:
        assert gu_sign_name is not None
        gu_si_u32 = ckpt.read_part_array(gu_sign_name, "bits", "<u4")
        gu_si_pm = np.where(sign_bits(gu_si_u32, D), -1.0, 1.0)
        x_rot = _fwht(x_f32.astype(np.float64) * gu_si_pm[None, :], gu_rot_in).astype(np.float32)
    else:
        x_rot = x_f32.astype(np.float32)

    x_q, x_scale, x_bsum = a8_quantize_block128(x_rot, block_size=b_d)
    x_a8 = (x_q.reshape(M, D // b_d, b_d).astype(np.float64) * x_scale[:, :, None].astype(np.float64)).reshape(M, D)

    out = np.zeros((M, D), dtype=np.float64)
    verified_count = 0

    for eid in active_global_eids:
        gu_name, dn_name = pairs[eid]
        gu_rec, dn_rec = ckpt.tensors[gu_name], ckpt.tensors[dn_name]
        if verify_hashes and (staged_tensors is None or gu_name in staged_tensors):
            ckpt.verify_tensor_hash(gu_name)
            verified_count += 1
        if verify_hashes and (staged_tensors is None or dn_name in staged_tensors):
            ckpt.verify_tensor_hash(dn_name)
            verified_count += 1

        sel = np.argwhere(topk_ids == eid)
        if len(sel) == 0:
            continue
        rows = sel[:, 0]
        cols = sel[:, 1]

        I_full = int(gu_rec["shape"][0]) // 2
        I_loc = I_full // tp_size
        i0, i1 = tp_rank * I_loc, (tp_rank + 1) * I_loc
        b_i = I_loc if a8_bs <= 0 else min(a8_bs, I_loc & -I_loc)

        # Decode gate_up via reader2 (packed or plain8)
        sr_gu_full = ckpt.read_part_array(gu_name, "s_row", "<f4")
        sr_gu_loc = np.concatenate([sr_gu_full[i0:i1], sr_gu_full[I_full + i0 : I_full + i1]])
        if gu_rec["kind"] == "plain8":
            q_gu_full = ckpt.read_part_array(gu_name, "u8", np.uint8).reshape(2 * I_full, D)
            q_gu = np.concatenate([q_gu_full[i0:i1], q_gu_full[I_full + i0 : I_full + i1]], axis=0)
            wt_gu = (q_gu.astype(np.float32) - np.float32(128.0)) * sr_gu_loc[:, None]
        else:
            gu_code = str(gu_rec["code"])
            gu_ct = CODE_TYPES_V2[gu_code]
            gu_st_full = ckpt.read_part_array(gu_name, "streams", "<u4").reshape(D // 16, (2 * I_full) // 16, gu_ct.W)
            t0, t1 = i0 // 16, i1 // 16
            nt_full = I_full // 16
            gu_st_loc = np.ascontiguousarray(
                np.concatenate([gu_st_full[:, t0:t1, :], gu_st_full[:, nt_full + t0 : nt_full + t1, :]], axis=1)
            )
            q_gu = decode_input_major_tiles(gu_st_loc, 2 * I_loc, D, gu_code)
            wt_gu = ((q_gu.astype(np.float32) - np.float32(gu_ct.centre)) * np.float32(gu_rec["unit"])) * sr_gu_loc[:, None]

        # Decode down via reader2 (packed or plain8)
        sr_dn = ckpt.read_part_array(dn_name, "s_row", "<f4")
        if dn_rec["kind"] == "plain8":
            q_dn = ckpt.read_part_array(dn_name, "u8", np.uint8).reshape(D, I_full)[:, i0:i1]
            wt_dn = (q_dn.astype(np.float32) - np.float32(128.0)) * sr_dn[:, None]
        else:
            dn_code = str(dn_rec["code"])
            dn_ct = CODE_TYPES_V2[dn_code]
            t0, t1 = i0 // 16, i1 // 16
            dn_st_full = ckpt.read_part_array(dn_name, "streams", "<u4").reshape(I_full // 16, D // 16, dn_ct.W)
            dn_st_loc = np.ascontiguousarray(dn_st_full[t0:t1, :, :])
            q_dn = decode_input_major_tiles(dn_st_loc, D, I_loc, dn_code)
            wt_dn = ((q_dn.astype(np.float32) - np.float32(dn_ct.centre)) * np.float32(dn_rec["unit"])) * sr_dn[:, None]

        # GEMM + inverse gu_rot_out
        if dev is not None:
            import torch

            h_rot = (
                torch.from_numpy(x_a8[rows]).to(dev, dtype=torch.float64)
                @ torch.from_numpy(wt_gu).to(dev, dtype=torch.float64).T
            ).cpu().numpy()
        else:
            h_rot = x_a8[rows] @ wt_gu.astype(np.float64).T

        gu_rot_out = int(gu_rec["rot_out"])
        if gu_rot_out > 1:
            gu_os_u32 = ckpt.read_part_array(gu_name, "out_signs", "<u4")
            gu_os_bits = sign_bits(gu_os_u32, 2 * I_full)
            gu_os_loc = np.concatenate([gu_os_bits[i0:i1], gu_os_bits[I_full + i0 : I_full + i1]])
            h = _fwht(h_rot, gu_rot_out) * np.where(gu_os_loc, -1.0, 1.0)[None, :]
        else:
            h = h_rot

        # Clamped SwiGLU
        gate = h[:, :I_loc]
        up = h[:, I_loc:]
        if swiglu_limit > 0.0:
            gate = np.minimum(gate, swiglu_limit)
            up = np.clip(up, -swiglu_limit, swiglu_limit)
        act = (gate / (1.0 + np.exp(-gate))) * up

        # Down input rotation + block-128 A8
        dn_rot_in = int(dn_rec["rot_in"])
        if dn_rot_in > 1:
            dn_si_name = dn_rec["sign_in"]
            assert dn_si_name is not None
            dn_si_u32 = ckpt.read_part_array(dn_si_name, "bits", "<u4")
            dn_si_loc = sign_bits(dn_si_u32, I_full)[i0:i1]
            act_rot = _fwht(act * np.where(dn_si_loc, -1.0, 1.0)[None, :], dn_rot_in).astype(np.float32)
        else:
            act_rot = act.astype(np.float32)

        a_q, a_scale, _ = a8_quantize_block128(act_rot, block_size=b_i)
        a_a8 = (
            a_q.reshape(len(rows), I_loc // b_i, b_i).astype(np.float64) * a_scale[:, :, None].astype(np.float64)
        ).reshape(len(rows), I_loc)

        if dev is not None:
            import torch

            y_rot = (
                torch.from_numpy(a_a8).to(dev, dtype=torch.float64)
                @ torch.from_numpy(wt_dn).to(dev, dtype=torch.float64).T
            ).cpu().numpy()
        else:
            y_rot = a_a8 @ wt_dn.astype(np.float64).T

        dn_rot_out = int(dn_rec["rot_out"])
        if dn_rot_out > 1:
            dn_os_u32 = ckpt.read_part_array(dn_name, "out_signs", "<u4")
            dn_os_pm = np.where(sign_bits(dn_os_u32, D), -1.0, 1.0)
            y = _fwht(y_rot, dn_rot_out) * dn_os_pm[None, :]
        else:
            y = y_rot

        for idx_r, (tok_r, slot_c) in enumerate(zip(rows, cols)):
            out[tok_r] += float(topk_w[tok_r, slot_c]) * y[idx_r]

    return out, verified_count


def _select_diverse_routing(
    ckpt: fl.Fitq2Checkpoint,
    layer_idx: int,
    selected_eids: list[int],
    M: int,
    top_k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic routing covering EVERY distinct code present in the real layer."""
    pairs = ckpt.discover_layer_experts(layer_idx)
    by_code: dict[str, list[int]] = {}
    for eid in selected_eids:
        c = str(ckpt.tensors[pairs[eid][0]].get("code", "plain8"))
        by_code.setdefault(c, []).append(eid)

    rng = np.random.default_rng(seed)
    pool: list[int] = []
    # Guarantee every distinct code in the real layer is represented early in the pool
    for c in sorted(by_code.keys()):
        pool.extend(by_code[c][: max(2, top_k)])
    for eid in selected_eids:
        if len(pool) >= max(top_k * 2, 16):
            break
        if eid not in pool:
            pool.append(eid)
    pool = sorted(set(pool))

    ids = np.zeros((M, top_k), dtype=np.int32)
    for m in range(M):
        if m == 0 and len(pool) >= top_k:
            # Token 0 explicitly hits one expert of every code first
            first = [by_code[c][0] for c in sorted(by_code.keys())][:top_k]
            rem = [e for e in pool if e not in first]
            need = top_k - len(first)
            ids[m] = np.asarray(first + list(rng.choice(rem, size=need, replace=False)), dtype=np.int32)
        else:
            ids[m] = rng.choice(pool, size=top_k, replace=(len(pool) < top_k)).astype(np.int32)
    w = rng.dirichlet(np.ones(top_k), size=M).astype(np.float32)
    return ids, w


def run_real_shard_parity(
    ops,
    dev,
    manifest_path: Path,
    shard_dir: Path,
    layers: list[int],
    tp_rank: int = 0,
    tp_size: int = 2,
    max_experts: int = 0,
    verbose: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Load REAL Morrowmake FITQ 2.0 MoE shard and verify GPU fast vs general vs reader2 FP64."""
    import torch

    fails: list[str] = []
    report: dict[str, Any] = {
        "manifest": str(manifest_path),
        "shard_dir": str(shard_dir),
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "layers": {},
    }
    print(f"\n=== [Mode: real-shard] Real Morrowmake FITQ 2.0 Weight Parity (TP={tp_size} rank={tp_rank}) ===")

    def record(ok: bool, msg: str) -> None:
        if not ok:
            fails.append(msg)
            print(f"    FAIL: {msg}")

    ckpt, mounted_shards, staged_tensors = open_staged_checkpoint(manifest_path, shard_dir)
    print(
        f"  Opened manifest: snapshot={ckpt.snapshot!r}, a8_block_size={ckpt.a8_block_size}, "
        f"weights_sha256={ckpt.weights_sha256[:16]}..."
    )
    print(
        f"  Mounted {len(mounted_shards)} staged shard(s) ({len(staged_tensors)} tensors indexed): "
        + ", ".join(f"[{si}]={p.name}" for si, p in sorted(mounted_shards.items()))
    )
    report["weights_sha256"] = ckpt.weights_sha256
    report["mounted_shards"] = {str(si): str(p) for si, p in sorted(mounted_shards.items())}

    saved_fg = int(ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, -1))
    top_k = 6

    with tempfile.TemporaryDirectory(prefix="fitq2_real_signs_") as td:
        tmp_dir = Path(td)
        try:
            for layer_idx in layers:
                t_load0 = time.perf_counter()
                packed, selected_eids, fallback_signs = _pack_staged_experts(
                    ckpt, layer_idx, staged_tensors,
                    tp_rank=tp_rank, tp_size=tp_size, max_experts=max_experts, tmp_dir=tmp_dir,
                )
                load_s = time.perf_counter() - t_load0

                # Code histogram across packed real experts
                gu_hist: dict[str, int] = {}
                for cid in packed.expert_meta_i64[:, 0].tolist():
                    nm = CODE_NAMES_BY_ID[int(cid)]
                    gu_hist[nm] = gu_hist.get(nm, 0) + 1
                print(
                    f"\n  -- Layer {layer_idx}: {packed.num_local_experts} real experts packed in {load_s:.2f}s "
                    f"({packed.total_bytes / 2**20:.1f} MiB, D={packed.hidden_size}, I_loc={packed.inter_local}, "
                    f"rot=({packed.gu_rot_in},{packed.gu_rot_out},{packed.dn_rot_in},{packed.dn_rot_out}), "
                    f"codes={gu_hist}) --"
                )
                if fallback_signs:
                    print(
                        f"     NOTE: {len(fallback_signs)} sign_in tensor(s) live in unstaged shard(s); "
                        "using deterministic shared fallback signs while 100% of expert streams, s_row, "
                        "out_signs, and units are REAL Morrowmake weights."
                    )

                gpu_layer = packed.to_torch(dev)
                D = packed.hidden_size
                I_loc = packed.inter_local
                Kl = packed.num_local_experts
                a8_bs = packed.a8_block_size
                max_M = 16
                ws_words = int(ops.fitq2_moe_workspace_size(max_M, D, I_loc, top_k, Kl, a8_bs))
                ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)

                layer_rep: dict[str, Any] = {
                    "num_local_experts": Kl,
                    "D": D, "I_loc": I_loc,
                    "rot": [packed.gu_rot_in, packed.gu_rot_out, packed.dn_rot_in, packed.dn_rot_out],
                    "codes_histogram": gu_hist,
                    "fallback_sign_count": len(fallback_signs),
                    "packed_mib": round(packed.total_bytes / 2**20, 2),
                    "load_s": round(load_s, 3),
                    "cases": {},
                }

                # Expected fast path eligibility (matching csrc_v2/fitq2_fast.cu fast2_supported)
                fast_eligible = (
                    a8_bs == 128
                    and D >= 256 and D % 256 == 0
                    and I_loc >= 128 and I_loc % 128 == 0
                    and packed.gu_rot_in <= 4096 and packed.gu_rot_out <= 128
                    and packed.dn_rot_in <= 4096 and packed.dn_rot_out <= 128
                )

                for M in (1, 6, 16):
                    gen = torch.Generator(device="cpu").manual_seed(5000 + layer_idx * 100 + M)
                    x_bf16 = (torch.randn(M, D, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
                    ids_np, w_np = _select_diverse_routing(ckpt, layer_idx, selected_eids, M, top_k, seed=6000 + layer_idx * 100 + M)
                    ids_t = torch.from_numpy(ids_np).to(dev)
                    w_t = torch.from_numpy(w_np).to(dev)

                    def _call_moe(out_t):
                        ops.fitq2_moe_fused(
                            x_bf16, ids_t, w_t,
                            gpu_layer["gu_streams"], gpu_layer["dn_streams"],
                            gpu_layer["gu_srow"], gpu_layer["dn_srow"],
                            gpu_layer["gu_out_signs"], gpu_layer["dn_out_signs"],
                            gpu_layer["gu_sign_in"], gpu_layer["dn_sign_in"],
                            gpu_layer["expert_meta"], gpu_layer["expert_map"],
                            packed.gu_rot_in, packed.gu_rot_out, packed.dn_rot_in, packed.dn_rot_out,
                            a8_bs, I_loc, SWIGLU_LIMIT, out_t, ws,
                        )

                    out_fast = torch.full_like(x_bf16, 7.25)
                    out_fast2 = torch.full_like(x_bf16, -3.5)
                    out_gen = torch.full_like(x_bf16, 5.5)

                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                    _call_moe(out_fast)
                    p_fast = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                    _call_moe(out_fast2)

                    # CUDA Graph capture + replay check on real weights at M=1 and M=6
                    graph_ok = True
                    if M in (1, 6):
                        out_cg = torch.full_like(x_bf16, -8.5)
                        s_cg = torch.cuda.Stream(device=dev)
                        s_cg.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(s_cg):
                            _call_moe(out_cg)
                        torch.cuda.current_stream(dev).wait_stream(s_cg)
                        cg = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg):
                            _call_moe(out_cg)
                        out_cg.fill_(4.25)
                        cg.replay()
                        torch.cuda.synchronize(dev)
                        graph_ok = bool(torch.equal(out_cg, out_fast))

                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
                    _call_moe(out_gen)
                    p_gen = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                    torch.cuda.synchronize(dev)

                    det = bool(torch.equal(out_fast, out_fast2))
                    f_np = out_fast.float().cpu().numpy()
                    g_np = out_gen.float().cpu().numpy()

                    # Independent reader2 FP64 golden oracle + SHA-256 verification on activated real experts!
                    ref_np, n_sha = moe_reader2_fp64_reference(
                        ckpt, layer_idx, x_bf16.float().cpu().numpy(), ids_np, w_np,
                        tp_rank=tp_rank, tp_size=tp_size, swiglu_limit=SWIGLU_LIMIT,
                        staged_tensors=staged_tensors, verify_hashes=True, dev=dev,
                    )

                    m_f_ref = metrics(f_np, ref_np)
                    m_g_ref = metrics(g_np, ref_np)
                    m_fg = metrics(f_np, g_np)

                    rmax = 3e-3 if M >= 16 else 8e-3
                    cmin = 0.99999 if M >= 16 else 0.9999
                    path_ok = (p_fast == PATH_FAST) if fast_eligible else (p_fast in (PATH_FAST, PATH_GENERAL))
                    ok = (
                        path_ok and p_gen == PATH_GENERAL
                        and det and graph_ok
                        and bool(np.isfinite(f_np).all())
                        and m_f_ref["rel_err"] < rmax and m_f_ref["cos"] >= cmin
                        and m_g_ref["rel_err"] < rmax and m_g_ref["cos"] >= cmin
                        and m_fg["rel_err"] < 3e-3 and m_fg["cos"] >= 0.99999
                    )
                    print(
                        f"     L{layer_idx} M={M:2d} (uniqE={len(np.unique(ids_np)):2d}, sha256_ok={n_sha:2d}) | "
                        f"fast(p={p_fast}) vs reader2: rel={m_f_ref['rel_err']:.2e} cos={m_f_ref['cos']:.7f} max={m_f_ref['max_abs_err']:.2e} | "
                        f"f-vs-g: rel={m_fg['rel_err']:.2e} | det={det} cg={graph_ok} | {'PASS' if ok else 'FAIL'}"
                    )
                    record(
                        ok,
                        f"real-shard L{layer_idx} M={M}: p={p_fast}/{p_gen} f-ref rel={m_f_ref['rel_err']:.3e} "
                        f"cos={m_f_ref['cos']:.7f} g-ref rel={m_g_ref['rel_err']:.3e} f-g rel={m_fg['rel_err']:.3e} "
                        f"det={det} cg={graph_ok}",
                    )
                    layer_rep["cases"][str(M)] = {
                        "unique_experts": int(len(np.unique(ids_np))),
                        "tensors_sha256_verified": n_sha,
                        "fast_path": p_fast, "general_path": p_gen,
                        "fast_vs_reader2_rel": round(m_f_ref["rel_err"], 6),
                        "fast_vs_reader2_cos": round(m_f_ref["cos"], 7),
                        "fast_vs_reader2_max_abs": round(m_f_ref["max_abs_err"], 6),
                        "gen_vs_reader2_rel": round(m_g_ref["rel_err"], 6),
                        "fast_vs_gen_rel": round(m_fg["rel_err"], 6),
                        "det": det, "graph_ok": graph_ok, "pass": ok,
                    }

                # Bonus: Exact TP=2 sharding invariance on first 12 REAL experts of Layer 0
                if layer_idx == layers[0] and tp_size == 2 and len(selected_eids) >= top_k:
                    n_tp = min(12, len(selected_eids))
                    pk_full, tp_eids, _ = _pack_staged_experts(
                        ckpt, layer_idx, staged_tensors, tp_rank=0, tp_size=1, max_experts=n_tp, tmp_dir=tmp_dir,
                    )
                    pk_r0, _, _ = _pack_staged_experts(
                        ckpt, layer_idx, staged_tensors, tp_rank=0, tp_size=2, max_experts=n_tp, tmp_dir=tmp_dir,
                    )
                    pk_r1, _, _ = _pack_staged_experts(
                        ckpt, layer_idx, staged_tensors, tp_rank=1, tp_size=2, max_experts=n_tp, tmp_dir=tmp_dir,
                    )
                    g_full, g_r0, g_r1 = pk_full.to_torch(dev), pk_r0.to_torch(dev), pk_r1.to_torch(dev)
                    M_tp = 6
                    x_tp = (torch.randn(M_tp, D, generator=torch.Generator().manual_seed(7777)) * 0.5).to(torch.bfloat16).to(dev)
                    ids_tp_np, w_tp_np = _select_diverse_routing(ckpt, layer_idx, tp_eids, M_tp, top_k, seed=7778)
                    ids_tp = torch.from_numpy(ids_tp_np).to(dev)
                    w_tp = torch.from_numpy(w_tp_np).to(dev)
                    ws_tp = torch.empty(
                        (int(ops.fitq2_moe_workspace_size(M_tp, D, pk_full.inter_local, top_k, n_tp, a8_bs)),),
                        dtype=torch.int32, device=dev,
                    )

                    def _run_pk(pk_cpu, pk_gpu):
                        out_t = torch.empty_like(x_tp)
                        ops.fitq2_moe_fused(
                            x_tp, ids_tp, w_tp,
                            pk_gpu["gu_streams"], pk_gpu["dn_streams"],
                            pk_gpu["gu_srow"], pk_gpu["dn_srow"],
                            pk_gpu["gu_out_signs"], pk_gpu["dn_out_signs"],
                            pk_gpu["gu_sign_in"], pk_gpu["dn_sign_in"],
                            pk_gpu["expert_meta"], pk_gpu["expert_map"],
                            pk_cpu.gu_rot_in, pk_cpu.gu_rot_out, pk_cpu.dn_rot_in, pk_cpu.dn_rot_out,
                            a8_bs, pk_cpu.inter_local, SWIGLU_LIMIT, out_t, ws_tp,
                        )
                        return out_t.float().cpu().numpy()

                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                    y_full = _run_pk(pk_full, g_full)
                    y_sum = _run_pk(pk_r0, g_r0) + _run_pk(pk_r1, g_r1)
                    torch.cuda.synchronize(dev)
                    m_tp = metrics(y_sum, y_full)
                    ok_tp = m_tp["rel_err"] < 3e-3 and m_tp["cos"] >= 0.99999
                    print(
                        f"     L{layer_idx} REAL TP=2 invariance ({n_tp} real experts, I=2304 vs 2x1152): "
                        f"rel={m_tp['rel_err']:.2e} cos={m_tp['cos']:.7f} max={m_tp['max_abs_err']:.2e} | "
                        f"{'PASS' if ok_tp else 'FAIL'}"
                    )
                    record(ok_tp, f"real-shard L{layer_idx} TP=2 invariance: rel={m_tp['rel_err']:.3e} cos={m_tp['cos']:.7f}")
                    layer_rep["real_tp2_invariance"] = {
                        "experts": n_tp, "rel_err": round(m_tp["rel_err"], 6),
                        "cos": round(m_tp["cos"], 7), "max_abs_err": round(m_tp["max_abs_err"], 6), "pass": ok_tp,
                    }
                    del g_full, g_r0, g_r1, ws_tp

                report["layers"][str(layer_idx)] = layer_rep
                del gpu_layer, ws
                torch.cuda.empty_cache()
        finally:
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, saved_fg)
            ckpt.close()

    report["pass"] = not fails
    report["failures"] = fails
    print(f"\n  [real-shard] RESULT: {'PASS' if not fails else f'FAIL ({len(fails)} failures)'}")
    return fails, report


# --------------------------------------------------------------------------- CPU dry-run (--cpu-check)
def run_cpu_check() -> int:
    """Pure-CPU dry-run verifying serve/fitq2_loader.py, reader2, staged-shard wiring, and FP64 oracles."""
    print("=== [CPU Dry-Run] Verifying serve/fitq2_loader.py + reader2 + staged-shard & linear oracles ===")

    # 1. Verify serve/fitq2_loader.py code IDs match our frozen ABI table
    for cname, cid in CODE_IDS.items():
        assert fl.fitq2_code_id(cname) == cid, f"fitq2_loader code_id mismatch for {cname}"
    print("  [1/3] serve/fitq2_loader.py imports & 16-code ABI table: OK")

    # 2. Verify linear_a8_reference_fp64 reproduces frozen e2e_256x512 NPZ on CPU (fq4, fq6) + plain8
    e2e_dir = VECTORS_V2 / "e2e_256x512"
    exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
    fq = FitqFile(str(e2e_dir))
    N, K = int(exp["shape"][0]), int(exp["shape"][1])
    si_bits = sign_bits(fq.part(exp["sign_in"], "bits").view("<u4"), K)
    with np.load(e2e_dir / exp["reference_npz"]) as ref_npz:
        X = ref_npz["X"].astype(np.float32)
        for code in ("fq4", "fq6"):
            ct = CODE_TYPES_V2[code]
            tname = exp["codes"][code]["tensor"]
            rec = fq.tensors[tname]
            st_u32 = fq.part(tname, "streams").view("<u4").reshape(K // 16, N // 16, ct.W)
            sr_f32 = fq.part(tname, "s_row").view("<f4").astype(np.float32)
            so_bits = sign_bits(fq.part(tname, "out_signs").view("<u4"), N)
            q_u8 = decode_input_major_tiles(st_u32, N, K, code)
            y_got = linear_a8_reference_fp64(
                X, q_u8, sr_f32, si_bits, so_bits, 128, 128, 128, float(rec["unit"]), float(ct.centre), dev=None,
            )
            m = metrics(y_got, ref_npz[f"y_a8__{code}"])
            assert m["max_abs_err"] < 1e-6, f"e2e_256x512 {code} oracle drift: {m}"
    print("  [2/3] linear_a8_reference_fp64 vs vectors_v2/e2e_256x512 (fq4, fq6): 0-drift OK")

    # 3. Exercise open_staged_checkpoint + _pack_staged_experts + moe_reader2_fp64_reference on real v2 safetensors
    sharded_dir = VECTORS_V2 / "sharded"
    man_path = sharded_dir / "fitq_manifest.json"
    ckpt_sh, mounted_sh, staged_sh = open_staged_checkpoint(man_path, sharded_dir)
    assert len(mounted_sh) == len(ckpt_sh.shards) and len(staged_sh) == len(ckpt_sh.tensors)
    assert ckpt_sh.list_moe_layers() == [0]
    ckpt_sh.close()

    # Build a tiny valid 2-expert heterogeneous MoE v2 safetensors folder (D=64, I_full=64 -> TP=2 I_loc=32)
    from fitq_golden import _write_v2_single_shard

    with tempfile.TemporaryDirectory(prefix="fitq2_cpu_check_") as td:
        tmp_dir = Path(td)
        syn_dir = tmp_dir / "syn_moe"
        D_s, I_s, B_s = 64, 64, 32
        rng = np.random.default_rng(12345)
        gu_si_name = "L0.in.mlp.experts.gate_up"
        gu_si_u32 = rng.integers(0, 2**32, size=D_s // 32, dtype=np.uint64).astype("<u4")
        raw_tensors: list[tuple[str, dict[str, Any], dict[str, tuple[str, list[int], bytes]]]] = [
            (
                gu_si_name,
                {"kind": "signs", "layer": 0, "role": "signs", "shape": [D_s], "n": D_s, "block": B_s},
                {"bits": (f"{gu_si_name}.signs", "U32", [D_s // 32], gu_si_u32.tobytes())},
            )
        ]
        for eid, (gc, dc) in enumerate((("fq2", "fq2p5"), ("fq4", "fq6"))):
            dn_si_name = f"L0.in.mlp.experts.{eid}.down"
            dn_si_u32 = rng.integers(0, 2**32, size=I_s // 32, dtype=np.uint64).astype("<u4")
            raw_tensors.append((
                dn_si_name,
                {"kind": "signs", "layer": 0, "role": "signs", "shape": [I_s], "n": I_s, "block": B_s},
                {"bits": (f"{dn_si_name}.signs", "U32", [I_s // 32], dn_si_u32.tobytes())},
            ))
            for proj, code, N_p, K_p, sin_n in (
                ("gate_up", gc, 2 * I_s, D_s, gu_si_name),
                ("down", dc, D_s, I_s, dn_si_name),
            ):
                ct = CODE_TYPES_V2[code]
                tname = f"model.layers.0.mlp.experts.{eid}.{proj}.weight"
                st = rng.integers(0, 2**32, size=(K_p // 16, N_p // 16, ct.W), dtype=np.uint64).astype("<u4")
                sr = rng.uniform(0.05, 0.2, size=N_p).astype("<f4")
                os_ = rng.integers(0, 2**32, size=N_p // 32, dtype=np.uint64).astype("<u4")
                raw_tensors.append((
                    tname,
                    {
                        "kind": "packed", "layer": 0, "role": "experts", "shape": [N_p, K_p],
                        "code": code, "effort": "1x", "unit": code_unit_f32(code),
                        "rot_in": B_s, "rot_out": B_s, "sign_in": sin_n, "tile_order": "input_major",
                    },
                    {
                        "streams": (f"{tname}.streams", "U32", [K_p // 16, N_p // 16, ct.W], st.tobytes()),
                        "s_row": (f"{tname}.s_row", "F32", [N_p], sr.tobytes()),
                        "out_signs": (f"{tname}.out_signs", "U32", [N_p // 32], os_.tobytes()),
                    },
                ))
        _write_v2_single_shard(
            str(syn_dir),
            raw_tensors,
            {
                "model": {"model_type": "fitq_cpu_test", "config_sha256": "0" * 64},
                "names": {"embedding": "embed.weight", "experts": "mlp.experts", "head": "lm_head.weight", "layers": "model.layers."},
            },
        )
        # Override a8_block_size to 32 (divides I_loc=32 for TP=2 test) and re-sign manifest
        ckpt2, mounted2, staged2 = open_staged_checkpoint(syn_dir / "fitq_manifest.json", syn_dir)
        ckpt2.a8_block_size = B_s
        packed_tp2, eids, fb_signs = _pack_staged_experts(
            ckpt2, 0, staged2, tp_rank=0, tp_size=2, max_experts=0, tmp_dir=tmp_dir,
        )
        assert eids == [0, 1] and packed_tp2.num_local_experts == 2 and packed_tp2.inter_local == 32 and not fb_signs
        x_f32 = rng.standard_normal((2, D_s)).astype(np.float32) * 0.5
        ids_np = np.array([[0, 1], [1, 0]], dtype=np.int32)
        w_np = np.array([[0.6, 0.4], [0.3, 0.7]], dtype=np.float32)
        ref_full, n_sha = moe_reader2_fp64_reference(
            ckpt2, 0, x_f32, ids_np, w_np, tp_rank=0, tp_size=1, staged_tensors=staged2, verify_hashes=True,
        )
        ref_r0, _ = moe_reader2_fp64_reference(
            ckpt2, 0, x_f32, ids_np, w_np, tp_rank=0, tp_size=2, staged_tensors=staged2, verify_hashes=False,
        )
        ref_r1, _ = moe_reader2_fp64_reference(
            ckpt2, 0, x_f32, ids_np, w_np, tp_rank=1, tp_size=2, staged_tensors=staged2, verify_hashes=False,
        )
        m_tp = metrics(ref_r0 + ref_r1, ref_full)
        assert n_sha == 4 and np.isfinite(ref_full).all() and m_tp["rel_err"] < 1e-12, f"CPU TP=2 ref mismatch: {m_tp}"

        # Also test unstaged sign fallback path
        ckpt2._part_locs.pop(gu_si_name, None)
        _, _, fb_signs2 = _pack_staged_experts(
            ckpt2, 0, staged2, tp_rank=0, tp_size=2, max_experts=1, tmp_dir=tmp_dir,
        )
        assert fb_signs2 == [gu_si_name]
        ckpt2.close()
    print("  [3/3] Staged-shard loader + SHA-256 + TP=2 invariance (<1e-12) + sign fallback: OK")
    print("CPU_DRY_RUN_RESULT: PASS")
    return 0


# --------------------------------------------------------------------------- Main CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FITQ 2.0 Real-Weights Parity & fitq2_linear_a8 Benchmark Harness")
    ap.add_argument("--so", type=Path, default=None, help="Path to built _fitq2_C.so (or set FITQ2_SO)")
    ap.add_argument("--mode", choices=("linear-parity", "linear-bench", "real-shard", "all"), default="all")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to real FITQ 2.0 fitq_manifest.json")
    ap.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR, help="Directory (or .safetensors file) holding staged shard(s)")
    ap.add_argument("--layers", default="0,1", help="Comma-separated layer indices for --mode real-shard (default: 0,1)")
    ap.add_argument("--tp-size", type=int, default=2, help="TP size for real-shard (default: 2)")
    ap.add_argument("--tp-rank", type=int, default=0, help="TP rank for real-shard (default: 0)")
    ap.add_argument("--max-experts", type=int, default=0, help="Cap number of experts packed per layer (0 = all staged experts)")
    ap.add_argument("--reps", type=int, default=7, help="Timed repetitions for linear-bench (default: 7)")
    ap.add_argument("--idle-s", type=float, default=0.15, help="Cool-down rest between timed windows in linear-bench")
    ap.add_argument("--cpu-check", action="store_true", help="Pure-CPU dry-run against serve/fitq2_loader.py & vectors_v2 (no GPU)")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-case parity metrics")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON output report path")
    args = ap.parse_args(argv)

    if args.cpu_check:
        return run_cpu_check()

    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required (pass --cpu-check for pure-CPU verification)", file=sys.stderr)
        return 2

    ops = load_fitq2_ops(args.so)
    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs), ext: {_LOADED_SO_PATH}")

    all_fails: list[str] = []
    report: dict[str, Any] = {
        "device": {"name": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count},
        "so": _LOADED_SO_PATH,
        "mode": args.mode,
    }

    if args.mode in ("linear-parity", "all"):
        f_lp, r_lp = run_linear_parity(ops, dev, verbose=args.verbose)
        all_fails.extend(f_lp)
        report["linear_parity"] = r_lp

    if args.mode in ("linear-bench", "all"):
        report["linear_bench"] = run_linear_bench(ops, dev, reps=args.reps, idle_s=args.idle_s)

    if args.mode in ("real-shard", "all"):
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        f_rs, r_rs = run_real_shard_parity(
            ops, dev, args.manifest, args.shard_dir, layers,
            tp_rank=args.tp_rank, tp_size=args.tp_size, max_experts=args.max_experts,
            verbose=args.verbose,
        )
        all_fails.extend(f_rs)
        report["real_shard"] = r_rs

    passed = len(all_fails) == 0
    report["pass"] = passed
    report["failures"] = all_fails

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json}")

    print("\nFITQ2_REAL_AND_LINEAR_RESULT:", "PASS" if passed else f"FAIL ({len(all_fails)} failures)")
    for f in all_fails[:40]:
        print("  -", f)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
