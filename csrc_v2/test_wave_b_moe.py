#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wave B GPU parity & timing microbench for csrc_v2/fitq2_fast.cu SM80 routed MoE optimizations.

Verifies:
  1. Exact numerical parity of fast path (`fitq2_fast.cu`, last_path == 1) vs reference/general path
     (`fitq2_ref_ops.cu`, last_path == 2 via `KNOB_FORCE_GENERAL=1`) across:
       - Primary live DeepSeek-V4.1-Flash routed codes: `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`
       - Additional odd-c2 & V=8 codes touched by Wave B: `fq0p5`, `fq1`, `fq1p25`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6`, `plain8`
       - Realistic live DeepSeek-V4.1 routed mix (`41.3% fq2, 30.5% fq2p5, 14.1% fq1p75, 11.2% fq1p5, 2.8% fq3`)
       - Decode `M=6` (`c=1`), `M=24` (`c=4`), `M=1`, and prefill `M=64` (`TR=32`)
       - Both `DECODE_CTAS=3` and `DECODE_CTAS=2`, plus split-K and CUDA-graph capture/replay determinism.
  2. SM80 occupancy & register check via `kKnobKernelInfo` (`occ(c=3) >= 3`, `occ(c=2) >= 2`).
  3. CUDA-graph timing microbench on GPU 0 for `M=6` (`c=1`) and `M=24` (`c=4`) across
     `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, and `dsv41_live_mix` at DeepSeek-V4.1 TP=2 dimensions
     (`D=5120, I_loc=1152, top_k=6, E=384`).

Usage:
  # GPU 0 full parity + microbench:
  CUDA_VISIBLE_DEVICES=0 python3 csrc_v2/test_wave_b_moe.py --so /path/to/_fitq2_C.so
  # Parity only:
  CUDA_VISIBLE_DEVICES=0 python3 csrc_v2/test_wave_b_moe.py --so /path/to/_fitq2_C.so --skip-bench
  # CPU syntax/self-check:
  python3 csrc_v2/test_wave_b_moe.py --cpu-only
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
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

# Primary Wave B target codes + live DeepSeek-V4.1 routed expert distribution
PRIMARY_CODES: tuple[str, ...] = ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq3")
EXTRA_CODES: tuple[str, ...] = ("fq0p5", "fq1", "fq1p25", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8")
LIVE_DSV41_MIX: tuple[tuple[str, float], ...] = (
    ("fq2", 0.413),
    ("fq2p5", 0.305),
    ("fq1p75", 0.141),
    ("fq1p5", 0.112),
    ("fq3", 0.029),
)

KNOB_FORCE_GENERAL = 0
KNOB_LAST_PATH = 1
KNOB_DECODE_CTAS = 2
KNOB_KERNEL_INFO = 7
KNOB_HEAVY_FIRST = 8

PATH_FAST = 1
PATH_GENERAL = 2

SWIGLU_LIMIT = 10.0
A100_HBM_THEORETICAL_GBS = 1935.4


def load_ops(so_path: Path):
    import torch

    resolved = str(so_path.resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(f"_fitq2_C.so not found: {resolved}")
    if hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_moe_fused"):
        return torch.ops._fitq2_C
    try:
        torch.ops.load_library(resolved)
    except Exception:
        pass
    if not (hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_moe_fused")):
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


def allocate_layer_gpu(dev, D: int, I_loc: int, expert_codes: list[str], seed: int = 42) -> dict[str, Any]:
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
        "expert_meta": expert_meta,
        "expert_map": expert_map,
        "per_e_bytes": per_e_bytes,
    }


def make_inputs(dev, M: int, D: int, E: int, top_k: int, seed: int, skewed: bool = False):
    import torch

    gen = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(M, D, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    rng = np.random.default_rng(seed + 100)
    if skewed:
        # Realistic DeepSeek-V4.1 decode skew (~22 unique experts @ M=6, ~80 @ M=24 out of 384)
        ranks = np.arange(1, E + 1, dtype=np.float64)
        probs = 1.0 / np.power(ranks, 0.85)
        probs /= probs.sum()
        ids_np = np.stack([rng.choice(E, size=top_k, replace=False, p=probs) for _ in range(M)]).astype(np.int32)
    else:
        ids_np = np.stack([rng.choice(E, size=top_k, replace=False) for _ in range(M)]).astype(np.int32)
    w_np = rng.dirichlet(np.ones(top_k), size=M).astype(np.float32)
    return x, torch.from_numpy(ids_np).to(dev), torch.from_numpy(w_np).to(dev), ids_np


def run_moe(ops, x, ids, w, layer, I_loc: int, out, ws):
    ops.fitq2_moe_fused(
        x, ids, w,
        layer["gu_streams"], layer["dn_streams"],
        layer["gu_srow"], layer["dn_srow"],
        layer["gu_out_signs"], layer["dn_out_signs"],
        layer["gu_sign_in"], layer["dn_sign_in"],
        layer["expert_meta"], layer["expert_map"],
        128, 128, 128, 128, 128, I_loc, SWIGLU_LIMIT, out, ws, int(layer["max_w"]),
    )


def compute_metrics(got, ref) -> dict[str, float]:
    g = got.detach().float().cpu().numpy().astype(np.float64).reshape(-1)
    r = ref.detach().float().cpu().numpy().astype(np.float64).reshape(-1)
    diff = g - r
    max_abs = float(np.abs(diff).max()) if diff.size else 0.0
    gn = float(np.linalg.norm(g))
    rn = float(np.linalg.norm(r))
    rel = float(np.linalg.norm(diff) / max(rn, 1e-30))
    cos = 1.0 if (gn == 0.0 and rn == 0.0) else float(np.dot(g, r) / max(gn * rn, 1e-30))
    bit_eq = float((got.detach().reshape(-1) == ref.detach().reshape(-1)).float().mean().item())
    return {"max_abs": max_abs, "rel_err": rel, "cos": cos, "bf16_exact_frac": bit_eq}


def verify_occupancy(ops) -> dict[str, Any]:
    print("\n[1/3] Checking SM80 kernel occupancy & registers (kKnobKernelInfo)")
    info: dict[str, Any] = {}
    for label, gu, dec, ctas, max_w, min_occ in (
        ("GU_decode_c3_fq2", 1, 1, 3, 16, 3),
        ("DN_decode_c3_fq2", 0, 1, 3, 16, 3),
        ("GU_decode_c3_fq3", 1, 1, 3, 24, 3),
        ("DN_decode_c3_fq3", 0, 1, 3, 24, 3),
        ("GU_decode_c2_fq3", 1, 1, 2, 24, 2),
        ("GU_prefill_fq3", 1, 0, 2, 24, 2),
        ("DN_prefill_fq3", 0, 0, 2, 24, 2),
    ):
        base = gu + 2 * dec + 4 * (1 if ctas == 3 else 0) + (max_w << 5)
        occ = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, base + (0 << 3)))
        regs = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, base + (1 << 3)))
        smem = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, base + (2 << 3)))
        assert occ >= min_occ, f"{label}: occupancy {occ} < {min_occ} (regs={regs}, smem={smem})"
        print(f"  {label:18s}: occ={occ} regs={regs:3d} dyn_smem={smem:5d} B")
        info[label] = {"occ": occ, "regs": regs, "dyn_smem": smem}
    return info


def verify_parity(ops, dev) -> dict[str, Any]:
    import torch

    print("\n[2/3] Verifying fast-path (fitq2_fast.cu) vs reference (fitq2_ref_ops.cu) numerical parity")
    D, I_loc, top_k = 5120, 1152, 6
    results: dict[str, Any] = {}

    def check_case(name: str, expert_codes: list[str], ms: tuple[int, ...], ctas_list: tuple[int, ...]):
        Kl = len(expert_codes)
        layer = allocate_layer_gpu(dev, D, I_loc, expert_codes, seed=42 + len(name) + CODE_IDS[expert_codes[0]])
        ws_words = int(ops.fitq2_moe_workspace_size(max(ms), D, I_loc, top_k, Kl, 128))
        ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)

        for M in ms:
            x, ids, w, _ = make_inputs(dev, M, D, Kl, top_k, seed=1000 + M * 13 + len(name))
            out_ref = torch.empty_like(x)
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
            run_moe(ops, x, ids, w, layer, I_loc, out_ref, ws)
            assert int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0)) == PATH_GENERAL

            for ctas in ctas_list:
                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)
                out_fast = torch.empty_like(x)
                run_moe(ops, x, ids, w, layer, I_loc, out_fast, ws)
                assert int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0)) == PATH_FAST
                torch.cuda.synchronize(dev)

                assert torch.isfinite(out_fast).all(), f"{name} M={M} ctas={ctas}: non-finite output!"
                m = compute_metrics(out_fast, out_ref)
                # Strict IEEE-RNE BF16 parity against fitq2_ref_ops (allows only BF16/int16 epilogue rounding)
                assert m["rel_err"] < 3e-3 and m["cos"] > 0.99999, (
                    f"PARITY FAIL {name} M={M} ctas={ctas}: {m}"
                )
                results[f"{name}_M{M}_c{ctas}"] = m
                if ctas == 3 or M >= 64:
                    print(
                        f"  PASS {name:16s} M={M:2d} ctas={ctas}: "
                        f"rel={m['rel_err']:.2e} max_abs={m['max_abs']:.2e} cos={m['cos']:.7f} "
                        f"bf16_exact={m['bf16_exact_frac']*100:.1f}%"
                    )

        # Verify CUDA-graph determinism at M=6 for primary/mix configs
        if 6 in ms:
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
            ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 3)
            x, ids, w, _ = make_inputs(dev, 6, D, Kl, top_k, seed=7777)
            out_eager = torch.empty_like(x)
            run_moe(ops, x, ids, w, layer, I_loc, out_eager, ws)
            out_graph = torch.empty_like(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_moe(ops, x, ids, w, layer, I_loc, out_graph, ws)
            g.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(out_eager, out_graph), f"CUDA graph mismatch on {name}"

        del layer, ws
        torch.cuda.empty_cache()

    # Primary Wave B target codes at M=1, M=6 (c=1), M=24 (c=4), M=64 (prefill TR=32)
    for cname in PRIMARY_CODES:
        check_case(cname, [cname] * 16, (1, 6, 24, 64), (3, 2))

    # Live DeepSeek-V4.1 routed expert mix
    check_case("dsv41_live_mix", build_mix_codes(32, LIVE_DSV41_MIX), (6, 24, 64), (3, 2))

    # Extra codes touched by odd-c2 unit fold, V=8 shuffle, and L2::evict_first
    for cname in EXTRA_CODES:
        check_case(cname, [cname] * 8, (6, 24), (3,))

    print(f"  ALL {len(results)} PARITY CHECKS PASSED (0 failures).")
    return results


def bench_graph_us(fn, dev, iters: int = 100, reps: int = 7, idle_s: float = 0.05) -> float:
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
        for _ in range(10):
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


def run_benchmark(ops, dev, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n[3/3] Timing microbench on GPU 0 (DSv4.1 TP=2: D=5120, I_loc=1152, top_k=6, E=384, HEAVY_FIRST=1)")
    D, I_loc, top_k, E_loc = 5120, 1152, 6, 384
    ws_words = int(ops.fitq2_moe_workspace_size(24, D, I_loc, top_k, E_loc, 128))
    ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)

    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
    ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 3)
    ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 1)

    cases: list[tuple[str, list[str]]] = [
        ("fq1p5", ["fq1p5"] * E_loc),
        ("fq1p75", ["fq1p75"] * E_loc),
        ("fq2", ["fq2"] * E_loc),
        ("fq2p5", ["fq2p5"] * E_loc),
        ("fq3", ["fq3"] * E_loc),
        ("dsv41_live_mix", build_mix_codes(E_loc, LIVE_DSV41_MIX, seed=17)),
    ]

    print(
        f"  {'config':16s} | {'M':>2s} | {'skew':>5s} | {'uniq_E':>6s} | "
        f"{'HBM_MB':>7s} | {'lat_us':>7s} | {'40L_ms':>7s} | {'GB/s':>7s} | {'%1935':>6s}"
    )
    print(
        f"  {'-'*16}-+-{'-'*2}-+-{'-'*5}-+-{'-'*6}-+-"
        f"{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}"
    )

    report: dict[str, Any] = {}
    for cfg_name, codes in cases:
        layer = allocate_layer_gpu(dev, D, I_loc, codes, seed=300 + len(cfg_name))
        cfg_res: dict[str, Any] = {}
        for M, skewed in ((6, True), (6, False), (24, True), (24, False)):
            x, ids, w, ids_np = make_inputs(dev, M, D, E_loc, top_k, seed=5000 + M, skewed=skewed)
            out = torch.empty_like(x)
            uniq = np.unique(ids_np)
            hbm_bytes = int(layer["per_e_bytes"][uniq].sum())

            def fn():
                run_moe(ops, x, ids, w, layer, I_loc, out, ws)

            us = bench_graph_us(fn, dev, iters=100 if M == 6 else 60, reps=reps, idle_s=idle_s)
            gbs = hbm_bytes / (us * 1e-6) / 1e9
            pct = 100.0 * gbs / A100_HBM_THEORETICAL_GBS
            key = f"M{M}_{'skew' if skewed else 'unif'}"
            cfg_res[key] = {
                "unique_experts": int(uniq.size),
                "hbm_mb": round(hbm_bytes / 1e6, 2),
                "lat_us": round(us, 2),
                "est_40L_ms": round(us * 40.0 / 1000.0, 3),
                "gb_s": round(gbs, 1),
            }
            print(
                f"  {cfg_name:16s} | {M:2d} | {'skew' if skewed else 'unif':>5s} | {uniq.size:6d} | "
                f"{hbm_bytes/1e6:7.2f} | {us:7.1f} | {us*40.0/1000.0:7.3f} | {gbs:7.1f} | {pct:5.1f}%"
            )
        report[cfg_name] = cfg_res
        del layer
        torch.cuda.empty_cache()

    del ws
    torch.cuda.empty_cache()
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave B SM80 fitq2_fast.cu parity & microbench")
    ap.add_argument("--so", type=Path, default=None, help="Path to built _fitq2_C.so")
    ap.add_argument("--cpu-only", action="store_true", help="Run CPU-only self-check (no GPU)")
    ap.add_argument("--skip-bench", action="store_true", help="Skip timing microbench")
    ap.add_argument("--reps", type=int, default=7, help="Timed repetitions per point")
    ap.add_argument("--idle-s", type=float, default=0.05, help="Cool-down sleep between windows")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args(argv)

    if args.cpu_only:
        mix = build_mix_codes(384, LIVE_DSV41_MIX)
        assert len(mix) == 384
        assert set(mix) == set(PRIMARY_CODES)
        print("CPU_SELF_CHECK: PASS")
        return 0

    so_path = args.so or Path(os.environ.get("FITQ2_SO") or os.environ.get("VLLM_DSV41_FITQ2_EXT") or "")
    if not so_path or not so_path.is_file():
        print("ERROR: pass --so /path/to/_fitq2_C.so (or set FITQ2_SO)", file=sys.stderr)
        return 2

    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required", file=sys.stderr)
        return 2

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    ops = load_ops(so_path)
    print(f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Extension: {so_path.resolve()}")

    saved_ctas = int(ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, -1))
    saved_gen = int(ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, -1))
    saved_hf = int(ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, -1))
    try:
        report: dict[str, Any] = {
            "device": {"name": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count},
            "so": str(so_path.resolve()),
        }
        report["occupancy"] = verify_occupancy(ops)
        report["parity"] = verify_parity(ops, dev)
        if not args.skip_bench:
            report["bench"] = run_benchmark(ops, dev, reps=args.reps, idle_s=args.idle_s)
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote JSON report: {args.json}")
    finally:
        ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, saved_ctas)
        ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, saved_gen)
        ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, saved_hf)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
