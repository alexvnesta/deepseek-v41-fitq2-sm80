#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Win 3 GPU parity & microbenchmark for dynamic GemmSmem sizing in _fitq2_C.so.

Verifies:
  1. Exact dynamic shared memory byte math & SM80 occupancy via kKnobKernelInfo for
     max_w in {32 (fq4), 36 (fq4p5), 40 (fq5), 44 (fq5p5), 48 (fq6/plain8)} and
     FITQ2_DECODE_CTAS in {2, 3}.
  2. Exact bit-for-bit parity (`torch.equal`) between `max_w=<layer_max>`, `max_w=48`,
     `max_w=0`, and omitted 22-arg calls across:
       - EVERY FITQ 2.0 code: all 15 packed codes (`fq0p5..fq6`) + `plain8` (code_id=15)
       - Heterogeneous layer mixes (`fq4/fq4p5/fq5`, `fq4/fq4p5/fq5p5`, `fq4/fq4p5/fq5p5/fq6`)
       - `M` in `[1, 2, 7, 8, 15, 16, 32, 64, 96]` (decode TR=8 & prefill TR=32, split-K)
       - Both odd and even block counts (`D=768,I=384` odd; `D=1024,I=512` even)
       - Real `I=1536` shapes: Hy4.1 PP=2 (`D=1536, I=1536`) and (`D=4096, I=1536` -> N=3072 gu / N=4096 dn)
       - Both `kKnobDecodeCtas = 2` and `3`.
  3. CUDA Graph microbenchmark at `I=1536`, `M=8, 16, 32, 64` comparing
     `FITQ2_DECODE_CTAS=2` vs `3` and `max_w=<layer_max>` vs `max_w=48`.

Usage:
  python3 tests/test_fitq2_win3_gpu.py --so /path/to/_fitq2_C.so
  python3 tests/test_fitq2_win3_gpu.py --so /path/to/_fitq2_C.so --skip-bench
  python3 tests/test_fitq2_win3_gpu.py --so /path/to/_fitq2_C.so --json /tmp/win3_gpu.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ALL_15_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
CODE_IDS: dict[str, int] = {c: i for i, c in enumerate(ALL_15_CODES)}
CODE_IDS["plain8"] = 15
CODE_WORDS: dict[str, int] = {
    "fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12, "fq1p75": 14,
    "fq2": 16, "fq2p5": 20, "fq3": 24, "fq3p5": 28,
    "fq4": 32, "fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48,
    "plain8": 48,  # plain8 keeps full smem (50,688 B decode ring <= 51,200 B)
}

KNOB_FORCE_GENERAL = 0
KNOB_LAST_PATH = 1
KNOB_DECODE_CTAS = 2
KNOB_KERNEL_INFO = 7

PARITY_MS: tuple[int, ...] = (1, 2, 7, 8, 15, 16, 32, 64, 96)
BENCH_MS: tuple[int, ...] = (8, 16, 32, 64)
SWIGLU_LIMIT = 10.0
A100_TUNED_PEAK_GBS = 2367.0


def expected_smem_bytes(decode: bool, max_w: int) -> int:
    w = 48 if (max_w <= 0 or max_w > 48) else max_w
    if decode:
        return 128 + max(4 * (512 + 256 * w), 8320)
    return 256 + max(3 * (2048 + 256 * w), 8320)


def load_ops(so_path: Path):
    import torch

    resolved = str(so_path.resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(f"Shared library not found: {resolved}")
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


def allocate_layer_gpu(dev, D: int, I_loc: int, expert_codes: list[str], seed: int = 42) -> dict[str, Any]:
    """Allocate synthetic packed or plain8 FITQ 2.0 MoE weights directly on GPU."""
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
        if cid == 15:  # plain8: tiled uint8 [N/16][K/64][16][64] as u32 words (random bytes, 16B aligned)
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


def make_inputs(dev, M: int, D: int, E: int, top_k: int, seed: int):
    import torch

    gen = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(M, D, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    rng = np.random.default_rng(seed + 100)
    ids_np = np.stack([rng.choice(E, size=top_k, replace=False) for _ in range(M)]).astype(np.int32)
    w_np = rng.dirichlet(np.ones(top_k), size=M).astype(np.float32)
    return x, torch.from_numpy(ids_np).to(dev), torch.from_numpy(w_np).to(dev), ids_np


def run_moe(ops, x, ids, w, layer, I_loc: int, out, ws, max_w: int | None):
    args = (
        x, ids, w,
        layer["gu_streams"], layer["dn_streams"],
        layer["gu_srow"], layer["dn_srow"],
        layer["gu_out_signs"], layer["dn_out_signs"],
        layer["gu_sign_in"], layer["dn_sign_in"],
        layer["expert_meta"], layer["expert_map"],
        128, 128, 128, 128, 128, I_loc, SWIGLU_LIMIT, out, ws,
    )
    if max_w is None:
        ops.fitq2_moe_fused(*args)
    else:
        ops.fitq2_moe_fused(*args, int(max_w))


def verify_smem_and_occupancy(ops) -> dict[str, Any]:
    print("\n[1/3] Verifying dynamic GemmSmem byte math & SM80 occupancy (kKnobKernelInfo)")
    results: dict[str, Any] = {"decode": {}, "prefill": {}}
    print(f"  {'mode':8s} | {'max_w':>5s} | {'smem_B':>7s} | {'exp_B':>7s} | {'occ(c=2)':>8s} | {'occ(c=3)':>8s} | {'regs(c=2/3)':>11s}")
    print(f"  {'-'*8}-+-{'-'*5}-+-{'-'*7}-+-{'-'*7}-+-{'-'*8}-+-{'-'*8}-+-{'-'*11}")
    for max_w in (4, 16, 24, 32, 36, 40, 44, 48, 0):
        # Decode (TR=8, NST=4)
        exp_dec = expected_smem_bytes(True, max_w)
        val_base = 1 + 2 + (max_w << 5)  # gu=1, decode=1
        smem_dec = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_base + (2 << 3)))
        occ2 = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_base + 0))
        occ3 = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_base + 4))
        regs2 = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_base + (1 << 3)))
        regs3 = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_base + 4 + (1 << 3)))
        assert smem_dec == exp_dec, f"decode max_w={max_w}: got {smem_dec} B != expected {exp_dec} B"
        assert occ2 >= 2, f"decode max_w={max_w} ctas=2 occupancy {occ2} < 2"
        assert occ3 >= 3, f"decode max_w={max_w} ctas=3 occupancy {occ3} < 3"
        print(f"  {'decode':8s} | {max_w:5d} | {smem_dec:7d} | {exp_dec:7d} | {occ2:8d} | {occ3:8d} | {regs2:4d} / {regs3:4d}")
        results["decode"][str(max_w)] = {"smem_bytes": smem_dec, "occ_c2": occ2, "occ_c3": occ3, "regs_c2": regs2, "regs_c3": regs3}

        # Prefill (TR=32, NST=3)
        exp_pre = expected_smem_bytes(False, max_w)
        val_pre = 1 + (max_w << 5)  # gu=1, decode=0
        smem_pre = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_pre + (2 << 3)))
        occ_pre = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_pre + 0))
        regs_pre = int(ops.fitq2_moe_debug_knob(KNOB_KERNEL_INFO, val_pre + (1 << 3)))
        assert smem_pre == exp_pre, f"prefill max_w={max_w}: got {smem_pre} B != expected {exp_pre} B"
        assert occ_pre >= 2, f"prefill max_w={max_w} occupancy {occ_pre} < 2"
        results["prefill"][str(max_w)] = {"smem_bytes": smem_pre, "occ": occ_pre, "regs": regs_pre}
    print("  PASS: All dynamic GemmSmem sizes and SM80 occupancies verified.")
    return results


def verify_exact_parity(ops, dev) -> dict[str, Any]:
    import torch

    print("\n[2/3] Verifying bit-for-bit torch.equal parity (max_w=<layer_max> vs max_w=48 vs max_w=0 vs omitted)")
    total_checks = 0

    def check_case(label: str, D: int, I_loc: int, top_k: int, expert_codes: list[str], ms: tuple[int, ...], ctas_list: tuple[int, ...]):
        nonlocal total_checks
        Kl = len(expert_codes)
        layer = allocate_layer_gpu(dev, D, I_loc, expert_codes, seed=100 + D + I_loc + CODE_IDS[expert_codes[0]])
        ws_words = int(ops.fitq2_moe_workspace_size(max(ms), D, I_loc, top_k, Kl, 128))
        ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)
        max_w = layer["max_w"]

        for ctas in ctas_list:
            ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)
            for M in ms:
                x, ids, w, _ = make_inputs(dev, M, D, Kl, top_k, seed=500 + M * 17 + D + ctas)
                out_48 = torch.empty_like(x)
                out_dyn = torch.empty_like(x)
                out_def = torch.empty_like(x)
                out_omit = torch.empty_like(x)

                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                run_moe(ops, x, ids, w, layer, I_loc, out_48, ws, 48)
                path48 = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                assert path48 == 1, f"{label} M={M}: expected fast path (1), got {path48}"

                run_moe(ops, x, ids, w, layer, I_loc, out_dyn, ws, max_w)
                path_dyn = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                assert path_dyn == 1, f"{label} M={M}: expected fast path (1), got {path_dyn}"

                run_moe(ops, x, ids, w, layer, I_loc, out_def, ws, 0)
                run_moe(ops, x, ids, w, layer, I_loc, out_omit, ws, None)
                torch.cuda.synchronize(dev)

                assert torch.isfinite(out_dyn).all(), f"{label} ctas={ctas} M={M}: non-finite values in output"
                assert torch.equal(out_dyn, out_48), f"MISMATCH {label} ctas={ctas} M={M} max_w={max_w} vs 48"
                assert torch.equal(out_def, out_48), f"MISMATCH {label} ctas={ctas} M={M} max_w=0 vs 48"
                assert torch.equal(out_omit, out_48), f"MISMATCH {label} ctas={ctas} M={M} omitted vs 48"
                total_checks += 1
        del layer, ws

    # A. Every single code (fq0p5..fq6 + plain8), odd & even block counts, all M in [1,2,7,8,15,16,32,64,96]
    odd_even_shapes = (
        ("odd_blk(D=768,I=384)", 768, 384, 4, 8),    # NB_gu=3 (odd), NB_dn=3 (odd)
        ("even_blk(D=1024,I=512)", 1024, 512, 4, 8),  # NB_gu=4 (even), NB_dn=4 (even)
    )
    all_codes = ALL_15_CODES + ("plain8",)
    for cname in all_codes:
        for sname, D, I_loc, top_k, Kl in odd_even_shapes:
            check_case(f"{cname}/{sname}", D, I_loc, top_k, [cname] * Kl, PARITY_MS, (2, 3))
        print(f"  PASS code={cname:6s} (max_w={CODE_WORDS[cname]:2d}) across odd/even blocks, ctas={{2,3}}, M={list(PARITY_MS)}")

    # B. Real I=1536 shapes (Hy4.1 PP=2 D=1536/I=1536 AND D=4096/I=1536 -> N=3072 gu / N=4096 dn)
    real_shapes = (
        ("Hy4.1_PP2(D=1536,I=1536)", 1536, 1536, 16, 32),
        ("Wide_I1536(D=4096,I=1536)", 4096, 1536, 8, 24),
    )
    mixes = (
        ("fq4", ["fq4"]),
        ("fq4p5", ["fq4p5"]),
        ("fq5", ["fq5"]),
        ("fq5p5", ["fq5p5"]),
        ("fq6", ["fq6"]),
        ("plain8", ["plain8"]),
        ("mix_4_4p5_5", ["fq4", "fq4p5", "fq5"]),
        ("mix_4_4p5_5p5", ["fq4", "fq4p5", "fq5p5"]),
        ("mix_4_4p5_5p5_6", ["fq4", "fq4p5", "fq5p5", "fq6"]),
    )
    for sname, D, I_loc, top_k, Kl in real_shapes:
        for mname, palette in mixes:
            codes = [palette[i % len(palette)] for i in range(Kl)]
            check_case(f"{sname}/{mname}", D, I_loc, top_k, codes, PARITY_MS, (2, 3))
        print(f"  PASS shape={sname} across {len(mixes)} code configs, ctas={{2,3}}, M={list(PARITY_MS)}")

    torch.cuda.empty_cache()
    print(f"  PASS: {total_checks} exact torch.equal parity checks succeeded (0 mismatches).")
    return {"total_checks": total_checks, "passed": True}


def bench_graph_us(fn, dev, iters: int = 80, reps: int = 7, idle_s: float = 0.1) -> float:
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


def run_benchmark(ops, dev, reps: int, idle_s: float) -> dict[str, Any]:
    import torch

    print("\n[3/3] Microbenchmark: I=1536 @ M=8,16,32,64 — DECODE_CTAS=2 vs 3 x max_w=dynamic vs 48")
    D, I_loc, top_k, E_loc = 1536, 1536, 16, 512
    ws_words = int(ops.fitq2_moe_workspace_size(max(BENCH_MS), D, I_loc, top_k, E_loc, 128))
    ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)

    configs: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = (
        ("fq4", (("fq4", 1.0),)),
        ("fq4p5", (("fq4p5", 1.0),)),
        ("fq5", (("fq5", 1.0),)),
        ("fq5p5", (("fq5p5", 1.0),)),
        ("mix_4_4p5_5p5", (("fq4", 0.35), ("fq4p5", 0.35), ("fq5p5", 0.30))),
        ("mix_4_4p5_5p5_6", (("fq4", 0.30), ("fq4p5", 0.30), ("fq5p5", 0.25), ("fq6", 0.15))),
    )

    inputs = {M: make_inputs(dev, M, D, E_loc, top_k, seed=9000 + M) for M in BENCH_MS}
    out_report: dict[str, Any] = {"shape": {"D": D, "I_loc": I_loc, "top_k": top_k, "E_loc": E_loc}, "configs": {}}

    print(
        f"  {'config':18s} | {'W':>2s} | {'M':>2s} | "
        f"{'c2_w48':>7s} | {'c2_dyn':>7s} | {'c2_spd':>6s} | "
        f"{'c3_w48':>7s} | {'c3_dyn':>7s} | {'c3_spd':>6s} | {'c2/c3':>6s} | {'best_GB/s':>9s}"
    )
    print(
        f"  {'-'*18}-+-{'-'*2}-+-{'-'*2}-+-"
        f"{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-"
        f"{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*6}-+-{'-'*9}"
    )

    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
    for cfg_name, mix in configs:
        if len(mix) == 1:
            codes = [mix[0][0]] * E_loc
        else:
            counts = [int(round(E_loc * f)) for _, f in mix[:-1]]
            counts.append(E_loc - sum(counts))
            codes = []
            for (cn, _), cnt in zip(mix, counts):
                codes.extend([cn] * cnt)
            np.random.default_rng(17).shuffle(codes)
        layer = allocate_layer_gpu(dev, D, I_loc, codes, seed=700 + len(cfg_name))
        max_w = layer["max_w"]
        cfg_out: dict[str, Any] = {"max_w": max_w, "by_M": {}}

        for M in BENCH_MS:
            x, ids, w, ids_np = inputs[M]
            out = torch.empty_like(x)
            uniq_ids = np.unique(ids_np)
            hbm_bytes = int(layer["per_e_bytes"][uniq_ids].sum())
            iters = 80 if M <= 32 else 40

            res_pts: dict[tuple[int, int], float] = {}
            for ctas in (2, 3):
                ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)
                for mw in (48, max_w):
                    def fn():
                        run_moe(ops, x, ids, w, layer, I_loc, out, ws, mw)
                    res_pts[(ctas, mw)] = bench_graph_us(fn, dev, iters=iters, reps=reps, idle_s=idle_s)

            c2_48, c2_dyn = res_pts[(2, 48)], res_pts[(2, max_w)]
            c3_48, c3_dyn = res_pts[(3, 48)], res_pts[(3, max_w)]
            best_us = min(c2_48, c2_dyn, c3_48, c3_dyn)
            best_gbs = hbm_bytes / (best_us * 1e-6) / 1e9
            print(
                f"  {cfg_name:18s} | {max_w:2d} | {M:2d} | "
                f"{c2_48:7.1f} | {c2_dyn:7.1f} | {c2_48/c2_dyn:5.3f}x | "
                f"{c3_48:7.1f} | {c3_dyn:7.1f} | {c3_48/c3_dyn:5.3f}x | "
                f"{c3_dyn/c2_dyn:5.3f}x | {best_gbs:9.1f}"
            )
            cfg_out["by_M"][str(M)] = {
                "unique_experts": int(uniq_ids.size),
                "hbm_mb": round(hbm_bytes / 1e6, 3),
                "c2_w48_us": round(c2_48, 2),
                "c2_dyn_us": round(c2_dyn, 2),
                "c2_dyn_speedup": round(c2_48 / c2_dyn, 4),
                "c3_w48_us": round(c3_48, 2),
                "c3_dyn_us": round(c3_dyn, 2),
                "c3_dyn_speedup": round(c3_48 / c3_dyn, 4),
                "c2_vs_c3_dyn_speedup": round(c3_dyn / c2_dyn, 4),
                "best_gb_s": round(best_gbs, 1),
            }
        out_report["configs"][cfg_name] = cfg_out
        del layer
        torch.cuda.empty_cache()

    del ws, inputs
    torch.cuda.empty_cache()
    return out_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Win 3 dynamic GemmSmem GPU parity & microbenchmark")
    ap.add_argument("--so", type=Path, required=True, help="Path to built _fitq2_C.so")
    ap.add_argument("--skip-bench", action="store_true", help="Run smem/occupancy + parity checks only")
    ap.add_argument("--reps", type=int, default=7, help="Timed repetitions per benchmark point")
    ap.add_argument("--idle-s", type=float, default=0.1, help="Cool-down sleep between timed windows")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required for test_fitq2_win3_gpu.py", file=sys.stderr)
        return 2

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    ops = load_ops(args.so)
    print(f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Extension: {args.so.resolve()}")

    saved_ctas = int(ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, -1))
    saved_gen = int(ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, -1))
    try:
        report: dict[str, Any] = {
            "device": {"name": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count},
            "so": str(args.so.resolve()),
        }
        report["smem_and_occupancy"] = verify_smem_and_occupancy(ops)
        report["parity"] = verify_exact_parity(ops, dev)
        if not args.skip_bench:
            report["bench_i1536"] = run_benchmark(ops, dev, reps=args.reps, idle_s=args.idle_s)
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote JSON report: {args.json}")
    finally:
        ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, saved_ctas)
        ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, saved_gen)

    return 0


if __name__ == "__main__":
    sys.exit(main())
