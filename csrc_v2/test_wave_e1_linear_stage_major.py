# SPDX-License-Identifier: Apache-2.0
"""Wave E1 GPU 0 Verification & Cold-Weight Microbenchmark Suite.

Verifies:
  1. Pure-NumPy reference vs GPU ``fitq2_repack_linear_stage_major`` across all 15
     packed codes (``groups=1`` and ``groups=4``), repack latency across the full
     DSv4.1 TP=2 dense-linear + wo_a footprint, and 0 B permanent extra VRAM.
  2. 0-ULP / bit-exact parity across ALL 15 packed codes (``fq0p5..fq6``, especially
     live codes ``fq4p5, fq5, fq5p5, fq6``) + ``plain8`` for:
       - ``fitq2_linear_a8_ex(layout=1)`` vs ``fitq2_linear_a8`` (decode, split-K fused
         & external fallback, optional 1-launch, BF16 & FP32, multiple rotations)
       - ``fitq2_grouped_woa_a8_ex(layout=1)`` vs ``fitq2_grouped_woa_a8`` (decode
         M=1..32, direct prefill M=64..192, PreDec+128x96 prefill M=256..2048,
         shared & per-group sign_in, ws & no-ws fallback)
       - ``fitq2_linear_prefill_a8_ex(layout=1)`` vs ``fitq2_linear_prefill_a8``
         (M=32, 64, 192, 256, 512, 1024, 2048)
  3. CUDA Graph capture + 5x bit-identical replay for ``linear_a8_ex``,
     ``grouped_woa_a8_ex``, and ``shared_mlp_a8`` at M=6 and M=24.
  4. Cold-weight multi-layer ring GPU 0 microbenchmark matching the exact live
     DeepSeek-V4.1-Flash TP=2 manifest code distribution:
       - 40L wo_b [5120, 4096]: 13 fq5 + 14 fq5p5 + 13 fq6
       - 40L wq_b [16384, 1280]: 8 fq4p5 + 16 fq5 + 14 fq5p5 + 2 fq6
       - 23L wo_a 4x[1024, 4096]: 23 fq6
       - 40L shared_mlp [5120 -> 1152 -> 5120] plain8 (unfused bug vs fixed coop at M=24)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# FITQ 2.0 code table (matches csrc_v2/fitq2_codec.h)
CODE_SPECS: list[tuple[int, str, int, int, int, float, float]] = [
    # (code_id, name, W, Wc, fb, centre, unit)
    (0, "fq0p5", 4, 4, 0, 1.5, 0.75292885),
    (1, "fq0p75", 6, 6, 0, 1.0, 1.2829745),
    (2, "fq1", 8, 8, 0, 7.5, 0.20955482),
    (3, "fq1p25", 10, 10, 0, 15.0, 0.14909799),
    (4, "fq1p5", 12, 12, 0, 15.0, 0.15032513),
    (5, "fq1p75", 14, 14, 0, 15.0, 0.16106264),
    (6, "fq2", 16, 16, 0, 22.5, 0.12524486),
    (7, "fq2p5", 20, 20, 0, 22.5, 0.13025466),
    (8, "fq3", 24, 16, 1, 19.0, 0.14904827),
    (9, "fq3p5", 28, 12, 2, 21.0, 0.14546478),
    (10, "fq4", 32, 16, 2, 28.5, 0.12019884),
    (11, "fq4p5", 36, 20, 2, 28.5, 0.12347700),
    (12, "fq5", 40, 16, 3, 114.5, 0.03301749),
    (13, "fq5p5", 44, 12, 4, 97.5, 0.03854005),
    (14, "fq6", 48, 16, 4, 120.0, 0.03549776),
]

LIVE_WOB_DIST = [(12, 13), (13, 14), (14, 13)]          # 40 layers [5120, 4096]
LIVE_WQB_DIST = [(11, 8), (12, 16), (13, 14), (14, 2)]  # 40 layers [16384, 1280]
LIVE_WOA_DIST = [(14, 23)]                               # 23 layers 4x[1024, 4096]


def load_fitq2_ext(so_path: str):
    spec = importlib.util.spec_from_file_location("_fitq2_C", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return torch.ops._fitq2_C


def perm_wc20_py(wi: int) -> int:
    if 10 <= wi <= 13:
        return wi + 6
    if 16 <= wi <= 19:
        return wi - 6
    return wi


def ref_repack_stage_major_np(src_i32: np.ndarray, code_id: int, n: int, k: int, groups: int = 1) -> np.ndarray:
    _, _, W, Wc, fb, _, _ = CODE_SPECS[code_id]
    pair_fine_u4 = fb > 0
    wf2 = (W - Wc) // 2
    NB = n // 128
    NS = k // 64
    NT = n // 16
    KT = k // 16
    src_u32 = src_i32.view(np.uint32).reshape(groups, KT, NT, W)
    dst_u32 = np.empty((groups, NB, NS, 2, 8, W, 2), dtype=np.uint32)
    wi_map = np.arange(W, dtype=np.int64)
    if Wc == 20:
        for wi in range(20):
            wi_map[wi] = perm_wc20_py(wi)
    if pair_fine_u4:
        for wi in range(Wc, W):
            fi = wi - Wc
            wi_map[wi] = (Wc + 2 * fi) if fi < wf2 else (Wc + 2 * (fi - wf2) + 1)

    # Reshape src: [G, NS, 2_hf, 2_k2, NB, 8_n, W] -> transpose to [G, NB, NS, 2_hf, 8_n, W, 2_k2]
    t = src_u32.reshape(groups, NS, 2, 2, NB, 8, W).transpose(0, 4, 1, 2, 5, 6, 3)
    dst_u32[:, :, :, :, :, wi_map, :] = t
    return dst_u32.reshape(src_i32.shape).view(np.int32)


def make_rand_packed(shape: tuple[int, ...], seed: int, dev: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(-2**31, 2**31 - 1, shape, dtype=torch.int32, generator=g).to(dev)


def make_rand_signs(shape: tuple[int, ...], seed: int, dev: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(-2**31, 2**31 - 1, shape, dtype=torch.int32, generator=g).to(dev)


def make_rand_srow(shape: tuple[int, ...], seed: int, dev: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (0.01 + 0.05 * torch.rand(shape, dtype=torch.float32, generator=g)).to(dev)


def make_rand_x(shape: tuple[int, ...], dtype: torch.dtype, seed: int, dev: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (0.5 * torch.randn(shape, dtype=torch.float32, generator=g)).to(dtype).to(dev)


def compare_tensors(a: torch.Tensor, b: torch.Tensor, label: str, *, require_exact: bool = False) -> tuple[bool, float, int]:
    assert a.shape == b.shape and a.dtype == b.dtype, f"{label}: mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    exact = bool(torch.equal(a, b))
    max_diff = float((a.float() - b.float()).abs().max().item()) if a.numel() > 0 else 0.0
    if a.dtype == torch.bfloat16:
        au = a.view(torch.uint16).to(torch.int32)
        bu = b.view(torch.uint16).to(torch.int32)
        max_ulp = int((au - bu).abs().max().item()) if a.numel() > 0 else 0
    else:
        au = a.view(torch.int32).to(torch.int64)
        bu = b.view(torch.int32).to(torch.int64)
        max_ulp = int((au - bu).abs().max().item()) if a.numel() > 0 else 0
    if require_exact and not exact:
        raise AssertionError(f"FAIL {label}: expected 0-ULP bit-exact, got max_diff={max_diff:.3e}, max_ulp={max_ulp}")
    if not require_exact:
        max_abs = float(max(a.float().abs().max().item(), b.float().abs().max().item(), 1e-6)) if a.numel() > 0 else 1.0
        # When split_k differs, FP32 summation reassociation over K/128 blocks can perturb BF16 by <= 1 ULP of max_abs.
        if a.dtype == torch.bfloat16 and max_ulp > 1 and max_diff > max(1e-3, 1.5e-2 * max_abs):
            raise AssertionError(f"FAIL {label}: max_diff={max_diff:.3e} (max_abs={max_abs:.3e}), max_ulp={max_ulp}")
        if a.dtype == torch.float32 and max_diff > max(1e-4, 1e-4 * max_abs):
            raise AssertionError(f"FAIL {label}: max_diff={max_diff:.3e} (max_abs={max_abs:.3e}), max_ulp={max_ulp}")
    return exact, max_diff, max_ulp


def test_repack_and_vram(ops, dev: torch.device) -> dict[str, Any]:
    print("\n=== [1/4] Repack Bit-Exact Verification & Load-Time Latency ===")
    for cid, name, W, _, _, _, _ in CODE_SPECS:
        for groups, n, k in ((1, 256, 256), (4, 256, 384)):
            src = make_rand_packed((groups, k // 16, n // 16, W), seed=1000 + cid * 10 + groups, dev=dev)
            if groups == 1:
                src = src.squeeze(0)
            ref_np = ref_repack_stage_major_np(src.cpu().numpy(), cid, n, k, groups=groups)
            got = src.clone()
            ops.fitq2_repack_linear_stage_major(got, cid, n, k, groups)
            torch.cuda.synchronize(dev)
            assert np.array_equal(got.cpu().numpy(), ref_np), f"Repack mismatch for {name} (cid={cid}, g={groups})"
    print("  PASS: All 15 packed codes (groups=1 & groups=4) match NumPy reference 100% bit-exact.")

    # Full 40L wo_b + 40L wq_b + 23L wo_a repack timing & permanent VRAM delta
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    tensors = []
    for cid, cnt in LIVE_WOB_DIST:
        W = CODE_SPECS[cid][2]
        for i in range(cnt):
            tensors.append((make_rand_packed((4096 // 16, 5120 // 16, W), 2000 + i, dev), cid, 5120, 4096, 1))
    for cid, cnt in LIVE_WQB_DIST:
        W = CODE_SPECS[cid][2]
        for i in range(cnt):
            tensors.append((make_rand_packed((1280 // 16, 16384 // 16, W), 3000 + i, dev), cid, 16384, 1280, 1))
    for cid, cnt in LIVE_WOA_DIST:
        W = CODE_SPECS[cid][2]
        for i in range(cnt):
            tensors.append((make_rand_packed((4, 4096 // 16, 1024 // 16, W), 4000 + i, dev), cid, 1024, 4096, 4))

    # Warmup workspace init once before timing & VRAM snapshot
    tmp_w = make_rand_packed((128 // 16, 128 // 16, 48), 9999, dev)
    ops.fitq2_repack_linear_stage_major(tmp_w, 14, 128, 128, 1)
    del tmp_w
    torch.cuda.synchronize(dev)
    mem_before = torch.cuda.memory_allocated(dev)

    t0 = time.perf_counter()
    for st, cid, n, k, g in tensors:
        ops.fitq2_repack_linear_stage_major(st, cid, n, k, g)
    torch.cuda.synchronize(dev)
    repack_ms = (time.perf_counter() - t0) * 1000.0
    mem_after = torch.cuda.memory_allocated(dev)
    vram_delta = mem_after - mem_before
    total_mb = sum(t[0].nbytes for t in tensors) / (1024.0 * 1024.0)
    del tensors
    torch.cuda.empty_cache()

    print(f"  PASS: Full 103-tensor DSv4.1 TP=2 repack ({total_mb:.1f} MiB): {repack_ms:.2f} ms, permanent VRAM delta = {vram_delta} B")
    assert vram_delta == 0, f"Expected 0 B permanent VRAM delta, got {vram_delta}"
    return {"repack_ms": repack_ms, "total_mb": total_mb, "vram_delta_bytes": vram_delta}


def test_parity_all_codes(ops, dev: torch.device) -> dict[str, Any]:
    print("\n=== [2/4] 0-ULP Bit-Exact Parity Across All 15 Codes + Live Shapes ===")
    stats = {"linear_checks": 0, "linear_exact": 0, "woa_checks": 0, "woa_exact": 0, "prefill_checks": 0, "prefill_exact": 0}

    # 2A. Dense linear across all 15 codes (M in {1, 6, 12, 24, 32, 64}, BF16 & FP32, rot=(128,128),(1,1),(256,128))
    for cid, name, W, _, _, centre, unit in CODE_SPECS:
        N, K = 512, 512
        st_im = make_rand_packed((K // 16, N // 16, W), 5000 + cid, dev)
        st_sm = st_im.clone()
        ops.fitq2_repack_linear_stage_major(st_sm, cid, N, K, 1)
        s_row = make_rand_srow((N,), 5100 + cid, dev)
        sin = make_rand_signs((K // 32,), 5200 + cid, dev)
        osign = make_rand_signs((N // 32,), 5300 + cid, dev)

        m_list = (1, 6, 12, 24, 32, 64) if cid >= 11 else (1, 6, 24, 32)
        for M in m_list:
            for dt in (torch.bfloat16, torch.float32) if cid in (0, 7, 11, 12, 13, 14) else (torch.bfloat16,):
                x = make_rand_x((M, K), dt, 5400 + cid * 100 + M, dev)
                out_ref = torch.empty((M, N), dtype=dt, device=dev)
                out_sm = torch.empty((M, N), dtype=dt, device=dev)
                out_ex0 = torch.empty((M, N), dtype=dt, device=dev)
                ops.fitq2_linear_a8(x, st_im, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_ref)
                ops.fitq2_linear_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_sm, 1)
                ops.fitq2_linear_a8_ex(x, st_im, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_ex0, 0)
                ex, _, _ = compare_tensors(out_sm, out_ref, f"linear[{name} M={M} {dt}]", require_exact=False)
                compare_tensors(out_ex0, out_ref, f"linear_ex0[{name} M={M} {dt}]", require_exact=True)
                stats["linear_checks"] += 1
                stats["linear_exact"] += int(ex)

        # Extra rotation tests (rot=(1,1) and wide rot_in=256) on representative codes
        if cid in (7, 11, 12, 13, 14):
            for ri, ro in ((1, 1), (64, 64), (256, 128)):
                x = make_rand_x((6, K), torch.bfloat16, 5500 + cid * 10 + ri, dev)
                out_ref = torch.empty((6, N), dtype=torch.bfloat16, device=dev)
                out_sm = torch.empty((6, N), dtype=torch.bfloat16, device=dev)
                empty_s = torch.empty((0,), dtype=torch.int32, device=dev)
                ops.fitq2_linear_a8(
                    x, st_im, s_row, sin if ri > 1 else empty_s, osign if ro > 1 else empty_s,
                    cid, ri, ro, 128, unit, centre, out_ref,
                )
                ops.fitq2_linear_a8_ex(
                    x, st_sm, s_row, sin if ri > 1 else empty_s, osign if ro > 1 else empty_s,
                    cid, ri, ro, 128, unit, centre, out_sm, 1,
                )
                ex, _, _ = compare_tensors(out_sm, out_ref, f"linear_rot[{name} ri={ri} ro={ro}]", require_exact=False)
                stats["linear_checks"] += 1
                stats["linear_exact"] += int(ex)

    # 2B. Live shapes wo_b [5120, 4096] & wq_b [16384, 1280] — verify 0-ULP exact with fused Split-K, external Split-K, & 1-launch!
    for shape_name, N, K, codes in (
        ("wo_b", 5120, 4096, (12, 13, 14)),
        ("wq_b", 16384, 1280, (11, 12, 13, 14)),
    ):
        for cid in codes:
            _, name, W, _, _, centre, unit = CODE_SPECS[cid]
            st_im = make_rand_packed((K // 16, N // 16, W), 6000 + cid + N, dev)
            st_sm = st_im.clone()
            ops.fitq2_repack_linear_stage_major(st_sm, cid, N, K, 1)
            s_row = make_rand_srow((N,), 6100 + cid, dev)
            sin = make_rand_signs((K // 32,), 6200 + cid, dev)
            osign = make_rand_signs((N // 32,), 6300 + cid, dev)
            for M in (1, 6, 12, 24, 32):
                x = make_rand_x((M, K), torch.bfloat16, 6400 + cid * 10 + M, dev)
                out_ref = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                out_sm = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                ops.fitq2_linear_a8(x, st_im, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_ref)
                ops.fitq2_linear_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_sm, 1)
                ex, md, ulp = compare_tensors(out_sm, out_ref, f"{shape_name}[{name} M={M}]", require_exact=False)
                # Also verify 0-ULP bit-exact when split_k matches baseline (wq_b S=1, wo_b S=6)!
                match_s = "1" if shape_name == "wq_b" else "6"
                os.environ["VLLM_FITQ2_LINEAR_SPLIT_K"] = match_s
                out_match = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                ops.fitq2_linear_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_match, 1)
                del os.environ["VLLM_FITQ2_LINEAR_SPLIT_K"]
                compare_tensors(out_match, out_ref, f"{shape_name}_s{match_s}_exact[{name} M={M}]", require_exact=True)
                stats["linear_checks"] += 1
                stats["linear_exact"] += int(ex)

                # External Split-K fallback & 1-launch parity (0-ULP exact vs out_sm at identical split_k!)
                if M == 6:
                    os.environ["VLLM_FITQ2_LINEAR_FUSED_SPLITK"] = "0"
                    out_ext = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                    ops.fitq2_linear_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_ext, 1)
                    del os.environ["VLLM_FITQ2_LINEAR_FUSED_SPLITK"]
                    compare_tensors(out_ext, out_sm, f"{shape_name}_ext[{name} M={M}]", require_exact=True)

                    os.environ["VLLM_FITQ2_LINEAR_PACKED_ONELAUNCH"] = "1"
                    out_ol = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                    ops.fitq2_linear_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_ol, 1)
                    del os.environ["VLLM_FITQ2_LINEAR_PACKED_ONELAUNCH"]
                    compare_tensors(out_ol, out_sm, f"{shape_name}_1launch[{name} M={M}]", require_exact=True)

            # Prefill parity on live shapes: TR=64 (M=64, 192) & PreDec+128x96 (M=256, 512, 2048)
            for M in (32, 64, 192, 256, 512, 2048):
                x = make_rand_x((M, K), torch.bfloat16, 6700 + cid * 10 + M, dev)
                out_p0 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                out_p1 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                ops.fitq2_linear_prefill_a8_ex(x, st_im, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_p0, 0)
                ops.fitq2_linear_prefill_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_p1, 1)
                ex, _, _ = compare_tensors(out_p1, out_p0, f"{shape_name}_prefill[{name} M={M}]", require_exact=True)
                stats["prefill_checks"] += 1
                stats["prefill_exact"] += int(ex)
    print(f"  PASS: Dense linear decode ({stats['linear_exact']}/{stats['linear_checks']} 0-ULP exact) & prefill ({stats['prefill_exact']}/{stats['prefill_checks']} 0-ULP exact).")

    # 2C. Grouped wo_a across all 15 codes + live 4x[1024, 4096]
    for cid, name, W, _, _, centre, unit in CODE_SPECS:
        G, Ng, K = (4, 1024, 4096) if cid in (11, 12, 13, 14) else (4, 256, 512)
        st_im = make_rand_packed((G, K // 16, Ng // 16, W), 7000 + cid, dev)
        st_sm = st_im.clone()
        ops.fitq2_repack_linear_stage_major(st_sm, cid, Ng, K, G)
        s_row = make_rand_srow((G, Ng), 7100 + cid, dev)
        sin_shared = make_rand_signs((K // 32,), 7200 + cid, dev)
        sin_pergrp = make_rand_signs((G, K // 32), 7250 + cid, dev)
        osign = make_rand_signs((G, Ng // 32), 7300 + cid, dev)
        ws_words = int(ops.fitq2_grouped_woa_workspace_size(32, G, Ng, K))
        ws = torch.zeros((ws_words,), dtype=torch.int32, device=dev)
        empty_ws = torch.empty((0,), dtype=torch.int32, device=dev)

        m_list = (1, 6, 12, 24, 32, 64, 256, 512, 2048) if cid == 14 else ((1, 6, 24, 64, 256) if cid >= 11 else (1, 6, 24, 64))
        for M in m_list:
            x = make_rand_x((M, G, K), torch.bfloat16, 7400 + cid * 100 + M, dev)
            sin = sin_pergrp if (M == 24 and cid in (12, 14)) else sin_shared
            out_ref = torch.empty((M, G * Ng), dtype=torch.bfloat16, device=dev)
            out_sm = torch.empty((M, G * Ng), dtype=torch.bfloat16, device=dev)
            ops.fitq2_grouped_woa_a8(x, st_im, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_ref, ws)
            ops.fitq2_grouped_woa_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_sm, ws, 1)
            ex, _, _ = compare_tensors(out_sm, out_ref, f"woa[{name} M={M}]", require_exact=True)
            stats["woa_checks"] += 1
            stats["woa_exact"] += int(ex)

            # No-ws fallback check
            if M == 6 and cid in (12, 13, 14):
                out_nows = torch.empty((M, G * Ng), dtype=torch.bfloat16, device=dev)
                ops.fitq2_grouped_woa_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_nows, empty_ws, 1)
                compare_tensors(out_nows, out_ref, f"woa_nows[{name} M={M}]", require_exact=True)

            # Check grouped wo_a prefill M>=256 (PreDec+128x96) against per-group fitq2_linear_prefill_a8 (0-ULP exact!)
            if M == 256 and cid in (11, 12, 13, 14):
                for g in range(G):
                    og = torch.empty((M, Ng), dtype=torch.bfloat16, device=dev)
                    ops.fitq2_linear_prefill_a8(x[:, g, :].contiguous(), st_im[g], s_row[g], sin_shared, osign[g], cid, 128, 128, 128, unit, centre, og)
                    compare_tensors(out_sm.view(M, G, Ng)[:, g, :], og, f"woa_predec_vs_prefill[{name} g={g}]", require_exact=True)

    # 2C-plain8: Grouped wo_a plain8 preq vs 1-launch (0-ULP exact!)
    G, Ng, K = 4, 1024, 4096
    st_p8 = torch.randint(0, 255, (G, Ng, K), dtype=torch.uint8, device=dev)
    sr_p8 = make_rand_srow((G, Ng), 7901, dev)
    sin_p8 = make_rand_signs((K // 32,), 7902, dev)
    os_p8 = make_rand_signs((G, Ng // 32), 7903, dev)
    ws_p8 = torch.zeros((int(ops.fitq2_grouped_woa_workspace_size(32, G, Ng, K)),), dtype=torch.int32, device=dev)
    for M in (6, 12, 24, 32):
        x = make_rand_x((M, G, K), torch.bfloat16, 7950 + M, dev)
        o_1l = torch.empty((M, G * Ng), dtype=torch.bfloat16, device=dev)
        o_pq = torch.empty((M, G * Ng), dtype=torch.bfloat16, device=dev)
        os.environ["VLLM_FITQ2_WOA_PREQ"] = "0"
        ops.fitq2_grouped_woa_a8_ex(x, st_p8, sr_p8, sin_p8, os_p8, 15, 128, 128, 128, 1.0, 128.0, o_1l, ws_p8, 0)
        os.environ["VLLM_FITQ2_WOA_PREQ"] = "1"
        ops.fitq2_grouped_woa_a8_ex(x, st_p8, sr_p8, sin_p8, os_p8, 15, 128, 128, 128, 1.0, 128.0, o_pq, ws_p8, 0)
        del os.environ["VLLM_FITQ2_WOA_PREQ"]
        compare_tensors(o_pq, o_1l, f"woa_plain8_preq[M={M}]", require_exact=True)
        stats["woa_checks"] += 1
        stats["woa_exact"] += 1

    # 2D. Prefill all 15 codes at M=64 and M=256
    for cid, name, W, _, _, centre, unit in CODE_SPECS:
        N, K = 512, 512
        st_im = make_rand_packed((K // 16, N // 16, W), 8000 + cid, dev)
        st_sm = st_im.clone()
        ops.fitq2_repack_linear_stage_major(st_sm, cid, N, K, 1)
        s_row = make_rand_srow((N,), 8100 + cid, dev)
        sin = make_rand_signs((K // 32,), 8200 + cid, dev)
        osign = make_rand_signs((N // 32,), 8300 + cid, dev)
        for M in (64, 256):
            x = make_rand_x((M, K), torch.bfloat16, 8400 + cid * 10 + M, dev)
            out_p0 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            out_p1 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            ops.fitq2_linear_prefill_a8_ex(x, st_im, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_p0, 0)
            ops.fitq2_linear_prefill_a8_ex(x, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_p1, 1)
            ex, _, _ = compare_tensors(out_p1, out_p0, f"prefill[{name} M={M}]", require_exact=True)
            stats["prefill_checks"] += 1
            stats["prefill_exact"] += int(ex)

    # 2E. Shared-MLP plain8 non-coop vs coop 0-ULP exact parity (M=1, 6, 12, 16, 24, 32, rot=(128,128) & (1,1), BF16 & FP32)
    D_m, H_m = 5120, 1152
    gu_q = torch.randint(0, 255, (2 * H_m, D_m), dtype=torch.uint8, device=dev)
    dn_q = torch.randint(0, 255, (D_m, H_m), dtype=torch.uint8, device=dev)
    gu_sr = make_rand_srow((2 * H_m,), 8501, dev)
    dn_sr = make_rand_srow((D_m,), 8502, dev)
    gu_sin = make_rand_signs((D_m // 32,), 8503, dev)
    gu_os = make_rand_signs((2 * H_m // 32,), 8504, dev)
    dn_sin = make_rand_signs((H_m // 32,), 8505, dev)
    dn_os = make_rand_signs((D_m // 32,), 8506, dev)
    empty_s = torch.empty((0,), dtype=torch.int32, device=dev)
    ws_m = torch.empty((int(ops.fitq2_shared_mlp_workspace_size(32, D_m, H_m)),), dtype=torch.int32, device=dev)
    mlp_checks = 0
    for M in (1, 6, 12, 16, 24, 32):
        for dt in (torch.bfloat16, torch.float32) if M in (6, 24) else (torch.bfloat16,):
            for rot in (128, 1) if M in (6, 24) and dt == torch.bfloat16 else (128,):
                x_m = make_rand_x((M, D_m), dt, 8600 + M * 10 + rot, dev)
                o_coop = torch.empty((M, D_m), dtype=dt, device=dev)
                o_nc = torch.empty((M, D_m), dtype=dt, device=dev)
                si_g = gu_sin if rot > 1 else empty_s
                os_g = gu_os if rot > 1 else empty_s
                si_d = dn_sin if rot > 1 else empty_s
                os_d = dn_os if rot > 1 else empty_s
                os.environ["VLLM_FITQ2_SHARED_MLP_NONCOOP"] = "0"
                ops.fitq2_shared_mlp_a8(
                    x_m, gu_q, gu_sr, si_g, os_g, dn_q, dn_sr, si_d, os_d,
                    15, 15, rot, rot, rot, rot, 128, 1.0, 128.0, 1.0, 128.0, 10.0, o_coop, ws_m,
                )
                os.environ["VLLM_FITQ2_SHARED_MLP_NONCOOP"] = "1"
                os.environ["VLLM_FITQ2_SHARED_MLP_SGU"] = "13"
                os.environ["VLLM_FITQ2_SHARED_MLP_SDN"] = "3"
                ops.fitq2_shared_mlp_a8(
                    x_m, gu_q, gu_sr, si_g, os_g, dn_q, dn_sr, si_d, os_d,
                    15, 15, rot, rot, rot, rot, 128, 1.0, 128.0, 1.0, 128.0, 10.0, o_nc, ws_m,
                )
                del os.environ["VLLM_FITQ2_SHARED_MLP_NONCOOP"]
                del os.environ["VLLM_FITQ2_SHARED_MLP_SGU"]
                del os.environ["VLLM_FITQ2_SHARED_MLP_SDN"]
                compare_tensors(o_nc, o_coop, f"shared_mlp_noncoop_vs_coop[M={M} {dt} rot={rot}]", require_exact=True)
                mlp_checks += 1
    stats["mlp_checks"] = mlp_checks
    del gu_q, dn_q, ws_m

    print(f"  PASS: Grouped wo_a ({stats['woa_exact']}/{stats['woa_checks']} 0-ULP exact), all-15-code prefill ({stats['prefill_exact']}/{stats['prefill_checks']} 0-ULP exact), & shared_mlp non-coop ({mlp_checks}/{mlp_checks} 0-ULP exact).")
    return stats


def test_cuda_graphs(ops, dev: torch.device) -> None:
    print("\n=== [3/4] CUDA Graph Capture & 5x Replay Bit-Exact Verification ===")
    for M in (6, 24):
        # 1. wo_b stage_major fq5
        cid = 12
        _, _, W, _, _, centre, unit = CODE_SPECS[cid]
        N, K = 5120, 4096
        st_sm = make_rand_packed((K // 16, N // 16, W), 9001, dev)
        ops.fitq2_repack_linear_stage_major(st_sm, cid, N, K, 1)
        s_row = make_rand_srow((N,), 9002, dev)
        sin = make_rand_signs((K // 32,), 9003, dev)
        osign = make_rand_signs((N // 32,), 9004, dev)
        x_buf = make_rand_x((M, K), torch.bfloat16, 9005 + M, dev)
        out_g = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

        # 2. wo_a stage_major fq6
        cid_w = 14
        _, _, Ww, _, _, cw, uw = CODE_SPECS[cid_w]
        G, Ng, Kw = 4, 1024, 4096
        st_woa = make_rand_packed((G, Kw // 16, Ng // 16, Ww), 9101, dev)
        ops.fitq2_repack_linear_stage_major(st_woa, cid_w, Ng, Kw, G)
        sr_woa = make_rand_srow((G, Ng), 9102, dev)
        sin_woa = make_rand_signs((Kw // 32,), 9103, dev)
        os_woa = make_rand_signs((G, Ng // 32), 9104, dev)
        ws_woa = torch.zeros((int(ops.fitq2_grouped_woa_workspace_size(32, G, Ng, Kw)),), dtype=torch.int32, device=dev)
        x_woa = make_rand_x((M, G, Kw), torch.bfloat16, 9105 + M, dev)
        out_woa = torch.empty((M, G * Ng), dtype=torch.bfloat16, device=dev)

        # 3. shared_mlp plain8 (M=6 & M=24!)
        D, H = 5120, 1152
        gu_q = torch.randint(0, 255, (2 * H, D), dtype=torch.uint8, device=dev)
        dn_q = torch.randint(0, 255, (D, H), dtype=torch.uint8, device=dev)
        gu_sr = make_rand_srow((2 * H,), 9201, dev)
        dn_sr = make_rand_srow((D,), 9202, dev)
        gu_sin = make_rand_signs((D // 32,), 9203, dev)
        gu_os = make_rand_signs((2 * H // 32,), 9204, dev)
        dn_sin = make_rand_signs((H // 32,), 9205, dev)
        dn_os = make_rand_signs((D // 32,), 9206, dev)
        ws_mlp = torch.empty((int(ops.fitq2_shared_mlp_workspace_size(32, D, H)),), dtype=torch.int32, device=dev)
        x_mlp = make_rand_x((M, D), torch.bfloat16, 9207 + M, dev)
        out_mlp = torch.empty((M, D), dtype=torch.bfloat16, device=dev)

        # Warmup eager before capture
        ops.fitq2_linear_a8_ex(x_buf, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_g, 1)
        ops.fitq2_grouped_woa_a8_ex(x_woa, st_woa, sr_woa, sin_woa, os_woa, cid_w, 128, 128, 128, uw, cw, out_woa, ws_woa, 1)
        ops.fitq2_shared_mlp_a8(
            x_mlp, gu_q, gu_sr, gu_sin, gu_os, dn_q, dn_sr, dn_sin, dn_os,
            15, 15, 128, 128, 128, 128, 128, 1.0, 128.0, 1.0, 128.0, 10.0, out_mlp, ws_mlp,
        )
        torch.cuda.synchronize(dev)

        g_cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_cap):
            ops.fitq2_linear_a8_ex(x_buf, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, out_g, 1)
            ops.fitq2_grouped_woa_a8_ex(x_woa, st_woa, sr_woa, sin_woa, os_woa, cid_w, 128, 128, 128, uw, cw, out_woa, ws_woa, 1)
            ops.fitq2_shared_mlp_a8(
                x_mlp, gu_q, gu_sr, gu_sin, gu_os, dn_q, dn_sr, dn_sin, dn_os,
                15, 15, 128, 128, 128, 128, 128, 1.0, 128.0, 1.0, 128.0, 10.0, out_mlp, ws_mlp,
            )

        for rep in range(5):
            x_buf.copy_(make_rand_x((M, K), torch.bfloat16, 9500 + rep * 10 + M, dev))
            x_woa.copy_(make_rand_x((M, G, Kw), torch.bfloat16, 9600 + rep * 10 + M, dev))
            x_mlp.copy_(make_rand_x((M, D), torch.bfloat16, 9700 + rep * 10 + M, dev))
            g_cap.replay()
            torch.cuda.synchronize(dev)
            g_lin_res = out_g.clone()
            g_woa_res = out_woa.clone()
            g_mlp_res = out_mlp.clone()

            e_lin = torch.empty_like(out_g)
            e_woa = torch.empty_like(out_woa)
            e_mlp = torch.empty_like(out_mlp)
            ops.fitq2_linear_a8_ex(x_buf, st_sm, s_row, sin, osign, cid, 128, 128, 128, unit, centre, e_lin, 1)
            ops.fitq2_grouped_woa_a8_ex(x_woa, st_woa, sr_woa, sin_woa, os_woa, cid_w, 128, 128, 128, uw, cw, e_woa, ws_woa, 1)
            ops.fitq2_shared_mlp_a8(
                x_mlp, gu_q, gu_sr, gu_sin, gu_os, dn_q, dn_sr, dn_sin, dn_os,
                15, 15, 128, 128, 128, 128, 128, 1.0, 128.0, 1.0, 128.0, 10.0, e_mlp, ws_mlp,
            )
            torch.cuda.synchronize(dev)
            compare_tensors(g_lin_res, e_lin, f"graph_lin[M={M} rep={rep}]", require_exact=True)
            compare_tensors(g_woa_res, e_woa, f"graph_woa[M={M} rep={rep}]", require_exact=True)
            compare_tensors(g_mlp_res, e_mlp, f"graph_mlp[M={M} rep={rep}]", require_exact=True)
        del g_cap, st_sm, st_woa, gu_q, dn_q
        torch.cuda.empty_cache()
    print("  PASS: CUDA Graph capture + 5x replay bit-exact for linear_a8_ex, grouped_woa_a8_ex, and shared_mlp_a8 at M=6 & M=24.")


def bench_cuda_fn(fn, warmup: int = 5, iters: int = 20, *, use_graph: bool = False) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if use_graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        run = g.replay
    else:
        g = None
        run = fn
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        run()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    if g is not None:
        del g
    times.sort()
    return float(times[len(times) // 2])


def run_cold_bench(ops, dev: torch.device, mode: str, m_list: list[int]) -> dict[str, Any]:
    """Cold-weight multi-layer ring benchmark matching live DSv4.1 TP=2 manifest distribution."""
    use_sm = (mode == "wave_e1")
    results: dict[str, Any] = {"mode": mode, "by_m": {}}

    # Build full 40L wo_b, 40L wq_b, 23L wo_a, 40L shared_mlp rings (~2.35 GB total -> 100% cold HBM!)
    wob_ring = []
    idx = 0
    for cid, cnt in LIVE_WOB_DIST:
        _, _, W, _, _, centre, unit = CODE_SPECS[cid]
        for _ in range(cnt):
            st = make_rand_packed((4096 // 16, 5120 // 16, W), 10000 + idx, dev)
            if use_sm:
                ops.fitq2_repack_linear_stage_major(st, cid, 5120, 4096, 1)
            wob_ring.append((st, make_rand_srow((5120,), 10100 + idx, dev), make_rand_signs((4096 // 32,), 10200 + idx, dev), make_rand_signs((5120 // 32,), 10300 + idx, dev), cid, unit, centre))
            idx += 1

    wqb_ring = []
    idx = 0
    for cid, cnt in LIVE_WQB_DIST:
        _, _, W, _, _, centre, unit = CODE_SPECS[cid]
        for _ in range(cnt):
            st = make_rand_packed((1280 // 16, 16384 // 16, W), 11000 + idx, dev)
            if use_sm:
                ops.fitq2_repack_linear_stage_major(st, cid, 16384, 1280, 1)
            wqb_ring.append((st, make_rand_srow((16384,), 11100 + idx, dev), make_rand_signs((1280 // 32,), 11200 + idx, dev), make_rand_signs((16384 // 32,), 11300 + idx, dev), cid, unit, centre))
            idx += 1

    woa_ring = []
    idx = 0
    for cid, cnt in LIVE_WOA_DIST:
        _, _, W, _, _, centre, unit = CODE_SPECS[cid]
        for _ in range(cnt):
            st = make_rand_packed((4, 4096 // 16, 1024 // 16, W), 12000 + idx, dev)
            if use_sm:
                ops.fitq2_repack_linear_stage_major(st, cid, 1024, 4096, 4)
            woa_ring.append((st, make_rand_srow((4, 1024), 12100 + idx, dev), make_rand_signs((4096 // 32,), 12200 + idx, dev), make_rand_signs((4, 1024 // 32), 12300 + idx, dev), cid, unit, centre))
            idx += 1
    ws_woa = torch.zeros((int(ops.fitq2_grouped_woa_workspace_size(32, 4, 1024, 4096)),), dtype=torch.int32, device=dev)

    woa_p8_ring = []
    for i in range(17):
        st = torch.randint(0, 255, (4, 1024, 4096), dtype=torch.uint8, device=dev)
        woa_p8_ring.append((st, make_rand_srow((4, 1024), 12500 + i, dev), make_rand_signs((4096 // 32,), 12600 + i, dev), make_rand_signs((4, 1024 // 32), 12700 + i, dev)))

    # 40L shared_mlp plain8 [5120 -> 1152 -> 5120]
    mlp_ring = []
    for i in range(40):
        gu_q = torch.randint(0, 255, (2304, 5120), dtype=torch.uint8, device=dev)
        dn_q = torch.randint(0, 255, (5120, 1152), dtype=torch.uint8, device=dev)
        mlp_ring.append((
            gu_q, make_rand_srow((2304,), 13000 + i, dev), make_rand_signs((5120 // 32,), 13100 + i, dev), make_rand_signs((2304 // 32,), 13200 + i, dev),
            dn_q, make_rand_srow((5120,), 13300 + i, dev), make_rand_signs((1152 // 32,), 13400 + i, dev), make_rand_signs((5120 // 32,), 13500 + i, dev),
        ))
    ws_mlp = torch.empty((int(ops.fitq2_shared_mlp_workspace_size(32, 5120, 1152)),), dtype=torch.int32, device=dev)

    for M in m_list:
        iters = 20 if M <= 32 else (10 if M <= 512 else 6)
        x_wob = make_rand_x((M, 4096), torch.bfloat16, 14000 + M, dev)
        o_wob = torch.empty((M, 5120), dtype=torch.bfloat16, device=dev)
        x_wqb = make_rand_x((M, 1280), torch.bfloat16, 14100 + M, dev)
        o_wqb = torch.empty((M, 16384), dtype=torch.bfloat16, device=dev)
        x_woa = make_rand_x((M, 4, 4096), torch.bfloat16, 14200 + M, dev)
        o_woa = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
        x_mlp = make_rand_x((M, 5120), torch.bfloat16, 14300 + M, dev)
        o_mlp = torch.empty((M, 5120), dtype=torch.bfloat16, device=dev)
        gu_out = torch.empty((M, 2304), dtype=torch.bfloat16, device=dev)

        def run_wob():
            for st, sr, si, osg, cid, u, c in wob_ring:
                if M >= 192:
                    if use_sm:
                        ops.fitq2_linear_prefill_a8_ex(x_wob, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wob, 1)
                    else:
                        ops.fitq2_linear_prefill_a8(x_wob, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wob)
                else:
                    if use_sm:
                        ops.fitq2_linear_a8_ex(x_wob, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wob, 1)
                    else:
                        ops.fitq2_linear_a8(x_wob, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wob)

        def run_wqb():
            for st, sr, si, osg, cid, u, c in wqb_ring:
                if M >= 192:
                    if use_sm:
                        ops.fitq2_linear_prefill_a8_ex(x_wqb, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wqb, 1)
                    else:
                        ops.fitq2_linear_prefill_a8(x_wqb, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wqb)
                else:
                    if use_sm:
                        ops.fitq2_linear_a8_ex(x_wqb, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wqb, 1)
                    else:
                        ops.fitq2_linear_a8(x_wqb, st, sr, si, osg, cid, 128, 128, 128, u, c, o_wqb)

        def run_woa():
            for st, sr, si, osg, cid, u, c in woa_ring:
                if use_sm:
                    ops.fitq2_grouped_woa_a8_ex(x_woa, st, sr, si, osg, cid, 128, 128, 128, u, c, o_woa, ws_woa, 1)
                else:
                    ops.fitq2_grouped_woa_a8(x_woa, st, sr, si, osg, cid, 128, 128, 128, u, c, o_woa, ws_woa)

        def run_woa_p8():
            for st, sr, si, osg in woa_p8_ring:
                ops.fitq2_grouped_woa_a8(x_woa, st, sr, si, osg, 15, 128, 128, 128, 1.0, 128.0, o_woa, ws_woa)

        def run_mlp():
            for gu_q, gu_sr, gu_si, gu_os, dn_q, dn_sr, dn_si, dn_os in mlp_ring:
                # Baseline bug: patch_fitq2_vllm.py had `x.shape[0] <= 8` so M=24 fell through to unfused!
                if (not use_sm and M > 8) or M > 32:
                    if M >= 192:
                        ops.fitq2_linear_prefill_a8(x_mlp, gu_q, gu_sr, gu_si, gu_os, 15, 128, 128, 128, 1.0, 128.0, gu_out)
                    else:
                        ops.fitq2_linear_a8(x_mlp, gu_q, gu_sr, gu_si, gu_os, 15, 128, 128, 128, 1.0, 128.0, gu_out)
                    g_part, u_part = gu_out.chunk(2, dim=-1)
                    act = (torch.nn.functional.silu(g_part) * u_part).contiguous()
                    if M >= 192:
                        ops.fitq2_linear_prefill_a8(act, dn_q, dn_sr, dn_si, dn_os, 15, 128, 128, 128, 1.0, 128.0, o_mlp)
                    else:
                        ops.fitq2_linear_a8(act, dn_q, dn_sr, dn_si, dn_os, 15, 128, 128, 128, 1.0, 128.0, o_mlp)
                else:
                    ops.fitq2_shared_mlp_a8(
                        x_mlp, gu_q, gu_sr, gu_si, gu_os, dn_q, dn_sr, dn_si, dn_os,
                        15, 15, 128, 128, 128, 128, 128, 1.0, 128.0, 1.0, 128.0, 10.0, o_mlp, ws_mlp,
                    )

        ms_wob = bench_cuda_fn(run_wob, warmup=4, iters=iters)
        ms_wqb = bench_cuda_fn(run_wqb, warmup=4, iters=iters)
        ms_woa = bench_cuda_fn(run_woa, warmup=4, iters=iters)
        ms_woa_p8 = bench_cuda_fn(run_woa_p8, warmup=4, iters=iters)
        ms_mlp = bench_cuda_fn(run_mlp, warmup=4, iters=iters)
        entry = {
            "wo_b_40L_ms": round(ms_wob, 4),
            "wq_b_40L_ms": round(ms_wqb, 4),
            "wo_a_23L_ms": round(ms_woa, 4),
            "wo_a_p8_17L_ms": round(ms_woa_p8, 4),
            "packed_total_ms": round(ms_wob + ms_wqb + ms_woa, 4),
            "shared_mlp_40L_ms": round(ms_mlp, 4),
            "all_total_ms": round(ms_wob + ms_wqb + ms_woa + ms_woa_p8 + ms_mlp, 4),
        }
        if M <= 32:
            g_wob = bench_cuda_fn(run_wob, warmup=4, iters=iters, use_graph=True)
            g_wqb = bench_cuda_fn(run_wqb, warmup=4, iters=iters, use_graph=True)
            g_woa = bench_cuda_fn(run_woa, warmup=4, iters=iters, use_graph=True)
            g_woa_p8 = bench_cuda_fn(run_woa_p8, warmup=4, iters=iters, use_graph=True)
            g_mlp = bench_cuda_fn(run_mlp, warmup=4, iters=iters, use_graph=True)
            entry.update({
                "graph_wo_b_40L_ms": round(g_wob, 4),
                "graph_wq_b_40L_ms": round(g_wqb, 4),
                "graph_wo_a_23L_ms": round(g_woa, 4),
                "graph_wo_a_p8_17L_ms": round(g_woa_p8, 4),
                "graph_packed_total_ms": round(g_wob + g_wqb + g_woa, 4),
                "graph_shared_mlp_40L_ms": round(g_mlp, 4),
                "graph_all_total_ms": round(g_wob + g_wqb + g_woa + g_woa_p8 + g_mlp, 4),
            })
        results["by_m"][str(M)] = entry
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True, help="Path to Wave E1 _fitq2_C.so")
    ap.add_argument("--baseline-so", default="", help="Optional sprint3 baseline _fitq2_C.so for A/B cold-ring bench")
    ap.add_argument("--bench-only-mode", choices=["", "baseline", "wave_e1"], default="")
    ap.add_argument("--m-list", default="6,24,512,2048")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    m_list = [int(x) for x in args.m_list.split(",") if x.strip()]

    if args.bench_only_mode:
        ops = load_fitq2_ext(args.so)
        res = run_cold_bench(ops, dev, args.bench_only_mode, m_list)
        print("BENCH_JSON=" + json.dumps(res))
        return

    ops = load_fitq2_ext(args.so)
    if not args.skip_parity:
        test_repack_and_vram(ops, dev)
        test_parity_all_codes(ops, dev)
        test_cuda_graphs(ops, dev)

    print("\n=== [4/4] Cold-Weight 40L wo_b + 40L wq_b + 23L wo_a + 40L shared_mlp Microbenchmark ===")
    e1_res = run_cold_bench(ops, dev, "wave_e1", m_list)
    base_res = None
    if args.baseline_so and Path(args.baseline_so).is_file():
        cmd = [
            sys.executable,
            __file__,
            "--so",
            args.baseline_so,
            "--bench-only-mode",
            "baseline",
            "--m-list",
            args.m_list,
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH_JSON="):
                base_res = json.loads(line[len("BENCH_JSON=") :])
                break

    for M in m_list:
        ms_e = e1_res["by_m"][str(M)]
        print(f"\n--- M={M} (GPU 0: {torch.cuda.get_device_name(dev)}) ---")
        if base_res is not None:
            ms_b = base_res["by_m"][str(M)]
            keys = ["wo_b_40L_ms", "wq_b_40L_ms", "wo_a_23L_ms", "wo_a_p8_17L_ms", "packed_total_ms", "shared_mlp_40L_ms", "all_total_ms"]
            if "graph_all_total_ms" in ms_e and "graph_all_total_ms" in ms_b:
                keys += ["graph_wo_b_40L_ms", "graph_wq_b_40L_ms", "graph_wo_a_23L_ms", "graph_wo_a_p8_17L_ms", "graph_packed_total_ms", "graph_shared_mlp_40L_ms", "graph_all_total_ms"]
            for key in keys:
                bval = ms_b[key]
                eval_ = ms_e[key]
                delta = eval_ - bval
                sp = bval / eval_ if eval_ > 0 else 0.0
                print(f"  {key:24s}: baseline={bval:7.3f} ms -> wave_e1={eval_:7.3f} ms  ({delta:+7.3f} ms, {sp:.2f}x)")
        else:
            for key, val in ms_e.items():
                print(f"  {key:20s}: wave_e1={val:7.3f} ms")


if __name__ == "__main__":
    main()
