#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wave D GPU parity & cold-weight microbench for FITQ 2.0 SM80 MoE optimizations:
  - Optimization 1: 5-code DSv4.1 L1-Icache decode/prefill kernels (codes in {4..8})
  - Optimization 2: Load-time stage_major (CTA-stage-contiguous output_major) layout

Verifies:
  1. SM80 occupancy, register counts, and dynamic SMEM via fitq2_moe_waved_kernel_info.
  2. Exact bit-for-bit repack parity of GPU fitq2_repack_moe_stage_major vs pure NumPy reference
     across all packed codes (fq0p5..fq6) + plain8 passthrough, plus repack latency & VRAM overhead.
  3. 0-ULP / 100% bit-exact parity (torch.equal) between:
       - input_major 15-code (fitq2_moe_fused)
       - input_major 5-code  (fitq2_moe_fused_ex layout=0 code_family=1)
       - stage_major 15-code (fitq2_moe_fused_ex layout=1 code_family=0)
       - stage_major 5-code  (fitq2_moe_fused_ex layout=1 code_family=1)
     across all 5 DSv4.1 codes (fq1p5, fq1p75, fq2, fq2p5, fq3), realistic DSv4.1 live mix
     (11.2% / 14.1% / 41.3% / 30.5% / 2.8%), extra codes (fq0p5..fq6, plain8), decode
     (M=1, 6, 12, 24, 32, OCC=2 & OCC=3), prefill (M=64, 512, 1024, 2048), target
     (D=5120, I=1152, E=384, k=6) and draft (E=128, k=3), plus CUDA-graph determinism
     and reference (KNOB_FORCE_GENERAL=1) numerical accuracy.
  4. Cold-weight multi-layer ring GPU 0 microbenchmark (eliminating L2 weight caching!)
     comparing baseline input_major 15-code vs +5-code L1-Icache vs +stage_major+5-code,
     plus OCC=2 vs OCC=3 at c=1 M=6 (u~22) and c=4 M=24 (u~80), draft E=128 k=3,
     per-code fq1p5..fq3, and M=2048 prefill (TR=32 stage_major vs TR=64 input_major).

Usage:
  CUDA_VISIBLE_DEVICES=0 python3 csrc_v2/test_wave_d_output_major.py --so /tmp/wave_d_build/_fitq2_C_waved.so
  CUDA_VISIBLE_DEVICES=0 python3 csrc_v2/test_wave_d_output_major.py --so /tmp/sprint_build/out/_fitq2_C_sprint.so --baseline-only
  python3 csrc_v2/test_wave_d_output_major.py --cpu-only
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

DSV41_CODES: tuple[str, ...] = ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq3")
EXTRA_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8"
)
# Live trackA-healed-mtpfq2-hcal routed MoE mix across 40 target + 3 draft layers
LIVE_DSV41_MIX: tuple[tuple[str, float], ...] = (
    ("fq1p5", 0.112),
    ("fq1p75", 0.141),
    ("fq2", 0.413),
    ("fq2p5", 0.305),
    ("fq3", 0.029),
)

KNOB_FORCE_GENERAL = 0
KNOB_LAST_PATH = 1
KNOB_DECODE_CTAS = 2
KNOB_HEAVY_FIRST = 8

SWIGLU_LIMIT = 10.0
A100_HBM_PEAK_GBS = 2039.0  # A100 80GB PCIe 2133 MHz HBM (nominal 1935/2039)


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


CODE_WC: dict[str, int] = {
    "fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12, "fq1p75": 14,
    "fq2": 16, "fq2p5": 20, "fq3": 16, "fq3p5": 12,
    "fq4": 16, "fq4p5": 20, "fq5": 16, "fq5p5": 12, "fq6": 16,
    "plain8": 0,
}
CODE_FB: dict[str, int] = {
    "fq0p5": 0, "fq0p75": 0, "fq1": 0, "fq1p25": 0, "fq1p5": 0, "fq1p75": 0,
    "fq2": 0, "fq2p5": 0, "fq3": 1, "fq3p5": 2,
    "fq4": 2, "fq4p5": 2, "fq5": 3, "fq5p5": 4, "fq6": 4,
    "plain8": 0,
}


def _apply_stage_major_word_perm(paired: np.ndarray, W: int, Wc: int, fb: int) -> np.ndarray:
    """Apply stage_major intra-tile permutations on [..., W, 2]:
      1) Wc == 20 (fq2p5, fq4p5): swap coarse slots 10..13 <-> 16..19 for 0-conflict LDS.64.
      2) fb in {1, 2, 4}: interleave fine halves -> uint4 {kt0_fa0, kt1_fa0, kt0_fa1, kt1_fa1} for LDS.128.
    """
    out = paired.copy()
    if Wc == 20:
        out[..., 10:14, :] = paired[..., 16:20, :]
        out[..., 16:20, :] = paired[..., 10:14, :]
    if fb in (1, 2, 4):
        wf2 = (W - Wc) // 2
        fine = paired[..., Wc:, :]  # [..., 2*wf2, 2]
        out[..., Wc::2, :] = fine[..., :wf2, :]
        out[..., Wc + 1 :: 2, :] = fine[..., wf2:, :]
    return out


def numpy_repack_gu_expert(src_words: np.ndarray, D: int, I: int, W: int, Wc: int = 0, fb: int = 0) -> np.ndarray:
    """Reference CPU repack for GU: input_major [D/16, 2*I/16, W] -> stage_major [I/128, D/64, 2_hf, 2_half, 8_n, W, 2_k2]."""
    NS = D // 64
    NB = I // 128
    # [NS, 2_hf, 2_k2, 2_half, NB, 8_n, W] -> transpose -> [NB, NS, 2_hf, 2_half, 8_n, W, 2_k2]
    x = src_words.reshape(NS, 2, 2, 2, NB, 8, W)
    paired = np.ascontiguousarray(np.transpose(x, (4, 0, 1, 3, 5, 6, 2)))
    paired = _apply_stage_major_word_perm(paired, W, Wc, fb)
    return np.ascontiguousarray(paired).reshape(-1)


def numpy_repack_dn_expert(src_words: np.ndarray, D: int, I: int, W: int, Wc: int = 0, fb: int = 0) -> np.ndarray:
    """Reference CPU repack for DN: input_major [I/16, D/16, W] -> stage_major [D/256, I/64, 2_hf, 16_n, W, 2_k2]."""
    NS = I // 64
    NB = D // 256
    # [NS, 2_hf, 2_k2, NB, 16_n, W] -> transpose -> [NB, NS, 2_hf, 16_n, W, 2_k2]
    x = src_words.reshape(NS, 2, 2, NB, 16, W)
    paired = np.ascontiguousarray(np.transpose(x, (3, 0, 1, 4, 5, 2)))
    paired = _apply_stage_major_word_perm(paired, W, Wc, fb)
    return np.ascontiguousarray(paired).reshape(-1)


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
        "expert_meta_np": meta,
        "expert_map": expert_map,
        "per_e_bytes": per_e_bytes,
    }


def clone_layer_repacked(ops, layer: dict[str, Any]) -> dict[str, Any]:
    out = dict(layer)
    out["gu_streams"] = layer["gu_streams"].clone()
    out["dn_streams"] = layer["dn_streams"].clone()
    ops.fitq2_repack_moe_stage_major(
        out["gu_streams"], out["dn_streams"], out["expert_meta"], int(layer["D"]), int(layer["I_loc"])
    )
    return out


def make_inputs(
    dev,
    M: int,
    D: int,
    E: int,
    top_k: int,
    seed: int,
    skew_alpha: float = 0.0,
):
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
    """Generate skewed routing hitting close to `target_u` unique active experts (e.g. u~22 @ M=6, u~80 @ M=24)."""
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


def run_moe_base(ops, x, ids, w, layer, out, ws):
    ops.fitq2_moe_fused(
        x, ids, w,
        layer["gu_streams"], layer["dn_streams"],
        layer["gu_srow"], layer["dn_srow"],
        layer["gu_out_signs"], layer["dn_out_signs"],
        layer["gu_sign_in"], layer["dn_sign_in"],
        layer["expert_meta"], layer["expert_map"],
        128, 128, 128, 128, 128, int(layer["I_loc"]), SWIGLU_LIMIT, out, ws, int(layer["max_w"]),
    )


def run_moe_prefill_tr64(ops, x, ids, w, layer, out, ws):
    ops.fitq2_moe_prefill_a8(
        x, ids, w,
        layer["gu_streams"], layer["dn_streams"],
        layer["gu_srow"], layer["dn_srow"],
        layer["gu_out_signs"], layer["dn_out_signs"],
        layer["gu_sign_in"], layer["dn_sign_in"],
        layer["expert_meta"], layer["expert_map"],
        128, 128, 128, 128, 128, int(layer["I_loc"]), SWIGLU_LIMIT, out, ws, int(layer["max_w"]),
    )


def run_moe_ex(ops, x, ids, w, layer, out, ws, layout: int, code_family: int):
    ops.fitq2_moe_fused_ex(
        x, ids, w,
        layer["gu_streams"], layer["dn_streams"],
        layer["gu_srow"], layer["dn_srow"],
        layer["gu_out_signs"], layer["dn_out_signs"],
        layer["gu_sign_in"], layer["dn_sign_in"],
        layer["expert_meta"], layer["expert_map"],
        128, 128, 128, 128, 128, int(layer["I_loc"]), SWIGLU_LIMIT, out, ws,
        int(layer["max_w"]), int(layout), int(code_family),
    )


def verify_occupancy(ops) -> dict[str, Any]:
    print("\n[1/4] Checking SM80 Wave D kernel occupancy, registers & dynamic SMEM")
    info: dict[str, Any] = {}
    cases = (
        ("GU_dec_c3_im_15c",  True,  True,  3, 24, 0, 0, 3),
        ("DN_dec_c3_im_15c",  False, True,  3, 24, 0, 0, 3),
        ("GU_dec_c3_im_5c",   True,  True,  3, 24, 0, 1, 3),
        ("DN_dec_c3_im_5c",   False, True,  3, 24, 0, 1, 3),
        ("GU_dec_c3_sm_5c",   True,  True,  3, 24, 1, 1, 3),
        ("DN_dec_c3_sm_5c",   False, True,  3, 24, 1, 1, 3),
        ("GU_dec_c2_sm_5c",   True,  True,  2, 24, 1, 1, 2),
        ("DN_dec_c2_sm_5c",   False, True,  2, 24, 1, 1, 2),
        ("GU_dec_c3_sm_15c",  True,  True,  3, 24, 1, 0, 3),
        ("DN_dec_c3_sm_15c",  False, True,  3, 24, 1, 0, 3),
        ("GU_pre_c2_sm_5c",   True,  False, 2, 24, 1, 1, 2),
        ("DN_pre_c2_sm_5c",   False, False, 2, 24, 1, 1, 2),
        ("GU_pre_c2_sm_15c",  True,  False, 2, 24, 1, 0, 2),
        ("DN_pre_c2_sm_15c",  False, False, 2, 24, 1, 0, 2),
    )
    for label, gu, dec, ctas, mw, lay, cf, min_occ in cases:
        occ = int(ops.fitq2_moe_waved_kernel_info(gu, dec, ctas, 0, mw, lay, cf))
        regs = int(ops.fitq2_moe_waved_kernel_info(gu, dec, ctas, 1, mw, lay, cf))
        smem = int(ops.fitq2_moe_waved_kernel_info(gu, dec, ctas, 2, mw, lay, cf))
        assert occ >= min_occ, f"{label}: occ={occ} < {min_occ} (regs={regs}, smem={smem})"
        print(f"  {label:18s}: occ={occ}  regs={regs:3d}  dyn_smem={smem:5d} B")
        info[label] = {"occ": occ, "regs": regs, "dyn_smem": smem}
    return info


def verify_repack_exact(ops, dev) -> dict[str, Any]:
    import torch

    print("\n[2/4] Verifying GPU stage_major repack vs NumPy reference & measuring 384-expert repack speed")
    D, I_loc = 5120, 1152
    # 1) Exact check across ALL 16 codes (15 packed + plain8 passthrough)
    layer = allocate_layer_gpu(dev, D, I_loc, list(ALL_CODES), seed=1234)
    gu_orig = layer["gu_streams"].cpu().numpy().copy()
    dn_orig = layer["dn_streams"].cpu().numpy().copy()
    meta = layer["expert_meta_np"]

    ops.fitq2_repack_moe_stage_major(layer["gu_streams"], layer["dn_streams"], layer["expert_meta"], D, I_loc)
    torch.cuda.synchronize(dev)

    gu_gpu = layer["gu_streams"].cpu().numpy()
    dn_gpu = layer["dn_streams"].cpu().numpy()
    for e, cname in enumerate(ALL_CODES):
        cid = int(meta[e, 0])
        gu_off = int(meta[e, 2])
        dn_off = int(meta[e, 3])
        if cid == 15:
            gu_n = ((2 * I_loc * D) // 4 + 3) & ~3
            dn_n = ((D * I_loc) // 4 + 3) & ~3
            assert np.array_equal(gu_gpu[gu_off : gu_off + gu_n], gu_orig[gu_off : gu_off + gu_n]), "plain8 GU modified!"
            assert np.array_equal(dn_gpu[dn_off : dn_off + dn_n], dn_orig[dn_off : dn_off + dn_n]), "plain8 DN modified!"
            continue
        W = CODE_WORDS[cname]
        Wc = CODE_WC[cname]
        fb = CODE_FB[cname]
        gu_n = (D // 16) * ((2 * I_loc) // 16) * W
        dn_n = (I_loc // 16) * (D // 16) * W
        gu_ref = numpy_repack_gu_expert(gu_orig[gu_off : gu_off + gu_n], D, I_loc, W, Wc, fb)
        dn_ref = numpy_repack_dn_expert(dn_orig[dn_off : dn_off + dn_n], D, I_loc, W, Wc, fb)
        assert np.array_equal(gu_gpu[gu_off : gu_off + gu_n], gu_ref), f"GU repack mismatch on {cname}!"
        assert np.array_equal(dn_gpu[dn_off : dn_off + dn_n], dn_ref), f"DN repack mismatch on {cname}!"
    print("  PASS: All 15 packed codes + plain8 passthrough match NumPy reference 100% bit-for-bit!")
    del layer
    torch.cuda.empty_cache()

    # 2) Speed & peak VRAM check on full 384-expert DSv4.1 live mix layer
    mix_layer = allocate_layer_gpu(dev, D, I_loc, build_mix_codes(384, LIVE_DSV41_MIX, seed=17), seed=77)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    mem_before = torch.cuda.memory_allocated(dev)
    t0 = time.perf_counter()
    ops.fitq2_repack_moe_stage_major(mix_layer["gu_streams"], mix_layer["dn_streams"], mix_layer["expert_meta"], D, I_loc)
    torch.cuda.synchronize(dev)
    dt_ms = (time.perf_counter() - t0) * 1e3
    peak_extra_mib = (torch.cuda.max_memory_allocated(dev) - mem_before) / (1024.0 * 1024.0)
    proj_43l_s = dt_ms * 43.0 / 1000.0
    print(f"  384-expert DSv4.1 mix repack: {dt_ms:.2f} ms/layer (proj 43L = {proj_43l_s:.3f} s), peak extra VRAM = {peak_extra_mib:.2f} MiB")
    del mix_layer
    torch.cuda.empty_cache()
    return {"repack_ms_per_layer": round(dt_ms, 2), "proj_43l_s": round(proj_43l_s, 3), "peak_extra_mib": round(peak_extra_mib, 2)}


def verify_bit_exact_parity(ops, dev) -> dict[str, Any]:
    import torch

    print("\n[3/4] Verifying 0-ULP / 100% BIT-EXACT parity (torch.equal) vs input_major fast path")
    D, I_loc = 5120, 1152
    checked = 0

    def check_suite(
        name: str,
        expert_codes: list[str],
        top_k: int,
        ms: tuple[int, ...],
        ctas_list: tuple[int, ...],
        is_dsv41: bool,
        check_general_ref: bool = False,
    ):
        nonlocal checked
        Kl = len(expert_codes)
        layer_im = allocate_layer_gpu(dev, D, I_loc, expert_codes, seed=500 + len(name) + CODE_IDS[expert_codes[0]])
        layer_sm = clone_layer_repacked(ops, layer_im)
        ws_words = int(ops.fitq2_moe_workspace_size(max(ms), D, I_loc, top_k, Kl, 128))
        ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)

        for M in ms:
            x, ids, w, _ = make_inputs(dev, M, D, Kl, top_k, seed=2000 + M * 17 + len(name))
            out_gen = None
            if check_general_ref and M <= 24:
                out_gen = torch.empty_like(x)
                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
                run_moe_base(ops, x, ids, w, layer_im, out_gen, ws)
                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)

            active_ctas = ctas_list if M * top_k <= max(384, 3 * Kl) else (3,)
            for ctas in active_ctas:
                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)

                out_base = torch.empty_like(x)
                run_moe_base(ops, x, ids, w, layer_im, out_base, ws)

                variants: list[tuple[str, dict[str, Any], int, int]] = [
                    ("sm_15c", layer_sm, 1, 0),
                ]
                if is_dsv41:
                    variants.append(("im_5c", layer_im, 0, 1))
                    variants.append(("sm_5c", layer_sm, 1, 1))

                for vname, lyr, lay, cf in variants:
                    out_got = torch.empty_like(x)
                    run_moe_ex(ops, x, ids, w, lyr, out_got, ws, layout=lay, code_family=cf)
                    torch.cuda.synchronize(dev)
                    assert torch.isfinite(out_got).all(), f"Non-finite in {name} M={M} c={ctas} {vname}"
                    if not torch.equal(out_got, out_base):
                        diff = (out_got.float() - out_base.float()).abs()
                        n_diff = int((out_got != out_base).sum().item())
                        raise AssertionError(
                            f"BIT-EXACT FAIL {name} M={M} c={ctas} {vname}: "
                            f"{n_diff}/{out_got.numel()} elems differ, max_abs={diff.max().item():.3e}"
                        )
                    checked += 1

                if out_gen is not None and ctas == 3:
                    g = out_base.float().cpu().numpy().astype(np.float64).reshape(-1)
                    r = out_gen.float().cpu().numpy().astype(np.float64).reshape(-1)
                    rel = float(np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-30))
                    cos = float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-30))
                    assert rel < 3e-3 and cos > 0.99999, f"General ref fail {name} M={M}: rel={rel} cos={cos}"

        # CUDA graph capture + replay bit-exact check on M=6
        if 6 in ms and is_dsv41:
            ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 3)
            x, ids, w, _ = make_inputs(dev, 6, D, Kl, top_k, seed=9999)
            out_eager = torch.empty_like(x)
            run_moe_base(ops, x, ids, w, layer_im, out_eager, ws)
            out_graph = torch.empty_like(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_moe_ex(ops, x, ids, w, layer_sm, out_graph, ws, layout=1, code_family=1)
            g.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(out_eager, out_graph), f"CUDA graph mismatch on {name}"
            checked += 1

        print(f"  PASS {name:18s} (E={Kl:3d}, k={top_k}, ms={list(ms)}): 0-ULP 100% BIT-EXACT")
        del layer_im, layer_sm, ws
        torch.cuda.empty_cache()

    # 1) All 5 DSv4.1 codes individually (decode + prefill)
    for cname in DSV41_CODES:
        check_suite(cname, [cname] * 16, 6, (1, 6, 12, 24, 32, 64, 512), (3, 2), is_dsv41=True, check_general_ref=True)

    # 2) Full target DSv4.1 realistic mix (E=384, k=6) across decode & prefill up to M=2048!
    check_suite("target_dsv41_mix", build_mix_codes(384, LIVE_DSV41_MIX, seed=17), 6,
                (1, 6, 12, 24, 32, 512, 1024, 2048), (3, 2), is_dsv41=True)

    # 3) Draft DSv4.1 realistic mix (E=128, k=3) across decode & prefill!
    check_suite("draft_dsv41_mix", build_mix_codes(128, LIVE_DSV41_MIX, seed=29), 3,
                (1, 6, 12, 24, 32, 512), (3, 2), is_dsv41=True)

    # 4) Extra non-DSv4.1 codes (all remaining codes 0..15) for stage_major 15-code kernel
    for cname in EXTRA_CODES:
        check_suite(f"extra_{cname}", [cname] * 8, 6, (6, 24, 64), (3,), is_dsv41=False)

    print(f"  ALL {checked} BIT-EXACT PARITY CHECKS PASSED (0 differing elements / 0 ULP!).")
    return {"total_bit_exact_checks": checked, "failures": 0}


def bench_cold_ring_us(run_layer_fn, n_layers: int, dev, reps: int = 7, inner_loops: int = 4, idle_s: float = 0.04) -> float:
    """Measure per-layer latency using a multi-layer cold-weight CUDA graph ring (exceeds 40 MB L2)."""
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
        for _ in range(2):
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


def run_cold_benchmarks(ops, dev, reps: int, baseline_only: bool) -> dict[str, Any]:
    import torch

    D, I_loc = 5120, 1152
    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
    ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 1)

    report: dict[str, Any] = {}
    has_ex = (not baseline_only) and hasattr(ops, "fitq2_moe_fused_ex") and hasattr(ops, "fitq2_repack_moe_stage_major")

    print("\n[4/4] Cold-Weight Multi-Layer Ring GPU 0 Microbenchmark (40 MB L2 defeated by rotating layers)")

    # ---- A. Live DSv4.1 Target (E=384, k=6) + Draft (E=128, k=3) Decode Matrix (OCC=3 & OCC=2)
    def bench_mix_suite(tag: str, E_loc: int, top_k: int, n_layers: int, m_targets: list[tuple[int, int]]):
        print(f"\n  === {tag} (E={E_loc}, k={top_k}, ring={n_layers} layers) ===")
        codes = build_mix_codes(E_loc, LIVE_DSV41_MIX, seed=17 if E_loc == 384 else 29)
        layers_im = [allocate_layer_gpu(dev, D, I_loc, codes, seed=1000 + li * 37) for li in range(n_layers)]
        ws_words = int(ops.fitq2_moe_workspace_size(max(m for m, _ in m_targets), D, I_loc, top_k, E_loc, 128))
        ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)

        inputs_by_m = {}
        for M, target_u in m_targets:
            # Distinct routing per layer in ring so active weight footprint is n_layers * u_per_layer >> 40 MB L2
            per_l = []
            us_cnt = []
            hbm_list = []
            for li in range(n_layers):
                x, ids, w, ids_np = make_target_unique_inputs(dev, M, D, E_loc, top_k, target_u, seed=4000 + M * 97 + li * 13)
                out = torch.empty_like(x)
                uniq = np.unique(ids_np)
                us_cnt.append(int(uniq.size))
                hbm_list.append(int(layers_im[li]["per_e_bytes"][uniq].sum()))
                per_l.append((x, ids, w, out))
            inputs_by_m[M] = (per_l, statistics.mean(us_cnt), statistics.mean(hbm_list))

        suite_res: dict[str, Any] = {}
        # 1) Measure input_major variants BEFORE in-place repack
        im_modes: list[tuple[str, int, int, int]] = [
            ("im_15c_c3", 3, 0, 0),
            ("im_15c_c2", 2, 0, 0),
        ]
        if has_ex:
            im_modes.extend([
                ("im_5c_c3", 3, 0, 1),
                ("im_5c_c2", 2, 0, 1),
            ])
        for mname, ctas, lay, cf in im_modes:
            ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)
            for M, _ in m_targets:
                per_l, u_avg, hbm_avg = inputs_by_m[M]
                inner = 8 if M <= 6 else 4
                if lay == 0 and cf == 0:
                    us = bench_cold_ring_us(
                        lambda li, pl=per_l: run_moe_base(ops, pl[li][0], pl[li][1], pl[li][2], layers_im[li], pl[li][3], ws),
                        n_layers, dev, reps=reps, inner_loops=inner,
                    )
                else:
                    us = bench_cold_ring_us(
                        lambda li, pl=per_l, l=lay, c=cf: run_moe_ex(ops, pl[li][0], pl[li][1], pl[li][2], layers_im[li], pl[li][3], ws, l, c),
                        n_layers, dev, reps=reps, inner_loops=inner,
                    )
                gbs = hbm_avg / (us * 1e-6) / 1e9
                suite_res.setdefault(f"M{M}", {"u_avg": round(u_avg, 1), "hbm_mb": round(hbm_avg / 1e6, 2)})[mname] = {
                    "us": round(us, 2), "gb_s": round(gbs, 1)
                }

        # 2) Repack ring in-place to stage_major and measure stage_major variants
        if has_ex:
            for li in range(n_layers):
                ops.fitq2_repack_moe_stage_major(
                    layers_im[li]["gu_streams"], layers_im[li]["dn_streams"], layers_im[li]["expert_meta"], D, I_loc
                )
            torch.cuda.synchronize(dev)
            sm_modes = [
                ("sm_15c_c3", 3, 1, 0),
                ("sm_5c_c3",  3, 1, 1),
                ("sm_5c_c2",  2, 1, 1),
            ]
            for mname, ctas, lay, cf in sm_modes:
                ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)
                for M, _ in m_targets:
                    per_l, u_avg, hbm_avg = inputs_by_m[M]
                    inner = 8 if M <= 6 else 4
                    us = bench_cold_ring_us(
                        lambda li, pl=per_l, l=lay, c=cf: run_moe_ex(ops, pl[li][0], pl[li][1], pl[li][2], layers_im[li], pl[li][3], ws, l, c),
                        n_layers, dev, reps=reps, inner_loops=inner,
                    )
                    gbs = hbm_avg / (us * 1e-6) / 1e9
                    suite_res[f"M{M}"][mname] = {"us": round(us, 2), "gb_s": round(gbs, 1)}

        # Print summary table
        for M, _ in m_targets:
            row = suite_res[f"M{M}"]
            base_us = row["im_15c_c3"]["us"]
            print(f"    M={M:2d} (u_avg={row['u_avg']:4.1f}, HBM={row['hbm_mb']:6.2f} MB/layer):")
            for k, v in row.items():
                if not isinstance(v, dict):
                    continue
                delta = 100.0 * (base_us - v["us"]) / base_us
                print(f"      {k:12s}: {v['us']:7.2f} us/L  ({v['gb_s']:6.1f} GB/s)  delta vs im_15c_c3: {delta:+6.2f}%")

        del layers_im, ws, inputs_by_m
        torch.cuda.empty_cache()
        report[tag] = suite_res

    bench_mix_suite("target_dsv41_mix", 384, 6, 4, [(6, 22), (24, 80)])
    bench_mix_suite("draft_dsv41_mix", 128, 3, 6, [(6, 15), (24, 48)])

    # ---- B. Per-Code Breakdown (fq1p5, fq1p75, fq2, fq2p5, fq3) at Target M=6 (u~22) & M=24 (u~80)
    print("\n  === Per-Code Cold-Weight Breakdown (E=384, k=6, OCC=3, ring=4 layers) ===")
    ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 3)
    per_code_res: dict[str, Any] = {}
    ws_words = int(ops.fitq2_moe_workspace_size(24, D, I_loc, 6, 384, 128))
    ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)

    for cname in DSV41_CODES:
        n_layers = 4
        layers = [allocate_layer_gpu(dev, D, I_loc, [cname] * 384, seed=7000 + CODE_IDS[cname] * 100 + li) for li in range(n_layers)]
        c_res: dict[str, Any] = {}
        inputs = {}
        for M, target_u in ((6, 22), (24, 80)):
            per_l = []
            hbm_l = []
            for li in range(n_layers):
                x, ids, w, ids_np = make_target_unique_inputs(dev, M, D, 384, 6, target_u, seed=8000 + M * 53 + li * 11)
                out = torch.empty_like(x)
                uniq = np.unique(ids_np)
                hbm_l.append(int(layers[li]["per_e_bytes"][uniq].sum()))
                per_l.append((x, ids, w, out))
            inputs[M] = (per_l, statistics.mean(hbm_l))

        # input_major 15c & 5c
        for M in (6, 24):
            per_l, hbm_avg = inputs[M]
            inner = 8 if M == 6 else 4
            us_im15 = bench_cold_ring_us(
                lambda li, pl=per_l: run_moe_base(ops, pl[li][0], pl[li][1], pl[li][2], layers[li], pl[li][3], ws),
                n_layers, dev, reps=reps, inner_loops=inner,
            )
            c_res[f"M{M}"] = {
                "hbm_mb": round(hbm_avg / 1e6, 2),
                "im_15c": {"us": round(us_im15, 2), "gb_s": round(hbm_avg / (us_im15 * 1e-6) / 1e9, 1)},
            }
            if has_ex:
                us_im5 = bench_cold_ring_us(
                    lambda li, pl=per_l: run_moe_ex(ops, pl[li][0], pl[li][1], pl[li][2], layers[li], pl[li][3], ws, 0, 1),
                    n_layers, dev, reps=reps, inner_loops=inner,
                )
                c_res[f"M{M}"]["im_5c"] = {"us": round(us_im5, 2), "gb_s": round(hbm_avg / (us_im5 * 1e-6) / 1e9, 1)}

        # stage_major 5c
        if has_ex:
            for li in range(n_layers):
                ops.fitq2_repack_moe_stage_major(layers[li]["gu_streams"], layers[li]["dn_streams"], layers[li]["expert_meta"], D, I_loc)
            torch.cuda.synchronize(dev)
            for M in (6, 24):
                per_l, hbm_avg = inputs[M]
                inner = 8 if M == 6 else 4
                us_sm5 = bench_cold_ring_us(
                    lambda li, pl=per_l: run_moe_ex(ops, pl[li][0], pl[li][1], pl[li][2], layers[li], pl[li][3], ws, 1, 1),
                    n_layers, dev, reps=reps, inner_loops=inner,
                )
                c_res[f"M{M}"]["sm_5c"] = {"us": round(us_sm5, 2), "gb_s": round(hbm_avg / (us_sm5 * 1e-6) / 1e9, 1)}

        for M in (6, 24):
            r = c_res[f"M{M}"]
            line = f"    {cname:7s} M={M:2d}: im_15c={r['im_15c']['us']:6.1f}us ({r['im_15c']['gb_s']:6.1f} GB/s)"
            if "im_5c" in r:
                d5 = 100.0 * (r["im_15c"]["us"] - r["im_5c"]["us"]) / r["im_15c"]["us"]
                line += f" | im_5c={r['im_5c']['us']:6.1f}us ({d5:+5.1f}%)"
            if "sm_5c" in r:
                ds = 100.0 * (r["im_15c"]["us"] - r["sm_5c"]["us"]) / r["im_15c"]["us"]
                line += f" | sm_5c={r['sm_5c']['us']:6.1f}us ({r['sm_5c']['gb_s']:6.1f} GB/s, {ds:+5.1f}%)"
            print(line)

        per_code_res[cname] = c_res
        del layers, inputs
        torch.cuda.empty_cache()

    del ws
    torch.cuda.empty_cache()
    report["per_code"] = per_code_res

    # ---- C. Prefill M=512, 1024, 2048 (DSv4.1 live mix, E=384, k=6): TR=32 input_major vs TR=64 input_major vs TR=32 stage_major
    print("\n  === Prefill Cold-Weight Benchmark (DSv4.1 mix, E=384, k=6, ring=2 layers) ===")
    n_pre_layers = 2
    pre_codes = build_mix_codes(384, LIVE_DSV41_MIX, seed=17)
    pre_layers = [allocate_layer_gpu(dev, D, I_loc, pre_codes, seed=9000 + li * 41) for li in range(n_pre_layers)]
    ws_pre = torch.empty((int(ops.fitq2_moe_workspace_size(2048, D, I_loc, 6, 384, 128)),), dtype=torch.int32, device=dev)
    pre_inputs = {}
    for M in (512, 1024, 2048):
        per_l = []
        for li in range(n_pre_layers):
            x, ids, w, _ = make_inputs(dev, M, D, 384, 6, seed=9500 + M + li * 7, skew_alpha=0.5)
            per_l.append((x, ids, w, torch.empty_like(x)))
        pre_inputs[M] = per_l

    pre_res: dict[str, Any] = {}
    for M in (512, 1024, 2048):
        per_l = pre_inputs[M]
        us_tr32_im = bench_cold_ring_us(
            lambda li, pl=per_l: run_moe_base(ops, pl[li][0], pl[li][1], pl[li][2], pre_layers[li], pl[li][3], ws_pre),
            n_pre_layers, dev, reps=max(3, reps - 2), inner_loops=2,
        )
        entry: dict[str, Any] = {"tr32_im_15c_us": round(us_tr32_im, 1)}
        if hasattr(ops, "fitq2_moe_prefill_a8"):
            us_tr64_im = bench_cold_ring_us(
                lambda li, pl=per_l: run_moe_prefill_tr64(ops, pl[li][0], pl[li][1], pl[li][2], pre_layers[li], pl[li][3], ws_pre),
                n_pre_layers, dev, reps=max(3, reps - 2), inner_loops=2,
            )
            entry["tr64_im_15c_us"] = round(us_tr64_im, 1)
        pre_res[f"M{M}"] = entry

    if has_ex:
        for li in range(n_pre_layers):
            ops.fitq2_repack_moe_stage_major(pre_layers[li]["gu_streams"], pre_layers[li]["dn_streams"], pre_layers[li]["expert_meta"], D, I_loc)
        torch.cuda.synchronize(dev)
        for M in (512, 1024, 2048):
            per_l = pre_inputs[M]
            us_tr32_sm5 = bench_cold_ring_us(
                lambda li, pl=per_l: run_moe_ex(ops, pl[li][0], pl[li][1], pl[li][2], pre_layers[li], pl[li][3], ws_pre, 1, 1),
                n_pre_layers, dev, reps=max(3, reps - 2), inner_loops=2,
            )
            us_tr32_sm15 = bench_cold_ring_us(
                lambda li, pl=per_l: run_moe_ex(ops, pl[li][0], pl[li][1], pl[li][2], pre_layers[li], pl[li][3], ws_pre, 1, 0),
                n_pre_layers, dev, reps=max(3, reps - 2), inner_loops=2,
            )
            pre_res[f"M{M}"]["tr32_sm_5c_us"] = round(us_tr32_sm5, 1)
            pre_res[f"M{M}"]["tr32_sm_15c_us"] = round(us_tr32_sm15, 1)

    for M in (512, 1024, 2048):
        e = pre_res[f"M{M}"]
        s = f"    M={M:4d}: tr32_im_15c={e['tr32_im_15c_us']:7.1f}us"
        if "tr64_im_15c_us" in e:
            s += f" | tr64_im_15c={e['tr64_im_15c_us']:7.1f}us"
        if "tr32_sm_5c_us" in e:
            d_base = 100.0 * (e["tr32_im_15c_us"] - e["tr32_sm_5c_us"]) / e["tr32_im_15c_us"]
            s += f" | tr32_sm_5c={e['tr32_sm_5c_us']:7.1f}us ({d_base:+5.1f}% vs tr32_im)"
            s += f" | tr32_sm_15c={e['tr32_sm_15c_us']:7.1f}us"
        print(s)

    del pre_layers, pre_inputs, ws_pre
    torch.cuda.empty_cache()
    report["prefill"] = pre_res

    # ---- D. Projected 40L target + 3L draft MoE ms/step summary
    tgt = report["target_dsv41_mix"]
    dft = report["draft_dsv41_mix"]
    proj: dict[str, Any] = {}
    print("\n  === Projected 40L Target + 3L Draft MoE Step Time (ms/step) ===")
    for M_key in ("M6", "M24"):
        proj[M_key] = {}
        base_ms = (40.0 * tgt[M_key]["im_15c_c3"]["us"] + 3.0 * dft[M_key]["im_15c_c3"]["us"]) / 1000.0
        for variant in tgt[M_key]:
            if not isinstance(tgt[M_key][variant], dict):
                continue
            ms = (40.0 * tgt[M_key][variant]["us"] + 3.0 * dft[M_key][variant]["us"]) / 1000.0
            saved = base_ms - ms
            pct = 100.0 * saved / base_ms
            proj[M_key][variant] = {"ms": round(ms, 3), "saved_ms": round(saved, 3), "pct": round(pct, 2)}
            print(f"    {M_key} {variant:12s}: {ms:6.3f} ms/step (40L={40*tgt[M_key][variant]['us']/1000:.3f} + 3L={3*dft[M_key][variant]['us']/1000:.3f})  saved={saved:+.3f} ms ({pct:+.2f}%)")
    report["projected_step_ms"] = proj
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave D SM80 stage_major & 5-code L1-Icache parity + cold microbench")
    ap.add_argument("--so", type=Path, default=None, help="Path to _fitq2_C*.so")
    ap.add_argument("--cpu-only", action="store_true", help="CPU-only self-check (no GPU)")
    ap.add_argument("--skip-bench", action="store_true", help="Run parity & occupancy only")
    ap.add_argument("--baseline-only", action="store_true", help="Benchmark baseline sprint1 .so (no Wave D ops)")
    ap.add_argument("--reps", type=int, default=7, help="Timed repetitions per point")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    if args.cpu_only:
        D, I = 5120, 1152
        for cname in DSV41_CODES:
            W = CODE_WORDS[cname]
            Wc = CODE_WC[cname]
            fb = CODE_FB[cname]
            rng = np.random.default_rng(CODE_IDS[cname])
            gu = rng.integers(-2**31, 2**31 - 1, size=(D // 16) * (2 * I // 16) * W, dtype=np.int32)
            dn = rng.integers(-2**31, 2**31 - 1, size=(I // 16) * (D // 16) * W, dtype=np.int32)
            gu_r = numpy_repack_gu_expert(gu, D, I, W, Wc, fb)
            dn_r = numpy_repack_dn_expert(dn, D, I, W, Wc, fb)
            assert gu_r.size == gu.size and dn_r.size == dn.size
        print("CPU_SELF_CHECK: PASS")
        return 0

    if not args.so or not args.so.is_file():
        print("ERROR: pass --so /path/to/_fitq2_C.so", file=sys.stderr)
        return 2

    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required", file=sys.stderr)
        return 2

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    ops = load_ops(args.so)
    print(f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)")
    print(f"Extension: {args.so.resolve()}")

    saved_ctas = int(ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, -1))
    saved_gen = int(ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, -1))
    saved_hf = int(ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, -1))
    try:
        report: dict[str, Any] = {
            "device": {"name": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count},
            "so": str(args.so.resolve()),
        }
        if not args.baseline_only:
            report["occupancy"] = verify_occupancy(ops)
            report["repack"] = verify_repack_exact(ops, dev)
            report["parity"] = verify_bit_exact_parity(ops, dev)
        if not args.skip_bench:
            report["bench"] = run_cold_benchmarks(ops, dev, reps=args.reps, baseline_only=args.baseline_only)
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
