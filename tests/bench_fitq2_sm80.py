#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 SM80 (A100) MoE kernel microbenchmark, stage profiler, tuning sweep, and A/B comparator.

Microbenchmarks torch.ops._fitq2_C.fitq2_moe_fused (fast path vs general path, plus optional
side-by-side comparison against FITQ 1.0 _fitq_C_best.so `t3` via --baseline-so) across:
  - DeepSeek-V4.1 shapes (D=5120, I_loc=1152, top_k=6, E_loc=384) at M = 1, 6, 12, 24, 64
    for fq2, fq2p5, fq3, fq4, and a realistic 3-code mix (50% fq1p5 + 30% fq2p5 + 20% fq3p5).
  - Hy4.1-Flash shapes (D=1536, I_loc=768, top_k=16, E_loc=512) at M = 1, 6, 16, 24, 64
    for fq4, fq4p5, and a 3-code fq4/fq4p5/fq5 mix.

Optional profiling & analysis modes:
  --stages                 Per-stage CUDA Graph breakdown (prep, gemm_gu, quant, gemm_dn, combine)
                           via kKnobDup = 1..5 (`t(dup=k) - t(dup=0)`) at M = 1, 6, 24 on DSV4.1.
  --tune-sweep             Tuning sweep over decode_ctas in {2,3} x split_max_gu in {2,4} x
                           split_max_dn in {1,2} on DSV4.1 (fq2, fq3, mix) & Hy4.1 (fq4p5, mix)
                           at M = 1, 6, 24. Always restores knobs afterward.
  --compare <prior.json>   Prints a Before vs After comparison table against a prior bench_sm80.json
                           (us, GB/s, % peak, speedup vs prior FITQ2, speedup vs FITQ1 t3).
  --skip-main              Skip the full main matrix (useful for fast --stages or --tune-sweep only runs).

Usage:
  python3 tests/bench_fitq2_sm80.py --so /out/_fitq2_C.so
  python3 tests/bench_fitq2_sm80.py --so /out/_fitq2_C.so --baseline-so /fitq/_fitq_C_best.so --json /results/bench.json
  python3 tests/bench_fitq2_sm80.py --so /out/_fitq2_C.so --compare /results/bench_baseline.json --stages --tune-sweep
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Frozen ABI constants (identical to tests/test_fitq2_conformance.py & csrc_v2/fitq2_common.h)
ALL_15_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
CODE_IDS: dict[str, int] = {c: i for i, c in enumerate(ALL_15_CODES)}
CODE_WORDS: tuple[int, ...] = (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48)
CODE_BPW: dict[str, float] = {
    "fq0p5": 0.5, "fq0p75": 0.75, "fq1": 1.0, "fq1p25": 1.25, "fq1p5": 1.5,
    "fq1p75": 1.75, "fq2": 2.0, "fq2p5": 2.5, "fq3": 3.0, "fq3p5": 3.5,
    "fq4": 4.0, "fq4p5": 4.5, "fq5": 5.0, "fq5p5": 5.5, "fq6": 6.0,
}

# Frozen debug knob indices
KNOB_FORCE_GENERAL = 0
KNOB_LAST_PATH = 1
KNOB_DECODE_CTAS = 2
KNOB_SPLIT_MAX_GU = 3
KNOB_SPLIT_MAX_DN = 4
KNOB_STAGES = 5
KNOB_DUP = 6

STAGE_NAMES: tuple[str, ...] = ("prep", "gemm_gu", "quant", "gemm_dn", "combine")
STAGE_CONFIGS_DSV41: tuple[str, ...] = ("fq2", "fq3", "fq4", "mix_50fq1p5_30fq2p5_20fq3p5")
STAGE_MS: tuple[int, ...] = (1, 6, 24)

TUNE_SWEEP_MS: tuple[int, ...] = (1, 6, 24)
TUNE_SWEEP_CONFIGS: dict[str, tuple[str, ...]] = {
    "DeepSeek-V4.1": ("fq2", "fq3", "mix_50fq1p5_30fq2p5_20fq3p5"),
    "Hy4.1-Flash": ("fq4p5", "mix_fq4_fq4p5_fq5"),
    "Hy4.1-Flash-PP2": ("fq4p5", "fq5p5", "mix_fq4_fq4p5_fq5p5", "mix_fq4_fq4p5_fq5p5_fq6"),
}
TUNE_CTAS_GRID: tuple[int, ...] = (2, 3)
TUNE_SPLIT_GU_GRID: tuple[int, ...] = (2, 4)
TUNE_SPLIT_DN_GRID: tuple[int, ...] = (1, 2)

# ubuntuserver.local A100 tuned HBM2e copy peak (a100-cl42-55, NDIV=79 = 2,133 MHz)
A100_TUNED_PEAK_GBS = 2367.0
SWIGLU_LIMIT = 10.0


@dataclass(frozen=True)
class ModelSuite:
    name: str
    D: int
    I_loc: int
    top_k: int
    E_loc: int
    ms: tuple[int, ...]
    configs: tuple[tuple[str, tuple[tuple[str, float], ...]], ...]
    rot: tuple[int, int, int, int] = (128, 128, 128, 128)
    a8_block_size: int = 128


SUITES: dict[str, ModelSuite] = {
    "dsv41": ModelSuite(
        name="DeepSeek-V4.1",
        D=5120,
        I_loc=1152,
        top_k=6,
        E_loc=384,
        ms=(1, 6, 12, 24, 64),
        configs=(
            ("fq2", (("fq2", 1.0),)),
            ("fq2p5", (("fq2p5", 1.0),)),
            ("fq3", (("fq3", 1.0),)),
            ("fq4", (("fq4", 1.0),)),
            ("mix_50fq1p5_30fq2p5_20fq3p5", (("fq1p5", 0.50), ("fq2p5", 0.30), ("fq3p5", 0.20))),
        ),
    ),
    "hy41": ModelSuite(
        name="Hy4.1-Flash",
        D=1536,
        I_loc=768,
        top_k=16,
        E_loc=512,
        ms=(1, 6, 16, 24, 64),
        configs=(
            ("fq4", (("fq4", 1.0),)),
            ("fq4p5", (("fq4p5", 1.0),)),
            ("mix_fq4_fq4p5_fq5", (("fq4", 1.0 / 3.0), ("fq4p5", 1.0 / 3.0), ("fq5", 1.0 / 3.0))),
        ),
    ),
    "hy41_pp2": ModelSuite(
        name="Hy4.1-Flash-PP2",
        D=1536,
        I_loc=1536,
        top_k=16,
        E_loc=512,
        ms=(8, 16, 32, 64),
        configs=(
            ("fq4", (("fq4", 1.0),)),
            ("fq4p5", (("fq4p5", 1.0),)),
            ("fq5p5", (("fq5p5", 1.0),)),
            ("mix_fq4_fq4p5_fq5p5", (("fq4", 0.35), ("fq4p5", 0.35), ("fq5p5", 0.30))),
            ("mix_fq4_fq4p5_fq5p5_fq6", (("fq4", 0.30), ("fq4p5", 0.30), ("fq5p5", 0.25), ("fq6", 0.15))),
        ),
    ),
}


def _moe_supports_max_w(ops2) -> bool:
    fn = getattr(ops2, "fitq2_moe_fused", None)
    if fn is None:
        return False
    for obj in (fn, getattr(fn, "default", None)):
        schema = getattr(obj, "_schema", None)
        if schema is not None:
            args = getattr(schema, "arguments", None)
            if args is not None:
                return any(getattr(a, "name", "") == "max_w" for a in args) or len(args) >= 23
    return False


def _layer_max_w(expert_codes: list[str]) -> int:
    return max((CODE_WORDS[CODE_IDS[c]] for c in expert_codes), default=48)


def load_ops(so_path: Path, namespace: str, probe_op: str):
    """Load a PyTorch C++/CUDA extension .so into torch.ops.<namespace>."""
    import torch

    resolved = str(so_path.resolve())
    if not Path(resolved).is_file():
        raise FileNotFoundError(f"Shared library not found: {resolved}")
    if hasattr(torch.ops, namespace) and hasattr(getattr(torch.ops, namespace), probe_op):
        return getattr(torch.ops, namespace)
    try:
        torch.ops.load_library(resolved)
    except Exception:
        pass
    if not (hasattr(torch.ops, namespace) and hasattr(getattr(torch.ops, namespace), probe_op)):
        spec = importlib.util.spec_from_file_location(namespace, resolved)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {resolved} as {namespace}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    if not (hasattr(torch.ops, namespace) and hasattr(getattr(torch.ops, namespace), probe_op)):
        raise RuntimeError(f"{resolved} did not register torch.ops.{namespace}.{probe_op}")
    return getattr(torch.ops, namespace)


def build_expert_codes(E_loc: int, mix: tuple[tuple[str, float], ...], seed: int = 17) -> list[str]:
    """Build deterministic shuffled expert code assignment matching requested ratios."""
    if len(mix) == 1:
        return [mix[0][0]] * E_loc
    counts = [int(round(E_loc * frac)) for _, frac in mix[:-1]]
    counts.append(E_loc - sum(counts))
    codes: list[str] = []
    for (cname, _), cnt in zip(mix, counts):
        codes.extend([cname] * cnt)
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)
    return codes


def allocate_fitq2_layer_gpu(
    dev,
    D: int,
    I_loc: int,
    expert_codes: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Allocate realistic synthetic FITQ 2.0 MoE weights directly on GPU (fast, minimal VRAM)."""
    import torch

    Kl = len(expert_codes)
    gu_tiles_per_e = (D // 16) * ((2 * I_loc) // 16)
    dn_tiles_per_e = (I_loc // 16) * (D // 16)

    meta = np.zeros((Kl, 6), dtype=np.int64)
    per_e_bytes = np.zeros(Kl, dtype=np.int64)
    gu_word_off = 0
    dn_word_off = 0
    gu_srow_off = 0
    dn_srow_off = 0

    for e, cname in enumerate(expert_codes):
        cid = CODE_IDS[cname]
        W = CODE_WORDS[cid]
        gu_words = gu_tiles_per_e * W
        dn_words = dn_tiles_per_e * W
        meta[e] = [cid, cid, gu_word_off, dn_word_off, gu_srow_off, dn_srow_off]
        gu_word_off += gu_words
        dn_word_off += dn_words
        gu_srow_off += 2 * I_loc
        dn_srow_off += D
        # Exact HBM bytes read when expert e is active: streams + FP32 s_row + sign bitmasks
        signs_bytes = (((2 * I_loc + 31) // 32) + ((D + 31) // 32) + ((I_loc + 31) // 32)) * 4
        per_e_bytes[e] = (gu_words + dn_words) * 4 + (2 * I_loc + D) * 4 + signs_bytes

    gen = torch.Generator(device=dev).manual_seed(seed)
    gu_streams = torch.randint(-2**31, 2**31 - 1, (gu_word_off,), dtype=torch.int32, device=dev, generator=gen)
    dn_streams = torch.randint(-2**31, 2**31 - 1, (dn_word_off,), dtype=torch.int32, device=dev, generator=gen)
    # Realistic positive FP32 scales ~ 2/sqrt(K)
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
        "total_weight_mib": (gu_word_off + dn_word_off) * 4 / (2**20),
    }


def allocate_fitq1_t3_layer_gpu(dev, D: int, I_loc: int, E_loc: int, seed: int = 99) -> dict[str, Any]:
    """Allocate a synthetic FITQ 1.0 `t3` layer for _fitq_C_best.so baseline comparison."""
    import torch

    W = 24  # t3 = 24 uint32 words per 16x16 tile
    gu_words_e = (2 * I_loc // 16) * (D // 16) * W
    dn_words_e = (D // 16) * (I_loc // 16) * W
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Contiguous pools sliced per expert to guarantee 16B alignment (all counts are multiples of 4 words)
    gu_streams = torch.randint(-2**31, 2**31 - 1, (E_loc, gu_words_e), dtype=torch.int32, device=dev, generator=gen)
    dn_streams = torch.randint(-2**31, 2**31 - 1, (E_loc, dn_words_e), dtype=torch.int32, device=dev, generator=gen)
    gu_srow = (torch.rand((E_loc, 2 * I_loc), dtype=torch.float16, device=dev, generator=gen) + 0.5)
    dn_srow = (torch.rand((E_loc, D), dtype=torch.float16, device=dev, generator=gen) + 0.5)
    gu_os = torch.randint(-2**31, 2**31 - 1, (E_loc, (2 * I_loc + 31) // 32), dtype=torch.int32, device=dev, generator=gen)
    dn_os = torch.randint(-2**31, 2**31 - 1, (E_loc, (D + 31) // 32), dtype=torch.int32, device=dev, generator=gen)
    gu_sign = torch.randint(-2**31, 2**31 - 1, ((D + 31) // 32,), dtype=torch.int32, device=dev, generator=gen)
    dn_is = torch.randint(-2**31, 2**31 - 1, (E_loc, (I_loc + 31) // 32), dtype=torch.int32, device=dev, generator=gen)

    ptrs = np.zeros((E_loc, 2, 4), dtype=np.int64)
    meta = np.zeros((E_loc, 2, 6), dtype=np.int64)
    units = np.zeros((E_loc, 2), dtype=np.float32)

    gu_st_base = gu_streams.data_ptr()
    dn_st_base = dn_streams.data_ptr()
    gu_sr_base = gu_srow.data_ptr()
    dn_sr_base = dn_srow.data_ptr()
    gu_os_base = gu_os.data_ptr()
    dn_os_base = dn_os.data_ptr()
    gu_si_ptr = gu_sign.data_ptr()
    dn_is_base = dn_is.data_ptr()

    gu_os_stride = ((2 * I_loc + 31) // 32) * 4
    dn_os_stride = ((D + 31) // 32) * 4
    dn_is_stride = ((I_loc + 31) // 32) * 4

    for e in range(E_loc):
        # FITQ 1.0 t3: code_id=2, c256=32347, rot=(1024, 128, 128, 128) matching shipped DSV4.1 t3
        ptrs[e, 0] = [gu_st_base + e * gu_words_e * 4, gu_sr_base + e * (2 * I_loc) * 2, gu_si_ptr, gu_os_base + e * gu_os_stride]
        ptrs[e, 1] = [dn_st_base + e * dn_words_e * 4, dn_sr_base + e * D * 2, dn_is_base + e * dn_is_stride, dn_os_base + e * dn_os_stride]
        meta[e, 0] = [2, D, 2 * I_loc, 1024, 128, 32347]
        meta[e, 1] = [2, I_loc, D, 128, 128, 32347]
        units[e, 0] = 0.0209 / np.sqrt(D)
        units[e, 1] = 0.0209 / np.sqrt(I_loc)

    bytes_per_e = (gu_words_e + dn_words_e) * 4 + (2 * I_loc + D) * 2 + gu_os_stride + dn_os_stride + dn_is_stride
    return {
        "keep": [gu_streams, dn_streams, gu_srow, dn_srow, gu_os, dn_os, gu_sign, dn_is],
        "ptrs": torch.from_numpy(ptrs).to(dev),
        "meta": torch.from_numpy(meta).to(dev),
        "units": torch.from_numpy(units).to(dev),
        "expert_map": torch.arange(E_loc, dtype=torch.int32, device=dev),
        "shared_gu_sign": gu_sign,
        "gu_rot_in": 1024,
        "bytes_per_e": bytes_per_e,
    }


def make_routing(M: int, E_loc: int, top_k: int, routing: str, dev, seed: int):
    """Create deterministic (topk_ids, topk_w) on GPU under uniform or Zipf routing."""
    import torch

    rng = np.random.default_rng(seed)
    if routing == "zipf":
        ranks = np.arange(1, E_loc + 1, dtype=np.float64)
        probs = 1.0 / np.power(ranks, 0.85)
        probs /= probs.sum()
        ids_np = np.stack([rng.choice(E_loc, size=top_k, replace=False, p=probs) for _ in range(M)]).astype(np.int32)
    else:
        ids_np = np.stack([rng.choice(E_loc, size=top_k, replace=False) for _ in range(M)]).astype(np.int32)
    w_np = rng.dirichlet(np.ones(top_k), size=M).astype(np.float32)
    return torch.from_numpy(ids_np).to(dev), torch.from_numpy(w_np).to(dev), ids_np


def make_suite_inputs(suite: ModelSuite, ms: tuple[int, ...], routing: str, dev) -> dict[int, tuple[Any, Any, Any, np.ndarray]]:
    """Pre-generate deterministic inputs per M for apples-to-apples comparisons."""
    import torch

    out: dict[int, tuple[Any, Any, Any, np.ndarray]] = {}
    for M in ms:
        gen_x = torch.Generator(device=dev).manual_seed(1000 + suite.D + M)
        x = (torch.randn(M, suite.D, device=dev, generator=gen_x) * 0.5).to(torch.bfloat16)
        ids, w, ids_np = make_routing(M, suite.E_loc, suite.top_k, routing, dev, seed=2000 + suite.D + M)
        out[M] = (x, ids, w, ids_np)
    return out


def measure_empty_graph_us(dev, iters: int = 200, reps: int = 7) -> float:
    """Measure baseline CUDA graph replay dispatch floor (empty graph)."""
    import torch

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        pass
    torch.cuda.current_stream(dev).wait_stream(s)
    with torch.cuda.graph(g):
        pass
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize(dev)

    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(iters):
            g.replay()
        torch.cuda.synchronize(dev)
        samples.append((time.perf_counter() - t0) * 1e6 / iters)
    return float(statistics.median(samples))


def benchmark_callable(
    fn,
    dev,
    iters: int,
    reps: int,
    idle_s: float,
    measure_eager: bool = True,
) -> dict[str, float]:
    """Capture fn in a CUDA graph and measure median GPU-side graph us, wall us, and eager us."""
    import torch

    # Warmup on side stream before CUDA graph capture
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

    graph_gpu_samples: list[float] = []
    graph_wall_samples: list[float] = []
    for _ in range(reps):
        if idle_s > 0.0:
            time.sleep(idle_s)
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize(dev)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        for _ in range(iters):
            graph.replay()
        e1.record()
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        graph_gpu_samples.append(e0.elapsed_time(e1) * 1e3 / iters)  # ms -> us
        graph_wall_samples.append((t1 - t0) * 1e6 / iters)

    res: dict[str, float] = {
        "graph_us_med": float(statistics.median(graph_gpu_samples)),
        "graph_us_min": float(min(graph_gpu_samples)),
        "graph_us_max": float(max(graph_gpu_samples)),
        "graph_wall_us_med": float(statistics.median(graph_wall_samples)),
        "graph_host_overhead_us": float(max(0.0, statistics.median(graph_wall_samples) - statistics.median(graph_gpu_samples))),
    }

    if measure_eager:
        eager_iters = max(10, min(iters, 40))
        eager_reps = min(reps, 5)
        eager_gpu_samples: list[float] = []
        for _ in range(eager_reps):
            if idle_s > 0.0:
                time.sleep(idle_s * 0.5)
            for _ in range(3):
                fn()
            torch.cuda.synchronize(dev)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(eager_iters):
                fn()
            e1.record()
            torch.cuda.synchronize(dev)
            eager_gpu_samples.append(e0.elapsed_time(e1) * 1e3 / eager_iters)
        eager_med = float(statistics.median(eager_gpu_samples))
        res["eager_us_med"] = eager_med
        res["graph_launch_saved_us"] = float(eager_med - res["graph_us_med"])

    return res


def _read_knobs(ops2) -> dict[int, int]:
    """Read current knob values via non-mutating value=-1 queries (skips unsupported indices)."""
    saved: dict[int, int] = {}
    for k in (KNOB_FORCE_GENERAL, KNOB_DECODE_CTAS, KNOB_SPLIT_MAX_GU, KNOB_SPLIT_MAX_DN, KNOB_STAGES, KNOB_DUP):
        try:
            saved[k] = int(ops2.fitq2_moe_debug_knob(k, -1))
        except Exception:
            pass
    return saved


def _restore_knobs(ops2, saved: dict[int, int]) -> None:
    for k, v in saved.items():
        try:
            ops2.fitq2_moe_debug_knob(k, v)
        except Exception:
            pass


def _extract_t3_by_m(suite_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Backward-compatible extractor for baseline_fitq1_t3 (accepts flat {M: row} or {'by_M': {M: row}})."""
    raw = suite_dict.get("baseline_fitq1_t3")
    if not isinstance(raw, dict):
        return {}
    if "by_M" in raw and isinstance(raw["by_M"], dict):
        return raw["by_M"]
    return {k: v for k, v in raw.items() if isinstance(v, dict)}


def _t3_graph_us(row: dict[str, Any]) -> float | None:
    for key in ("graph_us", "graph_us_med", "fast_graph_us"):
        val = row.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    return None


def _geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


# --------------------------------------------------------------------------- Stage breakdown (--stages)
def run_stages_profile(
    ops2,
    dev,
    routing: str,
    reps: int,
    idle_s: float,
) -> dict[str, Any]:
    """Profile exact per-stage CUDA Graph us via kKnobDup = 1..5 (`t(dup=k) - t(dup=0)`)."""
    import torch

    print("\n=== Per-Stage CUDA Graph Breakdown (kKnobDup = 1..5: prep, gemm_gu, quant, gemm_dn, combine) ===")
    saved = _read_knobs(ops2)
    try:
        ops2.fitq2_moe_debug_knob(KNOB_DUP, 0)
    except Exception as exc:
        msg = f"kKnobDup (knob {KNOB_DUP}) not supported by this _fitq2_C.so: {exc}"
        print(f"  WARNING: {msg}; skipping --stages breakdown.")
        return {"supported": False, "error": msg}

    suite = SUITES["dsv41"]
    cfg_map = dict(suite.configs)
    max_M = max(STAGE_MS)
    ws_words = int(ops2.fitq2_moe_workspace_size(max_M, suite.D, suite.I_loc, suite.top_k, suite.E_loc, suite.a8_block_size))
    ws2 = torch.empty((ws_words,), dtype=torch.int32, device=dev)
    inputs_by_M = make_suite_inputs(suite, STAGE_MS, routing, dev)
    gri, gro, dri, dro = suite.rot

    out_data: dict[str, Any] = {
        "supported": True,
        "suite": suite.name,
        "ms": list(STAGE_MS),
        "stages": list(STAGE_NAMES),
        "configs": {},
    }

    print(
        f"  {'config':28s} | {'M':>3s} | {'uE':>3s} | "
        + " | ".join(f"{s:>7s}" for s in STAGE_NAMES)
        + f" | {'sum_us':>7s} | {'base_us':>7s} | {'rem_us':>6s}"
    )
    print(
        f"  {'-'*28}-+-{'-'*3}-+-{'-'*3}-+-"
        + "-+-".join("-" * 7 for _ in STAGE_NAMES)
        + f"-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}"
    )

    dup_noop_warned = False
    try:
        ops2.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
        if KNOB_STAGES in saved:
            ops2.fitq2_moe_debug_knob(KNOB_STAGES, 0)
        for cfg_name in STAGE_CONFIGS_DSV41:
            mix = cfg_map[cfg_name]
            expert_codes = build_expert_codes(suite.E_loc, mix, seed=300 + suite.D)
            layer = allocate_fitq2_layer_gpu(dev, suite.D, suite.I_loc, expert_codes, seed=400 + suite.D)
            eff_max_w = _layer_max_w(expert_codes)
            supports_mw = _moe_supports_max_w(ops2)
            cfg_out: dict[str, Any] = {}

            for M in STAGE_MS:
                x, ids, w, ids_np = inputs_by_M[M]
                out = torch.empty_like(x)
                uniq = int(np.unique(ids_np).size)
                iters = 80 if M <= 24 else 40
                st_reps = max(3, min(reps, 5))

                def fn_f2():
                    base_args = (
                        x, ids, w,
                        layer["gu_streams"], layer["dn_streams"],
                        layer["gu_srow"], layer["dn_srow"],
                        layer["gu_out_signs"], layer["dn_out_signs"],
                        layer["gu_sign_in"], layer["dn_sign_in"],
                        layer["expert_meta"], layer["expert_map"],
                        gri, gro, dri, dro, suite.a8_block_size, suite.I_loc, SWIGLU_LIMIT, out, ws2,
                    )
                    if supports_mw:
                        ops2.fitq2_moe_fused(*base_args, eff_max_w)
                    else:
                        ops2.fitq2_moe_fused(*base_args)

                ops2.fitq2_moe_debug_knob(KNOB_DUP, 0)
                base_us = benchmark_callable(fn_f2, dev, iters=iters, reps=st_reps, idle_s=idle_s, measure_eager=False)["graph_us_med"]
                path_id = int(ops2.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))

                deltas: dict[str, float] = {}
                for s_idx, s_name in enumerate(STAGE_NAMES, start=1):
                    ops2.fitq2_moe_debug_knob(KNOB_DUP, s_idx)
                    dup_us = benchmark_callable(fn_f2, dev, iters=iters, reps=st_reps, idle_s=idle_s, measure_eager=False)["graph_us_med"]
                    deltas[s_name] = float(dup_us - base_us)
                ops2.fitq2_moe_debug_knob(KNOB_DUP, 0)

                sum_us = sum(deltas.values())
                rem_us = base_us - sum_us
                if not dup_noop_warned and base_us > 5.0 and sum_us < 0.25 * base_us:
                    dup_noop_warned = True
                    print("  NOTE: sum of stage deltas << base_us; this _fitq2_C.so may not wire kKnobDup in fast2 yet.")

                print(
                    f"  {cfg_name:28s} | {M:3d} | {uniq:3d} | "
                    + " | ".join(f"{deltas[s]:7.1f}" for s in STAGE_NAMES)
                    + f" | {sum_us:7.1f} | {base_us:7.1f} | {rem_us:6.1f}"
                )
                cfg_out[str(M)] = {
                    "unique_experts": uniq,
                    "path": path_id,
                    "base_us": round(base_us, 2),
                    "sum_stages_us": round(sum_us, 2),
                    "residual_us": round(rem_us, 2),
                    "stages_us": {s: round(deltas[s], 2) for s in STAGE_NAMES},
                }

            out_data["configs"][cfg_name] = cfg_out
            del layer
            torch.cuda.empty_cache()
    finally:
        _restore_knobs(ops2, saved)
        del ws2, inputs_by_M
        torch.cuda.empty_cache()

    return out_data


# --------------------------------------------------------------------------- Tuning sweep (--tune-sweep)
def run_tune_sweep(
    ops2,
    dev,
    selected_suites: list[ModelSuite],
    routing: str,
    reps: int,
    idle_s: float,
) -> dict[str, Any]:
    """Sweep decode_ctas in {2,3} x split_max_gu in {2,4} x split_max_dn in {1,2} on DSV4.1 & Hy4.1."""
    import torch

    combos = [
        (ctas, sgu, sdn)
        for ctas in TUNE_CTAS_GRID
        for sgu in TUNE_SPLIT_GU_GRID
        for sdn in TUNE_SPLIT_DN_GRID
    ]
    combo_labels = [f"c{c}_g{g}_d{d}" for c, g, d in combos]
    print("\n=== Tuning Knob Sweep (decode_ctas in {2,3} x split_max_gu in {2,4} x split_max_dn in {1,2}) ===")
    saved = _read_knobs(ops2)
    default_combo = (
        saved.get(KNOB_DECODE_CTAS, 2),
        saved.get(KNOB_SPLIT_MAX_GU, 4),
        saved.get(KNOB_SPLIT_MAX_DN, 1),
    )
    print(f"  Current shipping defaults: decode_ctas={default_combo[0]}, split_max_gu={default_combo[1]}, split_max_dn={default_combo[2]}")

    sweep_reps = max(3, min(reps, 5))
    sweep_out: dict[str, Any] = {
        "default_knobs": {"decode_ctas": default_combo[0], "split_max_gu": default_combo[1], "split_max_dn": default_combo[2]},
        "grid": [{"label": lbl, "decode_ctas": c, "split_max_gu": g, "split_max_dn": d} for lbl, (c, g, d) in zip(combo_labels, combos)],
        "suites": {},
    }
    overall_by_combo: dict[str, list[float]] = {lbl: [] for lbl in combo_labels}

    try:
        ops2.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
        for suite in selected_suites:
            want_cfgs = TUNE_SWEEP_CONFIGS.get(suite.name)
            if not want_cfgs:
                continue
            cfg_map = dict(suite.configs)
            max_M = max(TUNE_SWEEP_MS)
            ws_words = int(ops2.fitq2_moe_workspace_size(max_M, suite.D, suite.I_loc, suite.top_k, suite.E_loc, suite.a8_block_size))
            ws2 = torch.empty((ws_words,), dtype=torch.int32, device=dev)
            inputs_by_M = make_suite_inputs(suite, TUNE_SWEEP_MS, routing, dev)
            gri, gro, dri, dro = suite.rot

            print(f"\n  -- {suite.name} (D={suite.D}, I_loc={suite.I_loc}, top_k={suite.top_k}, E_loc={suite.E_loc}) --")
            print(f"  {'config':28s} | {'M':>3s} | " + " | ".join(f"{lbl:>8s}" for lbl in combo_labels) + " | best")
            print(f"  {'-'*28}-+-{'-'*3}-+-" + "-+-".join("-" * 8 for _ in combo_labels) + "-+---------")

            suite_by_combo: dict[str, list[float]] = {lbl: [] for lbl in combo_labels}
            suite_rows: dict[str, Any] = {}

            for cfg_name in want_cfgs:
                mix = cfg_map[cfg_name]
                expert_codes = build_expert_codes(suite.E_loc, mix, seed=300 + suite.D)
                layer = allocate_fitq2_layer_gpu(dev, suite.D, suite.I_loc, expert_codes, seed=400 + suite.D)
                eff_max_w = _layer_max_w(expert_codes)
                supports_mw = _moe_supports_max_w(ops2)
                cfg_rows: dict[str, Any] = {}

                for M in TUNE_SWEEP_MS:
                    x, ids, w, ids_np = inputs_by_M[M]
                    out = torch.empty_like(x)
                    iters = 60 if M <= 24 else 30

                    def fn_f2():
                        base_args = (
                            x, ids, w,
                            layer["gu_streams"], layer["dn_streams"],
                            layer["gu_srow"], layer["dn_srow"],
                            layer["gu_out_signs"], layer["dn_out_signs"],
                            layer["gu_sign_in"], layer["dn_sign_in"],
                            layer["expert_meta"], layer["expert_map"],
                            gri, gro, dri, dro, suite.a8_block_size, suite.I_loc, SWIGLU_LIMIT, out, ws2,
                        )
                        if supports_mw:
                            ops2.fitq2_moe_fused(*base_args, eff_max_w)
                        else:
                            ops2.fitq2_moe_fused(*base_args)

                    point_us: dict[str, float] = {}
                    for lbl, (ctas, sgu, sdn) in zip(combo_labels, combos):
                        ops2.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)
                        ops2.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_GU, sgu)
                        ops2.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_DN, sdn)
                        us = benchmark_callable(fn_f2, dev, iters=iters, reps=sweep_reps, idle_s=idle_s, measure_eager=False)["graph_us_med"]
                        point_us[lbl] = us
                        suite_by_combo[lbl].append(us)
                        overall_by_combo[lbl].append(us)

                    best_lbl = min(combo_labels, key=lambda l: point_us[l])
                    cols = [f"{point_us[l]:7.1f}{'*' if l == best_lbl else ' '}" for l in combo_labels]
                    print(f"  {cfg_name:28s} | {M:3d} | " + " | ".join(cols) + f" | {best_lbl}")
                    cfg_rows[str(M)] = {
                        "best": best_lbl,
                        "us": {l: round(point_us[l], 2) for l in combo_labels},
                    }

                suite_rows[cfg_name] = cfg_rows
                del layer
                torch.cuda.empty_cache()

            suite_gmean = {l: round(_geomean(suite_by_combo[l]) or 0.0, 2) for l in combo_labels}
            best_suite_lbl = min(combo_labels, key=lambda l: suite_gmean[l])
            print(
                f"  {'GEOMEAN (' + suite.name + ')':28s} | all | "
                + " | ".join(f"{suite_gmean[l]:7.1f}{'*' if l == best_suite_lbl else ' '}" for l in combo_labels)
                + f" | {best_suite_lbl}"
            )
            sweep_out["suites"][suite.name] = {
                "configs": suite_rows,
                "geomean_us": suite_gmean,
                "best_combo": best_suite_lbl,
            }
            del ws2, inputs_by_M
            torch.cuda.empty_cache()
    finally:
        _restore_knobs(ops2, saved)

    overall_gmean = {l: round(_geomean(overall_by_combo[l]) or 0.0, 2) for l in combo_labels if overall_by_combo[l]}
    if overall_gmean:
        best_overall = min(overall_gmean, key=lambda l: overall_gmean[l])
        def_lbl = f"c{default_combo[0]}_g{default_combo[1]}_d{default_combo[2]}"
        gain = (overall_gmean[def_lbl] / overall_gmean[best_overall]) if def_lbl in overall_gmean and overall_gmean[best_overall] > 0 else None
        sweep_out["overall_geomean_us"] = overall_gmean
        sweep_out["recommended_best"] = best_overall
        if gain is not None:
            sweep_out["recommended_gain_vs_default"] = round(gain, 4)
        gain_s = f" ({gain:.3f}x vs default {def_lbl})" if gain is not None else ""
        print(f"\n  RECOMMENDED_KNOBS: {best_overall} (overall geomean {overall_gmean[best_overall]:.2f} us{gain_s}; knobs restored to defaults)")

    return sweep_out


# --------------------------------------------------------------------------- A/B comparison (--compare)
def print_and_build_comparison(current_report: dict[str, Any], baseline_path: Path) -> dict[str, Any]:
    """Compare current_report against a prior bench_sm80.json and print Before vs After table."""
    prior = json.loads(baseline_path.read_text(encoding="utf-8"))
    print(f"\n=== Before vs After Comparison (baseline: {baseline_path}) ===")

    comp_out: dict[str, Any] = {
        "baseline_json": str(baseline_path),
        "suites": {},
    }
    all_f2_speedups: list[float] = []
    all_t3_speedups: list[float] = []

    for suite_name, cur_suite in current_report.get("suites", {}).items():
        prior_suite = prior.get("suites", {}).get(suite_name)
        if not isinstance(prior_suite, dict):
            continue
        cur_t3 = _extract_t3_by_m(cur_suite) or _extract_t3_by_m(prior_suite)
        has_t3 = bool(cur_t3)

        print(f"\n  -- {suite_name} --")
        t3_hdr = " | vs_t3" if has_t3 else ""
        t3_sep = "-+------" if has_t3 else ""
        print(
            f"  {'config':28s} | {'M':>3s} | {'bef_us':>8s} | {'aft_us':>8s} | {'spd_f2':>6s} | "
            f"{'bef_GB/s':>8s} | {'aft_GB/s':>8s} | {'aft_%pk':>7s}{t3_hdr}"
        )
        print(
            f"  {'-'*28}-+-{'-'*3}-+-{'-'*8}-+-{'-'*8}-+-{'-'*6}-+-"
            f"{'-'*8}-+-{'-'*8}-+-{'-'*7}{t3_sep}"
        )

        suite_f2_spds: list[float] = []
        suite_t3_spds: list[float] = []
        suite_comp: dict[str, Any] = {"configs": {}}

        for cfg_name, cur_cfg in cur_suite.get("configs", {}).items():
            prior_cfg = prior_suite.get("configs", {}).get(cfg_name)
            if not isinstance(prior_cfg, dict):
                continue
            cur_by_m = cur_cfg.get("by_M", {})
            prior_by_m = prior_cfg.get("by_M", {})
            cfg_comp: dict[str, Any] = {}

            for m_str in sorted(cur_by_m.keys(), key=lambda x: int(x)):
                if m_str not in prior_by_m:
                    continue
                cr, pr = cur_by_m[m_str], prior_by_m[m_str]
                bef_us = float(pr["fast_graph_us"])
                aft_us = float(cr["fast_graph_us"])
                spd_f2 = bef_us / max(aft_us, 1e-9)
                bef_gbs = float(pr["fast_gb_s"])
                aft_gbs = float(cr["fast_gb_s"])
                aft_pct = float(cr["fast_pct_peak"])
                suite_f2_spds.append(spd_f2)
                all_f2_speedups.append(spd_f2)

                vs_t3 = cr.get("speedup_vs_fitq1_t3")
                if vs_t3 is None and m_str in cur_t3:
                    t3_us = _t3_graph_us(cur_t3[m_str])
                    if t3_us is not None:
                        vs_t3 = t3_us / max(aft_us, 1e-9)
                t3_col = ""
                if has_t3:
                    if vs_t3 is not None:
                        t3_col = f" | {float(vs_t3):4.2f}x"
                        suite_t3_spds.append(float(vs_t3))
                        all_t3_speedups.append(float(vs_t3))
                    else:
                        t3_col = " |   n/a"

                print(
                    f"  {cfg_name:28s} | {int(m_str):3d} | {bef_us:8.1f} | {aft_us:8.1f} | {spd_f2:5.2f}x | "
                    f"{bef_gbs:8.1f} | {aft_gbs:8.1f} | {aft_pct:6.1f}%{t3_col}"
                )
                row_comp: dict[str, Any] = {
                    "before_us": round(bef_us, 2),
                    "after_us": round(aft_us, 2),
                    "speedup_vs_prior_fitq2": round(spd_f2, 4),
                    "before_gb_s": round(bef_gbs, 1),
                    "after_gb_s": round(aft_gbs, 1),
                    "after_pct_peak": round(aft_pct, 2),
                }
                if vs_t3 is not None:
                    row_comp["speedup_vs_fitq1_t3"] = round(float(vs_t3), 4)
                cfg_comp[m_str] = row_comp

            suite_comp["configs"][cfg_name] = cfg_comp

        gm_f2 = _geomean(suite_f2_spds)
        gm_t3 = _geomean(suite_t3_spds)
        suite_comp["geomean_speedup_vs_prior_fitq2"] = round(gm_f2, 4) if gm_f2 is not None else None
        if gm_t3 is not None:
            suite_comp["geomean_speedup_vs_fitq1_t3"] = round(gm_t3, 4)
        gm_t3_s = f" | geomean vs FITQ1 t3: {gm_t3:.3f}x" if gm_t3 is not None else ""
        if gm_f2 is not None:
            print(f"  => {suite_name} geomean speedup vs prior FITQ2: {gm_f2:.3f}x{gm_t3_s}")
        comp_out["suites"][suite_name] = suite_comp

    overall_gm_f2 = _geomean(all_f2_speedups)
    overall_gm_t3 = _geomean(all_t3_speedups)
    if overall_gm_f2 is not None:
        comp_out["overall_geomean_speedup_vs_prior_fitq2"] = round(overall_gm_f2, 4)
        t3_tail = f" | overall vs FITQ1 t3: {overall_gm_t3:.3f}x" if overall_gm_t3 is not None else ""
        print(f"\n  OVERALL geomean speedup vs prior FITQ2: {overall_gm_f2:.3f}x{t3_tail}")
    if overall_gm_t3 is not None:
        comp_out["overall_geomean_speedup_vs_fitq1_t3"] = round(overall_gm_t3, 4)

    return comp_out


# --------------------------------------------------------------------------- Main CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FITQ 2.0 SM80 MoE microbenchmark")
    ap.add_argument("--so", type=Path, required=True, help="Path to built _fitq2_C.so")
    ap.add_argument("--baseline-so", type=Path, default=None, help="Optional FITQ 1.0 _fitq_C_best.so for t3 comparison")
    ap.add_argument("--suite", choices=("all", "dsv41", "hy41", "hy41_pp2"), default="all")
    ap.add_argument("--routing", choices=("uniform", "zipf"), default="uniform")
    ap.add_argument("--reps", type=int, default=7, help="Timed repetitions per point (median reported)")
    ap.add_argument("--idle-s", type=float, default=0.15, help="Cool-down rest between timed windows (avoids PL throttle)")
    ap.add_argument("--decode-ctas", type=int, default=0, help="Optional knob 2 (decode_ctas) override (0 = kernel default)")
    ap.add_argument("--split-max-gu", type=int, default=-1, help="Optional knob 3 (split_max_gu) override")
    ap.add_argument("--split-max-dn", type=int, default=-1, help="Optional knob 4 (split_max_dn) override")
    ap.add_argument("--max-w", type=int, default=-1, help="Optional max_w override (-1 = auto layer max_w, 0/48 = full static smem)")
    ap.add_argument("--skip-general", action="store_true", help="Benchmark fast path only (skip forced general path)")
    ap.add_argument("--skip-eager", action="store_true", help="Skip eager launch comparison (graph replay only)")
    ap.add_argument("--skip-main", action="store_true", help="Skip main benchmark matrix (for quick --stages / --tune-sweep)")
    ap.add_argument("--stages", action="store_true", help="Run per-stage CUDA Graph breakdown via kKnobDup=1..5 (DSV4.1 M=1,6,24)")
    ap.add_argument("--tune-sweep", action="store_true", help="Run tuning sweep over decode_ctas x split_max_gu x split_max_dn")
    ap.add_argument("--compare", type=Path, default=None, help="Compare results against a prior bench_sm80.json")
    ap.add_argument("--json", type=Path, default=None, help="Write structured JSON benchmark report")
    args = ap.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required for bench_fitq2_sm80.py", file=sys.stderr)
        return 2

    if args.compare is not None and not args.compare.is_file():
        print(f"ERROR: --compare baseline JSON not found: {args.compare}", file=sys.stderr)
        return 2

    prior_doc = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare is not None else None

    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(dev)
    ops2 = load_ops(args.so, "_fitq2_C", "fitq2_moe_fused")
    ops1 = load_ops(args.baseline_so, "_fitq_C", "fitq_moe_fused") if args.baseline_so else None

    saved_initial_knobs = _read_knobs(ops2)
    try:
        if args.decode_ctas > 0:
            ops2.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, args.decode_ctas)
        if args.split_max_gu >= 0:
            ops2.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_GU, args.split_max_gu)
        if args.split_max_dn >= 0:
            ops2.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_DN, args.split_max_dn)

        empty_graph_us = measure_empty_graph_us(dev)
        print(f"Device: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs, "
              f"{props.total_memory / 2**30:.1f} GiB)")
        print(f"FITQ 2.0 ext: {args.so.resolve()}  |  tuned peak ref: {A100_TUNED_PEAK_GBS:.0f} GB/s  |  "
              f"empty CUDAGraph floor: {empty_graph_us:.2f} us  |  routing: {args.routing}")
        if ops1 is not None:
            print(f"FITQ 1.0 baseline ext: {args.baseline_so.resolve()} (t3)")

        selected_suites = [SUITES["dsv41"], SUITES["hy41"], SUITES["hy41_pp2"]] if args.suite == "all" else [SUITES[args.suite]]
        supports_max_w = _moe_supports_max_w(ops2)
        report: dict[str, Any] = {
            "device": {"name": props.name, "sm": f"{props.major}.{props.minor}", "sms": props.multi_processor_count},
            "fitq2_so": str(args.so.resolve()),
            "baseline_so": str(args.baseline_so.resolve()) if args.baseline_so else None,
            "tuned_peak_gb_s": A100_TUNED_PEAK_GBS,
            "empty_graph_us": round(empty_graph_us, 3),
            "routing": args.routing,
            "reps": args.reps,
            "active_knobs": _read_knobs(ops2),
            "suites": {},
        }

        if not args.skip_main:
            for suite in selected_suites:
                print(f"\n=== {suite.name} (D={suite.D}, I_loc={suite.I_loc}, top_k={suite.top_k}, E_loc={suite.E_loc}, "
                      f"rot={suite.rot}, a8_block={suite.a8_block_size}) ===")
                max_M = max(suite.ms)
                ws_words = int(ops2.fitq2_moe_workspace_size(max_M, suite.D, suite.I_loc, suite.top_k, suite.E_loc, suite.a8_block_size))
                ws2 = torch.empty((ws_words,), dtype=torch.int32, device=dev)
                print(f"FITQ 2.0 workspace @ M={max_M}: {ws_words * 4 / 2**20:.2f} MiB ({ws_words} i32 words)")

                inputs_by_M = make_suite_inputs(suite, suite.ms, args.routing, dev)

                suite_out: dict[str, Any] = {
                    "shape": {"D": suite.D, "I_loc": suite.I_loc, "top_k": suite.top_k, "E_loc": suite.E_loc},
                    "workspace_mib": round(ws_words * 4 / 2**20, 3),
                    "configs": {},
                }

                # Optional FITQ 1.0 t3 baseline on DeepSeek-V4.1 shapes (or inherited from --compare JSON)
                baseline_by_M: dict[int, dict[str, Any]] = {}
                if ops1 is not None and suite.name == "DeepSeek-V4.1":
                    print("\n  [Baseline] FITQ 1.0 t3 (_fitq_C_best.so):")
                    b1 = allocate_fitq1_t3_layer_gpu(dev, suite.D, suite.I_loc, suite.E_loc)
                    ws1_words = int(ops1.fitq_moe_workspace_size(max_M, suite.D, suite.I_loc, suite.top_k, suite.E_loc))
                    ws1 = torch.empty((ws1_words,), dtype=torch.int32, device=dev)
                    print(f"  {'M':>4s} | {'uniqE':>5s} | {'MB/call':>7s} | {'graph_us':>9s} | {'GB/s':>7s} | {'%peak':>6s} | {'eager_us':>9s} | {'ovhd_us':>8s}")
                    print(f"  {'-'*4}-+-{'-'*5}-+-{'-'*7}-+-{'-'*9}-+-{'-'*7}-+-{'-'*6}-+-{'-'*9}-+-{'-'*8}")
                    for M in suite.ms:
                        x, ids, w, ids_np = inputs_by_M[M]
                        out = torch.empty_like(x)
                        uniq = int(np.unique(ids_np).size)
                        hbm_bytes = uniq * b1["bytes_per_e"]
                        iters = 80 if M <= 24 else 40

                        def fn_b1():
                            ops1.fitq_moe_fused(
                                x, ids, w, b1["ptrs"], b1["meta"], b1["units"], b1["expert_map"],
                                b1["shared_gu_sign"], b1["gu_rot_in"], suite.I_loc, SWIGLU_LIMIT, out, ws1, 2, 2,
                            )

                        tm = benchmark_callable(fn_b1, dev, iters=iters, reps=args.reps, idle_s=args.idle_s, measure_eager=not args.skip_eager)
                        gb_s = hbm_bytes / (tm["graph_us_med"] * 1e-6) / 1e9
                        pct = 100.0 * gb_s / A100_TUNED_PEAK_GBS
                        eager_s = f"{tm.get('eager_us_med', float('nan')):9.1f}" if not args.skip_eager else "      n/a"
                        saved_s = f"{tm.get('graph_launch_saved_us', float('nan')):8.1f}" if not args.skip_eager else "     n/a"
                        print(f"  {M:4d} | {uniq:5d} | {hbm_bytes/1e6:7.2f} | {tm['graph_us_med']:9.1f} | {gb_s:7.1f} | {pct:5.1f}% | {eager_s} | {saved_s}")
                        # Clean, backward-compatible flat schema + nested raw timings
                        baseline_by_M[M] = {
                            "unique_experts": uniq,
                            "hbm_mb": round(hbm_bytes / 1e6, 3),
                            "graph_us": round(tm["graph_us_med"], 2),
                            "gb_s": round(gb_s, 1),
                            "pct_peak": round(pct, 2),
                            "graph_host_overhead_us": round(tm["graph_host_overhead_us"], 3),
                            **({
                                "eager_us_med": round(tm["eager_us_med"], 3),
                                "graph_launch_saved_us": round(tm["graph_launch_saved_us"], 3),
                            } if not args.skip_eager else {}),
                            "raw": {k: round(v, 3) for k, v in tm.items()},
                        }
                    suite_out["baseline_fitq1_t3"] = {str(k): v for k, v in baseline_by_M.items()}
                    del ws1, b1
                    torch.cuda.empty_cache()
                elif prior_doc is not None and suite.name in prior_doc.get("suites", {}):
                    prior_t3 = _extract_t3_by_m(prior_doc["suites"][suite.name])
                    for m_str, row in prior_t3.items():
                        t3_us = _t3_graph_us(row)
                        if m_str.isdigit() and t3_us is not None:
                            baseline_by_M[int(m_str)] = {"graph_us": t3_us, **row}

                # FITQ 2.0 configs (fast path + general path)
                for cfg_name, mix in suite.configs:
                    expert_codes = build_expert_codes(suite.E_loc, mix, seed=300 + suite.D)
                    avg_bpw = sum(CODE_BPW[c] for c in expert_codes) / len(expert_codes)
                    layer = allocate_fitq2_layer_gpu(dev, suite.D, suite.I_loc, expert_codes, seed=400 + suite.D)
                    eff_max_w = _layer_max_w(expert_codes) if args.max_w < 0 else args.max_w
                    max_w_tag = f", max_w={eff_max_w}" if supports_max_w else ""
                    print(f"\n  [FITQ 2.0] {cfg_name} (avg {avg_bpw:.2f} bpw{max_w_tag}, weights={layer['total_weight_mib']:.0f} MiB):")
                    hdr_base = " | vs_t3" if baseline_by_M else ""
                    print(
                        f"  {'M':>4s} | {'uniqE':>5s} | {'MB/call':>7s} | {'fast_us':>8s} (p) | {'GB/s':>7s} | {'%peak':>6s} | "
                        f"{'gen_us':>8s} (p) | {'f/g':>5s} | {'eager-g':>7s} | {'host_oh':>7s}{hdr_base}"
                    )
                    print(
                        f"  {'-'*4}-+-{'-'*5}-+-{'-'*7}-+-{'-'*12}-+-{'-'*7}-+-{'-'*6}-+-"
                        f"{'-'*12}-+-{'-'*5}-+-{'-'*7}-+-{'-'*7}" + ("-+------" if baseline_by_M else "")
                    )

                    cfg_rows: dict[str, Any] = {"avg_bpw": round(avg_bpw, 3), "weight_mib": round(layer["total_weight_mib"], 2), "by_M": {}}
                    gri, gro, dri, dro = suite.rot

                    for M in suite.ms:
                        x, ids, w, ids_np = inputs_by_M[M]
                        out = torch.empty_like(x)
                        uniq_ids = np.unique(ids_np)
                        uniq = int(uniq_ids.size)
                        hbm_bytes = int(layer["per_e_bytes"][uniq_ids].sum())
                        iters = 80 if M <= 24 else 40

                        def fn_f2():
                            base_args = (
                                x, ids, w,
                                layer["gu_streams"], layer["dn_streams"],
                                layer["gu_srow"], layer["dn_srow"],
                                layer["gu_out_signs"], layer["dn_out_signs"],
                                layer["gu_sign_in"], layer["dn_sign_in"],
                                layer["expert_meta"], layer["expert_map"],
                                gri, gro, dri, dro, suite.a8_block_size, suite.I_loc, SWIGLU_LIMIT, out, ws2,
                            )
                            if supports_max_w:
                                ops2.fitq2_moe_fused(*base_args, eff_max_w)
                            else:
                                ops2.fitq2_moe_fused(*base_args)

                        try:
                            ops2.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                            tm_fast = benchmark_callable(
                                fn_f2, dev, iters=iters, reps=args.reps, idle_s=args.idle_s, measure_eager=not args.skip_eager,
                            )
                            path_fast = int(ops2.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))

                            tm_gen = None
                            path_gen = 0
                            if not args.skip_general:
                                ops2.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
                                tm_gen = benchmark_callable(
                                    fn_f2, dev, iters=max(10, iters // 2), reps=min(args.reps, 5),
                                    idle_s=args.idle_s, measure_eager=False,
                                )
                                path_gen = int(ops2.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                        finally:
                            ops2.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)

                        fast_us = tm_fast["graph_us_med"]
                        gb_s = hbm_bytes / (fast_us * 1e-6) / 1e9
                        pct = 100.0 * gb_s / A100_TUNED_PEAK_GBS
                        if tm_gen is not None:
                            gen_us = tm_gen["graph_us_med"]
                            gen_s = f"{gen_us:8.1f} ({path_gen})"
                            fg_s = f"{gen_us / max(fast_us, 1e-9):4.2f}x"
                        else:
                            gen_us = None
                            gen_s = "     skipped"
                            fg_s = "  n/a"

                        saved_s = f"{tm_fast.get('graph_launch_saved_us', float('nan')):7.1f}" if not args.skip_eager else "    n/a"
                        host_oh = tm_fast["graph_host_overhead_us"]
                        base_col = ""
                        speedup_vs_t3 = None
                        if M in baseline_by_M:
                            t3_us = _t3_graph_us(baseline_by_M[M])
                            if t3_us is not None:
                                speedup_vs_t3 = t3_us / max(fast_us, 1e-9)
                                base_col = f" | {speedup_vs_t3:4.2f}x"

                        print(
                            f"  {M:4d} | {uniq:5d} | {hbm_bytes/1e6:7.2f} | {fast_us:8.1f} ({path_fast}) | {gb_s:7.1f} | {pct:5.1f}% | "
                            f"{gen_s} | {fg_s} | {saved_s} | {host_oh:7.2f}{base_col}"
                        )
                        row_data: dict[str, Any] = {
                            "unique_experts": uniq,
                            "hbm_mb": round(hbm_bytes / 1e6, 3),
                            "fast_path": path_fast,
                            "fast_graph_us": round(fast_us, 2),
                            "fast_gb_s": round(gb_s, 1),
                            "fast_pct_peak": round(pct, 2),
                            "graph_host_overhead_us": round(host_oh, 3),
                            "fast_raw": {k: round(v, 3) for k, v in tm_fast.items()},
                        }
                        if gen_us is not None:
                            row_data["general_path"] = path_gen
                            row_data["general_graph_us"] = round(gen_us, 2)
                            row_data["fast_speedup_vs_general"] = round(gen_us / max(fast_us, 1e-9), 3)
                        if speedup_vs_t3 is not None:
                            row_data["speedup_vs_fitq1_t3"] = round(speedup_vs_t3, 3)
                        cfg_rows["by_M"][str(M)] = row_data

                    suite_out["configs"][cfg_name] = cfg_rows
                    del layer
                    torch.cuda.empty_cache()

                report["suites"][suite.name] = suite_out
                del ws2, inputs_by_M
                torch.cuda.empty_cache()

        if args.compare is not None and not args.skip_main:
            report["comparison"] = print_and_build_comparison(report, args.compare)

        if args.stages:
            report["stages_profile"] = run_stages_profile(ops2, dev, args.routing, args.reps, args.idle_s)

        if args.tune_sweep:
            report["tune_sweep"] = run_tune_sweep(ops2, dev, selected_suites, args.routing, args.reps, args.idle_s)

        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote JSON report: {args.json}")
    finally:
        _restore_knobs(ops2, saved_initial_knobs)

    return 0


if __name__ == "__main__":
    sys.exit(main())
