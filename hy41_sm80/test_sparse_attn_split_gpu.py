# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""GPU parity, invariance, CUDA-graph, and microbenchmark suite for Win 2 Split-K sparse attention.

Run inside the SM80 vLLM container on A100 (without -n auto: one process per GPU):
    python3 -m pytest -q -s hy41_sm80/test_sparse_attn_split_gpu.py
    python3 hy41_sm80/test_sparse_attn_split_gpu.py               # same checks + benchmarks
    python3 hy41_sm80/test_sparse_attn_split_gpu.py --bench-only  # run once per GPU (124 / 128 SMs)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import hy41_sm80.sparse_mla as sparse_mla
from hy41_sm80.sparse_mla import (
    SPLIT_DSA_SPLITS as DSA_S,
    SPLIT_SWA_SPLITS as SWA_S,
    attend_rows,
    load_hy41_sm80_ops,
    split_count_for_width,
)

try:
    import pytest
except ImportError:  # script mode does not need pytest
    pytest = None

if pytest is not None:
    pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

    @pytest.fixture(scope="module")
    def ops():
        return load_hy41_sm80_ops()


def fp64_reference(
    q: torch.Tensor,
    rows: torch.Tensor,
    index: torch.Tensor,
    scale: float,
    counts: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    values: int = 512,
) -> torch.Tensor:
    """Exact FP64 sparse attention reference."""
    tokens, heads, dim = q.shape
    width = index.shape[1]
    q64 = q.to(torch.float64)
    rows64 = rows.to(torch.float64)
    out = torch.zeros((tokens, heads, values), dtype=torch.float64, device=q.device)
    sinks64 = sinks.to(torch.float64) if sinks is not None else None

    for t in range(tokens):
        idx = index[t]
        if counts is not None:
            c = int(counts[t].item())
            pos = torch.arange(width, device=q.device)
            valid = (pos < c) & (idx >= 0)
        else:
            valid = idx >= 0
        if not bool(valid.any().item()):
            continue
        safe_idx = idx.clamp(min=0).to(torch.long)
        kv = rows64.index_select(0, safe_idx)  # [width, dim]
        scores = torch.matmul(q64[t], kv.transpose(0, 1)) * float(scale)  # [heads, width]
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        top = scores.max(dim=-1, keepdim=True).values
        if sinks64 is not None:
            top = torch.maximum(top, sinks64.unsqueeze(-1))
        exp_s = torch.where(valid.unsqueeze(0), torch.exp(scores - top), torch.zeros_like(scores))
        denom = exp_s.sum(dim=-1, keepdim=True)
        if sinks64 is not None:
            denom = denom + torch.exp(sinks64.unsqueeze(-1) - top)
        weights = torch.where(denom > 0, exp_s / denom, torch.zeros_like(exp_s))
        out[t] = torch.matmul(weights, kv[:, :values])
    return out


def make_inputs(
    tokens: int,
    heads: int,
    dim: int,
    width: int,
    *,
    num_kv_rows: int = 4096,
    packing: str = "dsa",
    with_sink: bool = False,
    use_counts: bool = False,
    seed: int = 1234,
    device: str = "cuda",
):
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    rows = torch.randn((num_kv_rows, dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    index = torch.full((tokens, width), -1, dtype=torch.int32, device=device)
    counts = torch.zeros((tokens,), dtype=torch.int32, device=device) if use_counts else None

    for t in range(tokens):
        if packing == "dsa":
            # Left-packed valid indices with varying active lengths (including short/empty).
            active = min(width, ((t * 173 + 67) % width) + 1)
            index[t, :active] = torch.randint(
                0, num_kv_rows, (active,), dtype=torch.int32, device=device, generator=gen
            )
            if counts is not None:
                counts[t] = active
        elif packing == "swa":
            # Right-packed valid indices (leading -1s, as in SWA ring buffers).
            active = min(width, ((t * 97 + 41) % width) + 1)
            index[t, width - active :] = torch.randint(
                0, num_kv_rows, (active,), dtype=torch.int32, device=device, generator=gen
            )
            if counts is not None:
                counts[t] = width
        elif packing == "all_masked":
            if counts is not None:
                counts[t] = 0
        elif packing == "mixed_empty":
            if t % 3 == 0:
                if counts is not None:
                    counts[t] = 0
            elif t % 3 == 1:
                index[t, 0] = int(torch.randint(0, num_kv_rows, (1,), device=device, generator=gen).item())
                if counts is not None:
                    counts[t] = 1
            else:
                # Sparse non-contiguous valid rounds with -1 holes between them.
                for r in range(0, width, 64):
                    if ((r // 64) + t) % 2 == 0:
                        end = min(r + 17, width)
                        index[t, r:end] = torch.randint(
                            0, num_kv_rows, (end - r,), dtype=torch.int32, device=device, generator=gen
                        )
                if counts is not None:
                    counts[t] = width
        else:
            raise ValueError(f"Unknown packing={packing!r}")

    sinks = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 2.0
        if with_sink
        else None
    )
    scale = 1.0 / math.sqrt(dim)
    return q, rows, index, counts, sinks, scale


def call_split_op(ops, q, rows, index, counts, sinks, scale, splits, values=512):
    tokens, heads, _ = q.shape
    none = q.new_empty(0)
    po = torch.empty((tokens, splits, heads, values), dtype=torch.float32, device=q.device)
    pr = torch.empty((tokens, splits, heads), dtype=torch.float32, device=q.device)
    pt = torch.empty((tokens, splits, heads), dtype=torch.float32, device=q.device)
    return ops.sparse_attention_split(
        q.contiguous(),
        rows,
        index.int(),
        none.int() if counts is None else counts.int().contiguous(),
        none.float() if sinks is None else sinks.float().contiguous(),
        float(scale),
        int(values),
        int(splits),
        po,
        pr,
        pt,
    )


def call_base_op(ops, q, rows, index, counts, sinks, scale, values=512):
    none = q.new_empty(0)
    return ops.sparse_attention(
        q.contiguous(),
        rows,
        index.int(),
        none.int() if counts is None else counts.int().contiguous(),
        none.float() if sinks is None else sinks.float().contiguous(),
        float(scale),
        int(values),
    )


def test_s1_exact_parity(ops):
    print("[1/5] Testing S=1 torch.equal parity with sparse_attention...")
    cases = [
        (8, 16, 512, 512, "swa", True, False),
        (8, 16, 576, 2048, "dsa", False, True),
        (8, 32, 512, 512, "swa", True, False),
        (8, 32, 576, 2048, "dsa", False, True),
        (8, 64, 512, 512, "swa", True, False),
        (8, 64, 576, 2048, "dsa", False, False),
        (6, 32, 576, 512, "mixed_empty", True, False),
        (4, 64, 512, 512, "all_masked", True, False),
        (4, 32, 576, 2048, "all_masked", False, True),
    ]
    for i, (t, h, d, w, packing, with_sink, use_counts) in enumerate(cases):
        q, rows, index, counts, sinks, scale = make_inputs(
            t, h, d, w, packing=packing, with_sink=with_sink, use_counts=use_counts, seed=100 + i
        )
        base = call_base_op(ops, q, rows, index, counts, sinks, scale)
        split1 = call_split_op(ops, q, rows, index, counts, sinks, scale, splits=1)
        assert torch.equal(split1, base), (
            f"S=1 mismatch for (T={t}, H={h}, D={d}, W={w}, packing={packing}, sink={with_sink}, counts={use_counts}): "
            f"max_diff={(split1.float() - base.float()).abs().max().item()}"
        )
    print("  PASS: all S=1 cases are torch.equal to sparse_attention")


def test_fp64_parity_and_masks(ops):
    print(f"[2/5] Testing S={SWA_S} (SWA) & S={DSA_S} (DSA) against FP64 reference and bmm fallback...")
    cases = [
        (8, 16, 576, 2048, DSA_S, "dsa", False, True),
        (8, 32, 576, 2048, DSA_S, "dsa", False, True),
        (8, 32, 512, 512, SWA_S, "swa", True, False),
        (8, 64, 512, 512, SWA_S, "swa", True, False),
        (8, 64, 576, 2048, DSA_S, "dsa", True, False),
        (6, 32, 576, 512, SWA_S, "mixed_empty", True, False),
        (6, 64, 512, 1024, DSA_S, "mixed_empty", False, False),
        # Hy4.1 SWA layers store 576-wide rows (512 value + 64 rotary), a different kernel
        # instantiation from D=512: 64 heads under PP=2, 32 under TP=2.
        (8, 64, 576, 512, SWA_S, "swa", True, False),
        (8, 32, 576, 512, SWA_S, "swa", True, False),
        # The split counts used before (S=8 / S=4) stay valid, so the constants can be rolled back.
        (8, 32, 576, 2048, 8, "dsa", False, True),
        (8, 64, 576, 512, 4, "swa", True, False),
    ]
    for i, (t, h, d, w, splits, packing, with_sink, use_counts) in enumerate(cases):
        q, rows, index, counts, sinks, scale = make_inputs(
            t, h, d, w, packing=packing, with_sink=with_sink, use_counts=use_counts, seed=200 + i
        )
        ref = fp64_reference(q, rows, index, scale, counts=counts, sinks=sinks, values=512)
        out_split = call_split_op(ops, q, rows, index, counts, sinks, scale, splits=splits)
        assert not torch.isnan(out_split).any() and not torch.isinf(out_split).any()

        os.environ["HY41_ATTN_FALLBACK"] = "1"
        try:
            out_bmm = attend_rows(q, rows, index, scale, counts=counts, sinks=sinks, values=512)
        finally:
            os.environ.pop("HY41_ATTN_FALLBACK", None)

        split_err = (out_split.to(torch.float64) - ref).abs()
        bmm_err = (out_bmm.to(torch.float64) - ref).abs()
        split_max = float(split_err.max().item())
        bmm_max = float(bmm_err.max().item())
        split_rms = float(torch.sqrt((split_err ** 2).mean()).item())
        bmm_rms = float(torch.sqrt((bmm_err ** 2).mean()).item())
        # BF16 output quantization step is ~1/128 * |val|; require tight agreement with FP64 & bmm.
        assert split_max <= max(bmm_max * 1.5 + 1e-3, 2e-2), (
            f"Split-K error too large for (H={h}, D={d}, W={w}, S={splits}): "
            f"split_max={split_max:.5f} vs bmm_max={bmm_max:.5f}"
        )
        print(
            f"  H={h:2d} D={d} W={w:4d} S={splits} {packing:11s} sink={int(with_sink)}: "
            f"split_max={split_max:.5f} (rms={split_rms:.5f}) | bmm_max={bmm_max:.5f} (rms={bmm_rms:.5f})"
        )

    # All-masked rows must be exact zeros (with and without sinks).
    for splits in (1, 4, SWA_S, DSA_S, 8):
        for with_sink in (False, True):
            q, rows, index, counts, sinks, scale = make_inputs(
                4, 64, 512, 512, packing="all_masked", with_sink=with_sink, use_counts=False, seed=300
            )
            out = call_split_op(ops, q, rows, index, counts, sinks, scale, splits=splits)
            assert torch.equal(out, torch.zeros_like(out)), (
                f"Expected exact zeros for all-masked rows (S={splits}, sink={with_sink})"
            )
    print("  PASS: FP64 parity & all-masked zero checks passed")


def test_batch_size_invariance_and_determinism():
    print("[3/5] Testing repeat-run determinism and batch-size 1..63 invariance...")
    os.environ.pop("HY41_ATTN_FALLBACK", None)
    for label, h, d, w, packing, with_sink, use_counts in [
        ("DSA", 32, 576, 2048, "dsa", False, True),
        ("SWA", 64, 512, 512, "swa", True, False),
        ("TP2-DSA", 16, 576, 2048, "dsa", False, True),
        ("PP2-SWA", 64, 576, 512, "swa", True, False),
        ("TP2-SWA", 32, 576, 512, "swa", True, False),
    ]:
        q63, rows, idx63, cnt63, sinks, scale = make_inputs(
            63, h, d, w, packing=packing, with_sink=with_sink, use_counts=use_counts, seed=400 + h
        )
        out_full_a = attend_rows(q63, rows, idx63, scale, counts=cnt63, sinks=sinks, values=512)
        out_full_b = attend_rows(q63, rows, idx63, scale, counts=cnt63, sinks=sinks, values=512)
        assert torch.equal(out_full_a, out_full_b), f"{label}: non-deterministic repeat run!"

        # attend_rows hands the op a [:tokens, :splits] view of a workspace that is
        # SPLIT_MAX_SPLITS wide (6 of 7 for SWA); exact-size buffers must give the same bits.
        out_exact = call_split_op(
            load_hy41_sm80_ops(), q63, rows, idx63, cnt63, sinks, scale, splits=split_count_for_width(w)
        )
        assert torch.equal(out_full_a, out_exact), f"{label}: shared-workspace view changed the result!"

        for b in (1, 2, 3, 7, 8, 15, 16, 31, 32, 48, 63):
            out_b = attend_rows(
                q63[:b],
                rows,
                idx63[:b],
                scale,
                counts=None if cnt63 is None else cnt63[:b],
                sinks=sinks,
                values=512,
            )
            assert torch.equal(out_b, out_full_a[:b]), (
                f"{label}: batch-size invariance failed at B={b} vs B=63!"
            )
    print("  PASS: repeat-run determinism and batch-size 1..63 invariance verified")


def test_cuda_graph_capture_and_replay():
    print("[4/5] Testing FULL CUDA graph capture & replay (zero internal allocation)...")
    os.environ.pop("HY41_ATTN_FALLBACK", None)
    for label, b, h, d, w, packing, with_sink, use_counts in [
        ("DSA-B8", 8, 32, 576, 2048, "dsa", False, True),
        ("SWA-B8", 8, 64, 512, 512, "swa", True, False),
        ("DSA-B16", 16, 32, 576, 2048, "dsa", False, True),
        ("PP2-SWA-B16", 16, 64, 576, 512, "swa", True, False),
    ]:
        q, rows, index, counts, sinks, scale = make_inputs(
            b, h, d, w, packing=packing, with_sink=with_sink, use_counts=use_counts, seed=500 + h
        )
        # Eager warmup allocates the static split workspace outside the graph.
        _ = attend_rows(q, rows, index, scale, counts=counts, sinks=sinks, values=512)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_out = attend_rows(q, rows, index, scale, counts=counts, sinks=sinks, values=512)

        # Mutate inputs in-place and replay.
        q2, _, idx2, cnt2, _, _ = make_inputs(
            b, h, d, w, packing=packing, with_sink=with_sink, use_counts=use_counts, seed=600 + h
        )
        q.copy_(q2)
        index.copy_(idx2)
        if counts is not None and cnt2 is not None:
            counts.copy_(cnt2)

        g.replay()
        eager_out = attend_rows(q, rows, index, scale, counts=counts, sinks=sinks, values=512)
        torch.cuda.synchronize()
        assert torch.equal(graph_out, eager_out), f"{label}: CUDA graph replay mismatch vs eager!"
    print("  PASS: CUDA graph capture & replay are torch.equal to eager")


def gpu_ms(fn, warmup: int = 20, iters: int = 100) -> float:
    """Mean GPU milliseconds per call of ``fn``."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def benchmark_split_counts():
    """New split counts against the previous ones, every row valid (long-context decode).

    One CTA fills an SM, so tokens x splits against the SM count sets the number of waves.
    Run once per GPU: the two A100s have 124 and 128 SMs and need not agree.
    """
    ops = load_hy41_sm80_ops()
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    print(f"Split-count sweep on {sms} SMs (us per call, attention + merge)...")
    for name, h, w, old, new in (
        ("PP2 DSA (H=32, D=576, W=2048)", 32, 2048, 8, DSA_S),
        ("PP2 SWA (H=64, D=576, W=512)", 64, 512, 4, SWA_S),
    ):
        for b in (8, 16, 24, 32):
            q, rows, index, _, sinks, scale = make_inputs(b, h, 576, w, with_sink=True, seed=900 + b)
            index = torch.randint(0, rows.shape[0], index.shape, dtype=torch.int32, device=index.device)
            us = {
                s: 1e3 * gpu_ms(lambda: call_split_op(ops, q, rows, index, None, sinks, scale, splits=s))
                for s in (old, new)
            }
            print(
                f"  {name:30s} B={b:2d}: S={old} ({b * old:3d} CTAs) {us[old]:7.1f} | "
                f"S={new} ({b * new:3d} CTAs) {us[new]:7.1f} | {us[old] / us[new]:5.2f}x"
            )


def benchmark_vs_fallback():
    print("[5/5] Microbenchmark: split-K vs Triton+bmm fallback (HY41_ATTN_FALLBACK=1)...")
    configs = [
        ("PP2 DSA c=1 (B=8, H=32, D=576, W=2048)", 8, 32, 576, 2048, "dsa", False, True),
        ("PP2 DSA c=4 (B=32, H=32, D=576, W=2048)", 32, 32, 576, 2048, "dsa", False, True),
        ("PP2 SWA c=1 (B=8, H=64, D=512, W=512)", 8, 64, 512, 512, "swa", True, False),
        ("PP2 SWA c=4 (B=32, H=64, D=512, W=512)", 32, 64, 512, 512, "swa", True, False),
        ("PP2 SWA c=1 (B=8, H=64, D=576, W=512)", 8, 64, 576, 512, "swa", True, False),
        ("PP2 SWA c=4 (B=32, H=64, D=576, W=512)", 32, 64, 576, 512, "swa", True, False),
        ("TP2 DSA c=1 (B=8, H=16, D=576, W=2048)", 8, 16, 576, 2048, "dsa", False, True),
        ("TP2 SWA c=1 (B=8, H=32, D=512, W=512)", 8, 32, 512, 512, "swa", True, False),
        ("Single-tok DSA (B=1, H=32, D=576, W=2048)", 1, 32, 576, 2048, "dsa", False, True),
    ]
    for name, b, h, d, w, packing, with_sink, use_counts in configs:
        q, rows, index, counts, sinks, scale = make_inputs(
            b, h, d, w, packing=packing, with_sink=with_sink, use_counts=use_counts, seed=700 + b + h
        )

        def measure(fallback: bool) -> float:
            if fallback:
                os.environ["HY41_ATTN_FALLBACK"] = "1"
            else:
                os.environ.pop("HY41_ATTN_FALLBACK", None)
            try:
                return gpu_ms(
                    lambda: attend_rows(q, rows, index, scale, counts=counts, sinks=sinks, values=512)
                )
            finally:
                os.environ.pop("HY41_ATTN_FALLBACK", None)

        ms_split = measure(False)
        ms_bmm = measure(True)
        speedup = ms_bmm / ms_split if ms_split > 0 else float("inf")
        print(f"  {name:43s}: split={ms_split:6.3f} ms | bmm={ms_bmm:6.3f} ms | speedup={speedup:5.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-only", action="store_true")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required to run test_sparse_attn_split_gpu.py"
    ops = load_hy41_sm80_ops()
    assert hasattr(ops, "sparse_attention_split"), "_hy41_sm80_C missing sparse_attention_split"

    if not args.bench_only:
        test_s1_exact_parity(ops)
        test_fp64_parity_and_masks(ops)
        test_batch_size_invariance_and_determinism()
        test_cuda_graph_capture_and_replay()
    benchmark_vs_fallback()
    benchmark_split_counts()
    print("ALL GPU CHECKS PASSED")


if __name__ == "__main__":
    main()
