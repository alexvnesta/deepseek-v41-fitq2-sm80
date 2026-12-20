#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Does the image's FP8 GEMV beat Marlin MXFP8 at decode sizes on an A100? (`-sw4` item S2)

Runs on one free A100 inside the `-sw4` image (production stopped):

  VLLM_MARLIN_USE_ATOMIC_ADD=1 python3 sm80_gemv_bench.py --out /out/sw4-gpu-gemv.json

For each dense MXFP8 shape of DeepSeek-V4.1-Flash at TP=2 it builds random MXFP8 weights
(4 distinct copies, used in turn), prepares them for Marlin with the image's own
`MarlinMxfp8LinearKernel` and packs them with `pack_for_gemv`, then times both at 1, 6, 12,
24 and 48 rows, eagerly and as CUDA graph replays (decode steps are graph replays; that
column decides). Both outputs are compared with an FP64 reference. A last section runs
the hybrid kernel of dsv41_gemv_hybrid.py and checks which path each row count takes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

SHAPES = {  # name: (N, K) per rank at TP=2
    "fused_wqa_wkv": (1792, 5120),
    "down_proj": (5120, 1152),
    "gate_up_proj": (2304, 5120),
    "wq_b": (16384, 1280),
    "wo_b": (5120, 4096),
    "indexer.wq_b": (None, None),  # filled from --indexer-wq-b when given
}
ROWS = (1, 6, 12, 24, 48)


class Layer(torch.nn.Module):
    pass


def make_layer(n: int, k: int, device) -> Layer:
    codes = torch.randint(0, 256, (n, k), dtype=torch.uint8, device=device)
    codes = torch.where((codes & 0x7F) >= 0x78, codes & 0x87, codes)  # no NaN, modest values
    blocks = torch.randint(116, 128, (n // 32, k // 32), dtype=torch.uint8, device=device)
    layer = Layer()
    layer.weight = torch.nn.Parameter(codes.view(torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(
        blocks.repeat_interleave(32, dim=0).contiguous(), requires_grad=False)
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    return layer


def fp64_weight(layer: Layer) -> torch.Tensor:
    w = layer.weight.data.to(torch.float32).to(torch.float64)
    f = torch.exp2(layer.weight_scale.data.to(torch.float64) - 127.0)
    return (w.view(w.shape[0], -1, 32) * f.unsqueeze(-1)).view(w.shape)


def max_ulps(out: torch.Tensor, ref: torch.Tensor) -> float:
    err = (out.to(torch.float64) - ref).abs()
    ulp = torch.exp2(torch.floor(torch.log2(ref.abs().clamp_min(2.0**-126))) - 7)
    return float((err / ulp).max())


def timed(fn, sync, reps: int) -> float:
    samples = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--calls", type=int, default=43)
    ap.add_argument("--indexer-wq-b", default="", help="N,K of the indexer wq_b per rank")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(20261220)
    sync = lambda: torch.cuda.synchronize(device)  # noqa: E731

    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import Mxfp8LinearLayerConfig
    from vllm.models.deepseek_v41.nvidia.quantization import pack_for_gemv
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.gemv import mxfp8_gemv

    shapes = dict(SHAPES)
    if args.indexer_wq_b:
        n, k = (int(v) for v in args.indexer_wq_b.split(","))
        shapes["indexer.wq_b"] = (n, k)
    else:
        shapes.pop("indexer.wq_b")

    results: dict = {"gpu": torch.cuda.get_device_name(device), "shapes": {}, "failed": 0,
                     "note": f"{args.calls} calls over {args.copies} distinct weights per sample, "
                             f"median of {args.reps}; microseconds per call"}
    for name, (n, k) in shapes.items():
        entry: dict = {"shape": [n, k], "rows": {}}
        layers, packs, refs = [], [], []
        try:
            for _ in range(args.copies):
                layer = make_layer(n, k, device)
                refs.append(fp64_weight(layer) if not refs else None)
                packed = pack_for_gemv(layer.weight.data, layer.weight_scale.data)
                if packed is None:
                    raise RuntimeError("pack_for_gemv refused the weight")
                counters = torch.zeros(packed[0].shape[0], dtype=torch.int32, device=device)
                packs.append((*packed, counters))
                kernel = MarlinMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
                kernel.process_weights_after_loading(layer)
                layers.append((kernel, layer))
            entry["packed_mib_per_layer"] = round(
                (packs[0][0].numel() + 4 * packs[0][1].numel() + 4 * packs[0][2].numel()) / 2**20, 2)
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
            results["shapes"][name] = entry
            results["failed"] += 1
            print(f"[FAIL] {name}: {entry['error']}", flush=True)
            continue
        for rows in ROWS:
            x = torch.randn(rows, k, device=device).to(torch.bfloat16)
            ref = x.to(torch.float64) @ refs[0].T

            def run_marlin():
                for i in range(args.calls):
                    kern, lyr = layers[i % len(layers)]
                    kern.apply_weights(lyr, x)

            def run_gemv():
                for i in range(args.calls):
                    blocks, factors, counters = packs[i % len(packs)]
                    mxfp8_gemv(x, blocks, factors, counters=counters)

            row: dict = {}
            try:
                row["marlin_max_error_ulps"] = round(max_ulps(layers[0][0].apply_weights(layers[0][1], x), ref), 2)
                row["gemv_max_error_ulps"] = round(max_ulps(mxfp8_gemv(x, *packs[0][:2], counters=packs[0][2]), ref), 2)
                for label, fn in (("marlin", run_marlin), ("gemv", run_gemv)):
                    fn()
                    sync()
                    row[f"{label}_eager_us"] = round(timed(fn, sync, args.reps) / args.calls, 2)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        fn()
                    sync()
                    row[f"{label}_graph_us"] = round(timed(graph.replay, sync, args.reps) / args.calls, 2)
                    del graph
                row["gemv_over_marlin_graph"] = round(row["gemv_graph_us"] / row["marlin_graph_us"], 3)
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                results["failed"] += 1
            entry["rows"][str(rows)] = row
            print(f"[time] {name:14s} [{n},{k}] rows={rows:2d} " + json.dumps(row), flush=True)
        results["shapes"][name] = entry
        del layers, packs, refs
        torch.cuda.empty_cache()

    # The hybrid kernel of dsv41_gemv_hybrid.py: which path a step takes.
    try:
        import os

        os.environ.setdefault("VLLM_DSV41_SM80_GEMV_LAYERS", "fused_wqa_wkv")
        from vllm.models.deepseek_v41.nvidia import dsv41_gemv_hybrid as hybrid

        n, k = SHAPES["fused_wqa_wkv"]
        layer, plain = make_layer(n, k, device), None
        twin = Layer()
        twin.weight = torch.nn.Parameter(layer.weight.data.clone(), requires_grad=False)
        twin.weight_scale = torch.nn.Parameter(layer.weight_scale.data.clone(), requires_grad=False)
        twin.input_size_per_partition, twin.output_size_per_partition = k, n
        packed = pack_for_gemv(layer.weight.data, layer.weight_scale.data)
        kernel = MarlinMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
        kernel.__class__ = hybrid._hybrid_kernel_cls(MarlinMxfp8LinearKernel)
        kernel.process_weights_after_loading(layer)
        plain = MarlinMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
        plain.process_weights_after_loading(twin)
        checks = {}
        for rows in (1, hybrid.MAX_ROWS, hybrid.MAX_ROWS + 1, 300):
            x = torch.randn(rows, k, device=device).to(torch.bfloat16)
            got = kernel.apply_weights(layer, x)
            if rows <= hybrid.MAX_ROWS:
                want = mxfp8_gemv(x, packed[0], packed[1])
            else:
                want = plain.apply_weights(twin, x)
            sync()
            checks[str(rows)] = bool(torch.equal(got.view(torch.int16), want.view(torch.int16)))
        x3 = torch.randn(2, 3, k, device=device).to(torch.bfloat16)
        checks["3-D input goes to Marlin"] = bool(torch.equal(
            kernel.apply_weights(layer, x3).view(torch.int16),
            plain.apply_weights(twin, x3).view(torch.int16)))
        results["hybrid_paths"] = {"max_rows": hybrid.MAX_ROWS, "checks": checks,
                                   "stats": dict(hybrid._stats)}
        ok = all(checks.values()) and kernel.gemv is not None
        results["failed"] += 0 if ok else 1
        print(f"[{'ok' if ok else 'FAIL'}] hybrid kernel paths: {checks}", flush=True)
    except Exception as exc:  # noqa: BLE001
        results["hybrid_paths"] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
        results["failed"] += 1
        print(f"[FAIL] hybrid kernel: {results['hybrid_paths']['error']}", flush=True)

    results["verdict"] = "PASS" if results["failed"] == 0 else "FAIL"
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
    print(results["verdict"])
    return 0 if results["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
