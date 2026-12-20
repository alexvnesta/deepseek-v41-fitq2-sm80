#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""GPU parity and timing of the grouped FP8 `wo_a` (`-sw4` item S1, dsv41_wo_a_fp8.py).

Runs on one free A100 inside the `-sw4` image (production stopped), about a minute:

  python3 test_wo_a_fp8_gpu.py --model-dir /m --out /out/sw4-gpu-wo-a.json

Checks (the last line is PASS or FAIL, and the exit status follows it):

 A. decode, exhaustive: every E4M3 code x every E8M0 scale code the module admits; the
    scratch dequantization (asm and lut) equals `dequant_mxfp8_to_bf16` bit for bit.
 B. real weights: rank 0's `wo_a` of several checkpoint layers, same comparison.
 C. the GEMM at T in {1, 6, 12, 24, 48, 64, 65, 256, 1024} on real shapes (G=4, R=1024,
    D=4096) against an FP64 reference: no NaN/Inf, guard rows around the output intact,
    every element within 1 BF16 ulp plus the FP32 accumulation bound K * 2^-24 * sum|x w|.
    The share of elements within 1 ulp and the largest error are reported for the kernel
    and for the shipped `torch.bmm`, which is under the same FP32 limits.
 D. `project`: steps above the row limit equal the shipped projection bit for bit (phases
    A and B); steps at or below it are the kernel's output.
 E. `process_weights` with the image's emulation kernel as the shipped method: phase B
    leaves the FP8 codes as the weight and frees the BF16 copy; a corrupted weight is
    refused and stays on BF16.
 F. timing, eager and as CUDA graph replays of 43 calls over distinct weights: the shipped
    `bmm`, the FP8 kernel, and dequantize + `bmm`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROWS = (1, 6, 12, 24, 48, 64, 65, 256, 1024)
G, R, D = 4, 1024, 4096
results: dict = {"checks": [], "failed": 0}


def check(name: str, ok: bool, detail: str = "") -> bool:
    results["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    results["failed"] += 0 if ok else 1
    print(f"[{'ok' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)
    return bool(ok)


def shipped_dequant(codes_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    try:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
        )
    except Exception:  # noqa: BLE001
        def dequant_mxfp8_to_bf16(x, scales):
            xf = x.to(torch.float32).view(*x.shape[:-1], x.shape[-1] // 32, 32)
            d = torch.exp2(scales.to(torch.float32) - 127.0)
            return (xf * d.unsqueeze(-1)).view(*x.shape).to(torch.bfloat16)
        results["dequant_reference"] = "local copy of dequant_mxfp8_to_bf16"
    return dequant_mxfp8_to_bf16(codes_u8.view(torch.float8_e4m3fn), scales_u8)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def read_tensor(model_dir: str, name: str) -> np.ndarray | None:
    for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        if not os.path.isfile(path):
            continue  # the Engram shards are symlinks to a volume this container does not mount
        with open(path, "rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(hlen))
            meta = header.get(name)
            if meta is None:
                continue
            begin, end = meta["data_offsets"]
            fh.seek(8 + hlen + begin)
            data = np.frombuffer(fh.read(end - begin), dtype=np.uint8)
            return data.reshape(meta["shape"])
    return None


def real_wo_a(model_dir: str, layer: int, device) -> tuple[torch.Tensor, torch.Tensor] | None:
    w = read_tensor(model_dir, f"layers.{layer}.attn.wo_a.weight")
    s = read_tensor(model_dir, f"layers.{layer}.attn.wo_a.scale")
    if w is None or s is None:
        return None
    n = G * R  # rank 0 of TP=2
    codes = torch.from_numpy(w[:n].copy()).to(device)
    scales = torch.from_numpy(s.copy()).to(device)
    scales = scales.repeat_interleave(w.shape[0] // s.shape[0], dim=0)[:n].contiguous()
    return codes, scales


def fp64_weight(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    w = codes.view(torch.float8_e4m3fn).to(torch.float32).to(torch.float64)
    f = torch.exp2(scales.to(torch.float64) - 127.0)
    return (w.view(w.shape[0], -1, 32) * f.unsqueeze(-1)).view(w.shape)


def error_report(out: torch.Tensor, ref: torch.Tensor, bound_sum: torch.Tensor, k: int) -> dict:
    """`out` BF16 against the FP64 `ref`; errors in units of the BF16 ulp at `ref`."""
    o = out.to(torch.float64)
    err = (o - ref).abs()
    exponent = torch.floor(torch.log2(ref.abs().clamp_min(2.0**-126)))
    ulp = torch.exp2(exponent - 7)
    in_ulps = err / ulp
    limit = ulp + k * 2.0**-24 * bound_sum
    return {
        "finite": bool(torch.isfinite(out.float()).all()),
        "share_correctly_rounded": float((in_ulps <= 0.5 + 1e-9).double().mean()),
        "share_within_1_ulp": float((in_ulps <= 1.0 + 1e-9).double().mean()),
        "max_error_ulps": float(in_ulps.max()),
        "within_bound": bool((err <= limit).all()),
        "max_error_over_bound": float((err / limit).max()),
    }


def shipped_bmm(x: torch.Tensor, weight_bf16: torch.Tensor) -> torch.Tensor:
    t = x.shape[0]
    o = x.view(t, G, -1).transpose(0, 1)
    z = torch.bmm(o, weight_bf16.view(G, R, -1).transpose(1, 2))
    return z.transpose(0, 1).reshape(t, -1)


def timed(fn, sync, reps: int) -> float:
    """Median microseconds of `fn()` (which launches work), synchronized per call batch."""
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
    ap.add_argument("--model-dir", default="/m")
    # The checkpoint names its decoder layers layers.0 .. layers.39.
    ap.add_argument("--layers", default="0,3,20,39")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="")
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(20261220)

    import dsv41_wo_a_fp8 as m

    results["torch"] = torch.__version__
    results["gpu"] = torch.cuda.get_device_name(device)
    results["module_defaults"] = {"MAX_ROWS": m.MAX_ROWS, "DEQUANT": m.DEQUANT,
                                  "WARMUP_ROWS": list(m.WARMUP_ROWS)}
    sync = lambda: torch.cuda.synchronize(device)  # noqa: E731

    # ---- A. exhaustive decode ----------------------------------------------------------
    n_a, k_a = 256, 4096
    col = (torch.arange(k_a, device=device) % 256).to(torch.uint8)
    col = torch.where((col & 0x7F) == 0x7F, torch.zeros_like(col), col)
    codes_a = col.repeat(n_a, 1).contiguous()
    span = m.MAX_SCALE_CODE - m.MIN_SCALE_CODE + 1
    row_scale = (m.MIN_SCALE_CODE + torch.arange(n_a, device=device) % span).to(torch.uint8)
    scales_a = row_scale[:, None].repeat(1, k_a // 32).contiguous()
    ref_a = shipped_dequant(codes_a, scales_a)
    for mode in ("asm", "lut"):
        try:
            out = m.dequant_to(codes_a, scales_a, torch.empty_like(ref_a), mode=mode)
            sync()
            diff = bits_equal(out, ref_a)
            check(f"A decode {mode}: all codes x scale codes {m.MIN_SCALE_CODE}..{m.MAX_SCALE_CODE}",
                  diff == 0, f"{diff} of {ref_a.numel()} elements differ")
        except Exception as exc:  # noqa: BLE001
            check(f"A decode {mode}", False, f"{type(exc).__name__}: {exc}"[:300])
    # Outside the admitted range (information: why the guard exists).
    all_scales = torch.arange(256, device=device, dtype=torch.uint8)[:, None].repeat(1, k_a // 32)
    ref_all = shipped_dequant(codes_a, all_scales.contiguous())
    try:
        out = m.dequant_to(codes_a, all_scales.contiguous(), torch.empty_like(ref_all), mode="asm")
        sync()
        bad_rows = (out.view(torch.int16) != ref_all.view(torch.int16)).any(dim=1).nonzero().flatten()
        results["asm_scale_codes_that_differ"] = bad_rows.tolist()
        print(f"[info] asm decode differs from the shipped dequantization at scale codes "
              f"{bad_rows.tolist()} (the module admits {m.MIN_SCALE_CODE}..{m.MAX_SCALE_CODE})")
        check("A guard: no admitted scale code differs",
              all(not (m.MIN_SCALE_CODE <= r <= m.MAX_SCALE_CODE) for r in bad_rows.tolist()))
    except Exception as exc:  # noqa: BLE001
        print(f"[info] full-range decode not run: {exc}")

    # ---- B. real weights ---------------------------------------------------------------
    weights = []
    for layer in [int(v) for v in args.layers.split(",") if v.strip()]:
        loaded = real_wo_a(args.model_dir, layer, device)
        if loaded is None:
            check(f"B layer {layer}: wo_a found in the checkpoint", False)
            continue
        codes, scales = loaded
        ref = shipped_dequant(codes, scales)
        low, high = int(scales.min()), int(scales.max())
        for mode in ("asm", "lut"):
            try:
                out = m.dequant_to(codes, scales, torch.empty_like(ref), mode=mode)
                sync()
                diff = bits_equal(out, ref)
                check(f"B layer {layer} {mode}: dequantized codes equal the shipped BF16 weight",
                      diff == 0, f"{diff} differ; scale codes {low}..{high}")
            except Exception as exc:  # noqa: BLE001
                check(f"B layer {layer} {mode}", False, f"{type(exc).__name__}: {exc}"[:300])
        weights.append((layer, codes, scales, ref))
    if not weights:
        print("FAIL (no real weights)")
        return 1
    results["real_layers"] = [w[0] for w in weights]

    # ---- C. GEMM parity ----------------------------------------------------------------
    results["gemm"] = {}
    _, codes, scales, w_bf16 = weights[min(1, len(weights) - 1)]
    w64 = fp64_weight(codes, scales)
    for t in ROWS:
        entry = {}
        for kind in ("normal", "mixed"):
            x = torch.randn(t, G, D, device=device, dtype=torch.float32)
            if kind == "mixed":
                scale = torch.tensor([1e-3, 1.0, 37.0, 1e3], device=device)[
                    torch.randint(0, 4, (t, G, 1), device=device)]
                x = x * scale
                x[:, :, ::7] = 0.0
            # The kernel input inside a larger buffer, the output between guard rows.
            xbuf = torch.full((t + 2, G, D), 3.0e4, device=device, dtype=torch.bfloat16)
            xbuf[1:t + 1] = x.to(torch.bfloat16)
            xk = xbuf[1:t + 1]
            obuf = torch.full((t + 2, G * R), -777.0, device=device, dtype=torch.bfloat16)
            out = m.wo_a_grouped(xk, codes, scales, out=obuf[1:t + 1])
            sync()
            guards_ok = bool((obuf[0] == -777.0).all() and (obuf[t + 1] == -777.0).all())
            again = m.wo_a_grouped(xk, codes, scales)
            sync()
            x64 = xk.to(torch.float64)
            ref = torch.einsum("tgd,grd->tgr", x64, w64.view(G, R, D)).reshape(t, G * R)
            bound = torch.einsum("tgd,grd->tgr", x64.abs(), w64.abs().view(G, R, D)).reshape(t, G * R)
            kernel = error_report(out, ref, bound, D)
            bmm = error_report(shipped_bmm(xk.reshape(t, -1), w_bf16), ref, bound, D)
            kernel["guard_rows_intact"] = guards_ok
            kernel["deterministic"] = bits_equal(out, again) == 0
            kernel["elements_equal_to_bmm"] = float(
                (out.view(torch.int16) == shipped_bmm(xk.reshape(t, -1), w_bf16).view(torch.int16))
                .double().mean())
            entry[kind] = {"kernel": kernel, "bmm": bmm}
            ok = (kernel["finite"] and guards_ok and kernel["within_bound"]
                  and kernel["deterministic"])
            check(f"C GEMM T={t} {kind}", ok,
                  f"kernel within 1 ulp {kernel['share_within_1_ulp']:.6f} max {kernel['max_error_ulps']:.2f} ulp"
                  f" | bmm within 1 ulp {bmm['share_within_1_ulp']:.6f} max {bmm['max_error_ulps']:.2f} ulp"
                  f" | equal to bmm {kernel['elements_equal_to_bmm']:.4f}")
            del x64, ref, bound
        results["gemm"][str(t)] = entry
    del w64

    # ---- D. project --------------------------------------------------------------------
    class Fake(torch.nn.Module):
        pass

    saved_rows = m.MAX_ROWS
    try:
        for phase, weight in (("A", w_bf16), ("B", codes.view(torch.float8_e4m3fn))):
            layer = Fake()
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer.dsv41_wo_a_codes, layer.dsv41_wo_a_scales = codes, scales
            m.MAX_ROWS = 64
            for t in (64, 65, 1024):
                a = torch.randn(t, G * D, device=device).to(torch.bfloat16)
                got = m.project(layer, a, G, R)
                sync()
                if t <= 64:
                    want = m.wo_a_grouped(a.view(t, G, D), codes, scales)
                else:
                    want = shipped_bmm(a, w_bf16)
                check(f"D project phase {phase} T={t} ({'kernel' if t <= 64 else 'shipped bmm, bit for bit'})",
                      bits_equal(got, want) == 0)
    finally:
        m.MAX_ROWS = saved_rows

    # ---- E. process_weights against the image's emulation kernel -----------------------
    try:
        from vllm.model_executor.kernels.linear.mxfp8.emulation import EmulationMxfp8LinearKernel
        from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import Mxfp8LinearLayerConfig

        def make_layer():
            layer = Fake()
            layer.weight = torch.nn.Parameter(codes.clone().view(torch.float8_e4m3fn),
                                              requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
            return layer

        kernel = EmulationMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(G * R, D), bmm_batch_size=G))
        saved_keep = m.KEEP_BF16
        m.scratch_for(codes)  # the one shared scratch is not part of a layer's footprint
        m.warmup(codes, scales, G)
        for keep in (False, True):
            m.KEEP_BF16 = keep
            layer = make_layer()
            ptr = layer.weight.data_ptr()
            sync()
            before = torch.cuda.memory_allocated(device)
            m.process_weights(layer, G, lambda: kernel.process_weights_after_loading(layer))
            sync()
            grown = torch.cuda.memory_allocated(device) - before
            if keep:
                ok = (layer.weight.dtype == torch.bfloat16 and m.adopted(layer)
                      and bits_equal(layer.weight.data, w_bf16) == 0)
                check("E phase A: BF16 weight kept, codes adopted", ok,
                      f"allocated +{grown / 2**20:.1f} MiB")
            else:
                ok = (layer.weight.element_size() == 1 and layer.weight.data_ptr() == ptr
                      and m.adopted(layer) and layer.dsv41_wo_a_codes.data_ptr() == ptr
                      and grown < 2**20)
                check("E phase B: weight is the loaded FP8 storage, BF16 copy freed", ok,
                      f"allocated +{grown / 2**20:.2f} MiB after load")
                got = m.project(layer, torch.ones(2000, G * D, device=device, dtype=torch.bfloat16), G, R)
                want = shipped_bmm(torch.ones(2000, G * D, device=device, dtype=torch.bfloat16), w_bf16)
                check("E phase B: large step on the scratch equals the shipped bmm",
                      bits_equal(got, want) == 0)
        m.KEEP_BF16 = False
        layer = make_layer()

        def corrupting():
            kernel.process_weights_after_loading(layer)
            layer.weight.data.view(torch.int16)[123, 456] ^= 1

        m.process_weights(layer, G, corrupting)
        check("E negative control: one flipped BF16 bit is refused, layer stays BF16",
              layer.weight.dtype == torch.bfloat16 and not m.adopted(layer))
        layer = make_layer()
        layer.weight_scale.data[5, 5] = 3
        m.process_weights(layer, G, lambda: kernel.process_weights_after_loading(layer))
        check("E negative control: a scale code outside the exact range is refused",
              layer.weight.dtype == torch.bfloat16 and not m.adopted(layer))
        m.KEEP_BF16 = saved_keep
    except ImportError as exc:
        check("E process_weights (needs vLLM importable)", False, str(exc)[:200])

    # ---- F. timing ---------------------------------------------------------------------
    calls = 43
    pool = [(c.clone(), s.clone(), w.clone()) for _, c, s, w in weights]
    while len(pool) < 8:
        c, s, w = pool[len(pool) % len(weights)]
        pool.append((c.clone(), s.clone(), w.clone()))
    scratch = torch.empty(G * R, D, device=device, dtype=torch.bfloat16)
    timing: dict = {}
    for t in ROWS:
        x = torch.randn(t, G * D, device=device).to(torch.bfloat16)
        xg = x.view(t, G, D)

        def run_bmm():
            for i in range(calls):
                shipped_bmm(x, pool[i % len(pool)][2])

        def run_kernel():
            for i in range(calls):
                c, s, _ = pool[i % len(pool)]
                m.wo_a_grouped(xg, c, s)

        def run_dequant(mode):
            def run():
                for i in range(calls):
                    c, s, _ = pool[i % len(pool)]
                    shipped_bmm(x, m.dequant_to(c, s, scratch, mode=mode))
            return run

        variants = {"bmm_bf16": run_bmm, "fp8_kernel": run_kernel,
                    "dequant_asm_bmm": run_dequant("asm"), "dequant_lut_bmm": run_dequant("lut")}
        row = {}
        for name, fn in variants.items():
            try:
                fn()
                sync()
                eager = timed(fn, sync, args.reps) / calls
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    fn()
                sync()
                replay = timed(graph.replay, sync, args.reps) / calls
                del graph
                row[name] = {"eager_us_per_call": round(eager, 2), "graph_us_per_call": round(replay, 2)}
            except Exception as exc:  # noqa: BLE001
                row[name] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        timing[str(t)] = row
        print(f"[time] T={t:5d} " + "  ".join(
            f"{k}={v.get('graph_us_per_call', 'err')}/{v.get('eager_us_per_call', 'err')}"
            for k, v in row.items()) + "  (graph/eager us per call)", flush=True)
    results["timing_us_per_call"] = timing
    results["timing_note"] = (f"{calls} calls over {len(pool)} distinct weights per sample, "
                              f"median of {args.reps}; graph = CUDA graph replay")

    verdict = "PASS" if results["failed"] == 0 else "FAIL"
    results["verdict"] = verdict
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
    print(verdict)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
