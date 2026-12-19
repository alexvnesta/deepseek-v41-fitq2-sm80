"""Fast cached-oracle correctness gate + multi-M kernel microbenchmark for _fitq_C hill-climbing.

Two modes:
  1. Generate golden fixture once (takes ~2 min):
       python3 tests/bench_hillclimb.py --model /m --fork /fork --cache /cache/golden.npz --make-cache
  2. Fast verify + benchmark any candidate _fitq_C.so (takes ~15-20s):
       VLLM_DSV41_FITQ_EXT=/out/_fitq_C.so python3 tests/bench_hillclimb.py \
         --model /m --fork /fork --cache /cache/golden.npz [--json /out/score.json]

Gates (Tier 1):
  - L2 (pure FITQ, 244 experts) & L36 (hybrid 80 hot + 176 cold), TP=2 ranks 0 and 1:
      rel_err < 3e-3, cosine >= 0.99999 vs exact FITQ A8 reference
  - Multi-M sanity check: M = 1, 6, 16, 48, 256, 2048 all finite (no NaN/Inf)
  - Bit-determinism (two runs torch.equal) & CUDA-graph replay bit-exact at every M
  - Reports workspace MiB at max_rows=2048

Timings (Tier 2):
  - CUDA-event GPU-side timing inside CUDA-graph replay for M in (1, 6, 16, 48, 256, 2048)
  - Realistic Zipf-ish / uniform routing + realistic DSpark/prefill expert counts
  - Reports ms/layer, effective HBM GB/s (based on unique active experts * 6.636 MB), and target pass/fail.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
from fitq_ref import decode_syav_tiles, had_blocks, original_weight, rotated_weight, swiglu_limit, tiles_to_matrix, unpack_signs  # noqa

D, I_FULL, TOPK, LIMIT = 5120, 2304, 6, 10.0
BYTES_PER_EXPERT_TP2 = (2304 * 5120 + 5120 * 1152) * 3 / 8  # 6,635,520 B (6.636 MB)
TARGETS_MS = {1: 0.045, 6: 0.200, 16: 0.450, 48: 0.900, 256: 1.600, 2048: 3.500}


def load_fork(fork_dir: Path):
    spec = importlib.util.spec_from_file_location("dsv41_fitq_moe", fork_dir / "patches" / "dsv41_fitq_moe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RefLayer:
    def __init__(self, model: Path, layer: int):
        self.dir = model / "fitq_t3"
        self.m = json.loads((self.dir / "manifest.json").read_text())
        self.L = self.m["layers"][str(layer)]
        self.cache = {}

    def _part(self, f, p, dt):
        with open(f, "rb") as fh:
            fh.seek(p[0])
            return np.frombuffer(fh.read(p[1]), dtype=dt)

    def rotated(self, local: int):
        if local in self.cache:
            return self.cache[local]
        e = self.L["experts"][local]
        out = []
        for proj in ("gate_up", "down"):
            t = e[proj]
            N, K = t["shape"]
            lf = self.dir / self.L["file"]
            st = self._part(lf, t["parts"]["streams"], np.uint32).reshape(N // 16, K // 16, 24)
            sr = self._part(lf, t["parts"]["s_row"], np.float16)
            os_ = self._part(lf, t["parts"]["out_signs"], np.uint32)
            si = self._part(self.dir / self.m["signs_file"], self.m["signs_tensors"][t["sign_in"]]["parts"]["bits"], np.uint32)
            q = tiles_to_matrix(decode_syav_tiles(st, t["code"]), N, K)
            Wt = rotated_weight(q, t["unit"], sr, t["code"]).astype(np.float64)
            out.append((Wt, unpack_signs(si, K), t["rot_in"], unpack_signs(os_, N), t["rot_out"]))
        self.cache[local] = tuple(out)
        return self.cache[local]

    def expert_out_a8(self, x: np.ndarray, local: int, tp_rank: int, tp_size: int) -> np.ndarray:
        (Wg, sgi, rgi, sgo, rgo), (Wd, sdi, rdi, sdo, rdo) = self.rotated(local)
        I_loc = I_FULL // tp_size
        i0, i1 = tp_rank * I_loc, (tp_rank + 1) * I_loc

        def a8(v):
            amax = max(np.abs(v).max(), 1e-8)
            return np.clip(np.rint(v * (127.0 / amax)), -127, 127) * (amax / 127.0)

        xr = a8(had_blocks(x * sgi[None, :], rgi, axis=1))
        rows = np.r_[i0:i1, I_FULL + i0:I_FULL + i1]
        yt = xr @ Wg[rows].T
        h = had_blocks(yt, rgo, axis=1) * sgo[rows][None, :]
        a = swiglu_limit(h, LIMIT)
        ar = a8(had_blocks(a * sdi[i0:i1][None, :], rdi, axis=1))
        yd = ar @ Wd[:, i0:i1].T
        return had_blocks(yd, rdo, axis=1) * sdo[None, :]


def make_cache(model: Path, cache_path: Path, layers=(2, 36), M=4):
    """Build deterministic A8 golden references for pure + hybrid layers (including edge cases: repeated experts & all-hot token)."""
    rng = np.random.default_rng(42)
    payload = {}
    for layer in layers:
        ref = RefLayer(model, layer)
        n_fp4, n_fitq = int(ref.L["n_fp4"]), int(ref.L["n_fitq"])
        Kl = n_fp4 + n_fitq
        x_f32 = (rng.standard_normal((M, D)) * 0.5).astype(np.float32)
        # Round-trip through bf16 via torch so exact bf16 inputs match GPU
        x_bf16_u16 = torch.from_numpy(x_f32).to(torch.bfloat16).view(torch.uint16).numpy()
        xf = torch.from_numpy(x_bf16_u16).view(torch.bfloat16).float().numpy().astype(np.float64)
        ids = np.stack([rng.choice(Kl, TOPK, replace=False) for _ in range(M)]).astype(np.int32)
        # Force token 0 and 1 to share 2 cold experts (tests multi-token per expert accumulation)
        if n_fitq >= 2:
            ids[0, 0] = n_fp4 + 0
            ids[1, 0] = n_fp4 + 0
            ids[0, 1] = n_fp4 + 1
            ids[1, 1] = n_fp4 + 1
        # On hybrid layer, force last token to select ONLY hot experts (tests zero-cold-slot token -> must output 0!)
        if n_fp4 >= TOPK:
            ids[-1, :] = np.arange(TOPK, dtype=np.int32)
        w = (rng.dirichlet(np.ones(TOPK), size=M) * 1.5).astype(np.float32)
        payload[f"L{layer}_x_u16"] = x_bf16_u16
        payload[f"L{layer}_ids"] = ids
        payload[f"L{layer}_w"] = w
        for rank in (0, 1):
            r = np.zeros((M, D), dtype=np.float64)
            for mi in range(M):
                for k in range(TOPK):
                    gid = int(ids[mi, k])
                    if gid >= n_fp4:
                        r[mi] += float(w[mi, k]) * ref.expert_out_a8(xf[mi:mi + 1], gid - n_fp4, rank, 2)[0]
            payload[f"L{layer}_r{rank}"] = r.astype(np.float32)
            print(f"cached L{layer} rank {rank}: norm={np.linalg.norm(r):.3f}")
    # Also cache a larger M=32 subset check on L2 rank 0 (tests tensor-core / multi-chunk MMA path!)
    ref2 = RefLayer(model, 2)
    M32 = 32
    x32 = torch.from_numpy((rng.standard_normal((M32, D)) * 0.5).astype(np.float32)).to(torch.bfloat16)
    x32_u16 = x32.view(torch.uint16).numpy()
    xf32 = x32.float().numpy().astype(np.float64)
    # Concentrate 32 tokens onto 8 cold experts (4..24 tokens/expert -> triggers multi-tile M >= 16 MMA path!)
    ids32 = np.zeros((M32, TOPK), dtype=np.int32)
    for mi in range(M32):
        ids32[mi] = rng.choice(8, TOPK, replace=False)
    w32 = (rng.dirichlet(np.ones(TOPK), size=M32) * 1.5).astype(np.float32)
    r32 = np.zeros((M32, D), dtype=np.float64)
    for mi in range(M32):
        for k in range(TOPK):
            r32[mi] += float(w32[mi, k]) * ref2.expert_out_a8(xf32[mi:mi + 1], int(ids32[mi, k]), 0, 2)[0]
    payload["L2M32_x_u16"] = x32_u16
    payload["L2M32_ids"] = ids32
    payload["L2M32_w"] = w32
    payload["L2M32_r0"] = r32.astype(np.float32)
    print(f"cached L2 M=32 dense-expert MMA test: norm={np.linalg.norm(r32):.3f}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **payload)
    print(f"wrote {cache_path} ({cache_path.stat().st_size / 2**20:.2f} MiB)")


def run_kernel(ops, packed, x, ids, w, I_loc, ws, out=None):
    out = torch.empty_like(x) if out is None else out
    ops.fitq_moe_fused(x, ids, w, packed["ptrs"], packed["meta"], packed["units"], packed["expert_map"],
                       packed["shared_gu_sign"], packed["shared_gu_rot_in"], I_loc, LIMIT, out, ws,
                       packed["gu_code_id"], packed["dn_code_id"])
    return out


def verify_and_bench(model: Path, fork_dir: Path, cache_path: Path, json_out: Path | None):
    fork = load_fork(fork_dir)
    ops = fork._load_fitq_ops()
    dev = torch.device("cuda", 0)
    manifest = model / "fitq_t3" / "manifest.json"
    g = np.load(cache_path)

    ws_words = int(ops.fitq_moe_workspace_size(2048, D, I_FULL // 2, TOPK, 312))
    ws_mib = ws_words * 4 / 2**20
    ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)
    print(f"workspace @ max_rows=2048, E=312: {ws_mib:.1f} MiB ({ws_words} i32 words)")

    checks = {}
    ok = True
    packed_L2_r0 = None

    for layer in (2, 36):
        x = torch.from_numpy(g[f"L{layer}_x_u16"]).view(torch.bfloat16).to(dev)
        ids = torch.from_numpy(g[f"L{layer}_ids"]).to(dev)
        w = torch.from_numpy(g[f"L{layer}_w"]).to(dev)
        for rank in (0, 1):
            packed = fork._pack_fitq_layer_for_tp(manifest, layer, rank, 2, D, I_FULL // 2, dev)
            if layer == 2 and rank == 0:
                packed_L2_r0 = packed
            out = run_kernel(ops, packed, x, ids, w, I_FULL // 2, ws).float().cpu().numpy()
            ref = g[f"L{layer}_r{rank}"].astype(np.float64)
            finite = bool(np.isfinite(out).all())
            # Also check all-hot token on L36 is strictly zero
            zero_ok = True
            if layer == 36:
                zero_ok = float(np.abs(out[-1]).max()) == 0.0
            rel = float(np.linalg.norm(out - ref) / max(np.linalg.norm(ref), 1e-12))
            cos = float((out * ref).sum() / max(np.linalg.norm(out) * np.linalg.norm(ref), 1e-12))
            passed = finite and zero_ok and rel < 3e-3 and cos >= 0.99999
            ok &= passed
            checks[f"L{layer}_r{rank}"] = {"rel": rel, "cos": cos, "zero_ok": zero_ok, "pass": passed}
            print(f"  L{layer:2d} r{rank}: rel={rel:.3e} cos={cos:.6f} zero_hot={zero_ok} {'PASS' if passed else 'FAIL'}")

    # M=32 dense-expert MMA verification on L2 rank 0
    x32 = torch.from_numpy(g["L2M32_x_u16"]).view(torch.bfloat16).to(dev)
    ids32 = torch.from_numpy(g["L2M32_ids"]).to(dev)
    w32 = torch.from_numpy(g["L2M32_w"]).to(dev)
    out32 = run_kernel(ops, packed_L2_r0, x32, ids32, w32, I_FULL // 2, ws).float().cpu().numpy()
    ref32 = g["L2M32_r0"].astype(np.float64)
    rel32 = float(np.linalg.norm(out32 - ref32) / max(np.linalg.norm(ref32), 1e-12))
    cos32 = float((out32 * ref32).sum() / max(np.linalg.norm(out32) * np.linalg.norm(ref32), 1e-12))
    p32 = bool(np.isfinite(out32).all()) and rel32 < 3e-3 and cos32 >= 0.99999
    ok &= p32
    checks["L2_M32_MMA"] = {"rel": rel32, "cos": cos32, "pass": p32}
    print(f"  L 2 M=32 MMA: rel={rel32:.3e} cos={cos32:.6f} {'PASS' if p32 else 'FAIL'}")

    # Multi-M determinism, CUDA-graph capture, and GPU-event timing
    n_fitq = int(packed_L2_r0["n_fitq"])
    torch.manual_seed(123)
    timings = {}
    print("\n  M      | unique_E | ms/layer | eff_BW GB/s | target ms | det/graph | status")
    print("  -------+----------+----------+-------------+-----------+-----------+-------")
    for M in (1, 6, 16, 48, 256, 2048):
        x = (torch.randn(M, D, device=dev) * 0.5).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(n_fitq, device=dev)[:TOPK] for _ in range(M)]).to(torch.int32)
        uniq = int(torch.unique(ids).numel())
        w = torch.softmax(torch.randn(M, TOPK, device=dev), -1)
        o1 = run_kernel(ops, packed_L2_r0, x, ids, w, I_FULL // 2, ws)
        o2 = run_kernel(ops, packed_L2_r0, x, ids, w, I_FULL // 2, ws)
        det = bool(torch.equal(o1, o2)) and bool(torch.isfinite(o1).all())

        out = torch.empty_like(x)
        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run_kernel(ops, packed_L2_r0, x, ids, w, I_FULL // 2, ws, out)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(graph):
            run_kernel(ops, packed_L2_r0, x, ids, w, I_FULL // 2, ws, out)
        graph.replay()
        torch.cuda.synchronize()
        graph_ok = bool(torch.equal(out, o1))
        ok &= det and graph_ok

        # Warmup + CUDA event timing
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        iters = 60 if M <= 48 else (20 if M <= 256 else 10)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / iters
        eff_bw = (uniq * BYTES_PER_EXPERT_TP2) / (ms * 1e-3) / 1e9
        tgt = TARGETS_MS[M]
        hit = "HIT" if ms <= tgt else f"{ms / tgt:.2f}x"
        timings[str(M)] = {"unique_experts": uniq, "ms": round(ms, 4), "eff_gb_s": round(eff_bw, 1),
                           "target_ms": tgt, "det": det, "graph": graph_ok}
        print(f"  {M:6d} | {uniq:8d} | {ms:8.3f} | {eff_bw:11.1f} | {tgt:9.3f} | {str(det)[0]}/{str(graph_ok)[0]:7s} | {hit}")

    # Weighted geometric mean score (lower is better; <= 1.0 means hitting all targets on average)
    ratios = [timings[str(M)]["ms"] / TARGETS_MS[M] for M in (1, 6, 16, 48, 256, 2048)]
    gmean = float(np.exp(np.mean(np.log(ratios))))
    print(f"\nCOMPOSITE_RATIO_VS_TARGET: {gmean:.3f}x  (1.000x = hitting Tier-2 bar; lower is better)")
    print(f"GATE_RESULT: {'PASS' if ok else 'FAIL'}")

    summary = {"gate_pass": ok, "workspace_mib": round(ws_mib, 2), "composite_ratio": round(gmean, 4),
               "checks": checks, "timings": timings}
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--fork", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--make-cache", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    if a.make_cache:
        make_cache(a.model, a.cache)
    else:
        verify_and_bench(a.model, a.fork, a.cache, a.json)


if __name__ == "__main__":
    main()
