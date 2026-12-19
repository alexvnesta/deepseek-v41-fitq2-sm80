"""GPU test for _fitq_C against an independent NumPy reference (run inside the vLLM 0.35.0 container).

Usage (container):  VLLM_DSV41_FITQ_EXT=/w/_fitq_C.so python3 tests/test_kernel_gpu.py --model /m --layer 2
Checks:
  1. fork packer (_pack_fitq_layer_for_tp, TP=2 rank 0 and 1) + our kernel == fp64 reference built straight
     from manifest/layer files (decode §6, rotation §7, vLLM swiglu-limit), per rank and summed across ranks
  2. hybrid layer: hot ids map to -1 and contribute nothing
  3. CUDA-graph capture/replay and bit-determinism
  4. timing at M = 1, 16, 256, 2048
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
import os

A8 = os.environ.get("FITQ_KERNEL", "v2") != "v1"

D, I_FULL, TOPK, LIMIT = 5120, 2304, 6, 10.0


def load_fork_module(fork_dir: Path):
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

    def weights(self, local: int):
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
            Wt = rotated_weight(q, t["unit"], sr, t["code"])
            out.append(original_weight(Wt, unpack_signs(si, K), t["rot_in"], unpack_signs(os_, N), t["rot_out"]))
        self.cache[local] = tuple(out)
        return self.cache[local]

    def rotated(self, local: int):
        """Stored-basis weights and signs: (Wt, sig_in, rot_in, sig_out, rot_out) for gate_up and down."""
        key = ("rot", local)
        if key in self.cache:
            return self.cache[key]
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
        self.cache[key] = tuple(out)
        return self.cache[key]

    def expert_out_a8(self, x: np.ndarray, local: int, tp_rank: int, tp_size: int) -> np.ndarray:
        """FORMAT §9.2 A8 route: whole-vector amax for gate_up input, per-rank-segment amax for down input."""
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

    def expert_out(self, x: np.ndarray, local: int, tp_rank: int, tp_size: int) -> np.ndarray:
        Wgu, Wdn = self.weights(local)
        I_loc = I_FULL // tp_size
        i0, i1 = tp_rank * I_loc, (tp_rank + 1) * I_loc
        g = x @ Wgu[i0:i1].T
        u = x @ Wgu[I_FULL + i0:I_FULL + i1].T
        a = swiglu_limit(np.concatenate([g, u], axis=-1), LIMIT)
        return a @ Wdn[:, i0:i1].T


def run_kernel(ops, packed, x, ids, w, I_loc, ws, out=None):
    out = torch.empty_like(x) if out is None else out
    ops.fitq_moe_fused(x, ids, w, packed["ptrs"], packed["meta"], packed["units"], packed["expert_map"],
                       packed["shared_gu_sign"], packed["shared_gu_rot_in"], I_loc, LIMIT, out, ws,
                       packed["gu_code_id"], packed["dn_code_id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--fork", type=Path, default=ROOT.parent / "vllm-dsv41-fitq")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--hybrid-layer", type=int, default=36)
    ap.add_argument("--tokens", type=int, default=3)
    a = ap.parse_args()

    fork = load_fork_module(a.fork)
    ops = fork._load_fitq_ops()
    dev = torch.device("cuda", 0)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    results = {}

    for layer in (a.layer, a.hybrid_layer):
        ref = RefLayer(a.model, layer)
        n_fp4, n_fitq = int(ref.L["n_fp4"]), int(ref.L["n_fitq"])
        Kl = n_fp4 + n_fitq
        M = a.tokens
        x = (torch.randn(M, D, device=dev) * 0.5).to(torch.bfloat16)
        ids_np = np.stack([rng.choice(Kl, TOPK, replace=False) for _ in range(M)]).astype(np.int32)
        w_np = rng.dirichlet(np.ones(TOPK), size=M).astype(np.float32) * 1.5
        ids = torch.from_numpy(ids_np).to(dev)
        w = torch.from_numpy(w_np).to(dev)
        xf = x.float().cpu().numpy().astype(np.float64)

        full_kernel = np.zeros((M, D))
        full_ref = np.zeros((M, D))
        for rank in (0, 1):
            packed = fork._pack_fitq_layer_for_tp(ref.dir / "manifest.json", layer, rank, 2, D, I_FULL // 2, dev)
            ws = torch.empty((int(ops.fitq_moe_workspace_size(2048, D, I_FULL // 2, TOPK, n_fitq)),),
                             dtype=torch.int32, device=dev)
            out = run_kernel(ops, packed, x, ids, w, I_FULL // 2, ws).float().cpu().numpy()
            r = np.zeros((M, D))
            r16 = np.zeros((M, D))
            for mi in range(M):
                for k in range(TOPK):
                    gid = int(ids_np[mi, k])
                    if gid < n_fp4:
                        continue  # hot expert: Marlin's job, kernel must ignore it
                    r16[mi] += w_np[mi, k] * ref.expert_out(xf[mi:mi + 1], gid - n_fp4, rank, 2)[0]
                    if A8:
                        r[mi] += w_np[mi, k] * ref.expert_out_a8(xf[mi:mi + 1], gid - n_fp4, rank, 2)[0]
            if not A8:
                r = r16
            else:
                tax = float(np.linalg.norm(r - r16) / max(np.linalg.norm(r16), 1e-12))
                print(f"   A8 reference vs A16 reference (quantization tax): rel {tax:.2e}")
            rel = float(np.linalg.norm(out - r) / max(np.linalg.norm(r), 1e-12))
            cos = float((out * r).sum() / max(np.linalg.norm(out) * np.linalg.norm(r), 1e-12))
            print(f"layer {layer} (n_fp4={n_fp4}) TP2 rank {rank}: rel_err {rel:.2e}  cosine {cos:.6f}")
            results[f"L{layer}_r{rank}"] = (rel, cos)
            full_kernel += out
            full_ref += r16
        # cross-rank sum vs full (non-TP) A16 reference
        fr = np.zeros((M, D))
        for mi in range(M):
            for k in range(TOPK):
                gid = int(ids_np[mi, k])
                if gid >= n_fp4:
                    fr[mi] += w_np[mi, k] * ref.expert_out(xf[mi:mi + 1], gid - n_fp4, 0, 1)[0]
        rel_full = float(np.linalg.norm(full_kernel - fr) / max(np.linalg.norm(fr), 1e-12))
        print(f"layer {layer}: rank0+rank1 vs unsplit A16 reference rel_err {rel_full:.2e}")
        results[f"L{layer}_full"] = rel_full

    # determinism + CUDA graph + timing on the pure layer, rank 0
    packed = fork._pack_fitq_layer_for_tp(RefLayer(a.model, a.layer).dir / "manifest.json", a.layer, 0, 2, D, I_FULL // 2, dev)
    n_fitq = int(packed["n_fitq"])
    ws = torch.empty((int(ops.fitq_moe_workspace_size(2048, D, I_FULL // 2, TOPK, n_fitq)),), dtype=torch.int32, device=dev)
    for M in (1, 16, 256, 2048):
        x = (torch.randn(M, D, device=dev) * 0.5).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(n_fitq, device=dev)[:TOPK] for _ in range(M)]).to(torch.int32)
        w = torch.softmax(torch.randn(M, TOPK, device=dev), -1)
        o1 = run_kernel(ops, packed, x, ids, w, I_FULL // 2, ws)
        o2 = run_kernel(ops, packed, x, ids, w, I_FULL // 2, ws)
        det = bool(torch.equal(o1, o2))
        out = torch.empty_like(x)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            run_kernel(ops, packed, x, ids, w, I_FULL // 2, ws, out)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            run_kernel(ops, packed, x, ids, w, I_FULL // 2, ws, out)
        g.replay()
        torch.cuda.synchronize()
        graph_ok = bool(torch.equal(out, o1))
        n = 20 if M <= 256 else 5
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            g.replay()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / n * 1e3
        print(f"M={M:5d}: deterministic {det}  graph_replay_equal {graph_ok}  {ms:.3f} ms/layer (one TP rank)")
        results[f"M{M}"] = (det, graph_ok, ms)

    ok = all(v[0] < 1e-2 and v[1] > 0.9999 for k, v in results.items() if k.endswith(("_r0", "_r1")))
    ok &= all(v < (5e-2 if A8 else 2e-2) for k, v in results.items() if k.endswith("_full"))
    ok &= all(v[0] and v[1] for k, v in results.items() if k.startswith("M"))
    print("kernel path:", "v2 A8/dp4a" if A8 else "v1 fp32")
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
