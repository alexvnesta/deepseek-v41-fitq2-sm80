"""Cross-check the v3 fast path against the legacy general path (FITQ_KERNEL=v2) on identical inputs.

  dump:    VLLM_DSV41_FITQ_EXT=... [FITQ_KERNEL=v2] python3 tests/xcheck_paths.py --model /m --fork /fork --dump /cache/x_fast.npz
  compare: python3 tests/xcheck_paths.py --compare /cache/x_fast.npz /cache/x_v2.npz

Covers what the cached-oracle gate does not: prefill-class row tiles (rows > 8 per expert, 1..8 MMA token groups,
experts with more than 64 rows), split-K at M = 1..2, bf16 routing weights, and the hybrid layer at large M.
The two paths differ only by bf16 rounding of y (legacy) and float summation order: expect rel ~2e-3.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

D, I_FULL, TOPK, LIMIT = 5120, 2304, 6, 10.0
CASES = [  # (name, layer, M, expert pool size or 0 for all, weights dtype)
    ("M1", 2, 1, 0, "f32"), ("M2", 2, 2, 0, "f32"), ("M3", 2, 3, 0, "bf16"), ("M6", 2, 6, 0, "f32"),
    ("M16", 2, 16, 0, "f32"), ("M48", 2, 48, 0, "f32"), ("M64", 2, 64, 0, "f32"), ("M65", 2, 65, 0, "bf16"),
    ("M65p12", 2, 65, 12, "f32"), ("M256", 2, 256, 0, "f32"), ("M512p40", 2, 512, 40, "f32"),
    ("M700h", 36, 700, 0, "f32"), ("M2048", 2, 2048, 0, "f32"),
]


def load_fork(fork_dir: Path):
    spec = importlib.util.spec_from_file_location("dsv41_fitq_moe", fork_dir / "patches" / "dsv41_fitq_moe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dump(model: Path, fork_dir: Path, out_path: Path, rank: int):
    fork = load_fork(fork_dir)
    ops = fork._load_fitq_ops()
    dev = torch.device("cuda", 0)
    manifest = model / "fitq_t3" / "manifest.json"
    ws = torch.empty((int(ops.fitq_moe_workspace_size(2048, D, I_FULL // 2, TOPK, 312)),), dtype=torch.int32, device=dev)
    packed = {}
    payload = {}
    for name, layer, M, pool, wdt in CASES:
        if layer not in packed:
            packed[layer] = fork._pack_fitq_layer_for_tp(manifest, layer, rank, 2, D, I_FULL // 2, dev)
        pk = packed[layer]
        Kl = int(pk["expert_map"].numel())
        g = torch.Generator().manual_seed(1000 + M + 7 * pool)
        x = (torch.randn(M, D, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        n = pool if pool else Kl
        ids = torch.stack([torch.randperm(n, generator=g)[:TOPK] for _ in range(M)]).to(torch.int32)
        if pool:
            ids = ids + (Kl - n)  # the last `pool` experts (FITQ ones on the hybrid layer)
        w = torch.softmax(torch.randn(M, TOPK, generator=g), -1)
        w = w.to(torch.bfloat16 if wdt == "bf16" else torch.float32).to(dev)
        out = torch.empty_like(x)
        ops.fitq_moe_fused(x, ids.to(dev), w, pk["ptrs"], pk["meta"], pk["units"], pk["expert_map"],
                           pk["shared_gu_sign"], pk["shared_gu_rot_in"], I_FULL // 2, LIMIT, out, ws,
                           pk["gu_code_id"], pk["dn_code_id"])
        o = out.float().cpu().numpy()
        assert np.isfinite(o).all(), name
        payload[name] = o
        print(f"{name:8s} norm={np.linalg.norm(o):.4f}")
    np.savez(out_path, **payload)
    print("wrote", out_path)


def compare(a_path: Path, b_path: Path, tol: float):
    a, b = np.load(a_path), np.load(b_path)
    ok = True
    for name in a.files:
        x, y = a[name].astype(np.float64), b[name].astype(np.float64)
        rel = float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-12))
        rows = np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-12)
        good = rel < tol and float(rows.max()) < 2 * tol
        ok &= good
        print(f"{name:8s} rel={rel:.3e} worst_row={rows.max():.3e} {'PASS' if good else 'FAIL'}")
    print("XCHECK:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path)
    ap.add_argument("--fork", type=Path)
    ap.add_argument("--dump", type=Path)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--compare", type=Path, nargs=2)
    ap.add_argument("--tol", type=float, default=4e-3)
    a = ap.parse_args()
    if a.compare:
        compare(a.compare[0], a.compare[1], a.tol)
    else:
        dump(a.model, a.fork, a.dump, a.rank)
