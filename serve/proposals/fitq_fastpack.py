# SPDX-License-Identifier: Apache-2.0
"""PROPOSAL (not deployed): zero-copy TP packer for FITQ cold-expert pools.

Drop-in replacement for the body of `_pack_fitq_layer_for_tp` in
`vllm/models/deepseek_v41/nvidia/fitq_moe.py` (ToyBox456 fork, patch file
`dsv41_fitq_moe.py`). It produces a byte-identical pool and identical
offsets / meta / units, but:

  * never materializes a full expert in Python: every byte range a TP rank
    needs is read with `os.preadv` straight into its final position in one
    reusable staging buffer (pinned when CUDA is available);
  * the only non-contiguous slice (the `down` stream column slice) goes
    through a small per-thread scratch buffer and one strided copy;
  * reads run on a thread pool (`preadv` and numpy block copies release the
    GIL), so both the NVMe and dm-crypt decryption are used in parallel;
  * one host->device copy per layer from the staging buffer.

The shipped packer does, per expert: read() -> bytes, frombuffer().copy(),
concatenate (TP slice), tobytes(), then per layer b"".join(...) and another
.copy() before the pageable H2D copy. That is roughly 4.5 full copies of the
117 GB of FITQ data per rank, each into freshly mmap'd (page-faulting)
memory, on one thread.

CLI (CPU only, read only):
    python3 fitq_fastpack.py verify --manifest <fitq_t3/manifest.json> \
        --ref <path to shipped fitq_moe.py> --layer 3 --tp-size 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np

FITQ_CODE_W = {
    "t2": (16, 32347),
    "t2p5": (20, 32347),
    "t3": (24, 32347),
    "t3p5": (28, 5376),
    "t4": (32, 7296),
    "t5": (40, 29312),
    "t6": (48, 28800),
}

SRC_LAYER = 0
SRC_SIGNS = 1


def _align16(n: int) -> int:
    return (n + 15) // 16 * 16


class LayerPlan:
    """Pool layout plus the list of file ranges that fill it."""

    __slots__ = (
        "n_fitq", "n_fp4", "pool_bytes", "offsets", "meta", "units",
        "contig", "strided", "pads", "shared_sign", "shared_gu_rot_in",
        "gu_code_id", "dn_code_id", "layer_file", "max_scratch",
    )


def build_plan(
    manifest: dict[str, Any],
    layer_idx: int,
    tp_rank: int,
    tp_size: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    code_id: Callable[[str], int],
) -> LayerPlan:
    l_meta = manifest["layers"][str(layer_idx)]
    n_fitq = int(l_meta["n_fitq"])
    assert n_fitq > 0
    I_loc = int(intermediate_size_per_partition)
    I_full = I_loc * tp_size
    D = int(hidden_size)
    assert I_loc % 16 == 0 and D % 16 == 0
    i0 = tp_rank * I_loc
    i1 = i0 + I_loc

    signs_tensors = manifest["signs_tensors"]
    gu_si_info = signs_tensors[l_meta["shared_gu_sign_in"]]
    shared_gu_rot_in = int(gu_si_info["block"])

    p = LayerPlan()
    p.n_fitq = n_fitq
    p.n_fp4 = int(l_meta["n_fp4"])
    p.layer_file = l_meta["file"]
    p.shared_sign = tuple(gu_si_info["parts"]["bits"])
    p.shared_gu_rot_in = shared_gu_rot_in
    p.offsets = np.zeros((n_fitq, 2, 4), dtype=np.int64)  # -2 == shared sign
    p.meta = np.zeros((n_fitq, 2, 6), dtype=np.int64)
    p.units = np.zeros((n_fitq, 2), dtype=np.float32)
    # Per expert: list of (src, src_off, nbytes, dst_off)
    p.contig = [[] for _ in range(n_fitq)]
    # Per expert: list of (src_off, dst_off, rows, full_row_b, col0_b, col_b)
    p.strided = [[] for _ in range(n_fitq)]
    p.pads = []
    p.max_scratch = 0
    cur = 0

    def reserve(n: int) -> int:
        nonlocal cur
        a = _align16(cur)
        if a != cur:
            p.pads.append((cur, a - cur))
        cur = a + n
        return a

    cid_gu: set[int] = set()
    cid_dn: set[int] = set()
    for e_idx, exp in enumerate(l_meta["experts"]):
        assert int(exp["local_cold_idx"]) == e_idx
        gu = exp["gate_up"]
        dn = exp["down"]
        gu_w, gu_c256 = FITQ_CODE_W[str(gu["code"])]
        dn_w, dn_c256 = FITQ_CODE_W[str(dn["code"])]
        gu_cid = int(code_id(str(gu["code"])))
        dn_cid = int(code_id(str(dn["code"])))
        cid_gu.add(gu_cid)
        cid_dn.add(dn_cid)
        gu_rot_in, gu_rot_out = int(gu["rot_in"]), int(gu["rot_out"])
        dn_rot_in, dn_rot_out = int(dn["rot_in"]), int(dn["rot_out"])
        assert gu_rot_in == shared_gu_rot_in
        if tp_size > 1:
            assert I_loc % gu_rot_out == 0 and I_loc % dn_rot_in == 0
            assert i0 % 32 == 0 and i1 % 32 == 0 and I_full % 32 == 0
        c = p.contig[e_idx]

        # ---- gate_up streams: [2*I_full/16, D/16, w] u32, row slices ----
        so, sl = gu["parts"]["streams"]
        row_b = (D // 16) * gu_w * 4
        assert sl == (2 * I_full // 16) * row_b
        if tp_size == 1:
            gu_w_off = reserve(sl)
            c.append((SRC_LAYER, so, sl, gu_w_off))
        else:
            n = (I_loc // 16) * row_b
            gu_w_off = reserve(2 * n)
            c.append((SRC_LAYER, so + (i0 // 16) * row_b, n, gu_w_off))
            c.append((SRC_LAYER, so + ((I_full + i0) // 16) * row_b, n, gu_w_off + n))

        # ---- gate_up s_row: fp16 [2*I_full] ----
        so, sl = gu["parts"]["s_row"]
        assert sl == 2 * I_full * 2
        if tp_size == 1:
            gu_sr_off = reserve(sl)
            c.append((SRC_LAYER, so, sl, gu_sr_off))
        else:
            n = I_loc * 2
            gu_sr_off = reserve(2 * n)
            c.append((SRC_LAYER, so + i0 * 2, n, gu_sr_off))
            c.append((SRC_LAYER, so + (I_full + i0) * 2, n, gu_sr_off + n))

        # ---- gate_up out_signs: u32 words over 2*I_full bits ----
        so, sl = gu["parts"]["out_signs"]
        if tp_size == 1:
            gu_os_off = reserve(sl)
            c.append((SRC_LAYER, so, sl, gu_os_off))
        else:
            n = (I_loc // 32) * 4
            gu_os_off = reserve(2 * n)
            c.append((SRC_LAYER, so + (i0 // 32) * 4, n, gu_os_off))
            c.append((SRC_LAYER, so + ((I_full + i0) // 32) * 4, n, gu_os_off + n))

        # ---- down streams: [D/16, I_full/16, w] u32, column slice ----
        so, sl = dn["parts"]["streams"]
        full_row_b = (I_full // 16) * dn_w * 4
        rows = D // 16
        assert sl == rows * full_row_b
        if tp_size == 1:
            dn_w_off = reserve(sl)
            c.append((SRC_LAYER, so, sl, dn_w_off))
        else:
            col_b = (I_loc // 16) * dn_w * 4
            col0_b = (i0 // 16) * dn_w * 4
            dn_w_off = reserve(rows * col_b)
            p.strided[e_idx].append((so, dn_w_off, rows, full_row_b, col0_b, col_b))
            p.max_scratch = max(p.max_scratch, sl)

        # ---- down s_row (full), sign_in (slice of signs.bin), out_signs ----
        so, sl = dn["parts"]["s_row"]
        assert sl == D * 2
        dn_sr_off = reserve(sl)
        c.append((SRC_LAYER, so, sl, dn_sr_off))

        si_off, si_len = signs_tensors[dn["sign_in"]]["parts"]["bits"]
        if tp_size == 1:
            dn_si_off = reserve(si_len)
            c.append((SRC_SIGNS, si_off, si_len, dn_si_off))
        else:
            n = (I_loc // 32) * 4
            dn_si_off = reserve(n)
            c.append((SRC_SIGNS, si_off + (i0 // 32) * 4, n, dn_si_off))

        so, sl = dn["parts"]["out_signs"]
        dn_os_off = reserve(sl)
        c.append((SRC_LAYER, so, sl, dn_os_off))

        p.offsets[e_idx, 0] = [gu_w_off, gu_sr_off, -2, gu_os_off]
        p.offsets[e_idx, 1] = [dn_w_off, dn_sr_off, dn_si_off, dn_os_off]
        p.meta[e_idx, 0] = [gu_cid, D, 2 * I_loc, gu_rot_in, gu_rot_out, gu_c256]
        p.meta[e_idx, 1] = [dn_cid, I_loc, D, dn_rot_in, dn_rot_out, dn_c256]
        p.units[e_idx, 0] = float(gu["unit"])
        p.units[e_idx, 1] = float(dn["unit"])

    p.pool_bytes = cur
    p.gu_code_id = next(iter(cid_gu)) if len(cid_gu) == 1 else -1
    p.dn_code_id = next(iter(cid_dn)) if len(cid_dn) == 1 else -1
    return p


def _pread_full(fd: int, mv: memoryview, off: int) -> None:
    done = 0
    n = len(mv)
    while done < n:
        got = os.preadv(fd, [mv[done:]], off + done)
        if got <= 0:
            raise IOError(f"FITQ short read at {off + done}: {got}")
        done += got


def fill_pool(
    plan: LayerPlan,
    fd_layer: int,
    fd_signs: int,
    staging: np.ndarray,
    threads: int = 8,
) -> None:
    """Fill `staging[:plan.pool_bytes]` (uint8, C-contiguous, writable)."""
    assert staging.dtype == np.uint8 and staging.size >= plan.pool_bytes
    mv = memoryview(staging)
    fds = (fd_layer, fd_signs)
    tls = threading.local()
    for off, n in plan.pads:
        staging[off : off + n] = 0

    def one(e_idx: int) -> None:
        for src, so, n, do in plan.contig[e_idx]:
            _pread_full(fds[src], mv[do : do + n], so)
        for so, do, rows, full_row_b, col0_b, col_b in plan.strided[e_idx]:
            scratch = getattr(tls, "scratch", None)
            if scratch is None or scratch.size < plan.max_scratch:
                scratch = tls.scratch = np.empty(plan.max_scratch, dtype=np.uint8)
            n = rows * full_row_b
            _pread_full(fd_layer, memoryview(scratch)[:n], so)
            src = scratch[:n].reshape(rows, full_row_b)[:, col0_b : col0_b + col_b]
            staging[do : do + rows * col_b].reshape(rows, col_b)[...] = src

    if threads <= 1:
        for e in range(plan.n_fitq):
            one(e)
        return
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for _ in ex.map(one, range(plan.n_fitq), chunksize=1):
            pass


# ---------------------------------------------------------------------------
# Proposed replacement body for `_pack_fitq_layer_for_tp` (real path only; the
# `is_dummy` branch of the shipped function stays as is).
# ---------------------------------------------------------------------------
_STAGING: dict[int, Any] = {}


def pack_fitq_layer_for_tp_fast(
    manifest_path: Path,
    manifest: dict[str, Any],
    layer_idx: int,
    tp_rank: int,
    tp_size: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    device,
    fitq_ops,
    threads: int | None = None,
) -> dict[str, Any]:
    import torch

    if threads is None:
        threads = int(os.environ.get("VLLM_DSV41_FITQ_PACK_THREADS", "8"))
    plan = build_plan(
        manifest, layer_idx, tp_rank, tp_size, hidden_size,
        intermediate_size_per_partition, fitq_ops.fitq_code_id,
    )
    fitq_dir = manifest_path.parent

    # One staging buffer per process, grown to the largest layer seen, pinned
    # when the target is CUDA. ~1.9 GiB at TP=2 for this checkpoint.
    st = _STAGING.get(0)
    if st is None or st.numel() < plan.pool_bytes:
        st = torch.empty((_align16(plan.pool_bytes) + 4096,), dtype=torch.uint8)
        if device.type == "cuda":
            st = st.pin_memory()
        _STAGING[0] = st
    staging_np = st.numpy()

    fd_l = os.open(fitq_dir / plan.layer_file, os.O_RDONLY)
    fd_s = os.open(fitq_dir / manifest["signs_file"], os.O_RDONLY)
    try:
        fill_pool(plan, fd_l, fd_s, staging_np, threads=threads)
        si_off, si_len = plan.shared_sign
        sign_np = np.empty(si_len // 4, dtype=np.int32)
        _pread_full(fd_s, memoryview(sign_np).cast("B"), si_off)
    finally:
        os.close(fd_l)
        os.close(fd_s)

    pool_gpu = torch.empty((plan.pool_bytes,), dtype=torch.uint8, device=device)
    pool_gpu.copy_(st[: plan.pool_bytes])  # synchronous: staging is reused
    shared_gu_sign = torch.from_numpy(sign_np).to(device)

    base_ptr = int(pool_gpu.data_ptr())
    ptrs = plan.offsets + base_ptr
    ptrs[plan.offsets == -2] = int(shared_gu_sign.data_ptr())
    emap = torch.cat(
        [
            torch.full((plan.n_fp4,), -1, dtype=torch.int32, device=device),
            torch.arange(plan.n_fitq, dtype=torch.int32, device=device),
        ]
    )
    return {
        "pool": pool_gpu,
        "shared_gu_sign": shared_gu_sign,
        "shared_gu_rot_in": plan.shared_gu_rot_in,
        "ptrs": torch.from_numpy(ptrs).to(device),
        "meta": torch.from_numpy(plan.meta).to(device),
        "units": torch.from_numpy(plan.units).to(device),
        "expert_map": emap,
        "gu_code_id": plan.gu_code_id,
        "dn_code_id": plan.dn_code_id,
        "n_fitq": plan.n_fitq,
    }


def release_staging() -> None:
    """Call once after the last layer (e.g. from the model's load_weights)."""
    _STAGING.clear()


# ---------------------------------------------------------------------------
# CPU-only verification against the shipped packer.
# ---------------------------------------------------------------------------
class _StubOps:
    _ids = {k: i for i, k in enumerate(FITQ_CODE_W)}

    @classmethod
    def fitq_code_id(cls, code: str) -> int:
        return cls._ids[code]


def _load_reference(ref_path: Path):
    """Exec the shipped fitq_moe.py with its vLLM imports stubbed out."""
    names = [
        "vllm", "vllm.config", "vllm.distributed", "vllm.logger",
        "vllm.model_executor", "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.mxfp4",
        "vllm.model_executor.layers.quantization.utils",
        "vllm.model_executor.layers.quantization.utils.quant_utils",
    ]
    saved = {n: sys.modules.get(n) for n in names}
    try:
        for n in names:
            m = types.ModuleType(n)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[n] = m
        sys.modules["vllm.config"].get_current_vllm_config = lambda: None
        d = sys.modules["vllm.distributed"]
        d.get_tensor_model_parallel_rank = lambda: 0
        d.get_tensor_model_parallel_world_size = lambda: 1

        class _Log:
            def __getattr__(self, _):
                return lambda *a, **k: None

        sys.modules["vllm.logger"].init_logger = lambda _n: _Log()
        cfg = sys.modules["vllm.model_executor.layers.fused_moe.config"]
        cfg.FusedMoEConfig = type("FusedMoEConfig", (), {})
        cfg.FusedMoEQuantConfig = type("FusedMoEQuantConfig", (), {})
        sys.modules[
            "vllm.model_executor.layers.fused_moe.fused_moe_method_base"
        ].FusedMoEMethodBase = type("FusedMoEMethodBase", (), {})
        q = sys.modules["vllm.model_executor.layers.quantization.mxfp4"]
        q.Mxfp4MoEMethod = type("Mxfp4MoEMethod", (), {})
        q.triton_weight = lambda *a, **k: None
        sys.modules[
            "vllm.model_executor.layers.quantization.utils.quant_utils"
        ].kMxfp8Dynamic = object()
        mod = types.ModuleType("fitq_moe_ref")
        mod.__file__ = str(ref_path)
        sys.modules["fitq_moe_ref"] = mod
        exec(compile(ref_path.read_text(), str(ref_path), "exec"), mod.__dict__)
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    mod._load_fitq_ops = lambda: _StubOps
    return mod


def _cmd_verify(a: argparse.Namespace) -> int:
    import torch

    torch.set_num_threads(1)
    manifest_path = Path(a.manifest)
    t0 = time.perf_counter()
    manifest = json.loads(manifest_path.read_text())
    t_manifest = time.perf_counter() - t0
    print(f"manifest_json_load_s={t_manifest:.2f}")
    D, I_loc = a.hidden, a.inter // a.tp_size
    dev = torch.device("cpu")
    ok_all = True
    ranks = [int(r) for r in a.ranks.split(",")]

    plans = {}
    for r in ranks:
        t0 = time.perf_counter()
        plans[r] = build_plan(manifest, a.layer, r, a.tp_size, D, I_loc,
                              _StubOps.fitq_code_id)
        print(f"rank={r} plan_s={time.perf_counter() - t0:.3f} "
              f"pool_bytes={plans[r].pool_bytes} n_fitq={plans[r].n_fitq}")

    max_pool = max(p.pool_bytes for p in plans.values())
    staging = np.empty(_align16(max_pool) + 4096, dtype=np.uint8)
    staging[:] = 0xA5  # pre-fault and poison so stale bytes would be caught
    fitq_dir = manifest_path.parent
    fd_s = os.open(fitq_dir / manifest["signs_file"], os.O_RDONLY)
    fd_l = os.open(fitq_dir / plans[ranks[0]].layer_file, os.O_RDONLY)
    file_bytes = os.fstat(fd_l).st_size

    if a.prewarm:
        t0 = time.perf_counter()
        buf = bytearray(64 << 20)
        off = 0
        while True:
            got = os.preadv(fd_l, [buf], off)
            if got <= 0:
                break
            off += got
        dt = time.perf_counter() - t0
        print(f"prewarm_seq_read: {off / 1e9:.2f} GB in {dt:.2f}s "
              f"= {off / 1e9 / dt:.2f} GB/s")

    fast_times: dict[tuple[int, int], float] = {}
    fast_copy = {}
    for r in ranks:
        for th in [int(x) for x in a.threads.split(",")]:
            staging[: plans[r].pool_bytes] = 0xA5
            t0 = time.perf_counter()
            fill_pool(plans[r], fd_l, fd_s, staging, threads=th)
            fast_times[(r, th)] = time.perf_counter() - t0
            print(f"rank={r} fast_fill threads={th} "
                  f"s={fast_times[(r, th)]:.3f} "
                  f"({plans[r].pool_bytes / 1e9 / fast_times[(r, th)]:.2f} GB/s of pool)")
        fast_copy[r] = staging[: plans[r].pool_bytes].copy()

    if a.ref:
        ref = _load_reference(Path(a.ref))
        read_t = [0.0]
        orig_read = ref._read_part

        def timed_read(f, rel_off, length, dtype):
            t = time.perf_counter()
            out = orig_read(f, rel_off, length, dtype)
            read_t[0] += time.perf_counter() - t
            return out

        ref._read_part = timed_read
        for r in ranks:
            read_t[0] = 0.0
            t0 = time.perf_counter()
            out = ref._pack_fitq_layer_for_tp(
                manifest_path=manifest_path, layer_idx=a.layer, tp_rank=r,
                tp_size=a.tp_size, hidden_size=D,
                intermediate_size_per_partition=I_loc, device=dev,
            )
            t_ref = time.perf_counter() - t0
            pool = out["pool"].numpy()
            base = int(out["pool"].data_ptr())
            sptr = int(out["shared_gu_sign"].data_ptr())
            ptrs = out["ptrs"].numpy()
            offs = np.where(ptrs == sptr, -2, ptrs - base)
            p = plans[r]
            si_off, si_len = p.shared_sign
            sign_np = np.empty(si_len // 4, dtype=np.int32)
            _pread_full(fd_s, memoryview(sign_np).cast("B"), si_off)
            checks = {
                "pool_len": pool.size == p.pool_bytes,
                "pool_bytes": pool.size == p.pool_bytes
                and bool(np.array_equal(pool, fast_copy[r])),
                "offsets": bool(np.array_equal(offs, p.offsets)),
                "meta": bool(np.array_equal(out["meta"].numpy(), p.meta)),
                "units": bool(np.array_equal(out["units"].numpy(), p.units)),
                "shared_sign": bool(np.array_equal(out["shared_gu_sign"].numpy(), sign_np)),
                "rot_in": out["shared_gu_rot_in"] == p.shared_gu_rot_in,
                "code_ids": (out["gu_code_id"], out["dn_code_id"])
                == (p.gu_code_id, p.dn_code_id),
            }
            ok = all(checks.values())
            ok_all &= ok
            best = min(v for (rr, _), v in fast_times.items() if rr == r)
            print(f"rank={r} REF total_s={t_ref:.2f} read_part_s={read_t[0]:.2f} "
                  f"other_s={t_ref - read_t[0]:.2f} "
                  f"ms_per_expert={1e3 * t_ref / p.n_fitq:.1f} "
                  f"speedup_vs_best_fast={t_ref / best:.1f}x")
            print(f"rank={r} checks={checks} -> {'IDENTICAL' if ok else 'MISMATCH'}")
            del out, pool
    os.close(fd_l)
    os.close(fd_s)
    print(f"layer_file_bytes={file_bytes}")
    print("VERIFY_RESULT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--ref", default="")
    v.add_argument("--layer", type=int, default=3)
    v.add_argument("--tp-size", type=int, default=2)
    v.add_argument("--ranks", default="0,1")
    v.add_argument("--hidden", type=int, default=5120)
    v.add_argument("--inter", type=int, default=2304)
    v.add_argument("--threads", default="1,4,8")
    v.add_argument("--prewarm", action="store_true")
    v.set_defaults(fn=_cmd_verify)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
