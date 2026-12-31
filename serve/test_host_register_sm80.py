#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU unit tests + standalone GPU hardware probe for `patch_host_register_sm80.py`.

CPU-only unit tests (safe to run at any time with zero GPU access):
  CUDA_VISIBLE_DEVICES="" python3 -m pytest -q -p no:cacheprovider test_host_register_sm80.py
  python3 test_host_register_sm80.py --cpu-only

Standalone dual-GPU hardware probe (run ONLY when GPUs are idle, e.g. after A/B sweeps):
  python3 test_host_register_sm80.py --gpu [--size-mb 2048]
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import io
import mmap
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import patch_host_register_sm80 as phr  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers to load patched modules from an isolated temp copy of vLLM files
# ---------------------------------------------------------------------------


def _installed_vllm_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("vllm is not installed in this Python environment")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _copy_pristine_targets(tmp_path: Path) -> Path:
    installed = _installed_vllm_root()
    root = tmp_path / "vllm"
    for patch in phr.PATCHES:
        src = installed / patch.target
        backup = src.with_name(src.name + phr.BACKUP_SUFFIX)
        use = backup if backup.is_file() else src
        dst = root / patch.target
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(use, dst)
    return root


def _exec_module_from_path(name: str, path: Path, extra_globals: dict | None = None):
    source = path.read_text(encoding="utf-8")
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    if extra_globals:
        mod.__dict__.update(extra_globals)
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


# ---------------------------------------------------------------------------
# CPU-only pytest tests
# ---------------------------------------------------------------------------


def test_patch_apply_check_idempotent_and_revert(tmp_path):
    """Apply, check, re-apply (idempotent), refuse drift, and revert to pristine sha256."""
    root = _copy_pristine_targets(tmp_path)
    for patch in phr.PATCHES:
        assert phr.sha256_bytes((root / patch.target).read_bytes()) == patch.pristine_sha256

    assert phr.main(["--check", "--vllm-root", str(root)]) == 1
    assert phr.main(["--apply", "--vllm-root", str(root)]) == 0
    assert phr.main(["--check", "--vllm-root", str(root)]) == 0
    # Idempotent re-apply
    assert phr.main(["--apply", "--vllm-root", str(root)]) == 0
    assert phr.main(["--check", "--vllm-root", str(root)]) == 0

    for patch in phr.PATCHES:
        text = (root / patch.target).read_text(encoding="utf-8")
        assert phr.MARKER in text
        assert (root / patch.target).with_name(
            Path(patch.target).name + phr.BACKUP_SUFFIX
        ).is_file()

    # Revert restores exact pristine SHA-256 and deletes backups
    assert phr.main(["--revert", "--vllm-root", str(root)]) == 0
    assert phr.main(["--check", "--vllm-root", str(root)]) == 1
    for patch in phr.PATCHES:
        assert phr.sha256_bytes((root / patch.target).read_bytes()) == patch.pristine_sha256
        assert not (root / patch.target).with_name(
            Path(patch.target).name + phr.BACKUP_SUFFIX
        ).is_file()

    # Drift refuses apply unless --force is passed
    first = root / phr.PATCHES[0].target
    first.write_text(first.read_text(encoding="utf-8") + "\n# unrelated drift\n", encoding="utf-8")
    assert phr.main(["--apply", "--vllm-root", str(root)]) == 1
    assert phr.main(["--apply", "--force", "--vllm-root", str(root)]) == 0
    assert phr.main(["--check", "--vllm-root", str(root)]) == 0


def test_find_loaded_libraries_prefers_canonical_over_torchvision_mangled(tmp_path, monkeypatch):
    """Patched find_loaded_libraries puts nvidia/cu13/lib/libcudart.so.13 ahead of
    torchvision.libs/libcudart.3eda8113.so.13 even when torchvision maps at a lower VA."""
    root = _copy_pristine_targets(tmp_path)
    assert phr.main(["--apply", "--vllm-root", str(root)]) == 0

    # Extract find_loaded_libraries & find_loaded_library from patched system_utils.py
    sys_utils_path = root / "utils/system_utils.py"
    src = sys_utils_path.read_text(encoding="utf-8")
    idx = src.index("def find_loaded_libraries(")
    ns: dict = {}
    exec(compile(src[idx:], str(sys_utils_path), "exec"), ns)

    fake_maps = (
        "7a2500000000-7a25000b0000 r-xp 00000000 00:50 100 "
        "/usr/local/lib/python3.14/dist-packages/tilelang/libcudart_stub.so\n"
        "7a2510000000-7a25100c0000 r-xp 00000000 00:50 101 "
        "/usr/local/lib/python3.14/dist-packages/torchvision.libs/libcudart.3eda8113.so.13\n"
        "7a2520000000-7a25200c0000 r-xp 00000000 00:50 102 "
        "/usr/local/lib/python3.14/dist-packages/pynvvideocodec./libcudart-c64a25f3.so.12.3.101\n"
        "7a2650000000-7a26500c0000 r-xp 00000000 00:50 103 "
        "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/lib/libcudart.so.13\n"
        "7a26500c0000-7a26500d0000 r--p 000c0000 00:50 103 "
        "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/lib/libcudart.so.13\n"
    )

    real_open = open

    def _fake_open(path, *args, **kwargs):
        if str(path) == "/proc/self/maps":
            return io.StringIO(fake_maps)
        return real_open(path, *args, **kwargs)

    monkeypatch.setitem(ns, "open", _fake_open)

    libs = ns["find_loaded_libraries"]("libcudart")
    assert libs == [
        "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/lib/libcudart.so.13",
        "/usr/local/lib/python3.14/dist-packages/torchvision.libs/libcudart.3eda8113.so.13",
        "/usr/local/lib/python3.14/dist-packages/pynvvideocodec./libcudart-c64a25f3.so.12.3.101",
    ]
    assert ns["find_loaded_library"]("libcudart") == (
        "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/lib/libcudart.so.13"
    )

    # Mangled-only fallback still works if no canonical .so exists
    mangled_only = (
        "7a2510000000-7a25100c0000 r-xp 00000000 00:50 101 "
        "/opt/venv/lib/libcudart-deadbeef.so.12\n"
    )
    monkeypatch.setitem(
        ns,
        "open",
        lambda p, *a, **k: io.StringIO(mangled_only) if str(p) == "/proc/self/maps" else real_open(p, *a, **k),
    )
    assert ns["find_loaded_library"]("libcudart") == "/opt/venv/lib/libcudart-deadbeef.so.12"


def test_patched_host_register_syncs_device_and_retries_portable(tmp_path):
    """Patched host_register syncs cudaSetDevice, retries portable (flags=1) on code=1,
    drains cudaGetLastError, and logs error string on final failure."""
    root = _copy_pristine_targets(tmp_path)
    assert phr.main(["--apply", "--vllm-root", str(root)]) == 0

    calls: list[tuple] = []
    warnings: list[str] = []

    class FakeCudart:
        def __init__(self, mode: str):
            self.mode = mode
            self.lib = SimpleNamespace(_name="/nvidia/cu13/lib/libcudart.so.13")

        def cudaSetDevice(self, dev: int):
            calls.append(("set_device", dev))

        def cudaHostRegister(self, ptr: int, size: int, flags: int = 0) -> int:
            calls.append(("register", ptr, size, flags))
            if self.mode == "ok":
                return 0
            if self.mode == "portable_ok":
                return 0 if flags == 1 else 1
            return 1

        def cudaHostUnregister(self, ptr: int) -> int:
            calls.append(("unregister", ptr))
            return 0

        def cudaGetLastError(self) -> int:
            calls.append(("get_last_error",))
            return 0

        def cudaGetErrorString(self, code: int) -> str:
            return "invalid argument" if code == 1 else f"err-{code}"

    hr_mod = _exec_module_from_path("patched_host_register", root / "v1/kv_offload/cpu/host_register.py")
    hr_mod.current_platform = SimpleNamespace(is_cuda_alike=lambda: True, is_xpu=lambda: False)
    hr_mod.torch = SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: True, current_device=lambda: 1)
    )
    hr_mod.logger = SimpleNamespace(
        warning=lambda msg, *a, **k: warnings.append(msg % a if a else msg),
        info_once=lambda *a, **k: None,
    )

    # 1. Portable fallback recovers from code=1 with flags=0
    hr_mod._load_cudart = lambda: FakeCudart("portable_ok")
    assert hr_mod.host_register(0x100000, 4096) is True
    assert calls == [
        ("set_device", 1),
        ("register", 0x100000, 4096, 0),
        ("get_last_error",),
        ("register", 0x100000, 4096, 1),
    ]
    assert warnings == []

    # 2. Unregister syncs device too
    calls.clear()
    hr_mod.host_unregister(0x100000)
    assert calls == [("set_device", 1), ("unregister", 0x100000)]

    # 3. Persistent code=1 with log_failure=False stays silent (used on intermediate retries)
    calls.clear()
    warnings.clear()
    hr_mod._load_cudart = lambda: FakeCudart("always_fail")
    assert hr_mod.host_register(0x200000, 8192, log_failure=False) is False
    assert warnings == []

    # 4. Persistent code=1 with log_failure=True drains error and logs both rc0 and portable_code
    calls.clear()
    assert hr_mod.host_register(0x200000, 8192) is False
    assert calls == [
        ("set_device", 1),
        ("register", 0x200000, 8192, 0),
        ("get_last_error",),
        ("register", 0x200000, 8192, 1),
        ("get_last_error",),
    ]
    assert len(warnings) == 1
    assert "invalid argument" in warnings[0]
    assert "portable_code=1" in warnings[0]
    assert "dev=1" in warnings[0]
    assert "libcudart.so.13" in warnings[0]


def test_patched_pin_mmap_region_respects_segments_chunks_prefault_and_retry(tmp_path, monkeypatch):
    """Patched pin_mmap_region defaults to 32 MiB row-aligned segment-bounded chunks,
    retries 3x with 0.05s backoff + prefault, adaptively subdivides stubborn chunks into
    4 MiB sub-chunks, suppresses intermediate warnings, and rolls back cleanly on fatal error."""
    root = _copy_pristine_targets(tmp_path)
    assert phr.main(["--apply", "--vllm-root", str(root)]) == 0

    gw_path = root / "v1/kv_offload/cpu/gpu_worker.py"
    src = gw_path.read_text(encoding="utf-8")
    start = src.index("MAX_HOST_REGISTER_CHUNK_BYTES =")
    end = src.index("def _new_descriptor_buffers(")

    reg_calls: list[tuple[int, int, bool]] = []
    unreg_calls: list[int] = []
    prefault_calls: list[tuple[int, int]] = []
    sleep_calls: list[float] = []

    import time as _real_time
    from collections.abc import Callable, Iterator
    from typing import Any

    fake_time = SimpleNamespace(
        monotonic=_real_time.monotonic,
        sleep=lambda secs: sleep_calls.append(secs),
    )

    ns = {
        "time": fake_time,
        "Callable": Callable,
        "Iterator": Iterator,
        "SharedOffloadRegion": Any,
        "host_register": None,
        "host_unregister": lambda ptr: unreg_calls.append(ptr),
        "logger": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, debug=lambda *a, **k: None),
    }
    exec(compile(src[start:end], str(gw_path), "exec"), ns)
    pin_mmap_region = ns["pin_mmap_region"]

    # Two distinct 128 MiB /dev/shm segments (256 MiB total), row_stride = 1 MiB.
    # With default VLLM_SM80_HOST_REGISTER_CHUNK_MB=32 -> 8 x 32 MiB chunks (4 per segment).
    monkeypatch.delenv("VLLM_SM80_HOST_REGISTER_CHUNK_MB", raising=False)
    seg0 = ("/dev/shm/vllm_offload_test.mmap", 0, 128 << 20)
    seg1 = ("/dev/shm/vllm_offload_test.mmap.1", 128 << 20, 128 << 20)
    base_addr = 0x7000_0000_0000

    def _make_region():
        return SimpleNamespace(
            rank=0,
            _base=SimpleNamespace(data_ptr=lambda: base_addr),
            total_size_bytes=256 << 20,
            _row_stride=1 << 20,
            cpu_page_size=1 << 20,
            page_size=4096,
            _segments=[seg0, seg1],
            pinned_addresses=[],
            is_pinned=False,
            prefault=lambda off, sz: prefault_calls.append((off, sz)),
        )

    # Case 1: Chunk #2 fails 3 times at 32 MiB then succeeds on 4th attempt (3rd retry);
    #         Chunk #5 fails all 4 attempts at 32 MiB -> adaptively subdivides into 8 x 4 MiB
    #         sub-chunks and succeeds with zero final warnings!
    chunk2_fails = {"remaining": 3}

    def scenario_retry_and_subdivide(ptr: int, size: int, *, log_failure: bool = True) -> bool:
        reg_calls.append((ptr, size, log_failure))
        off = ptr - base_addr
        if off == (32 << 20) and size == (32 << 20) and chunk2_fails["remaining"] > 0:
            chunk2_fails["remaining"] -= 1
            return False
        if off == (128 << 20) and size == (32 << 20):
            # Force adaptive 4 MiB subdivision on first chunk of segment 1
            return False
        return True

    ns["host_register"] = scenario_retry_and_subdivide
    region = _make_region()
    pin_mmap_region(region, worker_slot_only=False)
    assert region.is_pinned is True
    # 7 x 32 MiB chunks + 8 x 4 MiB sub-chunks = 15 pinned addresses
    assert len(region.pinned_addresses) == 15
    assert unreg_calls == []
    # Every attempt stayed <= 32 MiB and never crossed the 128 MiB segment boundary
    for ptr, size, log_fail in reg_calls:
        off = ptr - base_addr
        assert size <= (32 << 20)
        in_seg0 = (0 <= off and off + size <= (128 << 20))
        in_seg1 = ((128 << 20) <= off and off + size <= (256 << 20))
        assert in_seg0 or in_seg1, f"chunk ({off}, {size}) crossed segment boundary!"
        # No warning should ever have been enabled during intermediate 32 MiB retries
        if size == (32 << 20):
            assert log_fail is False
    # Backoff sleeps: 3 retries on chunk #2 + 3 retries on failing 32 MiB chunk #5 = 6 sleeps of 0.05s
    assert sleep_calls == [0.05] * 6
    assert len(prefault_calls) == len(reg_calls)

    # Case 2: Persistent failure on sub-chunk #3 of subdivided chunk #2 rolls back BOTH
    #         chunk #1 (32 MiB) AND sub-chunks #1 and #2 (4 MiB each) in reverse order,
    #         and sets log_failure=True ONLY on the final 4th attempt of failing sub-chunk #3.
    reg_calls.clear()
    unreg_calls.clear()
    prefault_calls.clear()
    sleep_calls.clear()

    def fail_subchunk3(ptr: int, size: int, *, log_failure: bool = True) -> bool:
        reg_calls.append((ptr, size, log_failure))
        off = ptr - base_addr
        if off == (32 << 20) and size == (32 << 20):
            return False  # force subdivision of chunk #2
        if off == (40 << 20):
            return False  # sub-chunk #3 (32M + 8M) persistently fails
        return True

    ns["host_register"] = fail_subchunk3
    region2 = _make_region()
    pin_mmap_region(region2, worker_slot_only=False)
    assert region2.is_pinned is False
    assert region2.pinned_addresses == []
    assert unreg_calls == [
        base_addr + (36 << 20),  # sub-chunk #2
        base_addr + (32 << 20),  # sub-chunk #1
        base_addr,               # chunk #1
    ]
    sub3_attempts = [c for c in reg_calls if c[0] == base_addr + (40 << 20)]
    assert [c[2] for c in sub3_attempts] == [False, False, False, True]


def test_patched_tiering_spec_runs_barrier_without_unlinking_shm(tmp_path):
    """Patched TieringOffloadingSpec.create_worker calls _all_workers_barrier() AFTER
    SharedOffloadRegion() and BEFORE CPUOffloadingWorker(), leaving barrier=None on
    SharedOffloadRegion so /dev/shm file is NOT unlinked before EngineCore opens it."""
    root = _copy_pristine_targets(tmp_path)
    assert phr.main(["--apply", "--vllm-root", str(root)]) == 0

    spec_src = (root / "v1/kv_offload/tiering/spec.py").read_text(encoding="utf-8")
    cw_start = spec_src.index("    def create_worker(")
    cw_end = spec_src.index("    def _validate_canonical_refs(")
    cw_src = "\n".join(line[4:] for line in spec_src[cw_start:cw_end].splitlines())
    import ast as _ast

    for node in _ast.walk(_ast.parse(cw_src)):
        if isinstance(node, _ast.Call) and getattr(node.func, "id", None) == "SharedOffloadRegion":
            kw_names = [kw.arg for kw in node.keywords]
            assert "barrier" not in kw_names, f"must not pass barrier= to SharedOffloadRegion: {kw_names}"

    events: list[str] = []

    class FakeRegion:
        def __init__(self, **kwargs):
            assert "barrier" not in kwargs, "must not pass barrier= to SharedOffloadRegion"
            events.append(f"region:shard={kwargs.get('populate_shard')}")

        def cleanup(self):
            events.append("region:cleanup")

    class FakeWorker:
        def __init__(self, **kwargs):
            events.append("worker:init")

    def fake_barrier():
        events.append("barrier")

    ns = {
        "CanonicalKVCaches": object,
        "CPUOffloadingWorker": FakeWorker,
        "SharedOffloadRegion": FakeRegion,
        "REGION_SEGMENTS": 32,
        "_reject_workers_across_nodes": lambda: None,
        "_all_workers_barrier": fake_barrier,
    }
    exec(compile(cw_src, "tiering_spec_create_worker", "exec"), ns)

    dummy_self = SimpleNamespace(
        secondary_tier_configs=[],
        config=SimpleNamespace(
            parallel=SimpleNamespace(world_size=2, rank=1),
            canonical_layout=False,
        ),
        _engine_id="eng-1",
        num_chunks=100,
        blocks_per_chunk=1,
        replicated_layout=True,
        kv_bytes_per_chunk=118784,
        cpu_page_size_per_worker=118784,
        _replicated_prefault_shard=(1, 2),
    )
    ns["create_worker"](dummy_self, object())
    assert events == ["region:shard=(1, 2)", "barrier", "worker:init"]

    # If the barrier fails, worker_mmap.cleanup() runs cleanly before re-raising
    events.clear()

    def failing_barrier():
        events.append("barrier:err")
        raise RuntimeError("gloo barrier failed")

    ns["_all_workers_barrier"] = failing_barrier
    with pytest.raises(RuntimeError, match="gloo barrier failed"):
        ns["create_worker"](dummy_self, object())
    assert events == ["region:shard=(1, 2)", "barrier:err", "region:cleanup"]


# ---------------------------------------------------------------------------
# Standalone --gpu diagnostic probe (NEVER executed during --cpu-only / pytest)
# ---------------------------------------------------------------------------


def _gpu_probe_worker(
    rank: int,
    shm_path: str,
    size_bytes: int,
    so_path: str,
    chunk_bytes: int,
    use_barrier: bool,
    prefault_all: bool,
    sync_device: bool,
    flags: int,
    barrier,
    out_q,
) -> None:
    import torch

    torch.cuda.set_device(rank)
    _ = torch.empty(1, device=f"cuda:{rank}")
    lib = ctypes.CDLL(so_path)
    lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    lib.cudaHostRegister.restype = ctypes.c_int
    lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
    lib.cudaHostUnregister.restype = ctypes.c_int
    lib.cudaGetLastError.argtypes = []
    lib.cudaGetLastError.restype = ctypes.c_int
    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaSetDevice.restype = ctypes.c_int
    lib.cudaGetErrorString.argtypes = [ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p

    if sync_device:
        lib.cudaSetDevice(rank)

    fd = os.open(shm_path, os.O_RDWR)
    mm = mmap.mmap(fd, size_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    half = (size_bytes // 2) & ~4095
    madv_pop = getattr(mmap, "MADV_POPULATE_WRITE", 23)
    try:
        if rank == 0:
            mm.madvise(madv_pop, 0, half)
        else:
            mm.madvise(madv_pop, half, size_bytes - half)
        if use_barrier:
            barrier.wait()
        if prefault_all:
            mm.madvise(madv_pop, 0, size_bytes)
        pinned: list[int] = []
        rc = 0
        err_msg = "ok"
        for off in range(0, size_bytes, chunk_bytes):
            sz = min(chunk_bytes, size_bytes - off)
            rc = lib.cudaHostRegister(ctypes.c_void_p(base + off), sz, flags)
            if rc != 0:
                lib.cudaGetLastError()
                err_msg = lib.cudaGetErrorString(rc).decode("utf-8", errors="replace")
                break
            pinned.append(base + off)
        for addr in reversed(pinned):
            lib.cudaHostUnregister(ctypes.c_void_p(addr))
        out_q.put((rank, rc, err_msg, len(pinned)))
    finally:
        mm.close()
        os.close(fd)


def run_gpu_probe(size_mb: int = 2048) -> int:
    """Isolate every factor behind `cudaHostRegister failed (code=1)` on live GPUs."""
    import torch

    try:
        import torchvision  # noqa: F401  (maps torchvision.libs/libcudart.*.so* as in vLLM)
    except Exception:
        pass

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("ERROR: --gpu probe requires >= 2 CUDA GPUs", file=sys.stderr)
        return 2

    from vllm.utils.system_utils import find_loaded_libraries

    cudarts = find_loaded_libraries("libcudart")
    print(f"Loaded libcudart candidates ({len(cudarts)}):")
    for c in cudarts:
        print(f"  - {c}")
    canonical = [c for c in cudarts if Path(c).name.startswith("libcudart.so")]
    mangled = [c for c in cudarts if c not in canonical]

    size_bytes = (size_mb << 20) & ~4095
    shm_path = f"/dev/shm/vllm_host_reg_probe_{os.getpid()}.mmap"
    fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.ftruncate(fd, size_bytes)
    os.close(fd)

    ctx = mp.get_context("spawn")
    scenarios: list[tuple[str, str, int, bool, bool, bool, int]] = []
    if mangled:
        scenarios.append(
            ("1. repro: mangled libcudart, no setDevice, no barrier, monolithic, flags=0",
             mangled[0], size_bytes, False, False, False, 0)
        )
        scenarios.append(
            ("1b. mangled libcudart WITH cudaSetDevice(rank), WITH barrier + prefault_all, 256MiB",
             mangled[0], 256 << 20, True, True, True, 0)
        )
    if canonical:
        scenarios.append(
            ("2. canonical libcudart, no barrier, monolithic, flags=0",
             canonical[0], size_bytes, False, False, True, 0)
        )
        scenarios.append(
            ("3. canonical libcudart, WITH barrier + prefault_all, monolithic, flags=0",
             canonical[0], size_bytes, True, True, True, 0)
        )
        scenarios.append(
            ("4. canonical libcudart, WITH barrier + prefault_all, 32MiB chunks, flags=0",
             canonical[0], 32 << 20, True, True, True, 0)
        )
        scenarios.append(
            ("5. canonical libcudart, WITH barrier + prefault_all, 32MiB chunks, flags=1 (portable)",
             canonical[0], 32 << 20, True, True, True, 1)
        )

    all_fixed_ok = True
    try:
        for label, so_path, chunk, use_bar, pf_all, sync_dev, flags in scenarios:
            barrier = ctx.Barrier(2)
            q = ctx.Queue()
            procs = [
                ctx.Process(
                    target=_gpu_probe_worker,
                    args=(
                        r, shm_path, size_bytes, so_path, chunk, use_bar, pf_all,
                        sync_dev, flags, barrier, q,
                    ),
                )
                for r in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            results = sorted([q.get(timeout=5) for _ in range(2)])
            print(f"\n[{label}]\n  so={so_path}")
            for rank, rc, msg, n_chunks in results:
                print(f"  TP{rank}: rc={rc} ({msg}), pinned_chunks={n_chunks}")
            if label.startswith("4.") and any(rc != 0 for _, rc, _, _ in results):
                all_fixed_ok = False
    finally:
        if os.path.exists(shm_path):
            os.unlink(shm_path)

    return 0 if all_fixed_ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CPU unit tests & GPU probe for host_register SM80 patch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true", help="run CPU-only pytest suite")
    mode.add_argument("--gpu", action="store_true", help="run live dual-GPU diagnostic probe")
    parser.add_argument("--size-mb", type=int, default=2048, help="/dev/shm probe size in MiB")
    args = parser.parse_args()
    if args.gpu:
        raise SystemExit(run_gpu_probe(size_mb=args.size_mb))
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))]))
