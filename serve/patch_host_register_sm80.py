#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher fixing `cudaHostRegister failed (code=1)` on SM80 TP=2.

Pinned to pristine SHA-256 digests from ``vllm-dsv41-fitq2:0.35.0-sm80-sprint1``
(vLLM 0.35.0 + ToyBox456 FITQ fork) and 100% orthogonal to ``patch_fitq2_vllm.py``,
``patch_vllm_sm80_fixes.py``, ``patch_sm80_runtime_hygiene.py``, and
``patch_engram_fastio.py`` (zero overlapping target files):

  1. ``utils/system_utils.py``:
     In ``find_loaded_libraries(lib_name)``, rank canonical library filenames
     (``{lib_name}.so`` / ``{lib_name}.so.*``, e.g. PyTorch's
     ``nvidia/cu13/lib/libcudart.so.13``) ahead of auditwheel-vendored
     name-mangled copies (e.g. ``torchvision.libs/libcudart.3eda8113.so.13``).
     Because ``/proc/self/maps`` is sorted by virtual address rather than load
     order, ``find_loaded_library("libcudart")`` previously picked torchvision's
     private ``libcudart`` DSO (which never received ``torch.cuda.set_device(1)``
     on ``Worker_TP1``).
  2. ``v1/kv_offload/cpu/host_register.py``:
     Sync ``cudart.cudaSetDevice(torch.cuda.current_device())`` when PyTorch CUDA
     is initialized, accept optional ``flags`` (default ``0``) and ``log_failure``
     (default ``True``), silently retry once with ``cudaHostRegisterPortable``
     (``flags=1``) if ``flags=0`` returns ``cudaErrorInvalidValue`` (``code=1``),
     drain ``cudaGetLastError()``, and log WARNING only if the final attempt fails
     (reporting both ``code`` and ``portable_code`` plus address/size/device/lib).
  3. ``v1/kv_offload/tiering/spec.py``:
     In ``TieringOffloadingSpec.create_worker()``, synchronize replicated workers
     with ``_all_workers_barrier()`` AFTER ``SharedOffloadRegion(...)`` completes
     its sharded ``MADV_POPULATE_WRITE`` and BEFORE ``CPUOffloadingWorker`` enters
     ``pin_mmap_region()`` / ``cudaHostRegister()`` — without passing ``barrier=``
     to ``SharedOffloadRegion`` (which would unlink ``/dev/shm/vllm_offload_*.mmap``
     before ``EngineCore`` opens it for secondary tiers).
  4. ``v1/kv_offload/cpu/gpu_worker.py``:
     In ``pin_mmap_region()``:
       - Respect ``SharedOffloadRegion._segments`` VMA boundaries so no
         ``cudaHostRegister`` call ever spans two backing ``/dev/shm`` files when
         ``cpu_bytes_to_use >= 2 GiB`` (multi-VMA registrations always fail with
         ``code=1``).
       - Cap default synchronous registration chunks to ``32 MiB`` (row-aligned;
         ``8,192`` pages/call; configurable via ``VLLM_SM80_HOST_REGISTER_CHUNK_MB``,
         ``0`` = upstream ``64 GiB``) instead of monolithic multi-GiB or 256 MiB
         ``pin_user_pages(..., FOLL_LONGTERM)`` calls that hit Linux 6.5+/7.0
         transient page-migration/compaction failures under heavy host RAM load.
       - Ensure each worker's local page tables map every chunk before pinning
         (``region.prefault(offset, size)``), retry a failed chunk up to 3 times
         (with ``0.05 s`` backoff + re-prefault), and if a ``32 MiB`` chunk still
         fails, adaptively subdivide it into row-aligned ``4 MiB`` sub-chunks
         (with up to 3 retries each) before rolling back cleanly.

Usage:
  python3 patch_host_register_sm80.py --apply
  python3 patch_host_register_sm80.py --check
  python3 patch_host_register_sm80.py --revert
  python3 patch_host_register_sm80.py --apply --vllm-root /path/to/site-packages/vllm
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

MARKER = "# dsv41-sm80-host-register:"
BACKUP_SUFFIX = ".orig-host-register-sm80"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    pristine_sha256: str
    edits: tuple[tuple[str, str, str], ...]


# Pristine SHA-256 digests from vllm-dsv41-fitq2:0.35.0-sm80-sprint1
PATCHES: tuple[FilePatch, ...] = (
    # ------------------------------------------------------------------
    # 1. utils/system_utils.py — prefer canonical libcudart.so.* over
    #    auditwheel-mangled copies (e.g. torchvision.libs/libcudart.<hash>.so.*)
    # ------------------------------------------------------------------
    FilePatch(
        target="utils/system_utils.py",
        pristine_sha256="a929a8300a548b031a8f5b76018d9f23aabb0ab8d280dba2d348405bd8951dac",
        edits=(
            (
                "prefer canonical {lib_name}.so[.*] in find_loaded_libraries",
                "    paths: dict[str, None] = {}\n"
                '    with open("/proc/self/maps") as f:\n'
                "        for line in f:\n"
                '            start = line.find("/")\n'
                "            if start == -1:\n"
                "                continue\n"
                "            path = line[start:].strip()\n"
                '            filename = path.rsplit("/", maxsplit=1)[-1]\n'
                '            if filename.startswith((f"{lib_name}.", f"{lib_name}-")):\n'
                "                paths[path] = None\n"
                "    return list(paths)\n",
                f"    {MARKER} prefer canonical {{lib_name}}.so[.*] over vendored mangled copies\n"
                "    canonical: dict[str, None] = {}\n"
                "    mangled: dict[str, None] = {}\n"
                '    with open("/proc/self/maps") as f:\n'
                "        for line in f:\n"
                '            start = line.find("/")\n'
                "            if start == -1:\n"
                "                continue\n"
                "            path = line[start:].strip()\n"
                '            filename = path.rsplit("/", maxsplit=1)[-1]\n'
                '            if filename == f"{lib_name}.so" or filename.startswith(\n'
                '                f"{lib_name}.so."\n'
                "            ):\n"
                "                canonical[path] = None\n"
                '            elif filename.startswith((f"{lib_name}.", f"{lib_name}-")):\n'
                "                mangled[path] = None\n"
                "    return [*canonical, *mangled]\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 2. v1/kv_offload/cpu/host_register.py — sync device, portable fallback
    #    on code=1, and detailed diagnostic logging
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/kv_offload/cpu/host_register.py",
        pristine_sha256="f7fa97103e2be5d65225cc63c8a72ae48cfb049b42a4329f1429da92eabc2f39",
        edits=(
            (
                "sync active CUDA device + portable fallback + rich diagnostics in host_register",
                "def host_register(ptr: int, num_bytes: int) -> bool:\n"
                '    """Register a host range as device-accessible pinned memory.\n'
                "\n"
                "    Args:\n"
                "        ptr: Base address of the host range.\n"
                "        num_bytes: Size of the host range in bytes.\n"
                "\n"
                "    Returns:\n"
                "        True if the range was registered and later needs `host_unregister`.\n"
                "\n"
                '    """\n'
                "    if not ptr or num_bytes <= 0:\n"
                "        return False\n"
                "\n"
                "    if current_platform.is_cuda_alike():\n"
                "        cudart = _load_cudart()\n"
                "        if cudart is None:\n"
                "            return False\n"
                "        result = cudart.cudaHostRegister(ptr, num_bytes)\n"
                "        if result != 0:\n"
                "            cudart.cudaGetLastError()\n"
                "            logger.warning(\n"
                '                "cudaHostRegister failed (code=%d) — transfers will still work "\n'
                '                "but may be slower (unpinned DMA)",\n'
                "                result,\n"
                "            )\n"
                "            return False\n"
                "        return True\n",
                f"def _sync_cudart_device(cudart: CudaRTLibrary) -> int | None:  {MARKER}\n"
                "    if torch.cuda.is_initialized():\n"
                "        dev = torch.cuda.current_device()\n"
                "        try:\n"
                "            cudart.cudaSetDevice(dev)\n"
                "        except Exception:\n"
                "            cudart.cudaGetLastError()\n"
                "        return dev\n"
                "    return None\n"
                "\n"
                "\n"
                "def host_register(\n"
                "    ptr: int, num_bytes: int, flags: int = 0, *, log_failure: bool = True\n"
                ") -> bool:\n"
                '    """Register a host range as device-accessible pinned memory.\n'
                "\n"
                "    Args:\n"
                "        ptr: Base address of the host range.\n"
                "        num_bytes: Size of the host range in bytes.\n"
                "        flags: Optional cudaHostRegister flags (0=default, 1=portable).\n"
                "        log_failure: Emit WARNING on failure (set False on intermediate retries).\n"
                "\n"
                "    Returns:\n"
                "        True if the range was registered and later needs `host_unregister`.\n"
                "\n"
                '    """\n'
                "    if not ptr or num_bytes <= 0:\n"
                "        return False\n"
                "\n"
                "    if current_platform.is_cuda_alike():\n"
                "        cudart = _load_cudart()\n"
                "        if cudart is None:\n"
                "            return False\n"
                f"        dev = _sync_cudart_device(cudart)  {MARKER}\n"
                "        result = cudart.cudaHostRegister(ptr, num_bytes, flags)\n"
                "        if result != 0:\n"
                "            cudart.cudaGetLastError()\n"
                "            portable_rc: int | None = None\n"
                "            # Silently retry once with cudaHostRegisterPortable (1) on InvalidValue.\n"
                "            if result == 1 and flags == 0:\n"
                "                portable_rc = cudart.cudaHostRegister(ptr, num_bytes, 1)\n"
                "                if portable_rc == 0:\n"
                "                    return True\n"
                "                cudart.cudaGetLastError()\n"
                "            if log_failure:\n"
                "                try:\n"
                "                    err_str = cudart.cudaGetErrorString(result)\n"
                "                except Exception:\n"
                '                    err_str = "unknown"\n'
                '                so_name = getattr(getattr(cudart, "lib", None), "_name", "unknown")\n'
                "                logger.warning(\n"
                '                    "cudaHostRegister failed (code=%d: %s, portable_code=%s; "\n'
                '                    "ptr=0x%x, bytes=%d, flags=%d, dev=%s, lib=%s) — transfers "\n'
                '                    "will still work but may be slower (unpinned DMA)",\n'
                "                    result,\n"
                "                    err_str,\n"
                "                    portable_rc,\n"
                "                    ptr,\n"
                "                    num_bytes,\n"
                "                    flags,\n"
                "                    dev,\n"
                "                    so_name,\n"
                "                )\n"
                "            return False\n"
                "        return True\n",
            ),
            (
                "sync active CUDA device before host_unregister",
                "    if current_platform.is_cuda_alike():\n"
                "        cudart = _load_cudart()\n"
                "        if cudart is None:\n"
                "            return\n"
                "        result = cudart.cudaHostUnregister(ptr)\n",
                "    if current_platform.is_cuda_alike():\n"
                "        cudart = _load_cudart()\n"
                "        if cudart is None:\n"
                "            return\n"
                f"        _sync_cudart_device(cudart)  {MARKER}\n"
                "        result = cudart.cudaHostUnregister(ptr)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 3. v1/kv_offload/tiering/spec.py — barrier after sharded prefault
    #    without unlinking the /dev/shm file before EngineCore opens it
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/kv_offload/tiering/spec.py",
        pristine_sha256="ae6d5ccd7004e0a062e770c702cab1fdf306b6f70b61c789d6b099604a45cafc",
        edits=(
            (
                "import _all_workers_barrier in tiering/spec.py",
                "from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec\n",
                f"from vllm.v1.kv_offload.cpu.spec import (  {MARKER}\n"
                "    CPUOffloadingSpec,\n"
                "    _all_workers_barrier,\n"
                ")\n",
            ),
            (
                "add post-prefault worker barrier in TieringOffloadingSpec.create_worker",
                "        worker_mmap = SharedOffloadRegion(\n"
                "            engine_id=self._engine_id,\n"
                "            num_chunks=self.num_chunks,\n"
                "            rank=0 if self.replicated_layout else worker_index,\n"
                "            kv_bytes_per_chunk=self.kv_bytes_per_chunk,\n"
                "            cpu_page_size=self.cpu_page_size_per_worker,\n"
                "            num_segments=REGION_SEGMENTS,\n"
                "            populate_shard=self._replicated_prefault_shard,\n"
                "        )\n"
                "        try:\n"
                "            if self.config.canonical_layout:\n",
                "        worker_mmap = SharedOffloadRegion(\n"
                "            engine_id=self._engine_id,\n"
                "            num_chunks=self.num_chunks,\n"
                "            rank=0 if self.replicated_layout else worker_index,\n"
                "            kv_bytes_per_chunk=self.kv_bytes_per_chunk,\n"
                "            cpu_page_size=self.cpu_page_size_per_worker,\n"
                "            num_segments=REGION_SEGMENTS,\n"
                "            populate_shard=self._replicated_prefault_shard,\n"
                "        )\n"
                f"        {MARKER} wait for sharded MADV_POPULATE_WRITE before cudaHostRegister\n"
                "        # Do NOT pass barrier= into SharedOffloadRegion: that unlinks the\n"
                "        # /dev/shm file before EngineCore opens it for secondary tiers.\n"
                "        if (\n"
                "            self.replicated_layout\n"
                "            and self._replicated_prefault_shard is not None\n"
                "            and self.config.parallel.world_size > 1\n"
                "        ):\n"
                "            try:\n"
                "                _all_workers_barrier()\n"
                "            except Exception:\n"
                "                worker_mmap.cleanup()\n"
                "                raise\n"
                "        try:\n"
                "            if self.config.canonical_layout:\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 4. v1/kv_offload/cpu/gpu_worker.py — segment-bounded 32 MiB chunks,
    #    local PTE prefault, 3x retry w/ backoff, and adaptive 4 MiB subdivision
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/kv_offload/cpu/gpu_worker.py",
        pristine_sha256="dc6177e6ab3760b9ad135605c46a8045c9b60ff2375104a371064473023be625",
        edits=(
            (
                "segment-bounded 32 MiB chunking in pin_mmap_region",
                "    # Chunks end on block-row boundaries, which are page aligned, so neither the\n"
                "    # driver's page rounding nor any single block transfer straddles two\n"
                "    # registrations.\n"
                "    max_chunk_bytes = max_chunk_bytes or MAX_HOST_REGISTER_CHUNK_BYTES\n"
                "    rows_per_chunk = max(max_chunk_bytes // region._row_stride, 1)\n"
                "    chunk_size = rows_per_chunk * region._row_stride\n"
                "    ranges: Iterator[tuple[int, int]] = (\n"
                "        (offset, min(chunk_size, total_size - offset))\n"
                "        for offset in range(0, total_size, chunk_size)\n"
                "    )\n",
                f"    {MARKER} cap default chunk size (32 MiB) and respect segment VMA bounds\n"
                "    if max_chunk_bytes is None:\n"
                "        import os as _os\n"
                "\n"
                '        _raw_mb = _os.environ.get("VLLM_SM80_HOST_REGISTER_CHUNK_MB", "32").strip()\n'
                "        _chunk_mb = int(_raw_mb) if _raw_mb else 32\n"
                "        max_chunk_bytes = (\n"
                "            min(MAX_HOST_REGISTER_CHUNK_BYTES, _chunk_mb << 20)\n"
                "            if _chunk_mb > 0\n"
                "            else MAX_HOST_REGISTER_CHUNK_BYTES\n"
                "        )\n"
                "    # Chunks end on block-row boundaries (page aligned) and stay within a\n"
                "    # single SharedOffloadRegion backing-file VMA so cudaHostRegister never\n"
                "    # spans distinct /dev/shm files.\n"
                "    rows_per_chunk = max(max_chunk_bytes // region._row_stride, 1)\n"
                "    chunk_size = rows_per_chunk * region._row_stride\n"
                '    _segments = getattr(region, "_segments", None)\n'
                "    if _segments:\n"
                "        _seg_ranges = [\n"
                "            (seg_offset + rel, min(chunk_size, seg_len - rel))\n"
                "            for _path, seg_offset, seg_len in _segments\n"
                "            for rel in range(0, seg_len, chunk_size)\n"
                "        ]\n"
                "        ranges: Iterator[tuple[int, int]] = iter(_seg_ranges)\n"
                "    else:\n"
                "        ranges = (\n"
                "            (offset, min(chunk_size, total_size - offset))\n"
                "            for offset in range(0, total_size, chunk_size)\n"
                "        )\n",
            ),
            (
                "local PTE prefault + 3x retry w/ backoff + adaptive 4 MiB subdivision",
                "    for offset, size in ranges:\n"
                "        address = base_ptr + offset\n"
                "        t0 = time.monotonic()\n"
                "        stopped = should_stop is not None and should_stop()\n"
                "        if not stopped and host_register(address, size):\n"
                "            addresses.append(address)\n"
                "            registered_bytes += size\n"
                "            if pace > 0:\n"
                "                time.sleep((time.monotonic() - t0) * pace)\n"
                "            continue\n",
                f"    _prefault = getattr(region, \"prefault\", None)  {MARKER}\n"
                "    _sub_chunk_bytes = max((4 << 20) // region._row_stride, 1) * region._row_stride\n"
                "\n"
                "    def _call_host_register(addr: int, sz: int, log_failure: bool) -> bool:\n"
                "        try:\n"
                "            return host_register(addr, sz, log_failure=log_failure)\n"
                "        except TypeError:\n"
                "            return host_register(addr, sz)\n"
                "\n"
                "    def _register_with_retries(off: int, sz: int, *, final_log: bool) -> bool:\n"
                "        addr = base_ptr + off\n"
                "        for attempt in range(4):\n"
                "            if should_stop is not None and should_stop():\n"
                "                return False\n"
                "            if attempt > 0:\n"
                "                time.sleep(0.05)\n"
                "            if callable(_prefault):\n"
                "                try:\n"
                "                    _prefault(off, sz)\n"
                "                except OSError:\n"
                "                    pass\n"
                "            if _call_host_register(addr, sz, log_failure=(final_log and attempt == 3)):\n"
                "                return True\n"
                "        return False\n"
                "\n"
                "    for offset, size in ranges:\n"
                "        address = base_ptr + offset\n"
                "        t0 = time.monotonic()\n"
                "        stopped = should_stop is not None and should_stop()\n"
                f"        if not stopped:  {MARKER}\n"
                "            _can_subdivide = size > _sub_chunk_bytes\n"
                "            if _register_with_retries(offset, size, final_log=not _can_subdivide):\n"
                "                addresses.append(address)\n"
                "                registered_bytes += size\n"
                "                if pace > 0:\n"
                "                    time.sleep((time.monotonic() - t0) * pace)\n"
                "                continue\n"
                "            if _can_subdivide and not (should_stop is not None and should_stop()):\n"
                "                _sub_ok = True\n"
                "                for _rel in range(0, size, _sub_chunk_bytes):\n"
                "                    _sub_off = offset + _rel\n"
                "                    _sub_sz = min(_sub_chunk_bytes, size - _rel)\n"
                "                    if _register_with_retries(_sub_off, _sub_sz, final_log=True):\n"
                "                        addresses.append(base_ptr + _sub_off)\n"
                "                        registered_bytes += _sub_sz\n"
                "                    else:\n"
                "                        _sub_ok = False\n"
                "                        break\n"
                "                if _sub_ok:\n"
                "                    if pace > 0:\n"
                "                        time.sleep((time.monotonic() - t0) * pace)\n"
                "                    continue\n"
                "            stopped = should_stop is not None and should_stop()\n",
            ),
        ),
    ),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations))).resolve()
    probe = root / PATCHES[0].target
    if not probe.is_file():
        raise PatchError(f"{probe} not found: not a vLLM 0.35.0 installation")
    return root


def patched_source(patch: FilePatch, source: str) -> str:
    for label, old, new in patch.edits:
        count = source.count(old)
        if count != 1:
            raise PatchError(
                f"{patch.target}: anchor for '{label}' matched {count} times, expected 1"
            )
        source = source.replace(old, new, 1)
    ast.parse(source, filename=patch.target)
    if MARKER not in source:
        raise PatchError(f"{patch.target}: marker missing after patching")
    return source


def reverted_source(patch: FilePatch, source: str) -> str:
    for label, old, new in reversed(patch.edits):
        count = source.count(new)
        if count != 1:
            raise PatchError(
                f"{patch.target}: patched block for '{label}' matched {count} times, expected 1"
            )
        source = source.replace(new, old, 1)
    ast.parse(source, filename=patch.target)
    if MARKER in source:
        raise PatchError(f"{patch.target}: marker still present after reverting")
    return source


def verify_patched(patch: FilePatch, source: str) -> None:
    if MARKER not in source:
        raise PatchError(f"{patch.target}: patch marker missing")
    for label, _old, new in patch.edits:
        count = source.count(new)
        if count != 1:
            raise PatchError(
                f"{patch.target}: patched block for '{label}' matched {count} times, expected 1"
            )
    ast.parse(source, filename=patch.target)


def apply(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    plan: list[tuple[FilePatch, Path, str | None]] = []

    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        current = target.read_text(encoding="utf-8")
        if MARKER in current:
            verify_patched(patch, current)
            plan.append((patch, target, None))
            continue
        digest = sha256_bytes(current.encode("utf-8"))
        if digest != patch.pristine_sha256 and not force:
            raise PatchError(
                f"{target} has sha256 {digest}, expected {patch.pristine_sha256}; "
                "refusing to patch (pass --force to try anchors anyway)"
            )
        plan.append((patch, target, patched_source(patch, current)))

    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target}: already patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            shutil.copyfile(target, backup)
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: patched ({len(patch.edits)} edits)")

    return notes


def check(root: Path) -> list[str]:
    notes: list[str] = []
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        source = target.read_text(encoding="utf-8")
        verify_patched(patch, source)
        notes.append(f"{patch.target}: ok")
    return notes


def revert(root: Path) -> list[str]:
    notes: list[str] = []
    plan: list[tuple[FilePatch, Path, Path | None, str | None]] = []
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        current = target.read_text(encoding="utf-8")
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if MARKER not in current:
            plan.append((patch, target, backup if backup.is_file() else None, None))
            continue
        if backup.is_file():
            restored = backup.read_text(encoding="utf-8")
            ast.parse(restored, filename=patch.target)
            plan.append((patch, target, backup, restored))
        else:
            plan.append((patch, target, None, reverted_source(patch, current)))

    for patch, target, backup, restored in plan:
        if restored is None:
            if backup is not None and backup.is_file():
                backup.unlink()
            notes.append(f"{patch.target}: not patched")
            continue
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(restored, encoding="utf-8")
        os.replace(tmp, target)
        if backup is not None and backup.is_file():
            backup.unlink()
        notes.append(f"{patch.target}: reverted")
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of installed vllm package directory")
    parser.add_argument(
        "--force",
        action="store_true",
        help="apply even if pristine sha256 differs (anchors still verified)",
    )
    args = parser.parse_args(argv)

    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            notes = apply(root, force=args.force)
        elif args.check:
            notes = check(root)
        else:
            notes = revert(root)
    except PatchError as exc:
        print(f"patch_host_register_sm80: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_host_register_sm80: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
