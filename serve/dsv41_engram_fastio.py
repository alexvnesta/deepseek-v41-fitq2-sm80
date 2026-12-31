# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Fast staging of disk-offloaded Engram rows for DeepSeek-V4.1 (vLLM 0.35.0 + FITQ fork).

The shipped `DiskEngramStager.stage_step` (vllm/models/deepseek_v41/common/disk_engram.py)
reads every distinct Engram row of a step from a Python loop on the worker's main thread:
two `posix_fadvise` and two `preadv` calls per row, about 25,000 rows per rank for a
1,024-token prefill chunk, while the GPU waits. This module replaces how those bytes reach
the host staging buffers and nothing else. Row ids still come from the shipped GPU hash
kernel, deduplication is the shipped `prepare_unique_plan`, and the bytes go through the
shipped `_decode_to_staged_rows`.

Three changes, each with its own switch:

1. Scale plane in RAM. A scale row is 8 bytes; a rank's share of one table is about
   1.5 GiB. It is read once and gathered with `np.take`, which removes half of the reads.
2. Native reader. Weight rows are read by `libengram_fastio.so` (serve/engram_fastio.c):
   a page-cache probe on the calling thread, then a pool of native threads for the rows
   that are not cached. No interpreter lock is held and cold rows are requested from the
   NVMe many at a time.
3. Read-ahead for the next prefill chunk. While the GPU runs chunk N, the pool reads the
   rows of chunk N+1 into a side buffer. Chunk N+1 is predicted (same length again); its
   row ids are computed by the same GPU hash kernel from the request's token history.
   At step N+1 the real row ids are matched against the read-ahead ids one by one: a row
   is taken from the side buffer only when its id is equal, everything else is read
   normally. A wrong prediction therefore costs time and can never change a byte.

Why the result is bit-identical: a row id maps to one fixed byte range of a read-only
file. Whichever path fetches it (shipped loop, native reader, read-ahead buffer, RAM copy
of the scale plane), the bytes are those of that range. `VLLM_DSV41_ENGRAM_FASTIO_VERIFY`
re-reads rows with the shipped reader and compares, for a live check.

Environment (read once per stager):

  VLLM_DSV41_ENGRAM_FASTIO=1            enable (default 0: the shipped path, untouched)
  VLLM_DSV41_ENGRAM_FASTIO_THREADS=16   native reader threads per TP rank
  VLLM_DSV41_ENGRAM_FASTIO_MODE=buffered|direct|hybrid
  VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM=1  0 reads scale rows with the native reader instead
  VLLM_DSV41_ENGRAM_FASTIO_READAHEAD=1  0 turns the next-chunk read-ahead off
  VLLM_DSV41_ENGRAM_FASTIO_VERIFY=0     compare this many steps against the shipped reader
  VLLM_DSV41_ENGRAM_FASTIO_LIB=<path>   library path (default: next to this file)
  VLLM_DSV41_ENGRAM_FASTIO_DECODE=0     1 = decode-path staging (below); needs the RAM scale plane
  VLLM_DSV41_ENGRAM_FASTIO_DECODE_MAX_TOKENS=64    steps below this many tokens are "small"
  VLLM_DSV41_ENGRAM_FASTIO_DECODE_PAR_MIN_ROWS=64  reads of this many rows or more use the pool
  VLLM_DSV41_ENGRAM_FASTIO_LOG_EVERY=20000         steps between two progress lines

Decode-path staging (`-sw4`, item E1). A decode step stages `tokens x heads` rows per
table after the step's one stream sync, with the GPU idle. Three changes shorten that
window and none of them changes a byte:

- E1a: a read of 64 rows or more is probed by the pool threads instead of one
  `preadv2` per row on the calling thread (which left the pool idle on decode steps).
- E1b: both tables of a small step are staged by one native call, their reads in the
  pool together.
- E1c: that call also builds the unique-row plan (sorted distinct owned ids and the row
  map) that `prepare_unique_plan` builds with eight small torch CPU operations.

The plan is a function of the ids alone and a row is a fixed byte range of a read-only
file, so the host buffers hold the same bytes; `..._VERIFY` also compares the native
plan with `prepare_unique_plan`. The uploads and the row-decode launch are the shipped
`_decode_to_staged_rows`, unchanged.

Any error on the fast path is logged once, the fast path is switched off for the life of
the process, and the step is staged again by the shipped code.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:  # inside vLLM: its logger, so lines carry the worker prefix
    from vllm.logger import init_logger

    logger = init_logger("vllm.models.deepseek_v41.common.dsv41_engram_fastio")
except Exception:  # noqa: BLE001  (unit tests outside a vLLM install)
    logger = logging.getLogger("dsv41_engram_fastio")

ENV_ENABLE = "VLLM_DSV41_ENGRAM_FASTIO"
MODES = {"buffered": 0, "direct": 1, "hybrid": 2}
ABI_VERSION = 3
READAHEAD_MIN_TOKENS = 64   # shorter chunks are not worth predicting
PROBE_MAX_ROWS = 2048       # up to this many rows are probed on the calling thread first
SYNC_BATCH = 8              # rows a thread claims at a time (urgent reads)
READAHEAD_BATCH = 8         # the same for read-ahead jobs
LOG_EVERY_STEPS = 20000
DECODE_MAX_TOKENS = 64      # E1: steps below this many tokens take the one-call staging
DECODE_PAR_MIN_ROWS = 64    # E1: reads of this many rows or more are probed by the pool


class _EioTable(ctypes.Structure):
    """`eio_table` of engram_fastio.c (one Engram table of a small step)."""

    _fields_ = [
        ("ids", ctypes.c_void_p), ("ids_row_stride", ctypes.c_int64),
        ("scale", ctypes.c_void_p), ("scale_bytes", ctypes.c_int64),
        ("row0", ctypes.c_int64), ("row_end", ctypes.c_int64),
        ("w_base", ctypes.c_int64), ("w_bytes", ctypes.c_int64),
        ("dst_w", ctypes.c_void_p), ("dst_w_stride", ctypes.c_int64),
        ("dst_s", ctypes.c_void_p), ("dst_s_stride", ctypes.c_int64),
        ("row_map", ctypes.c_void_p), ("unique", ctypes.c_void_p),
        ("fd", ctypes.c_int32), ("dfd", ctypes.c_int32),
        ("cache", ctypes.c_void_p),
        ("num_unique", ctypes.c_int64), ("misses", ctypes.c_int64),
    ]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _parse_per_rank_gib(raw: str, rank_idx: int) -> float:
    """Parse scalar GiB ('40') or comma-separated per-rank GiB ('20,72')."""
    s = raw.strip()
    if not s:
        return 0.0
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        return 0.0
    idx = min(max(rank_idx, 0), len(parts) - 1)
    return max(float(parts[idx]), 0.0)


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "0").strip() == "1"


def load_library(path: str | None = None) -> ctypes.CDLL:
    """Load libengram_fastio.so and declare its functions."""
    lib_path = path or os.environ.get("VLLM_DSV41_ENGRAM_FASTIO_LIB", "").strip()
    if not lib_path:
        lib_path = str(Path(__file__).resolve().parent / "libengram_fastio.so")
    lib = ctypes.CDLL(lib_path, use_errno=True)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    lib.eio_abi_version.restype = ctypes.c_int
    if lib.eio_abi_version() != ABI_VERSION:
        raise RuntimeError(f"{lib_path}: ABI {lib.eio_abi_version()}, expected {ABI_VERSION}")
    lib.eio_pool_create.restype = ctypes.c_void_p
    lib.eio_pool_create.argtypes = [ctypes.c_int]
    lib.eio_pool_threads.restype = ctypes.c_int
    lib.eio_pool_threads.argtypes = [ctypes.c_void_p]
    lib.eio_pool_destroy.restype = None
    lib.eio_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.eio_submit.restype = ctypes.c_void_p
    lib.eio_submit.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int,
    ]
    lib.eio_wait.restype = ctypes.c_int
    lib.eio_wait.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, c_i64p]
    lib.eio_read.restype = ctypes.c_int
    lib.eio_read.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, c_i64p,
    ]
    lib.eio_table_size.restype = ctypes.c_int
    if lib.eio_table_size() != ctypes.sizeof(_EioTable):
        raise RuntimeError(f"{lib_path}: eio_table is {lib.eio_table_size()} bytes, "
                           f"expected {ctypes.sizeof(_EioTable)}")
    lib.eio_stage_tables.restype = ctypes.c_int
    lib.eio_stage_tables.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_EioTable), ctypes.c_int, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
    ]
    lib.eio_gather.restype = None
    lib.eio_gather.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ]
    # ABI 3: 4-way THP Clock/LRU row cache
    lib.eio_cache_create.restype = ctypes.c_void_p
    lib.eio_cache_create.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.eio_cache_destroy.restype = None
    lib.eio_cache_destroy.argtypes = [ctypes.c_void_p]
    lib.eio_cache_stats.restype = None
    lib.eio_cache_stats.argtypes = [ctypes.c_void_p, c_i64p]
    if hasattr(lib, "eio_cache_export_hot"):
        lib.eio_cache_export_hot.restype = ctypes.c_int64
        lib.eio_cache_export_hot.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
        ]
    lib.eio_cache_preload.restype = ctypes.c_int
    lib.eio_cache_preload.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ]
    lib.eio_submit_cached.restype = ctypes.c_void_p
    lib.eio_submit_cached.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
    ]
    lib.eio_read_cached.restype = ctypes.c_int
    lib.eio_read_cached.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, c_i64p,
    ]
    return lib


class RowReader:
    """A thread pool of the native library plus the calls the stager needs."""

    def __init__(self, lib: ctypes.CDLL, threads: int) -> None:
        self.lib = lib
        self.pool = lib.eio_pool_create(int(threads))
        if not self.pool:
            raise RuntimeError("eio_pool_create failed")
        self.threads = lib.eio_pool_threads(self.pool)

    def close(self) -> None:
        if self.pool:
            self.lib.eio_pool_destroy(self.pool)
            self.pool = None

    def create_cache(self, max_bytes: int, row_bytes: int) -> int | None:
        if max_bytes <= 0:
            return None
        handle = self.lib.eio_cache_create(int(max_bytes), int(row_bytes))
        if not handle:
            raise RuntimeError(
                f"eio_cache_create(max_bytes={max_bytes}, row_bytes={row_bytes}) failed"
            )
        return int(handle)

    def destroy_cache(self, cache: int | None) -> None:
        if cache:
            self.lib.eio_cache_destroy(ctypes.c_void_p(cache))

    def cache_stats(self, cache: int | None) -> dict[str, int]:
        if not cache:
            return {"capacity": 0, "filled": 0, "hits": 0, "misses": 0, "evictions": 0}
        buf = (ctypes.c_int64 * 5)()
        self.lib.eio_cache_stats(ctypes.c_void_p(cache), buf)
        return {
            "capacity": int(buf[0]),
            "filled": int(buf[1]),
            "hits": int(buf[2]),
            "misses": int(buf[3]),
            "evictions": int(buf[4]),
        }

    def export_hot(self, cache: int | None, max_ids: int, min_freq: int = 2) -> np.ndarray:
        if not cache or max_ids <= 0 or not hasattr(self.lib, "eio_cache_export_hot"):
            return np.empty(0, dtype=np.int32)
        out = np.empty(int(max_ids), dtype=np.int32)
        n = int(self.lib.eio_cache_export_hot(
            ctypes.c_void_p(cache), out.ctypes.data, int(max_ids), int(min_freq)
        ))
        return out[:max(n, 0)].copy()

    def preload_cache(self, cache: int, fd: int, dfd: int, mode: int,
                      row_ids: np.ndarray, offsets: np.ndarray,
                      batch: int = READAHEAD_BATCH) -> None:
        n = int(row_ids.size)
        if n == 0:
            return
        assert row_ids.dtype == np.int64 and row_ids.flags.c_contiguous
        assert offsets.dtype == np.int64 and offsets.flags.c_contiguous and offsets.size == n
        err = self.lib.eio_cache_preload(
            self.pool, ctypes.c_void_p(cache), fd, dfd, mode,
            row_ids.ctypes.data, offsets.ctypes.data, n, batch,
        )
        if err:
            raise OSError(err, f"engram_fastio cache preload failed: {os.strerror(err)}")

    def read(self, fd: int, dfd: int, mode: int, offsets: np.ndarray, row_bytes: int,
             dst: np.ndarray, batch: int = SYNC_BATCH, probe_max: int = PROBE_MAX_ROWS,
             par_min: int = 0, cache: int | None = None,
             row_ids: np.ndarray | None = None) -> int:
        """Read len(offsets) rows into dst[:n] (blocking). Returns the number of rows
        that missed the RAM cache (when `cache` is set) or page cache (when probed)."""
        n = int(offsets.size)
        if n == 0:
            return 0
        assert offsets.dtype == np.int64 and offsets.flags.c_contiguous
        assert dst.dtype == np.uint8 and dst.flags.c_contiguous and dst.shape[0] >= n
        misses = ctypes.c_int64(0)
        if cache and row_ids is not None:
            ids_c = np.ascontiguousarray(row_ids, dtype=np.int64)
            err = self.lib.eio_read_cached(
                self.pool, ctypes.c_void_p(cache), fd, dfd, mode, ids_c.ctypes.data,
                offsets.ctypes.data, n, row_bytes, dst.ctypes.data, dst.strides[0],
                batch, probe_max, par_min, ctypes.byref(misses),
            )
        else:
            err = self.lib.eio_read(
                self.pool, fd, dfd, mode, offsets.ctypes.data, n, row_bytes, dst.ctypes.data,
                dst.strides[0], batch, probe_max, par_min, ctypes.byref(misses),
            )
        if err:
            raise OSError(err, f"engram_fastio read failed: {os.strerror(err)}")
        return int(misses.value)

    def submit(self, fd: int, dfd: int, mode: int, offsets: np.ndarray, row_bytes: int,
               dst: np.ndarray, batch: int = READAHEAD_BATCH, cache: int | None = None,
               row_ids: np.ndarray | None = None) -> int:
        """Queue a read behind everything urgent; `dst` must outlive `wait`."""
        n = int(offsets.size)
        assert offsets.dtype == np.int64 and offsets.flags.c_contiguous
        assert dst.dtype == np.uint8 and dst.flags.c_contiguous and dst.shape[0] >= n
        if cache and row_ids is not None:
            ids_c = np.ascontiguousarray(row_ids, dtype=np.int64)
            job = self.lib.eio_submit_cached(
                self.pool, ctypes.c_void_p(cache), fd, dfd, mode, ids_c.ctypes.data,
                offsets.ctypes.data, n, row_bytes, dst.ctypes.data, dst.strides[0], batch, 0,
            )
        else:
            job = self.lib.eio_submit(
                self.pool, fd, dfd, mode, offsets.ctypes.data, n, row_bytes, dst.ctypes.data,
                dst.strides[0], batch, 0,
            )
        if not job:
            raise RuntimeError("eio_submit failed")
        return job

    def wait(self, job: int, cancel: bool = False) -> None:
        err = self.lib.eio_wait(self.pool, job, 1 if cancel else 0, None)
        if err and not cancel:
            raise OSError(err, f"engram_fastio read-ahead failed: {os.strerror(err)}")

    def gather(self, dst: np.ndarray, dst_idx: np.ndarray, src: np.ndarray,
               src_idx: np.ndarray, row_bytes: int) -> None:
        """dst[dst_idx[k]] = src[src_idx[k]]."""
        n = int(dst_idx.size)
        if n == 0:
            return
        assert dst_idx.dtype == np.int64 and src_idx.dtype == np.int64
        assert dst_idx.flags.c_contiguous and src_idx.flags.c_contiguous
        self.lib.eio_gather(
            dst.ctypes.data, dst.strides[0], dst_idx.ctypes.data, src.ctypes.data,
            src.strides[0], src_idx.ctypes.data, n, row_bytes,
        )


def _load_plane(fd: int, offset: int, nbytes: int) -> np.ndarray:
    """Read `nbytes` at `offset` into a new array (preadv releases the interpreter lock)."""
    out = np.empty(nbytes, dtype=np.uint8)
    view = memoryview(out)
    pos = 0
    step = 64 << 20
    while pos < nbytes:
        got = os.preadv(fd, (view[pos : min(pos + step, nbytes)],), offset + pos)
        if got == 0:
            raise ValueError(f"unexpected end of file at {offset + pos}")
        pos += got
    return out


class _Layer:
    """Per-table state: descriptors, RAM scale plane, optional THP row cache, read-ahead."""

    def __init__(self, table: Any, mode: int, scale_ram: bool, max_rows: int,
                 reader: RowReader | None = None, cache_bytes: int = 0) -> None:
        self.table = table
        self.row0 = int(table.vocab_start_idx)
        self.w_dfd = self.s_dfd = -1
        self._own_fds: list[int] = []
        self._reader = reader
        self.cache: int | None = None

        fitq2_reader = getattr(table, "_fitq2_reader", None)
        if fitq2_reader is not None:
            if getattr(fitq2_reader, "kind", None) != "int8row":
                raise ValueError(
                    f"FastIO only supports FITQ 2.0 int8row tables, got {fitq2_reader.kind!r}"
                )
            self.is_fitq2_int8row = True
            self.fitq2_reader = fitq2_reader
            self.w_fd = int(fitq2_reader._ensure_fd())
            self.w_base = int(fitq2_reader._data_off)
            self.w_bytes = int(fitq2_reader._row_bytes)
            self.s_fd = int(fitq2_reader._ensure_scale_fd())
            self.s_base = int(fitq2_reader._scale_off)
            self.s_bytes = int(fitq2_reader._scale_row_bytes)
            if mode != MODES["buffered"]:
                w_path = str(fitq2_reader.shard_path)
                s_path = str(fitq2_reader.scale_shard_path)
                self.w_dfd = self._open_direct(w_path)
                self.s_dfd = self.w_dfd if s_path == w_path else self._open_direct(s_path)
            self.scale: np.ndarray | None = None
            if scale_ram:
                rows = int(table.vocab_end_idx) - self.row0
                if getattr(fitq2_reader, "_scale_ram_f16", None) is not None:
                    # Zero-copy view of this TP rank's disjoint slice in Fitq2TableReader RAM.
                    sl = fitq2_reader._scale_ram_f16[self.row0 : self.row0 + rows]
                    self.scale = np.ascontiguousarray(sl).view(np.uint8).reshape(rows, self.s_bytes)
                else:
                    plane = _load_plane(
                        self.s_fd, self.s_base + self.row0 * self.s_bytes, rows * self.s_bytes
                    )
                    self.scale = plane.reshape(rows, self.s_bytes)
        else:
            self.is_fitq2_int8row = False
            self.fitq2_reader = None
            w_fd, w_base, _, w_bytes = table._weight_file
            s_fd, s_base, _, s_bytes = table._scale_file
            self.w_fd, self.w_base, self.w_bytes = w_fd, int(w_base), int(w_bytes)
            self.s_fd, self.s_base, self.s_bytes = s_fd, int(s_base), int(s_bytes)
            if mode != MODES["buffered"]:
                paths = {fd: path for path, fd in table._fds.items()}
                self.w_dfd = self._open_direct(paths[w_fd])
                self.s_dfd = self.w_dfd if s_fd == w_fd else self._open_direct(paths[s_fd])
            self.scale = None
            if scale_ram:
                rows = int(table.vocab_end_idx) - self.row0
                plane = _load_plane(
                    s_fd, self.s_base + self.row0 * self.s_bytes, rows * self.s_bytes
                )
                self.scale = plane.reshape(rows, self.s_bytes)

        if cache_bytes > 0 and reader is not None:
            try:
                self.cache = reader.create_cache(cache_bytes, self.w_bytes)
            except Exception:
                self.close()
                raise

        # Read-ahead store: rows of ra_ids[k] are in ra_w[k] once ra_job has finished.
        self.ra_w = np.empty((max_rows, self.w_bytes), dtype=np.uint8)
        self.ra_ids: np.ndarray | None = None
        self.ra_job: int | None = None

    def _open_direct(self, path: str) -> int:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        self._own_fds.append(fd)
        return fd

    def close(self) -> None:
        if self.cache is not None and self._reader is not None:
            self._reader.destroy_cache(self.cache)
            self.cache = None
        for fd in self._own_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._own_fds.clear()


class FastStaging:
    """Fast replacement for the host half of `DiskEngramStager.stage_step`."""

    def __init__(self, stager: Any, lib: ctypes.CDLL, image_sentinel_mask: Any) -> None:
        self.stager = stager
        self.image_sentinel_mask = image_sentinel_mask
        mode_name = os.environ.get("VLLM_DSV41_ENGRAM_FASTIO_MODE", "buffered").strip() or "buffered"
        if mode_name not in MODES:
            raise ValueError(f"VLLM_DSV41_ENGRAM_FASTIO_MODE={mode_name!r}; use one of {sorted(MODES)}")
        self.mode_name = mode_name
        self.mode = MODES[mode_name]
        self.scale_ram = _env_int("VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM", 1) == 1
        self.readahead = _env_int("VLLM_DSV41_ENGRAM_FASTIO_READAHEAD", 1) == 1
        self.verify_left = _env_int("VLLM_DSV41_ENGRAM_FASTIO_VERIFY", 0)
        rank_idx = int(getattr(stager, "head_start", 0)) // max(
            int(getattr(stager, "part_n_hash_cols", 1)), 1
        )
        self.rank_idx = rank_idx
        self.cache_gib = _parse_per_rank_gib(
            os.environ.get("VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB", ""), rank_idx
        )
        self.cache_bytes_override = max(_env_int("VLLM_DSV41_ENGRAM_FASTIO_CACHE_BYTES", 0), 0)
        self.warm_dir = os.environ.get("VLLM_DSV41_ENGRAM_FASTIO_WARM_DIR", "").strip()
        self.warm_max_rows = max(_env_int("VLLM_DSV41_ENGRAM_FASTIO_WARM_MAX_ROWS", 2_000_000), 0)
        self._warm_thread: threading.Thread | None = None
        self._warm_stop = threading.Event()
        self.reader = RowReader(lib, _env_int("VLLM_DSV41_ENGRAM_FASTIO_THREADS", 16))
        # E1, decode-path staging: off unless asked for.
        self.decode_fast = _env_int("VLLM_DSV41_ENGRAM_FASTIO_DECODE", 0) == 1
        self.decode_max_tokens = _env_int(
            "VLLM_DSV41_ENGRAM_FASTIO_DECODE_MAX_TOKENS", DECODE_MAX_TOKENS)
        self.par_min = (
            max(_env_int("VLLM_DSV41_ENGRAM_FASTIO_DECODE_PAR_MIN_ROWS", DECODE_PAR_MIN_ROWS), 1)
            if self.decode_fast else 0
        )
        self.log_every = max(_env_int("VLLM_DSV41_ENGRAM_FASTIO_LOG_EVERY", LOG_EVERY_STEPS), 1)
        self._tabs: Any = None                     # eio_table array of the small-step call
        self._small_unique: list[np.ndarray] = []
        self._valid_heads = 0
        self._is_fitq2_int8row = False
        self._fitq2_host_s: list[torch.Tensor] = []
        self._fitq2_gpu_s: torch.Tensor | None = None
        self._fitq2_zero: torch.Tensor | None = None
        self.active = True
        self.layers: list[_Layer] | None = None   # built on the first step (tables bound)
        self.host_ids_next: torch.Tensor | None = None
        self._ver_w: torch.Tensor | None = None
        self._ver_s: torch.Tensor | None = None
        self.stats: dict[str, Any] = {
            "steps": 0, "rows": 0, "ra_hit_rows": 0, "ra_miss_rows": 0, "ra_jobs": 0,
            "ra_cancelled": 0, "sync_rows": 0, "probe_miss_rows": 0, "host_s": 0.0,
            "verified_steps": 0, "verified_rows": 0, "verify_mismatch_rows": 0,
            "small_steps": 0, "small_host_s": 0.0, "small_fast_steps": 0,
        }
        try:  # tables are normally bound by now; otherwise the first step sets up
            self._build_layers()
        except Exception:  # noqa: BLE001
            self.reader.close()
            raise

    # ---- lifecycle -------------------------------------------------------------

    def _build_layers(self) -> bool:
        st = self.stager
        tables = [e.embed_tokens._disk_table for e in st.engrams]
        if any(t is None or not t.is_bound for t in tables):
            return False
        fitq2_readers = [getattr(t, "_fitq2_reader", None) for t in tables]
        has_fitq2 = any(r is not None for r in fitq2_readers)
        if has_fitq2:
            all_int8row = all(
                r is not None
                and getattr(r, "kind", None) == "int8row"
                and int(getattr(r, "dim", -1)) == int(st.dim)
                and int(getattr(r, "_row_bytes", -1)) == int(st.row_bytes)
                for r in fitq2_readers
            )
            if not all_int8row:
                self.active = False
                self.reader.close()
                logger.info(
                    "Engram fast staging skipped for non-int8row FITQ 2.0 disk-offloaded tables; "
                    "using Fitq2TableReader"
                )
                return False
        self._is_fitq2_int8row = has_fitq2
        t0 = time.perf_counter()
        if self.cache_bytes_override > 0:
            per_table_cache = self.cache_bytes_override
        elif self.cache_gib > 0.0:
            per_table_cache = int((self.cache_gib * (1024**3)) // max(len(tables), 1))
        else:
            per_table_cache = 0
        built: list[_Layer] = []
        try:
            for t in tables:
                built.append(
                    _Layer(
                        t, self.mode, self.scale_ram, st.max_rows,
                        reader=self.reader, cache_bytes=per_table_cache,
                    )
                )
        except Exception:
            for layer in built:
                layer.close()
            raise
        self.layers = built
        pinned = st._pin_memory
        self.host_ids_next = torch.empty(
            (st.max_tokens, st.num_layers, st.part_n_hash_cols), dtype=torch.int32,
            device="cpu", pin_memory=pinned,
        )
        if self._is_fitq2_int8row:
            self._fitq2_host_s = [
                torch.empty((st.max_rows, 2), dtype=torch.uint8, device="cpu", pin_memory=pinned)
                for _ in range(st.num_layers)
            ]
            self._fitq2_gpu_s = torch.empty((st.max_rows, 2), dtype=torch.uint8, device=st.device)
            self._fitq2_zero = torch.zeros(
                (), dtype=st.engrams[0].staged_rows.dtype, device=st.device
            )
        ram = sum(layer.scale.nbytes for layer in self.layers if layer.scale is not None)
        cache_cap = sum(
            self.reader.cache_stats(layer.cache)["capacity"]
            for layer in self.layers if layer.cache is not None
        )
        cache_gib_tot = (per_table_cache * len(self.layers)) / (1024**3)
        if self.decode_fast:
            self._build_small_tables(tables)
        logger.info(
            "Engram fast staging on (%s, heads %d..%d): mode=%s, %d reader threads, scale plane "
            "in RAM %.2f GiB, row cache %.2f GiB (%d rows/rank), read-ahead %s, verify %d steps; "
            "set up in %.1f s",
            "FITQ2 int8row" if self._is_fitq2_int8row else "FP8/MXFP4",
            st.head_start, st.head_start + st.part_n_hash_cols - 1, self.mode_name,
            self.reader.threads, ram / 2**30, cache_gib_tot, cache_cap,
            "on" if self.readahead else "off", self.verify_left, time.perf_counter() - t0,
        )
        if self.decode_fast:
            logger.info(
                "Engram decode-path staging (E1) %s: one native call for steps under %d "
                "tokens, pooled probe from %d rows",
                "on" if self._tabs is not None else "partly on (pooled probe only)",
                self.decode_max_tokens, self.par_min,
            )
        if self.warm_dir and self.warm_max_rows > 0 and cache_cap > 0:
            self._start_warm_preload()
            atexit.register(self.save_hot_rows)
        return True

    def _warm_file(self, layer_idx: int) -> Path:
        st = self.stager
        return Path(self.warm_dir) / f"engram_hot_h{int(st.head_start)}_l{layer_idx}.i32"

    def _start_warm_preload(self) -> None:
        """Background preload of hot row IDs saved from prior runs (non-blocking)."""
        if not self.layers:
            return
        targets: list[tuple[int, _Layer, Path]] = []
        for idx, layer in enumerate(self.layers):
            if layer.cache is None:
                continue
            p = self._warm_file(idx)
            if p.is_file() and p.stat().st_size >= 4:
                targets.append((idx, layer, p))
        if not targets:
            return

        def _worker() -> None:
            t0 = time.perf_counter()
            loaded = 0
            for idx, layer, path in targets:
                if self._warm_stop.is_set() or not self.active or layer.cache is None:
                    break
                try:
                    raw = np.fromfile(path, dtype=np.int32, count=self.warm_max_rows)
                    if raw.size == 0:
                        continue
                    row_end = int(layer.table.vocab_end_idx)
                    mask = (raw >= layer.row0) & (raw < row_end)
                    ids = np.ascontiguousarray(np.unique(raw[mask]), dtype=np.int64)
                    if ids.size == 0:
                        continue
                    chunk = 65536
                    for start in range(0, int(ids.size), chunk):
                        if self._warm_stop.is_set() or not self.active or layer.cache is None:
                            break
                        sub = np.ascontiguousarray(ids[start : start + chunk], dtype=np.int64)
                        offs = np.ascontiguousarray(layer.w_base + sub * layer.w_bytes, dtype=np.int64)
                        self.reader.preload_cache(
                            layer.cache, layer.w_fd, layer.w_dfd, self.mode, sub, offs, batch=16
                        )
                        loaded += int(sub.size)
                except Exception:  # noqa: BLE001
                    logger.debug("Engram warm preload skipped for layer %d", idx, exc_info=True)
            if loaded > 0:
                logger.info(
                    "Engram warm preload complete (heads %d..%d): %d rows in %.1fs",
                    self.stager.head_start,
                    self.stager.head_start + self.stager.part_n_hash_cols - 1,
                    loaded, time.perf_counter() - t0,
                )

        self._warm_thread = threading.Thread(
            target=_worker, name=f"engram-warm-r{self.rank_idx}", daemon=True
        )
        self._warm_thread.start()

    def save_hot_rows(self) -> int:
        """Persist hot row IDs (freq >= 2, fallback >= 1) atomically for restart warmups."""
        if not self.warm_dir or self.warm_max_rows <= 0 or not self.layers:
            return 0
        saved = 0
        try:
            Path(self.warm_dir).mkdir(parents=True, exist_ok=True)
        except OSError:
            return 0
        for idx, layer in enumerate(self.layers):
            if layer.cache is None:
                continue
            try:
                ids = self.reader.export_hot(layer.cache, self.warm_max_rows, min_freq=1)
                if ids.size < 4096:
                    ids = self.reader.export_hot(layer.cache, self.warm_max_rows, min_freq=0)
                if ids.size == 0:
                    continue
                dst = self._warm_file(idx)
                tmp = dst.with_suffix(f".i32.tmp.{os.getpid()}")
                ids.tofile(tmp)
                os.replace(tmp, dst)
                saved += int(ids.size)
            except Exception:  # noqa: BLE001
                logger.debug("Engram warm save skipped for layer %d", idx, exc_info=True)
        return saved

    def _build_small_tables(self, tables: list[Any]) -> None:
        """The fixed arguments of `eio_stage_tables`: every pointer is into a buffer that
        the stager or this object keeps for its whole life."""
        st = self.stager
        assert self.layers is not None
        heads = int(st.part_n_hash_cols)
        valid = {min(int(t.part_n_hash_cols), int(t.n_hash_cols) - int(t.head_start)) for t in tables}
        same_heads = all(int(t.part_n_hash_cols) == heads for t in tables)
        ids = st._host_ids
        if (
            len(valid) != 1 or not same_heads or len(tables) > 8
            or any(layer.scale is None for layer in self.layers)
            or ids.dtype != torch.int32 or not ids.is_contiguous()
            or tuple(ids.shape[1:]) != (len(tables), heads)
        ):
            logger.warning(
                "Engram decode-path staging: the one-call path needs the RAM scale plane "
                "and uniform tables; small steps keep the per-table loop"
            )
            return
        self._valid_heads = valid.pop()
        cap = max(self.decode_max_tokens, 1) * heads
        tabs = (_EioTable * len(tables))()
        for idx, layer in enumerate(self.layers):
            host_w = st._host_weight[idx]
            host_s = self._fitq2_host_s[idx] if self._is_fitq2_int8row else st._host_scale[idx]
            host_map = st._host_row_map[idx]
            assert host_w.dtype == torch.uint8 and host_s.dtype == torch.uint8
            assert host_map.dtype == torch.int32 and host_map.is_contiguous()
            assert layer.scale is not None and layer.scale.flags.c_contiguous
            unique = np.empty(cap, dtype=np.int64)
            self._small_unique.append(unique)
            tab = tabs[idx]
            tab.ids = ids.data_ptr() + idx * heads * 4
            tab.ids_row_stride = len(tables) * heads * 4
            tab.scale = layer.scale.ctypes.data
            tab.scale_bytes = layer.s_bytes
            tab.row0 = layer.row0
            tab.row_end = int(layer.table.vocab_end_idx)
            tab.w_base = layer.w_base
            tab.w_bytes = layer.w_bytes
            tab.dst_w = host_w.data_ptr()
            tab.dst_w_stride = host_w.stride(0)
            tab.dst_s = host_s.data_ptr()
            tab.dst_s_stride = host_s.stride(0)
            tab.row_map = host_map.data_ptr()
            tab.unique = unique.ctypes.data
            tab.fd = layer.w_fd
            tab.dfd = layer.w_dfd
            tab.cache = layer.cache or 0
        self._tabs = tabs

    def disable(self, reason: str) -> None:
        """Switch the fast path off for good; the shipped code stages from now on."""
        if not self.active:
            return
        self.active = False
        logger.error("Engram fast staging disabled, using the shipped reader: %s", reason)
        try:
            self._drop_readahead()
        except Exception:  # noqa: BLE001
            logger.exception("Engram fast staging: could not stop the read-ahead cleanly")

    def close(self) -> None:
        self._warm_stop.set()
        if self._warm_thread is not None and self._warm_thread.is_alive():
            self._warm_thread.join(timeout=5.0)
        if self.active and self.warm_dir:
            self.save_hot_rows()
        self.active = False
        self._drop_readahead()
        for layer in self.layers or []:
            layer.close()
        self.reader.close()

    def _drop_readahead(self) -> None:
        for layer in self.layers or []:
            if layer.ra_job is not None:
                job, layer.ra_job = layer.ra_job, None
                self.reader.wait(job, cancel=True)
                self.stats["ra_cancelled"] += 1
            layer.ra_ids = None

    # ---- one step --------------------------------------------------------------

    def stage_step(self, input_ids: torch.Tensor, positions: torch.Tensor,
                   query_start_loc: torch.Tensor, lookback_token_ids: torch.Tensor, *,
                   num_tokens: int, num_tokens_after_padding: int, num_reqs: int) -> bool:
        """Stage one step. False means "not handled": the caller runs the shipped code."""
        st = self.stager
        if (
            num_tokens_after_padding > st.max_tokens
            or num_tokens <= 0
            or num_reqs <= 0
            or not st.engram_hash.ensure_cache()
        ):
            return False
        if self.layers is None and not self._build_layers():
            return False
        assert self.layers is not None and self.host_ids_next is not None
        mask = self.image_sentinel_mask
        cuda = st.device.type == "cuda"

        real_ids = input_ids[:num_tokens]
        real_lb = lookback_token_ids[:num_reqs]
        hashes = st.engram_hash(
            real_ids, positions[:num_tokens], query_start_loc[: num_reqs + 1],
            mask(real_ids), real_lb, mask(real_lb),
        )
        head_end = min(st.head_start + st.part_n_hash_cols, st.n_hash_cols)
        local_width = head_end - st.head_start
        host_ids = st._host_ids[:num_tokens]
        if local_width < st.part_n_hash_cols:
            host_ids[:, :, local_width:].fill_(-1)

        # Row ids of the predicted next chunk, computed before the one stream sync of
        # the step so both id sets arrive together.
        num_next = 0
        ctx = getattr(st, "_fastio_ctx", None)
        st._fastio_ctx = None      # do not keep the batch alive past its step
        if self.readahead and ctx is not None:
            with self._sync_allowed(cuda):   # small host-to-device copies of the span bounds
                next_hashes = self._hash_next_chunk(
                    ctx, input_ids, positions, query_start_loc, lookback_token_ids
                )
            if next_hashes is not None:
                num_next = next_hashes.shape[0]
                next_host = self.host_ids_next[:num_next]
                if local_width < st.part_n_hash_cols:
                    next_host[:, :, local_width:].fill_(-1)
                next_host[:, :, :local_width].copy_(
                    next_hashes[:, :, st.head_start : head_end],
                    non_blocking=cuda and st._pin_memory,
                )
        local_slice = hashes[:, :, st.head_start : head_end]
        if cuda:
            if st._pin_memory:
                host_ids[:, :, :local_width].copy_(local_slice, non_blocking=True)
            else:
                with self._sync_allowed(cuda):
                    host_ids[:, :, :local_width].copy_(local_slice)
            with self._sync_allowed(cuda):
                torch.accelerator.current_stream().synchronize()
        else:
            host_ids[:, :, :local_width].copy_(local_slice)

        t0 = time.perf_counter()
        num_rows = num_tokens * st.part_n_hash_cols
        stats = self.stats
        verify = self.verify_left > 0
        small = num_tokens < self.decode_max_tokens
        if small and self._tabs is not None:
            if not self._stage_small(host_ids, num_tokens, num_tokens_after_padding, verify):
                return False
            stats["small_fast_steps"] += 1
        else:
            for idx, engram in enumerate(st.engrams):
                layer = self.layers[idx]
                unique_ids_np, row_map = layer.table.prepare_unique_plan(host_ids[:, idx, :])
                num_unique = int(unique_ids_np.size)
                host_w = st._host_weight[idx]
                host_s = self._fitq2_host_s[idx] if self._is_fitq2_int8row else st._host_scale[idx]
                host_map = st._host_row_map[idx]
                if num_unique > 0:
                    self._fill_scale(layer, unique_ids_np, host_s.numpy())
                    self._fill_weight(layer, unique_ids_np, host_w.numpy())
                    if verify and not self._verify(idx, layer, unique_ids_np, host_w, host_s):
                        return False
                    host_map[:num_rows].copy_(row_map)
                    stats["rows"] += num_unique
                if self._is_fitq2_int8row:
                    self._decode_fitq2_int8row(engram, num_tokens, num_unique, host_w, host_s, host_map)
                else:
                    st._decode_to_staged_rows(engram, num_tokens, num_unique, host_w, host_s, host_map)
                if num_tokens_after_padding > num_tokens:
                    engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()
        if verify:
            self.verify_left -= 1
            stats["verified_steps"] += 1
            if self.verify_left == 0:
                self._log_stats("verification finished")

        if num_next > 0:
            self._submit_readahead(num_next)
        stats["steps"] += 1
        spent = time.perf_counter() - t0
        stats["host_s"] += spent
        if small:
            stats["small_steps"] += 1
            stats["small_host_s"] += spent
        if stats["steps"] % self.log_every == 0:
            self._log_stats("progress")
        return True

    def _stage_small(self, host_ids: torch.Tensor, num_tokens: int,
                     num_tokens_after_padding: int, verify: bool) -> bool:
        """E1: plan, scale rows and weight rows of every table in one native call, then
        the shipped upload and row decode per table. False after a failed verification."""
        st = self.stager
        stats = self.stats
        tabs = self._tabs
        assert self.layers is not None
        err = self.reader.lib.eio_stage_tables(
            self.reader.pool, tabs, len(self.layers), num_tokens, st.part_n_hash_cols,
            self._valid_heads, self.mode, SYNC_BATCH, self.par_min,
        )
        if err:
            raise OSError(err, f"engram_fastio small-step staging failed: {os.strerror(err)}")
        num_rows = num_tokens * st.part_n_hash_cols
        for idx, engram in enumerate(st.engrams):
            num_unique = int(tabs[idx].num_unique)
            host_w = st._host_weight[idx]
            host_s = self._fitq2_host_s[idx] if self._is_fitq2_int8row else st._host_scale[idx]
            host_map = st._host_row_map[idx]
            if verify and not self._verify_small(idx, host_ids, num_unique, num_rows,
                                                 host_w, host_s, host_map):
                return False
            stats["rows"] += num_unique
            stats["sync_rows"] += num_unique
            stats["probe_miss_rows"] += int(tabs[idx].misses)
            if self._is_fitq2_int8row:
                self._decode_fitq2_int8row(engram, num_tokens, num_unique, host_w, host_s, host_map)
            else:
                st._decode_to_staged_rows(engram, num_tokens, num_unique, host_w, host_s, host_map)
            if num_tokens_after_padding > num_tokens:
                engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()
        return True

    def _decode_fitq2_int8row(self, engram: Any, num_tokens: int, num_unique: int,
                              host_w: torch.Tensor, host_s: torch.Tensor,
                              host_map: torch.Tensor) -> None:
        """Zero-sync GPU (or CPU reference) int8row dequant + gather into `engram.staged_rows`.

        Bit-exact with `Fitq2TableReader.read_rows` + `stage_fitq2_engram_layer`:
          decoded = float32(scale_f16) * (float32(u8) - 128.0) -> out.dtype,
          with +0.0 (0x0000) for dead/unowned slots (row_map < 0).
        """
        st = self.stager
        num_rows = num_tokens * st.part_n_hash_cols
        out = engram.staged_rows[:num_tokens]
        if num_unique == 0:
            out.zero_()
            return
        assert self._fitq2_zero is not None
        if st.device.type != "cuda":
            w_u8 = host_w[:num_unique]
            s_f32 = host_s[:num_unique].view(torch.float16).reshape(num_unique, 1).to(torch.float32)
            uniq_bf = (s_f32 * (w_u8.to(torch.float32) - 128.0)).to(out.dtype)
            rm = host_map[:num_rows].to(torch.int64)
            valid = rm >= 0
            gathered = uniq_bf.index_select(0, rm.clamp_min(0))
            res = torch.where(valid.unsqueeze(1), gathered, self._fitq2_zero)
            out.copy_(res.view(num_tokens, st.part_n_hash_cols, st.dim))
            return

        assert self._fitq2_gpu_s is not None
        non_blocking = st._pin_memory
        gpu_w = st._gpu_weight[:num_unique]
        gpu_s = self._fitq2_gpu_s[:num_unique]
        gpu_ids = st._gpu_row_idx[:num_rows]
        gpu_w.copy_(host_w[:num_unique], non_blocking=non_blocking)
        gpu_s.copy_(host_s[:num_unique], non_blocking=non_blocking)
        gpu_ids.copy_(host_map[:num_rows], non_blocking=non_blocking)

        s_f32 = gpu_s.view(torch.float16).reshape(num_unique, 1).to(torch.float32)
        uniq_bf = (s_f32 * (gpu_w.to(torch.float32) - 128.0)).to(out.dtype)
        valid = gpu_ids >= 0
        gathered = uniq_bf.index_select(0, gpu_ids.clamp_min(0).to(torch.int64))
        if out.is_contiguous():
            torch.where(valid.unsqueeze(1), gathered, self._fitq2_zero, out=out.view(num_rows, st.dim))
        else:
            out.copy_(
                torch.where(valid.unsqueeze(1), gathered, self._fitq2_zero).view(
                    num_tokens, st.part_n_hash_cols, st.dim
                )
            )

    def _verify_small(self, idx: int, host_ids: torch.Tensor, num_unique: int, num_rows: int,
                      host_w: torch.Tensor, host_s: torch.Tensor, host_map: torch.Tensor) -> bool:
        """The native plan against `prepare_unique_plan`, then the rows against the
        shipped reader."""
        assert self.layers is not None
        layer = self.layers[idx]
        ref_ids, ref_map = layer.table.prepare_unique_plan(host_ids[:, idx, :])
        n = int(ref_ids.size)
        if (
            n != num_unique
            or not np.array_equal(ref_ids, self._small_unique[idx][:n])
            or (n > 0 and not torch.equal(ref_map, host_map[:num_rows]))
        ):
            self.stats["verify_mismatch_rows"] += max(abs(n - num_unique), 1)
            self.disable(f"verification mismatch in layer {idx}: the native unique-row plan "
                         f"({num_unique} rows) differs from prepare_unique_plan ({n} rows)")
            return False
        if n == 0:
            return True
        return self._verify(idx, layer, ref_ids, host_w, host_s)

    # ---- pieces ----------------------------------------------------------------

    @staticmethod
    def _sync_allowed(cuda: bool) -> Any:
        """vLLM's marker for an intended host-device sync (no-op off the GPU)."""
        if cuda:
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed

            return gpu_sync_allowed()
        import contextlib

        return contextlib.nullcontext()

    def _fill_scale(self, layer: _Layer, ids: np.ndarray, host_s: np.ndarray) -> None:
        n = ids.size
        if layer.scale is not None:
            np.take(layer.scale, ids - layer.row0, axis=0, out=host_s[:n])
            return
        offsets = layer.s_base + ids * layer.s_bytes
        self.reader.read(layer.s_fd, layer.s_dfd, self.mode, offsets, layer.s_bytes, host_s,
                         par_min=self.par_min)

    def _fill_weight(self, layer: _Layer, ids: np.ndarray, host_w: np.ndarray) -> None:
        n = int(ids.size)
        stats = self.stats
        ra_ids = layer.ra_ids
        if ra_ids is not None and ra_ids.size > 0:
            pos = np.searchsorted(ra_ids, ids)
            pos[pos >= ra_ids.size] = ra_ids.size - 1
            hit = ra_ids[pos] == ids
            num_hit = int(np.count_nonzero(hit))
            if num_hit > 0:
                if layer.ra_job is not None:      # block only when its rows are needed
                    job, layer.ra_job = layer.ra_job, None
                    self.reader.wait(job)
                stats["ra_hit_rows"] += num_hit
                if num_hit == n and n == ra_ids.size:     # the prediction was exact
                    np.copyto(host_w[:n], layer.ra_w[:n])
                    return
                if num_hit == n:
                    self.reader.gather(host_w, np.arange(n, dtype=np.int64), layer.ra_w,
                                       np.ascontiguousarray(pos, dtype=np.int64), layer.w_bytes)
                    return
                dst_idx = np.flatnonzero(hit).astype(np.int64)
                self.reader.gather(host_w, dst_idx, layer.ra_w,
                                   np.ascontiguousarray(pos[hit], dtype=np.int64), layer.w_bytes)
                miss_idx = np.flatnonzero(~hit).astype(np.int64)
                miss_ids = ids[miss_idx]
                scratch = np.empty((miss_idx.size, layer.w_bytes), dtype=np.uint8)
                self._read_weight(layer, miss_ids, scratch)
                self.reader.gather(host_w, miss_idx, scratch,
                                   np.arange(miss_idx.size, dtype=np.int64), layer.w_bytes)
                stats["ra_miss_rows"] += int(miss_idx.size)
                return
        self._read_weight(layer, ids, host_w)

    def _read_weight(self, layer: _Layer, ids: np.ndarray, dst: np.ndarray) -> None:
        offsets = layer.w_base + ids * layer.w_bytes
        missed = self.reader.read(
            layer.w_fd, layer.w_dfd, self.mode, offsets, layer.w_bytes, dst,
            par_min=self.par_min, cache=layer.cache, row_ids=ids,
        )
        self.stats["sync_rows"] += int(ids.size)
        self.stats["probe_miss_rows"] += missed

    def _hash_next_chunk(self, ctx: tuple[Any, Any], input_ids: torch.Tensor,
                         positions: torch.Tensor, query_start_loc: torch.Tensor,
                         lookback_token_ids: torch.Tensor) -> torch.Tensor | None:
        """Hashes of the chunk each prefilling request is expected to run next, from the
        shipped hash kernel. The inputs get the dtypes and layout of the step's own
        tensors, so the kernel is the variant the step itself uses (no new compile)."""
        st = self.stager
        batch, req_states = ctx
        depth = lookback_token_ids.shape[1]
        num_reqs = batch.num_reqs
        qsl = batch.query_start_loc_np
        spans: list[tuple[int, int, int]] = []
        budget = st.max_tokens
        for i in range(num_reqs):
            if not batch.is_prefilling_np[i]:
                continue
            length = int(qsl[i + 1] - qsl[i])
            if length < READAHEAD_MIN_TOKENS:
                continue
            start = int(batch.num_computed_tokens_np[i]) + length
            end = min(start + length, int(batch.prefill_len_np[i]), start + budget)
            if end - start < READAHEAD_MIN_TOKENS or start < depth:
                continue
            spans.append((int(batch.idx_mapping_np[i]), start, end))
            budget -= end - start
        if not spans:
            return None
        all_ids = req_states.all_token_ids.gpu
        device = st.device
        ids = torch.cat([all_ids[r, s:e] for r, s, e in spans]).to(input_ids.dtype).contiguous()
        # Column c of a lookback row is the token at position start - 1 - c, as
        # `_gather_lookback_kernel` (nvidia/model_state.py) fills it.
        lookback = (
            torch.stack([all_ids[r, s - depth : s].flip(0) for r, s, _ in spans])
            .to(lookback_token_ids.dtype)
            .contiguous()
        )
        pos = torch.cat(
            [torch.arange(s, e, device=device, dtype=positions.dtype) for _, s, e in spans]
        )
        bounds = [0]
        for _, s, e in spans:
            bounds.append(bounds[-1] + e - s)
        qsl_next = torch.tensor(bounds, dtype=query_start_loc.dtype).to(device)
        mask = self.image_sentinel_mask
        return st.engram_hash(ids, pos, qsl_next, mask(ids), lookback, mask(lookback))

    def _submit_readahead(self, num_next: int) -> None:
        assert self.layers is not None and self.host_ids_next is not None
        next_host = self.host_ids_next[:num_next]
        for idx, layer in enumerate(self.layers):
            ids, _ = layer.table.prepare_unique_plan(next_host[:, idx, :])
            if layer.ra_job is not None:     # an unused read-ahead is still running
                job, layer.ra_job = layer.ra_job, None
                self.reader.wait(job, cancel=True)
                self.stats["ra_cancelled"] += 1
            layer.ra_ids = None
            if ids.size == 0:
                continue
            offsets = layer.w_base + ids * layer.w_bytes
            layer.ra_job = self.reader.submit(
                layer.w_fd, layer.w_dfd, self.mode, offsets, layer.w_bytes, layer.ra_w,
                cache=layer.cache, row_ids=ids,
            )
            layer.ra_ids = ids
            self.stats["ra_jobs"] += 1

    def _verify(self, idx: int, layer: _Layer, ids: np.ndarray, host_w: torch.Tensor,
                host_s: torch.Tensor) -> bool:
        """Re-read with the shipped reader and compare. On a mismatch the fast path is
        disabled and False is returned, so the shipped code stages the whole step."""
        st = self.stager
        n = int(ids.size)
        if layer.is_fitq2_int8row:
            assert layer.fitq2_reader is not None
            ref_raw, ref_scales, _ = layer.fitq2_reader.lookup_raw_rows(
                ids, allow_negative_zero=False
            )
            ref_s_u8 = np.ascontiguousarray(ref_scales).view(np.uint8).reshape(n, layer.s_bytes)
            bad_w = int(np.any(ref_raw != host_w[:n].numpy(), axis=1).sum())
            bad_s = int(np.any(ref_s_u8 != host_s[:n].numpy(), axis=1).sum())
        else:
            if self._ver_w is None:
                self._ver_w = torch.empty((st.max_rows, st.row_bytes), dtype=torch.uint8)
                self._ver_s = torch.empty((st.max_rows, st.scale_dim), dtype=torch.uint8)
            assert self._ver_w is not None and self._ver_s is not None
            layer.table.read_unique_rows(ids, self._ver_w, self._ver_s, executor=None)
            bad_w = int((self._ver_w[:n] != host_w[:n]).any(dim=1).sum())
            bad_s = int((self._ver_s[:n] != host_s[:n]).any(dim=1).sum())
        self.stats["verified_rows"] += n
        if bad_w or bad_s:
            self.stats["verify_mismatch_rows"] += bad_w + bad_s
            self.disable(f"verification mismatch in layer {idx}: {bad_w} weight rows, "
                         f"{bad_s} scale rows of {n}")
            return False
        return True

    def _log_stats(self, why: str) -> None:
        s = self.stats
        cache_msg = ""
        if self.layers and any(layer.cache is not None for layer in self.layers):
            cap = filled = hits = misses = evict = 0
            for layer in self.layers:
                if layer.cache is not None:
                    cs = self.reader.cache_stats(layer.cache)
                    cap += cs["capacity"]
                    filled += cs["filled"]
                    hits += cs["hits"]
                    misses += cs["misses"]
                    evict += cs["evictions"]
            tot = hits + misses
            hit_pct = 100.0 * hits / tot if tot > 0 else 0.0
            fill_pct = 100.0 * filled / cap if cap > 0 else 0.0
            cache_msg = (
                f"; cache filled={filled}/{cap} ({fill_pct:.1f}%) hit={hit_pct:.1f}% "
                f"({hits}/{tot}) evict={evict}"
            )
            if self.warm_dir and why == "progress" and s["steps"] % (self.log_every * 5) == 0:
                self.save_hot_rows()
        logger.info(
            "Engram fast staging (%s): steps=%d rows=%d read-ahead hit/miss=%d/%d jobs=%d "
            "cancelled=%d sync rows=%d (not cached %d) host %.3f ms/step verified steps=%d "
            "rows=%d mismatches=%d; steps under %d tokens=%d (one-call %d) host %.3f ms/step%s",
            why, s["steps"], s["rows"], s["ra_hit_rows"], s["ra_miss_rows"], s["ra_jobs"],
            s["ra_cancelled"], s["sync_rows"], s["probe_miss_rows"],
            1000.0 * s["host_s"] / max(s["steps"], 1), s["verified_steps"],
            s["verified_rows"], s["verify_mismatch_rows"], self.decode_max_tokens,
            s["small_steps"], s["small_fast_steps"],
            1000.0 * s["small_host_s"] / max(s["small_steps"], 1), cache_msg,
        )


def install(disk_engram_module: Any, image_sentinel_mask: Any = None) -> bool:
    """Wrap `DiskEngramStager` so that steps go through `FastStaging` when enabled.

    Called at the end of disk_engram.py (see patch_engram_fastio.py). Does nothing unless
    VLLM_DSV41_ENGRAM_FASTIO=1, so the patched image behaves like the shipped one by default.
    """
    if not enabled():
        return False
    cls = disk_engram_module.DiskEngramStager
    if getattr(cls, "_fastio_installed", False):
        return True
    try:
        lib = load_library()
    except Exception:  # noqa: BLE001
        logger.exception("Engram fast staging: library not loadable; using the shipped reader")
        return False
    shipped_init = cls.__init__
    shipped_stage_step = cls.stage_step

    def _mask_fn() -> Any:
        if image_sentinel_mask is not None:
            return image_sentinel_mask
        from vllm.models.deepseek_v41.common.mm_preprocess import image_sentinel_mask as fn

        return fn

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        shipped_init(self, *args, **kwargs)
        self._fastio = None
        self._fastio_ctx = None
        try:
            self._fastio = FastStaging(self, lib, _mask_fn())
        except Exception:  # noqa: BLE001
            logger.exception("Engram fast staging: setup failed; using the shipped reader")

    def stage_step(self: Any, input_ids: Any, positions: Any, query_start_loc: Any,
                   lookback_token_ids: Any, *, num_tokens: int,
                   num_tokens_after_padding: int, num_reqs: int) -> None:
        fast = getattr(self, "_fastio", None)
        if fast is not None and fast.active:
            try:
                if fast.stage_step(
                    input_ids, positions, query_start_loc, lookback_token_ids,
                    num_tokens=num_tokens, num_tokens_after_padding=num_tokens_after_padding,
                    num_reqs=num_reqs,
                ):
                    return
            except Exception as exc:  # noqa: BLE001
                logger.exception("Engram fast staging failed on a step")
                fast.disable(repr(exc))
        shipped_stage_step(
            self, input_ids, positions, query_start_loc, lookback_token_ids,
            num_tokens=num_tokens, num_tokens_after_padding=num_tokens_after_padding,
            num_reqs=num_reqs,
        )

    cls.__init__ = __init__
    cls.stage_step = stage_step
    cls._fastio_installed = True
    cls._fastio_shipped_stage_step = shipped_stage_step
    cls._fastio_shipped_init = shipped_init
    return True
