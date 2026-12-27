# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Host-streaming Engram offload bridge for Hy4.1-Flash FITQ 2.0 on 2x A100 80GB.

Hy4.1-Flash (e.g. ``wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw``) stores four BF16
n-gram embedding tables of ~165M rows x 96 BF16 elements (29.5 GiB each,
118.02 GiB total) in dedicated ``.safetensors`` shards (layers 1, 11, 21, 31;
1-indexed ``engram_layer_ids = [2, 12, 22, 32]`` in ``config.json``).

On a 2x A100 80GB host (160 GiB total VRAM, ~152.8 GiB host RAM), keeping
118 GiB of Engram tables in GPU VRAM is impossible and pinning all 118 GiB in
host RAM starves the OS/KV cache. This module bridges Hy4.1's Engram lookups
directly to ``serve/fitq2_loader.py::Fitq2TableReader`` (``os.pread`` on-demand
streaming) with:

  1. Exact manifest discovery of all Hy4.1 Engram tables (supporting both full
     checkpoints and manifest-only folders for CPU validation).
  2. A fixed-slab bounded LRU hot-row cache (zero per-row Python ``bytes``
     allocation; hard byte cap across all local tables, e.g. 4-8 GiB total).
  3. Background async prefetch threads (mirroring upstream vLLM PR #70039
     async Engram prefetch) so layers 11/21/31 overlap NVMe reads behind the
     10 decoder layers preceding each Engram layer.
  4. Zero-copy pinned-tensor staging buffers (``torch.bfloat16`` when PyTorch
     is installed, ``np.uint16`` fallback in pure-NumPy CPU environments) with
     exact ``FlashEmbedding`` out-of-range / TP-shard zeroing semantics.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# Resolve serve/fitq2_loader.py cleanly whether imported from repo root or packaged.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SERVE_DIR = _REPO_ROOT / "serve"
if _SERVE_DIR.is_dir() and str(_SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVE_DIR))

from fitq2_loader import (  # type: ignore[import-not-found]
    FITQ2_DTYPES,
    Fitq2Checkpoint,
    Fitq2FormatError,
    Fitq2TableReader,
)

try:
    import torch as _torch
except ImportError:  # pragma: no cover - CPU pure-NumPy fallback
    _torch = None


# Matches e.g. "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
_HY41_ENGRAM_TABLE_RE = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.engram_layer\."
    r"multi_head_embedding\.embedding\.weight$"
)

# Conservative per-entry metadata overhead (OrderedDict node + int key/val)
_LRU_ENTRY_OVERHEAD_BYTES = 128

# ---------------------------------------------------------------------------
# Optional native C11 pread() FastIO loader (_hy41_engram_fastio.so)
# ---------------------------------------------------------------------------

_FASTIO_DEFAULT_SO = Path(__file__).resolve().parent / "_hy41_engram_fastio.so"
_FASTIO_LOCK = threading.Lock()
_FASTIO_CACHE: dict[str, ctypes.CDLL | None] = {}


def _bind_fastio_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.hy41_fastio_abi_version.argtypes = []
    lib.hy41_fastio_abi_version.restype = ctypes.c_int

    lib.hy41_gather_bf16_rows.argtypes = [
        ctypes.c_int,                     # fd
        ctypes.c_int64,                   # data_offset
        ctypes.c_int64,                   # num_rows
        ctypes.c_int32,                   # dim
        ctypes.POINTER(ctypes.c_int64),   # hashes
        ctypes.c_int32,                   # n_hashes
        ctypes.POINTER(ctypes.c_uint16),  # dst_u16
        ctypes.c_int32,                   # num_threads
    ]
    lib.hy41_gather_bf16_rows.restype = ctypes.c_int

    lib.hy41_gather_bf16_rows_range.argtypes = [
        ctypes.c_int,                     # fd
        ctypes.c_int64,                   # data_offset
        ctypes.c_int64,                   # num_rows
        ctypes.c_int64,                   # vocab_start
        ctypes.c_int64,                   # vocab_end
        ctypes.c_int32,                   # dim
        ctypes.POINTER(ctypes.c_int64),   # hashes
        ctypes.c_int32,                   # n_hashes
        ctypes.POINTER(ctypes.c_uint16),  # dst_u16
        ctypes.c_int32,                   # num_threads
        ctypes.POINTER(ctypes.c_int64),   # out_rows_read
    ]
    lib.hy41_gather_bf16_rows_range.restype = ctypes.c_int
    return lib


def load_hy41_engram_fastio(so_path: str | Path | None = None) -> ctypes.CDLL | None:
    """Load ``_hy41_engram_fastio.so`` via ctypes, returning None if unavailable."""
    if so_path is None:
        env_so = os.environ.get("HY41_ENGRAM_FASTIO_SO", "").strip()
        target = Path(env_so) if env_so else _FASTIO_DEFAULT_SO
    else:
        target = Path(so_path)
    key = str(target)
    with _FASTIO_LOCK:
        if key in _FASTIO_CACHE:
            return _FASTIO_CACHE[key]
        if not target.is_file():
            _FASTIO_CACHE[key] = None
            return None
        try:
            lib = _bind_fastio_lib(ctypes.CDLL(key))
        except OSError:
            _FASTIO_CACHE[key] = None
            return None
        _FASTIO_CACHE[key] = lib
        return lib


def is_fastio_available(so_path: str | Path | None = None) -> bool:
    """Return True if the compiled ``_hy41_engram_fastio.so`` library can be loaded."""
    return load_hy41_engram_fastio(so_path) is not None


def resolve_fastio_enabled(fastio: bool | None = None) -> bool:
    """Resolve effective FastIO mode (default ON when ``.so`` exists, ``HY41_ENGRAM_FASTIO=1/0``)."""
    if fastio is False:
        return False
    if fastio is None:
        env = os.environ.get("HY41_ENGRAM_FASTIO", "1").strip().lower()
        if env in ("0", "false", "no", "off"):
            return False
    return is_fastio_available()


# ---------------------------------------------------------------------------
# Bit-exact BF16 <-> FP32 NumPy helpers (IEEE round-to-nearest-even)
# ---------------------------------------------------------------------------

def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw little-endian BF16 ``uint16`` values to FP32 (exact)."""
    arr = np.asarray(u16, dtype="<u2")
    return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """Convert FP32 values to raw little-endian BF16 ``uint16`` with IEEE RNE."""
    u32 = np.ascontiguousarray(f32, dtype="<f4").view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        # Preserve quiet NaN bit
        qnan = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype("<u2")
        rounded = np.where(is_nan, qnan, rounded)
    return rounded


# ---------------------------------------------------------------------------
# Manifest discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Hy41EngramTableSpec:
    """Metadata describing one Hy4.1-Flash FITQ 2.0 Engram embedding table."""

    layer_idx: int          # 0-indexed transformer layer (e.g. 1, 11, 21, 31)
    config_layer_id: int    # 1-indexed config.json engram_layer_ids entry (e.g. 2, 12, 22, 32)
    tensor_name: str
    kind: str               # "exact" | "int8row" | "packedrow"
    dtype: str | None       # e.g. "BF16" for exact, None for int8row/packedrow
    num_rows: int
    dim: int
    row_bytes: int          # On-disk row payload bytes (192 for [*, 96] BF16)
    total_bytes: int
    shard_index: int
    shard_file: str
    shard_path: Path
    shard_bytes: int
    data_offset: int


def _load_config_engram_layer_ids(folder: Path) -> tuple[int, ...] | None:
    cfg_path = folder / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    ids = tc.get("engram_layer_ids") if isinstance(tc, dict) else None
    if isinstance(ids, list) and all(isinstance(x, int) for x in ids):
        return tuple(ids)
    return None


def discover_hy41_engram_tables(
    source: Fitq2Checkpoint | str | Path,
    *,
    check_shards: bool = True,
    check_index: bool = True,
    allow_partial: bool = False,
    verify_hashes: str = "open",
) -> list[Hy41EngramTableSpec]:
    """Discover all Hy4.1-Flash Engram embedding tables from a FITQ 2.0 manifest.

    Works on both full checkpoint directories (``check_shards=True``) and
    manifest-only directories (``check_shards=False``), validating discovered
    0-indexed layer numbers against ``config.json`` ``engram_layer_ids`` when
    present.
    """
    owned_ckpt = not isinstance(source, Fitq2Checkpoint)
    ckpt = (
        Fitq2Checkpoint(
            source,
            check_shards=check_shards,
            check_index=check_index,
            allow_partial=allow_partial,
            verify_hashes=verify_hashes,
        )
        if owned_ckpt
        else source
    )

    try:
        specs: list[Hy41EngramTableSpec] = []
        for name, rec in ckpt.tensors.items():
            kind = rec.get("kind")
            if kind not in ("exact", "int8row", "packedrow"):
                continue
            m = _HY41_ENGRAM_TABLE_RE.match(name)
            is_table_role = rec.get("role") == "table" and "engram" in name
            if m is None and not is_table_role:
                continue
            layer_idx = int(m.group(1)) if m is not None else int(rec["layer"])
            if layer_idx < 0:
                continue
            shape = rec["shape"]
            if len(shape) != 2:
                raise Fitq2FormatError(f"Hy4.1 Engram table {name!r} must be 2D, got {shape!r}")
            num_rows, dim = int(shape[0]), int(shape[1])
            dtype = str(rec["dtype"]) if kind == "exact" else None
            if kind == "exact":
                elem_b = FITQ2_DTYPES[dtype][0]  # type: ignore[index]
                row_bytes = dim * elem_b
                total_bytes = num_rows * row_bytes
            elif kind == "int8row":
                row_bytes = dim
                total_bytes = num_rows * (dim + 2)
            else:  # packedrow
                row_bytes = dim * 2  # canonical BF16 output width
                total_bytes = num_rows * 2  # lower bound; exact words checked on open
            si = int(rec["shard"])
            sm = ckpt.shards[si]
            specs.append(
                Hy41EngramTableSpec(
                    layer_idx=layer_idx,
                    config_layer_id=layer_idx + 1,
                    tensor_name=name,
                    kind=str(kind),
                    dtype=dtype,
                    num_rows=num_rows,
                    dim=dim,
                    row_bytes=row_bytes,
                    total_bytes=total_bytes,
                    shard_index=si,
                    shard_file=str(sm["file"]),
                    shard_path=ckpt.folder / str(sm["file"]),
                    shard_bytes=int(sm["bytes"]),
                    data_offset=int(sm["data_offset"]),
                )
            )

        specs.sort(key=lambda s: s.layer_idx)
        cfg_ids = _load_config_engram_layer_ids(ckpt.folder)
        if cfg_ids is not None and specs and not allow_partial:
            found_1idx = tuple(s.config_layer_id for s in specs)
            if found_1idx != tuple(sorted(cfg_ids)):
                raise Fitq2FormatError(
                    f"Discovered Hy4.1 Engram layers (1-indexed) {found_1idx} "
                    f"!= config.json engram_layer_ids {tuple(sorted(cfg_ids))}"
                )
        return specs
    finally:
        if owned_ckpt:
            ckpt.close()


# ---------------------------------------------------------------------------
# Fixed-slab bounded LRU hot-row cache
# ---------------------------------------------------------------------------

@dataclass
class CacheStats:
    """Snapshot of LRU hot-row cache occupancy and hit/miss counters."""

    capacity_rows: int
    resident_rows: int
    slab_bytes: int
    budget_bytes: int
    hits: int
    misses: int
    evictions: int
    disk_rows_read: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


class BoundedRowLRUCache:
    """Thread-safe fixed-slab LRU cache storing raw BF16 rows (``[dim]`` uint16).

    Allocates a single contiguous NumPy uint16 slab up front so host memory
    stays strictly bounded (zero per-row ``bytes`` heap fragmentation).
    """

    def __init__(
        self,
        dim: int,
        max_bytes: int,
        *,
        account_overhead: bool = True,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        self.dim = int(dim)
        self.row_bytes = self.dim * 2  # BF16 = 2 bytes/element
        self.budget_bytes = int(max_bytes)
        bytes_per_entry = self.row_bytes + (_LRU_ENTRY_OVERHEAD_BYTES if account_overhead else 0)
        self.capacity_rows = self.budget_bytes // bytes_per_entry if self.budget_bytes > 0 else 0

        self._slab = (
            np.empty((self.capacity_rows, self.dim), dtype="<u2")
            if self.capacity_rows > 0
            else np.empty((0, self.dim), dtype="<u2")
        )
        self._index: OrderedDict[int, int] = OrderedDict()
        self._free_slots: list[int] = list(range(self.capacity_rows - 1, -1, -1))
        self._lock = threading.Lock()

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._disk_rows_read = 0

    @property
    def slab_bytes(self) -> int:
        return int(self._slab.nbytes)

    def clear(self) -> None:
        with self._lock:
            self._index.clear()
            self._free_slots = list(range(self.capacity_rows - 1, -1, -1))

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                capacity_rows=self.capacity_rows,
                resident_rows=len(self._index),
                slab_bytes=int(self._slab.nbytes),
                budget_bytes=self.budget_bytes,
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                disk_rows_read=self._disk_rows_read,
            )

    def get_batch_and_find_misses(
        self,
        unique_ids: np.ndarray,
        out_u16: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Probe cache for ``unique_ids`` (1D int64); fill hits in ``out_u16``.

        Returns ``(miss_positions, miss_row_ids)`` for entries not found.
        """
        n = int(unique_ids.shape[0])
        if n == 0:
            empty = np.empty((0,), dtype=np.int64)
            return empty, empty

        if self.capacity_rows == 0:
            with self._lock:
                self._misses += n
            return np.arange(n, dtype=np.int64), unique_ids

        miss_pos: list[int] = []
        miss_ids: list[int] = []
        hit_pos: list[int] = []
        hit_slots: list[int] = []

        with self._lock:
            idx = self._index
            for pos, rid in enumerate(unique_ids.tolist()):
                slot = idx.get(rid)
                if slot is not None:
                    idx.move_to_end(rid)
                    hit_pos.append(pos)
                    hit_slots.append(slot)
                else:
                    miss_pos.append(pos)
                    miss_ids.append(rid)

            if hit_pos:
                out_u16[np.asarray(hit_pos, dtype=np.int64)] = self._slab[
                    np.asarray(hit_slots, dtype=np.int64)
                ]
            self._hits += len(hit_pos)
            self._misses += len(miss_pos)

        return (
            np.asarray(miss_pos, dtype=np.int64),
            np.asarray(miss_ids, dtype=np.int64),
        )

    def insert_batch(self, row_ids: np.ndarray, rows_u16: np.ndarray) -> None:
        """Insert newly disk-read rows into the slab, evicting LRU slots if full."""
        n = int(row_ids.shape[0])
        if n == 0:
            return
        with self._lock:
            self._disk_rows_read += n
            if self.capacity_rows == 0:
                return
            idx = self._index
            free = self._free_slots
            slab = self._slab
            # If batch exceeds cache capacity, only retain the newest capacity_rows entries.
            start = max(0, n - self.capacity_rows)
            for i in range(start, n):
                rid = int(row_ids[i])
                slot = idx.get(rid)
                if slot is not None:
                    idx.move_to_end(rid)
                    slab[slot] = rows_u16[i]
                    continue
                if free:
                    slot = free.pop()
                else:
                    _, slot = idx.popitem(last=False)
                    self._evictions += 1
                slab[slot] = rows_u16[i]
                idx[rid] = slot


# ---------------------------------------------------------------------------
# Pinned host staging buffer helper
# ---------------------------------------------------------------------------

class PinnedStagingBuffer:
    """Reusable host staging buffer for ``[max_tokens, n_hash_cols, dim]`` BF16 rows.

    Uses ``torch.empty(..., dtype=torch.bfloat16, pin_memory=pin_memory)`` when
    PyTorch is available and falls back to a 64B-friendly contiguous NumPy
    ``uint16`` array in pure-CPU environments.
    """

    def __init__(
        self,
        max_tokens: int,
        n_hash_cols: int,
        dim: int,
        *,
        pin_memory: bool = False,
    ) -> None:
        if max_tokens <= 0 or n_hash_cols <= 0 or dim <= 0:
            raise ValueError(
                f"Invalid staging shape ({max_tokens}, {n_hash_cols}, {dim})"
            )
        self.max_tokens = int(max_tokens)
        self.n_hash_cols = int(n_hash_cols)
        self.dim = int(dim)
        self.pinned = False
        self._torch_tensor: Any = None

        if _torch is not None:
            want_pin = bool(pin_memory and _torch.cuda.is_available())
            t = _torch.empty(
                (self.max_tokens, self.n_hash_cols, self.dim),
                dtype=_torch.bfloat16,
                device="cpu",
                pin_memory=want_pin,
            )
            self._torch_tensor = t
            self.pinned = bool(t.is_pinned())
            self._u16_view = t.view(_torch.uint16).numpy()
        else:
            self._u16_view = np.empty(
                (self.max_tokens, self.n_hash_cols, self.dim),
                dtype="<u2",
            )

    @property
    def nbytes(self) -> int:
        return int(self._u16_view.nbytes)

    def slice_u16(self, num_tokens: int, n_cols: int | None = None) -> np.ndarray:
        cols = self.n_hash_cols if n_cols is None else int(n_cols)
        if num_tokens < 0 or num_tokens > self.max_tokens:
            raise ValueError(f"num_tokens={num_tokens} exceeds max_tokens={self.max_tokens}")
        if cols < 0 or cols > self.n_hash_cols:
            raise ValueError(f"n_cols={cols} exceeds n_hash_cols={self.n_hash_cols}")
        return self._u16_view[:num_tokens, :cols, :]

    def slice_torch(self, num_tokens: int, n_cols: int | None = None) -> Any:
        if self._torch_tensor is None:
            raise RuntimeError("PyTorch is not installed; use slice_u16() instead")
        cols = self.n_hash_cols if n_cols is None else int(n_cols)
        return self._torch_tensor[:num_tokens, :cols, :]


class DoubleBufferedStaging:
    """Double-buffered pinned host staging (slot 0 / 1) with per-slot CUDA H2D events.

    Alternating between two pinned staging buffers per layer prevents a background
    CPU gather for step N+1 from overwriting pinned host memory while step N's
    non-blocking H2D ``copy_(..., non_blocking=True)`` is still reading it.
    """

    def __init__(
        self,
        max_tokens: int,
        n_hash_cols: int,
        dim: int,
        *,
        pin_memory: bool = False,
    ) -> None:
        self.buffers: tuple[PinnedStagingBuffer, PinnedStagingBuffer] = (
            PinnedStagingBuffer(max_tokens, n_hash_cols, dim, pin_memory=pin_memory),
            PinnedStagingBuffer(max_tokens, n_hash_cols, dim, pin_memory=pin_memory),
        )
        self.max_tokens = int(max_tokens)
        self.n_hash_cols = int(n_hash_cols)
        self.dim = int(dim)
        self.pinned = bool(self.buffers[0].pinned and self.buffers[1].pinned)
        self.events: list[Any] = [None, None]
        self.active_slot: int = 0
        self._next_slot: int = 0
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self.buffers[0].nbytes + self.buffers[1].nbytes

    @property
    def _torch_tensor(self) -> Any:
        return self.buffers[self.active_slot]._torch_tensor

    def acquire_slot(self) -> tuple[int, PinnedStagingBuffer]:
        """Claim the next alternating slot (0 / 1) and wait on its H2D event before overwrite."""
        with self._lock:
            slot = self._next_slot
            self._next_slot = 1 - slot
            self.active_slot = slot
            ev = self.events[slot]
        if ev is not None:
            ev.synchronize()
        return slot, self.buffers[slot]

    def wait_slot(self, slot: int) -> None:
        """Wait until any recorded H2D copy reading from ``slot`` has finished."""
        with self._lock:
            ev = self.events[int(slot)]
        if ev is not None:
            ev.synchronize()

    def record_h2d(self, slot: int, stream: Any = None) -> None:
        """Record a CUDA event on ``slot`` right after issuing non-blocking H2D copy."""
        idx = int(slot)
        with self._lock:
            ev = self.events[idx]
            if ev is None and _torch is not None and _torch.cuda.is_available():
                ev = _torch.cuda.Event()
                self.events[idx] = ev
        if ev is not None:
            if stream is not None:
                ev.record(stream)
            else:
                ev.record()

    def slice_u16(
        self,
        num_tokens: int,
        n_cols: int | None = None,
        *,
        slot: int | None = None,
    ) -> np.ndarray:
        idx = self.active_slot if slot is None else int(slot)
        return self.buffers[idx].slice_u16(num_tokens, n_cols)

    def slice_torch(
        self,
        num_tokens: int,
        n_cols: int | None = None,
        *,
        slot: int | None = None,
    ) -> Any:
        idx = self.active_slot if slot is None else int(slot)
        return self.buffers[idx].slice_torch(num_tokens, n_cols)


# ---------------------------------------------------------------------------
# Per-layer streaming reader + LRU + async prefetch
# ---------------------------------------------------------------------------

@dataclass
class PrefetchHandle:
    """Handle returned by ``prefetch_async``; pass to ``wait()`` to retrieve rows."""

    layer_idx: int
    num_tokens: int
    n_cols: int
    future: Future[np.ndarray]
    staging: PinnedStagingBuffer | None = None
    staging_slot: int = 0
    double_buffer: DoubleBufferedStaging | None = None

    def record_h2d(self, stream: Any = None) -> None:
        """Record H2D completion event on this handle's double-buffer slot."""
        if self.double_buffer is not None:
            self.double_buffer.record_h2d(self.staging_slot, stream=stream)


class Hy41EngramTableStream:
    """On-demand ``pread`` FastIO or bounded LRU cache stream for one Hy4.1 Engram table.

    Supports ``exact`` BF16 (zero-GIL C11 ``pread`` FastIO or bit-exact Python LRU),
    ``exact`` F16/F32/FP8, ``int8row``, and ``packedrow`` tables via ``Fitq2TableReader``.
    """

    def __init__(
        self,
        spec: Hy41EngramTableSpec,
        reader: Fitq2TableReader,
        *,
        cache_bytes: int = 1024 * 1024 * 1024,
        account_cache_overhead: bool = True,
        vocab_start: int = 0,
        vocab_end: int | None = None,
        fastio: bool | None = None,
        fastio_threads: int | None = None,
    ) -> None:
        self.spec = spec
        self.reader = reader
        self.layer_idx = spec.layer_idx
        self.num_rows = reader.num_rows
        self.dim = reader.dim
        self.vocab_start = int(vocab_start)
        self.vocab_end = int(self.num_rows if vocab_end is None else vocab_end)
        if not (0 <= self.vocab_start <= self.vocab_end <= self.num_rows):
            raise ValueError(
                f"Invalid vocab slice [{self.vocab_start}, {self.vocab_end}) "
                f"for num_rows={self.num_rows}"
            )
        self._is_exact_bf16 = (
            reader.kind == "exact"
            and getattr(reader, "_exact_dtype", None) == "BF16"
            and getattr(reader, "_scale_off", None) is None
        )
        self._fastio_lib = load_hy41_engram_fastio() if resolve_fastio_enabled(fastio) else None
        self._fastio_enabled = bool(self._fastio_lib is not None and self._is_exact_bf16)
        if fastio_threads is None:
            raw_t = os.environ.get("HY41_ENGRAM_FASTIO_THREADS", "8").strip()
            fastio_threads = int(raw_t) if raw_t else 8
        self._fastio_threads = max(1, int(fastio_threads))
        self._fastio_lock = threading.Lock()
        self._fastio_disk_rows_read = 0

        # When native C FastIO is active, rely on the OS NVMe page cache instead of
        # allocating a multi-GiB Python LRU slab.
        effective_cache_bytes = 0 if self._fastio_enabled else cache_bytes
        self.cache = BoundedRowLRUCache(
            self.dim,
            effective_cache_bytes,
            account_overhead=account_cache_overhead,
        )

    @property
    def fastio_enabled(self) -> bool:
        return self._fastio_enabled

    def _lookup_fastio_bf16_u16(
        self,
        flat: np.ndarray,
        orig_shape: tuple[int, ...],
        out: np.ndarray,
        v0: int,
        v1: int,
    ) -> np.ndarray:
        assert self._fastio_lib is not None
        total = int(flat.shape[0])
        flat_c = np.ascontiguousarray(flat, dtype=np.int64)
        fd = int(self.reader._ensure_fd())
        data_off = int(self.reader._data_off)

        if out.flags.c_contiguous:
            target = out
        else:
            target = np.empty((total, self.dim), dtype="<u2")

        rows_read_c = ctypes.c_int64(0)
        rc = int(
            self._fastio_lib.hy41_gather_bf16_rows_range(
                fd,
                data_off,
                int(self.num_rows),
                int(v0),
                int(v1),
                int(self.dim),
                flat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                total,
                target.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self._fastio_threads,
                ctypes.byref(rows_read_c),
            )
        )
        if rc != 0:
            raise OSError(rc, os.strerror(rc), str(self.reader.shard_path))
        with self._fastio_lock:
            self._fastio_disk_rows_read += int(rows_read_c.value)
        if target is not out:
            out[...] = target.reshape((*orig_shape, self.dim))
        return out

    def _read_misses_bf16_u16(self, miss_ids: np.ndarray) -> np.ndarray:
        """Read ``miss_ids`` (valid 1D int64 global IDs) from disk -> ``[K, dim]`` uint16."""
        if miss_ids.size == 0:
            return np.empty((0, self.dim), dtype="<u2")
        if self._is_exact_bf16:
            raw_u8, _, _ = self.reader.lookup_raw_rows(miss_ids, allow_negative_zero=False)
            return np.ascontiguousarray(raw_u8).view("<u2").reshape(miss_ids.size, self.dim)
        f32 = self.reader.lookup_rows(
            miss_ids, out_dtype=np.float32, allow_negative_zero=False
        )
        return f32_to_bf16_u16(f32)

    def lookup_bf16_u16(
        self,
        hashes: np.ndarray | Sequence[Any],
        *,
        out_u16: np.ndarray | None = None,
        vocab_start: int | None = None,
        vocab_end: int | None = None,
    ) -> np.ndarray:
        """Gather ``[T, H]`` (or 1D ``[N]``) global bucket IDs -> raw BF16 ``uint16``.

        Matches ``vllm/models/hy_v4_flash/common/engram_ops.py::lookup_norm``
        semantics: any bucket outside ``[vocab_start, vocab_end)`` (including
        negative padding IDs) yields an all-zero row without issuing disk I/O.
        """
        arr = np.asarray(hashes, dtype=np.int64)
        orig_shape = arr.shape
        flat = arr.reshape(-1)
        total = int(flat.shape[0])

        if out_u16 is None:
            out = np.zeros((*orig_shape, self.dim), dtype="<u2")
        else:
            expected_shape = (*orig_shape, self.dim)
            if out_u16.shape != expected_shape or out_u16.dtype != np.dtype("<u2"):
                raise ValueError(
                    f"out_u16 shape/dtype {out_u16.shape}/{out_u16.dtype} "
                    f"!= expected {expected_shape}/uint16"
                )
            out = out_u16

        if total == 0:
            return out

        v0 = self.vocab_start if vocab_start is None else int(vocab_start)
        v1 = self.vocab_end if vocab_end is None else int(vocab_end)

        if self._fastio_enabled:
            return self._lookup_fastio_bf16_u16(flat, orig_shape, out, v0, v1)

        out_is_contig = out.flags.c_contiguous
        flat_out = out.reshape(total, self.dim) if out_is_contig else np.empty((total, self.dim), dtype="<u2")

        valid_mask = (flat >= v0) & (flat < v1)
        if not np.all(valid_mask):
            flat_out[~valid_mask] = 0
        if not np.any(valid_mask):
            if not out_is_contig:
                out[...] = flat_out.reshape((*orig_shape, self.dim))
            return out

        valid_pos = np.nonzero(valid_mask)[0]
        valid_ids = flat[valid_pos]

        # Deduplicate requested global IDs so each unique row hits cache/disk once.
        uniq_ids, inv = np.unique(valid_ids, return_inverse=True)
        uniq_rows = np.empty((uniq_ids.shape[0], self.dim), dtype="<u2")

        miss_pos, miss_ids = self.cache.get_batch_and_find_misses(uniq_ids, uniq_rows)
        if miss_ids.size > 0:
            # uniq_ids is already sorted ascending -> sequential disk offset order!
            fetched = self._read_misses_bf16_u16(miss_ids)
            uniq_rows[miss_pos] = fetched
            self.cache.insert_batch(miss_ids, fetched)

        flat_out[valid_pos] = uniq_rows[inv]
        if not out_is_contig:
            out[...] = flat_out.reshape((*orig_shape, self.dim))
        return out

    def lookup_f32(
        self,
        hashes: np.ndarray | Sequence[Any],
        *,
        vocab_start: int | None = None,
        vocab_end: int | None = None,
    ) -> np.ndarray:
        """Convenience wrapper returning FP32 ``[*hashes.shape, dim]``."""
        return bf16_u16_to_f32(
            self.lookup_bf16_u16(hashes, vocab_start=vocab_start, vocab_end=vocab_end)
        )

    def stats(self) -> CacheStats:
        if self._fastio_enabled:
            with self._fastio_lock:
                disk_read = self._fastio_disk_rows_read
            return CacheStats(
                capacity_rows=0,
                resident_rows=0,
                slab_bytes=0,
                budget_bytes=0,
                hits=0,
                misses=0,
                evictions=0,
                disk_rows_read=disk_read,
            )
        return self.cache.stats()

    def close(self) -> None:
        self.reader.close()


def rms_norm_per_head_cpu(
    rows_bf16_u16: np.ndarray,
    gamma_f32: np.ndarray,
    *,
    eps: float | None = None,
) -> np.ndarray:
    """CPU reference matching ``engram_ops.py::lookup_norm`` RMS normalization.

    Args:
        rows_bf16_u16: ``[T, H, dim]`` raw BF16 ``uint16`` gathered rows.
        gamma_f32: ``[H, dim]`` per-head RMS norm weights.
        eps: epsilon (defaults to ``np.finfo(np.float32).eps``, matching Triton).

    Returns:
        ``[T, H * dim]`` normalized FP32 array.
    """
    e = float(np.finfo(np.float32).eps if eps is None else eps)
    x = bf16_u16_to_f32(rows_bf16_u16)  # [T, H, D]
    mean_sq = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    rstd = np.float32(1.0) / np.sqrt(mean_sq + np.float32(e))
    y = x * rstd * np.asarray(gamma_f32, dtype=np.float32)[None, :, :]
    t, h, d = y.shape
    return np.ascontiguousarray(y.reshape(t, h * d), dtype=np.float32)


# ---------------------------------------------------------------------------
# Multi-layer offload manager with async prefetch thread pool (PR #70039 style)
# ---------------------------------------------------------------------------

class Hy41EngramOffloadManager:
    """Manages host-streaming Engram offload + async prefetch across Hy4.1 layers.

    On 2x A100 80GB:
      - ``PP=2 (25,17)``: Stage 0 binds ``local_layers=(1, 11, 21)``, Stage 1 binds
        ``local_layers=(31,)``. Each rank only opens its own shards and allocates
        its local LRU cache share.
      - ``TP=2``: Both ranks bind ``(1, 11, 21, 31)`` with disjoint
        ``[vocab_start, vocab_end)`` hash-head ranges matching ``FlashEmbedding``.
    """

    def __init__(
        self,
        checkpoint: Fitq2Checkpoint | str | Path,
        *,
        total_cache_mib: float = 4096.0,
        local_layers: Iterable[int] | None = None,
        prefetch_workers: int = 2,
        account_cache_overhead: bool = True,
        vocab_ranges: dict[int, tuple[int, int]] | None = None,
        max_staged_tokens: int = 0,
        n_hash_cols: int = 16,
        pin_memory: bool = False,
        allow_partial: bool = False,
        verify_hashes: str = "open",
        fastio: bool | None = None,
        fastio_threads: int | None = None,
    ) -> None:
        if total_cache_mib < 0:
            raise ValueError(f"total_cache_mib must be >= 0, got {total_cache_mib}")
        self._owned_ckpt = not isinstance(checkpoint, Fitq2Checkpoint)
        self.ckpt = (
            Fitq2Checkpoint(
                checkpoint,
                allow_partial=allow_partial,
                verify_hashes=verify_hashes,
            )
            if self._owned_ckpt
            else checkpoint
        )
        all_specs = discover_hy41_engram_tables(self.ckpt, allow_partial=allow_partial)
        if local_layers is not None:
            wanted = {int(x) for x in local_layers}
            specs = [s for s in all_specs if s.layer_idx in wanted]
        else:
            specs = all_specs

        if not specs:
            raise Fitq2FormatError("No Hy4.1 Engram tables matched in checkpoint")

        self.specs: dict[int, Hy41EngramTableSpec] = {s.layer_idx: s for s in specs}
        self.layer_indices: tuple[int, ...] = tuple(s.layer_idx for s in specs)
        per_table_bytes = int((float(total_cache_mib) * 1024.0 * 1024.0) // len(specs))
        self.total_cache_budget_bytes = per_table_bytes * len(specs)

        self.streams: dict[int, Hy41EngramTableStream] = {}
        self.staging_buffers: dict[int, DoubleBufferedStaging] = {}
        vr = vocab_ranges or {}
        for spec in specs:
            reader = self.ckpt.open_table(spec.tensor_name)
            v0, v1 = vr.get(spec.layer_idx, (0, reader.num_rows))
            self.streams[spec.layer_idx] = Hy41EngramTableStream(
                spec,
                reader,
                cache_bytes=per_table_bytes,
                account_cache_overhead=account_cache_overhead,
                vocab_start=v0,
                vocab_end=v1,
                fastio=fastio,
                fastio_threads=fastio_threads,
            )
            if max_staged_tokens > 0:
                self.staging_buffers[spec.layer_idx] = DoubleBufferedStaging(
                    max_staged_tokens,
                    n_hash_cols,
                    spec.dim,
                    pin_memory=pin_memory,
                )

        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(prefetch_workers)),
            thread_name_prefix="hy41-engram-io",
        )
        self._inflight: dict[int, PrefetchHandle] = {}
        self._inflight_slots: dict[tuple[int, int], PrefetchHandle] = {}
        self._closed = False

    @property
    def fastio_enabled(self) -> bool:
        return bool(self.streams) and all(s.fastio_enabled for s in self.streams.values())

    def record_h2d(
        self,
        layer_idx: int,
        slot: int | None = None,
        stream: Any = None,
    ) -> None:
        """Record an H2D completion event on ``layer_idx``'s double-buffered staging slot."""
        staging = self.staging_buffers.get(int(layer_idx))
        if staging is not None:
            staging.record_h2d(staging.active_slot if slot is None else int(slot), stream=stream)

    def lookup_sync(
        self,
        layer_idx: int,
        hashes: np.ndarray | Sequence[Any],
        *,
        use_staging: bool = False,
    ) -> np.ndarray:
        """Synchronously gather BF16 ``uint16`` rows for ``layer_idx``."""
        lid = int(layer_idx)
        stream = self.streams[lid]
        arr = np.asarray(hashes, dtype=np.int64)
        out_buf = None
        staging = self.staging_buffers.get(lid) if use_staging else None
        if staging is not None and arr.ndim == 2 and arr.shape[0] <= staging.max_tokens:
            slot, buf = staging.acquire_slot()
            prev_slot = self._inflight_slots.get((lid, slot))
            if prev_slot is not None and not prev_slot.future.done():
                prev_slot.future.result()
            out_buf = buf.slice_u16(arr.shape[0], arr.shape[1])
        return stream.lookup_bf16_u16(arr, out_u16=out_buf)

    def prefetch_async(
        self,
        layer_idx: int,
        hashes: np.ndarray | Sequence[Any],
        *,
        use_staging: bool = True,
    ) -> PrefetchHandle:
        """Submit background I/O gather for ``layer_idx`` (overlaps decoder compute).

        Copies ``hashes`` into a private CPU NumPy array so the caller may safely
        mutate or reuse its input buffer immediately. Alternates between double-buffered
        pinned staging slots (0 / 1) and waits on each slot's H2D CUDA event before reuse.
        """
        if self._closed:
            raise RuntimeError("Hy41EngramOffloadManager is closed")
        lid = int(layer_idx)
        stream = self.streams[lid]
        hashes_copy = np.array(hashes, dtype=np.int64, copy=True)
        if hashes_copy.ndim == 1:
            num_tokens, n_cols = int(hashes_copy.shape[0]), 1
        elif hashes_copy.ndim == 2:
            num_tokens, n_cols = int(hashes_copy.shape[0]), int(hashes_copy.shape[1])
        else:
            raise ValueError(f"Expected 1D or 2D hashes, got shape {hashes_copy.shape}")

        staging = self.staging_buffers.get(lid) if use_staging else None
        slot = 0
        slot_buf: PinnedStagingBuffer | None = None
        out_buf = None
        if staging is not None and hashes_copy.ndim == 2 and num_tokens <= staging.max_tokens:
            slot, slot_buf = staging.acquire_slot()
            prev_slot = self._inflight_slots.get((lid, slot))
            if prev_slot is not None and not prev_slot.future.done():
                prev_slot.future.result()
            out_buf = slot_buf.slice_u16(num_tokens, n_cols)
        else:
            prev = self._inflight.get(lid)
            if prev is not None and not prev.future.done():
                prev.future.result()

        fut = self._executor.submit(stream.lookup_bf16_u16, hashes_copy, out_u16=out_buf)
        handle = PrefetchHandle(
            layer_idx=lid,
            num_tokens=num_tokens,
            n_cols=n_cols,
            future=fut,
            staging=slot_buf if out_buf is not None else None,
            staging_slot=slot,
            double_buffer=staging if out_buf is not None else None,
        )
        self._inflight[lid] = handle
        if out_buf is not None:
            self._inflight_slots[(lid, slot)] = handle
        return handle

    def prefetch_all_layers(
        self,
        all_hashes: np.ndarray,
        *,
        layer_order: Sequence[int] | None = None,
        use_staging: bool = True,
    ) -> dict[int, PrefetchHandle]:
        """Mirror vLLM ``FlashNgramHashState``: prefetch ``[L, T, H]`` for local layers."""
        order = self.layer_indices if layer_order is None else tuple(layer_order)
        if all_hashes.ndim != 3 or all_hashes.shape[0] != len(order):
            raise ValueError(
                f"Expected all_hashes shape [{len(order)}, T, H], got {all_hashes.shape}"
            )
        handles: dict[int, PrefetchHandle] = {}
        for idx, lid in enumerate(order):
            if lid in self.streams:
                handles[lid] = self.prefetch_async(
                    lid, all_hashes[idx], use_staging=use_staging
                )
        return handles

    def wait(self, handle_or_layer: PrefetchHandle | int) -> np.ndarray:
        """Wait for a prefetched gather and return raw BF16 ``uint16`` rows."""
        if isinstance(handle_or_layer, PrefetchHandle):
            handle = handle_or_layer
        else:
            lid = int(handle_or_layer)
            if lid not in self._inflight:
                raise KeyError(f"No in-flight prefetch for layer {lid}")
            handle = self._inflight[lid]
        result = handle.future.result()
        if self._inflight.get(handle.layer_idx) is handle:
            del self._inflight[handle.layer_idx]
        if self._inflight_slots.get((handle.layer_idx, handle.staging_slot)) is handle:
            del self._inflight_slots[(handle.layer_idx, handle.staging_slot)]
        return result

    def total_cache_slab_bytes(self) -> int:
        return sum(s.cache.slab_bytes for s in self.streams.values())

    def stats(self) -> dict[int, CacheStats]:
        return {lid: s.stats() for lid, s in self.streams.items()}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for h in list(self._inflight.values()):
            try:
                h.future.result()
            except Exception:
                pass
        for h in list(self._inflight_slots.values()):
            try:
                h.future.result()
            except Exception:
                pass
        self._inflight.clear()
        self._inflight_slots.clear()
        self._executor.shutdown(wait=True)
        for s in self.streams.values():
            s.close()
        if self._owned_ckpt:
            self.ckpt.close()

    def __enter__(self) -> "Hy41EngramOffloadManager":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
