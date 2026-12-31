# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Pure-CPU unit tests for Track 4 Engram WKV optimizations & Hybrid PLD edit-copy drafter.

Runs cleanly on BOTH real PyTorch AND torch-free CPUs (via a NumPy-backed tensor stub
matching ``tests/test_fitq2_loader_cpu.py``). Verifies:
  1. ``VLLM_DSV41_ENGRAM_WKV_COMPACT=1``: exact mathematical equivalence vs dense ``wkv``
     across duplicates, unique rows, zero/padding rows, ``active_mask``, bias guard,
     all-zero fast-path, CUDA-graph capture bypass, and cross-rank TP determinism.
  2. ``VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL=1``: exact TP=2 equivalence vs sharded
     + AllGather for both FITQ 2.0 ``a8`` buffers (``fitq2_streams/srow/sign_in/out_signs``)
     and ``bf16`` weights, both ``gather_output=True`` and SM80 Lamport ``_gather_columns``,
     extra VRAM accounting, and composition with ``WKV_COMPACT``.
  3. ``VLLM_DSV41_ENGRAM_EARLY_GATHER=1``: ``new_unpooled_stream()`` (PR #74126) usage,
     layer-scheduled launch behind layer 0 (L1) and layers 12..13 (L14), CUDA event sync
     + ``record_stream`` ordering, NCCL deadlock guards, piecewise-graph refusal, and
     3-way composition with ``WKV_COMPACT`` + ``REPLICATED_PREFILL``.
  4. ``VLLM_DSV41_PLD_ENABLED=1``: hit rate on realistic Python code-edit and JSON traces,
     exact DSpark fallback on miss, partial-batch splicing, 1-token rename learner,
     adaptive cooldown gate, sampling eligibility, ``<64 MiB`` RAM cap & LRU eviction,
     and ``<0.2 ms/step`` lookup latency.
  5. ``serve/patch_track4_engram_pld.py``: SHA-256 verification, atomic pre-check,
     ``--apply`` idempotency, ``--check`` tamper detection, and exact ``--revert``
     against synthetic fixtures matching real vLLM 0.35.0 anchors.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "serve"

if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import dsv41_pld_drafter as pld  # noqa: E402
import patch_track4_engram_pld as patcher  # noqa: E402


# ---------------------------------------------------------------------------
# NumPy-backed minimal torch stub (used only when real PyTorch is absent)
# ---------------------------------------------------------------------------

_NP_DTYPES: dict[str, Any] = {
    "bool": np.bool_,
    "bfloat16": np.float32,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
}


class _FakeDevice:
    def __init__(self, dev_type: str = "cpu", index: int | None = 0):
        if isinstance(dev_type, _FakeDevice):
            self.type, self.index = dev_type.type, dev_type.index
        elif ":" in str(dev_type):
            t, i = str(dev_type).split(":", 1)
            self.type, self.index = t, int(i)
        else:
            self.type = str(dev_type)
            self.index = index if self.type == "cuda" else None

    def __str__(self) -> str:
        return f"{self.type}:{self.index}" if self.index is not None else self.type

    def __repr__(self) -> str:
        return f"device({self!s})"


class _FakeTensor:
    """Minimal NumPy-backed tensor stub implementing the torch ops used by dsv41_engram_wkv_opt."""

    def __init__(self, arr: np.ndarray, dtype: str | None = None, device: Any = None):
        self._arr = np.ascontiguousarray(arr)
        self.dtype = dtype if dtype is not None else str(self._arr.dtype)
        self.device = _FakeDevice(device) if device is not None else _FakeDevice("cpu")
        self._recorded_streams: list[Any] = []

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def ndim(self) -> int:
        return self._arr.ndim

    @property
    def data(self) -> "_FakeTensor":
        return self

    @data.setter
    def data(self, other: "_FakeTensor") -> None:
        self._arr = other._arr
        self.dtype = other.dtype
        self.device = other.device

    @property
    def nbytes(self) -> int:
        return int(self._arr.nbytes)

    def numel(self) -> int:
        return int(self._arr.size)

    def element_size(self) -> int:
        return int(self._arr.dtype.itemsize)

    def is_contiguous(self) -> bool:
        return bool(self._arr.flags["C_CONTIGUOUS"])

    def contiguous(self) -> "_FakeTensor":
        return _FakeTensor(np.ascontiguousarray(self._arr), dtype=self.dtype, device=self.device)

    def clone(self) -> "_FakeTensor":
        return _FakeTensor(self._arr.copy(), dtype=self.dtype, device=self.device)

    def numpy(self) -> np.ndarray:
        return self._arr

    def to(self, dtype_or_device: Any = None, *, dtype: Any = None, device: Any = None) -> "_FakeTensor":
        target_dtype = self.dtype
        target_dev = self.device
        if isinstance(dtype_or_device, _FakeDevice):
            target_dev = dtype_or_device
        elif isinstance(dtype_or_device, str):
            if dtype_or_device in _NP_DTYPES:
                target_dtype = dtype_or_device
            else:
                target_dev = _FakeDevice(dtype_or_device)
        if dtype is not None:
            target_dtype = dtype
        if device is not None:
            target_dev = _FakeDevice(device)
        np_dt = _NP_DTYPES.get(target_dtype, self._arr.dtype)
        return _FakeTensor(self._arr.astype(np_dt, copy=False), dtype=target_dtype, device=target_dev)

    def reshape(self, *shape: Any) -> "_FakeTensor":
        sh = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        return _FakeTensor(self._arr.reshape(sh), dtype=self.dtype, device=self.device)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "_FakeTensor":
        nd = self._arr.ndim
        s = start_dim if start_dim >= 0 else nd + start_dim
        e = end_dim if end_dim >= 0 else nd + end_dim
        new_shape = (*self._arr.shape[:s], -1, *self._arr.shape[e + 1 :])
        return self.reshape(new_shape)

    def unsqueeze(self, dim: int) -> "_FakeTensor":
        return _FakeTensor(np.expand_dims(self._arr, axis=dim), dtype=self.dtype, device=self.device)

    def view(self, *args: Any) -> "_FakeTensor":
        if len(args) == 1 and isinstance(args[0], str) and args[0] in _NP_DTYPES:
            np_dt = _NP_DTYPES[args[0]]
            return _FakeTensor(np.ascontiguousarray(self._arr).view(np_dt), dtype=args[0], device=self.device)
        return self.reshape(*args)

    def new_empty(self, shape: tuple[int, ...]) -> "_FakeTensor":
        return _FakeTensor(np.empty(shape, dtype=self._arr.dtype), dtype=self.dtype, device=self.device)

    def index_select(self, dim: int, idx: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(
            np.take(self._arr, idx._arr.astype(np.intp), axis=dim),
            dtype=self.dtype,
            device=self.device,
        )

    def index_copy_(self, dim: int, idx: "_FakeTensor", src: "_FakeTensor") -> "_FakeTensor":
        assert dim == 0
        self._arr[idx._arr.astype(np.intp)] = src._arr
        return self

    def record_stream(self, stream: Any) -> None:
        self._recorded_streams.append(stream)

    def any(self, dim: int | None = None) -> "_FakeTensor":
        return _FakeTensor(np.any(self._arr, axis=dim), dtype="bool", device=self.device)

    def all(self, dim: int | None = None) -> "_FakeTensor":
        return _FakeTensor(np.all(self._arr, axis=dim), dtype="bool", device=self.device)

    def sum(self, dim: int | None = None) -> "_FakeTensor":
        with np.errstate(over="ignore"):
            if self._arr.dtype == np.int64:
                res = np.sum(self._arr.view(np.uint64), axis=dim, dtype=np.uint64).view(np.int64)
            else:
                res = np.sum(self._arr, axis=dim)
        return _FakeTensor(res, dtype=self.dtype, device=self.device)

    def __ne__(self, other: Any) -> "_FakeTensor":  # type: ignore[override]
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr != rhs, dtype="bool", device=self.device)

    def __eq__(self, other: Any) -> "_FakeTensor":  # type: ignore[override]
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr == rhs, dtype="bool", device=self.device)

    def __and__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(self._arr & other._arr, dtype="bool", device=self.device)

    def __invert__(self) -> "_FakeTensor":
        return _FakeTensor(~self._arr, dtype="bool", device=self.device)

    def __mul__(self, other: Any) -> "_FakeTensor":
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        with np.errstate(over="ignore"):
            if self._arr.dtype == np.int64 and isinstance(rhs, np.ndarray) and rhs.dtype == np.int64:
                res = (self._arr.view(np.uint64) * rhs.view(np.uint64)).view(np.int64)
            else:
                res = self._arr * rhs
        return _FakeTensor(res, dtype=self.dtype, device=self.device)

    def __sub__(self, other: Any) -> "_FakeTensor":
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - rhs, dtype=self.dtype, device=self.device)

    def __getitem__(self, key: Any) -> "_FakeTensor":
        if isinstance(key, _FakeTensor):
            key = key._arr
        elif isinstance(key, tuple):
            key = tuple(k._arr if isinstance(k, _FakeTensor) else k for k in key)
        return _FakeTensor(np.asarray(self._arr[key]), dtype=self.dtype, device=self.device)

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, _FakeTensor):
            key = key._arr
        val = value._arr if isinstance(value, _FakeTensor) else value
        self._arr[key] = val


class _FakeParameter(_FakeTensor):
    def __init__(self, data: _FakeTensor, requires_grad: bool = False):
        super().__init__(data._arr, dtype=data.dtype, device=data.device)
        self.requires_grad = requires_grad


class _FakeModule:
    def __init__(self) -> None:
        self._parameters: dict[str, Any] = {}
        self._buffers: dict[str, Any] = {}
        self._modules: dict[str, Any] = {}

    def register_buffer(self, name: str, tensor: Any, persistent: bool = True) -> None:
        self._buffers[name] = tensor

    def __getattr__(self, name: str) -> Any:
        bufs = self.__dict__.get("_buffers")
        if bufs is not None and name in bufs:
            return bufs[name]
        params = self.__dict__.get("_parameters")
        if params is not None and name in params:
            return params[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def named_parameters(self, recurse: bool = True):
        return list(self._parameters.items())

    def named_buffers(self, recurse: bool = True):
        return list(self._buffers.items())


def _load_engram_opt_mod(monkeypatch):
    """Import ``serve/dsv41_engram_wkv_opt.py`` using real torch if present, else our NumPy stub."""
    mod_name = "test_track4_engram_wkv_opt_mod"
    try:
        import torch as real_torch

        spec = importlib.util.spec_from_file_location(
            mod_name, str(SERVE_DIR / "dsv41_engram_wkv_opt.py")
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, mod_name, mod)
        spec.loader.exec_module(mod)
        return mod, real_torch, True
    except ImportError:
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor  # type: ignore[attr-defined]
    fake_torch.device = _FakeDevice  # type: ignore[attr-defined]
    fake_torch.dtype = str  # type: ignore[attr-defined]
    for dt in _NP_DTYPES:
        setattr(fake_torch, dt, dt)

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = _FakeModule  # type: ignore[attr-defined]
    fake_nn.Parameter = _FakeParameter  # type: ignore[attr-defined]
    fake_torch.nn = fake_nn  # type: ignore[attr-defined]

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: False,
        current_stream=lambda: None,
        Stream=None,
        Event=None,
        stream=None,
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]

    def _empty(shape, dtype="float32", device=None):
        return _FakeTensor(np.empty(shape, dtype=_NP_DTYPES[dtype]), dtype=dtype, device=device)

    def _zeros(shape, dtype="float32", device=None):
        return _FakeTensor(np.zeros(shape, dtype=_NP_DTYPES[dtype]), dtype=dtype, device=device)

    def _ones(shape, dtype="float32", device=None):
        return _FakeTensor(np.ones(shape, dtype=_NP_DTYPES[dtype]), dtype=dtype, device=device)

    def _from_numpy(arr):
        return _FakeTensor(np.asarray(arr), dtype=str(np.asarray(arr).dtype))

    def _cat(tensors, dim=0):
        arrs = [t._arr for t in tensors]
        return _FakeTensor(np.concatenate(arrs, axis=dim), dtype=tensors[0].dtype, device=tensors[0].device)

    def _nonzero(t, as_tuple=False):
        idx = np.flatnonzero(t._arr).astype(np.int64)
        if as_tuple:
            return (_FakeTensor(idx, dtype="int64", device=t.device),)
        return _FakeTensor(idx.reshape(-1, 1), dtype="int64", device=t.device)

    def _argsort(t, dim=-1, stable=False):
        kind = "stable" if stable else "quicksort"
        idx = np.argsort(t._arr, axis=dim, kind=kind).astype(np.int64)
        return _FakeTensor(idx, dtype="int64", device=t.device)

    def _cumsum(t, dim=0):
        return _FakeTensor(np.cumsum(t._arr, axis=dim), dtype=t.dtype, device=t.device)

    fake_torch.empty = _empty  # type: ignore[attr-defined]
    fake_torch.zeros = _zeros  # type: ignore[attr-defined]
    fake_torch.ones = _ones  # type: ignore[attr-defined]
    fake_torch.from_numpy = _from_numpy  # type: ignore[attr-defined]
    fake_torch.cat = _cat  # type: ignore[attr-defined]
    fake_torch.nonzero = _nonzero  # type: ignore[attr-defined]
    fake_torch.argsort = _argsort  # type: ignore[attr-defined]
    fake_torch.cumsum = _cumsum  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)

    spec = importlib.util.spec_from_file_location(
        mod_name, str(SERVE_DIR / "dsv41_engram_wkv_opt.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec.loader.exec_module(mod)
    return mod, fake_torch, False


def _to_np(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):
        return t.detach().cpu().float().numpy()
    return np.asarray(t.numpy(), dtype=np.float32)


def _tensor_from_np(torch_mod: Any, arr: np.ndarray, *, dtype: Any = None) -> Any:
    t = torch_mod.from_numpy(np.ascontiguousarray(arr))
    if dtype is not None:
        t = t.to(dtype)
    return t


# ---------------------------------------------------------------------------
# 1. Default-OFF switch tests
# ---------------------------------------------------------------------------

def test_all_track4_switches_default_off(monkeypatch):
    for var in (
        "VLLM_DSV41_ENGRAM_WKV_COMPACT",
        "VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL",
        "VLLM_DSV41_ENGRAM_EARLY_GATHER",
        "VLLM_DSV41_PLD_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)

    opt, _, _ = _load_engram_opt_mod(monkeypatch)
    assert not opt.wkv_compact_enabled()
    assert not opt.wkv_replicated_prefill_enabled()
    assert not opt.engram_early_gather_enabled()
    assert not opt.any_engram_wkv_opt_enabled()
    assert not pld.pld_enabled()
    assert pld.maybe_create_pld_drafter() is None

    dummy_model = types.SimpleNamespace(layers=[], start_layer=0, end_layer=0)
    assert opt.adopt_engram_wkv_optimizations(dummy_model) is None


# ---------------------------------------------------------------------------
# 2. WKV_COMPACT: exact mathematical equivalence & edge cases
# ---------------------------------------------------------------------------

def test_wkv_compact_exact_equivalence_duplicates_zeros_and_mask(monkeypatch):
    opt, torch_mod, _ = _load_engram_opt_mod(monkeypatch)
    rng = np.random.default_rng(42)

    # Dimensions divisible by 8 bytes -> exercises int64 word-hash fast path.
    M, K, N = 256, 128, 320
    W = rng.standard_normal((N, K)).astype(np.float32) * 0.05

    # Build batch with: 32 distinct patterns repeated, 40 all-zero rows, 16 unique rows,
    # and 10 rows with -0.0.
    base_patterns = rng.standard_normal((32, K)).astype(np.float32)
    x_np = np.zeros((M, K), dtype=np.float32)
    for i in range(180):
        x_np[i] = base_patterns[i % 32]
    # 180..219: all-zero rows (including -0.0 on 210..219)
    x_np[210:220] = -0.0
    # 220..255: 36 distinct unique rows
    x_np[220:256] = rng.standard_normal((36, K)).astype(np.float32)

    x_t = _tensor_from_np(torch_mod, x_np, dtype=torch_mod.float32)

    seen_ms: list[int] = []

    def dense_wkv(inp):
        seen_ms.append(int(inp.shape[0]))
        arr = _to_np(inp)
        return _tensor_from_np(torch_mod, arr @ W.T, dtype=torch_mod.float32)

    ref_out = dense_wkv(x_t)
    seen_ms.clear()

    stats = opt.EngramWkvOptStats()
    got_out = opt.compact_wkv_project(
        dense_wkv,
        x_t,
        output_size=N,
        has_bias=False,
        min_rows=64,
        max_unique_ratio=0.90,
        min_saved_rows=16,
        stats=stats,
    )

    # Expected unique nonzero rows: 32 + 36 = 68 (from M=256, 40 zeros skipped, 148 dups merged!)
    assert seen_ms == [68]
    assert stats.compact_calls == 1
    assert stats.compact_orig_rows_total == 256
    assert stats.compact_unique_rows_total == 68
    assert stats.compact_zero_rows_skipped == 40
    np.testing.assert_array_equal(_to_np(got_out), _to_np(ref_out))

    # Also test active_mask (image sentinel rows masked out -> output zeroed for masked rows,
    # bit-exact on all active rows).
    active_np = np.ones((M,), dtype=np.bool_)
    active_np[0:50] = False
    active_t = _tensor_from_np(torch_mod, active_np, dtype=torch_mod.bool)
    seen_ms.clear()
    got_masked = opt.compact_wkv_project(
        dense_wkv,
        x_t,
        output_size=N,
        active_mask=active_t,
        has_bias=False,
        min_rows=64,
    )
    assert seen_ms[0] <= 68
    got_m_np = _to_np(got_masked)
    ref_np = _to_np(ref_out)
    assert np.all(got_m_np[:50] == 0.0)
    np.testing.assert_array_equal(got_m_np[50:], ref_np[50:])


def test_wkv_compact_all_zero_unique_bias_capture_and_tp_determinism(monkeypatch):
    opt, torch_mod, _ = _load_engram_opt_mod(monkeypatch)
    rng = np.random.default_rng(7)
    K, N = 64, 96
    W = rng.standard_normal((N, K)).astype(np.float32) * 0.1
    bias = rng.standard_normal((N,)).astype(np.float32) * 0.05

    calls: list[int] = []

    def wkv_nobias(inp):
        calls.append(int(inp.shape[0]))
        return _tensor_from_np(torch_mod, _to_np(inp) @ W.T, dtype=torch_mod.float32)

    def wkv_with_bias(inp):
        calls.append(int(inp.shape[0]))
        return _tensor_from_np(torch_mod, _to_np(inp) @ W.T + bias, dtype=torch_mod.float32)

    # 1. All-zero batch -> 0 GEMM launches!
    zeros = _tensor_from_np(torch_mod, np.zeros((128, K), dtype=np.float32), dtype=torch_mod.float32)
    stats = opt.EngramWkvOptStats()
    out_z = opt.compact_wkv_project(wkv_nobias, zeros, output_size=N, stats=stats)
    assert calls == []
    assert stats.compact_all_zero_fastpath == 1
    assert np.all(_to_np(out_z) == 0.0)

    # 2. All-zero batch WITH bias -> MUST project 1 unique zero row to preserve bias!
    out_zb = opt.compact_wkv_project(wkv_with_bias, zeros, output_size=N, has_bias=True)
    assert calls == [1]
    np.testing.assert_allclose(_to_np(out_zb), np.broadcast_to(bias, (128, N)), atol=0.0)

    # 3. All-unique rows -> bypasses compaction (calls dense directly).
    calls.clear()
    uniq = _tensor_from_np(
        torch_mod, rng.standard_normal((128, K)).astype(np.float32), dtype=torch_mod.float32
    )
    out_u = opt.compact_wkv_project(wkv_nobias, uniq, output_size=N)
    assert calls == [128]
    np.testing.assert_array_equal(_to_np(out_u), _to_np(uniq) @ W.T)

    # 4. Small batch (M=32 < 64) -> bypasses compaction even if all identical.
    calls.clear()
    small = _tensor_from_np(
        torch_mod, np.repeat(rng.standard_normal((1, K)).astype(np.float32), 32, axis=0),
        dtype=torch_mod.float32,
    )
    opt.compact_wkv_project(wkv_nobias, small, output_size=N, min_rows=64)
    assert calls == [32]

    # 5. CUDA graph capture active -> bypasses compaction.
    calls.clear()
    rep128 = _tensor_from_np(
        torch_mod, np.repeat(rng.standard_normal((4, K)).astype(np.float32), 32, axis=0),
        dtype=torch_mod.float32,
    )
    monkeypatch.setattr(opt, "_is_cuda_graph_capturing", lambda: True)
    opt.compact_wkv_project(wkv_nobias, rep128, output_size=N, min_rows=64)
    assert calls == [128]
    monkeypatch.setattr(opt, "_is_cuda_graph_capturing", lambda: False)

    # 6. Cross-rank TP determinism: independent plans produce bit-identical index orders.
    opt._HASH_COEFF_CACHE.clear()
    p0 = opt.build_wkv_compact_plan(rep128, min_rows=64)
    opt._HASH_COEFF_CACHE.clear()
    p1 = opt.build_wkv_compact_plan(rep128, min_rows=64)
    assert p0.unique_rows == p1.unique_rows == 4
    np.testing.assert_array_equal(_to_np(p0.unique_nz_idx), _to_np(p1.unique_nz_idx))
    np.testing.assert_array_equal(_to_np(p0.inv_nz), _to_np(p1.inv_nz))


# ---------------------------------------------------------------------------
# 3. REPLICATED_PREFILL: exact TP=2 equivalence (Fitq2 a8 + bf16 + Lamport)
# ---------------------------------------------------------------------------

def test_replicated_prefill_wkv_tp2_fitq2_a8_and_bf16_exact_equivalence(monkeypatch):
    opt, torch_mod, _ = _load_engram_opt_mod(monkeypatch)
    rng = np.random.default_rng(123)

    TP = 2
    K, N_FULL = 128, 256
    N_PART = N_FULL // TP

    # Simulated FITQ 2.0 plain8-style a8 method: y = x @ ((streams.float - centre) * srow[:, None]).T
    # plus sign_in and optional empty out_signs (tests 0-element buffer handling!).
    streams_full = rng.integers(0, 256, size=(N_FULL, K), dtype=np.uint8)
    srow_full = rng.uniform(0.01, 0.05, size=(N_FULL,)).astype(np.float32)
    sign_in = rng.integers(0, 1 << 31, size=(K // 32,), dtype=np.int32)

    class _MockFitq2A8Method:
        def __init__(self, tp_rank: int):
            self.tp_rank = tp_rank
            self.centre = 128.0
            self.apply_calls = 0

        def process_weights_after_loading(self, layer) -> None:
            r0 = self.tp_rank * N_PART
            r1 = r0 + N_PART
            layer.register_buffer(
                "fitq2_streams",
                _tensor_from_np(torch_mod, streams_full[r0:r1], dtype=torch_mod.uint8),
            )
            layer.register_buffer(
                "fitq2_srow",
                _tensor_from_np(torch_mod, srow_full[r0:r1], dtype=torch_mod.float32),
            )
            layer.register_buffer(
                "fitq2_sign_in",
                _tensor_from_np(torch_mod, sign_in, dtype=torch_mod.int32),
            )
            # Empty out_signs buffer (rot_out=1) must replicate cleanly without error.
            layer.register_buffer(
                "fitq2_out_signs",
                _tensor_from_np(torch_mod, np.empty((0,), dtype=np.int32), dtype=torch_mod.int32),
            )

        def apply(self, layer, x, bias=None):
            self.apply_calls += 1
            st = layer.fitq2_streams.numpy().astype(np.float32)
            sr = layer.fitq2_srow.numpy().astype(np.float32)
            w = (st - self.centre) * sr[:, None]
            return _tensor_from_np(torch_mod, _to_np(x) @ w.T, dtype=torch_mod.float32)

    class _MockColParallel(torch_mod.nn.Module):
        def __init__(self, tp_rank: int, gather_output: bool):
            super().__init__()
            self.tp_rank = tp_rank
            self.tp_size = TP
            self.output_size = N_FULL
            self.output_size_per_partition = N_PART
            self.gather_output = gather_output
            self.bias = None
            self.return_bias = False
            self.quant_method = _MockFitq2A8Method(tp_rank)
            self.all_gather_calls = 0
            self.peer_layers: list[Any] = []

        def __call__(self, x):
            local = self.quant_method.apply(self, x, None)
            if not self.gather_output:
                return local
            self.all_gather_calls += 1
            # Reference TP=2 all-gather across both rank shards.
            outs = [p.quant_method.apply(p, x, None) for p in self.peer_layers]
            return torch_mod.cat(outs, dim=-1)

    # Build two TP ranks, process weights, and install gathered replica on rank 0 & rank 1.
    for gather_output in (True, False):
        layers = [_MockColParallel(r, gather_output=gather_output) for r in range(TP)]
        for lyr in layers:
            lyr.peer_layers = layers
            lyr.quant_method.process_weights_after_loading(lyr)

        # Simulated TP all-gather of every direct buffer across ranks 0 and 1.
        stacked = {}
        for name in ("fitq2_streams", "fitq2_srow", "fitq2_sign_in", "fitq2_out_signs"):
            stacked[name] = torch_mod.cat(
                [getattr(lyr, name).unsqueeze(0) for lyr in layers], dim=0
            )

        engrams = []
        for r, lyr in enumerate(layers):
            stats = opt.EngramWkvOptStats()
            gather_cols_calls = [0]

            def _lamport_gather(local_kv, _layers=layers, _cnt=gather_cols_calls, _x_box=[]):
                _cnt[0] += 1
                # Recompute peer shard output for the exact reference.
                return torch_mod.cat(
                    [p.quant_method.inner.apply(p, _x_box[0], None) for p in _layers], dim=-1
                )

            engram = types.SimpleNamespace(
                dim=N_FULL // 5 if N_FULL % 5 == 0 else N_FULL // 4,
                hc_mult=4 if N_FULL % 5 == 0 else 3,
                use_sequence_parallel=False,
                _batch=None,
                embed_tokens=types.SimpleNamespace(dp_size=1, tp_size=TP, cpu_offload=False),
                wkv=lyr,
                _gather_columns=None if gather_output else _lamport_gather,
                _x_box=[] if gather_output else _lamport_gather.__defaults__[2],
                _gather_cols_calls=gather_cols_calls,
                _track4_stats=stats,
                _track4_use_compact=False,
            )
            wrapper = opt.adopt_replicated_wkv_layer(engram, min_rows=49, stats=stats)
            assert wrapper is not None
            extra_bytes = opt.install_wkv_replica(lyr, stacked)
            # Extra bytes == 1 remote shard: streams(N_PART*K*1) + srow(N_PART*4) + sign_in(K/32*4)
            assert extra_bytes == (N_PART * K + N_PART * 4 + (K // 32) * 4)
            engrams.append(engram)

        # Reference dense full-width matrix product.
        w_ref = (streams_full.astype(np.float32) - 128.0) * srow_full[:, None]

        # (1) Decode step (M=16 < min_rows=49) -> MUST take sharded path + gather!
        x_dec = _tensor_from_np(
            torch_mod, rng.standard_normal((16, K)).astype(np.float32), dtype=torch_mod.float32
        )
        e0 = engrams[0]
        if not gather_output:
            e0._x_box[:] = [x_dec]
        e0.embed = lambda _h, _x=x_dec: _x.unsqueeze(1)
        out_dec = opt.project_engram_kv_inline(e0, x_dec)
        assert e0._track4_stats.sharded_calls == 1
        assert e0._track4_stats.replicated_calls == 0
        if gather_output:
            assert layers[0].all_gather_calls == 1
        else:
            assert e0._gather_cols_calls[0] == 1
        np.testing.assert_allclose(_to_np(out_dec), _to_np(x_dec) @ w_ref.T, atol=1e-5, rtol=1e-5)

        # (2) Eager prefill step (M=96 >= min_rows=49) -> MUST take replicated path, ZERO AllGather!
        x_pf = _tensor_from_np(
            torch_mod, rng.standard_normal((96, K)).astype(np.float32), dtype=torch_mod.float32
        )
        e0.embed = lambda _h, _x=x_pf: _x.unsqueeze(1)
        out_pf_r0 = opt.project_engram_kv_inline(e0, x_pf)
        e1 = engrams[1]
        e1.embed = lambda _h, _x=x_pf: _x.unsqueeze(1)
        out_pf_r1 = opt.project_engram_kv_inline(e1, x_pf)
        assert e0._track4_stats.replicated_calls == 1
        assert e1._track4_stats.replicated_calls == 1
        # Zero additional AllGather calls on prefill!
        assert layers[0].all_gather_calls == (1 if gather_output else 0)
        assert e0._gather_cols_calls[0] == (0 if gather_output else 1)
        # Bit-identical across both TP ranks AND exact match vs dense reference!
        np.testing.assert_array_equal(_to_np(out_pf_r0), _to_np(out_pf_r1))
        np.testing.assert_allclose(_to_np(out_pf_r0), _to_np(x_pf) @ w_ref.T, atol=1e-5, rtol=1e-5)

        # (3) Composition: WKV_COMPACT + REPLICATED_PREFILL when M=128 compacts to U=8 < min_rows=49!
        # Must STILL run replicated (using force_prefill_rows=128) with zero AllGather!
        x_comp_np = np.repeat(rng.standard_normal((8, K)).astype(np.float32), 16, axis=0)
        x_comp = _tensor_from_np(torch_mod, x_comp_np, dtype=torch_mod.float32)
        e0._track4_use_compact = True
        e0.embed = lambda _h, _x=x_comp: _x.unsqueeze(1)
        prev_rep = e0._track4_stats.replicated_calls
        prev_ag = layers[0].all_gather_calls
        out_comp = opt.project_engram_kv_inline(e0, x_comp)
        assert e0._track4_stats.replicated_calls == prev_rep + 1
        assert layers[0].all_gather_calls == prev_ag
        assert e0._track4_stats.compact_unique_rows_total == 8
        np.testing.assert_allclose(_to_np(out_comp), x_comp_np @ w_ref.T, atol=1e-5, rtol=1e-5)

        # (4) CUDA-graph capture active -> MUST force sharded path even for M=96 >= min_rows!
        e0._track4_use_compact = False
        e0.embed = lambda _h, _x=x_pf: _x.unsqueeze(1)
        if not gather_output:
            e0._x_box[:] = [x_pf]
        monkeypatch.setattr(opt, "_is_cuda_graph_capturing", lambda: True)
        prev_sharded = e0._track4_stats.sharded_calls
        out_cg = opt.project_engram_kv_inline(e0, x_pf)
        monkeypatch.setattr(opt, "_is_cuda_graph_capturing", lambda: False)
        assert e0._track4_stats.sharded_calls == prev_sharded + 1
        np.testing.assert_allclose(_to_np(out_cg), _to_np(x_pf) @ w_ref.T, atol=1e-5, rtol=1e-5)

    # Also verify bf16 nn.Parameter replica mode (Fitq2LinearMethod linear_mode='bf16' / unquantized)
    w_full_bf16 = rng.standard_normal((N_FULL, K)).astype(np.float32) * 0.05

    class _MockBf16Method:
        def apply(self, layer, x, bias=None):
            return _tensor_from_np(torch_mod, _to_np(x) @ _to_np(layer.weight).T, dtype=torch_mod.float32)

    class _MockBf16Layer(torch_mod.nn.Module):
        def __init__(self, r: int):
            super().__init__()
            self.tp_rank = r
            self.tp_size = TP
            self.output_size = N_FULL
            self.output_size_per_partition = N_PART
            self.gather_output = True
            self.bias = None
            self.return_bias = False
            self.quant_method = _MockBf16Method()
            p = torch_mod.nn.Parameter(
                _tensor_from_np(torch_mod, w_full_bf16[r * N_PART : (r + 1) * N_PART]),
                requires_grad=False,
            )
            self._parameters["weight"] = p
            self.weight = p

    bf_layers = [_MockBf16Layer(0), _MockBf16Layer(1)]
    bf_stacked = {
        "weight": torch_mod.cat([l.weight.data.unsqueeze(0) for l in bf_layers], dim=0)
    }
    bf_e = types.SimpleNamespace(
        dim=N_FULL // 4,
        hc_mult=3,
        use_sequence_parallel=False,
        _batch=None,
        embed_tokens=types.SimpleNamespace(dp_size=1, tp_size=TP),
        wkv=bf_layers[0],
    )
    bf_wrap = opt.adopt_replicated_wkv_layer(bf_e, min_rows=32)
    assert bf_wrap is not None
    opt.install_wkv_replica(bf_layers[0], bf_stacked)
    x_bf = _tensor_from_np(torch_mod, rng.standard_normal((64, K)).astype(np.float32))
    out_bf = bf_wrap(x_bf)
    np.testing.assert_allclose(_to_np(out_bf), _to_np(x_bf) @ w_full_bf16.T, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. EARLY_GATHER: unpooled side stream, layer schedule, event sync, NCCL guard
# ---------------------------------------------------------------------------

def test_early_gather_schedule_unpooled_stream_and_3way_composition(monkeypatch):
    opt, torch_mod, _ = _load_engram_opt_mod(monkeypatch)
    opt.reset_engram_side_stream_cache()

    log: list[tuple[Any, ...]] = []

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            log.append((self.name, "wait_stream", other.name))

        def wait_event(self, ev):
            log.append((self.name, "wait_event", ev.label))

    class _FakeEvent:
        _next = 0

        def __init__(self):
            type(self)._next += 1
            self.label = f"ev{type(self)._next}"

        def record(self, stream):
            log.append((stream.name, "record", self.label))

    main_s = _FakeStream("main")
    side_s = _FakeStream("unpooled_engram_side")
    cur = [main_s]
    unpooled_calls: list[Any] = []

    @contextmanager
    def _use_stream(s):
        prev, cur[0] = cur[0], s
        try:
            yield
        finally:
            cur[0] = prev

    # Wire fake PR #74126 new_unpooled_stream() into vllm.utils.torch_utils!
    fake_vllm = types.ModuleType("vllm")
    fake_vllm_utils = types.ModuleType("vllm.utils")
    fake_torch_utils = types.ModuleType("vllm.utils.torch_utils")
    fake_torch_utils.current_stream = lambda: cur[0]  # type: ignore[attr-defined]
    fake_torch_utils.new_unpooled_stream = lambda dev=None: (  # type: ignore[attr-defined]
        unpooled_calls.append(dev) or side_s
    )
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.utils", fake_vllm_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", fake_torch_utils)
    monkeypatch.setattr(torch_mod.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch_mod.cuda, "stream", _use_stream)
    monkeypatch.setattr(torch_mod.cuda, "current_stream", lambda: cur[0])
    monkeypatch.setattr(torch_mod.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(opt, "_is_cuda_graph_capturing", lambda: False)

    # Verify default DeepSeek-V4.1 trigger schedule for layers (1, 14) -> triggers at (0, 12).
    assert opt.compute_trigger_schedule((1, 14), start_layer=0, lead_layers=2) == {0: [1], 12: [14]}

    # Build a 16-layer synthetic model with Engram on layers 1 and 14 (Lamport gather_columns active).
    rng = np.random.default_rng(99)
    K, N = 32, 40
    W1 = rng.standard_normal((N, K)).astype(np.float32) * 0.1
    W14 = rng.standard_normal((N, K)).astype(np.float32) * 0.1

    def _make_engram(layer_idx: int, hash_idx: int, W: np.ndarray):
        def _wkv(inp):
            log.append((cur[0].name, "wkv", layer_idx, int(inp.shape[0])))
            return _tensor_from_np(torch_mod, _to_np(inp) @ W.T, dtype=torch_mod.float32)

        wkv_mod = types.SimpleNamespace(
            __call__=_wkv,
            tp_size=2,
            tp_rank=0,
            output_size=N,
            output_size_per_partition=N,
            gather_output=False,
            bias=None,
            return_bias=False,
        )
        # Make callable
        class _WkvCallable:
            tp_size = 2
            tp_rank = 0
            output_size = N
            output_size_per_partition = N
            gather_output = False
            bias = None
            return_bias = False

            def __call__(self, inp):
                return _wkv(inp)

        e = types.SimpleNamespace(
            layer_hash_index=hash_idx,
            dim=N // 5,
            hc_mult=4,
            use_sequence_parallel=False,
            _batch=None,
            embed_tokens=types.SimpleNamespace(dp_size=1, tp_size=2, cpu_offload=False),
            staged_rows=_tensor_from_np(torch_mod, np.zeros((128, 1, K), dtype=np.float32)),
            wkv=_WkvCallable(),
            _gather_columns=lambda kv: kv,  # Lamport P2P active (no NCCL)
        )
        e.embed = lambda h, _lid=layer_idx: (
            log.append((cur[0].name, "embed", _lid)) or h.unsqueeze(1)
        )
        return e

    layers = [types.SimpleNamespace(engram=None) for _ in range(16)]
    layers[1].engram = _make_engram(1, 0, W1)
    layers[14].engram = _make_engram(14, 1, W14)

    vllm_cfg = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(use_ubatching=False),
        compilation_config=types.SimpleNamespace(cudagraph_mode=None, max_cudagraph_capture_size=32),
        scheduler_config=types.SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=256),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=5),
    )
    model = types.SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=16,
        vllm_config=vllm_cfg,
    )

    prefetcher = opt.adopt_engram_wkv_optimizations(
        model,
        enable_compact=True,
        enable_replicated=False,
        enable_early_gather=True,
    )
    assert prefetcher is not None
    assert len(unpooled_calls) == 1  # Used PR #74126 new_unpooled_stream()!
    assert prefetcher.schedule == {0: [1], 12: [14]}

    # Simulate _run_layers(0..15) with repetitive 128-row prefill input (16 unique rows -> compacted!).
    x1 = np.repeat(rng.standard_normal((16, K)).astype(np.float32), 8, axis=0)
    x14 = np.repeat(rng.standard_normal((12, K)).astype(np.float32), 11, axis=0)[:128]
    hashes = _tensor_from_np(
        torch_mod, np.stack([x1, x14], axis=1), dtype=torch_mod.float32
    )  # [128, 2, K]

    outputs: dict[int, np.ndarray] = {}
    for idx in range(16):
        prefetcher.maybe_launch(idx, hashes, None)
        log.append((cur[0].name, "decoder_layer", idx))
        if layers[idx].engram is not None:
            e = layers[idx].engram
            kv = e._track4_project_kv(hashes[:, e.layer_hash_index], None)
            outputs[idx] = _to_np(kv)

    # Verify bit-exact outputs for both Engram layers!
    np.testing.assert_allclose(outputs[1], x1 @ W1.T, atol=1e-5)
    np.testing.assert_allclose(outputs[14], x14 @ W14.T, atol=1e-5)

    # Verify overlap ordering:
    #   - L1 wkv ran on unpooled_engram_side BEFORE decoder_layer 0 with compacted 16 rows
    #   - L1 joined via wait_event right at layer 1
    #   - L14 wkv ran on unpooled_engram_side BEFORE decoder_layer 12 with compacted 12 rows
    #   - L14 joined via wait_event right at layer 14
    pos_wkv1 = log.index(("unpooled_engram_side", "wkv", 1, 16))
    pos_dec0 = log.index(("main", "decoder_layer", 0))
    pos_dec1 = log.index(("main", "decoder_layer", 1))
    pos_wkv14 = log.index(("unpooled_engram_side", "wkv", 14, 12))
    pos_dec12 = log.index(("main", "decoder_layer", 12))
    pos_dec14 = log.index(("main", "decoder_layer", 14))
    assert pos_wkv1 < pos_dec0 < pos_dec1 < pos_wkv14 < pos_dec12 < pos_dec14
    assert model._track4_engram_stats.early_launches == 2
    assert model._track4_engram_stats.early_hits == 2
    assert model._track4_engram_stats.compact_calls == 2

    # Piecewise CUDA graph mode MUST be refused at adoption when capture is enabled (default).
    bad_cg = types.SimpleNamespace(has_piecewise_cudagraphs=lambda: True)
    model.vllm_config.compilation_config.cudagraph_mode = bad_cg
    with pytest.raises(ValueError, match="piecewise"):
        opt.adopt_engram_wkv_optimizations(
            model, enable_compact=False, enable_replicated=False, enable_early_gather=True
        )

    # With VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE=0 (eager-prefill-only overlap), adoption
    # succeeds under piecewise CUDA graphs and disables side-stream launch during capture.
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE", "0")
    pf_eager = opt.adopt_engram_wkv_optimizations(
        model, enable_compact=False, enable_replicated=False, enable_early_gather=True
    )
    assert pf_eager is not None
    assert pf_eager.allow_capture is False


def test_early_gather_nccl_deadlock_guard(monkeypatch):
    """When TP=2 without Lamport column_gathers and without replicated prefill,
    never launch an NCCL all_gather on side_stream concurrently with main stream."""
    opt, torch_mod, _ = _load_engram_opt_mod(monkeypatch)
    opt.reset_engram_side_stream_cache()

    class _S:
        def wait_stream(self, _):
            pass

        def wait_event(self, _):
            pass

    class _E:
        def record(self, _):
            pass

    @contextmanager
    def _ctx(_):
        yield

    monkeypatch.setattr(opt, "_current_cuda_stream", lambda: _S())
    monkeypatch.setattr(torch_mod.cuda, "Event", _E)
    monkeypatch.setattr(torch_mod.cuda, "stream", _ctx)

    # Enforced NCCL wkv (tp_size=2, gather_output=True, _gather_columns=None, no replica).
    wkv = types.SimpleNamespace(tp_size=2, gather_output=True)
    e1 = types.SimpleNamespace(
        layer_hash_index=0,
        embed_tokens=types.SimpleNamespace(dp_size=1, tp_size=2),
        wkv=wkv,
        _gather_columns=None,
        _track4_replicated_wkv=None,
    )
    stats = opt.EngramWkvOptStats()
    pf = opt.EarlyEngramPrefetcher(
        engrams_by_layer={1: e1},
        start_layer=0,
        side_stream=_S(),
        allow_nccl_side=False,
        stats=stats,
    )
    hashes = _tensor_from_np(torch_mod, np.zeros((64, 1, 8), dtype=np.float32))
    launched = pf.maybe_launch(0, hashes)
    assert launched == 0
    assert not pf.has_pending(1)
    assert stats.early_inline_fallbacks == 1


# ---------------------------------------------------------------------------
# 5. Hybrid PLD edit-copy drafter: hit rates, fallback, rewrite, RAM, latency
# ---------------------------------------------------------------------------

def _simple_tokenize(text: str, vocab: dict[str, int]) -> list[int]:
    """Deterministic lightweight word/punct tokenizer for realistic code & JSON traces."""
    import re

    toks: list[int] = []
    for piece in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|\s+|[^\w\s]", text):
        tid = vocab.get(piece)
        if tid is None:
            tid = len(vocab) + 10
            vocab[piece] = tid
        toks.append(tid)
    return toks


def _simulate_speculative_trace(
    drafter: pld.HybridPLDDrafter,
    req_id: str,
    prompt_tokens: list[int],
    target_output_tokens: list[int],
    *,
    k: int = 5,
    dspark_acc_rate: int = 2,
) -> dict[str, Any]:
    """Simulate target-verified speculative decoding with PLD front-end + DSpark fallback."""
    drafter.ingest_tokens(req_id, prompt_tokens)
    pos = 0
    n_out = len(target_output_tokens)
    steps = 0
    dspark_calls = 0
    pld_bypasses = 0
    pld_accepted_tokens = 0
    pld_proposed_tokens = 0
    emitted: list[int] = []

    # First token emitted by target prefill (pending anchor token).
    pending = target_output_tokens[0]
    emitted.append(pending)
    pos = 1
    committed_since_last: list[int] = []

    while pos < n_out:
        steps += 1
        cur_pos = pos

        def _dspark_fallback() -> np.ndarray:
            nonlocal dspark_calls
            dspark_calls += 1
            # Simulate DSpark predicting `dspark_acc_rate` tokens accurately, rest wrong.
            arr = np.full((1, k), 999999, dtype=np.int32)
            for j in range(min(dspark_acc_rate, n_out - cur_pos)):
                arr[0, j] = target_output_tokens[cur_pos + j]
            return arr

        res = drafter.try_draft_batch(
            req_ids=[req_id],
            new_tokens_per_req=[committed_since_last],
            pending_tokens=[pending],
            num_draft_tokens=k,
            fallback_fn=_dspark_fallback,
        )

        # Exact target verification (100% lossless!).
        draft_row = res.draft_tokens[0]
        acc = 0
        first_rej: int | None = None
        for j in range(k):
            if pos + j < n_out and int(draft_row[j]) == target_output_tokens[pos + j]:
                acc += 1
            else:
                if pos + j < n_out:
                    first_rej = target_output_tokens[pos + j]
                break

        used_pld = bool(res.hit_mask[0])
        if not res.used_dspark:
            pld_bypasses += 1
        if used_pld:
            pld_proposed_tokens += k
            pld_accepted_tokens += acc

        drafter.observe_verification(
            req_ids=[req_id],
            accepted_counts=[acc],
            used_pld_mask=[used_pld],
            actual_first_rejected=[first_rej],
        )

        # Commit pending + accepted drafts; bonus token from target becomes next pending.
        committed_since_last = [pending] + target_output_tokens[pos : pos + acc]
        emitted.extend(target_output_tokens[pos : pos + acc])
        pos += acc
        if pos < n_out:
            pending = target_output_tokens[pos]
            emitted.append(pending)
            pos += 1

    # Zero target distribution change: emitted sequence MUST be bit-identical to target!
    assert emitted == target_output_tokens
    return {
        "steps": steps,
        "dspark_calls": dspark_calls,
        "pld_bypasses": pld_bypasses,
        "pld_bypass_rate": pld_bypasses / max(steps, 1),
        "pld_accepted_tokens": pld_accepted_tokens,
        "pld_proposed_tokens": pld_proposed_tokens,
        "tokens_per_step": n_out / max(steps, 1),
    }


def test_pld_realistic_python_code_edit_and_json_traces_with_latency():
    vocab: dict[str, int] = {}

    # 1. Realistic Python code-edit / file-rewrite trace (one helper modified, rest preserved)
    py_source = """
def compute_attention_scores(query, key, scale_factor, block_table, sliding_window):
    batch_size, num_heads, head_dim = query.shape
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale_factor
    if block_table is not None:
        mask = build_sparse_window_mask(block_table, sliding_window, batch_size)
        scores = scores.masked_fill(~mask, float("-inf"))
    attn_probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return attn_probs.to(query.dtype)

def run_engram_projection(hidden_states, staged_rows, wkv_weight, q_weight, k_weight):
    flat_rows = staged_rows.reshape(staged_rows.shape[0], -1)
    kv_out = torch.nn.functional.linear(flat_rows, wkv_weight)
    keys = kv_out[:, : hidden_states.shape[-1] * 4]
    values = kv_out[:, hidden_states.shape[-1] * 4 :]
    return hidden_states + gate_engram_stream(hidden_states, keys, values, q_weight, k_weight)
"""
    py_edited = """
def compute_attention_scores(query, key, scale_factor, block_table, sliding_window, eps=1e-6):
    batch_size, num_heads, head_dim = query.shape
    scores = torch.matmul(query, key.transpose(-1, -2)) * scale_factor
    if block_table is not None:
        mask = build_sparse_window_mask(block_table, sliding_window, batch_size)
        scores = scores.masked_fill(~mask, float("-inf"))
    attn_probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return attn_probs.clamp(min=eps).to(query.dtype)

def run_engram_projection(hidden_states, staged_rows, wkv_weight, q_weight, k_weight):
    flat_rows = staged_rows.reshape(staged_rows.shape[0], -1)
    kv_out = torch.nn.functional.linear(flat_rows, wkv_weight)
    keys = kv_out[:, : hidden_states.shape[-1] * 4]
    values = kv_out[:, hidden_states.shape[-1] * 4 :]
    return hidden_states + gate_engram_stream(hidden_states, keys, values, q_weight, k_weight)
"""
    prompt_py = _simple_tokenize("Edit the file to clamp attn_probs:\n" + py_source, vocab)
    output_py = _simple_tokenize(py_edited, vocab)

    drafter = pld.HybridPLDDrafter(pld.PLDConfig(min_ngram=3, max_ngram=8, max_draft_k=5))
    res_py = _simulate_speculative_trace(drafter, "py-edit-1", prompt_py, output_py, k=5)
    assert res_py["pld_bypass_rate"] >= 0.65, f"low Python code-edit PLD rate: {res_py}"
    assert res_py["pld_accepted_tokens"] / max(res_py["pld_proposed_tokens"], 1) >= 0.80
    assert res_py["tokens_per_step"] >= 4.0

    # 2. Realistic repeated JSON schema / structured records trace
    json_records = "\n".join(
        f'{{"service": "drugadopt-dash", "layer": {i}, "quant_code": "fq4", '
        f'"status": "verified", "max_abs_err": 0.0012, "tp_world_size": 2}}'
        for i in range(16)
    )
    prompt_json = _simple_tokenize("Re-emit these telemetry rows as JSON:\n" + json_records[:400], vocab)
    output_json = _simple_tokenize(json_records, vocab)

    drafter_json = pld.HybridPLDDrafter(pld.PLDConfig(min_ngram=3, max_ngram=8, max_draft_k=7))
    res_json = _simulate_speculative_trace(drafter_json, "json-1", prompt_json, output_json, k=6)
    assert res_json["pld_bypass_rate"] >= 0.65, f"low JSON PLD rate: {res_json}"
    assert drafter_json.stats.avg_lookup_us < 200.0, (
        f"PLD lookup too slow: {drafter_json.stats.avg_lookup_us:.1f} us/step (limit 200 us)"
    )

    # 3. Microbenchmark on realistic 2048-token prompt with 200 decode steps: < 0.2 ms/step (< 50 us typical)
    bench_drafter = pld.HybridPLDDrafter(pld.PLDConfig(min_ngram=3, max_ngram=8, max_draft_k=5))
    long_prompt = (prompt_py * 12)[:2048]
    bench_drafter.ingest_tokens("bench", long_prompt)
    t0 = time.perf_counter()
    for step in range(200):
        idx = (step * 5) % (len(long_prompt) - 10)
        bench_drafter.try_draft_batch(
            req_ids=["bench"],
            new_tokens_per_req=[long_prompt[idx : idx + 2]],
            pending_tokens=[long_prompt[idx + 2]],
            num_draft_tokens=5,
        )
    elapsed_ms_per_step = (time.perf_counter() - t0) * 1000.0 / 200.0
    assert elapsed_ms_per_step < 0.2, f"PLD step latency {elapsed_ms_per_step:.4f} ms >= 0.2 ms"


def test_pld_exact_fallback_partial_splice_cooldown_rename_and_ram_budget():
    # 1. Exact fallback to DSpark on complete miss
    drafter = pld.HybridPLDDrafter(pld.PLDConfig(min_ngram=3, max_ngram=8, max_draft_k=5))
    drafter.ingest_tokens("r_miss", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    dspark_called = [0]
    expected_neural = np.array([[101, 102, 103, 104, 105]], dtype=np.int32)

    def _fallback():
        dspark_called[0] += 1
        return expected_neural

    res_miss = drafter.try_draft_batch(
        req_ids=["r_miss"],
        new_tokens_per_req=[[]],
        pending_tokens=[999],
        num_draft_tokens=5,
        fallback_fn=_fallback,
    )
    assert res_miss.used_dspark is True
    assert dspark_called[0] == 1
    assert not res_miss.hit_mask[0]
    np.testing.assert_array_equal(res_miss.draft_tokens, expected_neural)

    # 2. Mixed batch (req0 hits PLD, req1 misses -> calls DSpark & splices req0 PLD + req1 DSpark)
    drafter.ingest_tokens("r_hit", [10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20])
    mixed_neural = np.array(
        [[501, 502, 503, 504, 505], [601, 602, 603, 604, 605]], dtype=np.int32
    )
    res_mix = drafter.try_draft_batch(
        req_ids=["r_hit", "r_miss"],
        new_tokens_per_req=[[], []],
        pending_tokens=[30, 888],
        num_draft_tokens=5,
        fallback_fn=lambda: mixed_neural,
    )
    assert res_mix.used_dspark is True
    assert bool(res_mix.hit_mask[0]) is True
    assert bool(res_mix.hit_mask[1]) is False
    np.testing.assert_array_equal(res_mix.draft_tokens[0], [40, 50, 60, 70, 80])
    np.testing.assert_array_equal(res_mix.draft_tokens[1], mixed_neural[1])

    # 3. Sampling eligibility checks
    assert pld.is_sampling_eligible(0.0, 0.5, 40, greedy_only=True)
    assert pld.is_sampling_eligible(0.8, 1.0, 0, greedy_only=False)
    assert not pld.is_sampling_eligible(0.8, 1.0, 0, greedy_only=True)
    assert not pld.is_sampling_eligible(0.8, 0.95, 0, greedy_only=False)
    assert not pld.is_sampling_eligible(0.8, 1.0, 20, greedy_only=False)
    assert not pld.is_sampling_eligible(float("nan"), 1.0, 0, greedy_only=False)

    # Ineligible sampling metadata forces DSpark fallback even on exact n-gram match!
    res_inel = drafter.try_draft_batch(
        req_ids=["r_hit"],
        new_tokens_per_req=[[]],
        pending_tokens=[30],
        num_draft_tokens=5,
        sampling_metas=[{"temperature": 0.7, "top_p": 0.9, "top_k": 0}],
        fallback_fn=lambda: expected_neural,
    )
    assert res_inel.used_dspark is True
    assert not res_inel.hit_mask[0]
    np.testing.assert_array_equal(res_inel.draft_tokens, expected_neural)

    # 4. Adaptive cooldown gate: 2 consecutive low accepts silence short matches for 2 steps,
    #    while strong >= 6-gram matches still pass!
    cd = pld.HybridPLDDrafter(pld.PLDConfig(min_ngram=3, max_ngram=8, max_draft_k=5, strong_match_len=6))
    # Prompt contains 3-gram [1,2,3] -> [4,5,6,7,8] AND 6-gram [11,12,13,14,15,16] -> [17,18,19,20,21]
    cd.ingest_tokens("c", [1, 2, 3, 4, 5, 6, 7, 8, 99, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 98, 1, 2])
    for _ in range(2):
        r = cd.try_draft_batch(["c"], [[]], [3], 5)
        assert r.hit_mask[0]
        cd.observe_verification(["c"], [0], [True])
    # Now in cooldown (2 steps): 3-gram match [1,2,3] is blocked!
    r_blk1 = cd.try_draft_batch(["c"], [[]], [3], 5)
    assert not r_blk1.hit_mask[0]
    # Strong 6-gram match [11..16] STILL passes during cooldown!
    r_strong = cd.try_draft_batch(["c"], [[11, 12, 13, 14, 15]], [16], 5)
    assert r_strong.hit_mask[0] and r_strong.match_lens[0] >= 6
    np.testing.assert_array_equal(r_strong.draft_tokens[0], [17, 18, 19, 20, 21])

    # 5. Token-level 1-token rename learner inside edit window (old_tok=400 -> new_tok=500)
    rw = pld.HybridPLDDrafter(pld.PLDConfig(min_ngram=3, max_ngram=8, max_draft_k=5))
    # Prompt has 3 distinct lines sharing identifier 400 with unique arguments (51/52/53).
    l1 = [10, 20, 30, 400, 51, 61, 71]
    l2 = [10, 20, 30, 400, 52, 62, 72]
    l3 = [10, 20, 30, 400, 53, 63, 73]
    rw.ingest_tokens("rw", l1 + l2 + l3 + [99, 10, 20])
    # Line 1: anchor [10,20,30] -> predicts 400, target emits 500 (confirmation #1).
    r1 = rw.try_draft_batch(["rw"], [[]], [30], 5)
    assert r1.hit_mask[0] and int(r1.draft_tokens[0, 0]) == 400
    rw.observe_verification(["rw"], [0], [True], actual_first_rejected=[500])
    # Line 2: anchor [51,61,71] -> predicts [10,20,30,400,52], accept 3 ([10,20,30]), reject 400->500 (#2)
    # and sets edit_cursor cleanly inside l2!
    r2 = rw.try_draft_batch(["rw"], [[30, 500, 51, 61]], [71], 5)
    assert r2.hit_mask[0] and tuple(r2.draft_tokens[0].tolist()) == (10, 20, 30, 400, 52)
    rw.observe_verification(["rw"], [3], [True], actual_first_rejected=[500])
    # Line 3 (never seen with 500 yet!): anchor [52,62,72] matches l2->l3 in edit window,
    # and confident rename rule (400 -> 500) rewrites 400 -> 500 in the draft directly!
    r3 = rw.try_draft_batch(["rw"], [[71, 10, 20, 30, 500, 52, 62]], [72], 5)
    assert r3.hit_mask[0]
    np.testing.assert_array_equal(r3.draft_tokens[0], [10, 20, 30, 500, 53])
    assert rw.stats.pld_rewrite_hits >= 1

    # 6. Host RAM cap (<64 MiB default, tested tightly at 2 MiB budget) + ring wraparound
    capped = pld.HybridPLDDrafter(
        pld.PLDConfig(ring_capacity=4096, max_host_bytes=2 * 1024 * 1024)
    )
    rng = np.random.default_rng(11)
    for req_i in range(25):
        toks = rng.integers(0, 50000, size=6000, dtype=np.int32)  # exceeds ring_capacity=4096!
        capped.ingest_tokens(f"req-{req_i}", toks)
    assert capped.host_ram_bytes() <= 2 * 1024 * 1024
    assert capped.stats.evicted_requests > 0
    capped.finish_requests(list(capped._states.keys()))
    assert capped.num_active_requests() == 0
    assert capped.host_ram_bytes() == 0


# ---------------------------------------------------------------------------
# 6. patch_track4_engram_pld.py: SHA-256, apply, idempotency, check, revert
# ---------------------------------------------------------------------------

def _make_synthetic_vllm_tree(root: Path) -> dict[str, str]:
    """Create minimal synthetic vLLM 0.35.0 files containing exact real Track 4 anchors."""
    files = {
        "models/deepseek_v41/common/engram.py": (
            "class Engram:\n"
            "    def forward(self, hidden_states, hash_ids, token_mask=None):\n"
            "        if self._batch is not None:\n"
            "            kv = self.wkv(self._batch.wkv_input(self, hash_ids.shape[0]))\n"
            "        else:\n"
            "            kv = self.wkv(self.embed(hash_ids).flatten(-2))\n"
            "        if self._gather_columns is not None:\n"
            "            kv = self._gather_columns(kv)\n"
            "        return kv\n"
        ),
        "models/deepseek_v41/nvidia/model.py": (
            "class DeepseekV4Model:\n"
            "    def __init__(self, vllm_config):\n"
            "        self.column_gathers = False\n"
            "        self.engram_layout = None\n"
            "        if self.column_gathers:\n"
            "            self._init_engram_column_gathers(vllm_config)\n"
            "        self.norm = None\n"
            "\n"
            "    def _run_layers(self, layer_ids, hidden_states, positions, input_ids,\n"
            "                    pre_mix, post_mix, res_mix, residual, aux,\n"
            "                    engram_hashes=None, engram_mask=None):\n"
            "        mega_gate_metadata = self._mega_gate_metadata(input_ids)\n"
            "        for idx in layer_ids:\n"
            "            hidden_states, residual, post_mix, res_mix, pre_mix, previous_aux = (\n"
            "                self.layers[idx](hidden_states)\n"
            "            )\n"
            "        return hidden_states\n"
        ),
        "models/deepseek_v41/nvidia/dspark.py": (
            "import torch\n"
            "\n"
            "class DSparkDeepseekV4ForCausalLM:\n"
            "    def __init__(self, vllm_config):\n"
            "        self.set_moe_parameters()\n"
            "\n"
            "    # --- Hooks used by the speculator -------------------------------------\n"
            "\n"
            "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n"
            "        return self.model.embed_input_ids(input_ids)\n"
        ),
    }
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return files


def test_patch_track4_engram_pld_sha256_apply_check_revert_idempotency(tmp_path: Path, monkeypatch):
    vllm_root = tmp_path / "vllm"
    originals = _make_synthetic_vllm_tree(vllm_root)

    # 1. Without --force, mismatched SHA-256 MUST fail atomically (no files mutated!).
    with pytest.raises(patcher.PatchError, match="sha256"):
        patcher.apply(vllm_root, SERVE_DIR, force=False)
    for rel, orig in originals.items():
        assert (vllm_root / rel).read_text(encoding="utf-8") == orig
        assert not (vllm_root / (rel + patcher.BACKUP_SUFFIX)).exists()
    for _src, dst_rel in patcher.RUNTIME_FILES:
        assert not (vllm_root / dst_rel).exists()

    # 2. Apply with --force on synthetic fixtures: patches all 3 files + installs 2 runtimes.
    notes_1 = patcher.apply(vllm_root, SERVE_DIR, force=True)
    assert any("engram.py: patched" in n for n in notes_1)
    assert any("model.py: patched" in n for n in notes_1)
    assert any("dspark.py: patched" in n for n in notes_1)
    assert any("dsv41_engram_wkv_opt.py: installed" in n for n in notes_1)
    assert any("dsv41_pld_drafter.py: installed" in n for n in notes_1)

    for rel in originals:
        src = (vllm_root / rel).read_text(encoding="utf-8")
        assert patcher.MARKER in src
        ast.parse(src, filename=rel)

    # 3. Idempotent re-apply succeeds cleanly with "already patched".
    notes_2 = patcher.apply(vllm_root, SERVE_DIR, force=True)
    assert any("engram.py: already patched" in n for n in notes_2)
    assert any("model.py: already patched" in n for n in notes_2)
    assert any("dspark.py: already patched" in n for n in notes_2)

    # 4. Check passes; tampering with an installed runtime fails check loudly.
    ok_notes = patcher.check(vllm_root, SERVE_DIR, force=True)
    assert len(ok_notes) == len(patcher.PATCHES) + len(patcher.RUNTIME_FILES)

    rt_dst = vllm_root / patcher.RUNTIME_FILES[0][1]
    rt_orig_bytes = rt_dst.read_bytes()
    rt_dst.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(patcher.PatchError, match="differs"):
        patcher.check(vllm_root, SERVE_DIR, force=True)
    rt_dst.write_bytes(rt_orig_bytes)

    # 5. Revert restores exact original bytes and removes runtime files & backups.
    rev_notes = patcher.revert(vllm_root, force=True)
    assert any("engram.py: restored" in n for n in rev_notes)
    assert any("dsv41_pld_drafter.py: removed" in n for n in rev_notes)
    for rel, orig in originals.items():
        assert (vllm_root / rel).read_text(encoding="utf-8") == orig
        assert not (vllm_root / (rel + patcher.BACKUP_SUFFIX)).exists()
    for _src, dst_rel in patcher.RUNTIME_FILES:
        assert not (vllm_root / dst_rel).exists()

    # 6. Strict SHA-256 mode (force=False) succeeds when digests match pinned expectations.
    pinned = tuple(
        patcher.FilePatch(
            target=fp.target,
            expected_sha256s=(
                hashlib.sha256(originals[fp.target].encode("utf-8")).hexdigest(),
            ),
            edits=fp.edits,
        )
        for fp in patcher.PATCHES
    )
    monkeypatch.setattr(patcher, "PATCHES", pinned)
    assert patcher.main(["--apply", "--vllm-root", str(vllm_root), "--src-dir", str(SERVE_DIR)]) == 0
    assert patcher.main(["--check", "--vllm-root", str(vllm_root), "--src-dir", str(SERVE_DIR)]) == 0
    assert patcher.main(["--revert", "--vllm-root", str(vllm_root), "--src-dir", str(SERVE_DIR)]) == 0
    for rel, orig in originals.items():
        assert (vllm_root / rel).read_text(encoding="utf-8") == orig
