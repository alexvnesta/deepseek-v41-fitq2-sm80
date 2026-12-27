# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU unit tests & latency microbenchmarks for Hy4.1 C11 Engram FastIO + double-buffered staging."""
from __future__ import annotations

import ctypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "serve"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hy41_sm80.hy41_engram_offload import (
    DoubleBufferedStaging,
    Hy41EngramOffloadManager,
    is_fastio_available,
    load_hy41_engram_fastio,
    resolve_fastio_enabled,
)
from hy41_sm80.test_hy41_engram_offload import _build_synthetic_hy41_checkpoint


# ---------------------------------------------------------------------------
# 1. Direct C ABI & bit-exact parity (decode inline + prefill pthread pool)
# ---------------------------------------------------------------------------

def test_fastio_so_loaded_and_direct_c_abi_parity(tmp_path: Path) -> None:
    assert is_fastio_available(), "_hy41_engram_fastio.so must be compiled before running tests"
    lib = load_hy41_engram_fastio()
    assert lib is not None
    assert lib.hy41_fastio_abi_version() == 1

    truth = _build_synthetic_hy41_checkpoint(tmp_path, layers=(1,), num_rows_per_layer=(4096,))
    rng = np.random.default_rng(12345)

    with (
        Hy41EngramOffloadManager(tmp_path, total_cache_mib=4.0, local_layers=(1,), fastio=True) as mgr_c,
        Hy41EngramOffloadManager(tmp_path, total_cache_mib=4.0, local_layers=(1,), fastio=False) as mgr_py,
    ):
        assert mgr_c.fastio_enabled is True
        assert mgr_py.fastio_enabled is False

        stream_c = mgr_c.streams[1]
        fd = stream_c.reader._ensure_fd()
        data_off = int(stream_c.reader._data_off)
        n_rows = stream_c.num_rows
        dim = stream_c.dim

        # Test both decode (inline <= 128) and prefill (pthread pool > 128)
        for tokens, cols, n_threads in [
            (1, 16, 8),     # 16 hashes (inline)
            (8, 16, 8),     # 128 hashes (inline boundary)
            (9, 16, 4),     # 144 hashes (just over inline -> pthread pool)
            (64, 16, 4),    # 1024 hashes (pthread pool)
            (512, 16, 8),   # 8192 hashes (prefill pthread pool)
        ]:
            hashes = rng.integers(-64, n_rows + 64, size=(tokens, cols), dtype=np.int64)
            # Inject explicit boundary values
            hashes[0, 0] = -1
            hashes[0, 1] = 0
            hashes[0, 2] = n_rows - 1
            hashes[0, 3] = n_rows
            hashes[0, 4] = -999999

            ref = mgr_py.lookup_sync(1, hashes)
            got_mgr = mgr_c.lookup_sync(1, hashes)
            assert np.array_equal(got_mgr, ref), f"Mismatch for shape ({tokens}, {cols})"

            # Also verify direct hy41_gather_bf16_rows C symbol
            flat = np.ascontiguousarray(hashes.reshape(-1), dtype=np.int64)
            direct_out = np.full((tokens * cols, dim), 0xBEEF, dtype="<u2")
            rc = lib.hy41_gather_bf16_rows(
                fd,
                data_off,
                n_rows,
                dim,
                flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                flat.size,
                direct_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                n_threads,
            )
            assert rc == 0
            assert np.array_equal(direct_out.reshape(tokens, cols, dim), ref)

            # Spot-check against ground truth table
            valid = (hashes >= 0) & (hashes < n_rows)
            assert np.all(got_mgr[~valid] == 0)
            valid_idx = np.nonzero(valid)
            assert np.array_equal(got_mgr[valid_idx], truth[1][hashes[valid_idx]])


def test_fastio_tp_vocab_slice_noncontiguous_and_concurrent_pool(tmp_path: Path) -> None:
    _build_synthetic_hy41_checkpoint(tmp_path, layers=(1, 11), num_rows_per_layer=(2048, 2048))
    rng = np.random.default_rng(999)

    with (
        Hy41EngramOffloadManager(
            tmp_path,
            total_cache_mib=4.0,
            local_layers=(1, 11),
            vocab_ranges={1: (256, 1024), 11: (512, 1536)},
            max_staged_tokens=256,
            n_hash_cols=16,
            fastio=True,
            fastio_threads=6,
        ) as mgr_c,
        Hy41EngramOffloadManager(
            tmp_path,
            total_cache_mib=4.0,
            local_layers=(1, 11),
            vocab_ranges={1: (256, 1024), 11: (512, 1536)},
            max_staged_tokens=256,
            n_hash_cols=16,
            fastio=False,
        ) as mgr_py,
    ):
        # Non-contiguous staging slice: n_cols=8 inside 16-col staging buffer (TP=2 shape)
        h_tp = rng.integers(-16, 2064, size=(32, 8), dtype=np.int64)
        ref_tp = mgr_py.lookup_sync(1, h_tp, use_staging=True)
        got_tp = mgr_c.lookup_sync(1, h_tp, use_staging=True)
        assert np.array_equal(got_tp, ref_tp)

        # Concurrent multi-caller stress on the shared global pthread pool
        batches = [
            (1 if i % 2 == 0 else 11, rng.integers(-10, 2060, size=(64, 16), dtype=np.int64))
            for i in range(8)
        ]
        refs = [mgr_py.lookup_sync(lid, h) for lid, h in batches]
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(mgr_c.lookup_sync, lid, h) for lid, h in batches]
            gots = [f.result() for f in futs]
        for got, ref in zip(gots, refs):
            assert np.array_equal(got, ref)


def test_fastio_env_toggle_and_missing_so_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build_synthetic_hy41_checkpoint(tmp_path, layers=(1,), num_rows_per_layer=(256,))

    monkeypatch.setenv("HY41_ENGRAM_FASTIO", "0")
    assert resolve_fastio_enabled() is False
    with Hy41EngramOffloadManager(tmp_path, total_cache_mib=1.0, local_layers=(1,)) as mgr_off:
        assert mgr_off.fastio_enabled is False

    monkeypatch.setenv("HY41_ENGRAM_FASTIO", "1")
    assert resolve_fastio_enabled() is True
    with Hy41EngramOffloadManager(tmp_path, total_cache_mib=1.0, local_layers=(1,)) as mgr_on:
        assert mgr_on.fastio_enabled is True

    # Missing .so path falls back cleanly to Python LRU without error
    monkeypatch.setenv("HY41_ENGRAM_FASTIO_SO", str(tmp_path / "does_not_exist.so"))
    assert is_fastio_available() is False
    assert resolve_fastio_enabled() is False
    with Hy41EngramOffloadManager(tmp_path, total_cache_mib=1.0, local_layers=(1,)) as mgr_fb:
        assert mgr_fb.fastio_enabled is False
        h = np.array([[0, 1, 2, -1]], dtype=np.int64)
        out = mgr_fb.lookup_sync(1, h)
        assert out.shape == (1, 4, 96)
        assert np.all(out[0, 3] == 0)


# ---------------------------------------------------------------------------
# 2. Double-buffered pinned staging slot alternation & H2D event safety
# ---------------------------------------------------------------------------

class _MockCudaEvent:
    """CPU-runnable mock for torch.cuda.Event verifying record/synchronize ordering."""

    def __init__(self, slot: int, log: list[tuple[str, int]]) -> None:
        self.slot = slot
        self.log = log
        self.record_count = 0
        self.sync_count = 0

    def record(self, stream: object = None) -> None:
        self.record_count += 1
        self.log.append(("record", self.slot))

    def synchronize(self) -> None:
        self.sync_count += 1
        self.log.append(("sync", self.slot))


def test_double_buffer_slot_alternation_and_event_sync(tmp_path: Path) -> None:
    truth = _build_synthetic_hy41_checkpoint(tmp_path, layers=(1,), num_rows_per_layer=(512,))

    # Standalone DoubleBufferedStaging alternation + event sync verification
    log: list[tuple[str, int]] = []
    db = DoubleBufferedStaging(max_tokens=8, n_hash_cols=16, dim=96, pin_memory=False)
    db.events[0] = _MockCudaEvent(0, log)
    db.events[1] = _MockCudaEvent(1, log)

    s0, buf0 = db.acquire_slot()
    s1, buf1 = db.acquire_slot()
    assert (s0, s1) == (0, 1)
    assert buf0 is not buf1
    assert buf0 is db.buffers[0] and buf1 is db.buffers[1]
    db.record_h2d(0)
    db.record_h2d(1)

    # Re-acquiring slot 0 must synchronize slot 0's event before overwrite
    s2, buf2 = db.acquire_slot()
    assert s2 == 0 and buf2 is buf0
    assert db.events[0].record_count == 1
    assert db.events[0].sync_count == 2  # initial acquire + re-acquire
    assert log[-1] == ("sync", 0)

    # End-to-end manager prefetch_async: step 1 (slot 1) must NOT clobber step 0 (slot 0)
    with Hy41EngramOffloadManager(
        tmp_path,
        total_cache_mib=1.0,
        local_layers=(1,),
        max_staged_tokens=8,
        n_hash_cols=16,
        fastio=True,
    ) as mgr:
        db_mgr = mgr.staging_buffers[1]
        mgr_log: list[tuple[str, int]] = []
        db_mgr.events[0] = _MockCudaEvent(0, mgr_log)
        db_mgr.events[1] = _MockCudaEvent(1, mgr_log)

        h0 = np.arange(0, 32, dtype=np.int64).reshape(2, 16)
        h1 = np.arange(64, 96, dtype=np.int64).reshape(2, 16)
        h2 = np.arange(128, 160, dtype=np.int64).reshape(2, 16)

        handle0 = mgr.prefetch_async(1, h0, use_staging=True)
        out0 = mgr.wait(handle0)
        handle0.record_h2d()
        assert handle0.staging_slot == 0
        assert np.array_equal(out0, truth[1][h0])

        # Prefetch step 1 into slot 1; slot 0 must remain untouched
        handle1 = mgr.prefetch_async(1, h1, use_staging=True)
        out1 = mgr.wait(handle1)
        handle1.record_h2d()
        assert handle1.staging_slot == 1
        assert np.array_equal(out1, truth[1][h1])
        assert np.array_equal(db_mgr.slice_u16(2, 16, slot=0), truth[1][h0])
        assert np.array_equal(db_mgr.slice_u16(2, 16, slot=1), truth[1][h1])

        # Prefetch step 2 wraps back to slot 0 after synchronizing slot 0's H2D event
        handle2 = mgr.prefetch_async(1, h2, use_staging=True)
        out2 = mgr.wait(handle2)
        assert handle2.staging_slot == 0
        assert np.array_equal(out2, truth[1][h2])
        assert np.array_equal(db_mgr.slice_u16(2, 16, slot=1), truth[1][h1])
        assert ("record", 0) in mgr_log and ("sync", 0) in mgr_log


# ---------------------------------------------------------------------------
# 3. Latency microbenchmark: C FastIO vs Python LRU (decode & prefill)
# ---------------------------------------------------------------------------

def test_fastio_microbenchmark_decode_and_prefill(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Benchmark C hy41_engram_fastio vs Python LRU on decode (8x16) and prefill (512x16)."""
    n_rows = 32768
    _build_synthetic_hy41_checkpoint(tmp_path, layers=(1,), num_rows_per_layer=(n_rows,))
    rng = np.random.default_rng(20261227)

    decode_hashes = rng.integers(0, n_rows, size=(8, 16), dtype=np.int64)      # 128 hashes
    prefill_hashes = rng.integers(0, n_rows, size=(512, 16), dtype=np.int64)   # 8192 hashes

    # Use a small cache (misses simulate cold/rolling rows, plus warm page cache in OS)
    with (
        Hy41EngramOffloadManager(
            tmp_path,
            total_cache_mib=2.0,
            local_layers=(1,),
            max_staged_tokens=512,
            n_hash_cols=16,
            fastio=True,
            fastio_threads=8,
        ) as mgr_c,
        Hy41EngramOffloadManager(
            tmp_path,
            total_cache_mib=2.0,
            local_layers=(1,),
            max_staged_tokens=512,
            n_hash_cols=16,
            fastio=False,
        ) as mgr_py,
    ):
        # Warm OS page cache and verify bit-exact parity before timing
        ref_dec = mgr_py.lookup_sync(1, decode_hashes, use_staging=True).copy()
        got_dec = mgr_c.lookup_sync(1, decode_hashes, use_staging=True).copy()
        assert np.array_equal(got_dec, ref_dec)

        ref_pre = mgr_py.lookup_sync(1, prefill_hashes, use_staging=True).copy()
        got_pre = mgr_c.lookup_sync(1, prefill_hashes, use_staging=True).copy()
        assert np.array_equal(got_pre, ref_pre)

        # Decode benchmark (8 tokens x 16 heads = 128 hashes, 50 iters)
        n_dec_iters = 50
        t0 = time.perf_counter()
        for _ in range(n_dec_iters):
            mgr_py.streams[1].cache.clear()
            mgr_py.lookup_sync(1, decode_hashes, use_staging=True)
        py_dec_ms = (time.perf_counter() - t0) * 1000.0 / n_dec_iters

        t0 = time.perf_counter()
        for _ in range(n_dec_iters):
            mgr_c.lookup_sync(1, decode_hashes, use_staging=True)
        c_dec_ms = (time.perf_counter() - t0) * 1000.0 / n_dec_iters

        # Prefill benchmark (512 tokens x 16 heads = 8192 hashes, 10 iters)
        n_pre_iters = 10
        t0 = time.perf_counter()
        for _ in range(n_pre_iters):
            mgr_py.streams[1].cache.clear()
            mgr_py.lookup_sync(1, prefill_hashes, use_staging=True)
        py_pre_ms = (time.perf_counter() - t0) * 1000.0 / n_pre_iters

        t0 = time.perf_counter()
        for _ in range(n_pre_iters):
            mgr_c.lookup_sync(1, prefill_hashes, use_staging=True)
        c_pre_ms = (time.perf_counter() - t0) * 1000.0 / n_pre_iters

        dec_speedup = py_dec_ms / max(c_dec_ms, 1e-9)
        pre_speedup = py_pre_ms / max(c_pre_ms, 1e-9)

        with capsys.disabled():
            print(
                f"\n[FASTIO BENCH] Decode (8x16=128):  C={c_dec_ms:.3f} ms vs Py={py_dec_ms:.3f} ms "
                f"({dec_speedup:.2f}x speedup)"
            )
            print(
                f"[FASTIO BENCH] Prefill (512x16=8192): C={c_pre_ms:.3f} ms vs Py={py_pre_ms:.3f} ms "
                f"({pre_speedup:.2f}x speedup)"
            )

        assert c_dec_ms < py_dec_ms, f"Expected C fastio ({c_dec_ms:.3f}ms) < Py ({py_dec_ms:.3f}ms)"
        assert c_pre_ms < py_pre_ms, f"Expected C fastio ({c_pre_ms:.3f}ms) < Py ({py_pre_ms:.3f}ms)"
