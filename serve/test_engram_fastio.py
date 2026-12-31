# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU-only parity tests for dsv41_engram_fastio.py against the shipped disk_engram.py.

Run inside the serving image (no GPU needed; gcc builds the reader into a temp dir):
  python3 -m pytest -q -p no:cacheprovider test_engram_fastio.py

The claim under test: for any sequence of steps, the fast path leaves the same bytes in
the stager's host buffers (weight rows, scale rows, row map) and the same decoded rows
in `staged_rows` as the shipped `DiskEngramStager.stage_step`.

Synthetic tests use a table file whose planes start at odd offsets, so rows straddle
4 KiB pages. Set ENGRAM_FASTIO_REAL_SHARD=/mnt/ple/dsv41-engram/model-00047-of-00048.safetensors
to also compare random rows of a real 101 GB shard (offsets beyond 2**32), and
ENGRAM_FASTIO_TEST_DIR to put the synthetic file on a filesystem that supports O_DIRECT.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dsv41_engram_fastio as fio  # noqa: E402

de = pytest.importorskip("vllm.models.deepseek_v41.common.disk_engram")
from vllm.models.deepseek_v41.common.mm_preprocess import (  # noqa: E402
    IMAGE_SENTINEL_BASE_ID,
    image_sentinel_mask,
)

DIM, BLOCK, SCALE_DIM = 256, 32, 8
ROWS = 120_000                      # rows in the synthetic table
OWN_LO, OWN_HI = 20_000, 110_000    # the rows this "rank" owns
LAYERS, COLS, TOTAL_COLS = 2, 12, 24
MAX_TOKENS = 1024
DEPTH = 2
W_OFF = 1237                        # odd offsets: every 16th weight row straddles a page
S_OFF = W_OFF + ROWS * DIM + 3


@pytest.fixture(scope="session")
def lib(tmp_path_factory):
    out = tmp_path_factory.mktemp("lib") / "libengram_fastio.so"
    subprocess.run(
        ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-pthread",
         "-o", str(out), str(HERE / "engram_fastio.c")],
        check=True,
    )
    os.environ["VLLM_DSV41_ENGRAM_FASTIO_LIB"] = str(out)
    return fio.load_library(str(out))


@pytest.fixture(scope="session")
def table_file(tmp_path_factory):
    base = os.environ.get("ENGRAM_FASTIO_TEST_DIR")
    root = Path(base) if base else tmp_path_factory.mktemp("table")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"engram-fastio-test-{os.getpid()}.bin"
    rng = np.random.default_rng(20261219)
    with open(path, "wb") as f:
        f.write(rng.integers(0, 256, W_OFF, dtype=np.uint8).tobytes())
        f.write(rng.integers(0, 256, ROWS * DIM, dtype=np.uint8).tobytes())
        f.write(b"\x00\x01\x02")
        # ue8m0 exponents near 127 keep the decoded values finite
        f.write(rng.integers(120, 134, ROWS * SCALE_DIM, dtype=np.uint8).tobytes())
        f.write(rng.integers(0, 256, 777, dtype=np.uint8).tobytes())
    yield str(path)
    path.unlink(missing_ok=True)


def make_table(path, own=(OWN_LO, OWN_HI), w_off=W_OFF, s_off=S_OFF, rows=ROWS, head_start=0,
               part_cols=COLS, total_cols=TOTAL_COLS):
    table = de.DiskOffloadEngramTable(
        num_embeddings=rows, dim=DIM, block_size=BLOCK, packed_fp4=False, head_start=head_start,
        part_n_hash_cols=part_cols, n_hash_cols=total_cols, vocab_start_idx=own[0],
        vocab_end_idx=own[1],
    )
    w = torch.empty((0, DIM), dtype=torch.float8_e4m3fn)
    w._disk_engram_source = de.DiskEngramSource(path, w_off, (rows, DIM), torch.float8_e4m3fn)
    s = torch.empty((0, SCALE_DIM), dtype=torch.uint8)
    s._disk_engram_source = de.DiskEngramSource(path, s_off, (rows, SCALE_DIM), torch.uint8)
    table.bind_from_tensor("weight", w)
    table.bind_from_tensor("scale", s)
    return table


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def direct_ok(path) -> bool:
    try:
        os.close(os.open(path, os.O_RDONLY | os.O_DIRECT))
        return True
    except OSError:
        return False


class FakeHash:
    """Stand-in for NgramHashState on the CPU: the id of (layer, column) at a position
    depends on that token and its one or two predecessors, taken from the chunk or, at
    the chunk start, from the lookback row (column c = token at start - 1 - c), which is
    the layout of the real kernel. Image sentinels and their n-grams are dead (-1)."""

    def __init__(self, layers=LAYERS, total_cols=TOTAL_COLS, lo=OWN_LO - 700, hi=OWN_HI + 700):
        self.layers, self.total_cols, self.lo, self.hi = layers, total_cols, lo, hi
        self.calls = 0

    def ensure_cache(self) -> bool:
        return True

    def __call__(self, input_ids, positions, query_start_loc, dead_mask, lookback, lookback_dead):
        self.calls += 1
        n = input_ids.shape[0]
        out = torch.empty((n, self.layers, self.total_cols), dtype=torch.int32)
        qsl = query_start_loc.tolist()
        for r in range(len(qsl) - 1):
            a, b = qsl[r], qsl[r + 1]
            if b <= a:
                continue
            tok = input_ids[a:b].to(torch.int64)
            dead = dead_mask[a:b].clone()
            p1 = torch.cat([lookback[r, 0:1].to(torch.int64), tok[:-1]])
            d1 = torch.cat([lookback_dead[r, 0:1], dead[:-1]])
            p2 = torch.cat([lookback[r, 1:2].to(torch.int64), p1[:-1]])
            d2 = torch.cat([lookback_dead[r, 1:2], d1[:-1]])
            pos = positions[a:b].to(torch.int64)
            for layer in range(self.layers):
                for col in range(self.total_cols):
                    key = tok * 1_000_003 + p1 * 998_244_353 + (layer * 131 + col) * 7_919
                    blocked = dead | d1 | (pos < 1)
                    if col >= self.total_cols // 2:        # the 3-gram half
                        key = key + p2 * 1_000_000_007
                        blocked = blocked | d2 | (pos < 2)
                    ids = self.lo + (key % (self.hi - self.lo))
                    out[a:b, layer, col] = torch.where(blocked, torch.full_like(ids, -1), ids).to(torch.int32)
        return out


def make_stager(path, hasher, fast: bool, lib=None, monkeypatch=None, **env):
    engrams = []
    for layer in range(LAYERS):
        table = make_table(path)
        embed = SimpleNamespace(
            disk_offload=True, _disk_table=table, head_start=0, part_n_hash_cols=COLS,
            n_hash_cols=TOTAL_COLS, dim=DIM, block_size=BLOCK, packed_fp4=False, row_bytes=DIM,
            _num_sms=1,
        )
        engrams.append(SimpleNamespace(
            layer_hash_index=layer, embed_tokens=embed,
            staged_rows=torch.zeros((MAX_TOKENS, COLS, DIM), dtype=torch.bfloat16),
        ))
    stager = de.DiskEngramStager.__new__(de.DiskEngramStager)
    shipped_init = getattr(de.DiskEngramStager, "_fastio_shipped_init", de.DiskEngramStager.__init__)
    shipped_init(stager, hasher, engrams, MAX_TOKENS, torch.device("cpu"))
    stager._fastio = None
    stager._fastio_ctx = None
    if fast:
        for key, value in {"THREADS": 4, **env}.items():
            monkeypatch.setenv(f"VLLM_DSV41_ENGRAM_FASTIO_{key}", str(value))
        stager._fastio = fio.FastStaging(stager, lib, image_sentinel_mask)
    return stager


def shipped_step(stager, *args, **kwargs):
    fn = getattr(de.DiskEngramStager, "_fastio_shipped_stage_step", de.DiskEngramStager.stage_step)
    fn(stager, *args, **kwargs)


def fast_step(stager, *args, **kwargs):
    """What the installed wrapper does: fast path, else the shipped code."""
    fast = stager._fastio
    if fast is not None and fast.active:
        try:
            if fast.stage_step(*args, **kwargs):
                return "fast"
        except Exception as exc:  # noqa: BLE001
            fast.disable(repr(exc))
    shipped_step(stager, *args, **kwargs)
    return "shipped"


class Sim:
    """Requests with token histories; builds the tensors of one engine step."""

    def __init__(self, seed=0, max_reqs=8, max_len=20_000):
        self.rng = np.random.default_rng(seed)
        self.all_ids = torch.full((max_reqs, max_len), -1, dtype=torch.int32)
        self.prefill_len = np.zeros(max_reqs, dtype=np.int32)
        self.computed = np.zeros(max_reqs, dtype=np.int32)
        self.req_states = SimpleNamespace(all_token_ids=SimpleNamespace(gpu=self.all_ids))

    def add(self, req, prompt_len, vocab=50_000, image_at=()):
        ids = self.rng.integers(0, vocab, prompt_len)
        for pos in image_at:
            ids[pos] = IMAGE_SENTINEL_BASE_ID
        self.all_ids[req, :prompt_len] = torch.from_numpy(ids.astype(np.int32))
        self.prefill_len[req] = prompt_len
        self.computed[req] = 0

    def append(self, req, n):
        """Generated tokens (a decode step's rows are not in any read-ahead)."""
        start = int(self.computed[req])
        self.all_ids[req, start : start + n] = torch.from_numpy(
            self.rng.integers(0, 50_000, n).astype(np.int32)
        )

    def batch(self, parts, pad=0):
        """parts: (req, num_tokens) per request, in batch order."""
        ids, pos, bounds, lookback = [], [], [0], []
        prefilling, computed, idx_map = [], [], []
        for req, n in parts:
            start = int(self.computed[req])
            ids.append(self.all_ids[req, start : start + n])
            pos.append(torch.arange(start, start + n, dtype=torch.int64))
            bounds.append(bounds[-1] + n)
            row = [int(self.all_ids[req, start - 1 - c]) if start - 1 - c >= 0 else -1 for c in range(DEPTH)]
            lookback.append(row)
            prefilling.append(start < self.prefill_len[req])
            computed.append(start)
            idx_map.append(req)
        num_tokens = bounds[-1]
        input_ids = torch.cat(ids + [torch.zeros(pad, dtype=torch.int32)])
        positions = torch.cat(pos + [torch.zeros(pad, dtype=torch.int64)])
        lb = torch.full((8, DEPTH), -1, dtype=torch.int32)
        lb[: len(parts)] = torch.tensor(lookback, dtype=torch.int32)
        ctx_batch = SimpleNamespace(
            num_reqs=len(parts), query_start_loc_np=np.array(bounds, dtype=np.int32),
            is_prefilling_np=np.array(prefilling), num_computed_tokens_np=np.array(computed, dtype=np.int32),
            prefill_len_np=self.prefill_len[idx_map].copy(), idx_mapping_np=np.array(idx_map, dtype=np.int32),
        )
        args = (input_ids, positions, torch.tensor(bounds, dtype=torch.int32), lb)
        kwargs = dict(num_tokens=num_tokens, num_tokens_after_padding=num_tokens + pad, num_reqs=len(parts))
        for req, n in parts:
            self.computed[req] += n
        return args, kwargs, (ctx_batch, self.req_states)


def assert_same(shipped, fast, kwargs, label):
    n_tok, n_pad = kwargs["num_tokens"], kwargs["num_tokens_after_padding"]
    assert torch.equal(shipped._host_ids[:n_tok], fast._host_ids[:n_tok]), label
    num_rows = n_tok * COLS
    for idx in range(LAYERS):
        table = shipped.engrams[idx].embed_tokens._disk_table
        unique, _ = table.prepare_unique_plan(shipped._host_ids[:n_tok, idx, :])
        n = int(unique.size)
        assert torch.equal(shipped._host_weight[idx][:n], fast._host_weight[idx][:n]), f"{label}: weight rows, layer {idx}"
        assert torch.equal(shipped._host_scale[idx][:n], fast._host_scale[idx][:n]), f"{label}: scale rows, layer {idx}"
        if n:
            assert torch.equal(shipped._host_row_map[idx][:num_rows], fast._host_row_map[idx][:num_rows]), f"{label}: row map"
        a = shipped.engrams[idx].staged_rows[:n_pad].view(torch.int16)
        b = fast.engrams[idx].staged_rows[:n_pad].view(torch.int16)
        assert torch.equal(a, b), f"{label}: staged rows, layer {idx}"


def run_sequence(path, lib, monkeypatch, steps, sim, evict_first=True, **env):
    """steps: list of (parts, pad). Returns the fast stager's counters."""
    hasher = FakeHash()
    shipped = make_stager(path, hasher, fast=False)
    fast = make_stager(path, hasher, fast=True, lib=lib, monkeypatch=monkeypatch, **env)
    if evict_first:
        evict(path)
    try:
        for i, (parts, pad) in enumerate(steps):
            args, kwargs, ctx = sim.batch(parts, pad)
            shipped_step(shipped, *args, **kwargs)
            fast._fastio_ctx = ctx
            how = fast_step(fast, *args, **kwargs)
            assert how == "fast", f"step {i} fell back to the shipped reader"
            assert_same(shipped, fast, kwargs, f"step {i} {parts}")
        fast._fastio._flush_ra_submit()
        return dict(fast._fastio.stats)
    finally:
        fast._fastio.close()


MODES = ["buffered", "direct", "hybrid"]


@pytest.mark.parametrize("mode", MODES)
def test_reader_matches_shipped_rows(lib, table_file, mode):
    """Random, first, last and page-straddling rows: native reader == shipped reader."""
    if mode != "buffered" and not direct_ok(table_file):
        pytest.skip("filesystem without O_DIRECT")
    table = make_table(table_file, own=(0, ROWS))
    reader = fio.RowReader(lib, 4)
    layer = fio._Layer(table, fio.MODES[mode], scale_ram=False, max_rows=MAX_TOKENS * COLS)
    rng = np.random.default_rng(1)
    all_rows = np.arange(ROWS, dtype=np.int64)
    straddlers = all_rows[(W_OFF + all_rows * DIM) % 4096 > 4096 - DIM]
    assert straddlers.size > 1000
    cases = [
        np.array([0], dtype=np.int64), np.array([ROWS - 1], dtype=np.int64),
        np.array([0, 1, 2, ROWS - 2, ROWS - 1], dtype=np.int64), straddlers[:3000],
        np.unique(rng.integers(0, ROWS, 7)), np.unique(rng.integers(0, ROWS, 12_288)),
        np.unique(rng.integers(0, ROWS, 5000)),
    ]
    try:
        for ids in cases:
            for cold in (True, False):
                if cold:
                    evict(table_file)
                n = ids.size
                ref_w = torch.zeros((n, DIM), dtype=torch.uint8)
                ref_s = torch.zeros((n, SCALE_DIM), dtype=torch.uint8)
                got_w = np.full((n, DIM), 0xAA, dtype=np.uint8)
                got_s = np.full((n, SCALE_DIM), 0xAA, dtype=np.uint8)
                reader.read(layer.w_fd, layer.w_dfd, fio.MODES[mode], layer.w_base + ids * DIM, DIM, got_w)
                reader.read(layer.s_fd, layer.s_dfd, fio.MODES[mode], layer.s_base + ids * SCALE_DIM, SCALE_DIM, got_s)
                table.read_unique_rows(ids, ref_w, ref_s)
                assert np.array_equal(got_w, ref_w.numpy())
                assert np.array_equal(got_s, ref_s.numpy())
                # asynchronous job, as the read-ahead uses it
                got2 = np.full((n, DIM), 0x55, dtype=np.uint8)
                reader.wait(reader.submit(layer.w_fd, layer.w_dfd, fio.MODES[mode], layer.w_base + ids * DIM, DIM, got2))
                assert np.array_equal(got2, ref_w.numpy())
    finally:
        layer.close()
        reader.close()


def test_reader_reports_errors(lib, table_file):
    """A read past the end of the file is an error, not silent garbage."""
    table = make_table(table_file, own=(0, ROWS))
    reader = fio.RowReader(lib, 2)
    layer = fio._Layer(table, fio.MODES["buffered"], scale_ram=False, max_rows=16)
    size = os.path.getsize(table_file)
    dst = np.zeros((4, DIM), dtype=np.uint8)
    try:
        with pytest.raises(OSError):
            reader.read(layer.w_fd, -1, 0, np.array([size + 4096], dtype=np.int64), DIM, dst)
        with pytest.raises(OSError):   # more rows than the probe handles: pool path
            reader.read(layer.w_fd, -1, 0, np.full(4, size + 4096, dtype=np.int64), DIM, dst, probe_max=0)
        with pytest.raises(OSError):
            reader.wait(reader.submit(layer.w_fd, -1, 0, np.array([size + 4096], dtype=np.int64), DIM, dst))
        # a cancelled job never raises and leaves the pool usable
        reader.wait(reader.submit(layer.w_fd, -1, 0, np.arange(4, dtype=np.int64) * DIM + W_OFF, DIM, dst), cancel=True)
        reader.read(layer.w_fd, -1, 0, np.array([W_OFF], dtype=np.int64), DIM, dst)
    finally:
        layer.close()
        reader.close()


def prefill_steps(req, total, chunk):
    steps, done = [], 0
    while done < total:
        n = min(chunk, total - done)
        steps.append(([(req, n)], 0))
        done += n
    return steps


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scale_ram", [1, 0])
def test_solo_prefill_sequence(lib, table_file, monkeypatch, mode, scale_ram):
    """A 7,000-token prompt in 1,024-token chunks: every chunk after the first comes
    from the read-ahead, and every byte equals the shipped stager's."""
    if mode != "buffered" and not direct_ok(table_file):
        pytest.skip("filesystem without O_DIRECT")
    sim = Sim(seed=3)
    sim.add(0, 7000, image_at=(5, 6, 1500, 6999))
    stats = run_sequence(table_file, lib, monkeypatch, prefill_steps(0, 7000, 1024), sim,
                         MODE=mode, SCALE_RAM=scale_ram)
    assert stats["steps"] == 7 and stats["ra_jobs"] == 6 * LAYERS
    assert stats["ra_hit_rows"] > 0.8 * stats["rows"] * 6 / 7     # all but the first chunk
    assert stats["ra_miss_rows"] == 0 and stats["ra_cancelled"] == 0


def test_readahead_off_and_tiny_steps(lib, table_file, monkeypatch):
    sim = Sim(seed=4)
    sim.add(0, 3000)
    steps = prefill_steps(0, 3000, 1024)
    for _ in range(40):          # decode steps: 1 to 6 rows of generated tokens
        n = int(sim.rng.integers(1, 7))
        steps.append(([(0, n)], int(sim.rng.integers(0, 3))))
    # generated tokens must exist before their step is built
    sim.all_ids[0, 3000:3400] = torch.from_numpy(sim.rng.integers(0, 50_000, 400).astype(np.int32))
    stats = run_sequence(table_file, lib, monkeypatch, steps, sim, READAHEAD=0)
    assert stats["ra_jobs"] == 0 and stats["ra_hit_rows"] == 0
    assert stats["sync_rows"] == stats["rows"]


def test_mixed_load_sequence(lib, table_file, monkeypatch):
    """Two decoders, a long prompt arriving in 512-token chunks with decode-only steps in
    between (a prefill interval), a chunk-size change, and a second prompt joining."""
    sim = Sim(seed=5)
    sim.add(0, 200); sim.add(1, 300); sim.add(2, 9000); sim.add(3, 2500)
    for req in (0, 1):
        sim.all_ids[req, sim.prefill_len[req] : sim.prefill_len[req] + 600] = torch.from_numpy(
            sim.rng.integers(0, 50_000, 600).astype(np.int32))
    steps = [([(0, 200)], 0), ([(1, 300)], 4)]
    for i in range(6):                       # 512-token chunks sharing steps with decodes
        steps.append(([(2, 512), (0, 6), (1, 6)], 0))
        steps.append(([(0, 6), (1, 6)], 2))  # decode-only step: the read-ahead must survive
        steps.append(([(0, 5), (1, 6)], 0))
    for i in range(3):                       # alone: full chunks (first one is a half hit)
        steps.append(([(2, 1000)], 0))
    steps.append(([(2, 400), (3, 600)], 0))  # a second prompt starts: two predictions
    steps.append(([(2, 400), (3, 600)], 0))
    steps.append(([(3, 700), (2, 300)], 0))  # order and sizes change: partial hits
    steps.append(([(2, 2000 - 1100 + 28 - 300), (3, 300)], 0))
    stats = run_sequence(table_file, lib, monkeypatch, steps, sim, MODE="buffered")
    assert stats["ra_hit_rows"] > 0 and stats["ra_miss_rows"] > 0


def test_wrong_prediction_is_harmless(lib, table_file, monkeypatch):
    """The predicted request disappears (cancelled by its client): the read-ahead is for
    rows nobody asks for, and the next steps still match the shipped stager."""
    sim = Sim(seed=6)
    sim.add(0, 5000); sim.add(1, 5000)
    steps = [([(0, 1024)], 0), ([(0, 1024)], 0),
             ([(1, 1024)], 0), ([(1, 1024)], 0),       # request 0 is gone; 1 was never predicted
             ([(0, 77)], 0), ([(1, 1024)], 0)]
    stats = run_sequence(table_file, lib, monkeypatch, steps, sim)
    assert stats["ra_cancelled"] >= 1 or stats["ra_miss_rows"] > 0 or stats["sync_rows"] > 0


def test_verify_mode_counts_and_catches_corruption(lib, table_file, monkeypatch):
    sim = Sim(seed=7)
    sim.add(0, 5000)
    stats = run_sequence(table_file, lib, monkeypatch, prefill_steps(0, 5000, 1024), sim, VERIFY=1000)
    assert stats["verified_steps"] == 5 and stats["verify_mismatch_rows"] == 0
    assert stats["verified_rows"] == stats["rows"] > 0

    # Corrupt one read-ahead byte: verification must catch it, disable the fast path and
    # the step must still be staged correctly by the shipped code.
    sim = Sim(seed=8)
    sim.add(0, 4000)
    hasher = FakeHash()
    shipped = make_stager(table_file, hasher, fast=False)
    fast = make_stager(table_file, hasher, fast=True, lib=lib, monkeypatch=monkeypatch, VERIFY=1000)
    try:
        outcomes = []
        for i, (parts, pad) in enumerate(prefill_steps(0, 4000, 1024)):
            args, kwargs, ctx = sim.batch(parts, pad)
            shipped_step(shipped, *args, **kwargs)
            fast._fastio_ctx = ctx
            if i == 1:
                fast._fastio._flush_ra_submit()
                layer = fast._fastio.layers[1]
                fast._fastio.reader.wait(layer.ra_job)
                layer.ra_job = None
                layer.ra_w[17, 3] ^= 0x40
            outcomes.append(fast_step(fast, *args, **kwargs))
            assert_same(shipped, fast, kwargs, f"step {i}")
        assert outcomes == ["fast", "shipped", "shipped", "shipped"]
        assert not fast._fastio.active
        assert fast._fastio.stats["verify_mismatch_rows"] == 1
    finally:
        fast._fastio.close()


def test_reader_failure_falls_back(lib, table_file, monkeypatch):
    sim = Sim(seed=9)
    sim.add(0, 3000)
    hasher = FakeHash()
    shipped = make_stager(table_file, hasher, fast=False)
    fast = make_stager(table_file, hasher, fast=True, lib=lib, monkeypatch=monkeypatch)
    try:
        outcomes = []
        for i, (parts, pad) in enumerate(prefill_steps(0, 3000, 1024)):
            args, kwargs, ctx = sim.batch(parts, pad)
            shipped_step(shipped, *args, **kwargs)
            fast._fastio_ctx = ctx
            if i == 1:
                def boom(*a, **k):
                    raise OSError(5, "injected")
                monkeypatch.setattr(fast._fastio, "_fill_weight", boom)
            outcomes.append(fast_step(fast, *args, **kwargs))
            assert_same(shipped, fast, kwargs, f"step {i}")
        assert outcomes == ["fast", "shipped", "shipped"]
    finally:
        fast._fastio.close()


def test_install_is_inert_by_default(monkeypatch):
    monkeypatch.delenv(fio.ENV_ENABLE, raising=False)
    before = de.DiskEngramStager.stage_step
    assert fio.install(de) is False or getattr(de.DiskEngramStager, "_fastio_installed", False)
    if not getattr(de.DiskEngramStager, "_fastio_installed", False):
        assert de.DiskEngramStager.stage_step is before


@pytest.mark.skipif(not os.environ.get("ENGRAM_FASTIO_REAL_SHARD"), reason="set ENGRAM_FASTIO_REAL_SHARD")
@pytest.mark.parametrize("half", [0, 1])
def test_real_shard_rows(lib, half):
    """Random rows of a production shard (offsets past 2**32): every mode, plus the RAM
    scale plane, against the shipped reader."""
    path = os.environ["ENGRAM_FASTIO_REAL_SHARD"]
    header, data_base = de.read_safetensors_header(path)
    w_key = next(k for k in header if k.endswith("engram.embed.weight"))
    s_key = next(k for k in header if k.endswith("engram.embed.scale"))
    rows, dim = header[w_key]["shape"]
    assert dim == DIM and header[s_key]["shape"] == [rows, SCALE_DIM]
    w_off = data_base + header[w_key]["data_offsets"][0]
    s_off = data_base + header[s_key]["data_offsets"][0]
    own = (0, rows // 2) if half == 0 else (rows // 2, rows)
    table = make_table(path, own=own, w_off=w_off, s_off=s_off, rows=rows)
    reader = fio.RowReader(lib, 16)
    rng = np.random.default_rng(100 + half)
    straddlers = 0
    layers = {m: fio._Layer(table, fio.MODES[m], scale_ram=(m == "buffered" and half == 0),
                            max_rows=MAX_TOKENS * COLS) for m in MODES}
    try:
        for batch in range(4):
            ids = np.unique(rng.integers(own[0], own[1], MAX_TOKENS * COLS))
            if batch == 0:      # the first and last rows this rank owns
                ids = np.unique(np.concatenate([ids, [own[0], own[1] - 1]]))
            n = ids.size
            straddlers += int(np.count_nonzero((w_off + ids * DIM) % 4096 > 4096 - DIM))
            ref_w = torch.zeros((n, DIM), dtype=torch.uint8)
            ref_s = torch.zeros((n, SCALE_DIM), dtype=torch.uint8)
            table.read_unique_rows(ids, ref_w, ref_s)
            for mode, layer in layers.items():
                got_w = np.full((n, DIM), 0xAA, dtype=np.uint8)
                reader.read(layer.w_fd, layer.w_dfd, fio.MODES[mode], w_off + ids * DIM, DIM, got_w)
                assert np.array_equal(got_w, ref_w.numpy()), (mode, batch)
                got_s = np.full((n, SCALE_DIM), 0xAA, dtype=np.uint8)
                if layer.scale is not None:
                    np.take(layer.scale, ids - layer.row0, axis=0, out=got_s)
                else:
                    reader.read(layer.s_fd, layer.s_dfd, fio.MODES[mode], s_off + ids * SCALE_DIM, SCALE_DIM, got_s)
                assert np.array_equal(got_s, ref_s.numpy()), (mode, batch)
        assert straddlers > 100
        print(f"real shard half {half}: 4 batches, {straddlers} page-straddling rows, all modes identical")
    finally:
        for layer in layers.values():
            layer.close()
        reader.close()


# ---- E1: decode-path staging (VLLM_DSV41_ENGRAM_FASTIO_DECODE=1) -------------------------


def decode_steps(sim, reqs, rows_per_req, count, prompt=300):
    """`count` pure decode steps of len(reqs) * rows_per_req rows, after each request's
    prompt went through in one prefill step."""
    steps = []
    for req in reqs:
        sim.add(req, prompt)
        sim.all_ids[req, prompt : prompt + count * rows_per_req + 8] = torch.from_numpy(
            sim.rng.integers(0, 50_000, count * rows_per_req + 8).astype(np.int32)
        )
        steps.append(([(req, prompt)], 0))
    for i in range(count):
        steps.append(([(req, rows_per_req) for req in reqs], i % 3))
    return steps


@pytest.mark.parametrize("rows", [6, 24, 100, 1024])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("verify", [0, 1000])
def test_decode_path_parity(lib, table_file, monkeypatch, rows, mode, verify):
    """E1 on: steps of 6 rows (one stream with five drafts), 24 rows (four streams),
    100 rows (pooled probe on the per-table path) and 1,024 rows (a prefill chunk) leave
    the shipped stager's bytes in every host buffer and in staged_rows."""
    if mode != "buffered" and not direct_ok(table_file):
        pytest.skip("filesystem without O_DIRECT")
    sim = Sim(seed=20 + rows)
    if rows == 6:
        steps, small = decode_steps(sim, [0], 6, 40), 40
    elif rows == 24:
        steps, small = decode_steps(sim, [0, 1, 2, 3], 6, 40), 40
    elif rows == 100:
        sim.add(0, 2000)
        steps, small = prefill_steps(0, 2000, 100), 0
    else:
        sim.add(0, 5000, image_at=(7, 2047))
        steps, small = prefill_steps(0, 5000, 1024), 0
    env = dict(MODE=mode, DECODE=1, VERIFY=verify)
    if rows == 100:
        env["READAHEAD"] = 0          # every row is a synchronous read of 64 to 2,048 rows
    stats = run_sequence(table_file, lib, monkeypatch, steps, sim, **env)
    assert stats["small_fast_steps"] == small
    assert stats["verify_mismatch_rows"] == 0
    if verify:
        assert stats["verified_steps"] == len(steps) and stats["verified_rows"] == stats["rows"]
    if small:
        # 72 or 288 slots per table and step: every row of a small step is a direct read
        assert stats["small_steps"] == small and stats["sync_rows"] > 0
    if rows == 100:
        # the shipped stager read the same rows a moment earlier, so the probe finds them
        # cached; test_pooled_probe_reads_match covers the miss count on cold rows
        assert stats["sync_rows"] == stats["rows"]


def test_decode_path_is_off_by_default(lib, table_file, monkeypatch):
    monkeypatch.delenv("VLLM_DSV41_ENGRAM_FASTIO_DECODE", raising=False)
    sim = Sim(seed=31)
    stats = run_sequence(table_file, lib, monkeypatch, decode_steps(sim, [0, 1], 6, 10), sim)
    assert stats["small_fast_steps"] == 0 and stats["small_steps"] == 10
    stager = make_stager(table_file, FakeHash(), fast=True, lib=lib, monkeypatch=monkeypatch)
    try:
        assert stager._fastio._tabs is None and stager._fastio.par_min == 0
    finally:
        stager._fastio.close()


def test_decode_path_without_ram_scale_plane(lib, table_file, monkeypatch):
    """No RAM scale plane: small steps keep the per-table loop, with the pooled probe."""
    sim = Sim(seed=32)
    stats = run_sequence(table_file, lib, monkeypatch, decode_steps(sim, [0, 1, 2, 3], 6, 12), sim,
                         DECODE=1, SCALE_RAM=0)
    assert stats["small_fast_steps"] == 0 and stats["small_steps"] == 12


@pytest.mark.parametrize("head_start,valid", [(0, 12), (18, 6)])
def test_native_unique_plan_matches_shipped(lib, table_file, head_start, valid):
    """eio_stage_tables against prepare_unique_plan and read_unique_rows on random ids:
    duplicates, ids outside the owned range, dead slots (-1), a short last head group."""
    rng = np.random.default_rng(77 + head_start)
    reader = fio.RowReader(lib, 4)
    tables = [make_table(table_file, head_start=head_start) for _ in range(LAYERS)]
    layers = [fio._Layer(t, fio.MODES["buffered"], True, MAX_TOKENS * COLS) for t in tables]
    try:
        for tokens in (1, 2, 5, 6, 24, 63, 200):
            pool_ids = rng.integers(OWN_LO - 500, OWN_HI + 500, 40 if tokens < 24 else 3000)
            ids = rng.choice(pool_ids, (tokens, LAYERS, COLS)).astype(np.int32)
            ids[rng.random(ids.shape) < 0.1] = -1
            if tokens == 2:
                ids[:] = -1                                   # nothing owned
            ids_t = torch.from_numpy(ids)
            slots = tokens * COLS
            tabs = (fio._EioTable * LAYERS)()
            bufs = []
            for idx, layer in enumerate(layers):
                w = np.full((slots, DIM + 16), 0xEE, dtype=np.uint8)     # stride wider than a row
                sc = np.full((slots, SCALE_DIM), 0xEE, dtype=np.uint8)
                row_map = np.full(slots, 12345, dtype=np.int32)
                unique = np.full(slots, -7, dtype=np.int64)
                bufs.append((w, sc, row_map, unique))
                tab = tabs[idx]
                tab.ids = ids.ctypes.data + idx * COLS * 4
                tab.ids_row_stride = LAYERS * COLS * 4
                tab.scale, tab.scale_bytes = layer.scale.ctypes.data, layer.s_bytes
                tab.row0, tab.row_end = layer.row0, int(tables[idx].vocab_end_idx)
                tab.w_base, tab.w_bytes = layer.w_base, layer.w_bytes
                tab.dst_w, tab.dst_w_stride = w.ctypes.data, w.strides[0]
                tab.dst_s, tab.dst_s_stride = sc.ctypes.data, sc.strides[0]
                tab.row_map, tab.unique = row_map.ctypes.data, unique.ctypes.data
                tab.fd, tab.dfd = layer.w_fd, -1
            for par_min in (0, 1, 64):
                if par_min == 64:
                    evict(table_file)
                assert lib.eio_stage_tables(reader.pool, tabs, LAYERS, tokens, COLS, valid,
                                            fio.MODES["buffered"], 8, par_min) == 0
                for idx, table in enumerate(tables):
                    w, sc, row_map, unique = bufs[idx]
                    ref_ids, ref_map = table.prepare_unique_plan(ids_t[:, idx, :])
                    n = int(ref_ids.size)
                    assert int(tabs[idx].num_unique) == n, (tokens, par_min, idx)
                    assert np.array_equal(unique[:n], ref_ids)
                    assert np.array_equal(row_map, ref_map.numpy())
                    assert (unique[n:] == -7).all() and (w[n:] == 0xEE).all() and (sc[n:] == 0xEE).all()
                    assert (w[:, DIM:] == 0xEE).all()            # nothing past a row's bytes
                    if n:
                        ref_w = torch.empty((n, DIM), dtype=torch.uint8)
                        ref_s = torch.empty((n, SCALE_DIM), dtype=torch.uint8)
                        table.read_unique_rows(ref_ids, ref_w, ref_s, executor=None)
                        assert np.array_equal(w[:n, :DIM], ref_w.numpy())
                        assert np.array_equal(sc[:n], ref_s.numpy())
                    if valid < COLS:
                        assert (row_map.reshape(tokens, COLS)[:, valid:] == -1).all()
    finally:
        for layer in layers:
            layer.close()
        reader.close()


def test_native_staging_rejects_bad_arguments(lib, table_file):
    reader = fio.RowReader(lib, 2)
    try:
        tabs = (fio._EioTable * 1)()
        assert lib.eio_stage_tables(reader.pool, tabs, 0, 1, COLS, COLS, 0, 8, 64) != 0
        assert lib.eio_stage_tables(reader.pool, tabs, 1, 1, COLS, COLS, 7, 8, 64) != 0
        assert lib.eio_stage_tables(reader.pool, tabs, 1, 1, COLS, COLS, 0, 8, 64) != 0   # no scale plane
        assert lib.eio_stage_tables(reader.pool, tabs, 1, 0, COLS, COLS, 0, 8, 64) == 0   # no tokens
    finally:
        reader.close()


@pytest.mark.parametrize("par_min", [1, 64])
def test_pooled_probe_reads_match(lib, table_file, par_min):
    """E1a: RowReader.read with par_min, cached and evicted, equals the shipped rows."""
    table = make_table(table_file, own=(0, ROWS))
    reader = fio.RowReader(lib, 8)
    layer = fio._Layer(table, fio.MODES["buffered"], scale_ram=False, max_rows=MAX_TOKENS * COLS)
    rng = np.random.default_rng(5)
    try:
        # Does this filesystem answer preadv2(RWF_NOWAIT) from the page cache? (overlayfs
        # does not: every probe then counts as a miss and the row is read normally.)
        warm = np.arange(8, dtype=np.int64)
        scratch = np.zeros((8, DIM), dtype=np.uint8)
        offs = layer.w_base + warm * layer.w_bytes
        reader.read(layer.w_fd, -1, fio.MODES["buffered"], offs, layer.w_bytes, scratch)
        nowait_ok = reader.read(layer.w_fd, -1, fio.MODES["buffered"], offs, layer.w_bytes, scratch) == 0
        for n in (63, 64, 72, 288, 2048, 2049):
            ids = np.unique(rng.integers(0, ROWS, n * 2))[:n].astype(np.int64)
            n = int(ids.size)
            ref_w = torch.empty((n, DIM), dtype=torch.uint8)
            ref_s = torch.empty((n, SCALE_DIM), dtype=torch.uint8)
            table.read_unique_rows(ids, ref_w, ref_s, executor=None)
            for cold in (True, False):
                if cold:
                    evict(table_file)
                got = np.zeros((n, DIM), dtype=np.uint8)
                missed = reader.read(layer.w_fd, -1, fio.MODES["buffered"],
                                     layer.w_base + ids * layer.w_bytes, layer.w_bytes, got,
                                     par_min=par_min)
                assert np.array_equal(got, ref_w.numpy()), (n, cold)
                if not cold and nowait_ok and n <= fio.PROBE_MAX_ROWS:
                    assert missed == 0
                if cold and nowait_ok and n <= fio.PROBE_MAX_ROWS:
                    assert missed > 0
    finally:
        layer.close()
        reader.close()


def test_decode_path_verify_catches_corruption(lib, table_file, monkeypatch):
    """A wrong byte or a wrong plan from the native call is caught by the verification:
    the fast path goes off and the shipped code stages the step."""
    for what in ("byte", "plan"):
        sim = Sim(seed=40)
        steps = decode_steps(sim, [0, 1, 2, 3], 6, 6)
        hasher = FakeHash()
        shipped = make_stager(table_file, hasher, fast=False)
        fast = make_stager(table_file, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
                           DECODE=1, VERIFY=1000)
        f = fast._fastio
        real = f.reader.lib.eio_stage_tables
        calls = {"n": 0}

        def broken(*args, _f=f, _real=real, _what=what, _calls=calls, _fast=fast):
            err = _real(*args)
            _calls["n"] += 1
            if _calls["n"] == 3:
                if _what == "byte":
                    _fast._host_weight[1][2, 9] ^= 0x01
                else:
                    _f._small_unique[0][1] += 1
            return err

        try:
            monkeypatch.setattr(f.reader.lib, "eio_stage_tables", broken)
            outcomes = []
            for i, (parts, pad) in enumerate(steps):
                args, kwargs, ctx = sim.batch(parts, pad)
                shipped_step(shipped, *args, **kwargs)
                fast._fastio_ctx = ctx
                outcomes.append(fast_step(fast, *args, **kwargs))
                assert_same(shipped, fast, kwargs, f"{what} step {i}")
            # four prefill steps (per-table loop), two small steps on the native call,
            # the third is caught
            assert outcomes == ["fast"] * 6 + ["shipped"] * 4, (what, outcomes)
            assert not f.active and f.stats["verify_mismatch_rows"] >= 1
        finally:
            monkeypatch.setattr(f.reader.lib, "eio_stage_tables", real)
            f.close()


def test_patch_apply_check_revert(tmp_path):
    """patch_engram_fastio.py on a copy of the installed files: apply, check, apply again,
    revert to the pristine bytes. Never touches the installed package."""
    import hashlib
    import importlib.util
    import shutil

    import overlay_patch
    import patch_engram_fastio as pef

    installed = Path(next(iter(importlib.util.find_spec("vllm").submodule_search_locations)))
    root = tmp_path / "vllm"
    for patch in pef.PATCHES:
        src = installed / patch.target
        backup = src.with_name(src.name + patch.backup_suffix)
        dst = root / patch.target
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup if backup.is_file() else src, dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == patch.pristine_sha256
    assert pef.main(pef.OVERLAY, ["--check", "--vllm-root", str(root)]) == 1      # not patched yet
    assert pef.main(pef.OVERLAY, ["--apply", "--vllm-root", str(root)]) == 0
    assert pef.main(pef.OVERLAY, ["--check", "--vllm-root", str(root)]) == 0
    assert pef.main(pef.OVERLAY, ["--apply", "--vllm-root", str(root)]) == 0      # idempotent
    common = root / pef.COMMON
    assert (common / "dsv41_engram_fastio.py").read_bytes() == (HERE / "dsv41_engram_fastio.py").read_bytes()
    assert fio.load_library(str(common / "libengram_fastio.so")).eio_abi_version() == fio.ABI_VERSION
    patched = (common / "disk_engram.py").read_text()
    assert patched.count(pef.MARKER) == 1 and "VLLM_DSV41_ENGRAM_FASTIO" in patched
    # a changed base file is refused
    other = tmp_path / "other" / "vllm"
    shutil.copytree(root, other)
    assert pef.main(pef.OVERLAY, ["--revert", "--vllm-root", str(other)]) == 0
    target = other / pef.PATCHES[0].target
    target.write_text(target.read_text() + "\n# drift\n")
    assert pef.main(pef.OVERLAY, ["--apply", "--vllm-root", str(other)]) == 1
    assert pef.main(pef.OVERLAY, ["--revert", "--vllm-root", str(root)]) == 0
    for patch in pef.PATCHES:
        assert overlay_patch.sha256((root / patch.target).read_bytes()) == patch.pristine_sha256
    assert not (common / "libengram_fastio.so").exists()


# ---- ABI 3: 4-way THP Clock/LRU row cache + FITQ 2.0 int8row parity ---------------------


@pytest.mark.parametrize("mode", MODES)
def test_abi3_cache_hits_evictions_and_preload(lib, table_file, mode):
    """ABI 3 eio_cache: inline & pooled reads, Clock evictions, preload, and O_DIRECT."""
    if mode != "buffered" and not direct_ok(table_file):
        pytest.skip("filesystem without O_DIRECT")
    table = make_table(table_file, own=(0, ROWS))
    reader = fio.RowReader(lib, 8)
    layer = fio._Layer(table, fio.MODES[mode], scale_ram=False, max_rows=MAX_TOKENS * COLS)
    # ~4,096-row cache (~1.1 MiB) so 6,000+ distinct rows force real Clock evictions
    cache = reader.create_cache(1_100_000, DIM)
    assert cache is not None
    rng = np.random.default_rng(20261230)
    try:
        st0 = reader.cache_stats(cache)
        assert st0["capacity"] >= 4000 and st0["filled"] == 0 and st0["hits"] == 0

        # 1. Preload 512 rows (including page-straddlers) and confirm cache hit accounting
        pre_ids = np.unique(rng.integers(0, ROWS, 800))[:512].astype(np.int64)
        pre_offs = layer.w_base + pre_ids * DIM
        reader.preload_cache(cache, layer.w_fd, layer.w_dfd, fio.MODES[mode], pre_ids, pre_offs)
        st1 = reader.cache_stats(cache)
        assert st1["filled"] + st1["evictions"] == pre_ids.size

        ref_w = torch.empty((pre_ids.size, DIM), dtype=torch.uint8)
        ref_s = torch.empty((pre_ids.size, SCALE_DIM), dtype=torch.uint8)
        table.read_unique_rows(pre_ids, ref_w, ref_s, executor=None)

        got = np.full((pre_ids.size, DIM), 0xCC, dtype=np.uint8)
        missed = reader.read(
            layer.w_fd, layer.w_dfd, fio.MODES[mode], pre_offs, DIM, got,
            cache=cache, row_ids=pre_ids,
        )
        # In a 4-way set-associative cache, any 5-way hash collision during preload causes
        # at most a couple of conflict misses on re-read; every byte must still match.
        assert missed <= max(2 * st1["evictions"], 0)
        assert np.array_equal(got, ref_w.numpy())

        # 2. Inline small read (n=288, mixed hits + cold misses)
        mix_ids = np.unique(np.concatenate([pre_ids[:100], rng.integers(0, ROWS, 300)]))[:288].astype(np.int64)
        mix_offs = layer.w_base + mix_ids * DIM
        ref_mw = torch.empty((mix_ids.size, DIM), dtype=torch.uint8)
        ref_ms = torch.empty((mix_ids.size, SCALE_DIM), dtype=torch.uint8)
        table.read_unique_rows(mix_ids, ref_mw, ref_ms, executor=None)
        got_m = np.full((mix_ids.size, DIM), 0xBB, dtype=np.uint8)
        missed1 = reader.read(
            layer.w_fd, layer.w_dfd, fio.MODES[mode], mix_offs, DIM, got_m,
            cache=cache, row_ids=mix_ids,
        )
        assert missed1 > 0 and np.array_equal(got_m, ref_mw.numpy())
        st_before_m2 = reader.cache_stats(cache)
        got_m2 = np.full((mix_ids.size, DIM), 0xAA, dtype=np.uint8)
        missed2 = reader.read(
            layer.w_fd, layer.w_dfd, fio.MODES[mode], mix_offs, DIM, got_m2,
            cache=cache, row_ids=mix_ids,
        )
        st_after_m2 = reader.cache_stats(cache)
        assert missed2 <= 2 * (st_after_m2["evictions"] - st_before_m2["evictions"]) + 2
        assert np.array_equal(got_m2, ref_mw.numpy())

        # 3. Large pooled read (n=6500 > capacity) forces heavy concurrent evictions
        big_ids = np.unique(rng.integers(0, ROWS, 9000))[:6500].astype(np.int64)
        big_offs = layer.w_base + big_ids * DIM
        ref_bw = torch.empty((big_ids.size, DIM), dtype=torch.uint8)
        ref_bs = torch.empty((big_ids.size, SCALE_DIM), dtype=torch.uint8)
        table.read_unique_rows(big_ids, ref_bw, ref_bs, executor=None)
        got_b = np.full((big_ids.size, DIM), 0xDD, dtype=np.uint8)
        reader.read(
            layer.w_fd, layer.w_dfd, fio.MODES[mode], big_offs, DIM, got_b,
            cache=cache, row_ids=big_ids,
        )
        assert np.array_equal(got_b, ref_bw.numpy())
        st_end = reader.cache_stats(cache)
        assert st_end["evictions"] > 0 and st_end["hits"] >= pre_ids.size + mix_ids.size
        assert st_end["filled"] <= st_end["capacity"]
    finally:
        reader.destroy_cache(cache)
        layer.close()
        reader.close()


@pytest.mark.parametrize("mode", MODES)
def test_abi3_cache_in_faststaging_decode_and_prefill(lib, table_file, monkeypatch, mode):
    """FastStaging + ABI 3 cache + DECODE=1 + READAHEAD=1 + VERIFY=1000."""
    if mode != "buffered" and not direct_ok(table_file):
        pytest.skip("filesystem without O_DIRECT")
    sim = Sim(seed=91)
    # Two identical prompts followed by multi-stream decode steps to exercise cache hits
    steps = decode_steps(sim, [0, 1, 2, 3], 6, 20, prompt=300)
    stats = run_sequence(
        table_file, lib, monkeypatch, steps, sim,
        MODE=mode, DECODE=1, VERIFY=1000, CACHE_BYTES=4 * 1024 * 1024,
    )
    assert stats["small_fast_steps"] == 20
    assert stats["verify_mismatch_rows"] == 0


@pytest.fixture(scope="session")
def fitq2_int8row_file(tmp_path_factory):
    base = os.environ.get("ENGRAM_FASTIO_TEST_DIR")
    root = Path(base) if base else tmp_path_factory.mktemp("fitq2_table")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"engram-fitq2-int8row-{os.getpid()}.bin"
    rng = np.random.default_rng(20261231)
    w_off = 1237
    s_off = w_off + ROWS * DIM + 5
    with open(path, "wb") as f:
        f.write(rng.integers(0, 256, w_off, dtype=np.uint8).tobytes())
        f.write(rng.integers(0, 256, ROWS * DIM, dtype=np.uint8).tobytes())
        f.write(b"\x01\x02\x03\x04\x05")
        scales = rng.uniform(0.001, 0.25, size=ROWS).astype("<f2")
        f.write(scales.tobytes())
        f.write(rng.integers(0, 256, 513, dtype=np.uint8).tobytes())
    yield str(path), w_off, s_off
    path.unlink(missing_ok=True)


def _make_fitq2_int8row_table(path: str, w_off: int, s_off: int, own=(OWN_LO, OWN_HI)):
    import fitq2_loader as fl

    table = de.DiskOffloadEngramTable(
        num_embeddings=ROWS, dim=DIM, block_size=BLOCK, packed_fp4=False,
        head_start=0, part_n_hash_cols=COLS, n_hash_cols=TOTAL_COLS,
        vocab_start_idx=own[0], vocab_end_idx=own[1],
    )
    rec = {
        "kind": "int8row",
        "layer": 1,
        "role": "engram",
        "shape": [ROWS, DIM],
        "parts": {"u8": "t.q", "scale": "t.scales"},
        "shard": 0,
    }
    table._fitq2_reader = fl.Fitq2TableReader(
        name="layers.1.engram.embed.weight",
        rec=rec,
        shard_path=Path(path),
        scale_loc=(s_off, ROWS * 2),
        data_loc=(w_off, ROWS * DIM),
        cache_scales_in_ram=True,
    )
    return table


def _make_fitq2_stager(path, w_off, s_off, hasher, fast: bool, lib=None, monkeypatch=None, **env):
    engrams = []
    for layer in range(LAYERS):
        table = _make_fitq2_int8row_table(path, w_off, s_off)
        embed = SimpleNamespace(
            disk_offload=True, _disk_table=table, head_start=0, part_n_hash_cols=COLS,
            n_hash_cols=TOTAL_COLS, dim=DIM, block_size=BLOCK, packed_fp4=False, row_bytes=DIM,
            _num_sms=1,
        )
        engrams.append(SimpleNamespace(
            layer_hash_index=layer, embed_tokens=embed,
            staged_rows=torch.zeros((MAX_TOKENS, COLS, DIM), dtype=torch.bfloat16),
        ))
    stager = de.DiskEngramStager.__new__(de.DiskEngramStager)
    shipped_init = getattr(de.DiskEngramStager, "_fastio_shipped_init", de.DiskEngramStager.__init__)
    shipped_init(stager, hasher, engrams, MAX_TOKENS, torch.device("cpu"))
    stager._fastio = None
    stager._fastio_ctx = None
    if fast:
        for key, value in {"THREADS": 4, **env}.items():
            monkeypatch.setenv(f"VLLM_DSV41_ENGRAM_FASTIO_{key}", str(value))
        stager._fastio = fio.FastStaging(stager, lib, image_sentinel_mask)
    return stager


@pytest.mark.parametrize("mode", MODES)
def test_fitq2_int8row_fastio_bit_exact_parity(lib, fitq2_int8row_file, monkeypatch, mode):
    """FITQ 2.0 int8row: FastStaging + ABI 3 cache + DECODE=1 + READAHEAD=1 is BIT-EXACT
    against Fitq2TableReader + stage_fitq2_engram_layer across prefill & decode steps."""
    path, w_off, s_off = fitq2_int8row_file
    if mode != "buffered" and not direct_ok(path):
        pytest.skip("filesystem without O_DIRECT")
    import dsv41_fitq2_moe as f2m

    sim = Sim(seed=2026)
    sim.add(0, 2600, image_at=(5, 6, 1023, 2599))
    sim.add(1, 300)
    for req in (0, 1):
        sim.all_ids[req, sim.prefill_len[req] : sim.prefill_len[req] + 200] = torch.from_numpy(
            sim.rng.integers(0, 50_000, 200).astype(np.int32)
        )
    steps = prefill_steps(0, 2600, 1024) + [([(1, 300)], 2)]
    for i in range(15):
        steps.append(([(0, 6), (1, 6)], i % 3))

    hasher = FakeHash()
    ref_stager = _make_fitq2_stager(path, w_off, s_off, hasher, fast=False)
    fast_stager = _make_fitq2_stager(
        path, w_off, s_off, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
        MODE=mode, DECODE=1, READAHEAD=1, VERIFY=1000, CACHE_BYTES=4 * 1024 * 1024,
    )
    evict(path)
    try:
        for i, (parts, pad) in enumerate(steps):
            args, kwargs, ctx = sim.batch(parts, pad)
            # Reference path: hash + prepare_unique_plan + stage_fitq2_engram_layer
            input_ids, positions, qsl, lb = args
            n_tok = kwargs["num_tokens"]
            n_pad = kwargs["num_tokens_after_padding"]
            n_reqs = kwargs["num_reqs"]
            hashes = hasher(
                input_ids[:n_tok], positions[:n_tok], qsl[: n_reqs + 1],
                image_sentinel_mask(input_ids[:n_tok]), lb[:n_reqs],
                image_sentinel_mask(lb[:n_reqs]),
            )
            ref_stager._host_ids[:n_tok].copy_(hashes[:, :, :COLS])
            for idx, engram in enumerate(ref_stager.engrams):
                tbl = engram.embed_tokens._disk_table
                u_ids, rmap = tbl.prepare_unique_plan(ref_stager._host_ids[:n_tok, idx, :])
                f2m.stage_fitq2_engram_layer(tbl, engram, u_ids, rmap, n_tok, n_pad, COLS)

            fast_stager._fastio_ctx = ctx
            how = fast_step(fast_stager, *args, **kwargs)
            assert how == "fast", f"step {i} fell back"
            for idx in range(LAYERS):
                a = ref_stager.engrams[idx].staged_rows[:n_pad].view(torch.int16)
                b = fast_stager.engrams[idx].staged_rows[:n_pad].view(torch.int16)
                assert torch.equal(a, b), f"step {i} layer {idx} bit mismatch"

        f = fast_stager._fastio
        assert f._is_fitq2_int8row is True
        assert f.stats["verify_mismatch_rows"] == 0
        assert f.stats["small_fast_steps"] == 15
        assert f.stats["ra_hit_rows"] > 0
        tot_hits = sum(f.reader.cache_stats(layer.cache)["hits"] for layer in f.layers)
        assert tot_hits > 0
    finally:
        fast_stager._fastio.close()
        for st in (ref_stager, fast_stager):
            for e in st.engrams:
                e.embed_tokens._disk_table.close()


def test_fitq2_non_int8row_skips_fastio_cleanly(lib, monkeypatch):
    """Non-int8row FITQ 2.0 tables (e.g. packedrow) cleanly skip FastStaging without crashing."""
    engrams = []
    for layer in range(LAYERS):
        table = de.DiskOffloadEngramTable(
            num_embeddings=ROWS, dim=DIM, block_size=BLOCK, packed_fp4=False,
            head_start=0, part_n_hash_cols=COLS, n_hash_cols=TOTAL_COLS,
            vocab_start_idx=OWN_LO, vocab_end_idx=OWN_HI,
        )
        table._fitq2_reader = SimpleNamespace(kind="packedrow", dim=DIM, _row_bytes=64)
        embed = SimpleNamespace(
            disk_offload=True, _disk_table=table, head_start=0, part_n_hash_cols=COLS,
            n_hash_cols=TOTAL_COLS, dim=DIM, block_size=BLOCK, packed_fp4=False, row_bytes=DIM,
            _num_sms=1,
        )
        engrams.append(SimpleNamespace(
            layer_hash_index=layer, embed_tokens=embed,
            staged_rows=torch.zeros((MAX_TOKENS, COLS, DIM), dtype=torch.bfloat16),
        ))
    stager = de.DiskEngramStager.__new__(de.DiskEngramStager)
    shipped_init = getattr(de.DiskEngramStager, "_fastio_shipped_init", de.DiskEngramStager.__init__)
    shipped_init(stager, FakeHash(), engrams, MAX_TOKENS, torch.device("cpu"))
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_FASTIO_THREADS", "2")
    fast = fio.FastStaging(stager, lib, image_sentinel_mask)
    assert fast.active is False
    assert fast.layers is None


def test_lfu_clock_scan_resistance_and_hot_export(lib, table_file):
    """2-bit LFU-Clock preserves hot rows (freq=3) across a cold scan and exports them."""
    reader = fio.RowReader(lib, threads=4)
    fd = os.open(table_file, os.O_RDONLY)
    # Small cache: ~32 sets * 4 ways = 128 slots
    cache = reader.create_cache(128 * 270, DIM)
    try:
        hot_ids = np.arange(OWN_LO, OWN_LO + 24, dtype=np.int64)
        hot_offs = W_OFF + hot_ids * DIM
        dst = np.empty((24, DIM), dtype=np.uint8)
        # Touch hot rows 3 times so they saturate at freq=3
        for _ in range(3):
            reader.read(fd, -1, fio.MODES["buffered"], hot_offs, DIM, dst, cache=cache, row_ids=hot_ids)

        # Scan 200 one-shot cold rows to force evictions
        cold_ids = np.arange(OWN_LO + 500, OWN_LO + 700, dtype=np.int64)
        cold_offs = W_OFF + cold_ids * DIM
        cold_dst = np.empty((200, DIM), dtype=np.uint8)
        reader.read(fd, -1, fio.MODES["buffered"], cold_offs, DIM, cold_dst, cache=cache, row_ids=cold_ids)

        stats = reader.cache_stats(cache)
        assert stats["evictions"] > 0

        # Hot rows must overwhelmingly survive the cold scan (scan resistance)
        hot_misses = reader.read(
            fd, -1, fio.MODES["buffered"], hot_offs, DIM, dst, cache=cache, row_ids=hot_ids
        )
        assert hot_misses <= 4, f"Too many hot rows evicted during cold scan: {hot_misses}/24"

        exported = reader.export_hot(cache, max_ids=100, min_freq=2)
        assert exported.size >= 16
        assert set(hot_ids.tolist()).intersection(set(exported.tolist()))
    finally:
        reader.destroy_cache(cache)
        reader.close()
        os.close(fd)


def test_asymmetric_per_rank_cache_gib_and_warm_reload(lib, fitq2_int8row_file, monkeypatch, tmp_path):
    """Comma-separated CACHE_GIB ('0.002,0.008') sizes TP0 vs TP1 independently, and
    WARM_DIR persists + preloads hot rows across restarts."""
    path, w_off, s_off = fitq2_int8row_file
    assert fio._parse_per_rank_gib("20,72", 0) == 20.0
    assert fio._parse_per_rank_gib("20,72", 1) == 72.0
    assert fio._parse_per_rank_gib("40", 1) == 40.0

    warm_dir = tmp_path / "warm"
    hasher = FakeHash()
    sim = Sim(seed=77)
    sim.add(0, 64)
    steps = [([(0, 16)], 0), ([(0, 16)], 0), ([(0, 16)], 0)]

    st1 = _make_fitq2_stager(
        path, w_off, s_off, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
        MODE="buffered", DECODE=1, READAHEAD=0, CACHE_GIB="0.004,0.012",
        WARM_DIR=str(warm_dir), WARM_MAX_ROWS=50000,
    )
    try:
        for parts, pad in steps:
            args, kwargs, ctx = sim.batch(parts, pad)
            fast_step(st1, *args, **kwargs)
        saved = st1._fastio.save_hot_rows()
        assert saved > 0
        assert (warm_dir / "engram_hot_h0_l0.i32").is_file()
    finally:
        st1._fastio.close()
        for e in st1.engrams:
            e.embed_tokens._disk_table.close()

    # Boot a fresh stager pointing at the same WARM_DIR and verify preload fills cache
    st2 = _make_fitq2_stager(
        path, w_off, s_off, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
        MODE="buffered", DECODE=1, READAHEAD=0, CACHE_GIB="0.004,0.012",
        WARM_DIR=str(warm_dir), WARM_MAX_ROWS=50000,
    )
    try:
        wt = st2._fastio._warm_thread
        if wt is not None:
            wt.join(timeout=10.0)
        filled = sum(st2._fastio.reader.cache_stats(l.cache)["filled"] for l in st2._fastio.layers)
        assert filled >= saved // 2
    finally:
        st2._fastio.close()
        for e in st2.engrams:
            e.embed_tokens._disk_table.close()


# ---- Tier 1: RA thread cap, urgent_pending preemption, deferred RA, fused decode --------


def test_ra_max_threads_cap_and_env(lib, table_file, monkeypatch):
    """urgent=0 read-ahead never exceeds VLLM_DSV41_ENGRAM_FASTIO_RA_MAX_THREADS (default 8)
    even on a 16-thread pool, while returning 100% exact bytes."""
    table = make_table(table_file, own=(0, ROWS))
    layer = fio._Layer(table, fio.MODES["buffered"], scale_ram=False, max_rows=20_000)

    # 1. Default cap is 8 on a 16-thread pool
    monkeypatch.delenv("VLLM_DSV41_ENGRAM_FASTIO_RA_MAX_THREADS", raising=False)
    r_def = fio.RowReader(lib, threads=16)
    try:
        assert r_def.threads == 16
        assert r_def.ra_max_threads == 8
    finally:
        r_def.close()

    # 2. Custom env cap=3 on a 16-thread pool is strictly enforced under heavy RA load
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_FASTIO_RA_MAX_THREADS", "3")
    reader = fio.RowReader(lib, threads=16)
    try:
        assert reader.threads == 16
        assert reader.ra_max_threads == 3
        rng = np.random.default_rng(20261231)
        ids = np.unique(rng.integers(0, ROWS, 20_000))[:16_384].astype(np.int64)
        offs = layer.w_base + ids * DIM
        ref_w = torch.empty((ids.size, DIM), dtype=torch.uint8)
        ref_s = torch.empty((ids.size, SCALE_DIM), dtype=torch.uint8)
        table.read_unique_rows(ids, ref_w, ref_s, executor=None)

        evict(table_file)
        got = np.full((ids.size, DIM), 0xCC, dtype=np.uint8)
        job = reader.submit(layer.w_fd, -1, fio.MODES["buffered"], offs, DIM, got, batch=2)
        reader.wait(job)
        assert np.array_equal(got, ref_w.numpy())
        peak = reader.ra_peak_active()
        assert 1 <= peak <= 3, f"RA concurrency exceeded cap=3: peak={peak}"
        assert reader.urgent_pending() == 0
    finally:
        layer.close()
        reader.close()


def test_urgent_pending_preempts_readahead_exact_bytes(lib, table_file, monkeypatch):
    """Background urgent=0 read-ahead yields immediately when urgent=1 decode reads arrive,
    losing zero rows and keeping every single byte bit-exact (including cancel under load)."""
    table = make_table(table_file, own=(0, ROWS))
    layer = fio._Layer(table, fio.MODES["buffered"], scale_ram=False, max_rows=60_000)
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_FASTIO_RA_MAX_THREADS", "4")
    reader = fio.RowReader(lib, threads=16)
    rng = np.random.default_rng(314159)
    try:
        ra_ids = np.arange(0, 60_000, dtype=np.int64)
        ra_offs = layer.w_base + ra_ids * DIM
        ref_ra = torch.empty((ra_ids.size, DIM), dtype=torch.uint8)
        ref_ra_s = torch.empty((ra_ids.size, SCALE_DIM), dtype=torch.uint8)
        table.read_unique_rows(ra_ids, ref_ra, ref_ra_s, executor=None)

        urg_ids = np.unique(rng.integers(0, ROWS, 512))[:128].astype(np.int64)
        urg_offs = layer.w_base + urg_ids * DIM
        ref_urg = torch.empty((urg_ids.size, DIM), dtype=torch.uint8)
        ref_urg_s = torch.empty((urg_ids.size, SCALE_DIM), dtype=torch.uint8)
        table.read_unique_rows(urg_ids, ref_urg, ref_urg_s, executor=None)

        evict(table_file)
        ra_dst = np.full((ra_ids.size, DIM), 0xEE, dtype=np.uint8)
        # Intentionally wide batch=512 so in-flight RA threads deterministically observe
        # urgent_pending > 0 mid-batch and exercise retry_head re-queuing!
        ra_job = reader.submit(layer.w_fd, -1, fio.MODES["buffered"], ra_offs, DIM, ra_dst, batch=512)
        for _ in range(40):
            urg_dst = np.full((urg_ids.size, DIM), 0x11, dtype=np.uint8)
            reader.read(layer.w_fd, -1, fio.MODES["buffered"], urg_offs, DIM, urg_dst,
                        batch=2, probe_max=0)
            assert np.array_equal(urg_dst, ref_urg.numpy())
        reader.wait(ra_job)

        assert np.array_equal(ra_dst, ref_ra.numpy()), "Preempted RA corrupted or dropped rows"
        assert reader.ra_peak_active() <= 4
        assert reader.urgent_pending() == 0
        assert reader.ra_preemptions() > 0, "Expected at least one mid-batch RA preemption"

        # Verify cancelling a preempted RA job while urgent reads are flying never deadlocks
        # or leaks urgent_pending.
        evict(table_file)
        ra_dst2 = np.zeros((ra_ids.size, DIM), dtype=np.uint8)
        ra_job2 = reader.submit(layer.w_fd, -1, fio.MODES["buffered"], ra_offs, DIM, ra_dst2, batch=256)
        urg_dst2 = np.zeros((urg_ids.size, DIM), dtype=np.uint8)
        reader.read(layer.w_fd, -1, fio.MODES["buffered"], urg_offs, DIM, urg_dst2, batch=2, probe_max=0)
        assert np.array_equal(urg_dst2, ref_urg.numpy())
        reader.wait(ra_job2, cancel=True)
        assert reader.urgent_pending() == 0
        # Pool stays healthy after cancel
        urg_dst3 = np.zeros((urg_ids.size, DIM), dtype=np.uint8)
        reader.read(layer.w_fd, -1, fio.MODES["buffered"], urg_offs, DIM, urg_dst3, batch=2, probe_max=0)
        assert np.array_equal(urg_dst3, ref_urg.numpy())
    finally:
        layer.close()
        reader.close()


def test_deferred_readahead_runs_off_critical_path_and_matches(lib, table_file, monkeypatch):
    """DEFER_RA=1 offloads `_submit_readahead` to the background worker thread so
    `stage_step` returns immediately to launch Step N's GPU kernels, while Step N+1 still
    gets full read-ahead hits and bit-exact staging. DEFER_RA=0 stays synchronous."""
    import threading

    # 1. Verify deferred submit executes on background thread and does NOT block stage_step
    sim = Sim(seed=88)
    sim.add(0, 4096)
    hasher = FakeHash()
    shipped = make_stager(table_file, hasher, fast=False)
    fast = make_stager(table_file, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
                       MODE="buffered", READAHEAD=1, DEFER_RA=1)
    seen_threads: list[str] = []
    orig_sync = fast._fastio._submit_readahead_sync
    ra_started = threading.Event()
    ra_release = threading.Event()
    gate_first = {"active": True}

    def gated_sync(next_buf, num_next):
        seen_threads.append(threading.current_thread().name)
        if gate_first["active"]:
            gate_first["active"] = False
            ra_started.set()
            assert ra_release.wait(timeout=5.0), "main thread never released RA gate"
        return orig_sync(next_buf, num_next)

    monkeypatch.setattr(fast._fastio, "_submit_readahead_sync", gated_sync)
    try:
        steps = prefill_steps(0, 4096, 1024)
        for i, (parts, pad) in enumerate(steps):
            args, kwargs, ctx = sim.batch(parts, pad)
            shipped_step(shipped, *args, **kwargs)
            fast._fastio_ctx = ctx
            how = fast_step(fast, *args, **kwargs)
            assert how == "fast"
            assert_same(shipped, fast, kwargs, f"deferred step {i}")
            if i == 0:
                # Step 0 returned BEFORE ra_release was set -> stage_step did NOT block
                # on `_submit_readahead_sync`!
                assert ra_started.wait(timeout=2.0), "background RA worker did not start"
                ra_release.set()
        fast._fastio._flush_ra_submit()
        assert len(seen_threads) == 3
        assert all(t.startswith("engram-ra-submit-") for t in seen_threads), seen_threads
        assert fast._fastio.stats["ra_hit_rows"] > 0
        assert fast._fastio.stats["ra_miss_rows"] == 0
    finally:
        ra_release.set()
        fast._fastio.close()

    # 2. Verify DEFER_RA=0 runs synchronously on calling thread
    sim2 = Sim(seed=89)
    sim2.add(0, 3000)
    hasher2 = FakeHash()
    shipped2 = make_stager(table_file, hasher2, fast=False)
    fast2 = make_stager(table_file, hasher2, fast=True, lib=lib, monkeypatch=monkeypatch,
                        MODE="buffered", READAHEAD=1, DEFER_RA=0)
    sync_threads: list[str] = []
    orig_sync2 = fast2._fastio._submit_readahead_sync

    def trace_sync2(next_buf, num_next):
        sync_threads.append(threading.current_thread().name)
        return orig_sync2(next_buf, num_next)

    monkeypatch.setattr(fast2._fastio, "_submit_readahead_sync", trace_sync2)
    try:
        main_name = threading.current_thread().name
        for i, (parts, pad) in enumerate(prefill_steps(0, 3000, 1024)):
            args, kwargs, ctx = sim2.batch(parts, pad)
            shipped_step(shipped2, *args, **kwargs)
            fast2._fastio_ctx = ctx
            assert fast_step(fast2, *args, **kwargs) == "fast"
            assert_same(shipped2, fast2, kwargs, f"sync step {i}")
        assert len(sync_threads) == 2 and all(t == main_name for t in sync_threads)
    finally:
        fast2._fastio.close()

    # 3. Verify background submit failure cleanly disables fast path on next step
    sim3 = Sim(seed=90)
    sim3.add(0, 3000)
    hasher3 = FakeHash()
    shipped3 = make_stager(table_file, hasher3, fast=False)
    fast3 = make_stager(table_file, hasher3, fast=True, lib=lib, monkeypatch=monkeypatch,
                        MODE="buffered", READAHEAD=1, DEFER_RA=1)

    def failing_sync(next_buf, num_next):
        raise RuntimeError("injected bg ra error")

    monkeypatch.setattr(fast3._fastio, "_submit_readahead_sync", failing_sync)
    try:
        outcomes = []
        for i, (parts, pad) in enumerate(prefill_steps(0, 3000, 1024)):
            args, kwargs, ctx = sim3.batch(parts, pad)
            shipped_step(shipped3, *args, **kwargs)
            fast3._fastio_ctx = ctx
            outcomes.append(fast_step(fast3, *args, **kwargs))
            assert_same(shipped3, fast3, kwargs, f"bg-err step {i}")
        assert outcomes == ["fast", "shipped", "shipped"]
        assert not fast3._fastio.active
    finally:
        fast3._fastio.close()


def _sim_triton_decode_fitq2_int8row(
    gpu_w: torch.Tensor,
    gpu_s_u8: torch.Tensor,
    gpu_ids: torch.Tensor,
    out_2d: torch.Tensor,
    num_rows: int,
    total_rows: int,
    dim: int,
) -> None:
    """Exact row-by-row semantic model of `_decode_fitq2_int8row_kernel` on CPU."""
    s_f16 = gpu_s_u8.view(torch.float16).reshape(-1)
    for row in range(total_rows):
        if row >= num_rows:
            out_2d[row, :dim].zero_()
            continue
        uid = int(gpu_ids[row].item())
        if uid < 0:
            out_2d[row, :dim].zero_()
            continue
        scale = float(s_f16[uid].to(torch.float32).item())
        w_f32 = gpu_w[uid, :dim].to(torch.float32)
        out_2d[row, :dim] = (scale * (w_f32 - 128.0)).to(out_2d.dtype)


def test_fused_decode_fitq2_int8row_semantics_and_opt_out(lib, fitq2_int8row_file, monkeypatch):
    """Fused `_decode_fitq2_int8row` Triton path matches the original PyTorch reference
    bit-for-bit across all 256 uint8 values, edge FP16 scales (subnormals, -0.0, max),
    dead slots (-1), and padding tokens; VLLM_DSV41_ENGRAM_FASTIO_FUSED_DECODE=0 opts out."""
    path, w_off, s_off = fitq2_int8row_file

    # 1. Verify bit-exact parity across exhaustive uint8 & edge FP16 scales
    dim = 300  # non-power-of-2 to exercise multi-tile loop as well as dim=256
    num_unique = 8
    num_tokens = 3
    pad_tokens = 5
    heads = 4
    num_rows = num_tokens * heads
    total_rows = pad_tokens * heads

    w_u8 = torch.arange(num_unique * dim, dtype=torch.int64).remainder(256).to(torch.uint8).view(num_unique, dim)
    edge_scales = torch.tensor(
        [0.0, -0.0, 2.0**-24, 2.0**-14, -0.125, 0.333251953125, 17.5, 65504.0],
        dtype=torch.float16,
    )
    s_u8 = edge_scales.view(torch.uint8).reshape(num_unique, 2).contiguous()
    row_map = torch.tensor([0, -1, 1, 2, 3, 4, -1, 5, 6, 7, 1, -1], dtype=torch.int32)

    # Original PyTorch eager reference
    ref_out = torch.full((pad_tokens, heads, dim), 7.0, dtype=torch.bfloat16)
    s_f32 = s_u8.view(torch.float16).reshape(num_unique, 1).to(torch.float32)
    uniq_bf = (s_f32 * (w_u8.to(torch.float32) - 128.0)).to(torch.bfloat16)
    valid = row_map >= 0
    gathered = uniq_bf.index_select(0, row_map.clamp_min(0).to(torch.int64))
    zero = torch.zeros((), dtype=torch.bfloat16)
    torch.where(valid.unsqueeze(1), gathered, zero, out=ref_out[:num_tokens].view(num_rows, dim))
    ref_out[num_tokens:pad_tokens].zero_()

    # Fused Triton semantic model
    triton_out = torch.full((pad_tokens, heads, dim), 7.0, dtype=torch.bfloat16)
    _sim_triton_decode_fitq2_int8row(
        w_u8, s_u8, row_map, triton_out.view(total_rows, dim), num_rows, total_rows, dim
    )
    assert torch.equal(ref_out.view(torch.int16), triton_out.view(torch.int16))

    # 2. Verify FastStaging CUDA dispatch honors VLLM_DSV41_ENGRAM_FASTIO_FUSED_DECODE=1 vs 0
    for env_flag, expect_triton in [("1", True), ("0", False)]:
        st = _make_fitq2_stager(
            path, w_off, s_off, FakeHash(), fast=True, lib=lib, monkeypatch=monkeypatch,
            MODE="buffered", READAHEAD=0, FUSED_DECODE=env_flag,
        )
        try:
            fast = st._fastio
            assert fast.fused_decode is expect_triton
            triton_calls = {"n": 0}

            def _fake_triton_call(gw, gs, gids, out2d, nr, tr, d):
                triton_calls["n"] += 1
                _sim_triton_decode_fitq2_int8row(gw, gs, gids, out2d, nr, tr, d)

            monkeypatch.setattr(fio, "_HAS_TRITON", True)
            monkeypatch.setattr(fio, "_decode_fitq2_int8row_triton", _fake_triton_call)

            # Simulate CUDA device branch on CPU tensors to exercise dispatch + zero-pad
            fake_dev = SimpleNamespace(type="cuda")
            st.device = fake_dev
            st._pin_memory = False
            st._gpu_weight = torch.empty((16, DIM), dtype=torch.uint8)
            st._gpu_row_idx = torch.empty((pad_tokens * COLS,), dtype=torch.int32)
            fast._fitq2_gpu_s = torch.empty((16, 2), dtype=torch.uint8)
            fast._fitq2_zero = torch.zeros((), dtype=torch.bfloat16)

            engram = st.engrams[0]
            engram.staged_rows.fill_(3.0)
            hw = w_u8[:, :DIM].contiguous()
            hs = s_u8.contiguous()
            hmap = torch.tensor(
                [(i % num_unique) if (i % 3 != 1) else -1 for i in range(num_tokens * COLS)],
                dtype=torch.int32,
            )
            fast._decode_fitq2_int8row(
                engram, num_tokens, num_unique, hw, hs, hmap,
                num_tokens_after_padding=pad_tokens,
            )
            assert triton_calls["n"] == (1 if expect_triton else 0)

            # Compare against CPU PyTorch reference bit-for-bit
            exp = torch.zeros((pad_tokens, COLS, DIM), dtype=torch.bfloat16)
            sf = hs.view(torch.float16).reshape(num_unique, 1).to(torch.float32)
            ub = (sf * (hw.to(torch.float32) - 128.0)).to(torch.bfloat16)
            v = hmap >= 0
            g = ub.index_select(0, hmap.clamp_min(0).to(torch.int64))
            torch.where(v.unsqueeze(1), g, torch.zeros((), dtype=torch.bfloat16),
                        out=exp[:num_tokens].view(num_tokens * COLS, DIM))
            assert torch.equal(
                engram.staged_rows[:pad_tokens].view(torch.int16),
                exp.view(torch.int16),
            )
            # Also verify num_unique == 0 clears all padded tokens
            engram.staged_rows[:pad_tokens].fill_(5.0)
            fast._decode_fitq2_int8row(
                engram, num_tokens, 0, hw, hs, hmap, num_tokens_after_padding=pad_tokens
            )
            assert torch.equal(
                engram.staged_rows[:pad_tokens].view(torch.int16),
                torch.zeros((pad_tokens, COLS, DIM), dtype=torch.bfloat16).view(torch.int16),
            )
        finally:
            fast.close()
            for e in st.engrams:
                e.embed_tokens._disk_table.close()


# ---- Wave C3: Triton fused-decode warmup & Layer-14 split-stage overlap -----------------


def test_fused_decode_triton_do_not_specialize_and_startup_warmup(
    lib, fitq2_int8row_file, monkeypatch
):
    """Task 2: `_decode_fitq2_int8row_kernel` marks `num_rows` & `total_rows` as
    `do_not_specialize` (1 compiled variant for all shapes) and `FastStaging._build_layers`
    warms it up once at startup when CUDA + fused_decode are active."""
    path, w_off, s_off = fitq2_int8row_file

    # 1. Inspect Triton JIT metadata directly (zero GPU required)
    if fio._HAS_TRITON:
        kern = fio._decode_fitq2_int8row_kernel
        arg_names = list(getattr(kern, "arg_names", ()))
        dns = set(getattr(kern, "do_not_specialize", ()))
        dns_idx = set(getattr(kern, "do_not_specialize_indices", ()))
        assert "num_rows" in arg_names and "total_rows" in arg_names
        num_idx = arg_names.index("num_rows")
        tot_idx = arg_names.index("total_rows")
        assert ("num_rows" in dns or num_idx in dns_idx), (dns, dns_idx)
        assert ("total_rows" in dns or tot_idx in dns_idx), (dns, dns_idx)
        # Strides and dim remain specialized for vectorized loads/stores
        for keep in ("stride_w", "stride_s", "stride_out", "dim"):
            kidx = arg_names.index(keep)
            assert keep not in dns and kidx not in dns_idx

    # 2. Verify startup warmup invokes `_decode_fitq2_int8row_triton` with exact dtypes/strides
    #    on CUDA and skips cleanly when FUSED_DECODE=0 or during CUDA graph capture.
    warmup_calls: list[tuple] = []

    def _spy_triton(gw, gs, gids, out2d, nr, tr, d):
        warmup_calls.append((gw.dtype, tuple(gw.shape), gs.dtype, tuple(gs.shape),
                             gids.dtype, tuple(gids.shape), out2d.dtype, tuple(out2d.shape),
                             nr, tr, d))

    monkeypatch.setattr(fio, "_HAS_TRITON", True)
    monkeypatch.setattr(fio, "_decode_fitq2_int8row_triton", _spy_triton)

    # Intercept torch tensor constructors inside _warmup_fused_decode so device="cuda"
    # resolves to CPU tensors without allocating any GPU memory.
    real_zeros = torch.zeros
    real_empty = torch.empty
    real_tensor = torch.tensor
    fake_cuda = SimpleNamespace(type="cuda")

    def _cpu_if_fake(fn):
        def _wrap(*args, **kwargs):
            if kwargs.get("device") is fake_cuda:
                kwargs["device"] = torch.device("cpu")
            return fn(*args, **kwargs)
        return _wrap

    monkeypatch.setattr(torch, "zeros", _cpu_if_fake(real_zeros))
    monkeypatch.setattr(torch, "empty", _cpu_if_fake(real_empty))
    monkeypatch.setattr(torch, "tensor", _cpu_if_fake(real_tensor))

    def _build_with(fused_flag: str, capturing: bool):
        warmup_calls.clear()
        monkeypatch.setattr(fio, "_is_cuda_graph_capturing", lambda: capturing)
        engrams = []
        for layer in range(LAYERS):
            table = _make_fitq2_int8row_table(path, w_off, s_off)
            embed = SimpleNamespace(
                disk_offload=True, _disk_table=table, head_start=0, part_n_hash_cols=COLS,
                n_hash_cols=TOTAL_COLS, dim=DIM, block_size=BLOCK, packed_fp4=False,
                row_bytes=DIM, _num_sms=1,
            )
            engrams.append(SimpleNamespace(
                layer_hash_index=layer, embed_tokens=embed,
                staged_rows=real_zeros((MAX_TOKENS, COLS, DIM), dtype=torch.bfloat16),
            ))
        st = de.DiskEngramStager.__new__(de.DiskEngramStager)
        shipped_init = getattr(de.DiskEngramStager, "_fastio_shipped_init", de.DiskEngramStager.__init__)
        shipped_init(st, FakeHash(), engrams, MAX_TOKENS, torch.device("cpu"))
        st.device = fake_cuda
        monkeypatch.setenv("VLLM_DSV41_ENGRAM_FASTIO_THREADS", "2")
        monkeypatch.setenv("VLLM_DSV41_ENGRAM_FASTIO_FUSED_DECODE", fused_flag)
        monkeypatch.setenv("VLLM_DSV41_ENGRAM_FASTIO_READAHEAD", "0")
        fast = fio.FastStaging(st, lib, image_sentinel_mask)
        return st, fast

    st1, fast1 = _build_with("1", capturing=False)
    try:
        assert fast1._fused_decode_warmed is True
        assert warmup_calls == [
            (torch.uint8, (2, DIM), torch.uint8, (2, 2), torch.int32, (3,),
             torch.bfloat16, (4, DIM), 3, 4, DIM)
        ]
    finally:
        fast1.close()
        for e in st1.engrams:
            e.embed_tokens._disk_table.close()

    st2, fast2 = _build_with("0", capturing=False)
    try:
        assert fast2._fused_decode_warmed is False
        assert warmup_calls == []
    finally:
        fast2.close()
        for e in st2.engrams:
            e.embed_tokens._disk_table.close()

    st3, fast3 = _build_with("1", capturing=True)
    try:
        assert fast3._fused_decode_warmed is False
        assert warmup_calls == []
    finally:
        fast3.close()
        for e in st3.engrams:
            e.embed_tokens._disk_table.close()


class _ReadyEngram:
    """Minimal Engram stand-in exposing vLLM's `_ready_rows(num_tokens)` contract."""

    def __init__(self, layer_hash_index: int, embed_tokens, max_tokens: int):
        self.layer_hash_index = layer_hash_index
        self.embed_tokens = embed_tokens
        self.staged_rows = torch.zeros((max_tokens, COLS, DIM), dtype=torch.bfloat16)

    def _ready_rows(self, num_tokens: int) -> torch.Tensor:
        return self.staged_rows[:num_tokens]


def _make_ready_stager(path, hasher, fast: bool, lib=None, monkeypatch=None,
                       fitq2_offs=None, **env):
    engrams = []
    for layer in range(LAYERS):
        if fitq2_offs is not None:
            table = _make_fitq2_int8row_table(path, fitq2_offs[0], fitq2_offs[1])
        else:
            table = make_table(path)
        embed = SimpleNamespace(
            disk_offload=True, _disk_table=table, head_start=0, part_n_hash_cols=COLS,
            n_hash_cols=TOTAL_COLS, dim=DIM, block_size=BLOCK, packed_fp4=False, row_bytes=DIM,
            _num_sms=1,
        )
        engrams.append(_ReadyEngram(layer, embed, MAX_TOKENS))
    stager = de.DiskEngramStager.__new__(de.DiskEngramStager)
    shipped_init = getattr(de.DiskEngramStager, "_fastio_shipped_init", de.DiskEngramStager.__init__)
    shipped_init(stager, hasher, engrams, MAX_TOKENS, torch.device("cpu"))
    stager._fastio = None
    stager._fastio_ctx = None
    if fast:
        for key, value in {"THREADS": 4, **env}.items():
            if key.startswith("VLLM_"):
                monkeypatch.setenv(key, str(value))
            else:
                monkeypatch.setenv(f"VLLM_DSV41_ENGRAM_FASTIO_{key}", str(value))
        stager._fastio = fio.FastStaging(stager, lib, image_sentinel_mask)
    return stager


def test_split_l14_concurrency_proof_and_bit_exact_parity(
    lib, table_file, fitq2_int8row_file, monkeypatch
):
    """Task 3: VLLM_DSV41_ENGRAM_SPLIT_L14=1 returns from `stage_step` BEFORE Layer 14
    finishes staging (Layer 1 ready immediately, Layer 14 overlapped on `engram-split-*`),
    and matches the shipped path bit-for-bit across prefill + decode + read-ahead + cache."""
    import threading

    # 1. FP8/MXFP4 with concurrency gate proving stage_step returns before L14 completes
    sim = Sim(seed=301)
    sim.add(0, 2500, image_at=(3, 1023, 2499))
    sim.add(1, 200)
    for req in (0, 1):
        sim.all_ids[req, sim.prefill_len[req] : sim.prefill_len[req] + 64] = torch.from_numpy(
            sim.rng.integers(0, 50_000, 64).astype(np.int32)
        )
    steps = prefill_steps(0, 2500, 1024) + [([(1, 200)], 4)]
    for i in range(6):
        steps.append(([(0, 4), (1, 4)], i % 2))

    hasher = FakeHash()
    shipped = _make_ready_stager(table_file, hasher, fast=False)
    fast = _make_ready_stager(
        table_file, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
        MODE="buffered", DECODE=1, READAHEAD=1, DEFER_RA=1, VERIFY=1000,
        CACHE_BYTES=4 * 1024 * 1024,
        VLLM_DSV41_ENGRAM_SPLIT_L14="1",
        VLLM_DSV41_ENGRAM_SPLIT_L14_MIN_TOKENS="64",
    )
    f = fast._fastio
    assert f._split_hooks_installed is True
    orig_ready_l14 = f._orig_ready_rows[1]
    assert fast.engrams[1]._ready_rows is not orig_ready_l14

    l14_started = threading.Event()
    l14_release = threading.Event()
    l14_threads: list[str] = []
    real_fill_w = f._fill_weight
    gate_once = {"armed": True}

    def _gated_fill_w(layer, ids, host_w, stats=None):
        if layer is f.layers[1]:
            l14_threads.append(threading.current_thread().name)
            if gate_once["armed"]:
                gate_once["armed"] = False
                l14_started.set()
                assert l14_release.wait(timeout=5.0), "main thread never released L14 gate"
        return real_fill_w(layer, ids, host_w, stats=stats)

    monkeypatch.setattr(f, "_fill_weight", _gated_fill_w)
    evict(table_file)
    try:
        for i, (parts, pad) in enumerate(steps):
            args, kwargs, ctx = sim.batch(parts, pad)
            shipped_step(shipped, *args, **kwargs)
            fast._fastio_ctx = ctx
            assert fast_step(fast, *args, **kwargs) == "fast"
            n_tok = kwargs["num_tokens"]
            n_pad = kwargs["num_tokens_after_padding"]

            # Layer 1 is immediately ready before L14 even finishes!
            r0 = fast.engrams[0]._ready_rows(n_tok)
            assert torch.equal(
                r0.view(torch.int16),
                shipped.engrams[0].staged_rows[:n_tok].view(torch.int16),
            )
            if i == 0:
                # Proves stage_step() returned BEFORE l14_release was set!
                assert l14_started.wait(timeout=2.0), "L14 background thread did not start"
                assert 1 in f._split_pending
                l14_release.set()

            # Simulate Layer 14 forward consuming `_ready_rows` (twice to verify idempotence)
            r1 = fast.engrams[1]._ready_rows(n_tok)
            r1_again = fast.engrams[1]._ready_rows(n_tok)
            assert torch.equal(r1.view(torch.int16), r1_again.view(torch.int16))
            assert torch.equal(
                fast.engrams[1].staged_rows[:n_pad].view(torch.int16),
                shipped.engrams[1].staged_rows[:n_pad].view(torch.int16),
            )
            assert_same(shipped, fast, kwargs, f"split-l14 step {i}")

        assert f.stats["split_l14_steps"] == 4
        assert f.stats["small_fast_steps"] == 6
        assert f.stats["ra_hit_rows"] > 0
        assert f.stats["verify_mismatch_rows"] == 0
        assert len(l14_threads) == 4
        assert all(t.startswith("engram-split-") for t in l14_threads), l14_threads
    finally:
        l14_release.set()
        f.close()
        assert fast.engrams[1]._ready_rows is orig_ready_l14

    # 2. FITQ 2.0 int8row bit-exact parity under SPLIT_L14=1
    import dsv41_fitq2_moe as f2m

    path, w_off, s_off = fitq2_int8row_file
    sim2 = Sim(seed=302)
    sim2.add(0, 2200, image_at=(2, 1023))
    steps2 = prefill_steps(0, 2200, 1024)
    hasher2 = FakeHash()
    ref2 = _make_ready_stager(path, hasher2, fast=False, fitq2_offs=(w_off, s_off))
    fast2 = _make_ready_stager(
        path, hasher2, fast=True, lib=lib, monkeypatch=monkeypatch,
        fitq2_offs=(w_off, s_off),
        MODE="buffered", DECODE=1, READAHEAD=1, DEFER_RA=1, VERIFY=1000,
        CACHE_BYTES=4 * 1024 * 1024,
        VLLM_DSV41_ENGRAM_SPLIT_L14="1",
        VLLM_DSV41_ENGRAM_SPLIT_L14_MIN_TOKENS="64",
    )
    try:
        for i, (parts, pad) in enumerate(steps2):
            args, kwargs, ctx = sim2.batch(parts, pad)
            input_ids, positions, qsl, lb = args
            n_tok = kwargs["num_tokens"]
            n_pad = kwargs["num_tokens_after_padding"]
            n_reqs = kwargs["num_reqs"]
            hashes = hasher2(
                input_ids[:n_tok], positions[:n_tok], qsl[: n_reqs + 1],
                image_sentinel_mask(input_ids[:n_tok]), lb[:n_reqs],
                image_sentinel_mask(lb[:n_reqs]),
            )
            ref2._host_ids[:n_tok].copy_(hashes[:, :, :COLS])
            for idx, engram in enumerate(ref2.engrams):
                tbl = engram.embed_tokens._disk_table
                u_ids, rmap = tbl.prepare_unique_plan(ref2._host_ids[:n_tok, idx, :])
                f2m.stage_fitq2_engram_layer(tbl, engram, u_ids, rmap, n_tok, n_pad, COLS)

            fast2._fastio_ctx = ctx
            assert fast_step(fast2, *args, **kwargs) == "fast"
            _ = fast2.engrams[0]._ready_rows(n_tok)
            _ = fast2.engrams[1]._ready_rows(n_tok)
            for idx in range(LAYERS):
                assert torch.equal(
                    ref2.engrams[idx].staged_rows[:n_pad].view(torch.int16),
                    fast2.engrams[idx].staged_rows[:n_pad].view(torch.int16),
                ), f"fitq2 split-l14 step {i} layer {idx} mismatch"
        assert fast2._fastio.stats["split_l14_steps"] == len(steps2)
        assert fast2._fastio.stats["verify_mismatch_rows"] == 0
    finally:
        fast2._fastio.close()
        for st in (ref2, fast2):
            for e in st.engrams:
                e.embed_tokens._disk_table.close()


def test_split_l14_aborted_step_drain_and_graph_guards(lib, table_file, monkeypatch):
    """Task 3 edge cases: aborted forward drains cleanly on next step; CUDA graph capture,
    FULL-graph token sizes, pure-decode batches, and missing `_ready_rows` never split."""
    sim = Sim(seed=303)
    sim.add(0, 2200)
    hasher = FakeHash()
    shipped = _make_ready_stager(table_file, hasher, fast=False)
    fast = _make_ready_stager(
        table_file, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
        MODE="buffered", READAHEAD=1, DEFER_RA=1,
        VLLM_DSV41_ENGRAM_SPLIT_L14="1",
        VLLM_DSV41_ENGRAM_SPLIT_L14_MIN_TOKENS="64",
    )
    f = fast._fastio
    try:
        # Step 0: deferred L14 is NEVER consumed (aborted forward)
        args0, kwargs0, ctx0 = sim.batch([(0, 256)], pad=0)
        shipped_step(shipped, *args0, **kwargs0)
        fast._fastio_ctx = ctx0
        assert fast_step(fast, *args0, **kwargs0) == "fast"
        assert 1 in f._split_pending and f.stats["split_l14_steps"] == 1

        # Step 1: drains Step 0's unconsumed L14 cleanly before staging Step 1
        args1, kwargs1, ctx1 = sim.batch([(0, 256)], pad=4)
        shipped_step(shipped, *args1, **kwargs1)
        fast._fastio_ctx = ctx1
        assert fast_step(fast, *args1, **kwargs1) == "fast"
        assert f.stats["split_l14_drains"] == 1
        _ = fast.engrams[1]._ready_rows(kwargs1["num_tokens"])
        assert_same(shipped, fast, kwargs1, "post-drain step 1")

        # Graph guards:
        # (a) <= _split_l14_max_full_tokens must NOT split
        f._split_l14_max_full_tokens = 256
        assert f._should_split_l14(256, 256, small=False, ctx=ctx1, cuda=False) is False
        assert f._should_split_l14(257, 257, small=False, ctx=ctx1, cuda=False) is True
        f._split_l14_max_full_tokens = 0

        # (b) pure decode batch (is_prefilling_np all False) must NOT split
        decode_ctx = (SimpleNamespace(is_prefilling_np=np.array([False, False])), None)
        assert f._should_split_l14(128, 128, small=False, ctx=decode_ctx, cuda=False) is False

        # (c) CUDA graph capture active must NOT split
        monkeypatch.setattr(fio, "_is_cuda_graph_capturing", lambda: True)
        assert f._should_split_l14(512, 512, small=False, ctx=ctx1, cuda=True) is False
        monkeypatch.setattr(fio, "_is_cuda_graph_capturing", lambda: False)
    finally:
        f.close()

    # (d) Engram without `_ready_rows` keeps `_split_hooks_installed = False` (synchronous)
    st_plain = make_stager(
        table_file, FakeHash(), fast=True, lib=lib, monkeypatch=monkeypatch,
        MODE="buffered", READAHEAD=0,
    )
    try:
        assert st_plain._fastio._split_hooks_installed is False
    finally:
        st_plain._fastio.close()


@pytest.mark.parametrize("failure_mode", ["exception", "verify_mismatch"])
def test_split_l14_failure_recovers_bit_exact_via_shipped_fallback(
    lib, table_file, monkeypatch, failure_mode
):
    """Task 3 fault tolerance: an exception or verification mismatch in Layer 14's
    background worker disables fastio cleanly (zero deadlock) AND re-stages Layer 14
    via the shipped reader so the current step STILL produces bit-exact rows."""
    sim = Sim(seed=304)
    sim.add(0, 1024)
    hasher = FakeHash()
    shipped = _make_ready_stager(table_file, hasher, fast=False)
    fast = _make_ready_stager(
        table_file, hasher, fast=True, lib=lib, monkeypatch=monkeypatch,
        MODE="buffered", READAHEAD=1, DEFER_RA=1, VERIFY=1000,
        VLLM_DSV41_ENGRAM_SPLIT_L14="1",
        VLLM_DSV41_ENGRAM_SPLIT_L14_MIN_TOKENS="64",
    )
    f = fast._fastio
    real_fill_w = f._fill_weight
    fired = {"done": False}

    def _faulty_fill_w(layer, ids, host_w, stats=None):
        if layer is f.layers[1] and not fired["done"]:
            fired["done"] = True
            if failure_mode == "exception":
                raise RuntimeError("injected L14 NVMe fault")
            real_fill_w(layer, ids, host_w, stats=stats)
            host_w[0, 3] ^= 0x55
            return
        return real_fill_w(layer, ids, host_w, stats=stats)

    monkeypatch.setattr(f, "_fill_weight", _faulty_fill_w)
    try:
        # Step 0: L14 faults / mismatches -> recovered bit-exact inside _ready_rows()
        args0, kwargs0, ctx0 = sim.batch([(0, 256)], pad=2)
        shipped_step(shipped, *args0, **kwargs0)
        fast._fastio_ctx = ctx0
        assert fast_step(fast, *args0, **kwargs0) == "fast"
        _ = fast.engrams[0]._ready_rows(kwargs0["num_tokens"])
        _ = fast.engrams[1]._ready_rows(kwargs0["num_tokens"])
        assert f.active is False
        assert f._split_hooks_installed is False
        assert_same(shipped, fast, kwargs0, f"split-l14 recovery ({failure_mode}) step 0")

        # Step 1: runs cleanly on shipped path
        args1, kwargs1, ctx1 = sim.batch([(0, 256)], pad=0)
        shipped_step(shipped, *args1, **kwargs1)
        fast._fastio_ctx = ctx1
        assert fast_step(fast, *args1, **kwargs1) == "shipped"
        assert_same(shipped, fast, kwargs1, f"split-l14 recovery ({failure_mode}) step 1")
    finally:
        f.close()




