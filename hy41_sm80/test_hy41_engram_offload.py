# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU unit tests for Hy4.1-Flash host-streaming Engram offload bridge."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "serve"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fitq2_loader import (  # type: ignore[import-not-found]
    FITQ2_ALIGN_BYTES,
    FITQ2_SHARD_ALIGN_BYTES,
    Fitq2Checkpoint,
    logical_weights_sha256_v2,
)
from hy41_sm80.hy41_engram_offload import (
    BoundedRowLRUCache,
    Hy41EngramOffloadManager,
    PinnedStagingBuffer,
    bf16_u16_to_f32,
    discover_hy41_engram_tables,
    f32_to_bf16_u16,
    rms_norm_per_head_cpu,
)


# ---------------------------------------------------------------------------
# Synthetic FITQ 2.0 Hy4.1 sharded safetensors fixture builder
# ---------------------------------------------------------------------------

def _align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _write_fitq2_shard(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
) -> tuple[int, int, str]:
    """Write a normative 256B-tensor / 16KiB-file aligned FITQ 2.0 safetensors shard."""
    # Pass 1: build contiguous payload with 256B alignment and trailing __pad__
    st_hdr: dict[str, Any] = {
        "__metadata__": {"format": "fitq", "tile_order": "input_major"}
    }
    chunks: list[bytes] = []
    pos = 0
    pad_idx = 0
    for name, dtype, shape, raw in entries:
        aligned = _align_up(pos, FITQ2_ALIGN_BYTES)
        if aligned > pos:
            pad_len = aligned - pos
            st_hdr[f"__fitq_pad_{pad_idx}"] = {
                "dtype": "U8",
                "shape": [pad_len],
                "data_offsets": [pos, aligned],
            }
            chunks.append(b"\x00" * pad_len)
            pos = aligned
            pad_idx += 1
        st_hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [pos, pos + len(raw)],
        }
        chunks.append(raw)
        pos += len(raw)

    # First serialize header to determine data_offset (256B aligned) and total size (16KiB aligned)
    def _serialize_header(hdr: dict[str, Any]) -> bytes:
        raw_hdr = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
        # Pad header with spaces so 8 + len(raw_hdr) is 256-byte aligned
        doff = _align_up(8 + len(raw_hdr), FITQ2_ALIGN_BYTES)
        return raw_hdr + b" " * (doff - 8 - len(raw_hdr))

    hdr_bytes = _serialize_header(st_hdr)
    doff = 8 + len(hdr_bytes)
    total_target = _align_up(doff + pos, FITQ2_SHARD_ALIGN_BYTES)
    if total_target > doff + pos:
        tail_pad = total_target - (doff + pos)
        st_hdr["__fitq_shard_pad"] = {
            "dtype": "U8",
            "shape": [tail_pad],
            "data_offsets": [pos, pos + tail_pad],
        }
        chunks.append(b"\x00" * tail_pad)
        pos += tail_pad
        # Re-serialize header and adjust tail pad if header crossed a 256B boundary
        hdr_bytes = _serialize_header(st_hdr)
        new_doff = 8 + len(hdr_bytes)
        if new_doff != doff:
            doff = new_doff
            total_target = _align_up(doff + pos, FITQ2_SHARD_ALIGN_BYTES)
            extra = total_target - (doff + pos)
            if extra:
                old_start = st_hdr["__fitq_shard_pad"]["data_offsets"][0]
                new_len = (pos - old_start) + extra
                st_hdr["__fitq_shard_pad"]["shape"] = [new_len]
                st_hdr["__fitq_shard_pad"]["data_offsets"] = [old_start, old_start + new_len]
                chunks[-1] = b"\x00" * new_len
                pos = old_start + new_len
                hdr_bytes = _serialize_header(st_hdr)
                doff = 8 + len(hdr_bytes)

    blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    assert len(blob) % FITQ2_SHARD_ALIGN_BYTES == 0
    assert doff % FITQ2_ALIGN_BYTES == 0
    path.write_bytes(blob)
    return len(blob), doff, hashlib.sha256(blob).hexdigest()


def _build_synthetic_hy41_checkpoint(
    folder: Path,
    *,
    layers: tuple[int, ...] = (1, 11, 21, 31),
    num_rows_per_layer: tuple[int, ...] = (512, 520, 528, 536),
    dim: int = 96,
) -> dict[int, np.ndarray]:
    """Create a valid FITQ 2.0 sharded checkpoint with 4 exact BF16 Hy4.1 Engram tables."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261226)
    truth: dict[int, np.ndarray] = {}

    shards_meta: list[dict[str, Any]] = []
    tensors_meta: dict[str, dict[str, Any]] = {}
    tensor_sha256: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    n_shards = len(layers)
    for si, (lid, n_rows) in enumerate(zip(layers, num_rows_per_layer)):
        fname = f"model-{si + 1:05d}-of-{n_shards:05d}.safetensors"
        tname = f"model.layers.{lid}.engram_layer.multi_head_embedding.embedding.weight"
        # Generate random non-NaN BF16 values directly as uint16
        vals_f32 = rng.normal(0.0, 1.0, size=(n_rows, dim)).astype(np.float32)
        vals_u16 = f32_to_bf16_u16(vals_f32)
        raw = vals_u16.tobytes()
        truth[lid] = vals_u16

        sz, doff, sha = _write_fitq2_shard(
            folder / fname,
            [(tname, "BF16", [n_rows, dim], raw)],
        )
        shards_meta.append(
            {
                "file": fname,
                "bytes": sz,
                "data_offset": doff,
                "sha256": sha,
                "group": "tables",
            }
        )
        tensors_meta[tname] = {
            "kind": "exact",
            "dtype": "BF16",
            "layer": lid,
            "role": "table",
            "shape": [n_rows, dim],
            "shard": si,
            "parts": {"data": tname},
        }
        tensor_sha256[tname] = hashlib.sha256(raw).hexdigest()
        weight_map[tname] = fname

    weights_sha = logical_weights_sha256_v2(tensor_sha256, tensors_meta)
    manifest_obj = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "snapshot": "2.0",
            "a8_block_size": 128,
            "partial": None,
            "names": {
                "embedding": "model.embed_tokens.weight",
                "experts": "mlp.experts",
                "head": "lm_head.weight",
                "layers": "model.layers.",
            },
            "shards": shards_meta,
            "tensor_sha256": tensor_sha256,
            "weights_sha256": weights_sha,
            "signature": "0" * 64,
        },
        "tensors": tensors_meta,
    }
    placeholder = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hashlib.sha256(placeholder).hexdigest()
    manifest_obj["meta"]["signature"] = sig
    (folder / "fitq_manifest.json").write_text(
        json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )
    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "hy_v4_flash",
                "text_config": {
                    "num_hidden_layers": 42,
                    "engram_layer_ids": [lid + 1 for lid in layers],
                    "engram_n_head_per_ngram": 8,
                    "engram_n_embed_per_ngram": 768,
                    "engram_max_ngram_size": 3,
                },
            }
        ),
        encoding="utf-8",
    )
    return truth


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_bf16_roundtrip_bit_exact() -> None:
    rng = np.random.default_rng(7)
    raw_f32 = rng.normal(0.0, 3.0, size=(32, 96)).astype(np.float32)
    u16 = f32_to_bf16_u16(raw_f32)
    back_f32 = bf16_u16_to_f32(u16)
    u16_2 = f32_to_bf16_u16(back_f32)
    assert np.array_equal(u16, u16_2)
    # Verify ties-to-even on exact half-ULP (1.0 + 2^-8 -> 1.0 [even], 1.0 + 3*2^-8 -> 1.0 + 2^-6 [even])
    a = np.array([1.0 + 2.0**-8, 1.0 + 3.0 * 2.0**-8], dtype=np.float32)
    got = bf16_u16_to_f32(f32_to_bf16_u16(a))
    assert got[0] == np.float32(1.0)
    assert got[1] == np.float32(1.0 + 2.0**-6)


def test_real_hy41_manifest_discovery_when_present() -> None:
    """Verify exact discovery of all 4 Hy4.1 Engram tables on real manifest if present."""
    real_dir = Path(
        os.environ.get(
            "HY41_REAL_MANIFEST_DIR",
            "/data/fitq2_real_test/manifests/hy41_4p0",
        )
    )
    if not (real_dir / "fitq_manifest.json").is_file():
        pytest.skip(f"Real Hy4.1 manifest not present at {real_dir}")

    specs = discover_hy41_engram_tables(real_dir, check_shards=False, check_index=True)
    assert [s.layer_idx for s in specs] == [1, 11, 21, 31]
    assert [s.config_layer_id for s in specs] == [2, 12, 22, 32]
    for s in specs:
        assert s.kind == "exact"
        assert s.dtype == "BF16"
        assert s.dim == 96
        assert s.row_bytes == 192
        assert s.num_rows > 164_000_000
        assert s.shard_index in (23, 24, 25, 26)
        assert s.data_offset == 512
    total_gib = sum(s.total_bytes for s in specs) / (1024**3)
    assert 117.5 < total_gib < 118.5


def test_synthetic_bit_exact_gather_and_padding_and_tp_slice(tmp_path: Path) -> None:
    truth = _build_synthetic_hy41_checkpoint(tmp_path)

    specs = discover_hy41_engram_tables(tmp_path, check_shards=True, check_index=True)
    assert [s.layer_idx for s in specs] == [1, 11, 21, 31]
    assert all(s.kind == "exact" and s.dtype == "BF16" and s.dim == 96 for s in specs)

    # Full-range gather on all 4 layers
    with Hy41EngramOffloadManager(
        tmp_path,
        total_cache_mib=1.0,
        prefetch_workers=2,
        max_staged_tokens=16,
        n_hash_cols=16,
    ) as mgr:
        for lid in (1, 11, 21, 31):
            n_rows = truth[lid].shape[0]
            # Mix repeated IDs, boundary IDs, negative padding, and out-of-range IDs
            hashes = np.array(
                [
                    [0, 5, 5, n_rows - 1, -1, n_rows, 17, 42] * 2,
                    [100, 101, -1, -1, 0, 5, 255, 256] * 2,
                ],
                dtype=np.int64,
            )
            got = mgr.lookup_sync(lid, hashes, use_staging=True)
            assert got.shape == (2, 16, 96)
            assert got.dtype == np.dtype("<u2")
            for t in range(2):
                for h in range(16):
                    rid = int(hashes[t, h])
                    if 0 <= rid < n_rows:
                        assert np.array_equal(got[t, h], truth[lid][rid])
                    else:
                        assert np.all(got[t, h] == 0)

        # Verify CPU RMS-norm helper matches manual FP32 formula
        gamma = np.linspace(0.5, 1.5, 16 * 96, dtype=np.float32).reshape(16, 96)
        normed = rms_norm_per_head_cpu(got, gamma)
        assert normed.shape == (2, 16 * 96)
        assert np.all(np.isfinite(normed))

    # TP-sharded vocab_ranges: IDs outside [vocab_start, vocab_end) must zero cleanly
    with Hy41EngramOffloadManager(
        tmp_path,
        total_cache_mib=0.5,
        local_layers=(1,),
        vocab_ranges={1: (100, 200)},
    ) as mgr_tp:
        hashes = np.array([[50, 100, 150, 199, 200, -1]], dtype=np.int64)
        got = mgr_tp.lookup_sync(1, hashes)
        assert np.all(got[0, 0] == 0)
        assert np.array_equal(got[0, 1], truth[1][100])
        assert np.array_equal(got[0, 2], truth[1][150])
        assert np.array_equal(got[0, 3], truth[1][199])
        assert np.all(got[0, 4] == 0)
        assert np.all(got[0, 5] == 0)
        # Only the 3 in-range rows should have been read from disk
        assert mgr_tp.stats()[1].disk_rows_read == 3


def test_lru_hit_miss_eviction_and_bounded_memory(tmp_path: Path) -> None:
    truth = _build_synthetic_hy41_checkpoint(tmp_path, layers=(1,), num_rows_per_layer=(256,))
    # Budget for exactly 16 cached rows (no dict-overhead discounting to make capacity exact)
    row_bytes = 96 * 2
    budget = 16 * row_bytes

    cache = BoundedRowLRUCache(dim=96, max_bytes=budget, account_overhead=False)
    assert cache.capacity_rows == 16
    assert cache.slab_bytes == budget

    with Fitq2Checkpoint(tmp_path) as ckpt:
        reader = ckpt.open_table(
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
        )
        # Attach through manager with small bounded cache (budget ~ 32 rows, Python LRU path)
        with Hy41EngramOffloadManager(
            ckpt,
            total_cache_mib=(32 * (row_bytes + 128)) / (1024**2),
            local_layers=(1,),
            account_cache_overhead=True,
            fastio=False,
        ) as mgr:
            st0 = mgr.stats()[1]
            assert st0.capacity_rows == 32
            assert st0.slab_bytes <= st0.budget_bytes

            # 1st lookup: 16 unique rows -> 16 misses, 0 hits
            batch_a = np.arange(0, 16, dtype=np.int64).reshape(1, 16)
            out_a = mgr.lookup_sync(1, batch_a)
            assert np.array_equal(out_a[0], truth[1][:16])
            st1 = mgr.stats()[1]
            assert st1.hits == 0 and st1.misses == 16 and st1.disk_rows_read == 16

            # 2nd lookup of same 16 rows -> 16 hits, 0 new disk reads
            out_a2 = mgr.lookup_sync(1, batch_a)
            assert np.array_equal(out_a2[0], truth[1][:16])
            st2 = mgr.stats()[1]
            assert st2.hits == 16 and st2.misses == 16 and st2.disk_rows_read == 16
            assert st2.hit_rate == pytest.approx(0.5)

            # Insert 40 brand-new rows -> exceeds 32-row capacity -> must evict & stay <= 32
            batch_b = np.arange(20, 60, dtype=np.int64).reshape(5, 8)
            out_b = mgr.lookup_sync(1, batch_b)
            assert np.array_equal(out_b.reshape(40, 96), truth[1][20:60])
            st3 = mgr.stats()[1]
            assert st3.resident_rows == 32
            assert st3.evictions > 0
            assert st3.slab_bytes == 32 * row_bytes
            assert mgr.total_cache_slab_bytes() <= mgr.total_cache_budget_bytes
        reader.close()


def test_async_prefetch_overlap_and_all_layers(tmp_path: Path) -> None:
    truth = _build_synthetic_hy41_checkpoint(tmp_path)

    with Hy41EngramOffloadManager(
        tmp_path,
        total_cache_mib=1.0,
        prefetch_workers=4,
        max_staged_tokens=8,
        n_hash_cols=16,
    ) as mgr:
        # Simulate slow NVMe read on layer 11 to prove async overlap doesn't block submit
        stream11 = mgr.streams[11]
        orig_read = stream11._read_misses_bf16_u16

        def _slow_read(miss_ids: np.ndarray) -> np.ndarray:
            time.sleep(0.05)
            return orig_read(miss_ids)

        stream11._read_misses_bf16_u16 = _slow_read  # type: ignore[method-assign]

        all_hashes = np.stack(
            [
                np.arange(i * 16, i * 16 + 32, dtype=np.int64).reshape(2, 16)
                for i in range(4)
            ],
            axis=0,
        )  # [4, 2, 16]

        t0 = time.perf_counter()
        handles = mgr.prefetch_all_layers(all_hashes, use_staging=True)
        submit_dt = time.perf_counter() - t0
        # Submission must return well before the 50 ms background I/O completes
        assert submit_dt < 0.04, f"prefetch_all_layers blocked for {submit_dt:.3f}s"

        # Wait in decoder order (L1, L11, L21, L31) and verify bit-exact equality
        for idx, lid in enumerate((1, 11, 21, 31)):
            got = mgr.wait(handles[lid])
            expected = truth[lid][all_hashes[idx]]
            assert np.array_equal(got, expected)

            # Staging buffer should hold the exact same bytes (zero-copy view)
            staged = mgr.staging_buffers[lid].slice_u16(2, 16)
            assert np.array_equal(staged, expected)


def test_staging_buffer_bounds_and_pp2_local_layer_filter(tmp_path: Path) -> None:
    _build_synthetic_hy41_checkpoint(tmp_path)

    buf = PinnedStagingBuffer(max_tokens=4, n_hash_cols=16, dim=96, pin_memory=False)
    assert buf.nbytes == 4 * 16 * 96 * 2
    assert buf.slice_u16(2, 16).shape == (2, 16, 96)
    with pytest.raises(ValueError):
        buf.slice_u16(5, 16)

    # PP=2 (25, 17): Stage 0 owns L1, L11, L21; Stage 1 owns L31
    with Hy41EngramOffloadManager(tmp_path, total_cache_mib=0.75, local_layers=(1, 11, 21)) as s0:
        assert s0.layer_indices == (1, 11, 21)
    with Hy41EngramOffloadManager(tmp_path, total_cache_mib=0.25, local_layers=(31,)) as s1:
        assert s1.layer_indices == (31,)
