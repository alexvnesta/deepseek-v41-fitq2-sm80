# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Pure-CPU pytest suite for ``serve/fitq2_loader.py`` and ``serve/dsv41_fitq2_moe.py``.

Verifies:
  1. Loading and integrity checks against ``ref/fitq2/vectors_v2/`` (``single``,
     ``sharded``, ``e2e_256x512``) cross-checked against ``ref/fitq2/reader2/fitq_read.py``.
  2. Exact TP=2 slicing of ``input_major`` ``[K/16, N/16, W]`` tensors (``col``,
     ``col_fused2`` / ``gate_up``, ``row`` / ``down``, plus ``plain8``), proving
     bit-identical weight recovery and exact block-128 A8 equivalence vs TP=1.
  3. Heterogeneous multi-code MoE expert packing (1..3+ codes/layer), ``expert_meta_i64``
     offsets & 16-byte alignment, raw FP32 ``s_row``, shared vs per-expert ``dn_sign_in``,
     unrotated empty signs, sparse ``expert_map``, multi-threaded determinism, and
     ``fitq2_prepack_tp2`` cache roundtrip.
  4. On-demand CPU ``int8row`` and ``packedrow`` Engram table lookups (including
     deduplication, negative-ID zeroing, and bounds checks).
  5. Hard-fail normative validation (``meta.required_features``, ``meta.a8_block_size``,
     ``meta.partial`` / ``meta.trim``, legacy FITQ 1.0 codes, TP incompatibility,
     corrupted signatures / tensor hashes).
  6. ``serve/dsv41_fitq2_moe.py`` AST + mocked vLLM/``_fitq2_C`` ABI dispatch tests
     (auto-detection coexistence, shared workspace reuse, exact 22-arg ``fitq2_moe_fused``
     and 12-arg ``fitq2_linear_a8`` calls).
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import math
import shutil
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "serve"
REF_FITQ2_DIR = REPO_ROOT / "ref" / "fitq2"
READER2_DIR = REF_FITQ2_DIR / "reader2"
VECTORS_V2_DIR = REF_FITQ2_DIR / "vectors_v2"

for _p in (str(SERVE_DIR), str(READER2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fitq2_loader as fl  # noqa: E402
import fitq_codec as ref_codec  # noqa: E402
import fitq_read as ref_read  # noqa: E402


# ---------------------------------------------------------------------------
# Reference math helpers (using reader2/fitq_codec.py oracle)
# ---------------------------------------------------------------------------

def _decode_input_major_packed(
    streams_i32: np.ndarray,
    s_row_f32: np.ndarray,
    sign_in_i32: np.ndarray,
    out_signs_i32: np.ndarray,
    *,
    code: str,
    n_rows: int,
    k_cols: int,
    rot_in: int,
    rot_out: int,
    unit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode an ``input_major`` ``[K/16, N/16, W]`` matrix via ``reader2/fitq_codec``."""
    ct = ref_codec.CODE_TYPES_V2[code]
    w_u32 = np.ascontiguousarray(streams_i32).view("<u4").reshape(k_cols // 16, n_rows // 16, ct.W)
    w_out_major = np.ascontiguousarray(w_u32.transpose(1, 0, 2)).reshape(-1, ct.W)
    q = ref_codec.tiles_to_matrix(ref_codec.decode_rings(w_out_major, 256, ct), n_rows, k_cols)
    rot = ref_codec.q_to_weight(q, ct, unit, s_row_f32.astype(np.float32))
    sig_in = (
        ref_codec.sign_bits(sign_in_i32.view("<u4"), k_cols)
        if rot_in > 1
        else None
    )
    sig_out = (
        ref_codec.sign_bits(out_signs_i32.view("<u4"), n_rows)
        if rot_out > 1
        else None
    )
    orig = ref_codec.unrotate(rot, sig_in, rot_in, sig_out, rot_out)
    return rot, orig


def _plain8_expert_matrix(streams_i32: np.ndarray, n: int, k: int) -> np.ndarray:
    """Read ``[n, k]`` uint8 back from a tiled plain8 expert with csrc_v2's byte formula."""
    rows, cols = np.indices((n, k))
    tile_w = np.minimum(64, k - 64 * (cols // 64))  # < 64 only in the last tile when k % 64 != 0
    off = (rows // 16) * 16 * k + (cols // 64) * 1024 + (rows % 16) * tile_w + cols % 64
    assert np.array_equal(np.sort(off, axis=None), np.arange(n * k))  # every byte used exactly once
    return np.ascontiguousarray(streams_i32).view(np.uint8)[off]


def _fwht_f32(x: np.ndarray, b: int) -> np.ndarray:
    """Sylvester Hadamard block transform in FP32 (matching FORMAT.md §4)."""
    if b == 1:
        return x.astype(np.float32, copy=True)
    m, n = x.shape
    y = x.astype(np.float32, copy=True).reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return (y.reshape(m, n) / np.float32(math.sqrt(b))).astype(np.float32)


def _quantize_a8_block(
    x: np.ndarray,
    sign_in_i32: np.ndarray,
    rot_in: int,
    a8_block_size: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FORMAT.md §4 normative block-128 dynamic INT8 activation quantization."""
    m, k = x.shape
    xr = x.astype(np.float32, copy=True)
    if rot_in > 1:
        sig = ref_codec.sign_bits(sign_in_i32.view("<u4"), k)
        xr *= np.where(sig, np.float32(-1.0), np.float32(1.0))[None, :]
        xr = _fwht_f32(xr, rot_in)
    b = k if a8_block_size is None else min(a8_block_size, k & -k)
    nb = k // b
    xb = xr.reshape(m, nb, b)
    amax = np.maximum(np.max(np.abs(xb), axis=-1), np.float32(1e-8))
    s_inv = np.float32(127.0) / amax
    q = np.clip(np.rint(xb * s_inv[:, :, None]), -127.0, 127.0).astype(np.int8)
    scale = amax / np.float32(127.0)
    return q, scale, q.astype(np.int32).sum(axis=-1)


def _forward_linear_a8_ref(
    x: np.ndarray,
    streams_i32: np.ndarray,
    s_row_f32: np.ndarray,
    sign_in_i32: np.ndarray,
    out_signs_i32: np.ndarray,
    *,
    code: str,
    n_rows: int,
    k_cols: int,
    rot_in: int,
    rot_out: int,
    a8_block_size: int | None,
    unit: float,
) -> np.ndarray:
    """Reference block-A8 linear forward using factored-centre integer accumulation."""
    ct = ref_codec.CODE_TYPES_V2[code]
    w_u32 = np.ascontiguousarray(streams_i32).view("<u4").reshape(k_cols // 16, n_rows // 16, ct.W)
    w_out_major = np.ascontiguousarray(w_u32.transpose(1, 0, 2)).reshape(-1, ct.W)
    q_w = ref_codec.tiles_to_matrix(ref_codec.decode_rings(w_out_major, 256, ct), n_rows, k_cols)

    a_q, a_scale, sum_a = _quantize_a8_block(x, sign_in_i32, rot_in, a8_block_size)
    m = x.shape[0]
    nb, b = a_q.shape[1], a_q.shape[2]
    qw_b = q_w.astype(np.int32).reshape(n_rows, nb, b)
    y_rot = np.zeros((m, n_rows), dtype=np.float32)
    centre_term = (a_scale * sum_a.astype(np.float32)).sum(axis=1) * np.float32(ct.centre)
    for blk in range(nb):
        # acc[m, n] = sum_{i in blk} a_q[m, blk, i] * qw_b[n, blk, i]
        acc = a_q[:, blk, :].astype(np.int32) @ qw_b[:, blk, :].T
        y_rot += a_scale[:, blk : blk + 1] * acc.astype(np.float32)
    y_rot = (y_rot - centre_term[:, None]) * np.float32(unit) * s_row_f32[None, :]
    if rot_out > 1:
        y = _fwht_f32(y_rot, rot_out)
        sig_out = ref_codec.sign_bits(out_signs_i32.view("<u4"), n_rows)
        y *= np.where(sig_out, np.float32(-1.0), np.float32(1.0))[None, :]
        return y
    return y_rot


# ---------------------------------------------------------------------------
# Spec-conformant synthetic FITQ 2.0 sharded checkpoint builder for MoE tests
# ---------------------------------------------------------------------------

def _write_fitq2_shard(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
    snapshot: str = "2.0",
) -> dict[str, Any]:
    """Write one 256B-aligned, 16 KiB-padded FITQ 2.0 safetensors shard."""
    # Place >=256B / aligned parts first, tiny parts last, matching FORMAT.md §1.1
    aligned_entries = []
    tiny_entries = []
    for name, dt, sh, raw in entries:
        if len(raw) >= 256 or name.endswith((".streams", ".q", ".s_row", ".scales")):
            aligned_entries.append((name, dt, sh, raw))
        else:
            tiny_entries.append((name, dt, sh, raw))

    ordered = aligned_entries + tiny_entries
    header: dict[str, Any] = {
        "__metadata__": {
            "format": "fitq",
            "version": snapshot,
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        }
    }
    chunks: list[bytes] = []
    pos = 0
    pad_idx = 0

    for name, dt, sh, raw in ordered:
        need_align = len(raw) >= 256 or name.endswith((".streams", ".q", ".s_row", ".scales"))
        if need_align and (pos % 256) != 0:
            pad_len = 256 - (pos % 256)
            header[f"__fitq_pad_{pad_idx}"] = {
                "dtype": "U8",
                "shape": [pad_len],
                "data_offsets": [pos, pos + pad_len],
            }
            chunks.append(b"\x00" * pad_len)
            pos += pad_len
            pad_idx += 1
        header[name] = {
            "dtype": dt,
            "shape": list(sh),
            "data_offsets": [pos, pos + len(raw)],
        }
        chunks.append(raw)
        pos += len(raw)

    # First compute minimal padded header length so 8 + hlen is 256B aligned,
    # then add __fitq_shard_pad so total file size is a multiple of 16 KiB.
    def _encode_hdr(h: dict[str, Any]) -> bytes:
        raw_h = json.dumps(h, sort_keys=True, separators=(",", ":")).encode("utf-8")
        rem = (8 + len(raw_h)) % 256
        if rem:
            raw_h += b" " * (256 - rem)
        return raw_h

    hdr_bytes = _encode_hdr(header)
    total = 8 + len(hdr_bytes) + pos
    if total % 16384 != 0:
        # Iteratively solve shard pad length (header grows slightly when adding __fitq_shard_pad)
        shard_pad = 16384 - (total % 16384)
        for _ in range(4):
            h2 = dict(header)
            h2["__fitq_shard_pad"] = {
                "dtype": "U8",
                "shape": [shard_pad],
                "data_offsets": [pos, pos + shard_pad],
            }
            hb2 = _encode_hdr(h2)
            tot2 = 8 + len(hb2) + pos + shard_pad
            if tot2 % 16384 == 0:
                header = h2
                hdr_bytes = hb2
                chunks.append(b"\x00" * shard_pad)
                pos += shard_pad
                break
            shard_pad += 16384 - (tot2 % 16384)
        else:
            raise AssertionError("failed to solve 16 KiB shard padding")

    data_offset = 8 + len(hdr_bytes)
    assert data_offset % 256 == 0
    blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    assert len(blob) % 16384 == 0
    path.write_bytes(blob)
    return {
        "file": path.name,
        "bytes": len(blob),
        "data_offset": data_offset,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def _sign_manifest_bytes(doc: dict[str, Any]) -> bytes:
    doc["meta"]["signature"] = "0" * 64
    raw = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    sig = hashlib.sha256(raw).hexdigest()
    doc["meta"]["signature"] = sig
    return json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _build_synthetic_moe_checkpoint(
    folder: Path,
    *,
    hidden: int = 256,
    inter_full: int = 256,
    expert_specs: list[tuple[int, str, str]],  # [(eid, gu_code, dn_code), ...]
    gu_rot_in: int = 128,
    gu_rot_out: int = 128,
    dn_rot_in: int = 128,
    dn_rot_out: int = 128,
    a8_block_size: int | None = 128,
    shared_dn_sign: bool = False,
    num_shards: int = 2,
    experts_sub: str = "ffn.experts",
    layers_prefix: str = "model.layers.",
    layer_idx: int = 3,
    seed: int = 20261226,
    include_plain8_linear: bool = True,
) -> Path:
    """Create a 100%-spec-conformant sharded FITQ 2.0 MoE checkpoint (verified by reader2)."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    shard_entries: list[list[tuple[str, str, list[int], bytes]]] = [[] for _ in range(num_shards)]
    tensors: dict[str, dict[str, Any]] = {}
    tensor_sha256: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    def _shard_name(si: int) -> str:
        if num_shards == 1:
            return "model.safetensors"
        return f"model-{si + 1:05d}-of-{num_shards:05d}.safetensors"

    def _add_tensor(name: str, shard_idx: int, rec: dict[str, Any], parts_data: dict[str, tuple[str, list[int], bytes]]) -> None:
        rec = dict(rec)
        rec["shard"] = shard_idx
        rec["parts"] = {}
        h = hashlib.sha256()
        for pn in sorted(parts_data):
            st_name, dt, sh, raw = parts_data[pn]
            rec["parts"][pn] = st_name
            shard_entries[shard_idx].append((st_name, dt, sh, raw))
            weight_map[st_name] = _shard_name(shard_idx)
            h.update(raw)
        tensors[name] = rec
        tensor_sha256[name] = h.hexdigest()

    def _rand_signs(n: int) -> bytes:
        nw = (n + 31) // 32
        w = rng.integers(0, 1 << 32, size=nw, dtype=np.uint64).astype("<u4")
        if n % 32:
            w[-1] &= np.uint32((1 << (n % 32)) - 1)
        return w.tobytes()

    def _rand_srow(n: int) -> bytes:
        s = rng.uniform(0.05, 0.45, size=n).astype("<f4")
        return s.tobytes()

    # Shared gate_up sign_in
    gu_si_name: str | None = None
    if gu_rot_in > 1:
        gu_si_name = f"L{layer_idx}.in.{experts_sub}.gate_up"
        _add_tensor(
            gu_si_name,
            0,
            {"kind": "signs", "layer": layer_idx, "role": "signs", "shape": [hidden], "n": hidden, "block": gu_rot_in},
            {"bits": (f"{gu_si_name}.signs", "U32", [(hidden + 31) // 32], _rand_signs(hidden))},
        )

    # Optional shared dn_sign_in
    shared_dn_si_name: str | None = None
    if dn_rot_in > 1 and shared_dn_sign:
        shared_dn_si_name = f"L{layer_idx}.in.{experts_sub}.down"
        _add_tensor(
            shared_dn_si_name,
            0,
            {"kind": "signs", "layer": layer_idx, "role": "signs", "shape": [inter_full], "n": inter_full, "block": dn_rot_in},
            {"bits": (f"{shared_dn_si_name}.signs", "U32", [(inter_full + 31) // 32], _rand_signs(inter_full))},
        )

    for idx, (eid, gu_code, dn_code) in enumerate(expert_specs):
        sh_gu = idx % num_shards
        sh_dn = (idx + 1) % num_shards
        gu_name = f"{layers_prefix}{layer_idx}.{experts_sub}.{eid}.gate_up"
        dn_name = f"{layers_prefix}{layer_idx}.{experts_sub}.{eid}.down"

        # gate_up: [2*I, D]
        gu_spec = fl.fitq2_code_spec(gu_code)
        gu_parts: dict[str, tuple[str, str, list[int], bytes]] = {
            "s_row": (f"{gu_name}.s_row", "F32", [2 * inter_full], _rand_srow(2 * inter_full)),
        }
        if gu_code == "plain8":
            q_u8 = rng.integers(0, 256, size=(2 * inter_full, hidden), dtype=np.uint8)
            gu_parts["u8"] = (f"{gu_name}.q", "U8", [2 * inter_full, hidden], q_u8.tobytes())
            gu_rec: dict[str, Any] = {
                "kind": "plain8", "layer": layer_idx, "role": "experts",
                "shape": [2 * inter_full, hidden], "rot_in": gu_rot_in, "rot_out": gu_rot_out,
                "sign_in": gu_si_name,
            }
        else:
            st = rng.integers(0, 1 << 32, size=(hidden // 16, (2 * inter_full) // 16, gu_spec.W), dtype=np.uint64).astype("<u4")
            gu_parts["streams"] = (f"{gu_name}.streams", "U32", [hidden // 16, (2 * inter_full) // 16, gu_spec.W], st.tobytes())
            gu_rec = {
                "kind": "packed", "layer": layer_idx, "role": "experts",
                "shape": [2 * inter_full, hidden], "code": gu_code, "effort": "1x",
                "rot_in": gu_rot_in, "rot_out": gu_rot_out, "sign_in": gu_si_name,
                "tile_order": "input_major", "unit": float(np.float32(gu_spec.default_unit)),
            }
        if gu_rot_out > 1:
            gu_parts["out_signs"] = (f"{gu_name}.out_signs", "U32", [(2 * inter_full + 31) // 32], _rand_signs(2 * inter_full))
        _add_tensor(gu_name, sh_gu, gu_rec, gu_parts)

        # down sign_in
        if dn_rot_in > 1:
            if shared_dn_sign:
                dn_si_name = shared_dn_si_name
            else:
                dn_si_name = f"L{layer_idx}.in.{experts_sub}.{eid}.down"
                _add_tensor(
                    dn_si_name,
                    sh_dn,
                    {"kind": "signs", "layer": layer_idx, "role": "signs", "shape": [inter_full], "n": inter_full, "block": dn_rot_in},
                    {"bits": (f"{dn_si_name}.signs", "U32", [(inter_full + 31) // 32], _rand_signs(inter_full))},
                )
        else:
            dn_si_name = None

        # down: [D, I]
        dn_spec = fl.fitq2_code_spec(dn_code)
        dn_parts: dict[str, tuple[str, str, list[int], bytes]] = {
            "s_row": (f"{dn_name}.s_row", "F32", [hidden], _rand_srow(hidden)),
        }
        if dn_code == "plain8":
            q_u8 = rng.integers(0, 256, size=(hidden, inter_full), dtype=np.uint8)
            dn_parts["u8"] = (f"{dn_name}.q", "U8", [hidden, inter_full], q_u8.tobytes())
            dn_rec: dict[str, Any] = {
                "kind": "plain8", "layer": layer_idx, "role": "experts",
                "shape": [hidden, inter_full], "rot_in": dn_rot_in, "rot_out": dn_rot_out,
                "sign_in": dn_si_name,
            }
        else:
            st = rng.integers(0, 1 << 32, size=(inter_full // 16, hidden // 16, dn_spec.W), dtype=np.uint64).astype("<u4")
            dn_parts["streams"] = (f"{dn_name}.streams", "U32", [inter_full // 16, hidden // 16, dn_spec.W], st.tobytes())
            dn_rec = {
                "kind": "packed", "layer": layer_idx, "role": "experts",
                "shape": [hidden, inter_full], "code": dn_code, "effort": "1x",
                "rot_in": dn_rot_in, "rot_out": dn_rot_out, "sign_in": dn_si_name,
                "tile_order": "input_major", "unit": float(np.float32(dn_spec.default_unit)),
            }
        if dn_rot_out > 1:
            dn_parts["out_signs"] = (f"{dn_name}.out_signs", "U32", [(hidden + 31) // 32], _rand_signs(hidden))
        _add_tensor(dn_name, sh_dn, dn_rec, dn_parts)

    if include_plain8_linear:
        p8_si = f"L{layer_idx}.in.self_attn.o_proj"
        _add_tensor(
            p8_si,
            0,
            {"kind": "signs", "layer": layer_idx, "role": "signs", "shape": [hidden], "n": hidden, "block": 128},
            {"bits": (f"{p8_si}.signs", "U32", [(hidden + 31) // 32], _rand_signs(hidden))},
        )
        p8_name = f"{layers_prefix}{layer_idx}.self_attn.o_proj.weight"
        q_u8 = rng.integers(0, 256, size=(hidden, hidden), dtype=np.uint8)
        _add_tensor(
            p8_name,
            num_shards - 1,
            {
                "kind": "plain8", "layer": layer_idx, "role": "attn",
                "shape": [hidden, hidden], "rot_in": 128, "rot_out": 128, "sign_in": p8_si,
            },
            {
                "u8": (f"{p8_name}.q", "U8", [hidden, hidden], q_u8.tobytes()),
                "s_row": (f"{p8_name}.s_row", "F32", [hidden], _rand_srow(hidden)),
                "out_signs": (f"{p8_name}.out_signs", "U32", [(hidden + 31) // 32], _rand_signs(hidden)),
            },
        )

    shards_meta = []
    for si in range(num_shards):
        shards_meta.append(_write_fitq2_shard(folder / _shard_name(si), shard_entries[si], snapshot="2.0"))

    idx_name = "model.safetensors.index.json"
    (folder / idx_name).write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )

    meta: dict[str, Any] = {
        "a8_block_size": a8_block_size,
        "model": {"config_sha256": "aa" * 32, "model_type": "deepseek_v41"},
        "names": {
            "embedding": "model.embed_tokens.weight",
            "experts": experts_sub,
            "head": "lm_head.weight",
            "layers": layers_prefix,
        },
        "partial": None,
        "shards": shards_meta,
        "signature": "0" * 64,
        "snapshot": "2.0",
        "tensor_sha256": tensor_sha256,
        "weights_sha256": fl.logical_weights_sha256_v2(tensor_sha256, tensors),
    }
    doc = {
        "format": "FITQ",
        "meta": meta,
        "tensors": tensors,
        "tile_order": "input_major",
        "version": 2,
    }
    (folder / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    return folder


# ---------------------------------------------------------------------------
# 1. Conformance against ref/fitq2/vectors_v2/ (single & sharded)
# ---------------------------------------------------------------------------

def test_code_id_and_words_frozen_abi():
    expected = [
        ("fq0p5", 0, 4), ("fq0p75", 1, 6), ("fq1", 2, 8), ("fq1p25", 3, 10),
        ("fq1p5", 4, 12), ("fq1p75", 5, 14), ("fq2", 6, 16), ("fq2p5", 7, 20),
        ("fq3", 8, 24), ("fq3p5", 9, 28), ("fq4", 10, 32), ("fq4p5", 11, 36),
        ("fq5", 12, 40), ("fq5p5", 13, 44), ("fq6", 14, 48), ("plain8", 15, 64),
    ]
    for name, cid, w in expected:
        assert fl.fitq2_code_id(name) == cid
        assert fl.fitq2_code_words(cid) == w
        spec = fl.fitq2_code_spec(name)
        assert spec.code_id == cid and spec.W == w
    for legacy in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
        with pytest.raises(fl.Fitq2FormatError, match="legacy FITQ 1.0"):
            fl.fitq2_code_id(legacy)
    with pytest.raises(fl.Fitq2FormatError):
        fl.fitq2_code_words(99)


def test_vectors_v2_single_and_sharded_invariance():
    single_dir = VECTORS_V2_DIR / "single"
    sharded_dir = VECTORS_V2_DIR / "sharded"
    assert fl.is_fitq2_checkpoint(single_dir)
    assert fl.is_fitq2_checkpoint(sharded_dir)
    assert fl.is_fitq2_checkpoint(VECTORS_V2_DIR / "e2e_256x512")
    assert not fl.is_fitq2_checkpoint(VECTORS_V2_DIR)

    expected_doc = json.loads((VECTORS_V2_DIR / "EXPECTED.json").read_text(encoding="utf-8"))
    with (
        fl.Fitq2Checkpoint(single_dir, verify_hashes="full") as ck_s,
        fl.Fitq2Checkpoint(sharded_dir, verify_hashes="full") as ck_sh,
    ):
        ref_s = ref_read.FitqFile(str(single_dir), verify_hashes=True)
        assert ck_s.weights_sha256 == ck_sh.weights_sha256 == ref_s.weights_sha256
        assert ck_s.weights_sha256 == expected_doc["files"]["single"]["weights_sha256"]
        assert ck_s.a8_block_size == 128
        assert ck_s.required_features == []
        assert len(ck_s.shards) == 1
        assert len(ck_sh.shards) == 4

        # Every packed & plain8 linear matches between single, sharded, and reader2 decode
        for name, rec in sorted(ck_s.tensors.items()):
            if rec["kind"] in ("packed", "plain8"):
                ls = ck_s.load_linear(name)
                lsh = ck_sh.load_linear(name)
                assert ls.code_id == lsh.code_id
                assert np.array_equal(ls.streams_i32, lsh.streams_i32)
                assert np.array_equal(ls.s_row_f32, lsh.s_row_f32)
                assert np.array_equal(ls.sign_in_i32, lsh.sign_in_i32)
                assert np.array_equal(ls.out_signs_i32, lsh.out_signs_i32)
                _, ref_rot, ref_orig = ref_s.decode(name)
                if rec["kind"] == "packed":
                    got_rot, got_orig = _decode_input_major_packed(
                        ls.streams_i32,
                        ls.s_row_f32,
                        ls.sign_in_i32,
                        ls.out_signs_i32,
                        code=ls.code,
                        n_rows=ls.shape_local[0],
                        k_cols=ls.shape_local[1],
                        rot_in=ls.rot_in,
                        rot_out=ls.rot_out,
                        unit=ls.unit,
                    )
                    assert np.array_equal(got_rot, ref_rot)
                    assert np.array_equal(got_orig, ref_orig)
                else:
                    assert ls.q_u8 is not None and lsh.q_u8 is not None
                    assert np.array_equal(ls.q_u8, lsh.q_u8)
                    tiled = fl.tile_plain8_input_major(ls.q_u8)
                    assert np.array_equal(
                        fl.untile_plain8_input_major(tiled, *ls.shape_local),
                        ls.q_u8,
                    )
                    got_rot = ls.s_row_f32[:, None] * (ls.q_u8.astype(np.float32) - np.float32(128.0))
                    assert np.array_equal(got_rot, ref_rot)
            elif rec["kind"] == "exact":
                arr_s = ck_s.load_exact(name)
                arr_sh = ck_sh.load_exact(name)
                ref_stored, _, _ = ref_s.decode(name)
                assert np.array_equal(arr_s, arr_sh)
                assert np.array_equal(arr_s, ref_stored)
            elif rec["kind"] == "signs":
                s_s = ck_s.load_signs(name)
                s_sh = ck_sh.load_signs(name)
                assert np.array_equal(s_s, s_sh)


# ---------------------------------------------------------------------------
# 2. TP=2 slicing equivalence vs TP=1 on e2e_256x512 (all 15 fq codes!)
# ---------------------------------------------------------------------------

def test_tp2_col_and_row_slicing_all_15_codes_e2e_256x512():
    e2e_dir = VECTORS_V2_DIR / "e2e_256x512"
    ref_npz = np.load(e2e_dir / "e2e_reference.npz")
    X = ref_npz["X"].astype(np.float32)  # [4, 512]

    ref_file = ref_read.FitqFile(str(e2e_dir), verify_hashes=True)
    with fl.Fitq2Checkpoint(e2e_dir, verify_hashes="full") as ckpt:
        for code in fl.FITQ2_TRELLIS_CODES:
            tname = f"model.language_model.layers.0.proj_{code}.weight"
            _, ref_rot, ref_orig = ref_file.decode(tname)
            ref_y_a8 = ref_npz[f"y_a8__{code}"].astype(np.float32)

            # ---- Column-parallel TP=2: [256, 512] -> two [128, 512] shards ----
            c0 = ckpt.load_linear(tname, tp_rank=0, tp_size=2, sharding="col")
            c1 = ckpt.load_linear(tname, tp_rank=1, tp_size=2, sharding="col")
            assert c0.shape_local == (128, 512) and c1.shape_local == (128, 512)
            assert c0.streams_i32.shape == (512 // 16, 128 // 16, fl.fitq2_code_words(c0.code_id))
            rot0, orig0 = _decode_input_major_packed(
                c0.streams_i32, c0.s_row_f32, c0.sign_in_i32, c0.out_signs_i32,
                code=code, n_rows=128, k_cols=512, rot_in=128, rot_out=128, unit=c0.unit,
            )
            rot1, orig1 = _decode_input_major_packed(
                c1.streams_i32, c1.s_row_f32, c1.sign_in_i32, c1.out_signs_i32,
                code=code, n_rows=128, k_cols=512, rot_in=128, rot_out=128, unit=c1.unit,
            )
            assert np.array_equal(np.concatenate([rot0, rot1], axis=0), ref_rot)
            assert np.array_equal(np.concatenate([orig0, orig1], axis=0), ref_orig)

            yc0 = _forward_linear_a8_ref(
                X, c0.streams_i32, c0.s_row_f32, c0.sign_in_i32, c0.out_signs_i32,
                code=code, n_rows=128, k_cols=512, rot_in=128, rot_out=128, a8_block_size=128, unit=c0.unit,
            )
            yc1 = _forward_linear_a8_ref(
                X, c1.streams_i32, c1.s_row_f32, c1.sign_in_i32, c1.out_signs_i32,
                code=code, n_rows=128, k_cols=512, rot_in=128, rot_out=128, a8_block_size=128, unit=c1.unit,
            )
            np.testing.assert_allclose(np.concatenate([yc0, yc1], axis=1), ref_y_a8, rtol=1e-4, atol=1e-4)

            # ---- Row-parallel TP=2: [256, 512] -> two [256, 256] shards ----
            r0 = ckpt.load_linear(tname, tp_rank=0, tp_size=2, sharding="row")
            r1 = ckpt.load_linear(tname, tp_rank=1, tp_size=2, sharding="row")
            assert r0.shape_local == (256, 256) and r1.shape_local == (256, 256)
            assert r0.streams_i32.shape == (256 // 16, 256 // 16, fl.fitq2_code_words(r0.code_id))
            r_rot0, r_orig0 = _decode_input_major_packed(
                r0.streams_i32, r0.s_row_f32, r0.sign_in_i32, r0.out_signs_i32,
                code=code, n_rows=256, k_cols=256, rot_in=128, rot_out=128, unit=r0.unit,
            )
            r_rot1, r_orig1 = _decode_input_major_packed(
                r1.streams_i32, r1.s_row_f32, r1.sign_in_i32, r1.out_signs_i32,
                code=code, n_rows=256, k_cols=256, rot_in=128, rot_out=128, unit=r1.unit,
            )
            assert np.array_equal(np.concatenate([r_rot0, r_rot1], axis=1), ref_rot)
            assert np.array_equal(np.concatenate([r_orig0, r_orig1], axis=1), ref_orig)

            # Partial sums across TP=2 all-reduce to exact TP=1 block-128 A8 output!
            yr0 = _forward_linear_a8_ref(
                X[:, :256], r0.streams_i32, r0.s_row_f32, r0.sign_in_i32, r0.out_signs_i32,
                code=code, n_rows=256, k_cols=256, rot_in=128, rot_out=128, a8_block_size=128, unit=r0.unit,
            )
            yr1 = _forward_linear_a8_ref(
                X[:, 256:], r1.streams_i32, r1.s_row_f32, r1.sign_in_i32, r1.out_signs_i32,
                code=code, n_rows=256, k_cols=256, rot_in=128, rot_out=128, a8_block_size=128, unit=r1.unit,
            )
            np.testing.assert_allclose(yr0 + yr1, ref_y_a8, rtol=1e-4, atol=1e-4)

            # ---- col_fused2 with N=256, rot_out=128 -> I_loc=64 < rot_out=128 MUST fail ----
            with pytest.raises(fl.Fitq2TPCompatibilityError, match="rot_out"):
                ckpt.load_linear(tname, tp_rank=0, tp_size=2, sharding="col_fused2")


# ---------------------------------------------------------------------------
# 3. Heterogeneous multi-code MoE packing, TP=2 equivalence & prepack cache
# ---------------------------------------------------------------------------

def test_heterogeneous_moe_tp2_packing_offsets_and_prepack(tmp_path: Path):
    # Mix 5 codes including odd-word fq0p75 (W=6), fq2, fq3, fq4, fq5, fq6 and mixed gu!=dn!
    expert_specs = [
        (0, "fq4", "fq4"),
        (1, "fq3", "fq3"),
        (2, "fq2", "fq2p5"),
        (3, "fq0p75", "fq5"),
        (5, "fq6", "fq1p5"),  # sparse gap at expert_id=4 to verify expert_map!
    ]
    ckpt_dir = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_hetero",
        hidden=256,
        inter_full=256,
        expert_specs=expert_specs,
        gu_rot_in=128,
        gu_rot_out=128,
        dn_rot_in=128,
        dn_rot_out=128,
        a8_block_size=128,
        num_shards=2,
        layer_idx=3,
    )

    # First confirm independent reader2 validates our synthetic checkpoint 100%!
    ref_file = ref_read.FitqFile(str(ckpt_dir), verify_hashes=True)

    with fl.Fitq2Checkpoint(ckpt_dir, verify_hashes="full") as ckpt:
        assert ckpt.list_moe_layers() == [3]
        p_tp1 = ckpt.pack_moe_layer(3, tp_rank=0, tp_size=1, num_global_experts=8, threads=1)
        p_r0 = ckpt.pack_moe_layer(3, tp_rank=0, tp_size=2, num_global_experts=8, threads=4)
        p_r1 = ckpt.pack_moe_layer(3, tp_rank=1, tp_size=2, num_global_experts=8, threads=4)
        p_r0_1t = ckpt.pack_moe_layer(3, tp_rank=0, tp_size=2, num_global_experts=8, threads=1)

        # Multi-threaded == single-threaded bit-for-bit
        assert np.array_equal(p_r0.gu_streams_i32, p_r0_1t.gu_streams_i32)
        assert np.array_equal(p_r0.dn_streams_i32, p_r0_1t.dn_streams_i32)
        assert np.array_equal(p_r0.gu_srow_f32, p_r0_1t.gu_srow_f32)
        assert np.array_equal(p_r0.dn_srow_f32, p_r0_1t.dn_srow_f32)
        assert np.array_equal(p_r0.expert_meta_i64, p_r0_1t.expert_meta_i64)

        # Verify expert_map sparse layout
        assert p_r0.num_local_experts == 5
        assert p_r0.num_global_experts == 8
        assert p_r0.expert_map_i32.tolist() == [0, 1, 2, 3, -1, 4, -1, -1]
        assert p_r0.expert_meta_i64.shape == (5, 6)
        assert p_r0.expert_meta_i64.dtype == np.int64
        assert p_r0.dn_sign_in_i32.shape == (5, 128 // 32)
        assert p_r0.gu_sign_in_i32.shape == (256 // 32,)
        assert p_r0.gu_out_signs_i32.shape == (5, 256 // 32)
        assert p_r0.dn_out_signs_i32.shape == (5, 256 // 32)

        # Verify every expert's metadata offsets, raw FP32 s_row, and TP=2 == TP=1 decode + A8 SwiGLU!
        rng = np.random.default_rng(77)
        x = rng.standard_normal((3, 256)).astype(np.float32) * 0.5
        D, I_full, I_loc = 256, 256, 128

        for local_idx, (eid, gu_code, dn_code) in enumerate(expert_specs):
            gu_name = f"model.layers.3.ffn.experts.{eid}.gate_up"
            dn_name = f"model.layers.3.ffn.experts.{eid}.down"
            m0 = p_r0.expert_meta_i64[local_idx]
            m1 = p_r1.expert_meta_i64[local_idx]
            gu_cid, dn_cid = fl.fitq2_code_id(gu_code), fl.fitq2_code_id(dn_code)
            gu_W, dn_W = fl.fitq2_code_words(gu_cid), fl.fitq2_code_words(dn_cid)
            assert int(m0[0]) == gu_cid and int(m0[1]) == dn_cid
            assert int(m0[2]) % 4 == 0 and int(m0[3]) % 4 == 0  # 16-byte aligned!
            assert int(m0[4]) == local_idx * (2 * I_loc)
            assert int(m0[5]) == local_idx * D

            # Verify RAW manifest FP32 s_row (NOT pre-multiplied by unit!)
            raw_gu_sr = ckpt.read_part_array(gu_name, "s_row", "<f4")
            raw_dn_sr = ckpt.read_part_array(dn_name, "s_row", "<f4")
            gu_sr0 = p_r0.gu_srow_f32[m0[4] : m0[4] + 2 * I_loc]
            gu_sr1 = p_r1.gu_srow_f32[m1[4] : m1[4] + 2 * I_loc]
            dn_sr0 = p_r0.dn_srow_f32[m0[5] : m0[5] + D]
            assert np.array_equal(gu_sr0, np.concatenate([raw_gu_sr[:I_loc], raw_gu_sr[I_full : I_full + I_loc]]))
            assert np.array_equal(gu_sr1, np.concatenate([raw_gu_sr[I_loc:I_full], raw_gu_sr[I_full + I_loc :]]))
            assert np.array_equal(dn_sr0, raw_dn_sr)

            # Decode gate_up rank 0 & rank 1 via reader2/fitq_codec and match TP=1 full decode!
            gu_words = (D // 16) * ((2 * I_loc) // 16) * gu_W
            dn_words = (I_loc // 16) * (D // 16) * dn_W
            gu_st0 = p_r0.gu_streams_i32[m0[2] : m0[2] + gu_words]
            gu_st1 = p_r1.gu_streams_i32[m1[2] : m1[2] + gu_words]
            dn_st0 = p_r0.dn_streams_i32[m0[3] : m0[3] + dn_words]
            dn_st1 = p_r1.dn_streams_i32[m1[3] : m1[3] + dn_words]

            _, gu_orig_ref = ref_file.decode(gu_name)[1:]
            _, dn_orig_ref = ref_file.decode(dn_name)[1:]

            _, gu_orig0 = _decode_input_major_packed(
                gu_st0, gu_sr0, p_r0.gu_sign_in_i32, p_r0.gu_out_signs_i32[local_idx],
                code=gu_code, n_rows=2 * I_loc, k_cols=D, rot_in=128, rot_out=128, unit=float(p_r0.gu_units_f32[local_idx]),
            )
            _, gu_orig1 = _decode_input_major_packed(
                gu_st1, gu_sr1, p_r1.gu_sign_in_i32, p_r1.gu_out_signs_i32[local_idx],
                code=gu_code, n_rows=2 * I_loc, k_cols=D, rot_in=128, rot_out=128, unit=float(p_r1.gu_units_f32[local_idx]),
            )
            gu_reconstructed = np.concatenate(
                [gu_orig0[:I_loc], gu_orig1[:I_loc], gu_orig0[I_loc:], gu_orig1[I_loc:]], axis=0
            )
            assert np.array_equal(gu_reconstructed, gu_orig_ref)

            _, dn_orig0 = _decode_input_major_packed(
                dn_st0, dn_sr0, p_r0.dn_sign_in_i32[local_idx], p_r0.dn_out_signs_i32[local_idx],
                code=dn_code, n_rows=D, k_cols=I_loc, rot_in=128, rot_out=128, unit=float(p_r0.dn_units_f32[local_idx]),
            )
            _, dn_orig1 = _decode_input_major_packed(
                dn_st1, p_r1.dn_srow_f32[m1[5] : m1[5] + D], p_r1.dn_sign_in_i32[local_idx], p_r1.dn_out_signs_i32[local_idx],
                code=dn_code, n_rows=D, k_cols=I_loc, rot_in=128, rot_out=128, unit=float(p_r1.dn_units_f32[local_idx]),
            )
            assert np.array_equal(np.concatenate([dn_orig0, dn_orig1], axis=1), dn_orig_ref)

            # End-to-end Block-128 A8 clamped SwiGLU MoE expert forward: TP=2 all-reduce == TP=1!
            def _clamped_swiglu(gu_out: np.ndarray, limit: float = 10.0) -> np.ndarray:
                half = gu_out.shape[1] // 2
                gg = np.minimum(gu_out[:, :half], np.float32(limit))
                uu = np.clip(gu_out[:, half:], np.float32(-limit), np.float32(limit))
                sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-gg))
                return (gg * sig) * uu

            m_tp1 = p_tp1.expert_meta_i64[local_idx]
            gu_y_tp1 = _forward_linear_a8_ref(
                x,
                p_tp1.gu_streams_i32[m_tp1[2] : m_tp1[2] + (D // 16) * ((2 * I_full) // 16) * gu_W],
                p_tp1.gu_srow_f32[m_tp1[4] : m_tp1[4] + 2 * I_full],
                p_tp1.gu_sign_in_i32, p_tp1.gu_out_signs_i32[local_idx],
                code=gu_code, n_rows=2 * I_full, k_cols=D, rot_in=128, rot_out=128,
                a8_block_size=128, unit=float(p_tp1.gu_units_f32[local_idx]),
            )
            h_tp1 = _clamped_swiglu(gu_y_tp1)
            y_tp1 = _forward_linear_a8_ref(
                h_tp1,
                p_tp1.dn_streams_i32[m_tp1[3] : m_tp1[3] + (I_full // 16) * (D // 16) * dn_W],
                p_tp1.dn_srow_f32[m_tp1[5] : m_tp1[5] + D],
                p_tp1.dn_sign_in_i32[local_idx], p_tp1.dn_out_signs_i32[local_idx],
                code=dn_code, n_rows=D, k_cols=I_full, rot_in=128, rot_out=128,
                a8_block_size=128, unit=float(p_tp1.dn_units_f32[local_idx]),
            )

            h_r0 = _clamped_swiglu(
                _forward_linear_a8_ref(
                    x, gu_st0, gu_sr0, p_r0.gu_sign_in_i32, p_r0.gu_out_signs_i32[local_idx],
                    code=gu_code, n_rows=2 * I_loc, k_cols=D, rot_in=128, rot_out=128,
                    a8_block_size=128, unit=float(p_r0.gu_units_f32[local_idx]),
                )
            )
            h_r1 = _clamped_swiglu(
                _forward_linear_a8_ref(
                    x, gu_st1, gu_sr1, p_r1.gu_sign_in_i32, p_r1.gu_out_signs_i32[local_idx],
                    code=gu_code, n_rows=2 * I_loc, k_cols=D, rot_in=128, rot_out=128,
                    a8_block_size=128, unit=float(p_r1.gu_units_f32[local_idx]),
                )
            )
            y_r0 = _forward_linear_a8_ref(
                h_r0, dn_st0, dn_sr0, p_r0.dn_sign_in_i32[local_idx], p_r0.dn_out_signs_i32[local_idx],
                code=dn_code, n_rows=D, k_cols=I_loc, rot_in=128, rot_out=128,
                a8_block_size=128, unit=float(p_r0.dn_units_f32[local_idx]),
            )
            y_r1 = _forward_linear_a8_ref(
                h_r1, dn_st1, p_r1.dn_srow_f32[m1[5] : m1[5] + D], p_r1.dn_sign_in_i32[local_idx], p_r1.dn_out_signs_i32[local_idx],
                code=dn_code, n_rows=D, k_cols=I_loc, rot_in=128, rot_out=128,
                a8_block_size=128, unit=float(p_r1.dn_units_f32[local_idx]),
            )
            # FP32 FWHT sum of two halves vs combined matches within ~1-2 FP32 ULP
            # over dynamic range ~±35 (~2e-5 abs)
            np.testing.assert_allclose(y_r0 + y_r1, y_tp1, rtol=1e-4, atol=1e-4)

        # Verify plain8 non-MoE TP=2 (row & col) slicing too!
        p8_name = "model.layers.3.self_attn.o_proj.weight"
        _, p8_rot_ref, _ = ref_file.decode(p8_name)
        p8_r0 = ckpt.load_linear(p8_name, tp_rank=0, tp_size=2, sharding="row")
        p8_r1 = ckpt.load_linear(p8_name, tp_rank=1, tp_size=2, sharding="row")
        assert p8_r0.code_id == 15 and p8_r0.q_u8 is not None and p8_r1.q_u8 is not None
        assert p8_r0.q_u8.shape == (256, 128) and p8_r0.q_u8.dtype == np.uint8
        q_rec = np.concatenate([p8_r0.q_u8, p8_r1.q_u8], axis=1)
        got_p8_rot = p8_r0.s_row_f32[:, None] * (q_rec.astype(np.float32) - np.float32(128.0))
        assert np.array_equal(got_p8_rot, p8_rot_ref)

    # Verify fitq2_prepack_tp2 cache roundtrip & invalidation!
    cache_dir = tmp_path / "prepack_cache"
    summary = fl.fitq2_prepack_tp2(ckpt_dir, cache_dir, tp_size=2, num_global_experts=8, threads=2)
    assert len(summary["files"]) == 2
    with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:
        cached_r0 = ckpt.pack_moe_layer(
            3, tp_rank=0, tp_size=2, num_global_experts=8, prepack_cache_dir=cache_dir
        )
        assert np.array_equal(cached_r0.gu_streams_i32, p_r0.gu_streams_i32)
        assert np.array_equal(cached_r0.dn_streams_i32, p_r0.dn_streams_i32)
        assert np.array_equal(cached_r0.gu_srow_f32, p_r0.gu_srow_f32)
        assert np.array_equal(cached_r0.dn_srow_f32, p_r0.dn_srow_f32)
        assert np.array_equal(cached_r0.expert_meta_i64, p_r0.expert_meta_i64)
        assert np.array_equal(cached_r0.expert_map_i32, p_r0.expert_map_i32)
        # Wrong weights_sha256 must miss cleanly
        assert fl.load_prepacked_moe_layer(cache_dir, "0" * 64, 3, 0, 2) is None


def test_shared_dn_sign_and_unrotated_moe_experts(tmp_path: Path):
    # Case 1: shared dn_sign_in across multiple experts -> 1D [I_loc/32]
    d_shared = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_shared_dn_sign",
        hidden=256,
        inter_full=256,
        expert_specs=[(0, "fq3", "fq3"), (1, "fq4", "fq2")],
        shared_dn_sign=True,
        num_shards=1,
        include_plain8_linear=False,
    )
    with fl.Fitq2Checkpoint(d_shared) as ckpt:
        p = ckpt.pack_moe_layer(3, tp_rank=1, tp_size=2)
        assert p.dn_sign_in_i32.shape == (128 // 32,)

    # Case 2: unrotated experts (rot_in=1, rot_out=1) -> empty int32 sign tensors
    d_unrot = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_unrot",
        hidden=64,
        inter_full=64,
        expert_specs=[(0, "fq3", "fq3"), (1, "plain8", "plain8")],
        gu_rot_in=1,
        gu_rot_out=1,
        dn_rot_in=1,
        dn_rot_out=1,
        a8_block_size=None,
        num_shards=1,
        include_plain8_linear=False,
    )
    with fl.Fitq2Checkpoint(d_unrot) as ckpt:
        assert ckpt.a8_block_size is None
        p = ckpt.pack_moe_layer(3, tp_rank=0, tp_size=2)
        assert p.a8_block_size == 0
        assert p.gu_sign_in_i32.shape == (0,)
        assert p.dn_sign_in_i32.shape == (0,)
        assert p.gu_out_signs_i32.shape == (0,)
        assert p.dn_out_signs_i32.shape == (0,)
        assert p.expert_meta_i64[1, 0] == 15 and p.expert_meta_i64[1, 1] == 15


@pytest.mark.parametrize("n, k", [(16, 16), (16, 64), (48, 80), (64, 208), (256, 384)])
def test_tile_plain8_expert_matches_kernel_byte_formula(n: int, k: int):
    q = np.random.default_rng(1000 * n + k).integers(0, 256, size=(n, k), dtype=np.uint8)
    streams = fl.tile_plain8_expert(q)
    assert streams.dtype == np.int32 and streams.shape == (n * k // 4,)
    assert np.array_equal(_plain8_expert_matrix(streams, n, k), q)
    if k % 64 == 0:
        tiles = q.reshape(n // 16, 16, k // 64, 64).transpose(0, 2, 1, 3)  # [N/16][K/64][16][64]
        assert np.array_equal(streams.view(np.uint8), tiles.reshape(-1))
    with pytest.raises(ValueError, match="multiples of 16"):
        fl.tile_plain8_expert(q[:, :8])


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("D, I_full, rot", [(256, 256, 128), (80, 96, 1)])
def test_plain8_experts_are_tiled_after_tp_slicing(tmp_path: Path, D: int, I_full: int, rot: int, tp_size: int):
    """The tiles cover the TP-local matrix; D=80 and I_loc=96/48 also exercise the partial last tile."""
    ckpt_dir = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_plain8",
        hidden=D,
        inter_full=I_full,
        expert_specs=[(0, "plain8", "plain8"), (1, "fq3", "plain8"), (2, "plain8", "fq3")],
        gu_rot_in=rot,
        gu_rot_out=rot,
        dn_rot_in=rot,
        dn_rot_out=rot,
        a8_block_size=128 if rot > 1 else None,
        include_plain8_linear=False,
    )
    I_loc = I_full // tp_size
    with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:

        def _raw(eid: int, part: str, n: int, k: int) -> np.ndarray:
            name = f"model.layers.3.ffn.experts.{eid}.{part}"
            return ckpt.read_part_array(name, "u8", np.uint8).reshape(n, k)

        for rank in range(tp_size):
            p = ckpt.pack_moe_layer(3, tp_rank=rank, tp_size=tp_size)
            loc = slice(rank * I_loc, (rank + 1) * I_loc)
            for e in (0, 2):
                gate, up = np.split(_raw(e, "gate_up", 2 * I_full, D), 2)
                off = int(p.expert_meta_i64[e, 2])
                got = _plain8_expert_matrix(p.gu_streams_i32[off : off + 2 * I_loc * D // 4], 2 * I_loc, D)
                assert np.array_equal(got, np.concatenate([gate[loc], up[loc]]))
            for e in (0, 1):
                off = int(p.expert_meta_i64[e, 3])
                got = _plain8_expert_matrix(p.dn_streams_i32[off : off + D * I_loc // 4], D, I_loc)
                assert np.array_equal(got, _raw(e, "down", D, I_full)[:, loc])


def test_unfused_plain8_experts_are_tiled(tmp_path: Path):
    # With hidden == inter, three plain8 `down` tensors that share one sign_in can stand in for
    # an unfused expert's w1 [I, D], w3 [I, D] and w2 [D, I].
    ckpt_dir = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_plain8_unfused",
        hidden=256,
        inter_full=256,
        expert_specs=[(e, "fq3", "plain8") for e in range(3)],
        shared_dn_sign=True,
        include_plain8_linear=False,
    )
    names = tuple(f"model.layers.3.ffn.experts.{e}.down" for e in range(3))
    with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:
        w1, w3, w2 = (ckpt.read_part_array(nm, "u8", np.uint8).reshape(256, 256) for nm in names)
        for rank in range(2):
            loc = slice(128 * rank, 128 * (rank + 1))
            p = ckpt._pack_expert_pairs(layer_idx=3, pairs={0: names}, label="unfused", tp_rank=rank, tp_size=2)
            got_gu = _plain8_expert_matrix(p.gu_streams_i32, 256, 256)
            assert np.array_equal(got_gu, np.concatenate([w1[loc], w3[loc]]))
            assert np.array_equal(_plain8_expert_matrix(p.dn_streams_i32, 256, 128), w2[:, loc])


def test_prepack_cache_of_older_layout_is_never_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A layout-1 cache (row-major plain8 experts) has identical sizes, so only the version can reject it."""
    ckpt_dir = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_plain8_cache",
        expert_specs=[(0, "plain8", "plain8"), (1, "fq3", "fq3")],
        include_plain8_linear=False,
    )
    cache = tmp_path / "prepack_cache"
    with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:
        fresh = ckpt.pack_moe_layer(3, tp_rank=0, tp_size=2)
        q_gu = _plain8_expert_matrix(fresh.gu_streams_i32[: 256 * 256 // 4], 256, 256)
        row_major = fresh.gu_streams_i32.copy()
        row_major[: 256 * 256 // 4] = q_gu.reshape(-1).view(np.int32)
        assert not np.array_equal(row_major, fresh.gu_streams_i32)
        with monkeypatch.context() as mp:
            mp.setattr(fl, "_PREPACK_LAYOUT", 1)
            mp.setattr(fl, "_PREPACK_FORMAT", "fitq2-prepack/1")
            old_bin = fl.save_prepacked_moe_layer(cache, dataclasses.replace(fresh, gu_streams_i32=row_major))
        key = (cache, fresh.weights_sha256, 3, 0, 2)
        assert fl.load_prepacked_moe_layer(*key) is None

        # The .json format key rejects old files on its own, even if they sit at the current path.
        new_bin, new_meta = fl._prepack_paths(*key)
        new_bin.parent.mkdir(parents=True)
        shutil.copyfile(old_bin, new_bin)
        shutil.copyfile(old_bin.with_suffix(".json"), new_meta)
        assert fl.load_prepacked_moe_layer(*key) is None

        got = ckpt.pack_moe_layer(3, tp_rank=0, tp_size=2, prepack_cache_dir=cache)
        assert np.array_equal(got.gu_streams_i32, fresh.gu_streams_i32)
        cached = fl.load_prepacked_moe_layer(*key)
        assert cached is not None and np.array_equal(cached.gu_streams_i32, fresh.gu_streams_i32)


# ---------------------------------------------------------------------------
# 4. CPU-side int8row & packedrow Engram table lookup
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["single", "sharded"])
def test_engram_int8row_and_packedrow_cpu_lookup(variant: str):
    folder = VECTORS_V2_DIR / variant
    ref_file = ref_read.FitqFile(str(folder), verify_hashes=True)
    with fl.Fitq2Checkpoint(folder, verify_hashes="lazy") as ckpt:
        table_names = [
            n for n, rec in sorted(ckpt.tensors.items()) if rec["kind"] in ("int8row", "packedrow")
        ]
        assert len(table_names) == 7  # 1 int8row + 6 packedrow (fq0p5..fq5p5)

        for tname in table_names:
            _, ref_vals, _ = ref_file.decode(tname)  # [R, d] fp32
            R, d = ref_vals.shape
            query_ids = [R - 1, 0, -1, 2, 0, -5, 1]
            with ckpt.open_table(tname) as reader:
                got = reader.lookup_rows(query_ids, out_dtype=np.float32)
                assert got.shape == (len(query_ids), d)
                for idx, rid in enumerate(query_ids):
                    if rid < 0:
                        assert np.all(got[idx] == 0.0)
                    else:
                        assert np.array_equal(got[idx], ref_vals[rid])

                # Negative ID refused when allow_negative_zero=False
                with pytest.raises(IndexError):
                    reader.lookup_rows([-1], allow_negative_zero=False)
                # Out-of-bounds ID refused
                with pytest.raises(IndexError):
                    reader.lookup_rows([R])

            # One-shot helper matches full decode
            full = ckpt.lookup_table_rows(tname, list(range(R)))
            assert np.array_equal(full, ref_vals)


# ---------------------------------------------------------------------------
# 5. Hard-fail normative validation & TP incompatibility tests
# ---------------------------------------------------------------------------

def _clone_single_with_manifest_mutation(tmp_path: Path, name: str, mutate) -> Path:
    dst = tmp_path / name
    shutil.copytree(VECTORS_V2_DIR / "single", dst)
    man_path = dst / "fitq_manifest.json"
    doc = json.loads(man_path.read_text(encoding="utf-8"))
    mutate(doc)
    doc["meta"]["weights_sha256"] = fl.logical_weights_sha256_v2(
        doc["meta"]["tensor_sha256"], doc["tensors"]
    )
    man_path.write_bytes(_sign_manifest_bytes(doc))
    return dst


def test_required_features_hard_fail(tmp_path: Path):
    bad = _clone_single_with_manifest_mutation(
        tmp_path,
        "req_feat",
        lambda d: d["meta"].__setitem__("required_features", ["sparse_v3_codec"]),
    )
    with pytest.raises(fl.Fitq2FormatError, match="required_features"):
        fl.Fitq2Checkpoint(bad)


@pytest.mark.parametrize("bad_a8", [0, 8, 96, -128, "128", True])
def test_a8_block_size_validation(tmp_path: Path, bad_a8: Any):
    bad = _clone_single_with_manifest_mutation(
        tmp_path,
        f"a8_{bad_a8}",
        lambda d: d["meta"].__setitem__("a8_block_size", bad_a8),
    )
    with pytest.raises(fl.Fitq2FormatError, match="a8_block_size"):
        fl.Fitq2Checkpoint(bad)


def test_a8_block_size_default_128_when_omitted(tmp_path: Path):
    omitted = _clone_single_with_manifest_mutation(
        tmp_path,
        "a8_omitted",
        lambda d: d["meta"].pop("a8_block_size", None),
    )
    with fl.Fitq2Checkpoint(omitted) as ckpt:
        assert ckpt.a8_block_size == 128


def test_partial_and_trim_refused_by_default(tmp_path: Path):
    part = _clone_single_with_manifest_mutation(
        tmp_path,
        "partial_ckpt",
        lambda d: d["meta"].__setitem__("partial", {"layers": [0], "ends": True}),
    )
    with pytest.raises(fl.Fitq2FormatError, match="partial"):
        fl.Fitq2Checkpoint(part)
    with fl.Fitq2Checkpoint(part, allow_partial=True) as ckpt:
        assert ckpt.meta["partial"] == {"layers": [0], "ends": True}

    trim = _clone_single_with_manifest_mutation(
        tmp_path,
        "trim_ckpt",
        lambda d: d["meta"].__setitem__("trim", {"layers": 1, "of": 40}),
    )
    with pytest.raises(fl.Fitq2FormatError, match="trim"):
        fl.Fitq2Checkpoint(trim)
    with fl.Fitq2Checkpoint(trim, allow_trim=True) as ckpt:
        assert ckpt.meta["trim"] == {"layers": 1, "of": 40}


def test_corrupted_signature_and_tensor_hash_fail(tmp_path: Path):
    dst = tmp_path / "corrupt_sig"
    shutil.copytree(VECTORS_V2_DIR / "single", dst)
    man = dst / "fitq_manifest.json"
    raw = man.read_text(encoding="utf-8")
    doc = json.loads(raw)
    bad_sig = ("0" if doc["meta"]["signature"][0] != "0" else "1") + doc["meta"]["signature"][1:]
    doc["meta"]["signature"] = bad_sig
    man.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    with pytest.raises(fl.Fitq2FormatError, match="signature"):
        fl.Fitq2Checkpoint(dst)

    # Flip 1 byte in model.safetensors tensor payload -> lazy/full verification MUST catch!
    dst2 = tmp_path / "corrupt_payload"
    shutil.copytree(VECTORS_V2_DIR / "single", dst2)
    with fl.Fitq2Checkpoint(dst2, verify_hashes="open") as ckpt:
        sp, off, _ = ckpt.part_location("model.language_model.layers.0.proj_fq3.weight", "streams")
    buf = bytearray(sp.read_bytes())
    buf[off] ^= 0x01
    sp.write_bytes(bytes(buf))
    with fl.Fitq2Checkpoint(dst2, verify_hashes="lazy") as ckpt:
        with pytest.raises(fl.Fitq2FormatError, match="tensor_sha256"):
            ckpt.load_linear("model.language_model.layers.0.proj_fq3.weight")


def test_legacy_v1_and_retired_kinds_rejected(tmp_path: Path):
    # Legacy .fitq binary refused
    leg_dir = tmp_path / "legacy_fitq1"
    leg_dir.mkdir()
    (leg_dir / "model.fitq").write_bytes(b"FITQ\x00\x00\x00\x01")
    assert not fl.is_fitq2_checkpoint(leg_dir)
    with pytest.raises(fl.Fitq2FormatError, match="legacy FITQ 1.0"):
        fl.Fitq2Checkpoint(leg_dir)

    # Wrong version != 2 refused
    bad_ver = tmp_path / "bad_ver"
    shutil.copytree(VECTORS_V2_DIR / "single", bad_ver)
    mp = bad_ver / "fitq_manifest.json"
    doc = json.loads(mp.read_text(encoding="utf-8"))
    doc["version"] = 1
    mp.write_text(json.dumps(doc), encoding="utf-8")
    assert not fl.is_fitq2_checkpoint(bad_ver)
    with pytest.raises(fl.Fitq2FormatError, match="version"):
        fl.Fitq2Checkpoint(bad_ver)

    # Wrong tile_order != input_major refused
    bad_to = tmp_path / "bad_tile_order"
    shutil.copytree(VECTORS_V2_DIR / "single", bad_to)
    mp2 = bad_to / "fitq_manifest.json"
    doc2 = json.loads(mp2.read_text(encoding="utf-8"))
    doc2["tile_order"] = "output_major"
    mp2.write_text(json.dumps(doc2), encoding="utf-8")
    assert not fl.is_fitq2_checkpoint(bad_to)
    with pytest.raises(fl.Fitq2FormatError, match="tile_order"):
        fl.Fitq2Checkpoint(bad_to)

    # Legacy FITQ 1.0 trellis code inside v2 manifest refused unconditionally
    bad_code = _clone_single_with_manifest_mutation(
        tmp_path,
        "legacy_t3_in_v2",
        lambda d: d["tensors"]["model.language_model.layers.0.proj_fq3.weight"].__setitem__("code", "t3"),
    )
    with pytest.raises(fl.Fitq2FormatError, match="legacy FITQ 1.0"):
        fl.Fitq2Checkpoint(bad_code)

    # Retired kind inside v2 manifest refused unconditionally
    bad_kind = _clone_single_with_manifest_mutation(
        tmp_path,
        "retired_plain6",
        lambda d: d["tensors"]["model.language_model.layers.0.self_attn.q_proj.weight"].__setitem__("kind", "plain6"),
    )
    with pytest.raises(fl.Fitq2FormatError, match="retired"):
        fl.Fitq2Checkpoint(bad_kind)


def test_tp_compatibility_errors():
    # TP doesn't divide N
    with pytest.raises(fl.Fitq2TPCompatibilityError):
        fl.validate_tp_linear((256, 512), rot_in=128, rot_out=128, tp_size=3, sharding="col", a8_block_size=128)
    # rot_out > N/TP
    with pytest.raises(fl.Fitq2TPCompatibilityError, match="rot_out"):
        fl.validate_tp_linear((256, 512), rot_in=128, rot_out=256, tp_size=2, sharding="col", a8_block_size=128)
    # rot_in > K/TP for row-parallel
    with pytest.raises(fl.Fitq2TPCompatibilityError, match="rot_in"):
        fl.validate_tp_linear((256, 512), rot_in=512, rot_out=128, tp_size=2, sharding="row", a8_block_size=128)
    # K/TP not divisible by effective a8_block_size for rotated row-parallel
    with pytest.raises(fl.Fitq2TPCompatibilityError, match="a8_block_size"):
        fl.validate_tp_linear((128, 128), rot_in=64, rot_out=64, tp_size=2, sharding="row", a8_block_size=128)
    # Valid case: D=5120, I=2304, TP=2 -> I_loc=1152 (divisible by 128!)
    assert fl.validate_tp_linear((4608, 5120), rot_in=1024, rot_out=128, tp_size=2, sharding="col_fused2", a8_block_size=128) == (2304, 5120)
    assert fl.validate_tp_linear((5120, 2304), rot_in=128, rot_out=128, tp_size=2, sharding="row", a8_block_size=128) == (5120, 1152)


def test_bit_exact_non32_sign_slicing():
    # 48 bits packed into 2 u32 words; slice [16:32] + [32:48] -> 32 bits in 1 word
    bits = np.array([i % 3 == 0 for i in range(48)], dtype=np.uint8)
    w0 = sum(int(bits[i]) << i for i in range(32))
    w1 = sum(int(bits[32 + i]) << i for i in range(16))
    words = np.array([w0, w1], dtype="<u4")
    sliced = fl.slice_sign_bits(words, [(16, 32), (0, 16)])
    got_bits = ref_codec.sign_bits(sliced.view("<u4"), 32)
    want_bits = np.concatenate([bits[16:32], bits[0:16]])
    assert np.array_equal(got_bits, want_bits)


# ---------------------------------------------------------------------------
# 6. serve/dsv41_fitq2_moe.py AST & mocked vLLM/_fitq2_C ABI smoke test
# ---------------------------------------------------------------------------

_FAKE_NP_DTYPE_MAP: dict[str, Any] = {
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


class _FakeTensor:
    """Minimal NumPy-backed tensor stub so vLLM glue tests run on torch-free CPUs."""

    def __init__(self, arr: np.ndarray, dtype: str = "float32", device: Any = None):
        self._arr = np.ascontiguousarray(arr)
        self.dtype = dtype
        self.device = device or _FakeDevice("cpu", 0)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def numel(self) -> int:
        return int(self._arr.size)

    @property
    def nbytes(self) -> int:
        return int(self._arr.nbytes)

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def to(self, target: Any, non_blocking: bool = False) -> "_FakeTensor":
        if isinstance(target, _FakeDevice):
            return _FakeTensor(self._arr, dtype=self.dtype, device=target)
        dt_str = str(target)
        np_dt = _FAKE_NP_DTYPE_MAP.get(dt_str)
        arr = self._arr.astype(np_dt) if np_dt is not None else self._arr
        return _FakeTensor(arr, dtype=dt_str, device=self.device)

    def view(self, *args: Any) -> "_FakeTensor":
        if len(args) == 1 and isinstance(args[0], str):
            dt_str = args[0]
            if dt_str == "bfloat16":
                return _FakeTensor(self._arr.view(np.uint16), dtype="bfloat16", device=self.device)
            np_dt = _FAKE_NP_DTYPE_MAP[dt_str]
            return _FakeTensor(self._arr.view(np_dt), dtype=dt_str, device=self.device)
        return self.reshape(*args)

    def reshape(self, *shape: int) -> "_FakeTensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeTensor(self._arr.reshape(*shape), dtype=self.dtype, device=self.device)

    def add_(self, other: "_FakeTensor") -> "_FakeTensor":
        self._arr = self._arr + other._arr
        return self

    def zero_(self) -> "_FakeTensor":
        self._arr[...] = 0
        return self

    def copy_(self, other: "_FakeTensor", non_blocking: bool = False) -> "_FakeTensor":
        self._arr[...] = other._arr
        return self

    def any(self) -> bool:
        return bool(np.any(self._arr))

    def __ge__(self, other: Any) -> "_FakeTensor":
        rhs = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr >= rhs, dtype="bool", device=self.device)

    def __getitem__(self, item: Any) -> "_FakeTensor":
        return _FakeTensor(self._arr[item], dtype=self.dtype, device=self.device)


class _FakeDevice:
    def __init__(self, dev_type: str = "cpu", index: int | None = 0):
        if isinstance(dev_type, _FakeDevice):
            self.type, self.index = dev_type.type, dev_type.index
        elif ":" in str(dev_type):
            t, i = str(dev_type).split(":", 1)
            self.type, self.index = t, int(i)
        else:
            self.type = str(dev_type)
            self.index = 0 if index is None else int(index)


def test_dsv41_fitq2_moe_ast_and_mocked_vllm_dispatch(tmp_path: Path):
    src_path = SERVE_DIR / "dsv41_fitq2_moe.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))
    top_classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    top_funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {"Fitq2TP2MoEMethod", "Fitq2LinearMethod", "Fitq2Config", "Fitq2DiskEngramSpec"} <= top_classes
    assert {
        "maybe_fitq2_moe_method",
        "maybe_fitq2_linear_method",
        "is_fitq2_model_dir",
        "is_fitq2_safetensors_shard",
        "iter_fitq2_safetensors_shard",
        "create_fitq2_engram_reader",
        "stage_fitq2_engram_layer",
    } <= top_funcs

    ckpt_dir = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_vllm_smoke",
        hidden=256,
        inter_full=256,
        expert_specs=[(0, "fq3", "fq3"), (1, "fq4", "fq2p5"), (2, "fq2", "fq4")],
        num_shards=2,
        layer_idx=5,
    )
    non_fitq2_dir = tmp_path / "legacy_or_mxfp4"
    non_fitq2_dir.mkdir()
    (non_fitq2_dir / "config.json").write_text('{"model_type":"deepseek_v41"}', encoding="utf-8")

    # Stub torch + vllm modules cleanly and restore afterwards
    stub_names = [
        "torch",
        "vllm",
        "vllm.config",
        "vllm.distributed",
        "vllm.logger",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.base_config",
    ]
    extra_cleanup = ["test_dsv41_fitq2_moe_mod", "vllm_dsv41_fitq2_loader"]
    saved = {n: sys.modules.get(n) for n in stub_names + extra_cleanup}
    try:
        for n in stub_names:
            m = types.ModuleType(n)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[n] = m

        fake_torch = sys.modules["torch"]
        fake_torch.Tensor = _FakeTensor
        fake_torch.device = _FakeDevice
        fake_torch.dtype = str
        fake_torch.bool = "bool"
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"
        fake_torch.float64 = "float64"
        fake_torch.int8 = "int8"
        fake_torch.int16 = "int16"
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"
        fake_torch.uint8 = "uint8"
        fake_torch.uint16 = "uint16"
        fake_torch.uint32 = "uint32"
        fake_torch.uint64 = "uint64"
        fake_torch.ops = types.SimpleNamespace()
        fake_torch.cuda = types.SimpleNamespace(current_device=lambda: 0)
        fake_torch.nn = types.SimpleNamespace(Module=object)

        fake_torch.empty = lambda shape, dtype="float32", device=None: _FakeTensor(
            np.zeros(shape, dtype=_FAKE_NP_DTYPE_MAP[dtype]), dtype=dtype, device=device
        )
        fake_torch.zeros = fake_torch.empty
        fake_torch.full = lambda shape, fill_value, dtype="float32", device=None: _FakeTensor(
            np.full(shape, fill_value, dtype=_FAKE_NP_DTYPE_MAP[dtype]), dtype=dtype, device=device
        )
        fake_torch.ones = lambda shape, dtype="float32", device=None: _FakeTensor(
            np.ones(shape, dtype=_FAKE_NP_DTYPE_MAP[dtype]), dtype=dtype, device=device
        )
        fake_torch.empty_like = lambda t: _FakeTensor(np.zeros_like(t._arr), dtype=t.dtype, device=t.device)
        fake_torch.arange = lambda n, dtype="int32", device=None: _FakeTensor(
            np.arange(n, dtype=_FAKE_NP_DTYPE_MAP[dtype]), dtype=dtype, device=device
        )
        fake_torch.from_numpy = lambda arr: _FakeTensor(arr, dtype=str(arr.dtype))
        fake_torch.cat = lambda ts, dim=-1: _FakeTensor(
            np.concatenate([t._arr for t in ts], axis=dim), dtype=ts[0].dtype, device=ts[0].device
        )

        vllm_cfg = types.SimpleNamespace(
            model_config=types.SimpleNamespace(model=str(ckpt_dir)),
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=64),
            load_config=types.SimpleNamespace(load_format="auto"),
        )
        sys.modules["vllm.config"].get_current_vllm_config = lambda: vllm_cfg
        sys.modules["vllm.config"].get_current_vllm_config_or_none = lambda: vllm_cfg
        sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: 1
        sys.modules["vllm.distributed"].get_tensor_model_parallel_world_size = lambda: 2

        class _Log:
            def __getattr__(self, _name: str):
                return lambda *a, **k: None

        sys.modules["vllm.logger"].init_logger = lambda _n: _Log()

        class _BaseMoE:
            def __init__(self, moe):
                self.moe = moe

        class _UnqMoE(_BaseMoE):
            pass

        class _RoutedExperts:
            def __init__(self, moe_config):
                self.moe_config = moe_config

        class _BaseLinear:
            pass

        class _LinearBase:
            pass

        class _UnqLinear(_BaseLinear):
            pass

        class _QuantConfigBase:
            def __init__(self):
                self.packed_modules_mapping = {}

        sys.modules["vllm.model_executor.layers.fused_moe"].RoutedExperts = _RoutedExperts
        sys.modules["vllm.model_executor.layers.fused_moe"].UnquantizedFusedMoEMethod = _UnqMoE
        sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEConfig = object
        sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEQuantConfig = object
        sys.modules["vllm.model_executor.layers.fused_moe.fused_moe_method_base"].FusedMoEMethodBase = _BaseMoE
        sys.modules["vllm.model_executor.layers.linear"].LinearMethodBase = _BaseLinear
        sys.modules["vllm.model_executor.layers.linear"].LinearBase = _LinearBase
        sys.modules["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = _UnqLinear
        sys.modules["vllm.model_executor.layers.quantization.base_config"].QuantizationConfig = _QuantConfigBase

        spec = importlib.util.spec_from_file_location("test_dsv41_fitq2_moe_mod", str(src_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        # Record exact frozen-ABI op calls
        calls: dict[str, list[tuple[Any, ...]]] = {"ws": [], "moe": [], "lin": []}

        class _MockFitq2Ops:
            @staticmethod
            def fitq2_code_id(code: str) -> int:
                return fl.fitq2_code_id(code)

            @staticmethod
            def fitq2_code_words(cid: int) -> int:
                return fl.fitq2_code_words(cid)

            @staticmethod
            def fitq2_moe_workspace_size(*args):
                calls["ws"].append(args)
                return 4096

            @staticmethod
            def fitq2_moe_fused(*args):
                calls["moe"].append(args)

            @staticmethod
            def fitq2_linear_a8(*args):
                calls["lin"].append(args)

        mod.set_fitq2_ops_for_testing(_MockFitq2Ops)

        # ---- Fitq2Config contract & vLLM 0.35.0 _verify_quantization compliance ----
        assert mod.Fitq2Config.get_name() == "fitq"
        assert mod.Fitq2Config.get_min_capability() == 80
        assert mod.Fitq2Config.get_config_filenames() == ["fitq_manifest.json"]
        qcfg_from_json = mod.Fitq2Config.from_config(
            {"quant_method": "fitq", "version": "2.0", "tile_order": "input_major", "manifest": "fitq_manifest.json"}
        )
        assert qcfg_from_json.version == "2.0" and qcfg_from_json.tile_order == "input_major"
        # Also works when constructed directly from fitq_manifest.json (integer version=2)
        qcfg_from_manifest = mod.Fitq2Config.from_config({"version": 2, "tile_order": "input_major"})
        assert qcfg_from_manifest.version == "2"
        # override_quantization_method MUST return None (not "fitq") so vLLM's
        # ModelConfig._verify_quantization falls through without requiring "fitq" in overrides[]!
        assert mod.Fitq2Config.override_quantization_method(
            {"quant_method": "fitq", "version": "2.0"}, None
        ) is None
        assert mod.Fitq2Config.override_quantization_method(
            {"quant_method": "fp8", "fitq_hybrid_experts": {"manifest": "m.json"}}, None
        ) is None
        with pytest.raises(ValueError, match="Legacy FITQ"):
            mod.Fitq2Config.override_quantization_method(
                {"quant_method": "fitq", "version": "1.0"}, None
            )

        moe_cfg = types.SimpleNamespace(num_experts=3)
        assert isinstance(
            qcfg_from_json.get_quant_method(_RoutedExperts(moe_cfg), "model.layers.5.ffn.experts"),
            mod.Fitq2TP2MoEMethod,
        )
        assert isinstance(
            qcfg_from_json.get_quant_method(_RoutedExperts(moe_cfg), "model.layers.99.ffn.experts"),
            _UnqMoE,
        )
        assert isinstance(
            qcfg_from_json.get_quant_method(_LinearBase(), "model.layers.5.self_attn.o_proj"),
            mod.Fitq2LinearMethod,
        )
        assert isinstance(
            qcfg_from_json.get_quant_method(_LinearBase(), "model.layers.5.self_attn.q_proj"),
            _UnqLinear,
        )

        # ---- Coexistence checks ----
        assert mod.maybe_fitq2_moe_method(moe_cfg, "model.layers.5.ffn.experts", model_dir=non_fitq2_dir) is None
        assert mod.maybe_fitq2_moe_method(moe_cfg, "model.layers.99.ffn.experts", model_dir=ckpt_dir) is None
        method = mod.maybe_fitq2_moe_method(moe_cfg, "model.layers.5.ffn.experts", model_dir=ckpt_dir)
        assert isinstance(method, mod.Fitq2TP2MoEMethod)

        class _FakeLayer:
            top_k = 2
            swiglu_limit = 10.0

            def __init__(self):
                self.buffers: dict[str, Any] = {}

            def register_buffer(self, k: str, v: Any, persistent: bool = False):
                self.buffers[k] = v
                setattr(self, k, v)

            def parameters(self, recurse: bool = False):
                return []

        layer = _FakeLayer()
        method.create_weights(layer, num_experts=3, hidden_size=256, intermediate_size_per_partition=128, params_dtype="bfloat16")
        method.process_weights_after_loading(layer)

        # Verify shared workspace size call has exact 6 args
        assert len(calls["ws"]) == 1
        assert calls["ws"][0] == (512, 256, 128, 2, 3, 128)
        assert layer.fitq2_expert_meta.shape == (3, 6)
        assert layer.fitq2_expert_map.shape == (3,)

        x = _FakeTensor(np.zeros((4, 256), dtype=np.float32), dtype="bfloat16")
        topk_ids = _FakeTensor(np.array([[0, 1], [1, 2], [2, 0], [0, 2]], dtype=np.int32), dtype="int32")
        topk_w = _FakeTensor(np.full((4, 2), 0.5, dtype=np.float32), dtype="float32")
        out = method.apply(layer, x, topk_w, topk_ids, None, None)
        assert out.shape == (4, 256)
        assert len(calls["moe"]) == 1
        moe_args = calls["moe"][0]
        assert len(moe_args) == 22  # EXACT frozen ABI arg count!
        assert moe_args[13:20] == (128, 128, 128, 128, 128, 128, 10.0)

        # Empty batch M==0 returns empty tensor with zero kernel launches
        out_empty = method.apply(
            layer,
            _FakeTensor(np.zeros((0, 256), dtype=np.float32), dtype="bfloat16"),
            _FakeTensor(np.zeros((0, 2), dtype=np.float32), dtype="float32"),
            _FakeTensor(np.zeros((0, 2), dtype=np.int32), dtype="int32"),
            None,
            None,
        )
        assert out_empty.shape == (0, 256)
        assert len(calls["moe"]) == 1

        # Chunking when M > _ws_max_rows splits cleanly into multiple launches without realloc
        ws_before = method._ws
        x_big = _FakeTensor(np.zeros((600, 256), dtype=np.float32), dtype="bfloat16")
        ids_big = _FakeTensor(np.zeros((600, 2), dtype=np.int32), dtype="int32")
        w_big = _FakeTensor(np.full((600, 2), 0.5, dtype=np.float32), dtype="float32")
        out_big = method.apply(layer, x_big, w_big, ids_big, None, None)
        assert out_big.shape == (600, 256)
        assert len(calls["moe"]) == 3  # 1 prior + 2 chunks (512 + 88)
        assert method._ws is ws_before

        # Second layer on same device reuses the exact same shared workspace tensor!
        method2 = mod.Fitq2TP2MoEMethod(moe_cfg, layer_idx=5, model_dir=ckpt_dir, num_global_experts=3)
        layer2 = _FakeLayer()
        method2.create_weights(layer2, num_experts=3, hidden_size=256, intermediate_size_per_partition=128, params_dtype="bfloat16")
        method2.process_weights_after_loading(layer2)
        assert method2._ws is method._ws

        # Dummy load_format path works without reading weights
        vllm_cfg.load_config.load_format = "dummy"
        dummy_method = mod.Fitq2TP2MoEMethod(moe_cfg, layer_idx=5, model_dir=ckpt_dir, num_global_experts=3)
        dummy_layer = _FakeLayer()
        dummy_method.create_weights(dummy_layer, num_experts=3, hidden_size=256, intermediate_size_per_partition=128, params_dtype="bfloat16")
        dummy_method.process_weights_after_loading(dummy_layer)
        assert dummy_layer.fitq2_expert_meta.shape == (3, 6)
        vllm_cfg.load_config.load_format = "auto"

        # Linear method auto-dispatch & exact 12-arg fitq2_linear_a8 ABI
        lin_method = mod.maybe_fitq2_linear_method("model.layers.5.self_attn.o_proj", model_dir=ckpt_dir)
        assert isinstance(lin_method, mod.Fitq2LinearMethod)
        lin_layer = _FakeLayer()
        lin_method.create_weights(
            lin_layer,
            input_size_per_partition=128,
            output_partition_sizes=[256],
            input_size=256,
            output_size=256,
            params_dtype="bfloat16",
        )
        lin_method.process_weights_after_loading(lin_layer)
        assert lin_method.resolved_sharding == "row"
        assert lin_method.code_id == 15
        assert lin_layer.fitq2_streams.shape == (256, 128)
        assert lin_layer.fitq2_streams.dtype == "uint8"
        y_lin = lin_method.apply(lin_layer, _FakeTensor(np.zeros((2, 3, 128), dtype=np.float32), dtype="bfloat16"))
        assert y_lin.shape == (2, 3, 256)
        assert len(calls["lin"]) == 1
        lin_args = calls["lin"][0]
        assert len(lin_args) == 12  # EXACT frozen ABI arg count!
        assert lin_args[5:11] == (15, 128, 128, 128, 1.0, 128.0)

        # ---- Zero-mmap safetensors shard iterator (single & sharded vectors_v2) ----
        single_st = VECTORS_V2_DIR / "single" / "model.safetensors"
        assert mod.is_fitq2_safetensors_shard(single_st) is True
        # Non-FITQ safetensors file returns False
        plain_st = tmp_path / "plain.safetensors"
        hdr_b = json.dumps({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
        plain_st.write_bytes(struct.pack("<Q", len(hdr_b)) + hdr_b + np.zeros(2, dtype="<f4").tobytes())
        assert mod.is_fitq2_safetensors_shard(plain_st) is False

        ref_single = ref_read.FitqFile(str(VECTORS_V2_DIR / "single"), verify_hashes=True)
        yielded = dict(mod.iter_fitq2_safetensors_shard(single_st))
        with fl.Fitq2Checkpoint(VECTORS_V2_DIR / "single") as v2_ck:
            expected_exact = {n for n, r in v2_ck.tensors.items() if r["kind"] == "exact"}
        assert set(yielded.keys()) == expected_exact
        for ename in expected_exact:
            ref_arr, _, _ = ref_single.decode(ename)
            np.testing.assert_array_equal(yielded[ename].numpy(), ref_arr)

        # ---- Engram int8row sentinel emission + reader + stage_fitq2_engram_layer ----
        eng_dir = tmp_path / "engram_fitq2"
        eng_dir.mkdir()
        eng_u8 = np.array(
            [
                [128, 130, 126, 140],
                [120, 128, 136, 124],
                [132, 132, 132, 132],
                [128, 128, 128, 128],
            ],
            dtype=np.uint8,
        )
        eng_scale = np.array([0.25, 0.5, 0.125, 1.0], dtype="<f2")
        eng_st = eng_dir / "model.safetensors"
        eng_shard_meta = _write_fitq2_shard(
            eng_st,
            [
                ("model.layers.1.engram.embed.weight.q", "U8", [4, 4], eng_u8.tobytes()),
                ("model.layers.1.engram.embed.weight.scales", "F16", [4], eng_scale.tobytes()),
            ],
        )
        eng_rec = {
            "kind": "int8row",
            "layer": 1,
            "parts": {
                "scale": "model.layers.1.engram.embed.weight.scales",
                "u8": "model.layers.1.engram.embed.weight.q",
            },
            "role": "engram",
            "shape": [4, 4],
            "shard": 0,
        }
        eng_tsha = hashlib.sha256(eng_scale.tobytes() + eng_u8.tobytes()).hexdigest()
        eng_tensors = {"model.layers.1.engram.embed.weight": eng_rec}
        eng_tshas = {"model.layers.1.engram.embed.weight": eng_tsha}
        eng_doc = {
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "a8_block_size": 128,
                "names": {"embedding": "embed", "experts": "experts", "head": "lm_head", "layers": "model.layers"},
                "partial": None,
                "shards": [eng_shard_meta],
                "signature": "0" * 64,
                "snapshot": "2.0",
                "source_files": {},
                "tensor_sha256": eng_tshas,
                "weights_sha256": fl.logical_weights_sha256_v2(eng_tshas, eng_tensors),
            },
            "tensors": eng_tensors,
        }
        (eng_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(eng_doc))
        (eng_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": eng_u8.nbytes + eng_scale.nbytes},
                    "weight_map": {
                        "model.layers.1.engram.embed.weight.q": "model.safetensors",
                        "model.layers.1.engram.embed.weight.scales": "model.safetensors",
                    },
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        eng_items = dict(mod.iter_fitq2_safetensors_shard(eng_st, disk_engram_offload=True))
        assert set(eng_items.keys()) == {
            "model.layers.1.engram.embed.weight",
            "model.layers.1.engram.embed.scale",
        }
        w_sent = eng_items["model.layers.1.engram.embed.weight"]
        assert w_sent.shape == (0, 4)
        spec_obj = getattr(w_sent, "_fitq2_engram_table_spec")
        assert isinstance(spec_obj, mod.Fitq2DiskEngramSpec)
        assert spec_obj.kind == "int8row"

        reader = mod.create_fitq2_engram_reader(spec_obj)
        try:
            fake_table = types.SimpleNamespace(_fitq2_reader=reader)
            fake_engram = types.SimpleNamespace(
                staged_rows=_FakeTensor(np.full((3, 2, 4), 99.0, dtype=np.float32), dtype="float32")
            )
            unique_ids = np.array([0, 2], dtype=np.int64)
            # 2 active tokens x 2 hash cols = 4 entries; entry 1 is -1 (masked -> 0); token 2 is padding -> 0
            row_map = _FakeTensor(np.array([0, -1, 1, 0], dtype=np.int64), dtype="int64")
            mod.stage_fitq2_engram_layer(
                fake_table,
                fake_engram,
                unique_ids,
                row_map,
                num_tokens=2,
                num_tokens_after_padding=3,
                part_n_hash_cols=2,
            )
            got_staged = fake_engram.staged_rows.numpy()
            exp_r0 = eng_scale[0].astype(np.float32) * (eng_u8[0].astype(np.float32) - 128.0)
            exp_r2 = eng_scale[2].astype(np.float32) * (eng_u8[2].astype(np.float32) - 128.0)
            np.testing.assert_allclose(got_staged[0, 0], exp_r0)
            np.testing.assert_array_equal(got_staged[0, 1], np.zeros(4, dtype=np.float32))
            np.testing.assert_allclose(got_staged[1, 0], exp_r2)
            np.testing.assert_allclose(got_staged[1, 1], exp_r0)
            np.testing.assert_array_equal(got_staged[2], np.zeros((2, 4), dtype=np.float32))
        finally:
            reader.close()

        mod.reset_fitq2_runtime_caches()
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


# ---------------------------------------------------------------------------
# 7. serve/patch_fitq2_vllm.py idempotent apply / check / revert & fail-fast
# ---------------------------------------------------------------------------

def test_patch_fitq2_vllm_apply_check_revert_and_guards(tmp_path: Path):
    patcher_path = SERVE_DIR / "patch_fitq2_vllm.py"
    ast.parse(patcher_path.read_text(encoding="utf-8"), filename=str(patcher_path))

    spec = importlib.util.spec_from_file_location("test_patch_fitq2_vllm_mod", str(patcher_path))
    assert spec is not None and spec.loader is not None
    pmod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pmod
    try:
        spec.loader.exec_module(pmod)
        assert len(pmod.PATCHES) == 7
        assert len(pmod.RUNTIME_FILES) == 2

        # Construct a synthetic minimal vLLM package tree containing all 7 exact anchors
        vroot = tmp_path / "fake_vllm"
        fixtures = {
            "model_executor/layers/quantization/__init__.py": (
                "from typing import Literal\n"
                "QuantizationMethods = Literal[\n"
                '    "deepseek_v4_fp8",\n'
                '    "inkling2",\n'
                "]\n"
                "def get_quantization_config(quantization: str):\n"
                "    method_to_config = {\n"
                '        "deepseek_v4_fp8": deepseek_config,\n'
                '        "inkling2": Inkling2QuantConfig,\n'
                "    }\n"
                "    return method_to_config[quantization]\n"
            ),
            "models/deepseek_v41/quant_config.py": (
                "class DeepseekV4FP8Config:\n"
                "    def get_quant_method(self, layer, prefix):\n"
                "        if (\n"
                "            isinstance(layer, LinearBase)\n"
                "            and self.weight_block_size == [32, 32]\n"
                "            and self.is_scale_e8m0\n"
                "        ):\n"
                "            return None\n"
                "        if isinstance(layer, RoutedExperts):\n"
                "            if is_layer_skipped(\n"
                "                prefix=prefix,\n"
                "                ignored_layers=self.ignored_layers,\n"
                "                fused_mapping=self.packed_modules_mapping,\n"
                "            ):\n"
                "                return UnquantizedFusedMoEMethod(layer.moe_config)\n"
                '            if self.expert_dtype == "fp4":\n'
                "                return None\n"
            ),
            "model_executor/model_loader/weight_utils.py": (
                "def safetensors_weights_iterator(st_files):\n"
                "    if True:\n"
                "        for st_file in st_files:\n"
                "            _handled_disk_engram = False\n"
                "            if _engram_cfg is not None and _engram_cfg.disk_offload:\n"
                "                pass\n"
            ),
            "models/deepseek_v41/common/disk_engram.py": (
                "class DiskOffloadEngramTable:\n"
                "    def __init__(self):\n"
                "        self._weight_file: tuple[int, int, int, int] | None = None\n"
                "        self._scale_file: tuple[int, int, int, int] | None = None\n"
                "\n"
                "    @property\n"
                "    def is_bound(self) -> bool:\n"
                "        return self._weight_file is not None and self._scale_file is not None\n"
                "\n"
                "    def close(self) -> None:\n"
                "        self._finalizer()\n"
                "        self._weight_file = None\n"
                "        self._scale_file = None\n"
                "\n"
                "    def bind_from_tensor(self, kind, loaded_weight):\n"
                '        if kind not in ("weight", "scale"):\n'
                '            raise ValueError(f"Unknown Engram plane {kind!r}")\n'
                "        source: DiskEngramSource | None = getattr(\n"
                '            loaded_weight, "_disk_engram_source", None\n'
                "        )\n"
                "\n"
                "    def advise_rows(self, unique_ids_np: np.ndarray) -> None:\n"
                '        """Issue coalesced `posix_fadvise(WILLNEED)` for weight and scale planes."""\n'
                "        if unique_ids_np.size == 0 or not self.is_bound:\n"
                "            return\n"
                "\n"
                "class DiskEngramStager:\n"
                "    def stage_step(self):\n"
                "        for idx, engram in enumerate(self.engrams):\n"
                "            table = engram.embed_tokens._disk_table\n"
                "            assert table is not None\n"
                "            unique_ids_np, row_map = plans[idx]\n"
                "            num_unique = int(unique_ids_np.size)\n"
                "            host_w = self._host_weight[idx]\n"
                "            host_s = self._host_scale[idx]\n"
                "            host_map = self._host_row_map[idx]\n"
                "            if num_unique > 0:\n"
                "                table.read_unique_rows(\n"
                "                    unique_ids_np, host_w, host_s, executor=self._executor\n"
                "                )\n"
                "                host_map[:num_rows].copy_(row_map)\n"
                "            self._decode_to_staged_rows(\n"
                "                engram, num_tokens, num_unique, host_w, host_s, host_map\n"
                "            )\n"
                "            if num_tokens_after_padding > num_tokens:\n"
                "                engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()\n"
            ),
            "models/deepseek_v41/common/dsv41_engram_fastio.py": (
                "class FastStaging:\n"
                "    def __init__(self, stager, reader):\n"
                "        self.stager = stager\n"
                "        self.reader = reader\n"
                "        self.active = True\n"
                "\n"
                "    def _build_layers(self) -> bool:\n"
                "        st = self.stager\n"
                "        tables = [e.embed_tokens._disk_table for e in st.engrams]\n"
                "        if any(t is None or not t.is_bound for t in tables):\n"
                "            return False\n"
                "        raise AssertionError('should not reach _Layer unpack for FITQ 2.0 tables')\n"
            ),
            "models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py": (
                "class DeepseekV41AmpereAttention:\n"
                "    def _o_proj(self, attn_out, positions):\n"
                "        assert isinstance(attn_out, torch.Tensor)\n"
                "        if _DSV41_WO_A_FP8 and _dsv41_wo_a_fp8.adopted(self.wo_a):\n"
                "            return None\n"
            ),
            "models/deepseek_v41/nvidia/model.py": (
                "class DeepseekV41LLMForCausalLM:\n"
                "    def __init__(self, vllm_config, prefix=''):\n"
                "        if get_pp_group().is_last_rank:\n"
                "            self.lm_head = ParallelLMHead(\n"
                "                config.vocab_size,\n"
                "                config.hidden_size,\n"
                '                prefix=maybe_prefix(prefix, "lm_head"),\n'
                "            )\n"
            ),
        }
        for rel, content in fixtures.items():
            p = vroot / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        # 1. Without --force, mismatched pristine sha256 MUST fail loudly
        assert pmod.main(["--apply", "--vllm-root", str(vroot), "--src-dir", str(SERVE_DIR)]) == 1
        assert pmod.MARKER not in (vroot / pmod.PATCHES[0].target).read_text(encoding="utf-8")

        # 2. --apply --force succeeds, patches all 5 files + installs 2 runtime modules
        assert pmod.main(["--apply", "--force", "--vllm-root", str(vroot), "--src-dir", str(SERVE_DIR)]) == 0
        assert pmod.main(["--check", "--force", "--vllm-root", str(vroot), "--src-dir", str(SERVE_DIR)]) == 0
        assert (vroot / "models/deepseek_v41/nvidia/fitq2_loader.py").is_file()
        assert (vroot / "models/deepseek_v41/nvidia/fitq2_moe.py").is_file()

        # 2b. Directly verify patched FastStaging._build_layers() P0-5 crash guard
        #     AND patched disk_engram.py advise_rows delegation!
        fio_ns: dict[str, Any] = {
            "logger": types.SimpleNamespace(info=lambda *a, **k: None),
        }
        exec((vroot / "models/deepseek_v41/common/dsv41_engram_fastio.py").read_text(encoding="utf-8"), fio_ns)
        closed = []
        fake_reader = types.SimpleNamespace(close=lambda: closed.append(True))
        fake_table = types.SimpleNamespace(is_bound=True, _fitq2_reader=object(), _weight_file=None)
        fake_stager = types.SimpleNamespace(
            engrams=[types.SimpleNamespace(embed_tokens=types.SimpleNamespace(_disk_table=fake_table))]
        )
        fs = fio_ns["FastStaging"](fake_stager, fake_reader)
        assert fs._build_layers() is False
        assert fs.active is False
        assert closed == [True]

        de_ns: dict[str, Any] = {"np": np, "Any": Any, "DiskEngramSource": object}
        exec((vroot / "models/deepseek_v41/common/disk_engram.py").read_text(encoding="utf-8"), de_ns)
        advised: list[list[int]] = []
        dt_inst = de_ns["DiskOffloadEngramTable"]()
        dt_inst._fitq2_reader = types.SimpleNamespace(
            advise_rows=lambda ids: advised.append(ids.tolist())
        )
        assert dt_inst.is_bound is True
        dt_inst.advise_rows(np.array([1, 5, 9], dtype=np.int64))
        assert advised == [[1, 5, 9]]

        # 2c. Real serve/dsv41_engram_fastio.py matches pristine sha256 and patches cleanly!
        real_fastio_src = (SERVE_DIR / "dsv41_engram_fastio.py").read_text(encoding="utf-8")
        assert pmod.sha256_bytes(real_fastio_src.encode("utf-8")) == pmod.PATCHES[4].pristine_sha256
        pmod.verify_patched(pmod.PATCHES[4], pmod.patched_source(pmod.PATCHES[4], real_fastio_src))

        # 3. Second --apply is cleanly idempotent
        assert pmod.main(["--apply", "--force", "--vllm-root", str(vroot), "--src-dir", str(SERVE_DIR)]) == 0
        assert pmod.main(["--check", "--force", "--vllm-root", str(vroot), "--src-dir", str(SERVE_DIR)]) == 0

        # 4. --revert restores exact original files and removes installed runtime modules
        assert pmod.main(["--revert", "--force", "--vllm-root", str(vroot), "--src-dir", str(SERVE_DIR)]) == 0
        for rel, orig in fixtures.items():
            assert (vroot / rel).read_text(encoding="utf-8") == orig
            assert not (vroot / rel).with_name(Path(rel).name + pmod.BACKUP_SUFFIX).exists()
        assert not (vroot / "models/deepseek_v41/nvidia/fitq2_loader.py").exists()
        assert not (vroot / "models/deepseek_v41/nvidia/fitq2_moe.py").exists()

        # 5. Missing anchor in last file fails atomically without mutating earlier files
        fio_path = vroot / "models/deepseek_v41/common/dsv41_engram_fastio.py"
        fio_path.write_text("# anchor deleted\n", encoding="utf-8")
        assert pmod.main(["--apply", "--force", "--vllm-root", str(vroot), "--src-dir", str(SERVE_DIR)]) == 1
        assert (vroot / pmod.PATCHES[0].target).read_text(encoding="utf-8") == fixtures[pmod.PATCHES[0].target]
    finally:
        sys.modules.pop("test_patch_fitq2_vllm_mod", None)


# ---------------------------------------------------------------------------
# 8. Streaming kind=="exact" tables (BF16, F16, F32, F8_E4M3 + E8M0/F16 scale)
# ---------------------------------------------------------------------------

def test_streaming_exact_table_reader_bf16_f16_f32_and_fp8_e8m0(tmp_path: Path):
    ckpt_dir = tmp_path / "exact_tables"
    ckpt_dir.mkdir()
    rng = np.random.default_rng(2026)

    # 1. BF16 table (matches hy41_4p0 126.7 GB exact BF16 Engram)
    bf16_src = rng.standard_normal((8, 16)).astype(np.float32)
    bf16_u16 = (bf16_src.view(np.uint32) >> np.uint32(16)).astype("<u2")
    bf16_ref = (bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    # 2. F16 & F32 tables
    f16_arr = rng.standard_normal((6, 8)).astype("<f2")
    f32_arr = rng.standard_normal((6, 8)).astype("<f4")

    # 3. F8_E4M3 unscaled table
    fp8_raw_u = rng.integers(0, 250, size=(8, 64), dtype=np.uint8)
    fp8_raw_u[fp8_raw_u == 0x7F] = 0x7E
    fp8_raw_u[fp8_raw_u == 0xFF] = 0xFE
    fp8_ref_u = fl._FP8_E4M3FN_LUT[fp8_raw_u]

    # 4. F8_E4M3 + companion U8 OCP E8M0 block-32 scale (matches DSv4.1 --table exact FP8 Engram)
    fp8_mxfp = fp8_raw_u.copy()
    e8m0_sc = rng.integers(120, 134, size=(8, 2), dtype=np.uint8)  # 64 / 32 = 2 blocks/row
    e8m0_f32 = fl._E8M0_LUT[e8m0_sc]
    fp8_mxfp_ref = (fl._FP8_E4M3FN_LUT[fp8_mxfp].reshape(8, 2, 32) * e8m0_f32[:, :, None]).reshape(8, 64)

    # 5. F8_E4M3 + companion F16 per-row scale
    fp8_row = fp8_raw_u[:, :16].copy()
    f16_sc = np.array([0.25, 0.5, 1.0, 2.0, 0.125, 0.75, 1.5, 0.5], dtype="<f2")
    fp8_row_ref = fl._FP8_E4M3FN_LUT[fp8_row] * f16_sc.astype(np.float32)[:, None]

    entries = [
        ("model.layers.31.engram_layer.multi_head_embedding.embedding.weight", "BF16", [8, 16], bf16_u16.tobytes()),
        ("layers.0.f16_table.weight", "F16", [6, 8], f16_arr.tobytes()),
        ("layers.0.f32_table.weight", "F32", [6, 8], f32_arr.tobytes()),
        ("layers.0.fp8_unscaled.weight", "F8_E4M3", [8, 64], fp8_raw_u.tobytes()),
        ("layers.1.engram.embed.weight", "F8_E4M3", [8, 64], fp8_mxfp.tobytes()),
        ("layers.1.engram.embed.scale", "U8", [8, 2], e8m0_sc.tobytes()),
        ("layers.2.fp8_row.weight", "F8_E4M3", [8, 16], fp8_row.tobytes()),
        ("layers.2.fp8_row.scale", "F16", [8], f16_sc.tobytes()),
    ]
    st_path = ckpt_dir / "model.safetensors"
    shard_meta = _write_fitq2_shard(st_path, entries)

    tensors: dict[str, Any] = {}
    tshas: dict[str, str] = {}
    wm: dict[str, str] = {}
    total_sz = 0
    for name, dt, sh, raw in entries:
        role = "table" if name.endswith(".weight") else "exact_misc"
        layer = 31 if "31." in name else (1 if "layers.1." in name else (2 if "layers.2." in name else 0))
        tensors[name] = {
            "kind": "exact",
            "dtype": dt,
            "layer": layer,
            "parts": {"data": name},
            "role": role,
            "shape": sh,
            "shard": 0,
        }
        tshas[name] = hashlib.sha256(raw).hexdigest()
        wm[name] = "model.safetensors"
        total_sz += len(raw)

    doc = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "a8_block_size": 128,
            "names": {"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."},
            "partial": None,
            "shards": [shard_meta],
            "signature": "0" * 64,
            "snapshot": "2.0",
            "source_files": {},
            "tensor_sha256": tshas,
            "weights_sha256": fl.logical_weights_sha256_v2(tshas, tensors),
        },
        "tensors": tensors,
    }
    (ckpt_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_sz}, "weight_map": wm}, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )

    with fl.Fitq2Checkpoint(ckpt_dir, verify_hashes="full") as ckpt:
        # BF16 streaming table
        ids = [7, 0, -1, 3, 7, 2]
        with ckpt.open_table("model.layers.31.engram_layer.multi_head_embedding.embedding.weight") as r:
            got = r.lookup_rows(ids)
            for i, rid in enumerate(ids):
                if rid < 0:
                    np.testing.assert_array_equal(got[i], np.zeros(16, dtype=np.float32))
                else:
                    np.testing.assert_array_equal(got[i], bf16_ref[rid])
            with pytest.raises(IndexError):
                r.lookup_rows([8])
            with pytest.raises(IndexError):
                r.lookup_rows([-1], allow_negative_zero=False)

        # F16 & F32 streaming tables
        np.testing.assert_array_equal(ckpt.lookup_table_rows("layers.0.f16_table.weight", [5, 0, 2]), f16_arr[[5, 0, 2]].astype(np.float32))
        np.testing.assert_array_equal(ckpt.lookup_table_rows("layers.0.f32_table.weight", [4, 1]), f32_arr[[4, 1]])

        # F8_E4M3 unscaled
        np.testing.assert_array_equal(ckpt.lookup_table_rows("layers.0.fp8_unscaled.weight", [0, 7, 3]), fp8_ref_u[[0, 7, 3]])

        # F8_E4M3 + companion U8 OCP E8M0 block-32 scale
        assert ckpt.find_companion_scale("layers.1.engram.embed.weight") == "layers.1.engram.embed.scale"
        got_mxfp = ckpt.lookup_table_rows("layers.1.engram.embed.weight", [6, -1, 0, 6])
        np.testing.assert_array_equal(got_mxfp[0], fp8_mxfp_ref[6])
        np.testing.assert_array_equal(got_mxfp[1], np.zeros(64, dtype=np.float32))
        np.testing.assert_array_equal(got_mxfp[2], fp8_mxfp_ref[0])
        np.testing.assert_array_equal(got_mxfp[3], fp8_mxfp_ref[6])

        # F8_E4M3 + companion F16 per-row scale
        np.testing.assert_allclose(ckpt.lookup_table_rows("layers.2.fp8_row.weight", [1, 4]), fp8_row_ref[[1, 4]])


# ---------------------------------------------------------------------------
# 9. Custom manifest unit guard in pack_moe_layer()
# ---------------------------------------------------------------------------

def test_custom_unit_guard_in_pack_moe_layer(tmp_path: Path):
    ckpt_dir = _build_synthetic_moe_checkpoint(
        tmp_path / "moe_custom_unit",
        hidden=128,
        inter_full=128,
        expert_specs=[(0, "fq3", "fq4"), (1, "fq3", "fq2p5")],
        gu_rot_in=64,
        gu_rot_out=64,
        dn_rot_in=64,
        dn_rot_out=64,
        a8_block_size=64,
        num_shards=1,
        layer_idx=2,
        include_plain8_linear=False,
    )
    # Mutate Expert 1's gate_up and down units to non-default values and re-sign manifest
    man_path = ckpt_dir / "fitq_manifest.json"
    doc = json.loads(man_path.read_text(encoding="utf-8"))
    gu1_name = "model.layers.2.ffn.experts.1.gate_up"
    dn1_name = "model.layers.2.ffn.experts.1.down"
    gu0_name = "model.layers.2.ffn.experts.0.gate_up"
    dn0_name = "model.layers.2.ffn.experts.0.down"
    custom_gu1_unit = float(np.float32(fl.fitq2_code_spec("fq3").default_unit * 1.375))
    custom_dn1_unit = float(np.float32(fl.fitq2_code_spec("fq2p5").default_unit * 0.625))
    doc["tensors"][gu1_name]["unit"] = custom_gu1_unit
    doc["tensors"][dn1_name]["unit"] = custom_dn1_unit
    doc["meta"]["weights_sha256"] = fl.logical_weights_sha256_v2(
        doc["meta"]["tensor_sha256"], doc["tensors"]
    )
    man_path.write_bytes(_sign_manifest_bytes(doc))

    ref_file = ref_read.FitqFile(str(ckpt_dir), verify_hashes=True)
    with fl.Fitq2Checkpoint(ckpt_dir, verify_hashes="full") as ckpt:
        packed = ckpt.pack_moe_layer(2, tp_rank=0, tp_size=1)

        # Expert 0 (default unit): s_row MUST stay bit-identical to raw manifest s_row
        raw_gu0_sr = ckpt.read_part_array(gu0_name, "s_row", "<f4")
        raw_dn0_sr = ckpt.read_part_array(dn0_name, "s_row", "<f4")
        m0 = packed.expert_meta_i64[0]
        assert np.array_equal(packed.gu_srow_f32[m0[4] : m0[4] + 256], raw_gu0_sr)
        assert np.array_equal(packed.dn_srow_f32[m0[5] : m0[5] + 128], raw_dn0_sr)

        # Expert 1 (custom unit): decoding with canonical default_unit (like csrc_v2!)
        # using packed s_row MUST match reader2's decode using manifest custom_unit!
        m1 = packed.expert_meta_i64[1]
        gu1_w = (128 // 16) * (256 // 16) * fl.fitq2_code_words(int(m1[0]))
        dn1_w = (128 // 16) * (128 // 16) * fl.fitq2_code_words(int(m1[1]))
        got_gu1_rot, got_gu1_orig = _decode_input_major_packed(
            packed.gu_streams_i32[m1[2] : m1[2] + gu1_w],
            packed.gu_srow_f32[m1[4] : m1[4] + 256],
            packed.gu_sign_in_i32,
            packed.gu_out_signs_i32[1],
            code="fq3",
            n_rows=256,
            k_cols=128,
            rot_in=64,
            rot_out=64,
            unit=fl.fitq2_code_spec("fq3").default_unit,  # canonical kernel unit!
        )
        got_dn1_rot, got_dn1_orig = _decode_input_major_packed(
            packed.dn_streams_i32[m1[3] : m1[3] + dn1_w],
            packed.dn_srow_f32[m1[5] : m1[5] + 128],
            packed.dn_sign_in_i32[1],
            packed.dn_out_signs_i32[1],
            code="fq2p5",
            n_rows=128,
            k_cols=128,
            rot_in=64,
            rot_out=64,
            unit=fl.fitq2_code_spec("fq2p5").default_unit,  # canonical kernel unit!
        )
        _, ref_gu1_rot, ref_gu1_orig = ref_file.decode(gu1_name)
        _, ref_dn1_rot, ref_dn1_orig = ref_file.decode(dn1_name)
        np.testing.assert_allclose(got_gu1_rot, ref_gu1_rot, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got_gu1_orig, ref_gu1_orig, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_dn1_rot, ref_dn1_rot, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got_dn1_orig, ref_dn1_orig, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 10. dequantize_linear_to_fp32 + unfused pairs (w1/w3, wq_a/wkv, wo_a, embed, head)
# ---------------------------------------------------------------------------

def test_dequantize_linear_to_fp32_all_15_codes_and_unfused_dsv41_pairs(tmp_path: Path):
    # Part A: Verify dequantize_linear_to_fp32 matches reader2 across all 15 codes in e2e_256x512
    e2e_dir = VECTORS_V2_DIR / "e2e_256x512"
    ref_e2e = ref_read.FitqFile(str(e2e_dir), verify_hashes=True)
    with fl.Fitq2Checkpoint(e2e_dir) as ckpt:
        for code in fl.FITQ2_TRELLIS_CODES:
            tname = f"model.language_model.layers.0.proj_{code}.weight"
            _, _, ref_orig = ref_e2e.decode(tname)
            got = fl.dequantize_linear_to_fp32(ckpt.load_linear(tname))
            np.testing.assert_allclose(got, ref_orig, rtol=1e-6, atol=1e-7)
            # TP=2 col slices concatenate to exact full unrotated matrix
            g0 = fl.dequantize_linear_to_fp32(ckpt.load_linear(tname, tp_rank=0, tp_size=2, sharding="col"))
            g1 = fl.dequantize_linear_to_fp32(ckpt.load_linear(tname, tp_rank=1, tp_size=2, sharding="col"))
            np.testing.assert_allclose(np.concatenate([g0, g1], axis=0), ref_orig, rtol=1e-6, atol=1e-7)

    # Part B: Build a DSv4.1-shaped checkpoint with unfused w1/w3 (shared sign_in),
    # unfused wq_a/wkv (distinct sign_in!), wo_a, exact compressor wkv/wgate,
    # int8row embed.weight, plain8 head.weight, and exact FP8+E8M0 Engram!
    dsv_dir = tmp_path / "dsv41_unfused"
    dsv_dir.mkdir()
    rng = np.random.default_rng(4242)

    def _rand_signs(n: int) -> np.ndarray:
        nw = (n + 31) // 32
        w = rng.integers(0, 1 << 32, size=(nw,), dtype=np.uint64).astype("<u4")
        rem = n & 31
        if rem:
            w[-1] &= np.uint32((1 << rem) - 1)
        return w

    def _make_packed_parts(name: str, N: int, K: int, code: str, sign_in: str, role: str, layer: int):
        ct = ref_codec.CODE_TYPES_V2[code]
        streams = rng.integers(0, 1 << 32, size=(K // 16, N // 16, ct.W), dtype=np.uint64).astype("<u4")
        # Zero ring padding bits if any
        B = (256 // ct.V) * ct.kS_c
        if B < 32 * ct.W:
            pad_bits = 32 * ct.W - B
            # keep valid by using zeros in high padding bits of last coarse word if needed
            n_coarse = (B + 31) // 32
            rem_b = B % 32
            if rem_b:
                streams[:, :, n_coarse - 1] &= np.uint32((1 << 32) - (1 << (32 - rem_b)))
        s_row = (0.05 + rng.random(N) * 0.2).astype("<f4")
        out_s = _rand_signs(N)
        rec = {
            "code": code,
            "effort": "1x",
            "kind": "packed",
            "layer": layer,
            "parts": {
                "out_signs": f"{name}.out_signs",
                "s_row": f"{name}.s_row",
                "streams": f"{name}.streams",
            },
            "role": role,
            "rot_in": 128,
            "rot_out": 128,
            "shard": 0,
            "shape": [N, K],
            "sign_in": sign_in,
            "tile_order": "input_major",
            "unit": float(np.float32(fl.fitq2_code_spec(code).default_unit)),
        }
        parts_list = [
            (f"{name}.out_signs", "U32", [len(out_s)], out_s.tobytes()),
            (f"{name}.s_row", "F32", [N], s_row.tobytes()),
            (f"{name}.streams", "U32", [K // 16, N // 16, ct.W], streams.tobytes()),
        ]
        # hash in sorted part name order: out_signs, s_row, streams
        tsha = hashlib.sha256(out_s.tobytes() + s_row.tobytes() + streams.tobytes()).hexdigest()
        return rec, parts_list, tsha

    def _make_plain8_parts(name: str, N: int, K: int, sign_in: str, role: str, layer: int, rot_out: int = 128):
        q = rng.integers(0, 256, size=(N, K), dtype=np.uint8)
        s_row = (0.02 + rng.random(N) * 0.1).astype("<f4")
        parts_dict = {"s_row": f"{name}.s_row", "u8": f"{name}.q"}
        parts_list = [
            (f"{name}.s_row", "F32", [N], s_row.tobytes()),
            (f"{name}.q", "U8", [N, K], q.tobytes()),
        ]
        h = hashlib.sha256()
        if rot_out > 1:
            out_s = _rand_signs(N)
            parts_dict["out_signs"] = f"{name}.out_signs"
            parts_list.insert(0, (f"{name}.out_signs", "U32", [len(out_s)], out_s.tobytes()))
            h.update(out_s.tobytes())
        h.update(s_row.tobytes())
        h.update(q.tobytes())
        rec = {
            "kind": "plain8",
            "layer": layer,
            "parts": parts_dict,
            "role": role,
            "rot_in": 128,
            "rot_out": rot_out,
            "shard": 0,
            "shape": [N, K],
            "sign_in": sign_in,
        }
        return rec, parts_list, h.hexdigest()

    tensors: dict[str, Any] = {}
    tshas: dict[str, str] = {}
    all_entries: list[tuple[str, str, list[int], bytes]] = []

    for sname, slen, slay in [
        ("L0.in.ffn.experts.gate_up", 256, 0),
        ("L0.in.ffn.shared_experts.w2", 256, 0),
        ("L0.in.attn.wq_a", 256, 0),
        ("L0.in.attn.wkv", 256, 0),
        ("L0.in.attn.wo_a", 128, 0),
        ("HEAD.in.lm_head", 256, -1),
    ]:
        sb = _rand_signs(slen)
        tensors[sname] = {
            "block": 128,
            "kind": "signs",
            "layer": slay,
            "n": slen,
            "parts": {"bits": f"{sname}.signs"},
            "role": "signs",
            "shard": 0,
            "shape": [slen],
        }
        all_entries.append((f"{sname}.signs", "U32", [len(sb)], sb.tobytes()))
        tshas[sname] = hashlib.sha256(sb.tobytes()).hexdigest()

    for tname, N, K, code, si, role in [
        ("layers.0.ffn.shared_experts.w1.weight", 256, 256, "fq4", "L0.in.ffn.experts.gate_up", "shared"),
        ("layers.0.ffn.shared_experts.w3.weight", 256, 256, "fq4", "L0.in.ffn.experts.gate_up", "shared"),
        ("layers.0.ffn.shared_experts.w2.weight", 256, 256, "fq4", "L0.in.ffn.shared_experts.w2", "shared"),
        ("layers.0.attn.wo_a.weight", 256, 128, "fq6", "L0.in.attn.wo_a", "attn"),
    ]:
        rec, pl, sha = _make_packed_parts(tname, N, K, code, si, role, 0)
        tensors[tname] = rec
        all_entries.extend(pl)
        tshas[tname] = sha

    for tname, N, K, si, role, lay, ro in [
        ("layers.0.attn.wq_a.weight", 128, 256, "L0.in.attn.wq_a", "attn", 0, 128),
        ("layers.0.attn.wkv.weight", 128, 256, "L0.in.attn.wkv", "attn", 0, 128),
        ("head.weight", 16, 256, "HEAD.in.lm_head", "head", -1, 1),
    ]:
        rec, pl, sha = _make_plain8_parts(tname, N, K, si, role, lay, rot_out=ro)
        tensors[tname] = rec
        all_entries.extend(pl)
        tshas[tname] = sha

    # Exact compressor wkv + wgate
    for cname in ("layers.0.attn.compressor.wkv.weight", "layers.0.attn.compressor.wgate.weight"):
        c_u16 = (rng.standard_normal((16, 256)).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype("<u2")
        tensors[cname] = {
            "dtype": "BF16",
            "kind": "exact",
            "layer": 0,
            "parts": {"data": cname},
            "role": "attn",
            "shard": 0,
            "shape": [16, 256],
        }
        all_entries.append((cname, "BF16", [16, 256], c_u16.tobytes()))
        tshas[cname] = hashlib.sha256(c_u16.tobytes()).hexdigest()

    # int8row embed.weight (role="embedding")
    emb_u8 = rng.integers(0, 256, size=(16, 64), dtype=np.uint8)
    emb_sc = np.linspace(0.05, 0.25, 16).astype("<f2")
    tensors["embed.weight"] = {
        "kind": "int8row",
        "layer": -1,
        "parts": {"scale": "embed.weight.scales", "u8": "embed.weight.q"},
        "role": "embedding",
        "shard": 0,
        "shape": [16, 64],
    }
    all_entries.append(("embed.weight.scales", "F16", [16], emb_sc.tobytes()))
    all_entries.append(("embed.weight.q", "U8", [16, 64], emb_u8.tobytes()))
    tshas["embed.weight"] = hashlib.sha256(emb_sc.tobytes() + emb_u8.tobytes()).hexdigest()

    # Exact FP8 + E8M0 Engram table (role="table")
    eng_u8 = rng.integers(0, 240, size=(8, 64), dtype=np.uint8)
    eng_u8[eng_u8 == 0x7F] = 0x7E
    eng_sc = rng.integers(124, 130, size=(8, 2), dtype=np.uint8)
    tensors["layers.1.engram.embed.weight"] = {
        "dtype": "F8_E4M3",
        "kind": "exact",
        "layer": 1,
        "parts": {"data": "layers.1.engram.embed.weight"},
        "role": "table",
        "shard": 0,
        "shape": [8, 64],
    }
    tensors["layers.1.engram.embed.scale"] = {
        "dtype": "U8",
        "kind": "exact",
        "layer": 1,
        "parts": {"data": "layers.1.engram.embed.scale"},
        "role": "exact_misc",
        "shard": 0,
        "shape": [8, 2],
    }
    all_entries.append(("layers.1.engram.embed.weight", "F8_E4M3", [8, 64], eng_u8.tobytes()))
    all_entries.append(("layers.1.engram.embed.scale", "U8", [8, 2], eng_sc.tobytes()))
    tshas["layers.1.engram.embed.weight"] = hashlib.sha256(eng_u8.tobytes()).hexdigest()
    tshas["layers.1.engram.embed.scale"] = hashlib.sha256(eng_sc.tobytes()).hexdigest()

    st_path = dsv_dir / "model.safetensors"
    sm = _write_fitq2_shard(st_path, all_entries)
    wm = {k: "model.safetensors" for k, _, _, _ in all_entries}
    doc = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "a8_block_size": 128,
            "names": {"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."},
            "partial": None,
            "shards": [sm],
            "signature": "0" * 64,
            "snapshot": "2.0",
            "source_files": {},
            "tensor_sha256": tshas,
            "weights_sha256": fl.logical_weights_sha256_v2(tshas, tensors),
        },
        "tensors": tensors,
    }
    (dsv_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    (dsv_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(len(x[3]) for x in all_entries)}, "weight_map": wm}, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )

    ref_dsv = ref_read.FitqFile(str(dsv_dir), verify_hashes=True)

    # Stub torch/vllm cleanly and exercise dsv41_fitq2_moe on all unfused pairs + exact Engram!
    stub_names = [
        "torch",
        "vllm",
        "vllm.config",
        "vllm.distributed",
        "vllm.logger",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.base_config",
    ]
    extra_cleanup = ["test_dsv41_fitq2_unfused_mod", "vllm_dsv41_fitq2_loader"]
    saved = {n: sys.modules.get(n) for n in stub_names + extra_cleanup}
    try:
        for n in stub_names:
            m = types.ModuleType(n)
            m.__path__ = []  # type: ignore[attr-defined]
            sys.modules[n] = m

        fake_torch = sys.modules["torch"]
        fake_torch.Tensor = _FakeTensor
        fake_torch.device = _FakeDevice
        fake_torch.dtype = str
        for dt_name in ("bool", "bfloat16", "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
            setattr(fake_torch, dt_name, dt_name)
        fake_torch.ops = types.SimpleNamespace()
        fake_torch.cuda = types.SimpleNamespace(current_device=lambda: 0)
        fake_torch.nn = types.SimpleNamespace(Module=object)
        fake_torch.empty = lambda shape, dtype="float32", device=None: _FakeTensor(
            np.zeros(shape, dtype=_FAKE_NP_DTYPE_MAP[dtype]), dtype=dtype, device=device
        )
        fake_torch.zeros = fake_torch.empty
        fake_torch.from_numpy = lambda arr: _FakeTensor(arr, dtype=str(arr.dtype))
        fake_torch.cat = lambda ts, dim=-1: _FakeTensor(
            np.concatenate([t._arr for t in ts], axis=dim), dtype=ts[0].dtype, device=ts[0].device
        )

        vllm_cfg = types.SimpleNamespace(
            model_config=types.SimpleNamespace(model=str(dsv_dir)),
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=64),
            load_config=types.SimpleNamespace(load_format="auto"),
        )
        sys.modules["vllm.config"].get_current_vllm_config = lambda: vllm_cfg
        sys.modules["vllm.config"].get_current_vllm_config_or_none = lambda: vllm_cfg
        sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: 0
        sys.modules["vllm.distributed"].get_tensor_model_parallel_world_size = lambda: 2
        sys.modules["vllm.logger"].init_logger = lambda _n: types.SimpleNamespace(
            info=lambda *a, **k: None, info_once=lambda *a, **k: None, warning=lambda *a, **k: None
        )
        sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEConfig = object
        sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEQuantConfig = object
        sys.modules["vllm.model_executor.layers.fused_moe.fused_moe_method_base"].FusedMoEMethodBase = object
        sys.modules["vllm.model_executor.layers.linear"].LinearMethodBase = object

        spec = importlib.util.spec_from_file_location("test_dsv41_fitq2_unfused_mod", str(SERVE_DIR / "dsv41_fitq2_moe.py"))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

        lin_calls: list[tuple[Any, ...]] = []
        mod.set_fitq2_ops_for_testing(
            types.SimpleNamespace(fitq2_linear_a8=lambda *args: lin_calls.append(args))
        )

        class _Layer:
            def __init__(self):
                self.buffers: dict[str, Any] = {}
            def register_buffer(self, k: str, v: Any, persistent: bool = False):
                self.buffers[k] = v
                setattr(self, k, v)
            def parameters(self, recurse: bool = False):
                return []

        with fl.Fitq2Checkpoint(dsv_dir) as ckpt:
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.0.ffn.shared_experts.gate_up_proj") == (
                "layers.0.ffn.shared_experts.w1.weight",
                "layers.0.ffn.shared_experts.w3.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.0.ffn.shared_experts.down_proj") == (
                "layers.0.ffn.shared_experts.w2.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.0.attn.fused_wqa_wkv") == (
                "layers.0.attn.wq_a.weight",
                "layers.0.attn.wkv.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.0.attn.compressor.fused_wkv_wgate") == (
                "layers.0.attn.compressor.wkv.weight",
                "layers.0.attn.compressor.wgate.weight",
            )

        # Exact compressor pair -> returns None (handled by UnquantizedLinearMethod)
        assert mod.maybe_fitq2_linear_method("model.layers.0.attn.compressor.fused_wkv_wgate", model_dir=dsv_dir) is None

        # 1. shared_experts.gate_up_proj in auto mode -> BF16 weight matching reader2 [w1[:128]; w3[:128]]
        sh_bf = mod.maybe_fitq2_linear_method("model.layers.0.ffn.shared_experts.gate_up_proj", model_dir=dsv_dir)
        assert sh_bf is not None and sh_bf.linear_mode == "bf16"
        l_sh_bf = _Layer()
        sh_bf.create_weights(l_sh_bf, 256, [128, 128], 256, 512, "bfloat16")
        sh_bf.process_weights_after_loading(l_sh_bf)
        _, _, ref_w1 = ref_dsv.decode("layers.0.ffn.shared_experts.w1.weight")
        _, _, ref_w3 = ref_dsv.decode("layers.0.ffn.shared_experts.w3.weight")
        np.testing.assert_allclose(l_sh_bf.weight.numpy(), np.concatenate([ref_w1[:128], ref_w3[:128]], axis=0), rtol=1e-6, atol=1e-6)

        # 2. shared_experts.gate_up_proj in forced a8 mode -> COALESCES into ONE fitq2_linear_a8 launch!
        sh_a8 = mod.maybe_fitq2_linear_method("model.layers.0.ffn.shared_experts.gate_up_proj", linear_mode="a8", model_dir=dsv_dir)
        assert sh_a8 is not None and sh_a8.linear_mode == "a8"
        l_sh_a8 = _Layer()
        sh_a8.create_weights(l_sh_a8, 256, [128, 128], 256, 512, "bfloat16")
        sh_a8.process_weights_after_loading(l_sh_a8)
        assert sh_a8._coalesced_parts is True and sh_a8._part_specs == []
        y_sh = sh_a8.apply(l_sh_a8, _FakeTensor(np.zeros((2, 256), dtype=np.float32), dtype="bfloat16"))
        assert y_sh.shape == (2, 256) and len(lin_calls) == 1

        # 3. attn.fused_wqa_wkv (distinct sign_in!) in auto/a8 mode -> 2-launch multi-part path!
        wqa_a8 = mod.maybe_fitq2_linear_method("model.layers.0.attn.fused_wqa_wkv", model_dir=dsv_dir)
        assert wqa_a8 is not None and wqa_a8.linear_mode == "a8"
        l_wqa = _Layer()
        wqa_a8.create_weights(l_wqa, 256, [128, 128], 256, 256, "bfloat16")  # replicated (disable_tp=True)
        wqa_a8.process_weights_after_loading(l_wqa)
        assert wqa_a8.resolved_sharding == "none" and len(wqa_a8._part_specs) == 2
        y_wqa = wqa_a8.apply(l_wqa, _FakeTensor(np.zeros((3, 256), dtype=np.float32), dtype="bfloat16"))
        assert y_wqa.shape == (3, 256) and len(lin_calls) == 3  # 1 prior + 2 sub-launches

        # 4. attn.wo_a -> ALWAYS bf16 even when linear_mode="a8" is requested!
        woa = mod.maybe_fitq2_linear_method("model.layers.0.attn.wo_a", linear_mode="a8", model_dir=dsv_dir)
        assert woa is not None and woa.linear_mode == "bf16"
        l_woa = _Layer()
        woa.create_weights(l_woa, 128, [128], 128, 256, "bfloat16")
        woa.process_weights_after_loading(l_woa)
        _, _, ref_woa = ref_dsv.decode("layers.0.attn.wo_a.weight")
        np.testing.assert_allclose(l_woa.weight.numpy(), ref_woa[:128], rtol=1e-6, atol=1e-6)

        # 5. iter_fitq2_safetensors_shard: exact FP8+E8M0 Engram sentinel (companion .scale skipped!),
        #    int8row embed.weight decoded, plain8 head.weight decoded, exact compressor yielded!
        yielded = dict(mod.iter_fitq2_safetensors_shard(st_path, disk_engram_offload=True))
        assert set(yielded.keys()) == {
            "layers.0.attn.compressor.wkv.weight",
            "layers.0.attn.compressor.wgate.weight",
            "embed.weight",
            "head.weight",
            "layers.1.engram.embed.weight",
            "layers.1.engram.embed.scale",
        }
        # Exact FP8+E8M0 Engram sentinel binds & reads bit-exact rows!
        spec_eng = getattr(yielded["layers.1.engram.embed.weight"], "_fitq2_engram_table_spec")
        assert spec_eng.kind == "exact" and spec_eng.scale_dtype == "U8" and spec_eng.scale_shape == (8, 2)
        eng_reader = mod.create_fitq2_engram_reader(spec_eng)
        try:
            got_e = eng_reader.lookup_rows([0, 5, -1])
            exp_e = (fl._FP8_E4M3FN_LUT[eng_u8].reshape(8, 2, 32) * fl._E8M0_LUT[eng_sc][:, :, None]).reshape(8, 64)
            np.testing.assert_array_equal(got_e[0], exp_e[0])
            np.testing.assert_array_equal(got_e[1], exp_e[5])
            np.testing.assert_array_equal(got_e[2], np.zeros(64, dtype=np.float32))
        finally:
            eng_reader.close()

        # Decoded embed.weight & head.weight match reader2!
        _, ref_emb, _ = ref_dsv.decode("embed.weight")
        _, _, ref_head = ref_dsv.decode("head.weight")
        np.testing.assert_allclose(yielded["embed.weight"].numpy(), ref_emb, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(yielded["head.weight"].numpy(), ref_head, rtol=1e-5, atol=1e-5)

        mod.reset_fitq2_runtime_caches()
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


# ---------------------------------------------------------------------------
# 11. serve/patch_vllm_sm80_fixes.py lifecycle & core logic of all 5 PR fixes
# ---------------------------------------------------------------------------

def test_patch_vllm_sm80_fixes_lifecycle_and_core_semantics(tmp_path: Path):
    sm80_path = SERVE_DIR / "patch_vllm_sm80_fixes.py"
    fitq2_path = SERVE_DIR / "patch_fitq2_vllm.py"
    ast.parse(sm80_path.read_text(encoding="utf-8"), filename=str(sm80_path))

    s_spec = importlib.util.spec_from_file_location("test_patch_sm80_mod", str(sm80_path))
    f_spec = importlib.util.spec_from_file_location("test_patch_fitq2_check_mod", str(fitq2_path))
    assert s_spec is not None and s_spec.loader is not None
    assert f_spec is not None and f_spec.loader is not None
    smod = importlib.util.module_from_spec(s_spec)
    fmod = importlib.util.module_from_spec(f_spec)
    sys.modules[s_spec.name] = smod
    sys.modules[f_spec.name] = fmod
    try:
        s_spec.loader.exec_module(smod)
        f_spec.loader.exec_module(fmod)

        assert len(smod.PATCHES) == 7
        prs = {p.pr for p in smod.PATCHES}
        assert prs == {"#73388", "#74126", "#74588", "#77451", "#70550"}
        # Orthogonal to patch_fitq2_vllm.py: zero overlapping vLLM files!
        assert {p.target for p in smod.PATCHES}.isdisjoint({p.target for p in fmod.PATCHES})

        vroot = tmp_path / "fake_vllm_sm80"
        fixtures = {
            "v1/attention/backends/mla/compressor_utils.py": (
                "def kernel():\n"
                "    if True:\n"
                "        if True:\n"
                "            block_numbers = tl.load(\n"
                "                block_table_ptr + batch_idx * block_table_stride + block_ids,\n"
                "                mask=mask & is_valid,\n"
                "            )\n"
                "            slot_ids = block_numbers.to(tl.int64) * block_size + (\n"
                "                pos_after_compress % block_size\n"
                "            )\n"
                "\n"
                "            # NOTE\n"
                "            slot_ids = tl.where(is_valid, slot_ids, PAD_ID)\n"
            ),
            "utils/torch_utils.py": (
                "import array\n"
                "import contextlib\n"
                "import os\n"
                "import torch\n"
                "\n"
                "def current_stream():\n"
                "    return _current_stream_tls.value\n"
                "\n"
                "\n"
                "# Global auxiliary stream for running operations in background streams.\n"
                "# We have single global auxiliary stream to avoid an explosion of streams\n"
                "# for every layer (and make profiling look sane).\n"
                "#\n"
                "# aux_stream() is currently used for:\n"
                "#   - MoE shared_expert overlap with router\n"
                "_aux_stream: torch.cuda.Stream | None = None\n"
                "\n"
                "\n"
                "def aux_stream() -> torch.cuda.Stream | None:\n"
                '    """Ensures aux_stream is initialized only once."""\n'
                "    global _aux_stream\n"
                "\n"
                "    from vllm.platforms import current_platform\n"
                "\n"
                "    if _aux_stream is None and current_platform.is_cuda_alike():\n"
                "        _aux_stream = torch.cuda.Stream()\n"
                "\n"
                "    return _aux_stream\n"
            ),
            "v1/attention/backends/mla/index_group.py": (
                "from vllm.utils.torch_utils import current_stream\n"
                "\n"
                "class G:\n"
                "    def register_layer(self):\n"
                "        if self.prefill_stream is None:\n"
                "            self.prefill_stream = torch.Stream(device=self.logical_topk_indices.device)\n"
                "    def build(self):\n"
                "        if True:\n"
                "            self.current_group = group_cls(\n"
                "                side_stream=torch.Stream(device=self.logical_topk_indices.device),\n"
                "            )\n"
            ),
            "v1/worker/gpu/spec_decode/rejection_sampler_utils.py": (
                "@triton.jit\n"
                "def _compute_max_and_sumexp(logits):\n"
                "    max = tl.max(logits, axis=0)\n"
                "    sumexp = tl.where(\n"
                '        max > float("-inf"),\n'
                "        tl.sum(tl.exp(logits - max)),\n"
                "        0.0,\n"
                "    )\n"
                "    return max, sumexp\n"
                "\n"
                "def _compute_cumulative_log_p_kernel():\n"
                "    if True:\n"
                "        if True:\n"
                "            log_p = tl.minimum(log_p + (target_logprob - draft_logprob), 0.0)\n"
                "        tl.store(cumulative_log_p_ptr + logit_idx, log_p)\n"
                "\n"
                "def _compute_local_residual_mass_kernel():\n"
                "    m_b = tl.exp(target_log_probs)\n"
                "    m_s = tl.exp(draft_log_probs)\n"
                "    partial = tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0)\n"
                "\n"
                "def _rejection_kernel():\n"
                "    if True:\n"
                "        if True:\n"
                "            if True:\n"
                "                if True:\n"
                "                    denom = residual_mass + 1.0 - prefix_joint_ratio\n"
                "                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)\n"
                "\n"
                "def _resample_kernel():\n"
                "    if False:\n"
                "        pass\n"
                "    elif HAS_DRAFT_LOGITS:\n"
                "        # draft_logits is stored pre-temperature, so apply scale first.\n"
                "        draft_logits = (\n"
                "            tl.load(\n"
                "                draft_logits_ptr\n"
                "                + tl.maximum(\n"
                "                    draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0\n"
                "                )\n"
                "                * draft_logits_stride_0\n"
                "                + resample_idx * draft_logits_stride_1\n"
                "                + block,\n"
                "                mask=mask,\n"
                '                other=float("-inf"),\n'
                "            ).to(tl.float32)\n"
                "            / temp\n"
                "        )\n"
                "        target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx)\n"
                "        draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx)\n"
                "        target_log_probs = target_logits - target_lse\n"
                "        if USE_BLOCK_VERIFICATION:\n"
                "            # Block residual is:\n"
                "            #   max(p_tau * M_b(x) - M_s(x), 0) / Z.\n"
                "            # Scale the target logprobs by log(p_tau). p_0 = 1, so skip\n"
                "            # shifting when nothing was accepted (tau == 0).\n"
                "            log_p_tau = 0.0\n"
                "            if resample_idx > 0:\n"
                "                log_p_tau = tl.load(cumulative_log_p_ptr + resample_token_idx - 1).to(\n"
                "                    tl.float32\n"
                "                )\n"
                "            target_log_probs += log_p_tau\n"
                "        draft_log_probs = draft_logits - draft_lse\n"
                "        # Compute the residual:\n"
                "        #   r(x) = max(p(x) - q(x), 0)\n"
                "        # Gumbel sampling needs logits, so we compute it in log space:\n"
                "        #   log(r(x)) = log(max(exp(log_p(x)) - exp(log_q(x)), 0))\n"
                "        # The more numerically stable form is:\n"
                "        #   log(max(exp(a) - exp(b), 0)) = a + log(max(1 - exp(b - a), 0))\n"
                "        ratio = tl.exp(draft_log_probs - target_log_probs)\n"
                "        residual_logits = tl.where(\n"
                "            ratio < 1.0,\n"
                "            target_log_probs + tldevice.log1p(-ratio),\n"
                '            float("-inf"),\n'
                "        ).to(tl.float32)\n"
            ),
            "tokenizers/deepseek_v41_encoding.py": (
                "ASSISTANT_SP_TOKEN = '<|Assistant|>'\n"
                "def render_turn(messages, index, wo_eos=False):\n"
                "    role = messages[index].get('role')\n"
                "    is_last = index == len(messages) - 1\n"
                "    prompt = ''\n"
                "    if False:\n"
                "        pass\n"
                "    elif (\n"
                '        messages[index].get("role") in ["user", "developer"]\n'
                '        or (messages[index].get("role") == "system" and index > 0)\n'
                "        # A final assistant message left open by wo_eos is not followed by a turn.\n"
                '        or (is_last and role == "assistant" and not wo_eos)\n'
                "    ):\n"
                "        # Normal generation: append Assistant + thinking token\n"
                "        # (mid-conversation system messages also trigger the assistant header)\n"
                "        prompt += ASSISTANT_SP_TOKEN\n"
                "    return prompt\n"
            ),
            "utils/host_memory.py": (
                "import math\n"
                "import mmap\n"
                "\n"
                "import torch\n"
                "\n"
                "from vllm.logger import init_logger\n"
                "\n"
                "def pin_tensor(tensor: torch.Tensor) -> None:\n"
                '    """Register one CPU range, bypassing the caching host allocator\'s rounding."""\n'
                "    err = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), tensor.nbytes, 0)\n"
                "    if err.value != 0:\n"
                '        raise RuntimeError(f"cudaHostRegister failed: {err}")\n'
                "\n"
                "\n"
                "def unpin_tensor(tensor: torch.Tensor) -> None:\n"
                '    """Unregister exactly the range passed to pin_tensor."""\n'
                "    cudart = torch.cuda.cudart()\n"
                "    err = cudart.cudaHostUnregister(tensor.data_ptr())\n"
                "    if err.value != 0:\n"
                "        cudart.cudaGetLastError()\n"
                '        raise RuntimeError(f"cudaHostUnregister failed (code={err.value}).")\n'
            ),
            "models/deepseek_v41/common/engram.py": (
                "from vllm.utils.cpu_resource_utils import get_available_memory\n"
                "from vllm.utils.platform_utils import is_uva_available\n"
                "\n"
                "class DPSharedEngramStorage:\n"
                "    def share(self):\n"
                "        if True:\n"
                "            if True:\n"
                "                result = torch.cuda.cudart().cudaHostRegister(pointer, num_bytes, 0)\n"
                "                if result.value != 0:\n"
                '                    raise RuntimeError(f"cudaHostRegister failed: {result}")\n'
                "    @staticmethod\n"
                "    def _unregister(mapping, pointer):\n"
                "        result = torch.cuda.cudart().cudaHostUnregister(pointer)\n"
                "        if result.value != 0:\n"
                '            logger.warning("Engram cudaHostUnregister failed: %s", result)\n'
                "\n"
                "def _allocate_huge_page_storage(num_bytes):\n"
                "    result = torch.cuda.cudart().cudaHostRegister(pointer, num_bytes, 0)\n"
                "    if result.value != 0:\n"
                "        logger.warning(\n"
                '            "Engram cudaHostRegister failed (%s); using pinned memory.", result\n'
                "        )\n"
            ),
        }
        for rel, content in fixtures.items():
            p = vroot / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

        # 1. Without --force, mismatched sha256 fails loudly and mutates nothing
        assert smod.main(["--apply", "--vllm-root", str(vroot)]) == 1
        assert smod.MARKER not in (vroot / smod.PATCHES[0].target).read_text(encoding="utf-8")

        # 2. --apply --force + --check --force + idempotent re-apply
        assert smod.main(["--apply", "--force", "--vllm-root", str(vroot)]) == 0
        assert smod.main(["--check", "--force", "--vllm-root", str(vroot)]) == 0
        assert smod.main(["--apply", "--force", "--vllm-root", str(vroot)]) == 0
        assert smod.main(["--check", "--force", "--vllm-root", str(vroot)]) == 0

        # 3. Core semantics check for PR #77451 (patched render_turn executed directly!)
        enc_ns: dict[str, Any] = {}
        exec((vroot / "tokenizers/deepseek_v41_encoding.py").read_text(encoding="utf-8"), enc_ns)
        rt = enc_ns["render_turn"]
        assert rt([{"role": "system"}], 0) == "<|Assistant|>"  # system-only trailing
        assert rt([{"role": "system"}, {"role": "assistant"}], 0) == "<|Assistant|>"  # leading system before assistant
        assert rt([{"role": "system"}, {"role": "user"}], 0) == ""  # normal system before user -> no header!
        assert rt([{"role": "user"}, {"role": "system"}], 1) == "<|Assistant|>"  # mid-conversation system

        # 4. Core semantics check for PR #70550 (patched register_host_range / unregister_host_range!)
        hm_src = (vroot / "utils/host_memory.py").read_text(encoding="utf-8")
        hm_src_exec = hm_src.replace("import torch\n", "").replace("from vllm.logger import init_logger\n", "")
        hm_ns: dict[str, Any] = {"torch": types.SimpleNamespace(Tensor=object)}
        exec(hm_src_exec, hm_ns)
        drained: list[str] = []

        class _FakeCudart:
            def __init__(self, rc: int):
                self.rc = rc
            def cudaHostRegister(self, ptr, nb, flags):
                return self.rc
            def cudaHostUnregister(self, ptr):
                return self.rc
            def cudaGetLastError(self):
                drained.append("drained")
                return self.rc
            def cudaGetErrorString(self, err):
                return "cudaErrorHostMemoryAlreadyRegistered"

        hm_ns["_cudart"] = lambda: _FakeCudart(712)
        assert hm_ns["register_host_range"](0x1000, 4096) == 712
        assert drained == ["drained"]
        assert "712" in hm_ns["host_error_text"](712)
        assert hm_ns["unregister_host_range"](0x1000) == 712
        assert len(drained) == 2
        hm_ns["_cudart"] = lambda: _FakeCudart(0)
        assert hm_ns["register_host_range"](0x1000, 4096) == 0
        assert len(drained) == 2  # success must NOT call cudaGetLastError

        # 5. Core semantics check for PR #73388 & #74588 math invariants
        # #73388: block 0 maps to PAD_ID (-1) even when is_valid is True
        block_numbers = np.array([0, 0, 5, 5], dtype=np.int32)
        is_valid = np.array([True, True, True, False])
        slots = block_numbers.astype(np.int64) * 4 + np.array([0, 1, 0, 1])
        got_slots = np.where(is_valid & (block_numbers != 0), slots, -1)
        assert got_slots.tolist() == [-1, -1, 20, -1]

        # #74588: NaN log_ratio -> -inf (never 0.0 via minNum), NaN draft_log_probs -> 0.0, NaN residual -> h=0.0
        log_ratio = np.array([np.nan, -0.5, 0.2], dtype=np.float32)
        log_p = np.where(log_ratio == log_ratio, np.minimum(log_ratio, 0.0), -np.inf)
        assert np.isneginf(log_p[0]) and log_p[1] == -0.5 and log_p[2] == 0.0
        res_mass = np.array([np.nan, 0.4], dtype=np.float32)
        pjr = np.array([1.0, 0.8], dtype=np.float32)
        denom = res_mass + 1.0 - pjr
        is_nan = (res_mass != res_mass) | (pjr != pjr)
        h = np.where(is_nan, 0.0, np.where(denom > 0.0, res_mass / denom, 1.0))
        assert h[0] == 0.0 and np.isclose(h[1], 0.4 / 0.6)

        # 6. --revert --force restores all 7 files byte-identically
        assert smod.main(["--revert", "--force", "--vllm-root", str(vroot)]) == 0
        for rel, orig in fixtures.items():
            assert (vroot / rel).read_text(encoding="utf-8") == orig
            assert not (vroot / rel).with_name(Path(rel).name + smod.BACKUP_SUFFIX).exists()

        # 7. Missing anchor in final file fails atomically without mutating earlier files
        (vroot / smod.PATCHES[-1].target).write_text("# missing anchor\n", encoding="utf-8")
        assert smod.main(["--apply", "--force", "--vllm-root", str(vroot)]) == 1
        assert (vroot / smod.PATCHES[0].target).read_text(encoding="utf-8") == fixtures[smod.PATCHES[0].target]
    finally:
        sys.modules.pop("test_patch_sm80_mod", None)
        sys.modules.pop("test_patch_fitq2_check_mod", None)


# ---------------------------------------------------------------------------
# 12. P0-3, P0-4, P0-5, P1-2, P1-7, P1-8 serving integration tests
# ---------------------------------------------------------------------------

def _load_dsv41_fitq2_moe_with_fake_vllm(
    model_dir: Path,
    *,
    load_format: str = "auto",
    extra_load_cfg: dict[str, Any] | None = None,
    tp_rank: int = 0,
    tp_size: int = 2,
    num_hidden_layers: int | None = None,
    mod_name: str = "test_dsv41_fitq2_p0_mod",
):
    """Helper mounting lightweight CPU-only torch/vllm stubs around ``serve/dsv41_fitq2_moe.py``."""
    stub_names = [
        "torch",
        "torch.nn",
        "vllm",
        "vllm.config",
        "vllm.distributed",
        "vllm.logger",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.base_config",
        mod_name,
    ]
    saved = {n: sys.modules.get(n) for n in stub_names}
    for n in stub_names:
        if n != mod_name:
            sys.modules[n] = types.ModuleType(n)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray, dtype: str = "float32", device: str = "cpu", pinned: bool = False):
            self._arr = np.asarray(arr)
            self.dtype = dtype
            self.device = types.SimpleNamespace(type=device.split(":")[0], index=0)
            self._pinned = bool(pinned)

        @property
        def shape(self):
            return self._arr.shape

        @property
        def nbytes(self):
            return self._arr.nbytes

        def numel(self):
            return self._arr.size

        def is_contiguous(self):
            return self._arr.flags["C_CONTIGUOUS"]

        def is_pinned(self):
            return self._pinned

        def contiguous(self):
            return _FakeTensor(np.ascontiguousarray(self._arr), dtype=self.dtype, device=self.device.type, pinned=self._pinned)

        def to(self, arg: Any, non_blocking: bool = False):
            if isinstance(arg, types.SimpleNamespace) or arg in ("cpu", "cuda"):
                dev = arg.type if isinstance(arg, types.SimpleNamespace) else arg
                return _FakeTensor(self._arr.copy(), dtype=self.dtype, device=dev, pinned=self._pinned)
            np_dt = {"float32": np.float32, "bfloat16": np.float32, "int32": np.int32, "int64": np.int64, "uint8": np.uint8}.get(arg, np.float32)
            return _FakeTensor(self._arr.astype(np_dt), dtype=str(arg), device=self.device.type, pinned=self._pinned)

        def view(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], str):
                dt_map = {"uint8": np.uint8, "uint16": np.uint16, "int16": np.int16, "float32": np.float32, "bfloat16": np.uint16, "float16": np.float16}
                return _FakeTensor(self._arr.view(dt_map[shape[0]]), dtype=shape[0], device=self.device.type, pinned=self._pinned)
            return _FakeTensor(self._arr.reshape(shape), dtype=self.dtype, device=self.device.type, pinned=self._pinned)

        def reshape(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], tuple):
                shape = shape[0]
            return _FakeTensor(self._arr.reshape(shape), dtype=self.dtype, device=self.device.type, pinned=self._pinned)

        def zero_(self):
            self._arr.fill(0)
            return self

        def copy_(self, other: "_FakeTensor", non_blocking: bool = False):
            self._arr[...] = other._arr
            return self

        def add_(self, other: "_FakeTensor"):
            self._arr[...] += other._arr
            return self

        def any(self):
            return bool(np.any(self._arr))

        def __ge__(self, v):
            return _FakeTensor(self._arr >= v, dtype="bool", device=self.device.type)

        def __getitem__(self, idx):
            return _FakeTensor(self._arr[idx], dtype=self.dtype, device=self.device.type, pinned=self._pinned)

        def numpy(self):
            return self._arr

    np_dt_map = {
        "bfloat16": np.float32,
        "float32": np.float32,
        "float16": np.float16,
        "float64": np.float64,
        "int32": np.int32,
        "int64": np.int64,
        "uint8": np.uint8,
        "uint16": np.uint16,
        "int16": np.int16,
        "int8": np.int8,
        "bool": np.bool_,
    }

    fake_torch = sys.modules["torch"]
    fake_torch.Tensor = _FakeTensor
    fake_torch.nn = sys.modules["torch.nn"]
    fake_torch.nn.Module = object
    fake_torch.ops = types.SimpleNamespace()
    fake_torch.cuda = types.SimpleNamespace(current_device=lambda: 0)
    fake_torch.device = lambda dev, idx=0: types.SimpleNamespace(
        type=(dev.type if isinstance(dev, types.SimpleNamespace) else str(dev).split(":")[0]),
        index=idx,
    )
    for dt_name in ("bfloat16", "float32", "float16", "float64", "int32", "int64", "uint8", "uint16", "int16", "int8", "bool"):
        setattr(fake_torch, dt_name, dt_name)
    fake_torch.empty = lambda *shape, dtype="float32", device="cpu", pin_memory=False: _FakeTensor(
        np.zeros(shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape, dtype=np_dt_map[dtype]),
        dtype=dtype,
        device=(device.type if isinstance(device, types.SimpleNamespace) else str(device)),
        pinned=bool(pin_memory),
    )
    fake_torch.empty_like = lambda t: _FakeTensor(np.zeros_like(t._arr), dtype=t.dtype, device=t.device.type)
    fake_torch.zeros = fake_torch.empty
    fake_torch.ones = lambda *shape, dtype="float32", device="cpu": _FakeTensor(
        np.ones(shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape, dtype=np_dt_map[dtype]),
        dtype=dtype,
        device=(device.type if isinstance(device, types.SimpleNamespace) else str(device)),
    )
    fake_torch.full = lambda shape, fill_value, dtype="uint8", device="cpu": _FakeTensor(
        np.full(shape, fill_value, dtype=np_dt_map[dtype]),
        dtype=dtype,
        device=(device.type if isinstance(device, types.SimpleNamespace) else str(device)),
    )
    fake_torch.arange = lambda n, dtype="int32", device="cpu": _FakeTensor(
        np.arange(n, dtype=np_dt_map[dtype]),
        dtype=dtype,
        device=(device.type if isinstance(device, types.SimpleNamespace) else str(device)),
    )
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr, dtype=str(arr.dtype))
    fake_torch.cat = lambda ts, dim=-1: _FakeTensor(
        np.concatenate([t._arr for t in ts], axis=dim), dtype=ts[0].dtype, device=ts[0].device.type
    )

    hf_cfg = types.SimpleNamespace(num_hidden_layers=num_hidden_layers) if num_hidden_layers is not None else None
    vllm_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(model=str(model_dir), hf_config=hf_cfg),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=64),
        load_config=types.SimpleNamespace(
            load_format=load_format,
            model_loader_extra_config=dict(extra_load_cfg or {}),
        ),
    )
    sys.modules["vllm.config"].get_current_vllm_config = lambda: vllm_cfg
    sys.modules["vllm.config"].get_current_vllm_config_or_none = lambda: vllm_cfg
    sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: tp_rank
    sys.modules["vllm.distributed"].get_tensor_model_parallel_world_size = lambda: tp_size
    sys.modules["vllm.logger"].init_logger = lambda _n: types.SimpleNamespace(
        info=lambda *a, **k: None,
        info_once=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        warning_once=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEConfig = object
    sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEQuantConfig = object

    class _BaseMoE:
        def __init__(self, moe):
            self.moe = moe

    sys.modules["vllm.model_executor.layers.fused_moe.fused_moe_method_base"].FusedMoEMethodBase = _BaseMoE
    sys.modules["vllm.model_executor.layers.linear"].LinearMethodBase = object

    class _QuantBase:
        def __init__(self):
            self.packed_modules_mapping = {}

    sys.modules["vllm.model_executor.layers.quantization.base_config"].QuantizationConfig = _QuantBase
    sys.modules["vllm.model_executor.layers.fused_moe"].RoutedExperts = type("RoutedExperts", (), {})
    sys.modules["vllm.model_executor.layers.fused_moe"].UnquantizedFusedMoEMethod = type("UnquantizedFusedMoEMethod", (), {})
    sys.modules["vllm.model_executor.layers.linear"].LinearBase = type("LinearBase", (), {})
    sys.modules["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {})

    spec = importlib.util.spec_from_file_location(mod_name, str(SERVE_DIR / "dsv41_fitq2_moe.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod, fake_torch, vllm_cfg, saved


def _restore_sys_modules(saved: dict[str, Any]) -> None:
    for n, m in saved.items():
        if m is None:
            sys.modules.pop(n, None)
        else:
            sys.modules[n] = m


def test_vision_dequant_fq6_plain8_int8row_and_exact_passthrough(tmp_path: Path):
    """P0-3: verify --vision fq6 / plain8 / int8row dequantize cleanly and exact passes through."""
    ckpt_dir = tmp_path / "vision_ckpt"
    ckpt_dir.mkdir()
    rng = np.random.default_rng(303)

    entries: list[tuple[str, str, list[int], bytes]] = []
    tensors: dict[str, dict[str, Any]] = {}
    tensor_sha: dict[str, str] = {}
    weight_map: dict[str, str] = {}
    shard_file = "model.safetensors"

    def _add(name: str, rec: dict[str, Any], parts_data: dict[str, tuple[str, list[int], bytes]]):
        r = dict(rec, shard=0, parts={})
        h = hashlib.sha256()
        for pn in sorted(parts_data):
            st_k, dt, sh, raw = parts_data[pn]
            r["parts"][pn] = st_k
            entries.append((st_k, dt, sh, raw))
            weight_map[st_k] = shard_file
            h.update(raw)
        tensors[name] = r
        tensor_sha[name] = h.hexdigest()

    # Shared vision sign_in for K=256 (rot_in=128)
    si_u32 = rng.integers(0, 1 << 32, size=8, dtype=np.uint64).astype("<u4")
    _add(
        "VISION.in.aligner.w1",
        {"kind": "signs", "shape": [256], "layer": -1, "role": "signs", "n": 256, "block": 128},
        {"bits": ("VISION.in.aligner.w1.signs", "U32", [8], si_u32.tobytes())},
    )

    # 1. packed fq6 vision linear (matches dsv41_2p60 --vision fq6)
    ct6 = fl.fitq2_code_spec("fq6")
    st_fq6 = rng.integers(0, 1 << 32, size=(16, 8, ct6.W), dtype=np.uint64).astype("<u4")  # N=128, K=256
    sr_fq6 = rng.uniform(0.05, 0.3, size=128).astype("<f4")
    _add(
        "aligner.w1.weight",
        {
            "kind": "packed",
            "shape": [128, 256],
            "layer": -1,
            "role": "vision",
            "code": "fq6",
            "unit": ct6.default_unit,
            "effort": "standard",
            "tile_order": "input_major",
            "rot_in": 128,
            "rot_out": 1,
            "sign_in": "VISION.in.aligner.w1",
        },
        {
            "streams": ("aligner.w1.weight.streams", "U32", [16, 8, ct6.W], st_fq6.tobytes()),
            "s_row": ("aligner.w1.weight.s_row", "F32", [128], sr_fq6.tobytes()),
        },
    )

    # 2. plain8 vision linear
    q_p8 = rng.integers(10, 245, size=(64, 256), dtype=np.uint8)
    sr_p8 = rng.uniform(0.05, 0.3, size=64).astype("<f4")
    _add(
        "vision.blocks.0.attn.wo.weight",
        {
            "kind": "plain8",
            "shape": [64, 256],
            "layer": -1,
            "role": "vision",
            "rot_in": 128,
            "rot_out": 1,
            "sign_in": "VISION.in.aligner.w1",
        },
        {
            "u8": ("vision.blocks.0.attn.wo.weight.q", "U8", [64, 256], q_p8.tobytes()),
            "s_row": ("vision.blocks.0.attn.wo.weight.s_row", "F32", [64], sr_p8.tobytes()),
        },
    )

    # 3. int8row vision table (e.g. positional embedding)
    q_i8 = rng.integers(10, 245, size=(16, 32), dtype=np.uint8)
    sc_i8 = rng.uniform(0.05, 0.25, size=16).astype("<f2")
    _add(
        "vision.pos_embed.weight",
        {"kind": "int8row", "shape": [16, 32], "layer": -1, "role": "vision"},
        {
            "u8": ("vision.pos_embed.weight.q", "U8", [16, 32], q_i8.tobytes()),
            "scale": ("vision.pos_embed.weight.scales", "F16", [16], sc_i8.tobytes()),
        },
    )

    # 4. exact BF16 vision tensor (passes straight through under VISION_MODE="exact")
    ex_u16 = rng.integers(0x3C00, 0x4200, size=(32, 32), dtype=np.uint16).astype("<u2")
    _add(
        "vision.patch_embed.proj.weight",
        {"kind": "exact", "shape": [32, 32], "layer": -1, "role": "vision", "dtype": "BF16"},
        {"data": ("vision.patch_embed.proj.weight", "BF16", [32, 32], ex_u16.tobytes())},
    )

    st_path = ckpt_dir / shard_file
    sh_meta = _write_fitq2_shard(st_path, entries)
    doc = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "snapshot": "2.0",
            "partial": None,
            "a8_block_size": 128,
            "names": {"layers": "layers.", "experts": "ffn.experts", "embedding": "embed.weight", "head": "head.weight"},
            "shards": [sh_meta],
            "tensor_sha256": tensor_sha,
            "weights_sha256": fl.logical_weights_sha256_v2(tensor_sha, tensors),
            "signature": "0" * 64,
        },
        "tensors": tensors,
    }
    (ckpt_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    ref_f = ref_read.FitqFile(ckpt_dir)
    mod, _ft, _cfg, saved = _load_dsv41_fitq2_moe_with_fake_vllm(ckpt_dir, mod_name="test_vision_dequant_mod")
    try:
        yielded = dict(mod.iter_fitq2_safetensors_shard(st_path))
        assert set(yielded.keys()) == {
            "aligner.w1.weight",
            "vision.blocks.0.attn.wo.weight",
            "vision.pos_embed.weight",
            "vision.patch_embed.proj.weight",
        }
        _, _, ref_aligner = ref_f.decode("aligner.w1.weight")
        _, _, ref_wo = ref_f.decode("vision.blocks.0.attn.wo.weight")
        _, ref_pos, _ = ref_f.decode("vision.pos_embed.weight")
        np.testing.assert_allclose(yielded["aligner.w1.weight"].numpy(), ref_aligner, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(yielded["vision.blocks.0.attn.wo.weight"].numpy(), ref_wo, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(yielded["vision.pos_embed.weight"].numpy(), ref_pos, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(yielded["vision.patch_embed.proj.weight"].numpy(), ex_u16)

        # With dequant_vision=False, only exact vision passes through!
        yielded_exact_only = dict(mod.iter_fitq2_safetensors_shard(st_path, dequant_vision=False))
        assert set(yielded_exact_only.keys()) == {"vision.patch_embed.proj.weight"}
        mod.reset_fitq2_runtime_caches()
    finally:
        _restore_sys_modules(saved)


def test_dspark_mtp_layer_mapping_and_fused_unfused_expert_packing(tmp_path: Path):
    """P0-4: model.layers.{40+s}.* -> mtp.{s}.*, main_proj, context_wkv_proj, fused & unfused MTP MoE."""
    ckpt_dir = tmp_path / "mtp_ckpt"
    ckpt_dir.mkdir()
    rng = np.random.default_rng(404)
    D, I_full = 256, 256

    entries: list[tuple[str, str, list[int], bytes]] = []
    tensors: dict[str, dict[str, Any]] = {}
    tensor_sha: dict[str, str] = {}
    weight_map: dict[str, str] = {}
    shard_file = "model.safetensors"

    def _add(name: str, rec: dict[str, Any], parts_data: dict[str, tuple[str, list[int], bytes]]):
        r = dict(rec, shard=0, parts={})
        h = hashlib.sha256()
        for pn in sorted(parts_data):
            st_k, dt, sh, raw = parts_data[pn]
            r["parts"][pn] = st_k
            entries.append((st_k, dt, sh, raw))
            weight_map[st_k] = shard_file
            h.update(raw)
        tensors[name] = r
        tensor_sha[name] = h.hexdigest()

    def _add_signs(name: str, n: int, block: int, layer: int = -1):
        nw = (n + 31) // 32
        w = rng.integers(0, 1 << 32, size=nw, dtype=np.uint64).astype("<u4")
        _add(
            name,
            {"kind": "signs", "shape": [n], "layer": layer, "role": "signs", "n": n, "block": block},
            {"bits": (f"{name}.signs", "U32", [nw], w.tobytes())},
        )

    def _add_packed(name: str, N: int, K: int, code: str, role: str, layer: int, sign_in: str, rot_in: int = 128, rot_out: int = 128):
        ct = fl.fitq2_code_spec(code)
        st = rng.integers(0, 1 << 32, size=(K // 16, N // 16, ct.W), dtype=np.uint64).astype("<u4")
        sr = rng.uniform(0.05, 0.3, size=N).astype("<f4")
        parts: dict[str, tuple[str, list[int], bytes]] = {
            "streams": (f"{name}.streams", "U32", [K // 16, N // 16, ct.W], st.tobytes()),
            "s_row": (f"{name}.s_row", "F32", [N], sr.tobytes()),
        }
        if rot_out > 1:
            osw = rng.integers(0, 1 << 32, size=(N + 31) // 32, dtype=np.uint64).astype("<u4")
            parts["out_signs"] = (f"{name}.out_signs", "U32", [(N + 31) // 32], osw.tobytes())
        _add(
            name,
            {
                "kind": "packed",
                "shape": [N, K],
                "layer": layer,
                "role": role,
                "code": code,
                "unit": ct.default_unit,
                "effort": "standard",
                "tile_order": "input_major",
                "rot_in": rot_in,
                "rot_out": rot_out,
                "sign_in": sign_in,
            },
            parts,
        )

    # Backbone layers 0..1 (num_main_layers == 2; so vLLM MTP layers are layers.2 and layers.3!)
    _add_signs("L0.in.ffn", D, 128, layer=0)
    _add_signs("L1.in.ffn", D, 128, layer=1)
    _add_packed("layers.0.ffn.experts.0.gate_up", 2 * I_full, D, "fq3", "experts", 0, "L0.in.ffn")
    _add_packed("layers.0.ffn.experts.0.down", D, I_full, "fq3", "experts", 0, "L0.in.ffn")
    _add_packed("layers.1.ffn.experts.0.gate_up", 2 * I_full, D, "fq3", "experts", 1, "L1.in.ffn")
    _add_packed("layers.1.ffn.experts.0.down", D, I_full, "fq3", "experts", 1, "L1.in.ffn")

    # MTP stage 0 (fused gate_up/down) + MTP stage 1 (unfused w1/w3/w2) + main_proj + wkv + shared_experts + heads
    _add_signs("MTP.in.D", D, 128)
    _add_signs("MTP.in.main", 3 * D, 128)
    _add_packed("mtp.0.main_proj.weight", D, 3 * D, "fq6", "mtp", -1, "MTP.in.main", rot_in=128, rot_out=1)
    for st in (0, 1):
        _add_packed(f"mtp.{st}.attn.wq_a.weight", 128, D, "fq6", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=128)
        _add_packed(f"mtp.{st}.attn.wkv.weight", 128, D, "fq6", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=128)
        _add_packed(f"mtp.{st}.ffn.shared_experts.w1.weight", I_full, D, "fq4", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=128)
        _add_packed(f"mtp.{st}.ffn.shared_experts.w3.weight", I_full, D, "fq4", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=128)
        _add_packed(f"mtp.{st}.ffn.shared_experts.w2.weight", D, I_full, "fq4", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=128)
    _add_signs("MTP.in.woa", 256, 128)
    _add_packed("mtp.0.attn.wo_a.weight", 256, 256, "fq6", "mtp", -1, "MTP.in.woa", rot_in=128, rot_out=128)
    _add_packed("mtp.1.attn.wo_a.weight", 256, 256, "fq6", "mtp", -1, "MTP.in.woa", rot_in=128, rot_out=128)
    _add_packed("mtp.0.engram.wkv.weight", 256, D, "fq6", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=128)

    # MTP stage 0: 2 fused experts (gate_up + down)
    for eid, code in ((0, "fq6"), (1, "fq4")):
        _add_packed(f"mtp.0.ffn.experts.{eid}.gate_up", 2 * I_full, D, code, "mtp", -1, "MTP.in.D")
        _add_packed(f"mtp.0.ffn.experts.{eid}.down", D, I_full, code, "mtp", -1, "MTP.in.D")

    # MTP stage 1: 2 unfused experts (w1 + w3 + w2, matching DeepSeek-V4.1 checkpoint layout)
    for eid, code in ((0, "fq6"), (1, "fq5")):
        _add_packed(f"mtp.1.ffn.experts.{eid}.w1.weight", I_full, D, code, "mtp", -1, "MTP.in.D")
        _add_packed(f"mtp.1.ffn.experts.{eid}.w3.weight", I_full, D, code, "mtp", -1, "MTP.in.D")
        _add_packed(f"mtp.1.ffn.experts.{eid}.w2.weight", D, I_full, code, "mtp", -1, "MTP.in.D")

    # Unquantized-module MTP heads (markov_head & confidence_head) stored as packed fq6
    _add_packed("mtp.1.markov_head.embed.weight", 64, 256, "fq6", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=1)
    _add_packed("mtp.1.confidence_head.proj.weight", 16, 256, "fq6", "mtp", -1, "MTP.in.D", rot_in=128, rot_out=1)

    st_path = ckpt_dir / shard_file
    sh_meta = _write_fitq2_shard(st_path, entries)
    doc = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "snapshot": "2.0",
            "partial": None,
            "a8_block_size": 128,
            "names": {"layers": "layers.", "experts": "ffn.experts", "embedding": "embed.weight", "head": "head.weight"},
            "shards": [sh_meta],
            "tensor_sha256": tensor_sha,
            "weights_sha256": fl.logical_weights_sha256_v2(tensor_sha, tensors),
            "signature": "0" * 64,
        },
        "tensors": tensors,
    }
    (ckpt_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    ref_f = ref_read.FitqFile(ckpt_dir)
    with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:
        assert ckpt.num_main_layers() == 2
        assert ckpt.list_mtp_stages() == [0, 1]
        assert ckpt.discover_mtp_experts(0) == {
            0: ("mtp.0.ffn.experts.0.gate_up", "mtp.0.ffn.experts.0.down"),
            1: ("mtp.0.ffn.experts.1.gate_up", "mtp.0.ffn.experts.1.down"),
        }
        assert ckpt.discover_mtp_experts(1) == {
            0: ("mtp.1.ffn.experts.0.w1.weight", "mtp.1.ffn.experts.0.w3.weight", "mtp.1.ffn.experts.0.w2.weight"),
            1: ("mtp.1.ffn.experts.1.w1.weight", "mtp.1.ffn.experts.1.w3.weight", "mtp.1.ffn.experts.1.w2.weight"),
        }

        # Verify TP=2 packing of BOTH fused stage-0 and unfused stage-1 matches reader2 oracle!
        for st_idx, is_unfused in ((0, False), (1, True)):
            p0 = ckpt.pack_mtp_moe_layer(st_idx, tp_rank=0, tp_size=2, virtual_layer_idx=2 + st_idx)
            p1 = ckpt.pack_mtp_moe_layer(st_idx, tp_rank=1, tp_size=2, virtual_layer_idx=2 + st_idx)
            assert p0.layer_idx == 2 + st_idx and p0.inter_local == I_full // 2
            I_loc = I_full // 2
            for e_local, eid in enumerate(p0.expert_ids):
                gu_cid = int(p0.expert_meta_i64[e_local, 0])
                dn_cid = int(p0.expert_meta_i64[e_local, 1])
                gu_code = fl.fitq2_code_spec(gu_cid).name
                dn_code = fl.fitq2_code_spec(dn_cid).name
                gu_w = fl.fitq2_code_words(gu_cid)
                dn_w = fl.fitq2_code_words(dn_cid)
                gu_words = (D // 16) * ((2 * I_loc) // 16) * gu_w
                dn_words = (I_loc // 16) * (D // 16) * dn_w

                def _dec_gu(pk):
                    off = int(pk.expert_meta_i64[e_local, 2])
                    soff = int(pk.expert_meta_i64[e_local, 4])
                    _, orig = _decode_input_major_packed(
                        pk.gu_streams_i32[off : off + gu_words],
                        pk.gu_srow_f32[soff : soff + 2 * I_loc],
                        pk.gu_sign_in_i32,
                        pk.gu_out_signs_i32[e_local],
                        code=gu_code,
                        n_rows=2 * I_loc,
                        k_cols=D,
                        rot_in=128,
                        rot_out=128,
                        unit=float(pk.gu_units_f32[e_local]),
                    )
                    return orig

                def _dec_dn(pk):
                    off = int(pk.expert_meta_i64[e_local, 3])
                    soff = int(pk.expert_meta_i64[e_local, 5])
                    si = pk.dn_sign_in_i32 if pk.dn_sign_in_i32.ndim == 1 else pk.dn_sign_in_i32[e_local]
                    _, orig = _decode_input_major_packed(
                        pk.dn_streams_i32[off : off + dn_words],
                        pk.dn_srow_f32[soff : soff + D],
                        si,
                        pk.dn_out_signs_i32[e_local],
                        code=dn_code,
                        n_rows=D,
                        k_cols=I_loc,
                        rot_in=128,
                        rot_out=128,
                        unit=float(pk.dn_units_f32[e_local]),
                    )
                    return orig

                g0 = _dec_gu(p0)
                g1 = _dec_gu(p1)
                d0 = _dec_dn(p0)
                d1 = _dec_dn(p1)
                if not is_unfused:
                    _, _, ref_gu = ref_f.decode(f"mtp.{st_idx}.ffn.experts.{eid}.gate_up")
                    _, _, ref_dn = ref_f.decode(f"mtp.{st_idx}.ffn.experts.{eid}.down")
                else:
                    _, _, ref_w1 = ref_f.decode(f"mtp.{st_idx}.ffn.experts.{eid}.w1.weight")
                    _, _, ref_w3 = ref_f.decode(f"mtp.{st_idx}.ffn.experts.{eid}.w3.weight")
                    ref_gu = np.concatenate([ref_w1, ref_w3], axis=0)
                    _, _, ref_dn = ref_f.decode(f"mtp.{st_idx}.ffn.experts.{eid}.w2.weight")
                recon_gu = np.concatenate([g0[:I_loc], g1[:I_loc], g0[I_loc:], g1[I_loc:]], axis=0)
                recon_dn = np.concatenate([d0, d1], axis=1)
                np.testing.assert_allclose(recon_gu, ref_gu, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(recon_dn, ref_dn, rtol=1e-6, atol=1e-6)

    # Verify vLLM prefix resolution & Fitq2TP2MoEMethod(mtp_stage=...) dispatch!
    mod, _ft, _cfg, saved = _load_dsv41_fitq2_moe_with_fake_vllm(
        ckpt_dir, num_hidden_layers=2, mod_name="test_mtp_dispatch_mod"
    )
    try:
        with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:
            assert mod.resolve_manifest_tensor_names(ckpt, "model.main_proj") == ("mtp.0.main_proj.weight",)
            assert mod.resolve_manifest_tensor_names(ckpt, "model.context_wkv_proj") == (
                "mtp.0.attn.wkv.weight",
                "mtp.1.attn.wkv.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.2.attn.fused_wqa_wkv") == (
                "mtp.0.attn.wq_a.weight",
                "mtp.0.attn.wkv.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.2.attn.wo_a") == (
                "mtp.0.attn.wo_a.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.2.engram.wkv") == (
                "mtp.0.engram.wkv.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.3.ffn.shared_experts.gate_up_proj") == (
                "mtp.1.ffn.shared_experts.w1.weight",
                "mtp.1.ffn.shared_experts.w3.weight",
            )
            assert mod.resolve_manifest_tensor_names(ckpt, "model.layers.3.ffn.shared_experts.down_proj") == (
                "mtp.1.ffn.shared_experts.w2.weight",
            )

        moe_cfg = types.SimpleNamespace(num_experts=2)
        m_mtp0 = mod.maybe_fitq2_moe_method(moe_cfg, "model.layers.2.ffn.experts", model_dir=ckpt_dir)
        m_mtp1 = mod.maybe_fitq2_moe_method(moe_cfg, "model.layers.3.ffn.experts", model_dir=ckpt_dir)
        assert m_mtp0 is not None and m_mtp0.mtp_stage == 0 and m_mtp0.layer_idx == 2
        assert m_mtp1 is not None and m_mtp1.mtp_stage == 1 and m_mtp1.layer_idx == 3

        l_woa = mod.maybe_fitq2_linear_method("model.layers.2.attn.wo_a", linear_mode="a8", model_dir=ckpt_dir)
        assert l_woa is not None and l_woa.linear_mode == "bf16"
        l_cwkv = mod.maybe_fitq2_linear_method("model.context_wkv_proj", model_dir=ckpt_dir)
        assert l_cwkv is not None and l_cwkv.tensor_names == ("mtp.0.attn.wkv.weight", "mtp.1.attn.wkv.weight")

        # Shard iterator decodes unquantized-module MTP heads cleanly and skips MoE/attn packed parts
        yielded = dict(mod.iter_fitq2_safetensors_shard(st_path))
        assert set(yielded.keys()) == {"mtp.1.markov_head.embed.weight", "mtp.1.confidence_head.proj.weight"}
        _, _, ref_mk = ref_f.decode("mtp.1.markov_head.embed.weight")
        np.testing.assert_allclose(yielded["mtp.1.markov_head.embed.weight"].numpy(), ref_mk, rtol=1e-6, atol=1e-6)

        mod.reset_fitq2_runtime_caches()
    finally:
        _restore_sys_modules(saved)


def test_engram_table_reader_cached_scales_advise_threaded_read_and_stage_reuse(tmp_path: Path, monkeypatch):
    """P0-5: cached RAM scales, coalesced posix_fadvise, multi-threaded read_rows into out, stage buffer reuse."""
    ckpt_dir = tmp_path / "engram_perf_ckpt"
    ckpt_dir.mkdir()
    rng = np.random.default_rng(505)
    num_rows, dim = 128, 256
    ct6 = fl.fitq2_code_spec("fq6")
    rw = fl.packedrow_words(dim, ct6)

    pr_streams = rng.integers(0, 1 << 32, size=(num_rows, rw), dtype=np.uint64).astype("<u4")
    pr_scales = rng.uniform(0.05, 0.4, size=num_rows).astype("<f2")
    i8_q = rng.integers(0, 256, size=(num_rows, dim), dtype=np.uint8)
    i8_sc = rng.uniform(0.05, 0.4, size=num_rows).astype("<f2")

    entries = [
        ("layers.1.engram.embed.weight.streams", "U32", [num_rows, rw], pr_streams.tobytes()),
        ("layers.1.engram.embed.weight.scales", "F16", [num_rows], pr_scales.tobytes()),
        ("layers.14.engram.embed.weight.q", "U8", [num_rows, dim], i8_q.tobytes()),
        ("layers.14.engram.embed.weight.scales", "F16", [num_rows], i8_sc.tobytes()),
    ]
    st_path = ckpt_dir / "model.safetensors"
    sh_meta = _write_fitq2_shard(st_path, entries)
    tensors = {
        "layers.1.engram.embed.weight": {
            "kind": "packedrow",
            "shape": [num_rows, dim],
            "layer": 1,
            "role": "table",
            "code": "fq6",
            "unit": ct6.default_unit,
            "effort": "standard",
            "shard": 0,
            "parts": {
                "streams": "layers.1.engram.embed.weight.streams",
                "scale": "layers.1.engram.embed.weight.scales",
            },
        },
        "layers.14.engram.embed.weight": {
            "kind": "int8row",
            "shape": [num_rows, dim],
            "layer": 14,
            "role": "table",
            "shard": 0,
            "parts": {
                "u8": "layers.14.engram.embed.weight.q",
                "scale": "layers.14.engram.embed.weight.scales",
            },
        },
    }
    tensor_sha = {}
    for tname, rec in tensors.items():
        h = hashlib.sha256()
        for pn in sorted(rec["parts"]):
            st_k = rec["parts"][pn]
            raw = next(r for k, _, _, r in entries if k == st_k)
            h.update(raw)
        tensor_sha[tname] = h.hexdigest()
    doc = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "snapshot": "2.0",
            "partial": None,
            "a8_block_size": 128,
            "names": {"layers": "layers.", "experts": "ffn.experts", "embedding": "embed.weight", "head": "head.weight"},
            "shards": [sh_meta],
            "tensor_sha256": tensor_sha,
            "weights_sha256": fl.logical_weights_sha256_v2(tensor_sha, tensors),
            "signature": "0" * 64,
        },
        "tensors": tensors,
    }
    (ckpt_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k, _, _, _ in entries}})
    )

    with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:
        # 1. Verify RAM scale caching ON vs OFF produces bit-exact results for packedrow & int8row
        query_ids = np.array([63, 2, -1, 17, 2, 127, 0, 90, 45, 11, 12, 13, 14, 15, 64, 65, 66, 67], dtype=np.int64)
        for tname in ("layers.1.engram.embed.weight", "layers.14.engram.embed.weight"):
            rec = ckpt.tensors[tname]
            data_key = "streams" if rec["kind"] == "packedrow" else "u8"
            sp, d_off, d_nb = ckpt.part_location(tname, data_key)
            _, s_off, s_nb = ckpt.part_location(tname, "scale")

            r_cached = fl.Fitq2TableReader(
                tname, rec, sp, (s_off, s_nb), (d_off, d_nb),
                cache_scales_in_ram=True, io_threads=4, parallel_min_rows=4,
            )
            r_uncached = fl.Fitq2TableReader(
                tname, rec, sp, (s_off, s_nb), (d_off, d_nb),
                cache_scales_in_ram=False, io_threads=1,
            )
            try:
                assert r_cached.scales_cached_in_ram is True and r_cached.scale_ram_bytes == 2 * num_rows
                assert r_uncached.scales_cached_in_ram is False and r_uncached.scale_ram_bytes == 0

                ref_out = r_uncached.lookup_rows(query_ids, out_dtype=np.float32)
                prealloc = np.empty((query_ids.size, dim), dtype=np.float32)
                got_out = r_cached.read_rows(query_ids, out=prealloc, out_dtype=np.float32)
                assert got_out is prealloc
                np.testing.assert_array_equal(got_out, ref_out)
                np.testing.assert_array_equal(got_out[2], np.zeros(dim, dtype=np.float32))

                # 2. Verify coalesced advise_rows() via monkeypatched os.posix_fadvise
                calls: list[tuple[int, int, int, int]] = []
                monkeypatch.setattr(fl.os, "posix_fadvise", lambda fd, off, ln, adv: calls.append((fd, off, ln, adv)), raising=False)
                monkeypatch.setattr(fl.os, "POSIX_FADV_WILLNEED", 3, raising=False)
                # Adjacent rows [0, 1, 2] coalesce into 1 span; distant row [120] is a 2nd span
                n_cached = r_cached.advise_rows([2, 0, 1, 120, -1, 9999], coalesce_gap=0)
                assert n_cached == 2  # only data plane (scales are already in RAM!)
                assert calls[0][2] == 3 * r_cached._row_bytes
                assert calls[1][2] == r_cached._row_bytes
                calls.clear()
                n_uncached = r_uncached.advise_rows([0, 1, 120], coalesce_gap=0)
                assert n_uncached == 4  # 2 data spans + 2 scale spans
            finally:
                r_cached.close()
                r_uncached.close()

        # 3. Verify stage_fitq2_engram_layer reuses preallocated host staging buffer across steps
        mod, fake_torch, _cfg, saved = _load_dsv41_fitq2_moe_with_fake_vllm(
            ckpt_dir, mod_name="test_engram_stage_reuse_mod"
        )
        try:
            with ckpt.open_table("layers.14.engram.embed.weight") as reader:
                fake_table = types.SimpleNamespace(_fitq2_reader=reader)
                fake_engram = types.SimpleNamespace(
                    staged_rows=fake_torch.zeros((4, 2, dim), dtype="float32", device="cpu")
                )
                u_ids = np.array([3, 7], dtype=np.int64)
                rmap = fake_torch.from_numpy(np.array([0, -1, 1, 0], dtype=np.int32))
                mod.stage_fitq2_engram_layer(fake_table, fake_engram, u_ids, rmap, 2, 4, 2)
                buf1 = fake_table._fitq2_pinned_stage
                uniq1 = fake_table._fitq2_uniq_f32
                mod.stage_fitq2_engram_layer(fake_table, fake_engram, u_ids, rmap, 2, 4, 2)
                assert fake_table._fitq2_pinned_stage is buf1
                assert fake_table._fitq2_uniq_f32 is uniq1
                exp = reader.lookup_rows(u_ids)
                np.testing.assert_array_equal(fake_engram.staged_rows.numpy()[0, 0], exp[0])
                np.testing.assert_array_equal(fake_engram.staged_rows.numpy()[0, 1], np.zeros(dim, dtype=np.float32))
                np.testing.assert_array_equal(fake_engram.staged_rows.numpy()[1, 0], exp[1])
                np.testing.assert_array_equal(fake_engram.staged_rows.numpy()[2], np.zeros((2, dim), dtype=np.float32))
            mod.reset_fitq2_runtime_caches()
        finally:
            _restore_sys_modules(saved)


def test_streaming_packed_head_chunk_decode_and_tp2_slicing(tmp_path: Path):
    """P1-2: streaming packed fq6 head.weight chunk decode (0-ULP parity) + TP=2 row slicing."""
    ckpt_dir = tmp_path / "head_stream_ckpt"
    ckpt_dir.mkdir()
    rng = np.random.default_rng(606)
    N, K = 256, 256  # N % (64 * 2) == 0 -> eligible for TP=2 head slicing
    ct6 = fl.fitq2_code_spec("fq6")

    entries: list[tuple[str, str, list[int], bytes]] = []
    tensors: dict[str, dict[str, Any]] = {}
    tensor_sha: dict[str, str] = {}
    weight_map: dict[str, str] = {}
    shard_file = "model.safetensors"

    def _add(name: str, rec: dict[str, Any], parts_data: dict[str, tuple[str, list[int], bytes]]):
        r = dict(rec, shard=0, parts={})
        h = hashlib.sha256()
        for pn in sorted(parts_data):
            st_k, dt, sh, raw = parts_data[pn]
            r["parts"][pn] = st_k
            entries.append((st_k, dt, sh, raw))
            weight_map[st_k] = shard_file
            h.update(raw)
        tensors[name] = r
        tensor_sha[name] = h.hexdigest()

    si = rng.integers(0, 1 << 32, size=K // 32, dtype=np.uint64).astype("<u4")
    _add(
        "HEAD.in.lm_head",
        {"kind": "signs", "shape": [K], "layer": -1, "role": "signs", "n": K, "block": 128},
        {"bits": ("HEAD.in.lm_head.signs", "U32", [K // 32], si.tobytes())},
    )
    st_h = rng.integers(0, 1 << 32, size=(K // 16, N // 16, ct6.W), dtype=np.uint64).astype("<u4")
    sr_h = rng.uniform(0.05, 0.35, size=N).astype("<f4")
    _add(
        "head.weight",
        {
            "kind": "packed",
            "shape": [N, K],
            "layer": -1,
            "role": "head",
            "code": "fq6",
            "unit": ct6.default_unit,
            "effort": "standard",
            "tile_order": "input_major",
            "rot_in": 128,
            "rot_out": 1,
            "sign_in": "HEAD.in.lm_head",
        },
        {
            "streams": ("head.weight.streams", "U32", [K // 16, N // 16, ct6.W], st_h.tobytes()),
            "s_row": ("head.weight.s_row", "F32", [N], sr_h.tobytes()),
        },
    )
    # Also verify rot_out=128 packed chunk decoding
    os_u32 = rng.integers(0, 1 << 32, size=N // 32, dtype=np.uint64).astype("<u4")
    _add(
        "layers.0.attn.wo_a.weight",
        {
            "kind": "packed",
            "shape": [N, K],
            "layer": 0,
            "role": "attn",
            "code": "fq6",
            "unit": ct6.default_unit,
            "effort": "standard",
            "tile_order": "input_major",
            "rot_in": 128,
            "rot_out": 128,
            "sign_in": "HEAD.in.lm_head",
        },
        {
            "streams": ("layers.0.attn.wo_a.weight.streams", "U32", [K // 16, N // 16, ct6.W], st_h.tobytes()),
            "s_row": ("layers.0.attn.wo_a.weight.s_row", "F32", [N], sr_h.tobytes()),
            "out_signs": ("layers.0.attn.wo_a.weight.out_signs", "U32", [N // 32], os_u32.tobytes()),
        },
    )

    st_path = ckpt_dir / shard_file
    sh_meta = _write_fitq2_shard(st_path, entries)
    doc = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "snapshot": "2.0",
            "partial": None,
            "a8_block_size": 128,
            "names": {"layers": "layers.", "experts": "ffn.experts", "embedding": "embed.weight", "head": "head.weight"},
            "shards": [sh_meta],
            "tensor_sha256": tensor_sha,
            "weights_sha256": fl.logical_weights_sha256_v2(tensor_sha, tensors),
            "signature": "0" * 64,
        },
        "tensors": tensors,
    }
    (ckpt_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    with fl.Fitq2Checkpoint(ckpt_dir) as ckpt:
        for tname, csz in (("head.weight", 64), ("layers.0.attn.wo_a.weight", 128)):
            full = fl.dequantize_linear_to_fp32(ckpt.load_linear(tname, tp_rank=0, tp_size=1, sharding="none"))
            chunks = list(ckpt.iter_dequantized_linear_chunks(tname, chunk_rows=csz))
            assert len(chunks) == N // csz
            recon = np.concatenate([arr for _, _, arr in chunks], axis=0)
            np.testing.assert_array_equal(recon, full)  # 0-ULP bit-exact!

        mod, _ft, _cfg, saved = _load_dsv41_fitq2_moe_with_fake_vllm(
            ckpt_dir, tp_rank=0, tp_size=2, mod_name="test_head_chunk_mod"
        )
        try:
            full_ref = mod._dequantize_head_to_bf16_tensor(ckpt, "head.weight", tp_rank=0, tp_size=1, chunk_rows=64).numpy()
            s0 = mod._dequantize_head_to_bf16_tensor(ckpt, "head.weight", tp_rank=0, tp_size=2, chunk_rows=64, return_local_slice=True).numpy()
            s1 = mod._dequantize_head_to_bf16_tensor(ckpt, "head.weight", tp_rank=1, tp_size=2, chunk_rows=64, return_local_slice=True).numpy()
            assert s0.shape == (128, K) and s1.shape == (128, K)
            np.testing.assert_array_equal(np.concatenate([s0, s1], axis=0), full_ref)

            # Full-shape with TP=2 rank-1 slice populated and unowned rank-0 half zeroed
            r1_full = mod._dequantize_head_to_bf16_tensor(ckpt, "head.weight", tp_rank=1, tp_size=2, chunk_rows=64, return_local_slice=False).numpy()
            assert r1_full.shape == (N, K)
            np.testing.assert_array_equal(r1_full[:128], np.zeros((128, K), dtype=np.float32))
            np.testing.assert_array_equal(r1_full[128:], full_ref[128:])
            mod.reset_fitq2_runtime_caches()
        finally:
            _restore_sys_modules(saved)


def test_manifest_cache_release_load_format_guard_and_plain8_moe_safety(tmp_path: Path, monkeypatch):
    """P1-7 & P1-8: checkpoint cache cleanup, --load-format guard, and plain8 MoE safety."""
    ckpt_dir = _build_synthetic_moe_checkpoint(
        tmp_path / "plain8_moe_ckpt",
        hidden=256,
        inter_full=256,
        expert_specs=[(0, "plain8", "plain8"), (1, "fq3", "fq3")],
        layer_idx=0,
        num_shards=1,
        include_plain8_linear=True,
    )

    # 1. Fail-fast --load-format and enable_multithread_load guards (P1-8)
    for bad_fmt in ("fastsafetensors", "runai_streamer", "instanttensor", "pt", "npcache"):
        mod, _ft, _cfg, saved = _load_dsv41_fitq2_moe_with_fake_vllm(
            ckpt_dir, load_format=bad_fmt, mod_name=f"test_bad_fmt_{bad_fmt}"
        )
        try:
            with pytest.raises(ValueError, match="require --load-format"):
                mod.Fitq2Config()
            with pytest.raises(ValueError, match="require --load-format"):
                mod.maybe_fitq2_moe_method(types.SimpleNamespace(num_experts=2), "model.layers.0.ffn.experts", model_dir=ckpt_dir)
        finally:
            _restore_sys_modules(saved)

    mod, _ft, _cfg, saved = _load_dsv41_fitq2_moe_with_fake_vllm(
        ckpt_dir, load_format="safetensors", extra_load_cfg={"enable_multithread_load": True}, mod_name="test_bad_mt"
    )
    try:
        with pytest.raises(ValueError, match="enable_multithread_load"):
            mod.Fitq2Config()
    finally:
        _restore_sys_modules(saved)

    # 2. Manifest cache release (detaching open table readers) + auto-release + plain8 MoE safety
    mod, fake_torch, _cfg, saved = _load_dsv41_fitq2_moe_with_fake_vllm(
        ckpt_dir, load_format="safetensors", tp_rank=0, tp_size=2, mod_name="test_p17_p18_mod"
    )
    try:
        # Allowed load formats succeed
        cfg = mod.Fitq2Config()
        assert cfg.version == "2.0"

        # Open checkpoint in cache and verify release_fitq2_checkpoint_cache clears heavy dicts
        # while keeping detached open table readers alive!
        ckpt = mod._get_checkpoint(ckpt_dir)
        assert len(ckpt.tensors) > 0
        detached_closed: list[bool] = []
        fake_tbl = types.SimpleNamespace(close=lambda: detached_closed.append(True))
        ckpt._open_tables.append(fake_tbl)
        assert mod.release_fitq2_checkpoint_cache(ckpt_dir, detach_open_tables=True) == 1
        assert len(mod._FITQ2_CKPT_CACHE) == 0
        assert len(ckpt.tensors) == 0
        assert detached_closed == []  # detached table reader was NOT closed!

        # plain8 MoE native SM80 fast2 + opt-in FITQ2_FORCE_PLAIN8_GENERAL=1 toggle
        class _FakeMoELayer:
            def __init__(self):
                self.top_k = 2
                self.swiglu_limit = 10.0
                self.w13_weight = None
            def register_buffer(self, k: str, v: Any, persistent: bool = False):
                setattr(self, k, v)

        moe_cfg = types.SimpleNamespace(num_experts=2)
        knob_state = [0]
        knob_log: list[tuple[int, int]] = []
        fused_knob_seen: list[int] = []

        def _knob(idx: int, val: int) -> int:
            old = knob_state[0]
            knob_log.append((idx, val))
            if val >= 0:
                knob_state[0] = val
            return old

        def _fused(*args):
            fused_knob_seen.append(knob_state[0])

        # Default (FITQ2_FORCE_PLAIN8_GENERAL unset): loads plain8 cleanly on native fast2
        # without touching fitq2_moe_debug_knob and auto-releases checkpoint cache!
        monkeypatch.delenv("FITQ2_FORCE_PLAIN8_GENERAL", raising=False)
        mod.set_fitq2_ops_for_testing(
            types.SimpleNamespace(
                fitq2_moe_workspace_size=lambda *a: 1024,
                fitq2_moe_debug_knob=_knob,
                fitq2_moe_fused=_fused,
            )
        )
        m_fast2 = mod.maybe_fitq2_moe_method(moe_cfg, "model.layers.0.ffn.experts", model_dir=ckpt_dir)
        assert m_fast2 is not None
        assert len(mod._FITQ2_CKPT_CACHE) == 1
        lay_fast2 = _FakeMoELayer()
        m_fast2.create_weights(lay_fast2, 2, 256, 128, "bfloat16")
        m_fast2.process_weights_after_loading(lay_fast2)
        assert m_fast2._has_plain8_experts is True
        assert m_fast2._force_plain8_general is False
        # Auto-release fired once the last pending method finished process_weights_after_loading!
        assert len(mod._FITQ2_CKPT_CACHE) == 0

        x = fake_torch.zeros((2, 256), dtype="bfloat16")
        ids = fake_torch.zeros((2, 2), dtype="int32")
        ws = fake_torch.ones((2, 2), dtype="float32")
        m_fast2.apply(lay_fast2, x, ws, ids, None, None)
        assert fused_knob_seen == [0]
        assert knob_log == []

        # With FITQ2_FORCE_PLAIN8_GENERAL=1, toggles kKnobForceGeneral(0) -> 1 around
        # fitq2_moe_fused and restores 0 cleanly!
        monkeypatch.setenv("FITQ2_FORCE_PLAIN8_GENERAL", "1")
        knob_log.clear()
        fused_knob_seen.clear()
        m_ok = mod.maybe_fitq2_moe_method(moe_cfg, "model.layers.0.ffn.experts", model_dir=ckpt_dir)
        assert m_ok is not None
        lay_ok = _FakeMoELayer()
        m_ok.create_weights(lay_ok, 2, 256, 128, "bfloat16")
        m_ok.process_weights_after_loading(lay_ok)
        assert m_ok._has_plain8_experts is True
        assert m_ok._force_plain8_general is True
        m_ok.apply(lay_ok, x, ws, ids, None, None)
        assert fused_knob_seen == [1]
        assert knob_log == [(0, 1), (0, 0)]
        assert knob_state[0] == 0

        mod.reset_fitq2_runtime_caches()
    finally:
        _restore_sys_modules(saved)
