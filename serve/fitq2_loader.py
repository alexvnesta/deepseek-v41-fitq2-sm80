# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""FITQ 2.0 sharded-safetensors loader, TP-sharded MoE/Linear packer, and table reader.

Implements the normative FITQ 2.0 container contract (FORMAT.md Sections 1-4, 7):
  - Standard Hugging Face sharded ``.safetensors`` + canonical ``fitq_manifest.json``
    (``format == "FITQ"``, ``version == 2``, ``tile_order == "input_major"``).
  - Hard-fail validation of ``meta.required_features``, ``meta.a8_block_size``,
    ``meta.partial`` / ``meta.trim``, ``meta.names``, forbidden keys, legacy FITQ 1.0
    codes (``t2..t6``), 256-byte tensor alignment, 16 KiB shard alignment,
    ``meta.signature``, and float-free layout-invariant ``meta.weights_sha256``.
  - Exact TP-sharded slicing of ``input_major`` ``[K/16, N/16, W]`` tensors for:
      * ``gate_up`` (column-parallel on ``N = 2 * I``, splitting gate & up per rank
        and concatenating along ``N/16`` per K-slab to preserve ``input_major``
        ``[D/16, (2 * I_loc)/16, W]``),
      * ``down`` / row-parallel projections (row-parallel on ``K``, slicing
        ``[K_slice/16, N/16, W]`` contiguously and slicing ``sign_in`` bits),
      * standard column-parallel & replicated ``packed`` / ``plain8`` linear projections.
  - Heterogeneous multi-code MoE expert packing into flat contiguous buffers matching
    the frozen ``torch.ops._fitq2_C`` ABI (``gu_streams``, ``dn_streams``, raw FP32
    ``gu_srow`` / ``dn_srow``, ``gu_out_signs``, ``dn_out_signs``, ``gu_sign_in``,
    ``dn_sign_in``, and ``expert_meta`` ``[Kl, 6]`` int64), using multi-threaded
    ``os.preadv`` and an optional fast TP=2 prepack cache (``fitq2_prepack_tp2``).
  - On-demand CPU row lookup for ``int8row`` and ``packedrow`` Engram / PLE tables.

Pure Python + NumPy at core (no mandatory ``torch`` or ``safetensors`` import);
optional PyTorch transfer helpers live on ``PackedMoELayer.to_torch`` and
``LoadedLinear.to_torch``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Normative FITQ 2.0 constants & frozen _fitq2_C ABI code table
# ---------------------------------------------------------------------------

FITQ2_FORMAT = "FITQ"
FITQ2_VERSION = 2
FITQ2_TILE_ORDER = "input_major"
FITQ2_MANIFEST_NAME = "fitq_manifest.json"
FITQ2_SAFETENSORS_EXT = ".safetensors"
FITQ2_LEGACY_EXT = ".fitq"
FITQ2_ALIGN_BYTES = 256
FITQ2_SHARD_ALIGN_BYTES = 16384
FITQ2_STREAM_WORD_ALIGN = 4  # 4 int32 words == 16 bytes (cp.async / int4 safe)
FITQ2_DEFAULT_A8_BLOCK_SIZE = 128

FITQ2_PAD_PREFIX = "__fitq_pad_"
FITQ2_SHARD_PAD = "__fitq_shard_pad"
_ALIGNED_PART_SUFFIXES = (".streams", ".q", ".s_row", ".scales")

KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()
LEGACY_V1_CODES: frozenset[str] = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})
RETIRED_KINDS_V2: frozenset[str] = frozenset({"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"})

COMMON_RECORD_KEYS: frozenset[str] = frozenset({"kind", "layer", "role", "shape", "parts", "shard"})
KIND_EXTRA_KEYS_V2: dict[str, frozenset[str]] = {
    "packed": frozenset({"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"}),
    "plain8": frozenset({"rot_in", "rot_out", "sign_in"}),
    "int8row": frozenset(),
    "packedrow": frozenset({"code", "effort", "unit"}),
    "exact": frozenset({"dtype"}),
    "signs": frozenset({"n", "block"}),
}

FITQ2_DTYPES: dict[str, tuple[int, str]] = {
    "BOOL": (1, "u1"),
    "U8": (1, "u1"),
    "I8": (1, "i1"),
    "U16": (2, "<u2"),
    "I16": (2, "<i2"),
    "U32": (4, "<u4"),
    "I32": (4, "<i4"),
    "U64": (8, "<u8"),
    "I64": (8, "<i8"),
    "F16": (2, "<f2"),
    "BF16": (2, "<u2"),
    "F32": (4, "<f4"),
    "F64": (8, "<f8"),
    "F8_E4M3": (1, "u1"),
    "F8_E5M2": (1, "u1"),
    "F8_E8M0": (1, "u1"),
}

_FITQ_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
_FITQ_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)


@dataclasses.dataclass(frozen=True)
class Fitq2CodeSpec:
    code_id: int
    name: str
    bpw: float
    family: str
    V: int
    L: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    W: int
    centre: float
    default_unit_hex: int
    default_unit: float

    @property
    def is_split(self) -> bool:
        return self.f_bits > 0


def _u32_to_f32(bits: int) -> float:
    return float(struct.unpack(">f", struct.pack(">I", bits))[0])


_CODE_LIST: tuple[Fitq2CodeSpec, ...] = (
    Fitq2CodeSpec(0,  "fq0p5",  0.50, "V16_LIN",  16, 32,  8, 0, 1, 0,  4,   1.5, 0x3F40BFF2, _u32_to_f32(0x3F40BFF2)),
    Fitq2CodeSpec(1,  "fq0p75", 0.75, "V16_TERN", 16, 32, 12, 0, 1, 0,  6,   1.0, 0x3FA43882, _u32_to_f32(0x3FA43882)),
    Fitq2CodeSpec(2,  "fq1",    1.00, "U4_V8",     8, 32,  8, 0, 1, 0,  8,   7.5, 0x3E56958A, _u32_to_f32(0x3E56958A)),
    Fitq2CodeSpec(3,  "fq1p25", 1.25, "Q2",        8, 32, 10, 0, 1, 0, 10,  15.0, 0x3E18AD25, _u32_to_f32(0x3E18AD25)),
    Fitq2CodeSpec(4,  "fq1p5",  1.50, "Q2",        8, 32, 12, 0, 1, 0, 12,  15.0, 0x3E19EED5, _u32_to_f32(0x3E19EED5)),
    Fitq2CodeSpec(5,  "fq1p75", 1.75, "Q2",        4, 32,  7, 0, 1, 0, 14,  15.0, 0x3E24ED9B, _u32_to_f32(0x3E24ED9B)),
    Fitq2CodeSpec(6,  "fq2",    2.00, "Q3",        4, 32,  8, 0, 1, 0, 16,  22.5, 0x3E004030, _u32_to_f32(0x3E004030)),
    Fitq2CodeSpec(7,  "fq2p5",  2.50, "Q3",        4, 32, 10, 0, 1, 0, 20,  22.5, 0x3E05617A, _u32_to_f32(0x3E05617A)),
    Fitq2CodeSpec(8,  "fq3",    3.00, "Q2",        4, 32,  8, 1, 1, 8, 24,  19.0, 0x3E18A01C, _u32_to_f32(0x3E18A01C)),
    Fitq2CodeSpec(9,  "fq3p5",  3.50, "Q2",        4, 24,  6, 2, 1, 4, 28,  21.0, 0x3E14F4B8, _u32_to_f32(0x3E14F4B8)),
    Fitq2CodeSpec(10, "fq4",    4.00, "Q3",        4, 32,  8, 2, 1, 4, 32,  28.5, 0x3DF62ACF, _u32_to_f32(0x3DF62ACF)),
    Fitq2CodeSpec(11, "fq4p5",  4.50, "Q3",        4, 32, 10, 2, 1, 4, 36,  28.5, 0x3DFCE181, _u32_to_f32(0x3DFCE181)),
    Fitq2CodeSpec(12, "fq5",    5.00, "Q3",        4, 32,  8, 3, 4, 7, 40, 114.5, 0x3D073D59, _u32_to_f32(0x3D073D59)),
    Fitq2CodeSpec(13, "fq5p5",  5.50, "Q3",        4, 24,  6, 4, 3, 4, 44,  97.5, 0x3D1DDC2B, _u32_to_f32(0x3D1DDC2B)),
    Fitq2CodeSpec(14, "fq6",    6.00, "Q4",        4, 32,  8, 4, 3, 4, 48, 120.0, 0x3D116618, _u32_to_f32(0x3D116618)),
    Fitq2CodeSpec(15, "plain8", 8.00, "PLAIN8",    1,  0,  0, 0, 1, 0, 64, 128.0, 0x3F800000, 1.0),
)

FITQ2_CODES: dict[str, Fitq2CodeSpec] = {c.name: c for c in _CODE_LIST}
FITQ2_CODES_BY_ID: dict[int, Fitq2CodeSpec] = {c.code_id: c for c in _CODE_LIST}
FITQ2_TRELLIS_CODES: dict[str, Fitq2CodeSpec] = {c.name: c for c in _CODE_LIST if c.code_id < 15}


def fitq2_code_id(code: str) -> int:
    """Return frozen ``_fitq2_C`` code ID (``0=fq0p5 .. 14=fq6, 15=plain8``)."""
    spec = FITQ2_CODES.get(code)
    if spec is None:
        if code in LEGACY_V1_CODES:
            raise Fitq2FormatError(f"legacy FITQ 1.0 code {code!r} is illegal in FITQ 2.0")
        raise Fitq2FormatError(f"unknown FITQ 2.0 code {code!r}")
    return spec.code_id


def fitq2_code_words(code_id: int) -> int:
    """Return u32 words per 16x16 tile for ``code_id`` (``4..48`` for fq, ``64`` for plain8)."""
    spec = FITQ2_CODES_BY_ID.get(int(code_id))
    if spec is None:
        raise Fitq2FormatError(f"unknown FITQ 2.0 code_id {code_id!r}")
    return spec.W


def fitq2_code_spec(code_or_id: str | int) -> Fitq2CodeSpec:
    if isinstance(code_or_id, str):
        return FITQ2_CODES_BY_ID[fitq2_code_id(code_or_id)]
    spec = FITQ2_CODES_BY_ID.get(int(code_or_id))
    if spec is None:
        raise Fitq2FormatError(f"unknown FITQ 2.0 code_id {code_or_id!r}")
    return spec


# ---------------------------------------------------------------------------
# Exceptions & low-level math / validation helpers
# ---------------------------------------------------------------------------

class Fitq2FormatError(ValueError):
    """Raised when a checkpoint violates a normative FITQ 2.0 format rule."""


class Fitq2TPCompatibilityError(ValueError):
    """Raised when a FITQ 2.0 tensor or layer is incompatible with the requested TP sharding."""


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_pow2(x: Any) -> bool:
    return _is_int(x) and x >= 1 and (x & (x - 1)) == 0


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def largest_pow2_divisor(n: int) -> int:
    """Largest power of two dividing positive integer ``n``."""
    if n <= 0:
        raise ValueError(f"expected positive int, got {n}")
    return n & -n


def effective_a8_block_size(k: int, a8_block_size: int | None) -> int | None:
    """FORMAT.md §4: ``b_a8 = min(meta.a8_block_size, largest_pow2_divisor(K))``."""
    if a8_block_size is None:
        return None
    return min(int(a8_block_size), largest_pow2_divisor(int(k)))


def _is_pad_st_name(name: str) -> bool:
    return name == FITQ2_SHARD_PAD or name.startswith(FITQ2_PAD_PREFIX)


def _index_name_for_shards(shards: list[dict[str, Any]]) -> str:
    fn = str(shards[0]["file"])
    m = re.match(r"^(.+?)-\d{5}-of-\d{5}\.safetensors$", fn)
    if m:
        return f"{m.group(1)}{FITQ2_SAFETENSORS_EXT}.index.json"
    if fn.endswith(FITQ2_SAFETENSORS_EXT):
        return f"{fn[:-len(FITQ2_SAFETENSORS_EXT)]}{FITQ2_SAFETENSORS_EXT}.index.json"
    return "model.safetensors.index.json"


def _pairs_no_dup(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise Fitq2FormatError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _bad_json_constant(name: str) -> None:
    raise Fitq2FormatError(f"non-JSON constant {name!r}")


_DEC = json.JSONDecoder()


def _ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _object_spans(s: str, i: int) -> dict[str, tuple[int, int]]:
    if s[i] != "{":
        raise Fitq2FormatError("manifest JSON object expected")
    out: dict[str, tuple[int, int]] = {}
    i = _ws(s, i + 1)
    if s[i] == "}":
        return out
    while True:
        key, i = _DEC.raw_decode(s, i)
        i = _ws(s, i)
        if s[i] != ":":
            raise Fitq2FormatError("':' expected in manifest JSON")
        a = _ws(s, i + 1)
        _, b = _DEC.raw_decode(s, a)
        out[key] = (a, b)
        i = _ws(s, b)
        if s[i] == "}":
            return out
        if s[i] != ",":
            raise Fitq2FormatError("',' or '}' expected in manifest JSON")
        i = _ws(s, i + 1)


def logical_weights_sha256_v2(
    tensor_sha256: dict[str, str],
    tensors: dict[str, dict[str, Any]],
) -> str:
    """FORMAT.md §1.2 normative float-free layout-invariant ``weights_sha256``."""
    logical: dict[str, dict[str, Any]] = {}
    for name, rec in tensors.items():
        ent: dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise Fitq2FormatError(f"tensors[{name!r}].unit is not finite: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    payload = json.dumps(
        {"tensor_sha256": tensor_sha256, "tensors": logical},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def ring_word_counts(ns: int, ct: Fitq2CodeSpec) -> tuple[int, int]:
    """(W_c, W_f) word counts for a ring of ``ns`` steps."""
    wc = -(-(ns * ct.kS_c) // 32)
    if ct.f_bits == 0:
        return wc, 0
    if ct.f_bits == 1:
        return wc, (ns + 7) // 8
    if ct.f_bits == 2:
        return wc, ns // 4
    if ct.f_bits == 3:
        return wc, (3 * ns + 7) // 8
    if ct.f_bits == 4:
        return wc, ns // 2
    raise Fitq2FormatError(f"unsupported f_bits={ct.f_bits}")


def packedrow_words(d: int, ct: Fitq2CodeSpec) -> int:
    """Words per row for a ``packedrow`` table of width ``d``."""
    nfull, r = divmod(d, 256)
    if r == 0:
        return nfull * ct.W
    wc, wf = ring_word_counts(r // ct.V, ct)
    return nfull * ct.W + wc + wf


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _pread_full(fd: int, mv: memoryview, off: int) -> None:
    done = 0
    n = len(mv)
    while done < n:
        got = os.preadv(fd, [mv[done:]], off + done)
        if got <= 0:
            raise IOError(f"FITQ 2.0 short read at offset {off + done}: got {got}, need {n - done}")
        done += got


# ---------------------------------------------------------------------------
# Sign bit slicing, plain8 tiling, and TP validation
# ---------------------------------------------------------------------------

def slice_sign_bits(
    words_u32: np.ndarray,
    ranges: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Extract and concatenate LSB-first sign bit ranges ``[(start, stop), ...]``.

    Returns a contiguous ``int32`` 1D array of length ``ceil(total_bits / 32)``
    with any unused high bits in the final word strictly zeroed.
    Uses a fast word-copy path whenever every range boundary is a multiple of 32.
    """
    w = np.ascontiguousarray(words_u32).view("<u4").reshape(-1)
    if not ranges:
        return np.empty((0,), dtype=np.int32)
    if all(a >= 0 and b >= a and (a & 31) == 0 and (b & 31) == 0 for a, b in ranges):
        parts = [w[a >> 5 : b >> 5] for a, b in ranges]
        joined = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        return np.ascontiguousarray(joined).view(np.int32)

    # General bit-exact fallback (e.g. N_loc == 16 synthetic tests)
    total_bits = sum(b - a for a, b in ranges)
    if total_bits == 0:
        return np.empty((0,), dtype=np.int32)
    bits_list = []
    for a, b in ranges:
        if a < 0 or b < a:
            raise ValueError(f"invalid bit range {(a, b)}")
        idx = np.arange(a, b, dtype=np.int64)
        bits_list.append(((w[idx >> 5] >> (idx & 31).astype(np.uint32)) & np.uint32(1)).astype(np.uint8))
    bits = bits_list[0] if len(bits_list) == 1 else np.concatenate(bits_list, axis=0)
    nw = (total_bits + 31) // 32
    padded = np.zeros(nw * 32, dtype=np.uint8)
    padded[:total_bits] = bits
    bit_weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))
    out_u32 = (padded.reshape(nw, 32).astype(np.uint32) * bit_weights[None, :]).sum(axis=1, dtype=np.uint32)
    return np.ascontiguousarray(out_u32).view(np.int32)


def tile_plain8_input_major(q_u8: np.ndarray) -> np.ndarray:
    """Pack ``plain8`` ``[N, K]`` uint8 into ``input_major`` ``[K/16, N/16, 64]`` int32.

    Each 16x16 tile is stored in tile-internal row-major order (``row * 16 + col``)
    packed as 64 little-endian u32/i32 words, matching ``packed`` tile geometry.
    """
    if q_u8.ndim != 2 or q_u8.dtype != np.uint8:
        raise ValueError(f"expected 2D uint8 array, got shape={q_u8.shape}, dtype={q_u8.dtype}")
    N, K = q_u8.shape
    if N <= 0 or K <= 0 or (N % 16) != 0 or (K % 16) != 0:
        raise ValueError(f"plain8 tiling requires positive multiples of 16, got [{N}, {K}]")
    tiles = np.ascontiguousarray(
        q_u8.reshape(N // 16, 16, K // 16, 16).transpose(2, 0, 1, 3)
    )
    return tiles.view("<u4").reshape(K // 16, N // 16, 64).view(np.int32)


def untile_plain8_input_major(streams_i32: np.ndarray, n: int, k: int) -> np.ndarray:
    """Inverse of ``tile_plain8_input_major``: ``[K/16, N/16, 64]`` int32 -> ``[N, K]`` uint8."""
    arr = np.ascontiguousarray(streams_i32).view(np.uint8).reshape(k // 16, n // 16, 16, 16)
    return np.ascontiguousarray(arr.transpose(1, 2, 0, 3).reshape(n, k))


def tile_plain8_expert(q_u8: np.ndarray) -> np.ndarray:
    """Pack a ``plain8`` MoE expert ``[N, K]`` uint8 into ``fitq2_moe_fused``'s tiled layout.

    The layout is uint8 ``[N/16][K/64][16][64]`` (``csrc_v2/fitq2_common.h``), returned as 1D
    ``int32`` words: every 16-row band stores its 64-column tiles one after another, so the
    kernel reads each 64-element K-stage of a band as one contiguous 1 KiB run. If
    ``K % 64 != 0`` the last tile of a band is ``[16][K % 64]`` (general path only); the size
    is always ``N * K`` bytes. ``fitq2_linear_a8`` does not use this layout (row-major).
    """
    if q_u8.ndim != 2 or q_u8.dtype != np.uint8:
        raise ValueError(f"expected 2D uint8 array, got shape={q_u8.shape}, dtype={q_u8.dtype}")
    N, K = q_u8.shape
    if N <= 0 or K <= 0 or (N % 16) != 0 or (K % 16) != 0:
        raise ValueError(f"plain8 tiling requires positive multiples of 16, got [{N}, {K}]")
    bands = q_u8.reshape(N // 16, 16, K)
    tiles = [bands[:, :, k0 : k0 + 64].reshape(N // 16, -1) for k0 in range(0, K, 64)]
    return np.concatenate(tiles, axis=1).reshape(-1).view(np.int32)


def validate_tp_linear(
    shape: tuple[int, int],
    rot_in: int,
    rot_out: int,
    tp_size: int,
    sharding: str,
    a8_block_size: int | None,
    name: str = "",
) -> tuple[int, int]:
    """Validate TP sharding invariants (FORMAT.md §4) and return local ``(N_loc, K_loc)``."""
    N, K = int(shape[0]), int(shape[1])
    tag = f"{name}: " if name else ""
    if not _is_int(tp_size) or tp_size < 1:
        raise Fitq2TPCompatibilityError(f"{tag}invalid tp_size={tp_size!r}")
    if N < 16 or K < 16 or (N % 16) != 0 or (K % 16) != 0:
        raise Fitq2TPCompatibilityError(f"{tag}shape [{N}, {K}] must be positive multiples of 16")
    if not _is_pow2(rot_in) or (K % rot_in) != 0:
        raise Fitq2TPCompatibilityError(f"{tag}rot_in={rot_in} must be a power of 2 dividing K={K}")
    if not _is_pow2(rot_out) or (N % rot_out) != 0:
        raise Fitq2TPCompatibilityError(f"{tag}rot_out={rot_out} must be a power of 2 dividing N={N}")
    if sharding not in ("none", "col", "col_fused2", "row"):
        raise Fitq2TPCompatibilityError(f"{tag}unknown sharding mode {sharding!r}")

    if sharding == "none" or tp_size == 1:
        if sharding == "col_fused2" and (N % 32) != 0:
            raise Fitq2TPCompatibilityError(f"{tag}col_fused2 requires N={N} divisible by 32")
        if sharding == "col_fused2":
            half = N // 2
            if rot_out > half or (half % rot_out) != 0:
                raise Fitq2TPCompatibilityError(
                    f"{tag}col_fused2 half N/2={half} incompatible with rot_out={rot_out}"
                )
        return N, K

    if sharding == "col":
        if (N % tp_size) != 0:
            raise Fitq2TPCompatibilityError(f"{tag}TP={tp_size} does not divide N={N}")
        N_loc = N // tp_size
        if (N_loc % 16) != 0:
            raise Fitq2TPCompatibilityError(f"{tag}N/TP={N_loc} must be a multiple of 16")
        if rot_out > N_loc or (N_loc % rot_out) != 0:
            raise Fitq2TPCompatibilityError(
                f"{tag}column-parallel N/TP={N_loc} incompatible with rot_out={rot_out} "
                f"(require rot_out <= N/TP and rot_out | N/TP)"
            )
        return N_loc, K

    if sharding == "col_fused2":
        if (N % 2) != 0:
            raise Fitq2TPCompatibilityError(f"{tag}col_fused2 requires even N={N}")
        I_full = N // 2
        if (I_full % tp_size) != 0:
            raise Fitq2TPCompatibilityError(f"{tag}TP={tp_size} does not divide I=N/2={I_full}")
        I_loc = I_full // tp_size
        if (I_loc % 16) != 0:
            raise Fitq2TPCompatibilityError(f"{tag}I/TP={I_loc} must be a multiple of 16")
        if rot_out > I_loc or (I_loc % rot_out) != 0:
            raise Fitq2TPCompatibilityError(
                f"{tag}fused gate_up I/TP={I_loc} incompatible with rot_out={rot_out} "
                f"(require rot_out <= I/TP and rot_out | I/TP)"
            )
        return 2 * I_loc, K

    # sharding == "row"
    if (K % tp_size) != 0:
        raise Fitq2TPCompatibilityError(f"{tag}TP={tp_size} does not divide K={K}")
    K_loc = K // tp_size
    if (K_loc % 16) != 0:
        raise Fitq2TPCompatibilityError(f"{tag}K/TP={K_loc} must be a multiple of 16")
    if rot_in > K_loc or (K_loc % rot_in) != 0:
        raise Fitq2TPCompatibilityError(
            f"{tag}row-parallel K/TP={K_loc} incompatible with rot_in={rot_in} "
            f"(require rot_in <= K/TP and rot_in | K/TP)"
        )
    if rot_in > 1 and a8_block_size is not None:
        b_a8 = effective_a8_block_size(K, a8_block_size)
        assert b_a8 is not None
        if (K_loc % b_a8) != 0:
            raise Fitq2TPCompatibilityError(
                f"{tag}row-parallel K/TP={K_loc} is not divisible by effective a8_block_size={b_a8} "
                f"(meta.a8_block_size={a8_block_size}, K={K})"
            )
    return N, K_loc


# ---------------------------------------------------------------------------
# Ring decoder for CPU packedrow lookups (exact match to FORMAT.md §2-3)
# ---------------------------------------------------------------------------

def _extract_windows_u32(words: np.ndarray, ns: int, kS: int, L: int) -> np.ndarray:
    n, nw = words.shape
    B = ns * kS
    t = np.arange(ns, dtype=np.int64)
    if B == 32 * nw:
        s0 = ((t + 1) * kS - L) % B
        j, off = s0 // 32, s0 % 32
        w64 = words.astype(np.uint64)
        wext = np.concatenate([w64, w64[:, :1]], axis=1)
        comb = (wext[:, j] << np.uint64(32)) | wext[:, j + 1]
        return ((comb >> (64 - off - L).astype(np.uint64)) & np.uint64((1 << L) - 1)).astype(np.uint32)
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 4 * nw), axis=1)[:, :B]
    pos = ((t[:, None] + 1) * kS - L + np.arange(L)[None, :]) % B
    weights = np.uint64(1) << np.arange(L - 1, -1, -1, dtype=np.uint64)
    return (bits[:, pos].astype(np.uint64) * weights).sum(axis=-1, dtype=np.uint64).astype(np.uint32)


def _extract_fine_words_u32(wf: np.ndarray, ns: int, f_bits: int) -> np.ndarray:
    t = np.arange(ns, dtype=np.int64)
    U32 = np.uint32
    if f_bits == 1:
        return (wf[:, t >> 3] >> U32(t & 7)) & U32(0x01010101)
    if f_bits == 2:
        return (wf[:, t >> 2] >> U32(2 * (t & 3))) & U32(0x03030303)
    if f_bits == 4:
        return (wf[:, t >> 1] >> U32(4 * (t & 1))) & U32(0x0F0F0F0F)
    if f_bits == 3:
        out = np.empty((wf.shape[0], ns), dtype=U32)
        for ti in range(ns):
            g, s = ti >> 3, ti & 7
            if s == 0:
                out[:, ti] = wf[:, 3 * g] & U32(0x07070707)
            elif s == 1:
                out[:, ti] = (wf[:, 3 * g] >> U32(3)) & U32(0x07070707)
            elif s == 2:
                out[:, ti] = wf[:, 3 * g + 1] & U32(0x07070707)
            elif s == 3:
                out[:, ti] = (wf[:, 3 * g + 1] >> U32(3)) & U32(0x07070707)
            elif s == 4:
                out[:, ti] = wf[:, 3 * g + 2] & U32(0x07070707)
            elif s == 5:
                out[:, ti] = (wf[:, 3 * g + 2] >> U32(3)) & U32(0x07070707)
            elif s == 6:
                out[:, ti] = (
                    ((wf[:, 3 * g] >> U32(6)) & U32(0x03030303))
                    | ((wf[:, 3 * g + 1] >> U32(4)) & U32(0x04040404))
                )
            else:
                out[:, ti] = (
                    ((wf[:, 3 * g + 1] >> U32(7)) & U32(0x01010101))
                    | ((wf[:, 3 * g + 2] >> U32(5)) & U32(0x06060606))
                )
        return out
    raise Fitq2FormatError(f"unsupported f_bits={f_bits}")


def decode_rings_v2(words: np.ndarray, nvals: int, ct: Fitq2CodeSpec) -> np.ndarray:
    """Decode ``n`` FITQ 2.0 rings of ``nvals`` values each -> ``q [n, nvals]`` uint8."""
    U32 = np.uint32
    words = np.ascontiguousarray(words, dtype=U32)
    n, nw = words.shape
    ns = nvals // ct.V
    wc, wf = ring_word_counts(ns, ct)
    if nw != wc + wf:
        raise Fitq2FormatError(f"{ct.name}: ring of {nvals} values expects {wc}+{wf} words, got {nw}")
    t = np.arange(ns, dtype=np.int64)
    state = _extract_windows_u32(words[:, :wc], ns, ct.kS_c, ct.L)
    f = _extract_fine_words_u32(words[:, wc:], ns, ct.f_bits) if ct.is_split else None
    q = np.empty((n, ns, ct.V), dtype=np.uint8)
    with np.errstate(over="ignore"):
        A = state * _FITQ_K0[t & 3]
        B = state * _FITQ_K1[t & 3]
        nq = ct.V // 4
        for qi in range(nq):
            if ct.family == "V16_LIN":
                cw = (A >> U32(2 * qi)) & U32(0x03030303)
            elif ct.family == "V16_TERN":
                S = A - ((A >> U32(1)) & U32(0x55555555))
                cw = (S >> U32(2 * qi)) & U32(0x03030303)
            elif ct.family == "U4_V8":
                cw = (A & U32(0x0F0F0F0F)) if qi == 0 else ((A >> U32(4)) & U32(0x0F0F0F0F))
            elif ct.family == "Q2":
                X = A if qi == 0 else B
                cw = X - U32(15) * ((X >> U32(4)) & U32(0x0F0F0F0F))
            elif ct.family == "Q3":
                cw = (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F))) + (B & U32(0x0F0F0F0F))
            elif ct.family == "Q4":
                cw = (
                    (A - U32(15) * ((A >> U32(4)) & U32(0x0F0F0F0F)))
                    + (B - U32(15) * ((B >> U32(4)) & U32(0x0F0F0F0F)))
                )
            else:
                raise Fitq2FormatError(f"unsupported code family {ct.family!r}")
            for e in range(4):
                v = 4 * qi + e
                cv = (cw >> U32(8 * e)) & U32(255)
                if ct.is_split:
                    assert f is not None
                    fv = (f >> U32(8 * e)) & U32(255)
                    q[:, :, v] = (U32(ct.sc) * cv + U32(ct.delta) * fv).astype(np.uint8)
                else:
                    q[:, :, v] = cv.astype(np.uint8)
    return q.reshape(n, ns * ct.V)


# ---------------------------------------------------------------------------
# Loaded tensor containers
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class LoadedLinear:
    """TP-sharded FITQ 2.0 linear projection ready for ``_fitq2_C.fitq2_linear_a8``.

    For ``kind == "packed"``, ``streams_i32`` is ``[K_loc/16, N_loc/16, W]`` int32
    (``input_major``) and ``to_torch()["streams"]`` is CUDA ``int32``.
    For ``kind == "plain8"``, ``q_u8`` is row-major ``[N_loc, K_loc]`` uint8 and
    ``to_torch()["streams"]`` is CUDA ``uint8 [N_loc, K_loc]``, matching
    ``_fitq2_C.fitq2_linear_a8``'s exact plain8 contract.
    """

    name: str
    kind: str  # "packed" or "plain8"
    code: str  # "fq0p5".."fq6" or "plain8"
    code_id: int  # 0..15
    role: str
    layer: int
    shape_full: tuple[int, int]  # (N_full, K_full)
    shape_local: tuple[int, int]  # (N_loc, K_loc)
    sharding: str
    tp_rank: int
    tp_size: int
    streams_i32: np.ndarray  # [K_loc/16, N_loc/16, W] int32 for packed (empty for plain8 unless tiled)
    s_row_f32: np.ndarray  # [N_loc] float32 (raw manifest s_row)
    sign_in_i32: np.ndarray  # [ceil(K_loc/32)] int32 if rot_in > 1 else [0]
    out_signs_i32: np.ndarray  # [ceil(N_loc/32)] int32 if rot_out > 1 else [0]
    rot_in: int
    rot_out: int
    a8_block_size: int  # 0 means whole-token A8 (meta.a8_block_size is None)
    unit: float  # exact FP32 manifest unit (1.0 for plain8)
    centre: float  # exact code centre (128.0 for plain8)
    q_u8: np.ndarray | None = None  # [N_loc, K_loc] uint8 when kind == "plain8"

    def to_torch(self, device: Any) -> dict[str, Any]:
        import torch

        dev = torch.device(device)
        if self.kind == "plain8":
            assert self.q_u8 is not None
            streams_t = torch.from_numpy(np.ascontiguousarray(self.q_u8)).to(dev)
        else:
            streams_t = torch.from_numpy(np.ascontiguousarray(self.streams_i32)).to(dev)
        return {
            "streams": streams_t,
            "s_row": torch.from_numpy(np.ascontiguousarray(self.s_row_f32)).to(dev),
            "sign_in": torch.from_numpy(np.ascontiguousarray(self.sign_in_i32)).to(dev),
            "out_signs": torch.from_numpy(np.ascontiguousarray(self.out_signs_i32)).to(dev),
            "code_id": int(self.code_id),
            "rot_in": int(self.rot_in),
            "rot_out": int(self.rot_out),
            "a8_block_size": int(self.a8_block_size),
            "unit": float(self.unit),
            "centre": float(self.centre),
            "shape_local": self.shape_local,
            "shape_full": self.shape_full,
        }


@dataclasses.dataclass
class PackedMoELayer:
    """TP-sharded FITQ 2.0 MoE layer matching ``_fitq2_C.fitq2_moe_fused`` ABI.

    Per frozen ABI:
      * ``gu_streams_i32`` / ``dn_streams_i32`` are 1D contiguous ``int32`` holding
        per-expert ``input_major`` ``[K/16, N/16, W]`` blocks starting at
        ``expert_meta_i64[e, 2]`` / ``expert_meta_i64[e, 3]`` (16-byte aligned).
        ``plain8`` experts are tiled ``[N/16][K/64][16][64]`` instead (``tile_plain8_expert``).
      * ``gu_srow_f32`` / ``dn_srow_f32`` are 1D contiguous raw manifest FP32 ``s_row``
        starting at ``expert_meta_i64[e, 4]`` / ``expert_meta_i64[e, 5]``; the kernel
        multiplies by ``code_unit(code_id)`` and subtracts ``code_centre(code_id)``.
      * ``expert_meta_i64`` is ``[Kl, 6]`` int64:
        ``[gu_code_id, dn_code_id, gu_stream_word_off, dn_stream_word_off, gu_srow_off, dn_srow_off]``.
      * ``expert_map_i32`` is ``[Kg]`` int32 mapping global expert ID -> local index or ``-1``.
      * Sign tensors are empty ``int32`` ``shape=(0,)`` when the corresponding ``rot <= 1``.
      * ``dn_sign_in_i32`` is ``[ceil(I_loc/32)]`` when shared across all local experts,
        or ``[Kl, ceil(I_loc/32)]`` when per-expert.
    """

    layer_idx: int
    tp_rank: int
    tp_size: int
    hidden_size: int
    inter_full: int
    inter_local: int
    num_local_experts: int
    num_global_experts: int
    expert_ids: tuple[int, ...]
    expert_map_i32: np.ndarray
    gu_streams_i32: np.ndarray
    dn_streams_i32: np.ndarray
    gu_srow_f32: np.ndarray
    dn_srow_f32: np.ndarray
    gu_out_signs_i32: np.ndarray
    dn_out_signs_i32: np.ndarray
    gu_sign_in_i32: np.ndarray
    dn_sign_in_i32: np.ndarray
    expert_meta_i64: np.ndarray
    gu_rot_in: int
    gu_rot_out: int
    dn_rot_in: int
    dn_rot_out: int
    a8_block_size: int  # 0 means whole-token A8
    gu_units_f32: np.ndarray
    dn_units_f32: np.ndarray
    gu_codes_present: tuple[int, ...]
    dn_codes_present: tuple[int, ...]
    weights_sha256: str = ""

    @property
    def total_bytes(self) -> int:
        return sum(
            a.nbytes
            for a in (
                self.gu_streams_i32,
                self.dn_streams_i32,
                self.gu_srow_f32,
                self.dn_srow_f32,
                self.gu_out_signs_i32,
                self.dn_out_signs_i32,
                self.gu_sign_in_i32,
                self.dn_sign_in_i32,
                self.expert_meta_i64,
                self.expert_map_i32,
            )
        )

    def to_torch(self, device: Any) -> dict[str, Any]:
        import torch

        dev = torch.device(device)

        def _mv(arr: np.ndarray) -> Any:
            return torch.from_numpy(np.ascontiguousarray(arr)).to(dev, non_blocking=False)

        return {
            "gu_streams": _mv(self.gu_streams_i32),
            "dn_streams": _mv(self.dn_streams_i32),
            "gu_srow": _mv(self.gu_srow_f32),
            "dn_srow": _mv(self.dn_srow_f32),
            "gu_out_signs": _mv(self.gu_out_signs_i32),
            "dn_out_signs": _mv(self.dn_out_signs_i32),
            "gu_sign_in": _mv(self.gu_sign_in_i32),
            "dn_sign_in": _mv(self.dn_sign_in_i32),
            "expert_meta": _mv(self.expert_meta_i64),
            "expert_map": _mv(self.expert_map_i32),
            "gu_rot_in": int(self.gu_rot_in),
            "gu_rot_out": int(self.gu_rot_out),
            "dn_rot_in": int(self.dn_rot_in),
            "dn_rot_out": int(self.dn_rot_out),
            "a8_block_size": int(self.a8_block_size),
            "inter_local": int(self.inter_local),
            "num_local_experts": int(self.num_local_experts),
            "num_global_experts": int(self.num_global_experts),
            "gu_codes_present": self.gu_codes_present,
            "dn_codes_present": self.dn_codes_present,
        }


# ---------------------------------------------------------------------------
# Pure-NumPy exact FP8 / E8M0 / BF16 & FWHT linear dequantization helpers
# ---------------------------------------------------------------------------

def _build_fp8_e4m3fn_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            lut[b] = np.float32(sign * (mant / 8.0) * (2.0 ** -6))
        elif exp == 15 and mant == 7:
            lut[b] = np.float32(np.nan)
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return lut


def _build_fp8_e5m2_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x3
        if exp == 0:
            lut[b] = np.float32(sign * (mant / 4.0) * (2.0 ** -14))
        elif exp == 31:
            lut[b] = np.float32(sign * np.inf if mant == 0 else np.nan)
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 15)))
    return lut


def _build_e8m0_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(255):
        lut[b] = np.float32(math.ldexp(1.0, b - 127))
    lut[255] = np.float32(np.nan)
    return lut


_FP8_E4M3FN_LUT = _build_fp8_e4m3fn_lut()
_FP8_E5M2_LUT = _build_fp8_e5m2_lut()
_E8M0_LUT = _build_e8m0_lut()

_EXACT_TABLE_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32", "F8_E4M3", "F8_E5M2"})
_EXACT_SCALE_DTYPES: dict[str, int] = {
    "U8": 1,
    "F8_E8M0": 1,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
}


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype="<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)


def _decode_exact_raw_to_f32(raw_u8: np.ndarray, dtype_str: str, shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw little-endian bytes of a FITQ 2.0 exact tensor/scale into FP32."""
    buf = np.ascontiguousarray(raw_u8).view(np.uint8).reshape(-1)
    if dtype_str == "BF16":
        return _bf16_u16_to_f32(buf.view("<u2").reshape(shape))
    if dtype_str == "F16":
        return buf.view("<f2").reshape(shape).astype(np.float32)
    if dtype_str == "F32":
        return buf.view("<f4").reshape(shape).copy()
    if dtype_str == "F8_E4M3":
        return _FP8_E4M3FN_LUT[buf.reshape(shape)]
    if dtype_str == "F8_E5M2":
        return _FP8_E5M2_LUT[buf.reshape(shape)]
    if dtype_str in ("U8", "F8_E8M0"):
        return _E8M0_LUT[buf.reshape(shape)]
    raise Fitq2FormatError(f"unsupported exact table/scale dtype {dtype_str!r}")


def _unpack_sign_bits(words_i32: np.ndarray, nbits: int) -> np.ndarray:
    """Unpack LSB-first packed int32/uint32 sign bits -> float32 +/-1 vector (bit 1 = -1)."""
    if nbits == 0:
        return np.ones((0,), dtype=np.float32)
    u32 = np.ascontiguousarray(words_i32).view("<u4").reshape(-1)
    idx = np.arange(nbits, dtype=np.int64)
    neg = ((u32[idx >> 5] >> (idx & 31).astype(np.uint32)) & np.uint32(1)).astype(bool)
    return np.where(neg, np.float32(-1.0), np.float32(1.0))


def _fwht_last_axis_f64(x: np.ndarray, block: int) -> np.ndarray:
    """Normalized Sylvester FWHT (H_b / sqrt(b)) along the last axis in FP64."""
    if block <= 1:
        return x.astype(np.float64, copy=False)
    orig_shape = x.shape
    y = x.astype(np.float64, copy=True).reshape(-1, orig_shape[-1] // block, block)
    h = 1
    while h < block:
        y = y.reshape(-1, orig_shape[-1] // block, block // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        h <<= 1
    return y.reshape(orig_shape) * (1.0 / math.sqrt(float(block)))


def dequantize_plain8_rows_to_fp32(
    q_u8: np.ndarray,
    s_row_f32: np.ndarray,
    sign_in_i32: np.ndarray | None,
    *,
    rot_in: int = 1,
    out_signs_i32: np.ndarray | None = None,
    rot_out: int = 1,
    out_signs_f64: np.ndarray | None = None,
    sign_in_f64: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantize and unrotate a row chunk of ``plain8`` rows -> FP32 ``[rc, K]``."""
    rc, K = q_u8.shape
    w_tilde = s_row_f32.astype(np.float32)[:, None] * (
        q_u8.astype(np.float32) - np.float32(128.0)
    )
    if rot_in <= 1 and rot_out <= 1:
        return np.ascontiguousarray(w_tilde, dtype=np.float32)
    out64 = w_tilde.astype(np.float64)
    if rot_in > 1:
        out64 = _fwht_last_axis_f64(out64, rot_in)
        if sign_in_f64 is None:
            assert sign_in_i32 is not None and sign_in_i32.size > 0
            sign_in_f64 = _unpack_sign_bits(sign_in_i32, K).astype(np.float64)
        out64 *= sign_in_f64[None, :]
    if rot_out > 1:
        if (rc % rot_out) != 0:
            raise Fitq2FormatError(f"plain8 chunk rows {rc} not divisible by rot_out={rot_out}")
        out64 = _fwht_last_axis_f64(out64.T, rot_out).T
        if out_signs_f64 is None:
            assert out_signs_i32 is not None and out_signs_i32.size > 0
            out_signs_f64 = _unpack_sign_bits(out_signs_i32, rc).astype(np.float64)
        out64 *= out_signs_f64[:, None]
    return np.ascontiguousarray(out64.astype(np.float32))


def dequantize_packed_rows_to_fp32(
    streams_chunk_u32: np.ndarray,
    s_row_chunk_f32: np.ndarray,
    code: str,
    unit: float,
    *,
    rot_in: int = 1,
    rot_out: int = 1,
    sign_in_i32: np.ndarray | None = None,
    out_signs_i32: np.ndarray | None = None,
    sign_in_f64: np.ndarray | None = None,
    out_signs_f64: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantize and unrotate an ``input_major`` chunk ``[K/16, rc/16, W]`` -> FP32 ``[rc, K]``.

    Bit-exact (0 ULP) against ``dequantize_linear_to_fp32()`` whenever ``rc`` and the
    chunk's starting row offset are multiples of ``max(16, rot_out)``.
    """
    ct = fitq2_code_spec(code)
    k_tiles, n_tiles, w = streams_chunk_u32.shape
    if w != ct.W:
        raise Fitq2FormatError(f"packed chunk W={w} != expected {ct.W} for {code!r}")
    rc = n_tiles * 16
    K = k_tiles * 16
    w_out_major = np.ascontiguousarray(streams_chunk_u32.transpose(1, 0, 2)).reshape(-1, ct.W)
    q_tiles = decode_rings_v2(w_out_major, 256, ct).reshape(n_tiles, k_tiles, 16, 16)
    q = q_tiles.transpose(0, 2, 1, 3).reshape(rc, K)
    w_tilde = (
        (q.astype(np.float32) - np.float32(ct.centre))
        * np.float32(unit)
        * s_row_chunk_f32.astype(np.float32)[:, None]
    )
    if rot_in <= 1 and rot_out <= 1:
        return np.ascontiguousarray(w_tilde, dtype=np.float32)
    out64 = w_tilde.astype(np.float64)
    if rot_in > 1:
        out64 = _fwht_last_axis_f64(out64, rot_in)
        if sign_in_f64 is None:
            assert sign_in_i32 is not None and sign_in_i32.size > 0
            sign_in_f64 = _unpack_sign_bits(sign_in_i32, K).astype(np.float64)
        out64 *= sign_in_f64[None, :]
    if rot_out > 1:
        if (rc % rot_out) != 0:
            raise Fitq2FormatError(f"packed chunk rows {rc} not divisible by rot_out={rot_out}")
        out64 = _fwht_last_axis_f64(out64.T, rot_out).T
        if out_signs_f64 is None:
            assert out_signs_i32 is not None and out_signs_i32.size > 0
            out_signs_f64 = _unpack_sign_bits(out_signs_i32, rc).astype(np.float64)
        out64 *= out_signs_f64[:, None]
    return np.ascontiguousarray(out64.astype(np.float32))


def dequantize_linear_to_fp32(loaded: LoadedLinear) -> np.ndarray:
    """Dequantize and unrotate a ``LoadedLinear`` (``packed`` or ``plain8``) -> FP32 ``[N_loc, K_loc]``.

    Matches ``FORMAT.md §1.3`` original-basis unrotation in FP64, rounded once to FP32:
    ``W = diag(s_out) blockdiag(H_{rot_out}/sqrt(rot_out)) W_tilde blockdiag(H_{rot_in}/sqrt(rot_in)) diag(s_in)``.
    """
    N_loc, K_loc = loaded.shape_local
    if loaded.kind == "packed":
        ct = fitq2_code_spec(loaded.code)
        w_u32 = (
            np.ascontiguousarray(loaded.streams_i32)
            .view("<u4")
            .reshape(K_loc // 16, N_loc // 16, ct.W)
        )
        w_out_major = np.ascontiguousarray(w_u32.transpose(1, 0, 2)).reshape(-1, ct.W)
        q_tiles = decode_rings_v2(w_out_major, 256, ct).reshape(N_loc // 16, K_loc // 16, 16, 16)
        q = q_tiles.transpose(0, 2, 1, 3).reshape(N_loc, K_loc)
        w_tilde = (
            (q.astype(np.float32) - np.float32(loaded.centre))
            * np.float32(loaded.unit)
            * loaded.s_row_f32.astype(np.float32)[:, None]
        )
    else:
        if loaded.q_u8 is not None:
            q_u8 = loaded.q_u8
        else:
            q_u8 = untile_plain8_input_major(loaded.streams_i32, N_loc, K_loc)
        w_tilde = loaded.s_row_f32.astype(np.float32)[:, None] * (
            q_u8.astype(np.float32) - np.float32(128.0)
        )

    if loaded.rot_in <= 1 and loaded.rot_out <= 1:
        return np.ascontiguousarray(w_tilde, dtype=np.float32)

    out64 = w_tilde.astype(np.float64)
    if loaded.rot_in > 1:
        out64 = _fwht_last_axis_f64(out64, loaded.rot_in)
        out64 *= _unpack_sign_bits(loaded.sign_in_i32, K_loc).astype(np.float64)[None, :]
    if loaded.rot_out > 1:
        out64 = _fwht_last_axis_f64(out64.T, loaded.rot_out).T
        out64 *= _unpack_sign_bits(loaded.out_signs_i32, N_loc).astype(np.float64)[:, None]
    return np.ascontiguousarray(out64.astype(np.float32))


# ---------------------------------------------------------------------------
# On-demand Engram / PLE lookup table reader (int8row, packedrow & exact)
# ---------------------------------------------------------------------------

class Fitq2TableReader:
    """On-demand CPU row lookup for FITQ 2.0 ``int8row``, ``packedrow``, and ``exact`` tables.

    Performance & memory features:
      * Reads only requested rows from backing ``.safetensors`` shard(s) via ``os.preadv``
        so multi-hundred-gigabyte Engram tables never load into host RAM or GPU VRAM.
      * Optionally caches the per-row FP16 scale vector in RAM on open for ``int8row`` /
        ``packedrow`` tables (~1.43 GiB total across both DeepSeek-V4.1 tables), cutting
        random SSD/NVMe IOPS in half (toggle: ``VLLM_FITQ2_ENGRAM_SCALE_RAM=1|0``).
      * Provides coalesced ``advise_rows()`` issuing ``posix_fadvise(POSIX_FADV_WILLNEED)``.
      * Uses a bounded persistent ``ThreadPoolExecutor`` (``VLLM_FITQ2_ENGRAM_THREADS``,
        default 16) for offset-sorted parallel ``os.preadv`` into preallocated output buffers.
    """

    def __init__(
        self,
        name: str,
        rec: dict[str, Any],
        shard_path: Path,
        scale_loc: tuple[int, int] | None,
        data_loc: tuple[int, int],
        *,
        scale_shard_path: Path | None = None,
        scale_dtype: str | None = None,
        scale_shape: tuple[int, ...] | None = None,
        cache_scales_in_ram: bool | None = None,
        io_threads: int | None = None,
        parallel_min_rows: int = 32,
        max_scale_ram_bytes: int = 4 << 30,
    ) -> None:
        self.name = name
        self.kind = str(rec["kind"])
        if self.kind not in ("int8row", "packedrow", "exact"):
            raise Fitq2FormatError(
                f"table reader requires int8row, packedrow, or exact, got {self.kind!r}"
            )
        shape = rec["shape"]
        if len(shape) != 2:
            raise Fitq2FormatError(f"table {name!r} must be 2D, got shape={shape!r}")
        self.num_rows = int(shape[0])
        self.dim = int(shape[1])
        self.shard_path = Path(shard_path)
        self.scale_shard_path = Path(scale_shard_path) if scale_shard_path is not None else self.shard_path
        self._data_off, self._data_bytes = data_loc
        self._scale_off: int | None = None
        self._scale_bytes: int = 0
        self._scale_dtype: str | None = None
        self._scale_shape: tuple[int, ...] | None = None
        self._scale_cols: int = 0
        self._scale_row_bytes: int = 0
        self._scale_is_scalar: bool = False
        self._scalar_scale_f32: float | None = None

        self._exact_dtype: str | None = None
        self._code_spec: Fitq2CodeSpec | None = None
        self._unit: float = 1.0
        self._row_words: int = 0

        if self.kind == "packedrow":
            if scale_loc is None:
                raise Fitq2FormatError(f"{name!r}: packedrow table requires scale_loc")
            self._scale_off, self._scale_bytes = scale_loc
            self._scale_dtype = "F16"
            self._scale_cols = 1
            self._scale_row_bytes = 2
            self._code_spec = fitq2_code_spec(str(rec["code"]))
            self._unit = float(rec["unit"])
            self._row_words = packedrow_words(self.dim, self._code_spec)
            self._row_bytes = 4 * self._row_words
        elif self.kind == "int8row":
            if scale_loc is None:
                raise Fitq2FormatError(f"{name!r}: int8row table requires scale_loc")
            self._scale_off, self._scale_bytes = scale_loc
            self._scale_dtype = "F16"
            self._scale_cols = 1
            self._scale_row_bytes = 2
            self._row_bytes = self.dim
        else:  # kind == "exact"
            dt = str(rec.get("dtype", ""))
            if dt not in _EXACT_TABLE_DTYPES:
                raise Fitq2FormatError(
                    f"{name!r}: exact table dtype {dt!r} not in {sorted(_EXACT_TABLE_DTYPES)}"
                )
            self._exact_dtype = dt
            elem_b = FITQ2_DTYPES[dt][0]
            self._row_bytes = self.dim * elem_b
            if scale_loc is not None:
                sdt = str(scale_dtype or "U8")
                if sdt not in _EXACT_SCALE_DTYPES:
                    raise Fitq2FormatError(
                        f"{name!r}: unsupported exact table scale dtype {sdt!r}"
                    )
                ssh = tuple(int(x) for x in (scale_shape if scale_shape is not None else (self.num_rows,)))
                selem_b = _EXACT_SCALE_DTYPES[sdt]
                if ssh in ((), (1,), (1, 1)):
                    self._scale_is_scalar = True
                    self._scale_cols = 1
                    self._scale_row_bytes = selem_b
                elif len(ssh) == 1 and ssh[0] == self.num_rows:
                    self._scale_cols = 1
                    self._scale_row_bytes = selem_b
                elif len(ssh) == 2 and ssh[0] == self.num_rows and ssh[1] >= 1 and (self.dim % ssh[1]) == 0:
                    self._scale_cols = ssh[1]
                    self._scale_row_bytes = ssh[1] * selem_b
                else:
                    raise Fitq2FormatError(
                        f"{name!r}: incompatible companion scale shape {ssh} for table [{self.num_rows}, {self.dim}]"
                    )
                self._scale_off, self._scale_bytes = scale_loc
                self._scale_dtype = sdt
                self._scale_shape = ssh

        if cache_scales_in_ram is None:
            cache_scales_in_ram = (
                os.environ.get("VLLM_FITQ2_ENGRAM_SCALE_RAM", "1").strip() != "0"
            )
        self._cache_scales_requested = bool(cache_scales_in_ram)
        self._max_scale_ram_bytes = int(max_scale_ram_bytes)
        if io_threads is None:
            raw_thr = os.environ.get("VLLM_FITQ2_ENGRAM_THREADS", "16").strip()
            io_threads = int(raw_thr) if raw_thr else 16
        self._io_threads = max(1, int(io_threads))
        self._parallel_min_rows = max(1, int(parallel_min_rows))

        self._fd: int | None = None
        self._scale_fd: int | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._scale_ram_f16: np.ndarray | None = None
        self._exact_scale_ram: np.ndarray | None = None
        self._lock = threading.Lock()

        if self._cache_scales_requested:
            self._maybe_load_scale_ram()

    @property
    def scales_cached_in_ram(self) -> bool:
        return self._scale_ram_f16 is not None or self._exact_scale_ram is not None

    @property
    def scale_ram_bytes(self) -> int:
        if self._scale_ram_f16 is not None:
            return int(self._scale_ram_f16.nbytes)
        if self._exact_scale_ram is not None:
            return int(self._exact_scale_ram.nbytes)
        return 0

    def _maybe_load_scale_ram(self) -> None:
        if (
            self._scale_off is None
            or self._scale_is_scalar
            or self._scale_bytes <= 0
            or self._scale_bytes > self._max_scale_ram_bytes
        ):
            return
        if self.kind in ("int8row", "packedrow"):
            expected_bytes = 2 * self.num_rows
            if self._scale_bytes != expected_bytes:
                return
            sfd = self._ensure_scale_fd()
            arr = np.empty((self.num_rows,), dtype="<f2")
            _pread_full(sfd, memoryview(arr.view(np.uint8)), self._scale_off)
            self._scale_ram_f16 = arr
        else:  # exact with row-wise companion scale
            expected_bytes = self.num_rows * self._scale_row_bytes
            if self._scale_bytes != expected_bytes:
                return
            sfd = self._ensure_scale_fd()
            arr = np.empty((self.num_rows, self._scale_row_bytes), dtype=np.uint8)
            _pread_full(sfd, memoryview(arr.reshape(-1)), self._scale_off)
            self._exact_scale_ram = arr

    def _ensure_fd(self) -> int:
        if self._fd is None:
            with self._lock:
                if self._fd is None:
                    self._fd = os.open(self.shard_path, os.O_RDONLY)
        return self._fd

    def _ensure_scale_fd(self) -> int:
        if self.scale_shard_path == self.shard_path:
            return self._ensure_fd()
        if self._scale_fd is None:
            with self._lock:
                if self._scale_fd is None:
                    self._scale_fd = os.open(self.scale_shard_path, os.O_RDONLY)
        return self._scale_fd

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=self._io_threads,
                        thread_name_prefix="fitq2-engram-io",
                    )
        return self._pool

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
            if self._scale_fd is not None:
                os.close(self._scale_fd)
                self._scale_fd = None
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            self._scale_ram_f16 = None
            self._exact_scale_ram = None

    def __enter__(self) -> "Fitq2TableReader":
        self._ensure_fd()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _coalesce_and_fadvise(
        fd: int,
        sorted_ids: np.ndarray,
        base_off: int,
        row_bytes: int,
        coalesce_gap: int,
    ) -> int:
        fadvise_fn = getattr(os, "posix_fadvise", None)
        willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
        if fadvise_fn is None or willneed is None or sorted_ids.size == 0 or row_bytes <= 0:
            return 0
        offs = (base_off + sorted_ids * row_bytes).tolist()
        issued = 0
        span_start = offs[0]
        span_end = span_start + row_bytes
        for off in offs[1:]:
            if off - span_end <= coalesce_gap:
                if off + row_bytes > span_end:
                    span_end = off + row_bytes
            else:
                try:
                    fadvise_fn(fd, span_start, span_end - span_start, willneed)
                    issued += 1
                except OSError:
                    pass
                span_start = off
                span_end = off + row_bytes
        try:
            fadvise_fn(fd, span_start, span_end - span_start, willneed)
            issued += 1
        except OSError:
            pass
        return issued

    def advise_rows(
        self,
        row_ids: np.ndarray | Sequence[int],
        *,
        coalesce_gap: int = 4096,
    ) -> int:
        """Issue coalesced ``posix_fadvise(POSIX_FADV_WILLNEED)`` across shard fd(s).

        Returns the number of ``posix_fadvise`` calls issued (0 on platforms lacking
        ``os.posix_fadvise`` such as macOS, or when no valid IDs are provided).
        """
        ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return 0
        valid = ids[(ids >= 0) & (ids < self.num_rows)]
        if valid.size == 0:
            return 0
        uniq = np.unique(valid)
        fd = self._ensure_fd()
        issued = self._coalesce_and_fadvise(
            fd, uniq, self._data_off, self._row_bytes, coalesce_gap
        )
        if (
            self._scale_off is not None
            and not self._scale_is_scalar
            and not self.scales_cached_in_ram
        ):
            sfd = self._ensure_scale_fd()
            issued += self._coalesce_and_fadvise(
                sfd, uniq, self._scale_off, self._scale_row_bytes, coalesce_gap
            )
        return issued

    def _pread_unique_plane(
        self,
        fd: int,
        uniq_ids: np.ndarray,
        base_off: int,
        row_bytes: int,
        dst_u8: np.ndarray,
    ) -> None:
        u = int(uniq_ids.size)
        if u == 0 or row_bytes == 0:
            return
        mv = memoryview(dst_u8.reshape(-1))
        offs = (base_off + uniq_ids * row_bytes).tolist()

        def _worker(i0: int, i1: int) -> None:
            for idx in range(i0, i1):
                _pread_full(fd, mv[idx * row_bytes : (idx + 1) * row_bytes], offs[idx])

        if self._io_threads <= 1 or u < self._parallel_min_rows:
            _worker(0, u)
            return

        n_workers = min(self._io_threads, max(1, (u + 7) // 8))
        if n_workers <= 1:
            _worker(0, u)
            return
        pool = self._ensure_pool()
        step = (u + n_workers - 1) // n_workers
        futs = [
            pool.submit(_worker, s0, min(u, s0 + step))
            for s0 in range(0, u, step)
        ]
        for f in futs:
            f.result()

    def lookup_raw_rows(
        self,
        row_ids: np.ndarray | Sequence[int],
        *,
        allow_negative_zero: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read raw quantized/exact row bytes/words and scales for ``row_ids``.

        Deduplicates and sorts valid IDs by file offset, uses cached RAM scales when
        enabled (avoiding 2x random preads), and issues bounded multi-threaded
        ``os.preadv`` when ``n_unique >= parallel_min_rows``.
        """
        ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        n = int(ids.shape[0])
        fd = self._ensure_fd()
        rb = self._row_bytes

        neg_mask = ids < 0
        if bool(neg_mask.any()):
            if not allow_negative_zero:
                bad = int(ids[neg_mask][0])
                raise IndexError(f"{self.name}: negative row_id {bad}")
            valid = ~neg_mask
        else:
            valid = np.ones((n,), dtype=bool)

        valid_ids = ids[valid] if bool(neg_mask.any()) else ids
        if valid_ids.size > 0:
            max_id = int(valid_ids.max())
            if max_id >= self.num_rows:
                raise IndexError(f"{self.name}: row_id {max_id} >= num_rows {self.num_rows}")

        if self.kind in ("int8row", "packedrow"):
            if n == 0:
                raw_empty = (
                    np.full((0, self.dim), 128, dtype=np.uint8)
                    if self.kind == "int8row"
                    else np.zeros((0, self._row_words), dtype="<u4")
                )
                return raw_empty, np.zeros((0,), dtype="<f2"), valid

            uniq_ids, inv = np.unique(valid_ids, return_inverse=True)
            u = int(uniq_ids.size)
            is_identity = (not bool(neg_mask.any())) and u == n and bool(
                np.array_equal(uniq_ids, ids)
            )

            if self.kind == "int8row":
                uniq_raw = np.empty((u, self.dim), dtype=np.uint8)
            else:
                uniq_raw = np.empty((u, self._row_words), dtype="<u4")
            self._pread_unique_plane(fd, uniq_ids, self._data_off, rb, uniq_raw.view(np.uint8))

            if self._scale_ram_f16 is not None:
                uniq_scales = np.ascontiguousarray(self._scale_ram_f16[uniq_ids])
            else:
                assert self._scale_off is not None
                uniq_scales = np.empty((u,), dtype="<f2")
                self._pread_unique_plane(
                    self._ensure_scale_fd(),
                    uniq_ids,
                    self._scale_off,
                    2,
                    uniq_scales.view(np.uint8),
                )

            if is_identity:
                return uniq_raw, uniq_scales, valid

            if self.kind == "int8row":
                raw = np.full((n, self.dim), 128, dtype=np.uint8)
            else:
                raw = np.zeros((n, self._row_words), dtype="<u4")
            scales = np.zeros((n,), dtype="<f2")
            if u > 0:
                if not bool(neg_mask.any()):
                    raw[:] = uniq_raw[inv]
                    scales[:] = uniq_scales[inv]
                else:
                    raw[valid] = uniq_raw[inv]
                    scales[valid] = uniq_scales[inv]
            return raw, scales, valid

        # kind == "exact"
        has_row_scale = self._scale_off is not None and not self._scale_is_scalar
        srb = self._scale_row_bytes if has_row_scale else 0
        if n == 0:
            return np.zeros((0, rb), dtype=np.uint8), np.zeros((0, srb), dtype=np.uint8), valid

        uniq_ids, inv = np.unique(valid_ids, return_inverse=True)
        u = int(uniq_ids.size)
        is_identity = (not bool(neg_mask.any())) and u == n and bool(
            np.array_equal(uniq_ids, ids)
        )

        uniq_raw = np.empty((u, rb), dtype=np.uint8)
        self._pread_unique_plane(fd, uniq_ids, self._data_off, rb, uniq_raw)

        if has_row_scale:
            if self._exact_scale_ram is not None:
                uniq_scales = np.ascontiguousarray(self._exact_scale_ram[uniq_ids])
            else:
                assert self._scale_off is not None
                uniq_scales = np.empty((u, srb), dtype=np.uint8)
                self._pread_unique_plane(
                    self._ensure_scale_fd(), uniq_ids, self._scale_off, srb, uniq_scales
                )
        else:
            uniq_scales = np.zeros((u, 0), dtype=np.uint8)

        if is_identity:
            return uniq_raw, uniq_scales, valid

        raw_exact = np.zeros((n, rb), dtype=np.uint8)
        raw_scales = np.zeros((n, srb), dtype=np.uint8)
        if u > 0:
            if not bool(neg_mask.any()):
                raw_exact[:] = uniq_raw[inv]
                if has_row_scale:
                    raw_scales[:] = uniq_scales[inv]
            else:
                raw_exact[valid] = uniq_raw[inv]
                if has_row_scale:
                    raw_scales[valid] = uniq_scales[inv]
        return raw_exact, raw_scales, valid

    def read_rows(
        self,
        row_ids: np.ndarray | Sequence[int],
        *,
        out: np.ndarray | None = None,
        out_dtype: Any = np.float32,
        allow_negative_zero: bool = True,
    ) -> np.ndarray:
        """Read and dequantize/decode requested rows, optionally into preallocated ``out``."""
        raw, scales, valid = self.lookup_raw_rows(
            row_ids, allow_negative_zero=allow_negative_zero
        )
        n = int(raw.shape[0])
        if out is not None:
            if tuple(out.shape) != (n, self.dim):
                raise ValueError(
                    f"{self.name}: preallocated out shape {tuple(out.shape)} != ({n}, {self.dim})"
                )
            if n == 0:
                return out
        elif n == 0:
            return np.empty((0, self.dim), dtype=out_dtype)

        if self.kind == "int8row":
            scales_f32 = scales.astype(np.float32)
            decoded = scales_f32[:, None] * (raw.astype(np.float32) - np.float32(128.0))
        elif self.kind == "packedrow":
            scales_f32 = scales.astype(np.float32)
            assert self._code_spec is not None
            ct = self._code_spec
            nfull, r = divmod(self.dim, 256)
            pieces = []
            if nfull:
                pieces.append(
                    decode_rings_v2(raw[:, : ct.W * nfull].reshape(-1, ct.W), 256, ct).reshape(
                        n, 256 * nfull
                    )
                )
            if r:
                pieces.append(decode_rings_v2(raw[:, ct.W * nfull :], r, ct))
            q = np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]
            decoded = (
                (q.astype(np.float32) - np.float32(ct.centre))
                * np.float32(self._unit)
                * scales_f32[:, None]
            )
        else:  # kind == "exact"
            assert self._exact_dtype is not None
            decoded = _decode_exact_raw_to_f32(raw, self._exact_dtype, (n, self.dim))
            if self._scale_off is not None:
                assert self._scale_dtype is not None
                if self._scale_is_scalar:
                    if self._scalar_scale_f32 is None:
                        sbuf = np.empty(self._scale_row_bytes, dtype=np.uint8)
                        _pread_full(self._ensure_scale_fd(), memoryview(sbuf), self._scale_off)
                        self._scalar_scale_f32 = float(
                            _decode_exact_raw_to_f32(sbuf, self._scale_dtype, (1,))[0]
                        )
                    decoded = decoded * np.float32(self._scalar_scale_f32)
                else:
                    sc_f32 = _decode_exact_raw_to_f32(
                        scales, self._scale_dtype, (n, self._scale_cols)
                    )
                    if self._scale_cols == 1 or self._scale_cols == self.dim:
                        decoded = decoded * sc_f32
                    else:
                        block_cols = self.dim // self._scale_cols
                        decoded = (
                            decoded.reshape(n, self._scale_cols, block_cols) * sc_f32[:, :, None]
                        ).reshape(n, self.dim)

        if not bool(np.all(valid)):
            decoded[~valid] = 0.0
        if out is not None:
            np.copyto(out, decoded, casting="unsafe")
            return out
        return decoded.astype(out_dtype, copy=False)

    def lookup_rows(
        self,
        row_ids: np.ndarray | Sequence[int],
        *,
        out_dtype: Any = np.float32,
        allow_negative_zero: bool = True,
    ) -> np.ndarray:
        """Read and dequantize/decode requested rows -> ``[len(row_ids), dim]``."""
        return self.read_rows(
            row_ids,
            out=None,
            out_dtype=out_dtype,
            allow_negative_zero=allow_negative_zero,
        )


# ---------------------------------------------------------------------------
# Fast detector & main Fitq2Checkpoint loader
# ---------------------------------------------------------------------------

def is_fitq2_checkpoint(path: str | Path) -> bool:
    """Return True iff ``path`` points to a FITQ 2.0 folder or ``fitq_manifest.json``."""
    p = Path(path)
    man = p / FITQ2_MANIFEST_NAME if p.is_dir() else p
    if not man.is_file() or man.name != FITQ2_MANIFEST_NAME:
        return False
    try:
        doc = json.loads(man.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        isinstance(doc, dict)
        and doc.get("format") == FITQ2_FORMAT
        and doc.get("version") == FITQ2_VERSION
        and doc.get("tile_order") == FITQ2_TILE_ORDER
    )


class Fitq2Checkpoint:
    """Validated FITQ 2.0 sharded-safetensors checkpoint reader & TP packer."""

    def __init__(
        self,
        path: str | Path,
        *,
        allow_partial: bool = False,
        allow_trim: bool = False,
        verify_hashes: str = "open",  # "open" | "lazy" | "full"
        check_index: bool = True,
        check_shards: bool = True,
    ) -> None:
        if verify_hashes not in ("open", "lazy", "full"):
            raise ValueError(f"verify_hashes must be 'open', 'lazy', or 'full'; got {verify_hashes!r}")
        self.verify_hashes = verify_hashes
        self._verified_tensors: set[str] = set()

        p = Path(path)
        if p.is_dir():
            self.folder = p.resolve()
            man = self.folder / FITQ2_MANIFEST_NAME
            legacy = sorted(
                fn.name for fn in self.folder.iterdir()
                if fn.is_file() and fn.name.endswith(FITQ2_LEGACY_EXT)
            )
            if man.is_file() and legacy:
                raise Fitq2FormatError(
                    f"ambiguous folder {self.folder}: contains both {FITQ2_MANIFEST_NAME} and legacy {legacy}"
                )
            if not man.is_file():
                if legacy:
                    raise Fitq2FormatError(
                        f"legacy FITQ 1.0 binary file(s) {legacy} are not supported by FITQ 2.0 loader"
                    )
                raise Fitq2FormatError(f"no {FITQ2_MANIFEST_NAME} in {self.folder}")
            self.manifest_path = man
        else:
            if p.name.endswith(FITQ2_LEGACY_EXT):
                raise Fitq2FormatError(f"legacy FITQ 1.0 file {p.name!r} is not supported by FITQ 2.0 loader")
            if p.suffix == FITQ2_SAFETENSORS_EXT and (p.parent / FITQ2_MANIFEST_NAME).is_file():
                p = p.parent / FITQ2_MANIFEST_NAME
            if not p.is_file():
                raise Fitq2FormatError(f"manifest not found: {p}")
            self.manifest_path = p.resolve()
            self.folder = self.manifest_path.parent

        raw_bytes = self.manifest_path.read_bytes()
        try:
            stext = raw_bytes.decode("utf-8")
            hdr = json.loads(stext, object_pairs_hook=_pairs_no_dup, parse_constant=_bad_json_constant)
        except (UnicodeDecodeError, ValueError) as exc:
            raise Fitq2FormatError(f"invalid manifest JSON: {exc}") from exc
        if type(hdr) is not dict:
            raise Fitq2FormatError("manifest root must be a JSON object")

        want_top = {"format", "meta", "tensors", "tile_order", "version"}
        if set(hdr) != want_top:
            raise Fitq2FormatError(f"manifest keys {sorted(hdr)} != {sorted(want_top)}")
        if hdr["format"] != FITQ2_FORMAT:
            raise Fitq2FormatError(f"format {hdr['format']!r} != {FITQ2_FORMAT!r}")
        if not _is_int(hdr["version"]) or hdr["version"] != FITQ2_VERSION:
            raise Fitq2FormatError(f"version {hdr['version']!r} != {FITQ2_VERSION}")
        if hdr["tile_order"] != FITQ2_TILE_ORDER:
            raise Fitq2FormatError(f"tile_order {hdr['tile_order']!r} != {FITQ2_TILE_ORDER!r}")
        if type(hdr["meta"]) is not dict:
            raise Fitq2FormatError("meta must be a JSON object")
        if type(hdr["tensors"]) is not dict or not hdr["tensors"]:
            raise Fitq2FormatError("tensors must be a non-empty JSON object")

        self._manifest_bytes = raw_bytes
        self.meta: dict[str, Any] = hdr["meta"]
        self.tensors: dict[str, dict[str, Any]] = hdr["tensors"]
        self.snapshot: str = str(self.meta.get("snapshot", "2.0"))
        if self.snapshot not in ("2.0", "2.0-dev"):
            raise Fitq2FormatError(f"unsupported meta.snapshot {self.snapshot!r}")

        self.names: dict[str, str] = self._validate_meta(
            allow_partial=allow_partial, allow_trim=allow_trim
        )
        self.shards: list[dict[str, Any]] = list(self.meta["shards"])
        self._shard_paths: list[Path] = [self.folder / s["file"] for s in self.shards]
        self._shard_headers: list[dict[str, Any]] = []
        self._shard_data_offsets: list[int] = []
        self._part_locs: dict[str, dict[str, tuple[int, int]]] = {}
        self._open_tables: list[Fitq2TableReader] = []
        self._shards_parsed: bool = bool(check_shards)
        self._num_main_layers_cache: int | None = None

        if check_shards:
            self._parse_shards()
            self._validate_records_and_layout(check_index=check_index)
        else:
            self._validate_records_manifest_only(check_index=check_index)
        self.weights_sha256: str = self._validate_integrity()
        # Raw manifest JSON bytes are only needed for signature verification above.
        self._manifest_bytes = b""

    # ------------------------------------------------------------------
    # Normative validation
    # ------------------------------------------------------------------

    def _validate_meta(self, *, allow_partial: bool, allow_trim: bool) -> dict[str, str]:
        meta = self.meta
        for forbidden in ("sizes", "stats"):
            if forbidden in meta:
                raise Fitq2FormatError(f"meta.{forbidden} is forbidden in FITQ 2.0 manifests")

        mn = meta.get("names")
        if (
            type(mn) is not dict
            or set(mn) != {"embedding", "experts", "head", "layers"}
            or not all(type(mn[k]) is str and mn[k] for k in mn)
        ):
            raise Fitq2FormatError(
                "meta.names must contain non-empty strings for embedding, experts, head, layers"
            )

        if "optional_extensions" in meta and type(meta["optional_extensions"]) is not dict:
            raise Fitq2FormatError("meta.optional_extensions must be a JSON object when present")

        # Hard-fail unknown meta.required_features
        self.required_features: list[str] = []
        if "required_features" in meta:
            rf = meta["required_features"]
            if not (type(rf) is list and all(type(x) is str and x for x in rf) and rf == sorted(set(rf))):
                raise Fitq2FormatError(
                    f"meta.required_features must be a sorted list of distinct non-empty strings: {rf!r}"
                )
            unknown = [x for x in rf if x not in KNOWN_REQUIRED_FEATURES_V2]
            if unknown:
                raise Fitq2FormatError(
                    f"meta.required_features requests unsupported feature(s) {unknown}; "
                    f"supported={sorted(KNOWN_REQUIRED_FEATURES_V2)}"
                )
            self.required_features = list(rf)

        # meta.partial (required in v2)
        if "partial" not in meta:
            raise Fitq2FormatError("meta.partial is required in FITQ 2.0 (null or {'layers': [...]})")
        partial = meta["partial"]
        if partial is not None:
            if not (
                type(partial) is dict
                and set(partial) in ({"layers"}, {"layers", "ends"})
                and type(partial["layers"]) is list
                and bool(partial["layers"])
                and all(_is_int(l) and l >= 0 for l in partial["layers"])
                and partial["layers"] == sorted(set(partial["layers"]))
                and partial.get("ends", True) is True
            ):
                raise Fitq2FormatError(f"malformed meta.partial: {partial!r}")
            if not allow_partial:
                raise Fitq2FormatError(
                    f"refusing partial checkpoint meta.partial={partial!r} (pass allow_partial=True to override)"
                )

        # meta.trim (optional non-complete marker)
        if meta.get("trim") is not None and not (allow_trim or allow_partial):
            raise Fitq2FormatError(
                f"refusing trimmed checkpoint meta.trim={meta['trim']!r} (pass allow_trim=True to override)"
            )

        # meta.a8_block_size (optional, default 128; valid: None or pow2 >= 16)
        if "a8_block_size" in meta:
            a8 = meta["a8_block_size"]
            if a8 is not None and not (_is_pow2(a8) and a8 >= 16):
                raise Fitq2FormatError(
                    f"meta.a8_block_size must be null or a power of 2 >= 16, got {a8!r}"
                )
            self.a8_block_size: int | None = a8
        else:
            self.a8_block_size = FITQ2_DEFAULT_A8_BLOCK_SIZE

        # meta.shards
        shards = meta.get("shards")
        if type(shards) is not list or not shards:
            raise Fitq2FormatError("meta.shards must be a non-empty list")
        seen_files: set[str] = set()
        for idx, sm in enumerate(shards):
            if type(sm) is not dict:
                raise Fitq2FormatError(f"meta.shards[{idx}] must be an object")
            extra = set(sm) - {"file", "bytes", "data_offset", "sha256", "group"}
            if extra:
                raise Fitq2FormatError(f"meta.shards[{idx}] has unknown keys {sorted(extra)}")
            fn, nb, doff, sha = sm.get("file"), sm.get("bytes"), sm.get("data_offset"), sm.get("sha256")
            if (
                type(fn) is not str
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", fn)
                or fn in (".", "..")
                or not fn.endswith(FITQ2_SAFETENSORS_EXT)
            ):
                raise Fitq2FormatError(f"meta.shards[{idx}].file invalid: {fn!r}")
            if fn in seen_files:
                raise Fitq2FormatError(f"duplicate shard filename {fn!r}")
            seen_files.add(fn)
            if not _is_int(nb) or nb <= 0 or (nb % FITQ2_SHARD_ALIGN_BYTES) != 0:
                raise Fitq2FormatError(
                    f"meta.shards[{idx}].bytes={nb!r} must be a positive multiple of {FITQ2_SHARD_ALIGN_BYTES}"
                )
            if not _is_int(doff) or doff <= 0 or (doff % FITQ2_ALIGN_BYTES) != 0 or doff >= nb:
                raise Fitq2FormatError(
                    f"meta.shards[{idx}].data_offset={doff!r} must be {FITQ2_ALIGN_BYTES}-byte aligned in (0, bytes)"
                )
            if type(sha) is not str or not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise Fitq2FormatError(f"meta.shards[{idx}].sha256 invalid: {sha!r}")

        return dict(mn)

    def _parse_shards(self) -> None:
        for sm, sp in zip(self.shards, self._shard_paths):
            if not sp.is_file():
                raise Fitq2FormatError(f"missing shard file {sp}")
            sz = sp.stat().st_size
            if sz != sm["bytes"]:
                raise Fitq2FormatError(f"shard {sm['file']!r} size {sz} != manifest {sm['bytes']}")
            if sz < 8 or (sz % FITQ2_SHARD_ALIGN_BYTES) != 0:
                raise Fitq2FormatError(f"shard {sm['file']!r} size {sz} not {FITQ2_SHARD_ALIGN_BYTES}-aligned")
            with open(sp, "rb") as sf:
                (hlen,) = struct.unpack("<Q", sf.read(8))
                doff = 8 + hlen
                if hlen == 0 or doff > sz or doff != sm["data_offset"] or (doff % FITQ2_ALIGN_BYTES) != 0:
                    raise Fitq2FormatError(
                        f"shard {sm['file']!r} data_offset {doff} invalid or != manifest {sm['data_offset']}"
                    )
                raw = sf.read(hlen)
            try:
                st_hdr = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_pairs_no_dup,
                    parse_constant=_bad_json_constant,
                )
            except (UnicodeDecodeError, ValueError) as exc:
                raise Fitq2FormatError(f"shard {sm['file']!r} invalid safetensors header: {exc}") from exc
            if type(st_hdr) is not dict:
                raise Fitq2FormatError(f"shard {sm['file']!r} safetensors header not a JSON object")
            smeta = st_hdr.get("__metadata__")
            if (
                type(smeta) is not dict
                or smeta.get("format") != "fitq"
                or smeta.get("tile_order") != FITQ2_TILE_ORDER
            ):
                raise Fitq2FormatError(f"shard {sm['file']!r} missing FITQ 2.0 __metadata__")

            data_len = sz - doff
            spans: list[tuple[int, int, str]] = []
            for k, v in st_hdr.items():
                if k == "__metadata__":
                    continue
                if type(v) is not dict:
                    raise Fitq2FormatError(f"shard {sm['file']!r} entry {k!r} not an object")
                dt, sh, offs = v.get("dtype"), v.get("shape"), v.get("data_offsets")
                if dt not in FITQ2_DTYPES:
                    raise Fitq2FormatError(f"shard {sm['file']!r} entry {k!r} invalid dtype {dt!r}")
                if type(sh) is not list or not all(_is_int(x) and x >= 0 for x in sh):
                    raise Fitq2FormatError(f"shard {sm['file']!r} entry {k!r} invalid shape {sh!r}")
                if (
                    type(offs) is not list
                    or len(offs) != 2
                    or not (_is_int(offs[0]) and _is_int(offs[1]))
                    or not (0 <= offs[0] <= offs[1] <= data_len)
                ):
                    raise Fitq2FormatError(f"shard {sm['file']!r} entry {k!r} invalid data_offsets {offs!r}")
                nb = offs[1] - offs[0]
                if nb != math.prod(sh) * FITQ2_DTYPES[dt][0]:
                    raise Fitq2FormatError(f"shard {sm['file']!r} entry {k!r} byte span mismatch")
                if not _is_pad_st_name(k):
                    if (nb >= FITQ2_ALIGN_BYTES or k.endswith(_ALIGNED_PART_SUFFIXES)) and (
                        offs[0] % FITQ2_ALIGN_BYTES != 0
                    ):
                        raise Fitq2FormatError(
                            f"shard {sm['file']!r} tensor {k!r} offset {offs[0]} not 256-byte aligned"
                        )
                spans.append((offs[0], offs[1], k))
            spans.sort()
            pos = 0
            for s0, s1, k in spans:
                if s0 != pos:
                    raise Fitq2FormatError(
                        f"shard {sm['file']!r} tensor {k!r} offset {s0} != contiguous {pos}"
                    )
                pos = s1
            if pos != data_len:
                raise Fitq2FormatError(f"shard {sm['file']!r} end {pos} != data_len {data_len}")

            self._shard_headers.append(st_hdr)
            self._shard_data_offsets.append(doff)

    @staticmethod
    def _expected_part_spec(name: str, rec: dict[str, Any], pn: str) -> tuple[str, str, list[int], int]:
        kind, shape = rec["kind"], rec["shape"]
        if kind == "exact" and pn == "data":
            return name, rec["dtype"], list(shape), math.prod(shape) * FITQ2_DTYPES[rec["dtype"]][0]
        if kind == "signs" and pn == "bits":
            nw = (rec["n"] + 31) // 32
            return f"{name}.signs", "U32", [nw], 4 * nw
        if kind == "packed":
            N, K = shape
            if pn == "streams":
                ct = fitq2_code_spec(rec["code"])
                return f"{name}.streams", "U32", [K // 16, N // 16, ct.W], (K // 16) * (N // 16) * ct.W * 4
            if pn == "s_row":
                return f"{name}.s_row", "F32", [N], 4 * N
            if pn == "out_signs":
                nw = (N + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "plain8":
            N, K = shape
            if pn == "u8":
                return f"{name}.q", "U8", [N, K], N * K
            if pn == "s_row":
                return f"{name}.s_row", "F32", [N], 4 * N
            if pn == "out_signs":
                nw = (N + 31) // 32
                return f"{name}.out_signs", "U32", [nw], 4 * nw
        if kind == "int8row":
            R, d = shape
            if pn == "u8":
                return f"{name}.q", "U8", [R, d], R * d
            if pn == "scale":
                return f"{name}.scales", "F16", [R], 2 * R
        if kind == "packedrow":
            R, d = shape
            if pn == "streams":
                ct = fitq2_code_spec(rec["code"])
                rw = packedrow_words(d, ct)
                return f"{name}.streams", "U32", [R, rw], 4 * R * rw
            if pn == "scale":
                return f"{name}.scales", "F16", [R], 2 * R
        raise Fitq2FormatError(f"tensors[{name!r}].parts[{pn!r}]: unexpected part for kind {kind!r}")

    def _validate_records_and_layout(self, *, check_index: bool) -> None:
        expected_wm: dict[str, str] = {}
        shard_used_keys: list[set[str]] = [set() for _ in self.shards]

        for name, rec in sorted(self.tensors.items()):
            f = f"tensors[{name!r}]"
            if type(rec) is not dict:
                raise Fitq2FormatError(f"{f}: record is not an object")
            kind = rec.get("kind")
            if type(kind) is not str:
                raise Fitq2FormatError(f"{f}.kind must be a string")
            if kind in RETIRED_KINDS_V2:
                raise Fitq2FormatError(f"{f}.kind={kind!r} is retired and illegal in FITQ 2.0")
            if kind not in KIND_EXTRA_KEYS_V2:
                raise Fitq2FormatError(f"{f}.kind={kind!r} is unknown in FITQ 2.0")
            want_keys = COMMON_RECORD_KEYS | KIND_EXTRA_KEYS_V2[kind]
            if set(rec) != want_keys:
                missing = sorted(want_keys - set(rec))
                extra = sorted(set(rec) - want_keys)
                raise Fitq2FormatError(f"{f}: key mismatch (missing={missing}, extra={extra})")
            si = rec["shard"]
            if not _is_int(si) or si < 0 or si >= len(self.shards):
                raise Fitq2FormatError(f"{f}.shard={si!r} out of range 0..{len(self.shards) - 1}")
            shape = rec["shape"]
            if type(shape) is not list or not all(_is_int(x) and x >= 0 for x in shape):
                raise Fitq2FormatError(f"{f}.shape={shape!r} invalid")

            if kind in ("packed", "packedrow"):
                code = rec["code"]
                if type(code) is not str:
                    raise Fitq2FormatError(f"{f}.code must be a string")
                if code in LEGACY_V1_CODES:
                    raise Fitq2FormatError(f"{f}.code={code!r}: legacy FITQ 1.0 codes are illegal in FITQ 2.0")
                if code not in FITQ2_TRELLIS_CODES:
                    raise Fitq2FormatError(f"{f}.code={code!r} is not a valid FITQ 2.0 fq code")
                u = rec["unit"]
                if type(u) is not float or not (math.isfinite(u) and u > 0) or float(np.float32(u)) != u:
                    raise Fitq2FormatError(f"{f}.unit={u!r} must be an exact finite positive FP32 float")

            if kind == "packed":
                if rec["tile_order"] != FITQ2_TILE_ORDER:
                    raise Fitq2FormatError(f"{f}.tile_order={rec['tile_order']!r} != {FITQ2_TILE_ORDER!r}")

            if kind in ("packed", "plain8"):
                if len(shape) != 2 or min(shape) < 16 or (shape[0] % 16) != 0 or (shape[1] % 16) != 0:
                    raise Fitq2FormatError(f"{f}.shape={shape} must be [N, K] positive multiples of 16")
                N, K = shape
                ri, ro = rec["rot_in"], rec["rot_out"]
                if not _is_pow2(ri) or (K % ri) != 0:
                    raise Fitq2FormatError(f"{f}.rot_in={ri!r} must be a power of 2 dividing K={K}")
                if not _is_pow2(ro) or (N % ro) != 0:
                    raise Fitq2FormatError(f"{f}.rot_out={ro!r} must be a power of 2 dividing N={N}")
                sin = rec["sign_in"]
                if (sin is None) != (ri == 1):
                    raise Fitq2FormatError(f"{f}.sign_in={sin!r} inconsistent with rot_in={ri}")
                if sin is not None:
                    srec = self.tensors.get(sin)
                    if type(srec) is not dict or srec.get("kind") != "signs":
                        raise Fitq2FormatError(f"{f}.sign_in={sin!r} does not name a signs tensor")
                    if srec.get("n") != K or srec.get("block") != ri:
                        raise Fitq2FormatError(
                            f"{f}.sign_in={sin!r} has (n={srec.get('n')}, block={srec.get('block')}), "
                            f"expected ({K}, {ri})"
                        )
            elif kind == "packedrow":
                R, d = shape
                ct = fitq2_code_spec(rec["code"])
                if R < 1 or d < 32 or (d % 32) != 0 or (ct.V == 16 and (d % 64) != 0):
                    raise Fitq2FormatError(f"{f}.shape={shape} invalid for packedrow code={ct.name}")
                r = d % 256
                if r:
                    ns = r // ct.V
                    if ns * ct.kS_c < ct.L or (ns % 4) != 0:
                        raise Fitq2FormatError(f"{f}.shape={shape}: invalid tail ring for {ct.name}")
            elif kind == "int8row":
                if len(shape) != 2 or min(shape) < 1:
                    raise Fitq2FormatError(f"{f}.shape={shape} invalid for int8row")
            elif kind == "exact":
                if rec["dtype"] not in FITQ2_DTYPES or math.prod(shape) < 1:
                    raise Fitq2FormatError(f"{f}: invalid exact dtype={rec['dtype']!r} or shape={shape}")
            elif kind == "signs":
                n, b = rec["n"], rec["block"]
                if len(shape) != 1 or not _is_int(n) or n != shape[0] or n < 1 or not _is_pow2(b) or (n % b) != 0:
                    raise Fitq2FormatError(f"{f}: invalid signs n={n}, block={b}, shape={shape}")

            # Verify expected parts exist in shard with matching dtype/shape/bytes
            want_parts = self._required_part_names(rec)
            if set(rec["parts"]) != want_parts:
                raise Fitq2FormatError(f"{f}.parts={sorted(rec['parts'])} != {sorted(want_parts)}")
            st_hdr = self._shard_headers[si]
            doff = self._shard_data_offsets[si]
            locs: dict[str, tuple[int, int]] = {}
            for pn, st_name in sorted(rec["parts"].items()):
                wnm, wdt, wsh, wnb = self._expected_part_spec(name, rec, pn)
                if st_name != wnm or st_name not in st_hdr or _is_pad_st_name(st_name):
                    raise Fitq2FormatError(
                        f"{f}.parts[{pn!r}]={st_name!r} missing or != expected {wnm!r} in shard {si}"
                    )
                ent = st_hdr[st_name]
                s0, s1 = ent["data_offsets"]
                nb = s1 - s0
                if ent["dtype"] != wdt or ent["shape"] != wsh or nb != wnb:
                    raise Fitq2FormatError(
                        f"{f}.parts[{pn!r}] shard has ({ent['dtype']}, {ent['shape']}, {nb}B) "
                        f"!= expected ({wdt}, {wsh}, {wnb}B)"
                    )
                if st_name in expected_wm:
                    raise Fitq2FormatError(f"duplicate safetensors key {st_name!r}")
                locs[pn] = (doff + s0, nb)
                shard_used_keys[si].add(st_name)
                expected_wm[st_name] = self.shards[si]["file"]
            self._part_locs[name] = locs

        for si, (sm, st_hdr) in enumerate(zip(self.shards, self._shard_headers)):
            actual = {k for k in st_hdr if k != "__metadata__" and not _is_pad_st_name(k)}
            if actual != shard_used_keys[si]:
                extra = sorted(actual - shard_used_keys[si])[:4]
                raise Fitq2FormatError(f"shard {sm['file']!r} has unlisted keys {extra}")

        if check_index:
            idx_path = self.folder / _index_name_for_shards(self.shards)
            if not idx_path.is_file():
                raise Fitq2FormatError(f"missing safetensors index {idx_path.name!r}")
            try:
                idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise Fitq2FormatError(f"unreadable index {idx_path.name!r}: {exc}") from exc
            if type(idx_doc) is not dict or idx_doc.get("weight_map") != expected_wm:
                raise Fitq2FormatError(f"{idx_path.name} weight_map does not match fitq_manifest.json")

    def _validate_records_manifest_only(self, *, check_index: bool) -> None:
        """Validate manifest tensor schemas + index without requiring shard files on disk."""
        expected_wm: dict[str, str] = {}
        n_shards = len(self.shards)
        for name, rec in self.tensors.items():
            if type(rec) is not dict:
                raise Fitq2FormatError(f"tensors[{name!r}] must be an object")
            kind = rec.get("kind")
            if kind in RETIRED_KINDS_V2:
                raise Fitq2FormatError(f"{name!r}: retired FITQ 1.0 kind {kind!r} refused in v2")
            if kind not in KIND_EXTRA_KEYS_V2:
                raise Fitq2FormatError(f"{name!r}: unknown kind {kind!r}")
            want_keys = COMMON_RECORD_KEYS | KIND_EXTRA_KEYS_V2[kind]
            if set(rec) != want_keys:
                raise Fitq2FormatError(f"{name!r}: record keys mismatch")
            si = rec.get("shard")
            if not _is_int(si) or not (0 <= si < n_shards):
                raise Fitq2FormatError(f"{name!r}: invalid shard index {si!r}")
            want_parts = self._required_part_names(rec)
            if set(rec.get("parts", {})) != want_parts:
                raise Fitq2FormatError(f"{name!r}: parts mismatch")
            for pn, st_name in sorted(rec["parts"].items()):
                wnm, _, _, _ = self._expected_part_spec(name, rec, pn)
                if st_name != wnm:
                    raise Fitq2FormatError(f"{name!r}.parts[{pn!r}]={st_name!r} != {wnm!r}")
                expected_wm[st_name] = self.shards[si]["file"]
        if check_index:
            idx_path = self.folder / _index_name_for_shards(self.shards)
            if idx_path.is_file():
                idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
                if type(idx_doc) is not dict or idx_doc.get("weight_map") != expected_wm:
                    raise Fitq2FormatError(f"{idx_path.name} weight_map does not match fitq_manifest.json")

    @staticmethod
    def _required_part_names(rec: dict[str, Any]) -> set[str]:
        kind = rec["kind"]
        if kind == "packed":
            p = {"streams", "s_row"}
            if rec["rot_out"] > 1:
                p.add("out_signs")
            return p
        if kind == "plain8":
            p = {"u8", "s_row"}
            if rec["rot_out"] > 1:
                p.add("out_signs")
            return p
        if kind == "int8row":
            return {"scale", "u8"}
        if kind == "packedrow":
            return {"scale", "streams"}
        if kind == "exact":
            return {"data"}
        return {"bits"}

    def _validate_integrity(self) -> str:
        meta = self.meta
        for k in ("tensor_sha256", "weights_sha256", "signature"):
            if k not in meta:
                raise Fitq2FormatError(f"meta.{k} missing")
        ts = meta["tensor_sha256"]
        if type(ts) is not dict or set(ts) != set(self.tensors):
            raise Fitq2FormatError("meta.tensor_sha256 keys do not match tensors")

        s = self._manifest_bytes.decode("latin-1")
        top = _object_spans(s, _ws(s, 0))
        msp = _object_spans(s, top["meta"][0])
        a, b = msp["signature"]
        if not re.fullmatch(r'"[0-9a-f]{64}"', s[a:b]):
            raise Fitq2FormatError("meta.signature must be 64 lowercase hex digits")
        got_sig = hashlib.sha256(
            self._manifest_bytes[: a + 1] + b"0" * 64 + self._manifest_bytes[b - 1 :]
        ).hexdigest()
        if meta["signature"] != got_sig:
            raise Fitq2FormatError(f"meta.signature mismatch: manifest={meta['signature']!r}, got={got_sig!r}")

        got_wsha = logical_weights_sha256_v2(ts, self.tensors)
        if meta["weights_sha256"] != got_wsha:
            raise Fitq2FormatError(
                f"meta.weights_sha256 mismatch: manifest={meta['weights_sha256']!r}, got={got_wsha!r}"
            )

        if self.verify_hashes == "full":
            for sm, sp in zip(self.shards, self._shard_paths):
                got_sh = _sha256_file(sp)
                if got_sh != sm["sha256"]:
                    raise Fitq2FormatError(f"shard {sm['file']!r} sha256 mismatch")
            for name in sorted(self.tensors):
                self.verify_tensor_hash(name)
            sf = meta.get("source_files")
            if sf is not None:
                if type(sf) is not dict:
                    raise Fitq2FormatError("meta.source_files must be an object")
                for fn, ent in sorted(sf.items()):
                    fp = self.folder / fn
                    if not fp.is_file() or fp.stat().st_size != ent["bytes"] or _sha256_file(fp) != ent["sha256"]:
                        raise Fitq2FormatError(f"meta.source_files[{fn!r}] verification failed")
        return got_wsha

    def verify_tensor_hash(self, name: str) -> None:
        """Verify ``meta.tensor_sha256[name]`` against on-disk shard bytes."""
        if name in self._verified_tensors:
            return
        rec = self.tensors[name]
        sp = self._shard_paths[rec["shard"]]
        locs = self._part_locs[name]
        h = hashlib.sha256()
        with open(sp, "rb") as f:
            for pn in sorted(rec["parts"]):
                off, nb = locs[pn]
                f.seek(off)
                rem = nb
                while rem > 0:
                    chunk = f.read(min(rem, 1 << 22))
                    if not chunk:
                        raise IOError(f"unexpected EOF verifying {name}.{pn}")
                    h.update(chunk)
                    rem -= len(chunk)
        want = self.meta["tensor_sha256"][name]
        got = h.hexdigest()
        if got != want:
            raise Fitq2FormatError(f"meta.tensor_sha256[{name!r}] mismatch: {want!r} != {got!r}")
        self._verified_tensors.add(name)

    def _maybe_lazy_verify(self, name: str) -> None:
        if self.verify_hashes == "lazy":
            self.verify_tensor_hash(name)

    # ------------------------------------------------------------------
    # Low-level part access
    # ------------------------------------------------------------------

    def part_location(self, name: str, part: str) -> tuple[Path, int, int]:
        """Return ``(shard_path, file_offset, nbytes)`` for ``tensors[name].parts[part]``."""
        rec = self.tensors[name]
        off, nb = self._part_locs[name][part]
        return self._shard_paths[rec["shard"]], off, nb

    def read_part_array(self, name: str, part: str, dtype: Any) -> np.ndarray:
        self._maybe_lazy_verify(name)
        sp, off, nb = self.part_location(name, part)
        dt = np.dtype(dtype)
        if nb % dt.itemsize != 0:
            raise Fitq2FormatError(f"{name}.{part}: {nb}B not divisible by {dt}")
        out = np.empty(nb // dt.itemsize, dtype=dt)
        fd = os.open(sp, os.O_RDONLY)
        try:
            _pread_full(fd, memoryview(out.view(np.uint8)), off)
        finally:
            os.close(fd)
        return out

    def load_signs(
        self,
        name: str,
        ranges: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        """Load a ``signs`` tensor (or sliced bit ranges) as contiguous ``int32``."""
        rec = self.tensors[name]
        if rec["kind"] != "signs":
            raise Fitq2FormatError(f"{name!r} has kind={rec['kind']!r}, expected 'signs'")
        raw_u32 = self.read_part_array(name, "bits", "<u4")
        if ranges is None:
            return np.ascontiguousarray(raw_u32).view(np.int32)
        return slice_sign_bits(raw_u32, ranges)

    def load_exact(self, name: str) -> np.ndarray:
        """Load an ``exact`` tensor in its native NumPy storage dtype (BF16 -> uint16, F8 -> uint8)."""
        rec = self.tensors[name]
        if rec["kind"] != "exact":
            raise Fitq2FormatError(f"{name!r} has kind={rec['kind']!r}, expected 'exact'")
        _, np_dt = FITQ2_DTYPES[rec["dtype"]]
        arr = self.read_part_array(name, "data", np_dt).reshape(rec["shape"])
        if rec["dtype"] == "BOOL" and np.any(arr > 1):
            raise Fitq2FormatError(f"{name!r}: BOOL byte other than 0 or 1")
        return arr

    # ------------------------------------------------------------------
    # Non-MoE Linear projections (packed & plain8: attn, shared, lm_head, mtp)
    # ------------------------------------------------------------------

    def load_linear(
        self,
        name: str,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        sharding: str = "none",
        tile_plain8: bool = False,
    ) -> LoadedLinear:
        """Load and TP-slice a ``packed`` or ``plain8`` linear projection."""
        if name not in self.tensors:
            raise KeyError(f"tensor {name!r} not in fitq_manifest.json")
        if not (0 <= tp_rank < tp_size):
            raise Fitq2TPCompatibilityError(f"invalid tp_rank={tp_rank} for tp_size={tp_size}")
        rec = self.tensors[name]
        kind = rec["kind"]
        if kind not in ("packed", "plain8"):
            raise Fitq2FormatError(f"{name!r}: expected packed or plain8 linear, got kind={kind!r}")

        N_full, K_full = int(rec["shape"][0]), int(rec["shape"][1])
        rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])
        N_loc, K_loc = validate_tp_linear(
            (N_full, K_full),
            rot_in=rot_in,
            rot_out=rot_out,
            tp_size=tp_size,
            sharding=sharding,
            a8_block_size=self.a8_block_size,
            name=name,
        )

        self._maybe_lazy_verify(name)
        s_row_full = self.read_part_array(name, "s_row", "<f4")
        out_signs_full = (
            self.read_part_array(name, "out_signs", "<u4") if rot_out > 1 else None
        )
        sign_in_name = rec["sign_in"]
        sign_in_full = (
            self.read_part_array(sign_in_name, "bits", "<u4") if sign_in_name is not None else None
        )

        # Compute TP slice coordinates
        if sharding == "none" or tp_size == 1:
            n_ranges = [(0, N_full)]
            k_range = (0, K_full)
        elif sharding == "col":
            n0 = tp_rank * N_loc
            n_ranges = [(n0, n0 + N_loc)]
            k_range = (0, K_full)
        elif sharding == "col_fused2":
            I_full = N_full // 2
            I_loc = N_loc // 2
            i0 = tp_rank * I_loc
            n_ranges = [(i0, i0 + I_loc), (I_full + i0, I_full + i0 + I_loc)]
            k_range = (0, K_full)
        else:  # sharding == "row"
            k0 = tp_rank * K_loc
            n_ranges = [(0, N_full)]
            k_range = (k0, k0 + K_loc)

        # Slice s_row
        if len(n_ranges) == 1 and n_ranges[0] == (0, N_full):
            s_row_loc = np.ascontiguousarray(s_row_full)
        elif len(n_ranges) == 1:
            a, b = n_ranges[0]
            s_row_loc = np.ascontiguousarray(s_row_full[a:b])
        else:
            s_row_loc = np.ascontiguousarray(
                np.concatenate([s_row_full[a:b] for a, b in n_ranges], axis=0)
            )

        # Slice signs
        if rot_out > 1:
            assert out_signs_full is not None
            out_signs_loc = slice_sign_bits(out_signs_full, n_ranges)
        else:
            out_signs_loc = np.empty((0,), dtype=np.int32)

        if rot_in > 1:
            assert sign_in_full is not None
            sign_in_loc = slice_sign_bits(sign_in_full, [k_range])
        else:
            sign_in_loc = np.empty((0,), dtype=np.int32)

        a8_bs = 0 if self.a8_block_size is None else int(self.a8_block_size)

        if kind == "packed":
            code = str(rec["code"])
            spec = fitq2_code_spec(code)
            W = spec.W
            k0, k1 = k_range
            if sharding == "row" and tp_size > 1:
                # Contiguous K-slab read from disk!
                sp, base_off, _ = self.part_location(name, "streams")
                slab_words = (N_full // 16) * W
                n_slabs = K_loc // 16
                byte_off = base_off + (k0 // 16) * slab_words * 4
                streams_u32 = np.empty((n_slabs, N_full // 16, W), dtype="<u4")
                fd = os.open(sp, os.O_RDONLY)
                try:
                    _pread_full(fd, memoryview(streams_u32.view(np.uint8)), byte_off)
                finally:
                    os.close(fd)
                streams_loc = np.ascontiguousarray(streams_u32).view(np.int32)
            else:
                streams_full = self.read_part_array(name, "streams", "<u4").reshape(
                    K_full // 16, N_full // 16, W
                )
                if len(n_ranges) == 1 and n_ranges[0] == (0, N_full):
                    streams_loc = np.ascontiguousarray(streams_full).view(np.int32)
                elif len(n_ranges) == 1:
                    a, b = n_ranges[0]
                    streams_loc = np.ascontiguousarray(streams_full[:, a // 16 : b // 16, :]).view(
                        np.int32
                    )
                else:
                    # Fused gate_up: concatenate along N/16 per K-slab, preserving input_major!
                    parts = [streams_full[:, a // 16 : b // 16, :] for a, b in n_ranges]
                    streams_loc = np.ascontiguousarray(np.concatenate(parts, axis=1)).view(np.int32)

            return LoadedLinear(
                name=name,
                kind="packed",
                code=code,
                code_id=spec.code_id,
                role=str(rec["role"]),
                layer=int(rec["layer"]),
                shape_full=(N_full, K_full),
                shape_local=(N_loc, K_loc),
                sharding=sharding,
                tp_rank=tp_rank,
                tp_size=tp_size,
                streams_i32=streams_loc,
                s_row_f32=s_row_loc,
                sign_in_i32=sign_in_loc,
                out_signs_i32=out_signs_loc,
                rot_in=rot_in,
                rot_out=rot_out,
                a8_block_size=a8_bs,
                unit=float(rec["unit"]),
                centre=float(spec.centre),
                q_u8=None,
            )

        # kind == "plain8"
        spec = FITQ2_CODES["plain8"]
        q_full = self.read_part_array(name, "u8", np.uint8).reshape(N_full, K_full)
        k0, k1 = k_range
        if len(n_ranges) == 1:
            a, b = n_ranges[0]
            q_loc = np.ascontiguousarray(q_full[a:b, k0:k1])
        else:
            q_loc = np.ascontiguousarray(
                np.concatenate([q_full[a:b, k0:k1] for a, b in n_ranges], axis=0)
            )
        streams_loc = (
            tile_plain8_input_major(q_loc)
            if tile_plain8
            else np.empty((0,), dtype=np.int32)
        )
        return LoadedLinear(
            name=name,
            kind="plain8",
            code="plain8",
            code_id=spec.code_id,
            role=str(rec["role"]),
            layer=int(rec["layer"]),
            shape_full=(N_full, K_full),
            shape_local=(N_loc, K_loc),
            sharding=sharding,
            tp_rank=tp_rank,
            tp_size=tp_size,
            streams_i32=streams_loc,
            s_row_f32=s_row_loc,
            sign_in_i32=sign_in_loc,
            out_signs_i32=out_signs_loc,
            rot_in=rot_in,
            rot_out=rot_out,
            a8_block_size=a8_bs,
            unit=1.0,
            centre=128.0,
            q_u8=q_loc,
        )

    def iter_dequantized_linear_chunks(
        self,
        name: str,
        *,
        row_start: int = 0,
        row_end: int | None = None,
        chunk_rows: int = 4096,
    ) -> Iterable[tuple[int, int, np.ndarray]]:
        """Stream-dequantize a ``packed`` or ``plain8`` linear tensor in row chunks -> FP32.

        Avoids allocating full-tensor FP64 FWHT arrays (e.g., for ``[129280, 5120]`` ``fq6``
        ``head.weight``, cuts peak scratch RAM from ~20 GiB/rank to < 0.35 GiB/rank) while
        remaining bit-identical (0 ULP) to ``dequantize_linear_to_fp32()``.
        """
        if name not in self.tensors:
            raise KeyError(f"tensor {name!r} not in fitq_manifest.json")
        rec = self.tensors[name]
        kind = rec["kind"]
        if kind not in ("packed", "plain8"):
            raise Fitq2FormatError(f"{name!r}: expected packed or plain8 linear, got kind={kind!r}")
        N_full, K_full = int(rec["shape"][0]), int(rec["shape"][1])
        rot_in = int(rec["rot_in"])
        rot_out = int(rec["rot_out"])
        align = max(16 if kind == "packed" else 1, rot_out)

        r_lo = int(row_start)
        r_hi = N_full if row_end is None else int(row_end)
        if not (0 <= r_lo <= r_hi <= N_full):
            raise ValueError(f"{name!r}: invalid row range [{r_lo}, {r_hi}) for N={N_full}")
        if (r_lo % align) != 0 or (r_hi % align) != 0:
            raise ValueError(
                f"{name!r}: row range [{r_lo}, {r_hi}) must be aligned to {align} "
                f"(kind={kind!r}, rot_out={rot_out})"
            )
        if r_lo == r_hi:
            return

        step = max(align, (int(chunk_rows) // align) * align)
        if step <= 0:
            step = align

        self._maybe_lazy_verify(name)
        s_row_full = self.read_part_array(name, "s_row", "<f4")
        sign_in_f64: np.ndarray | None = None
        if rot_in > 1:
            sign_in_i32 = self.load_signs(rec["sign_in"])
            sign_in_f64 = _unpack_sign_bits(sign_in_i32, K_full).astype(np.float64)
        out_signs_f64: np.ndarray | None = None
        if rot_out > 1:
            out_signs_u32 = self.read_part_array(name, "out_signs", "<u4")
            out_signs_f64 = _unpack_sign_bits(out_signs_u32, N_full).astype(np.float64)

        if kind == "plain8":
            sp, data_off, _ = self.part_location(name, "u8")
            buf = np.empty((min(step, r_hi - r_lo), K_full), dtype=np.uint8)
            fd = os.open(sp, os.O_RDONLY)
            try:
                for r0 in range(r_lo, r_hi, step):
                    r1 = min(r_hi, r0 + step)
                    rc = r1 - r0
                    view = buf[:rc]
                    _pread_full(fd, memoryview(view.reshape(-1)), data_off + r0 * K_full)
                    chunk_f32 = dequantize_plain8_rows_to_fp32(
                        view,
                        s_row_full[r0:r1],
                        None,
                        rot_in=rot_in,
                        rot_out=rot_out,
                        sign_in_f64=sign_in_f64,
                        out_signs_f64=(out_signs_f64[r0:r1] if out_signs_f64 is not None else None),
                    )
                    yield r0, r1, chunk_f32
            finally:
                os.close(fd)
            return

        # kind == "packed": input_major [K/16, N/16, W] uint32
        code = str(rec["code"])
        ct = fitq2_code_spec(code)
        unit = float(rec["unit"])
        W = ct.W
        k_tiles = K_full // 16
        n_tiles_full = N_full // 16
        slab_stride_bytes = n_tiles_full * W * 4
        max_nt = min(step, r_hi - r_lo) // 16
        sp, streams_off, _ = self.part_location(name, "streams")
        buf_u32 = np.empty((k_tiles, max_nt, W), dtype="<u4")
        fd = os.open(sp, os.O_RDONLY)
        try:
            for r0 in range(r_lo, r_hi, step):
                r1 = min(r_hi, r0 + step)
                t0, t1 = r0 // 16, r1 // 16
                nt = t1 - t0
                slice_bytes = nt * W * 4
                sub = buf_u32[:, :nt, :]
                t0_bytes = t0 * W * 4
                for kt in range(k_tiles):
                    _pread_full(
                        fd,
                        memoryview(sub[kt].view(np.uint8).reshape(-1)),
                        streams_off + kt * slab_stride_bytes + t0_bytes,
                    )
                chunk_f32 = dequantize_packed_rows_to_fp32(
                    sub,
                    s_row_full[r0:r1],
                    code,
                    unit,
                    rot_in=rot_in,
                    rot_out=rot_out,
                    sign_in_f64=sign_in_f64,
                    out_signs_f64=(out_signs_f64[r0:r1] if out_signs_f64 is not None else None),
                )
                yield r0, r1, chunk_f32
        finally:
            os.close(fd)

    # ------------------------------------------------------------------
    # Routed MoE expert discovery (main decoder + MTP) & fast TP packing
    # ------------------------------------------------------------------

    def num_main_layers(self) -> int:
        """Return count of main decoder layers (``max(layer >= 0) + 1``, e.g. 40 for DSv4.1)."""
        if self._num_main_layers_cache is not None:
            return self._num_main_layers_cache
        max_layer = -1
        for rec in self.tensors.values():
            lay = int(rec.get("layer", -1))
            if lay > max_layer:
                max_layer = lay
        self._num_main_layers_cache = max_layer + 1
        return self._num_main_layers_cache

    def list_mtp_stages(self) -> list[int]:
        """Return sorted MTP stage indices present in manifest (``mtp.{s}.*`` / ``mtp.layers.{s}.*``)."""
        pat = re.compile(r"^mtp\.(?:layers\.)?(\d+)\.")
        stages: set[int] = set()
        for name in self.tensors:
            m = pat.match(name)
            if m is not None:
                stages.add(int(m.group(1)))
        return sorted(stages)

    def discover_layer_experts(self, layer_idx: int) -> dict[int, tuple[str, str]]:
        """Return sorted ``{expert_id: (gate_up_tensor_name, down_tensor_name)}`` for a layer."""
        layers_root = self.names["layers"].rstrip(".") + "."
        layer_prefix = f"{layers_root}{int(layer_idx)}."
        experts_sub = self.names["experts"].strip(".")
        # Match e.g. "<layers><L>.<experts>.<E>.(gate_up|down)[_proj][.weight]"
        pat = re.compile(
            rf"^{re.escape(layer_prefix)}{re.escape(experts_sub)}\.(\d+)\.([A-Za-z0-9_]+)(?:\.weight)?$"
        )
        found_gu: dict[int, str] = {}
        found_dn: dict[int, str] = {}
        gu_tags = {"gate_up", "gate_up_proj", "w13", "w1_w3"}
        dn_tags = {"down", "down_proj", "w2"}

        for name, rec in self.tensors.items():
            if int(rec["layer"]) != int(layer_idx):
                continue
            if rec["kind"] not in ("packed", "plain8"):
                continue
            m = pat.match(name)
            if m is None:
                continue
            eid = int(m.group(1))
            tag = m.group(2)
            if tag in gu_tags:
                found_gu[eid] = name
            elif tag in dn_tags:
                found_dn[eid] = name

        eids = sorted(set(found_gu) | set(found_dn))
        pairs: dict[int, tuple[str, str]] = {}
        for eid in eids:
            if eid not in found_gu or eid not in found_dn:
                raise Fitq2FormatError(
                    f"layer {layer_idx} expert {eid} incomplete: "
                    f"gate_up={found_gu.get(eid)!r}, down={found_dn.get(eid)!r}"
                )
            pairs[eid] = (found_gu[eid], found_dn[eid])
        return pairs

    def discover_mtp_experts(self, stage: int) -> dict[int, tuple[str, ...]]:
        """Return sorted ``{expert_id: (gate_up, down) | (w1, w3, down)}`` for MTP ``stage``.

        Matches both ``mtp.{stage}.{experts}.{e}.*`` and ``mtp.layers.{stage}.{experts}.{e}.*``
        for quantized (``packed`` / ``plain8``) MTP routed experts (``role in ("mtp", "mtp_experts")``
        or ``layer == -1``). Supports both fused ``gate_up``/``down`` and unfused ``w1``/``w3``/``w2``.
        """
        st = int(stage)
        experts_sub = self.names["experts"].strip(".")
        sub_alts = sorted({experts_sub, "ffn.experts", "mlp.experts"}, key=len, reverse=True)
        sub_pat = "|".join(re.escape(s) for s in sub_alts)
        pat = re.compile(
            rf"^mtp\.(?:layers\.)?{st}\.(?:{sub_pat})\.(\d+)\.([A-Za-z0-9_]+)(?:\.weight)?$"
        )
        found_gu: dict[int, str] = {}
        found_w1: dict[int, str] = {}
        found_w3: dict[int, str] = {}
        found_dn: dict[int, str] = {}
        gu_tags = {"gate_up", "gate_up_proj", "w13", "w1_w3"}
        w1_tags = {"w1", "gate", "gate_proj"}
        w3_tags = {"w3", "up", "up_proj"}
        dn_tags = {"down", "down_proj", "w2"}

        for name, rec in self.tensors.items():
            if rec["kind"] not in ("packed", "plain8"):
                continue
            if rec.get("role") not in ("mtp", "mtp_experts") and int(rec.get("layer", -1)) != -1:
                continue
            m = pat.match(name)
            if m is None:
                continue
            eid = int(m.group(1))
            tag = m.group(2)
            if tag in gu_tags:
                found_gu[eid] = name
            elif tag in w1_tags:
                found_w1[eid] = name
            elif tag in w3_tags:
                found_w3[eid] = name
            elif tag in dn_tags:
                found_dn[eid] = name

        eids = sorted(set(found_gu) | set(found_w1) | set(found_w3) | set(found_dn))
        pairs: dict[int, tuple[str, ...]] = {}
        for eid in eids:
            if eid in found_gu:
                if eid not in found_dn:
                    raise Fitq2FormatError(
                        f"mtp stage {st} expert {eid} incomplete: "
                        f"gate_up={found_gu.get(eid)!r}, down=None"
                    )
                pairs[eid] = (found_gu[eid], found_dn[eid])
            else:
                if eid not in found_w1 or eid not in found_w3 or eid not in found_dn:
                    raise Fitq2FormatError(
                        f"mtp stage {st} expert {eid} incomplete: "
                        f"w1={found_w1.get(eid)!r}, w3={found_w3.get(eid)!r}, down={found_dn.get(eid)!r}"
                    )
                pairs[eid] = (found_w1[eid], found_w3[eid], found_dn[eid])
        return pairs

    def list_moe_layers(self) -> list[int]:
        """Return sorted layer indices that contain FITQ 2.0 routed experts."""
        layers_prefix = self.names["layers"].rstrip(".") + "."
        experts_sub = self.names["experts"].strip(".")
        pat = re.compile(
            rf"^{re.escape(layers_prefix)}(\d+)\.{re.escape(experts_sub)}\.\d+\."
        )
        found: set[int] = set()
        for name, rec in self.tensors.items():
            if rec["kind"] not in ("packed", "plain8"):
                continue
            m = pat.match(name)
            if m is not None:
                found.add(int(m.group(1)))
        return sorted(found)

    def pack_mtp_moe_layer(
        self,
        stage: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        num_global_experts: int | None = None,
        threads: int = 8,
        prepack_cache_dir: str | Path | None = None,
        verify_tensor_hashes: bool = False,
        virtual_layer_idx: int | None = None,
    ) -> PackedMoELayer:
        """Pack all routed FITQ 2.0 experts of MTP ``stage`` for ``(tp_rank, tp_size)``."""
        st = int(stage)
        v_layer = (
            int(virtual_layer_idx)
            if virtual_layer_idx is not None
            else self.num_main_layers() + st
        )
        pairs = self.discover_mtp_experts(st)
        if not pairs:
            raise Fitq2FormatError(f"mtp stage {st} has no FITQ 2.0 routed experts")
        return self._pack_expert_pairs(
            layer_idx=v_layer,
            pairs=pairs,
            label=f"mtp stage {st}",
            tp_rank=tp_rank,
            tp_size=tp_size,
            num_global_experts=num_global_experts,
            threads=threads,
            prepack_cache_dir=prepack_cache_dir,
            verify_tensor_hashes=verify_tensor_hashes,
        )

    def pack_moe_layer(
        self,
        layer_idx: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        num_global_experts: int | None = None,
        threads: int = 8,
        prepack_cache_dir: str | Path | None = None,
        verify_tensor_hashes: bool = False,
    ) -> PackedMoELayer:
        """Pack all routed FITQ 2.0 experts of ``layer_idx`` for ``(tp_rank, tp_size)``.

        Supports heterogeneous per-expert ``code_id`` (e.g. 1..3 different ``fq*`` codes
        within one layer). Uses parallel ``os.preadv`` directly into pre-allocated flat
        contiguous buffers and optionally reads/writes a fast TP prepack cache.
        """
        pairs = self.discover_layer_experts(layer_idx)
        if not pairs:
            raise Fitq2FormatError(f"layer {layer_idx} has no FITQ 2.0 routed experts")
        return self._pack_expert_pairs(
            layer_idx=int(layer_idx),
            pairs=pairs,
            label=f"layer {layer_idx}",
            tp_rank=tp_rank,
            tp_size=tp_size,
            num_global_experts=num_global_experts,
            threads=threads,
            prepack_cache_dir=prepack_cache_dir,
            verify_tensor_hashes=verify_tensor_hashes,
        )

    def _pack_expert_pairs(
        self,
        *,
        layer_idx: int,
        pairs: dict[int, tuple[str, ...]],
        label: str,
        tp_rank: int = 0,
        tp_size: int = 1,
        num_global_experts: int | None = None,
        threads: int = 8,
        prepack_cache_dir: str | Path | None = None,
        verify_tensor_hashes: bool = False,
    ) -> PackedMoELayer:
        if not (0 <= tp_rank < tp_size):
            raise Fitq2TPCompatibilityError(f"invalid tp_rank={tp_rank} for tp_size={tp_size}")

        if prepack_cache_dir is not None:
            cached = load_prepacked_moe_layer(
                prepack_cache_dir, self.weights_sha256, layer_idx, tp_rank, tp_size
            )
            if cached is not None:
                if num_global_experts is None or cached.num_global_experts == num_global_experts:
                    return cached

        expert_ids = tuple(sorted(pairs.keys()))
        Kl = len(expert_ids)
        Kg = max(expert_ids) + 1 if num_global_experts is None else int(num_global_experts)
        if Kg <= max(expert_ids):
            raise Fitq2FormatError(
                f"{label}: num_global_experts={Kg} <= max expert_id={max(expert_ids)}"
            )

        # Inspect first expert for layer-uniform geometry & rotation contract
        first_spec = pairs[expert_ids[0]]
        if len(first_spec) == 2:
            gu0_name, dn0_name = first_spec
            gu0, dn0 = self.tensors[gu0_name], self.tensors[dn0_name]
            two_I_full, D = int(gu0["shape"][0]), int(gu0["shape"][1])
            if two_I_full % 2 != 0:
                raise Fitq2FormatError(f"{gu0_name}: gate_up N={two_I_full} must be even")
            I_full = two_I_full // 2
        else:
            w1_0_name, w3_0_name, dn0_name = first_spec
            gu0_name = w1_0_name
            gu0, dn0 = self.tensors[w1_0_name], self.tensors[dn0_name]
            I_full, D = int(gu0["shape"][0]), int(gu0["shape"][1])
            if tuple(self.tensors[w3_0_name]["shape"]) != (I_full, D):
                raise Fitq2FormatError(
                    f"{w3_0_name}: up shape {self.tensors[w3_0_name]['shape']} != [{I_full}, {D}]"
                )
        if tuple(dn0["shape"]) != (D, I_full):
            raise Fitq2FormatError(
                f"{dn0_name}: down shape {dn0['shape']} != expected [{D}, {I_full}]"
            )

        gu_rot_in, gu_rot_out = int(gu0["rot_in"]), int(gu0["rot_out"])
        dn_rot_in, dn_rot_out = int(dn0["rot_in"]), int(dn0["rot_out"])
        shared_gu_sign_name = gu0["sign_in"]

        # Validate TP compatibility once up front
        gu_N_loc, gu_K_loc = validate_tp_linear(
            (2 * I_full, D), gu_rot_in, gu_rot_out, tp_size, "col_fused2", self.a8_block_size, gu0_name
        )
        dn_N_loc, dn_K_loc = validate_tp_linear(
            (D, I_full), dn_rot_in, dn_rot_out, tp_size, "row", self.a8_block_size, dn0_name
        )
        I_loc = dn_K_loc
        assert gu_N_loc == 2 * I_loc and gu_K_loc == D and dn_N_loc == D
        i0 = tp_rank * I_loc
        i1 = i0 + I_loc

        # Plan offsets & verify per-expert consistency across all Kl experts
        expert_meta = np.zeros((Kl, 6), dtype=np.int64)
        gu_units = np.zeros((Kl,), dtype=np.float32)
        dn_units = np.zeros((Kl,), dtype=np.float32)
        gu_codes_set: set[int] = set()
        dn_codes_set: set[int] = set()
        dn_sign_names: list[str | None] = []
        shard_indices_needed: set[int] = set()

        if shared_gu_sign_name is not None:
            shard_indices_needed.add(self.tensors[shared_gu_sign_name]["shard"])
            if verify_tensor_hashes or self.verify_hashes == "lazy":
                self.verify_tensor_hash(shared_gu_sign_name)

        gu_word_cur = 0
        dn_word_cur = 0
        max_gu_scratch_bytes = 0
        plan_entries: list[dict[str, Any]] = []

        for local_idx, eid in enumerate(expert_ids):
            espec = pairs[eid]
            unfused_gu = len(espec) == 3
            if unfused_gu:
                w1_name, w3_name, dn_name = espec
                w1_rec, w3_rec, dn_rec = (
                    self.tensors[w1_name],
                    self.tensors[w3_name],
                    self.tensors[dn_name],
                )
                if verify_tensor_hashes or self.verify_hashes == "lazy":
                    self.verify_tensor_hash(w1_name)
                    self.verify_tensor_hash(w3_name)
                    self.verify_tensor_hash(dn_name)
                if tuple(w1_rec["shape"]) != (I_full, D) or tuple(w3_rec["shape"]) != (I_full, D):
                    raise Fitq2FormatError(
                        f"{w1_name}/{w3_name}: expected [{I_full}, {D}] each"
                    )
                if (int(w1_rec["rot_in"]), int(w1_rec["rot_out"])) != (gu_rot_in, gu_rot_out) or (
                    int(w3_rec["rot_in"]), int(w3_rec["rot_out"])
                ) != (gu_rot_in, gu_rot_out):
                    raise Fitq2FormatError(
                        f"{w1_name}/{w3_name}: rot differs from layer ({gu_rot_in}, {gu_rot_out})"
                    )
                if w1_rec["sign_in"] != shared_gu_sign_name or w3_rec["sign_in"] != shared_gu_sign_name:
                    raise Fitq2FormatError(
                        f"{w1_name}/{w3_name}: sign_in differs from layer shared {shared_gu_sign_name!r}"
                    )
                w1_code = "plain8" if w1_rec["kind"] == "plain8" else str(w1_rec["code"])
                w3_code = "plain8" if w3_rec["kind"] == "plain8" else str(w3_rec["code"])
                if w1_rec["kind"] != w3_rec["kind"] or w1_code != w3_code:
                    raise Fitq2FormatError(
                        f"{w1_name} ({w1_code}) and {w3_name} ({w3_code}) must share identical codec"
                    )
                gu_rec = w1_rec
                gu_name = w1_name
                gu_code = w1_code
                w3_unit = 1.0 if w3_rec["kind"] == "plain8" else float(w3_rec["unit"])
            else:
                gu_name, dn_name = espec
                w3_name = None
                w3_rec = None
                gu_rec, dn_rec = self.tensors[gu_name], self.tensors[dn_name]
                if verify_tensor_hashes or self.verify_hashes == "lazy":
                    self.verify_tensor_hash(gu_name)
                    self.verify_tensor_hash(dn_name)
                if tuple(gu_rec["shape"]) != (2 * I_full, D):
                    raise Fitq2FormatError(f"{gu_name}: shape {gu_rec['shape']} != [{2 * I_full}, {D}]")
                if (int(gu_rec["rot_in"]), int(gu_rec["rot_out"])) != (gu_rot_in, gu_rot_out):
                    raise Fitq2FormatError(
                        f"{gu_name}: rot ({gu_rec['rot_in']}, {gu_rec['rot_out']}) != layer ({gu_rot_in}, {gu_rot_out})"
                    )
                if gu_rec["sign_in"] != shared_gu_sign_name:
                    raise Fitq2FormatError(
                        f"{gu_name}: sign_in={gu_rec['sign_in']!r} differs from layer shared {shared_gu_sign_name!r}"
                    )
                gu_code = "plain8" if gu_rec["kind"] == "plain8" else str(gu_rec["code"])
                w3_unit = 1.0

            if tuple(dn_rec["shape"]) != (D, I_full):
                raise Fitq2FormatError(f"{dn_name}: shape {dn_rec['shape']} != [{D}, {I_full}]")
            if (int(dn_rec["rot_in"]), int(dn_rec["rot_out"])) != (dn_rot_in, dn_rot_out):
                raise Fitq2FormatError(
                    f"{dn_name}: rot ({dn_rec['rot_in']}, {dn_rec['rot_out']}) != layer ({dn_rot_in}, {dn_rot_out})"
                )

            dn_code = "plain8" if dn_rec["kind"] == "plain8" else str(dn_rec["code"])
            gu_spec = fitq2_code_spec(gu_code)
            dn_spec = fitq2_code_spec(dn_code)
            gu_codes_set.add(gu_spec.code_id)
            dn_codes_set.add(dn_spec.code_id)

            gu_unit = 1.0 if gu_rec["kind"] == "plain8" else float(gu_rec["unit"])
            dn_unit = 1.0 if dn_rec["kind"] == "plain8" else float(dn_rec["unit"])
            gu_units[local_idx] = gu_unit
            dn_units[local_idx] = dn_unit

            # csrc_v2 fitq2_moe_fused uses canonical code_unit(code_id). Preserve
            # bit-exact raw s_row when manifest unit == default_unit, and pre-scale
            # s_row by (rec_unit / default_unit) if a custom manifest unit is ever used.
            gu_u32, gu_def32 = np.float32(gu_unit), np.float32(gu_spec.default_unit)
            dn_u32, dn_def32 = np.float32(dn_unit), np.float32(dn_spec.default_unit)
            gu_unit_ratio = (
                None if gu_u32 == gu_def32 else np.float32(float(gu_u32) / float(gu_def32))
            )
            w3_unit_ratio = None
            if unfused_gu:
                w3_u32 = np.float32(w3_unit)
                w3_unit_ratio = (
                    None if w3_u32 == gu_def32 else np.float32(float(w3_u32) / float(gu_def32))
                )
            dn_unit_ratio = (
                None if dn_u32 == dn_def32 else np.float32(float(dn_u32) / float(dn_def32))
            )

            gu_word_off = _align_up(gu_word_cur, FITQ2_STREAM_WORD_ALIGN)
            dn_word_off = _align_up(dn_word_cur, FITQ2_STREAM_WORD_ALIGN)
            gu_words = (D // 16) * ((2 * I_loc) // 16) * gu_spec.W
            dn_words = (I_loc // 16) * (D // 16) * dn_spec.W
            gu_word_cur = gu_word_off + gu_words
            dn_word_cur = dn_word_off + dn_words

            gu_srow_off = local_idx * (2 * I_loc)
            dn_srow_off = local_idx * D
            expert_meta[local_idx] = [
                gu_spec.code_id,
                dn_spec.code_id,
                gu_word_off,
                dn_word_off,
                gu_srow_off,
                dn_srow_off,
            ]

            gu_sh = int(gu_rec["shard"])
            dn_sh = int(dn_rec["shard"])
            shard_indices_needed.add(gu_sh)
            shard_indices_needed.add(dn_sh)
            w3_sh = int(w3_rec["shard"]) if w3_rec is not None else -1
            if w3_sh >= 0:
                shard_indices_needed.add(w3_sh)

            dn_si = dn_rec["sign_in"]
            dn_sign_names.append(dn_si)
            dn_si_sh = int(self.tensors[dn_si]["shard"]) if dn_si is not None else -1
            if dn_si_sh >= 0:
                shard_indices_needed.add(dn_si_sh)
                if verify_tensor_hashes or self.verify_hashes == "lazy":
                    self.verify_tensor_hash(dn_si)

            gu_part_key = "streams" if gu_rec["kind"] == "packed" else "u8"
            gu_st_off, gu_st_bytes = self._part_locs[gu_name][gu_part_key]
            if unfused_gu or gu_rec["kind"] != "packed" or tp_size > 1:
                max_gu_scratch_bytes = max(max_gu_scratch_bytes, gu_st_bytes)
            w3_st_loc = None
            if unfused_gu and w3_name is not None:
                w3_st_off, w3_st_bytes = self._part_locs[w3_name][gu_part_key]
                w3_st_loc = (w3_st_off, w3_st_bytes)
                max_gu_scratch_bytes = max(max_gu_scratch_bytes, w3_st_bytes)

            if dn_rec["kind"] == "packed":
                dn_st_off, dn_st_bytes = self._part_locs[dn_name]["streams"]
            else:
                dn_st_off, dn_st_bytes = self._part_locs[dn_name]["u8"]
                max_gu_scratch_bytes = max(max_gu_scratch_bytes, dn_st_bytes)

            plan_entries.append(
                {
                    "local_idx": local_idx,
                    "unfused_gu": unfused_gu,
                    "gu_name": gu_name,
                    "w3_name": w3_name,
                    "dn_name": dn_name,
                    "gu_kind": gu_rec["kind"],
                    "dn_kind": dn_rec["kind"],
                    "gu_W": gu_spec.W,
                    "dn_W": dn_spec.W,
                    "gu_sh": gu_sh,
                    "w3_sh": w3_sh,
                    "dn_sh": dn_sh,
                    "gu_word_off": gu_word_off,
                    "gu_words": gu_words,
                    "dn_word_off": dn_word_off,
                    "dn_words": dn_words,
                    "gu_srow_off": gu_srow_off,
                    "dn_srow_off": dn_srow_off,
                    "gu_st_loc": (gu_st_off, gu_st_bytes),
                    "w3_st_loc": w3_st_loc,
                    "dn_st_loc": (dn_st_off, dn_st_bytes),
                    "gu_sr_loc": self._part_locs[gu_name]["s_row"],
                    "w3_sr_loc": self._part_locs[w3_name]["s_row"] if w3_name is not None else None,
                    "dn_sr_loc": self._part_locs[dn_name]["s_row"],
                    "gu_os_loc": self._part_locs[gu_name].get("out_signs"),
                    "w3_os_loc": self._part_locs[w3_name].get("out_signs") if w3_name is not None else None,
                    "dn_os_loc": self._part_locs[dn_name].get("out_signs"),
                    "dn_si_sh": dn_si_sh,
                    "dn_si_loc": self._part_locs[dn_si]["bits"] if dn_si is not None else None,
                    "gu_unit_ratio": gu_unit_ratio,
                    "w3_unit_ratio": w3_unit_ratio,
                    "dn_unit_ratio": dn_unit_ratio,
                }
            )

        # Allocate flat contiguous output buffers once (zeros guarantee clean alignment pads)
        gu_streams_i32 = np.zeros((gu_word_cur,), dtype=np.int32)
        dn_streams_i32 = np.zeros((dn_word_cur,), dtype=np.int32)
        gu_srow_f32 = np.empty((Kl * 2 * I_loc,), dtype=np.float32)
        dn_srow_f32 = np.empty((Kl * D,), dtype=np.float32)

        gu_os_words = (2 * I_loc + 31) // 32
        dn_os_words = (D + 31) // 32
        gu_si_words = (D + 31) // 32
        dn_si_words = (I_loc + 31) // 32

        gu_out_signs_i32 = (
            np.zeros((Kl, gu_os_words), dtype=np.int32)
            if gu_rot_out > 1
            else np.empty((0,), dtype=np.int32)
        )
        dn_out_signs_i32 = (
            np.zeros((Kl, dn_os_words), dtype=np.int32)
            if dn_rot_out > 1
            else np.empty((0,), dtype=np.int32)
        )

        # Detect whether all experts share a single down sign_in tensor
        dn_sign_shared = dn_rot_in > 1 and Kl > 1 and len(set(dn_sign_names)) == 1
        if dn_rot_in > 1:
            dn_sign_in_i32 = (
                np.zeros((dn_si_words,), dtype=np.int32)
                if dn_sign_shared
                else np.zeros((Kl, dn_si_words), dtype=np.int32)
            )
        else:
            dn_sign_in_i32 = np.empty((0,), dtype=np.int32)

        # Open each referenced shard fd once for GIL-free parallel os.preadv
        fds: dict[int, int] = {}
        try:
            for sh_idx in sorted(shard_indices_needed):
                fds[sh_idx] = os.open(self._shard_paths[sh_idx], os.O_RDONLY)

            # Shared gu_sign_in
            if shared_gu_sign_name is not None:
                si_sh = int(self.tensors[shared_gu_sign_name]["shard"])
                si_off, si_nb = self._part_locs[shared_gu_sign_name]["bits"]
                gu_sign_in_i32 = np.empty((gu_si_words,), dtype=np.int32)
                assert si_nb == gu_si_words * 4
                _pread_full(fds[si_sh], memoryview(gu_sign_in_i32.view(np.uint8)), si_off)
            else:
                gu_sign_in_i32 = np.empty((0,), dtype=np.int32)

            # If dn_sign_in is shared across all experts, load it once
            if dn_sign_shared:
                dn_si_name = dn_sign_names[0]
                assert dn_si_name is not None
                si_sh = int(self.tensors[dn_si_name]["shard"])
                si_off, si_nb = self._part_locs[dn_si_name]["bits"]
                raw_si = np.empty(si_nb // 4, dtype="<u4")
                _pread_full(fds[si_sh], memoryview(raw_si.view(np.uint8)), si_off)
                dn_sign_in_i32[...] = slice_sign_bits(raw_si, [(i0, i1)])

            tls = threading.local()
            g_t0, g_t1 = i0 // 16, i1 // 16
            u_t0, u_t1 = (I_full + i0) // 16, (I_full + i1) // 16
            k_slabs = D // 16
            dn_k_slabs = I_loc // 16
            dn_n_tiles = D // 16

            def _get_scratch(nbytes: int) -> np.ndarray:
                buf = getattr(tls, "scratch", None)
                if buf is None or buf.size < nbytes:
                    buf = tls.scratch = np.empty(max(nbytes, max_gu_scratch_bytes), dtype=np.uint8)
                return buf[:nbytes]

            def _fill_expert(ent: dict[str, Any]) -> None:
                e = ent["local_idx"]
                gu_fd = fds[ent["gu_sh"]]
                dn_fd = fds[ent["dn_sh"]]
                gu_w = ent["gu_W"]
                dn_w = ent["dn_W"]
                unfused_gu = ent["unfused_gu"]

                # --- gate_up streams: input_major [D/16, 2*I_loc/16, W] ---
                gu_dst = gu_streams_i32[ent["gu_word_off"] : ent["gu_word_off"] + ent["gu_words"]]
                gu_st_off, gu_st_nb = ent["gu_st_loc"]
                if not unfused_gu:
                    if ent["gu_kind"] == "packed":
                        if tp_size == 1:
                            _pread_full(gu_fd, memoryview(gu_dst.view(np.uint8)), gu_st_off)
                        else:
                            sc = _get_scratch(gu_st_nb)
                            _pread_full(gu_fd, memoryview(sc), gu_st_off)
                            src = sc.view("<u4").reshape(k_slabs, (2 * I_full) // 16, gu_w)
                            dst = gu_dst.view("<u4").reshape(k_slabs, (2 * I_loc) // 16, gu_w)
                            half_t = I_loc // 16
                            dst[:, :half_t, :] = src[:, g_t0:g_t1, :]
                            dst[:, half_t:, :] = src[:, u_t0:u_t1, :]
                    else:  # plain8 u8 [2*I_full, D] row-major on disk; tiled after the TP row slice
                        sc = _get_scratch(gu_st_nb)
                        _pread_full(gu_fd, memoryview(sc), gu_st_off)
                        q_loc = sc.reshape(2 * I_full, D)
                        if tp_size > 1:
                            q_loc = np.concatenate(
                                [q_loc[i0:i1], q_loc[I_full + i0 : I_full + i1]], axis=0
                            )
                        gu_dst[...] = tile_plain8_expert(q_loc)
                else:
                    w3_fd = fds[ent["w3_sh"]]
                    w3_st_off, w3_st_nb = ent["w3_st_loc"]
                    if ent["gu_kind"] == "packed":
                        dst = gu_dst.view("<u4").reshape(k_slabs, (2 * I_loc) // 16, gu_w)
                        half_t = I_loc // 16
                        sc1 = _get_scratch(gu_st_nb)
                        _pread_full(gu_fd, memoryview(sc1), gu_st_off)
                        dst[:, :half_t, :] = sc1.view("<u4").reshape(k_slabs, I_full // 16, gu_w)[
                            :, g_t0:g_t1, :
                        ]
                        sc3 = _get_scratch(w3_st_nb)
                        _pread_full(w3_fd, memoryview(sc3), w3_st_off)
                        dst[:, half_t:, :] = sc3.view("<u4").reshape(k_slabs, I_full // 16, gu_w)[
                            :, g_t0:g_t1, :
                        ]
                    else:  # plain8 unfused w1 [I_full, D] + w3 [I_full, D], tiled as one [2*I_loc, D]
                        q_loc = np.empty((2 * I_loc, D), dtype=np.uint8)
                        sc1 = _get_scratch(gu_st_nb)
                        _pread_full(gu_fd, memoryview(sc1), gu_st_off)
                        q_loc[:I_loc] = sc1.reshape(I_full, D)[i0:i1]
                        sc3 = _get_scratch(w3_st_nb)
                        _pread_full(w3_fd, memoryview(sc3), w3_st_off)
                        q_loc[I_loc:] = sc3.reshape(I_full, D)[i0:i1]
                        gu_dst[...] = tile_plain8_expert(q_loc)

                # --- gate_up s_row (raw FP32; scaled only if custom unit != default_unit) ---
                gu_sr_off_f, gu_sr_nb = ent["gu_sr_loc"]
                gu_sr_dst = gu_srow_f32[ent["gu_srow_off"] : ent["gu_srow_off"] + 2 * I_loc]
                if not unfused_gu:
                    if tp_size == 1:
                        _pread_full(gu_fd, memoryview(gu_sr_dst.view(np.uint8)), gu_sr_off_f)
                    else:
                        half_b = I_loc * 4
                        dst_u8 = memoryview(gu_sr_dst.view(np.uint8))
                        _pread_full(gu_fd, dst_u8[:half_b], gu_sr_off_f + i0 * 4)
                        _pread_full(gu_fd, dst_u8[half_b:], gu_sr_off_f + (I_full + i0) * 4)
                    if ent["gu_unit_ratio"] is not None:
                        gu_sr_dst *= ent["gu_unit_ratio"]
                else:
                    w3_fd = fds[ent["w3_sh"]]
                    w3_sr_off_f, _ = ent["w3_sr_loc"]
                    half_b = I_loc * 4
                    dst_u8 = memoryview(gu_sr_dst.view(np.uint8))
                    _pread_full(gu_fd, dst_u8[:half_b], gu_sr_off_f + i0 * 4)
                    _pread_full(w3_fd, dst_u8[half_b:], w3_sr_off_f + i0 * 4)
                    if ent["gu_unit_ratio"] is not None:
                        gu_sr_dst[:I_loc] *= ent["gu_unit_ratio"]
                    if ent["w3_unit_ratio"] is not None:
                        gu_sr_dst[I_loc:] *= ent["w3_unit_ratio"]

                # --- gate_up out_signs ---
                if gu_rot_out > 1:
                    os_off, os_nb = ent["gu_os_loc"]
                    if not unfused_gu:
                        if tp_size == 1:
                            _pread_full(gu_fd, memoryview(gu_out_signs_i32[e].view(np.uint8)), os_off)
                        elif (i0 & 31) == 0 and (i1 & 31) == 0 and (I_full & 31) == 0:
                            half_b = (I_loc // 32) * 4
                            dst_u8 = memoryview(gu_out_signs_i32[e].view(np.uint8))
                            _pread_full(gu_fd, dst_u8[:half_b], os_off + (i0 // 32) * 4)
                            _pread_full(gu_fd, dst_u8[half_b:], os_off + ((I_full + i0) // 32) * 4)
                        else:
                            raw_os = np.empty(os_nb // 4, dtype="<u4")
                            _pread_full(gu_fd, memoryview(raw_os.view(np.uint8)), os_off)
                            gu_out_signs_i32[e] = slice_sign_bits(
                                raw_os, [(i0, i1), (I_full + i0, I_full + i1)]
                            )
                    else:
                        w3_fd = fds[ent["w3_sh"]]
                        w3_os_off, w3_os_nb = ent["w3_os_loc"]
                        if (i0 & 31) == 0 and (i1 & 31) == 0 and (I_loc & 31) == 0:
                            half_b = (I_loc // 32) * 4
                            dst_u8 = memoryview(gu_out_signs_i32[e].view(np.uint8))
                            _pread_full(gu_fd, dst_u8[:half_b], os_off + (i0 // 32) * 4)
                            _pread_full(w3_fd, dst_u8[half_b:], w3_os_off + (i0 // 32) * 4)
                        else:
                            raw1 = np.empty(os_nb // 4, dtype="<u4")
                            raw3 = np.empty(w3_os_nb // 4, dtype="<u4")
                            _pread_full(gu_fd, memoryview(raw1.view(np.uint8)), os_off)
                            _pread_full(w3_fd, memoryview(raw3.view(np.uint8)), w3_os_off)
                            s1 = slice_sign_bits(raw1, [(i0, i1)]).view("<u4")
                            s3 = slice_sign_bits(raw3, [(i0, i1)]).view("<u4")
                            out_u = np.zeros((gu_os_words,), dtype="<u4")
                            for bi in range(I_loc):
                                if (int(s1[bi >> 5]) >> (bi & 31)) & 1:
                                    out_u[bi >> 5] |= np.uint32(1 << (bi & 31))
                                if (int(s3[bi >> 5]) >> (bi & 31)) & 1:
                                    p2 = I_loc + bi
                                    out_u[p2 >> 5] |= np.uint32(1 << (p2 & 31))
                            gu_out_signs_i32[e] = out_u.view(np.int32)

                # --- down streams: input_major [I_full/16, D/16, W] -> contiguous K-slab! ---
                dn_dst = dn_streams_i32[ent["dn_word_off"] : ent["dn_word_off"] + ent["dn_words"]]
                dn_st_off, dn_st_nb = ent["dn_st_loc"]
                if ent["dn_kind"] == "packed":
                    slab_bytes = dn_n_tiles * dn_w * 4
                    byte_off = dn_st_off + (i0 // 16) * slab_bytes
                    assert dn_dst.nbytes == dn_k_slabs * slab_bytes
                    _pread_full(dn_fd, memoryview(dn_dst.view(np.uint8)), byte_off)
                else:  # plain8 u8 [D, I_full] row-major on disk; tiled after the TP column slice
                    sc = _get_scratch(dn_st_nb)
                    _pread_full(dn_fd, memoryview(sc), dn_st_off)
                    dn_dst[...] = tile_plain8_expert(sc.reshape(D, I_full)[:, i0:i1])

                # --- down s_row (raw FP32, full D; scaled only if custom unit != default_unit) ---
                dn_sr_off_f, _ = ent["dn_sr_loc"]
                dn_sr_dst = dn_srow_f32[ent["dn_srow_off"] : ent["dn_srow_off"] + D]
                _pread_full(dn_fd, memoryview(dn_sr_dst.view(np.uint8)), dn_sr_off_f)
                if ent["dn_unit_ratio"] is not None:
                    dn_sr_dst *= ent["dn_unit_ratio"]

                # --- down out_signs (full D) ---
                if dn_rot_out > 1:
                    os_off, _ = ent["dn_os_loc"]
                    _pread_full(dn_fd, memoryview(dn_out_signs_i32[e].view(np.uint8)), os_off)

                # --- down sign_in (per-expert K-slice [i0:i1]) ---
                if dn_rot_in > 1 and not dn_sign_shared:
                    si_fd = fds[ent["dn_si_sh"]]
                    si_off, si_nb = ent["dn_si_loc"]
                    if tp_size == 1:
                        _pread_full(si_fd, memoryview(dn_sign_in_i32[e].view(np.uint8)), si_off)
                    elif (i0 & 31) == 0 and (i1 & 31) == 0:
                        _pread_full(
                            si_fd,
                            memoryview(dn_sign_in_i32[e].view(np.uint8)),
                            si_off + (i0 // 32) * 4,
                        )
                    else:
                        raw_si = np.empty(si_nb // 4, dtype="<u4")
                        _pread_full(si_fd, memoryview(raw_si.view(np.uint8)), si_off)
                        dn_sign_in_i32[e] = slice_sign_bits(raw_si, [(i0, i1)])

            eff_threads = max(1, min(int(threads), Kl))
            if eff_threads == 1:
                for ent in plan_entries:
                    _fill_expert(ent)
            else:
                with ThreadPoolExecutor(max_workers=eff_threads) as pool:
                    for _ in pool.map(_fill_expert, plan_entries, chunksize=1):
                        pass
        finally:
            for fd in fds.values():
                os.close(fd)

        expert_map = np.full((Kg,), -1, dtype=np.int32)
        for local_idx, eid in enumerate(expert_ids):
            expert_map[eid] = local_idx

        a8_bs = 0 if self.a8_block_size is None else int(self.a8_block_size)
        packed = PackedMoELayer(
            layer_idx=int(layer_idx),
            tp_rank=int(tp_rank),
            tp_size=int(tp_size),
            hidden_size=D,
            inter_full=I_full,
            inter_local=I_loc,
            num_local_experts=Kl,
            num_global_experts=Kg,
            expert_ids=expert_ids,
            expert_map_i32=expert_map,
            gu_streams_i32=gu_streams_i32,
            dn_streams_i32=dn_streams_i32,
            gu_srow_f32=gu_srow_f32,
            dn_srow_f32=dn_srow_f32,
            gu_out_signs_i32=gu_out_signs_i32,
            dn_out_signs_i32=dn_out_signs_i32,
            gu_sign_in_i32=gu_sign_in_i32,
            dn_sign_in_i32=dn_sign_in_i32,
            expert_meta_i64=expert_meta,
            gu_rot_in=gu_rot_in,
            gu_rot_out=gu_rot_out,
            dn_rot_in=dn_rot_in,
            dn_rot_out=dn_rot_out,
            a8_block_size=a8_bs,
            gu_units_f32=gu_units,
            dn_units_f32=dn_units,
            gu_codes_present=tuple(sorted(gu_codes_set)),
            dn_codes_present=tuple(sorted(dn_codes_set)),
            weights_sha256=self.weights_sha256,
        )

        if prepack_cache_dir is not None:
            save_prepacked_moe_layer(prepack_cache_dir, packed)
        return packed

    # ------------------------------------------------------------------
    # Lookup tables (int8row / packedrow / streaming exact)
    # ------------------------------------------------------------------

    def find_companion_scale(self, name: str) -> str | None:
        """Return optional companion ``exact`` scale tensor name for a 2D ``exact`` table."""
        cands: list[str] = []
        if name.endswith(".weight"):
            stem = name[: -len(".weight")]
            cands.extend([f"{stem}.scale", f"{stem}.weight_scale_inv", f"{stem}.weight_scale"])
        cands.extend([f"{name}.scale", f"{name}_scale_inv", f"{name}_scale"])
        for cand in cands:
            srec = self.tensors.get(cand)
            if srec is not None and srec.get("kind") == "exact":
                return cand
        return None

    def open_table(self, name: str) -> Fitq2TableReader:
        """Open an on-demand CPU row reader for an ``int8row``, ``packedrow``, or 2D ``exact`` table."""
        if name not in self.tensors:
            raise KeyError(f"table {name!r} not in fitq_manifest.json")
        rec = self.tensors[name]
        kind = rec["kind"]
        if kind not in ("int8row", "packedrow", "exact"):
            raise Fitq2FormatError(
                f"{name!r} has kind={kind!r}, expected int8row, packedrow, or exact"
            )
        self._maybe_lazy_verify(name)
        sp = self._shard_paths[rec["shard"]]
        locs = self._part_locs[name]
        if kind == "exact":
            if len(rec["shape"]) != 2:
                raise Fitq2FormatError(f"{name!r}: exact table must be 2D, got {rec['shape']!r}")
            scale_name = self.find_companion_scale(name)
            scale_loc: tuple[int, int] | None = None
            scale_sp: Path | None = None
            scale_dtype: str | None = None
            scale_shape: tuple[int, ...] | None = None
            if scale_name is not None:
                self._maybe_lazy_verify(scale_name)
                srec = self.tensors[scale_name]
                scale_sp = self._shard_paths[srec["shard"]]
                scale_loc = self._part_locs[scale_name]["data"]
                scale_dtype = str(srec["dtype"])
                scale_shape = tuple(int(x) for x in srec["shape"])
            reader = Fitq2TableReader(
                name,
                rec,
                sp,
                scale_loc,
                locs["data"],
                scale_shard_path=scale_sp,
                scale_dtype=scale_dtype,
                scale_shape=scale_shape,
            )
        else:
            data_key = "u8" if kind == "int8row" else "streams"
            reader = Fitq2TableReader(name, rec, sp, locs["scale"], locs[data_key])
        self._open_tables.append(reader)
        return reader

    def lookup_table_rows(
        self,
        name: str,
        row_ids: np.ndarray | Sequence[int],
        *,
        out_dtype: Any = np.float32,
        allow_negative_zero: bool = True,
    ) -> np.ndarray:
        """One-shot CPU lookup helper for ``int8row`` / ``packedrow`` / ``exact`` Engram tables."""
        with self.open_table(name) as reader:
            return reader.lookup_rows(
                row_ids, out_dtype=out_dtype, allow_negative_zero=allow_negative_zero
            )

    def detach_open_tables(self) -> list[Fitq2TableReader]:
        """Detach externally-owned ``Fitq2TableReader`` instances so ``close()`` leaves them open."""
        tables = list(self._open_tables)
        self._open_tables.clear()
        return tables

    def release_manifest_cache(self, *, detach_tables: bool = True) -> None:
        """Drop heavy manifest/header dicts from host RAM after weight loading completes."""
        if detach_tables:
            self.detach_open_tables()
        else:
            self.close()
        self.tensors.clear()
        self._shard_headers.clear()
        self._part_locs.clear()
        self._verified_tensors.clear()
        self._manifest_bytes = b""
        if isinstance(self.meta, dict):
            self.meta.pop("tensor_sha256", None)

    def close(self) -> None:
        for t in self._open_tables:
            t.close()
        self._open_tables.clear()

    def __enter__(self) -> "Fitq2Checkpoint":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Optional fast TP=2 prepack cache (analogous to fitq_fastpack.py)
# ---------------------------------------------------------------------------

# Byte-layout version of the packed arrays. It is part of the cache directory name as well as
# the ``.json`` ``format`` key, because the sizes do not change between layouts: files of two
# versions never share a path, so not even an interrupted or concurrent rewrite can pair one
# version's ``.json`` with the other's ``.fitq2pack``. Bump it when any packed bytes change.
#   1: plain8 experts row-major [N, K]
#   2: plain8 experts tiled [N/16][K/64][16][64]
_PREPACK_LAYOUT = 2
_PREPACK_FORMAT = f"fitq2-prepack/{_PREPACK_LAYOUT}"
_PREPACK_ARRAYS: tuple[tuple[str, str], ...] = (
    ("gu_streams_i32", "<i4"),
    ("dn_streams_i32", "<i4"),
    ("gu_srow_f32", "<f4"),
    ("dn_srow_f32", "<f4"),
    ("gu_out_signs_i32", "<i4"),
    ("dn_out_signs_i32", "<i4"),
    ("gu_sign_in_i32", "<i4"),
    ("dn_sign_in_i32", "<i4"),
    ("expert_meta_i64", "<i8"),
    ("expert_map_i32", "<i4"),
    ("gu_units_f32", "<f4"),
    ("dn_units_f32", "<f4"),
)


def _prepack_paths(
    cache_dir: str | Path,
    weights_sha256: str,
    layer_idx: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[Path, Path]:
    sub = Path(cache_dir) / weights_sha256[:16] / f"tp{tp_size}_r{tp_rank}_v{_PREPACK_LAYOUT}"
    stem = sub / f"layer_{layer_idx:03d}"
    return stem.with_suffix(".fitq2pack"), stem.with_suffix(".json")


def save_prepacked_moe_layer(cache_dir: str | Path, packed: PackedMoELayer) -> Path:
    """Atomically write a TP-sliced ``PackedMoELayer`` into a 256B-aligned binary cache."""
    if not packed.weights_sha256:
        raise ValueError("PackedMoELayer.weights_sha256 is required for prepack caching")
    bin_path, meta_path = _prepack_paths(
        cache_dir, packed.weights_sha256, packed.layer_idx, packed.tp_rank, packed.tp_size
    )
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = bin_path.with_suffix(f".fitq2pack.tmp.{os.getpid()}")
    tmp_meta = meta_path.with_suffix(f".json.tmp.{os.getpid()}")

    toc: dict[str, dict[str, Any]] = {}
    cur = 0
    with open(tmp_bin, "wb") as f:
        for attr, dt_str in _PREPACK_ARRAYS:
            arr = np.ascontiguousarray(getattr(packed, attr), dtype=np.dtype(dt_str))
            off = _align_up(cur, FITQ2_ALIGN_BYTES)
            if off > cur:
                f.write(b"\x00" * (off - cur))
            raw = arr.tobytes()
            f.write(raw)
            toc[attr] = {
                "dtype": dt_str,
                "shape": list(arr.shape),
                "offset": off,
                "nbytes": len(raw),
            }
            cur = off + len(raw)

    meta = {
        "format": _PREPACK_FORMAT,
        "weights_sha256": packed.weights_sha256,
        "layer_idx": packed.layer_idx,
        "tp_rank": packed.tp_rank,
        "tp_size": packed.tp_size,
        "hidden_size": packed.hidden_size,
        "inter_full": packed.inter_full,
        "inter_local": packed.inter_local,
        "num_local_experts": packed.num_local_experts,
        "num_global_experts": packed.num_global_experts,
        "expert_ids": list(packed.expert_ids),
        "gu_rot_in": packed.gu_rot_in,
        "gu_rot_out": packed.gu_rot_out,
        "dn_rot_in": packed.dn_rot_in,
        "dn_rot_out": packed.dn_rot_out,
        "a8_block_size": packed.a8_block_size,
        "gu_codes_present": list(packed.gu_codes_present),
        "dn_codes_present": list(packed.dn_codes_present),
        "bin_bytes": cur,
        "arrays": toc,
    }
    tmp_meta.write_text(json.dumps(meta, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp_bin, bin_path)
    os.replace(tmp_meta, meta_path)
    return bin_path


def load_prepacked_moe_layer(
    cache_dir: str | Path,
    weights_sha256: str,
    layer_idx: int,
    tp_rank: int,
    tp_size: int,
) -> PackedMoELayer | None:
    """Load a cached ``PackedMoELayer`` if present and valid for ``weights_sha256``."""
    bin_path, meta_path = _prepack_paths(cache_dir, weights_sha256, layer_idx, tp_rank, tp_size)
    if not (bin_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("format") != _PREPACK_FORMAT
            or meta.get("weights_sha256") != weights_sha256
            or int(meta.get("layer_idx", -1)) != int(layer_idx)
            or int(meta.get("tp_rank", -1)) != int(tp_rank)
            or int(meta.get("tp_size", -1)) != int(tp_size)
        ):
            return None
        if bin_path.stat().st_size != int(meta["bin_bytes"]):
            return None
        arrays: dict[str, np.ndarray] = {}
        fd = os.open(bin_path, os.O_RDONLY)
        try:
            for attr, _ in _PREPACK_ARRAYS:
                ent = meta["arrays"][attr]
                arr = np.empty(tuple(ent["shape"]), dtype=np.dtype(ent["dtype"]))
                nb = int(ent["nbytes"])
                if nb != arr.nbytes:
                    return None
                if nb > 0:
                    _pread_full(fd, memoryview(arr.view(np.uint8).reshape(-1)), int(ent["offset"]))
                arrays[attr] = arr
        finally:
            os.close(fd)
        return PackedMoELayer(
            layer_idx=int(meta["layer_idx"]),
            tp_rank=int(meta["tp_rank"]),
            tp_size=int(meta["tp_size"]),
            hidden_size=int(meta["hidden_size"]),
            inter_full=int(meta["inter_full"]),
            inter_local=int(meta["inter_local"]),
            num_local_experts=int(meta["num_local_experts"]),
            num_global_experts=int(meta["num_global_experts"]),
            expert_ids=tuple(int(x) for x in meta["expert_ids"]),
            gu_rot_in=int(meta["gu_rot_in"]),
            gu_rot_out=int(meta["gu_rot_out"]),
            dn_rot_in=int(meta["dn_rot_in"]),
            dn_rot_out=int(meta["dn_rot_out"]),
            a8_block_size=int(meta["a8_block_size"]),
            gu_codes_present=tuple(int(x) for x in meta["gu_codes_present"]),
            dn_codes_present=tuple(int(x) for x in meta["dn_codes_present"]),
            weights_sha256=str(meta["weights_sha256"]),
            **arrays,
        )
    except Exception as exc:
        logger.warning("Ignoring invalid FITQ 2.0 prepack cache %s: %s", bin_path, exc)
        return None


def fitq2_prepack_tp2(
    model_dir: str | Path,
    cache_dir: str | Path,
    *,
    layers: Iterable[int] | None = None,
    tp_size: int = 2,
    ranks: Iterable[int] | None = None,
    num_global_experts: int | None = None,
    threads: int = 8,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Offline/startup prepacker that builds TP-sharded FITQ 2.0 MoE cache files."""
    with Fitq2Checkpoint(model_dir, allow_partial=allow_partial) as ckpt:
        target_layers = list(ckpt.list_moe_layers()) if layers is None else [int(x) for x in layers]
        target_ranks = list(range(tp_size)) if ranks is None else [int(r) for r in ranks]
        written: list[str] = []
        total_bytes = 0
        for layer_idx in target_layers:
            for r in target_ranks:
                packed = ckpt.pack_moe_layer(
                    layer_idx,
                    tp_rank=r,
                    tp_size=tp_size,
                    num_global_experts=num_global_experts,
                    threads=threads,
                )
                bp = save_prepacked_moe_layer(cache_dir, packed)
                written.append(str(bp))
                total_bytes += packed.total_bytes
        return {
            "weights_sha256": ckpt.weights_sha256,
            "tp_size": tp_size,
            "ranks": target_ranks,
            "layers": target_layers,
            "files": written,
            "total_bytes": total_bytes,
        }
