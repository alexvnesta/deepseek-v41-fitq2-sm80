# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Pure-CPU specification and GGUF loader for DeepSeek-V4.1 runtime weightless abliteration."""
from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

WIDTH = 5120
DEFAULT_TENSOR_NAME = "direction.1"


def parse_gguf_direction(
    path: str | Path,
    expected_sha256: str | None = None,
    tensor_name: str = DEFAULT_TENSOR_NAME,
) -> tuple[list[float], dict[str, object]]:
    """Read and validate a unit-normalized FP32 5120-element direction vector from GGUF v2/v3."""
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"direction GGUF sha256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )

    off = 0
    if len(raw) < 24:
        raise ValueError("truncated GGUF header")
    magic, version, tensor_count, kv_count = struct.unpack_from("<4sIQQ", raw, off)
    off += 24
    if magic != b"GGUF" or version not in (2, 3):
        raise ValueError(f"unsupported GGUF magic/version: {magic!r} v{version}")

    def read_str() -> str:
        nonlocal off
        (n,) = struct.unpack_from("<Q", raw, off)
        off += 8
        s = raw[off : off + n].decode("utf-8")
        off += n
        return s

    def read_scalar(vt: int) -> object:
        nonlocal off
        fmts = {
            0: ("<B", 1),
            1: ("<b", 1),
            2: ("<H", 2),
            3: ("<h", 2),
            4: ("<I", 4),
            5: ("<i", 4),
            6: ("<f", 4),
            7: ("<B", 1),
            10: ("<Q", 8),
            11: ("<q", 8),
            12: ("<d", 8),
        }
        if vt == 8:
            return read_str()
        if vt == 9:
            elem_t, count = struct.unpack_from("<IQ", raw, off)
            off += 12
            return [read_scalar(elem_t) for _ in range(count)]
        if vt not in fmts:
            raise ValueError(f"unsupported GGUF kv value type {vt}")
        fmt, size = fmts[vt]
        (val,) = struct.unpack_from(fmt, raw, off)
        off += size
        return bool(val) if vt == 7 else val

    metadata: dict[str, object] = {}
    for _ in range(kv_count):
        key = read_str()
        (vt,) = struct.unpack_from("<I", raw, off)
        off += 4
        metadata[key] = read_scalar(vt)

    found = None
    for _ in range(tensor_count):
        name = read_str()
        (ndims,) = struct.unpack_from("<I", raw, off)
        off += 4
        dims = struct.unpack_from(f"<{ndims}Q", raw, off)
        off += 8 * ndims
        ggml_type, tensor_offset = struct.unpack_from("<IQ", raw, off)
        off += 12
        if name == tensor_name:
            found = (dims, ggml_type, tensor_offset)

    if found is None:
        raise ValueError(f"tensor {tensor_name!r} not found in {path}")
    dims, ggml_type, tensor_offset = found
    if dims != (WIDTH,) or ggml_type != 0:
        raise ValueError(
            f"expected {tensor_name!r} FP32 ({WIDTH},), got dims={dims} ggml_type={ggml_type}"
        )

    alignment = int(metadata.get("general.alignment", 32))
    data_start = ((off + alignment - 1) // alignment) * alignment
    start = data_start + tensor_offset
    end = start + WIDTH * 4
    if end > len(raw):
        raise ValueError("GGUF tensor payload out of bounds")

    values = list(struct.unpack_from(f"<{WIDTH}f", raw, start))
    if any(not math.isfinite(v) for v in values):
        raise ValueError("direction vector contains non-finite values")
    norm_sq = sum(v * v for v in values)
    if abs(norm_sq - 1.0) > 1e-5:
        raise ValueError(f"direction vector is not unit-normalized: ||r||^2={norm_sq}")
    metadata["_sha256"] = actual_sha
    metadata["_norm"] = math.sqrt(norm_sq)
    return values, metadata


def project_reference(
    rows: list[list[float]], direction: list[float], scale: float = 1.0
) -> list[list[float]]:
    """Exact pure-Python FP64 reference for y = x - scale * (x . r) * r."""
    if len(direction) != WIDTH:
        raise ValueError(f"direction length {len(direction)} != {WIDTH}")
    out: list[list[float]] = []
    for row in rows:
        if len(row) != WIDTH:
            raise ValueError(f"row width {len(row)} != {WIDTH}")
        dot = sum(a * b for a, b in zip(row, direction))
        coef = scale * dot
        out.append([a - coef * b for a, b in zip(row, direction)])
    return out
