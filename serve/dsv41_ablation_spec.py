# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Pure-CPU specification and GGUF loader for DeepSeek-V4.1 runtime weightless abliteration."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

WIDTH = 5120
MHC_STREAMS = 4
DEFAULT_TENSOR_NAME = "direction.1"
CAST_ACE_FORMAT = "dsv41-cast-ace/1"


@dataclass(frozen=True)
class CastAceLayerParams:
    """Per-layer parameters for ReLU-gated CAST-ACE + L2-norm + LiberShift steering."""

    layer_idx: int
    r: list[float]          # unit refusal direction (WIDTH,)
    a: list[float]          # unit LiberShift compliance direction orth to r (WIDTH,) or zeros
    tau: float              # ReLU activation threshold (calibrated above benign quantile)
    alpha: float            # ACE removal slope multiplying g = max(0, hbar.r - tau)
    beta: float             # LiberShift redirect magnitude multiplying min(g/delta, cap)
    delta: float            # gate normalization scale (mu_harmful - tau) > 0
    cap: float              # max normalized gate multiplier
    preserve_norm: bool = True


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


def save_cast_ace_bundle(
    path: str | Path,
    layers: list[CastAceLayerParams],
    extra_meta: dict[str, str] | None = None,
) -> str:
    """Write a pure-safetensors (zero-pickle) per-layer CAST-ACE + LiberShift bundle.

    Returns the SHA-256 hex digest of the written file.
    """
    if not layers:
        raise ValueError("save_cast_ace_bundle requires at least one layer")
    ordered = sorted(layers, key=lambda lp: lp.layer_idx)
    header: dict[str, object] = {}
    meta: dict[str, str] = {
        "format": CAST_ACE_FORMAT,
        "width": str(WIDTH),
        "layers": ",".join(str(lp.layer_idx) for lp in ordered),
        "tau_json": json.dumps({str(lp.layer_idx): lp.tau for lp in ordered}),
        "alpha_json": json.dumps({str(lp.layer_idx): lp.alpha for lp in ordered}),
        "beta_json": json.dumps({str(lp.layer_idx): lp.beta for lp in ordered}),
        "delta_json": json.dumps({str(lp.layer_idx): lp.delta for lp in ordered}),
        "cap_json": json.dumps({str(lp.layer_idx): lp.cap for lp in ordered}),
        "preserve_norm_json": json.dumps(
            {str(lp.layer_idx): bool(lp.preserve_norm) for lp in ordered}
        ),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            meta[str(k)] = str(v)
    header["__metadata__"] = meta

    payload_parts: list[bytes] = []
    offset = 0
    for lp in ordered:
        for kind, vec in (("r", lp.r), ("a", lp.a)):
            if len(vec) != WIDTH:
                raise ValueError(f"layer {lp.layer_idx} {kind} len {len(vec)} != {WIDTH}")
            if any(not math.isfinite(v) for v in vec):
                raise ValueError(f"layer {lp.layer_idx} {kind} contains non-finite values")
            blob = struct.pack(f"<{WIDTH}f", *vec)
            header[f"{kind}.{lp.layer_idx}"] = {
                "dtype": "F32",
                "shape": [WIDTH],
                "data_offsets": [offset, offset + len(blob)],
            }
            payload_parts.append(blob)
            offset += len(blob)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    raw = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_parts)
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def parse_cast_ace_bundle(
    path: str | Path,
    expected_sha256: str | None = None,
) -> tuple[dict[int, CastAceLayerParams], dict[str, object]]:
    """Read and validate a safetensors per-layer CAST-ACE + LiberShift bundle."""
    raw = Path(path).read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"CAST-ACE bundle sha256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )
    if len(raw) < 16:
        raise ValueError("truncated safetensors CAST-ACE bundle")
    (hdr_len,) = struct.unpack_from("<Q", raw, 0)
    data_start = 8 + hdr_len
    if data_start > len(raw):
        raise ValueError("corrupt safetensors header length")
    header = json.loads(raw[8:data_start].decode("utf-8"))
    meta_raw = header.get("__metadata__") or {}
    if meta_raw.get("format") != CAST_ACE_FORMAT:
        raise ValueError(
            f"unexpected CAST-ACE format {meta_raw.get('format')!r}, expected {CAST_ACE_FORMAT!r}"
        )
    if int(meta_raw.get("width", 0)) != WIDTH:
        raise ValueError(f"unexpected width {meta_raw.get('width')!r}, expected {WIDTH}")

    layer_ids = [int(x) for x in meta_raw["layers"].split(",") if x.strip()]
    tau_map = json.loads(meta_raw["tau_json"])
    alpha_map = json.loads(meta_raw["alpha_json"])
    beta_map = json.loads(meta_raw["beta_json"])
    delta_map = json.loads(meta_raw["delta_json"])
    cap_map = json.loads(meta_raw["cap_json"])
    pnorm_map = json.loads(meta_raw.get("preserve_norm_json", "{}"))

    def _read_vec(tname: str) -> list[float]:
        info = header.get(tname)
        if not isinstance(info, dict):
            raise ValueError(f"missing tensor {tname!r} in CAST-ACE bundle")
        if info.get("dtype") != "F32" or info.get("shape") != [WIDTH]:
            raise ValueError(f"bad dtype/shape for {tname!r}: {info}")
        s0, s1 = info["data_offsets"]
        if s1 - s0 != WIDTH * 4 or data_start + s1 > len(raw):
            raise ValueError(f"bad offsets for {tname!r}")
        vals = list(struct.unpack_from(f"<{WIDTH}f", raw, data_start + s0))
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"non-finite values in {tname!r}")
        return vals

    out: dict[int, CastAceLayerParams] = {}
    for lid in layer_ids:
        r = _read_vec(f"r.{lid}")
        a = _read_vec(f"a.{lid}")
        rn = math.sqrt(sum(v * v for v in r))
        if abs(rn - 1.0) > 1e-4:
            raise ValueError(f"layer {lid} r vector not unit-normalized: ||r||={rn}")
        an = math.sqrt(sum(v * v for v in a))
        if an > 1e-6:
            if abs(an - 1.0) > 1e-4:
                raise ValueError(f"layer {lid} a vector must be 0 or unit-normalized: ||a||={an}")
            dot_ra = abs(sum(x * y for x, y in zip(r, a)))
            if dot_ra > 1e-3:
                raise ValueError(f"layer {lid} a vector not orthogonal to r: |r.a|={dot_ra}")
        delta = float(delta_map[str(lid)])
        if delta <= 0.0:
            raise ValueError(f"layer {lid} delta must be > 0, got {delta}")
        out[lid] = CastAceLayerParams(
            layer_idx=lid,
            r=r,
            a=a,
            tau=float(tau_map[str(lid)]),
            alpha=float(alpha_map[str(lid)]),
            beta=float(beta_map[str(lid)]),
            delta=delta,
            cap=float(cap_map[str(lid)]),
            preserve_norm=bool(pnorm_map.get(str(lid), True)),
        )

    meta: dict[str, object] = dict(meta_raw)
    meta["_sha256"] = actual_sha
    meta["_layer_ids"] = layer_ids
    return out, meta


def cast_ace_steer_reference(
    residual: list[list[list[float]]],
    r: list[float],
    a: list[float],
    tau: float,
    alpha: float,
    beta: float,
    delta: float,
    cap: float,
    preserve_norm: bool = True,
) -> list[list[list[float]]]:
    """Exact pure-Python FP64 reference for bounded-gate CAST-ACE + L2 norm + LiberShift on [M, 4, WIDTH]."""
    out: list[list[list[float]]] = []
    for tok_streams in residual:
        n_streams = len(tok_streams)
        if n_streams != MHC_STREAMS:
            raise ValueError(f"expected {MHC_STREAMS} mHC streams, got {n_streams}")
        hbar = [sum(tok_streams[s][i] for s in range(n_streams)) / n_streams for i in range(WIDTH)]
        proj = sum(hbar[i] * r[i] for i in range(WIDTH))
        g = max(0.0, proj - tau)
        if g <= 0.0:
            out.append([list(s_row) for s_row in tok_streams])
            continue
        w = min(g / delta, cap)
        shift = [(-alpha * w * proj) * r[i] + (beta * w) * a[i] for i in range(WIDTH)]
        new_streams: list[list[float]] = []
        for s_row in tok_streams:
            z = [s_row[i] + shift[i] for i in range(WIDTH)]
            if preserve_norm:
                nh = math.sqrt(sum(v * v for v in s_row) + 1e-12)
                nz = math.sqrt(sum(v * v for v in z) + 1e-12)
                scale_n = nh / nz
                z = [v * scale_n for v in z]
            new_streams.append(z)
        out.append(new_streams)
    return out
