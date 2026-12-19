"""Fetch individual tensors from a public safetensors file on Hugging Face via HTTP range requests."""
from __future__ import annotations

import json
import struct
import urllib.request

import numpy as np

DTYPES = {"U8": np.uint8, "I8": np.int8, "F32": np.float32, "BF16": np.uint16, "F16": np.float16,
          "F8_E8M0": np.uint8, "F8_E4M3": np.uint8, "I32": np.int32}


def _get(url: str, start: int, end: int) -> bytes:
    # curl uses the system trust store (python.org builds on macOS ship without CA certs)
    import subprocess
    b = subprocess.run(["curl", "-sfL", "--max-time", "300", "-r", f"{start}-{end}", url],
                       check=True, capture_output=True).stdout
    assert len(b) == end - start + 1, (len(b), start, end)
    return b


def fetch_tensors(repo: str, rev: str, filename: str, names: list[str]) -> dict[str, np.ndarray]:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"
    n = struct.unpack("<Q", _get(url, 0, 7))[0]
    header = json.loads(_get(url, 8, 8 + n - 1))
    out = {}
    for name in names:
        h = header[name]
        a, b = h["data_offsets"]
        raw = _get(url, 8 + n + a, 8 + n + b - 1)
        out[name] = (np.frombuffer(raw, dtype=DTYPES[h["dtype"]]).reshape(h["shape"]), h["dtype"])
    return out


FP4_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant_mxfp4(packed: np.ndarray, scale_e8m0: np.ndarray) -> np.ndarray:
    """packed uint8 [N, K/2] (low nibble = even column), scale uint8 E8M0 [N, K/32] -> fp64 [N, K]."""
    lo = FP4_E2M1[packed & 0x0F]
    hi = FP4_E2M1[packed >> 4]
    vals = np.stack([lo, hi], axis=-1).reshape(packed.shape[0], -1)
    sc = np.exp2(scale_e8m0.astype(np.float64) - 127.0)
    return vals * np.repeat(sc, 32, axis=1)
