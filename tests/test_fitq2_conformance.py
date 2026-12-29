#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 conformance test suite for torch.ops._fitq2_C (SM80 / A100).

Supports BOTH pytest and standalone execution:
  # Standalone on GPU:
  python3 tests/test_fitq2_conformance.py --so /path/to/_fitq2_C.so
  # Standalone CPU-only (verifies spec vectors, reader2, and C99 oracle without GPU):
  python3 tests/test_fitq2_conformance.py --cpu-only
  # Pytest (GPU tests run when FITQ2_SO or VLLM_DSV41_FITQ2_EXT is set and CUDA is available):
  FITQ2_SO=/path/to/_fitq2_C.so pytest tests/test_fitq2_conformance.py -v

Gates:
  Gate 0 (CPU):   FORMAT.md + vectors_v2/EXPECTED.json + e2e_256x512 + C99 reference cross-check.
  Gate 1 (GPU):   15-code tile decode (fitq2_code_id, fitq2_code_words, fitq2_debug_decode) — 0-bit exact
                  on ALL deterministic vectors in ref/fitq2/vectors_v2/ (single + e2e_256x512), all 15
                  check_spec_20.py SHA-256 vectors, edge patterns, and 4096 random tiles per code.
  Gate 2 (GPU):   256x512 E2E linear forward (fitq2_linear_a8) against ref/fitq2/reader2/fitq_golden.py
                  across all 15 fq0p5..fq6 codes + plain8, with block-128 A8, Hadamard rotation, signs,
                  and FP32 s_row. Reports max_abs_err, rel_err, and cosine similarity.
  Gate 3 (GPU):   MoE exact parity (fitq2_moe_fused) — general vs FP64 PyTorch reference AND fast vs general:
                  - Uniform single-code (fq1p5, fq2, fq2p5, fq3, fq4, fq4p5, fq6) + compact all-15 sweep
                  - Heterogeneous 3-code per layer (fq1p5/fq2p5/fq4 and fq4/fq4p5/fq5)
                  - DeepSeek-V4.1 (D=5120, I=1152, top_k=6) and Hy4.1-Flash (D=1536, I=768, top_k=16)
                    at M = 1, 6, 16, 24, 64
                  - Fast path (last_path == 1) & forced general path (last_path == 2)
                  - Exact TP=2 sharding invariance (full I=2304 vs sum of two I_loc=1152 shards)
                  - expert_map partial-miss (-1 slots) & all-miss zeroing
                  - swiglu_limit clamping (limit=1.0 vs limit=10.0 vs limit=0.0)
                  - Shared vs per-expert dn_sign_in, unrotated (rot=1) empty sign tensors, bf16/fp32 topk_w
                  - Determinism & CUDA Graph capture + replay (including mutated input buffers)
                  - plain8 experts in the tiled [N/16][K/64][16][64] layout, uniform and mixed with fq4
                  - Heaviest-first tile order (knob 8 / FITQ2_HEAVY_FIRST) bit-identical to expert order
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - standalone run without pytest installed
    pytest = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
REF_FITQ2 = ROOT / "ref" / "fitq2"
READER2_DIR = REF_FITQ2 / "reader2"
VECTORS_V2 = REF_FITQ2 / "vectors_v2"
if str(READER2_DIR) not in sys.path:
    sys.path.insert(0, str(READER2_DIR))

from fitq_codec import (  # noqa: E402
    CODE_TYPES_V2,
    CodeType,
    _fwht,
    check_ring_pad_bits,
    decode_rings,
    ring_word_counts,
    run_vectors_v2,
    sign_bits,
)
from fitq_golden import (  # noqa: E402
    E2E_CODES_20,
    a8_quantize_block128,
    check_e2e_256x512,
)
from fitq_read import FitqFile  # noqa: E402

# --------------------------------------------------------------------------- Frozen ABI constants
ALL_15_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
CODE_IDS: dict[str, int] = {c: i for i, c in enumerate(ALL_15_CODES)}
CODE_IDS["plain8"] = 15

CODE_WORDS: tuple[int, ...] = (4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48)
CODE_QMAX: dict[str, int] = {
    "fq0p5": 3, "fq0p75": 2, "fq1": 15, "fq1p25": 30, "fq1p5": 30,
    "fq1p75": 30, "fq2": 45, "fq2p5": 45, "fq3": 38, "fq3p5": 42,
    "fq4": 57, "fq4p5": 57, "fq5": 229, "fq5p5": 195, "fq6": 240,
}

# Frozen debug knob indices for torch.ops._fitq2_C.fitq2_moe_debug_knob(idx, value)
KNOB_FORCE_GENERAL = 0
KNOB_LAST_PATH = 1
KNOB_DECODE_CTAS = 2
KNOB_SPLIT_MAX_GU = 3
KNOB_SPLIT_MAX_DN = 4
KNOB_STAGES = 5
KNOB_DUP = 6
KNOB_HEAVY_FIRST = 8  # "bad knob index 8" means the loaded .so predates this knob: rebuild it

PATH_FAST = 1
PATH_GENERAL = 2

# Numerical tolerances (matching BF16 output rounding + possible single-element FP32 vs FP64 FWHT A8 tie)
REL_MAX_LARGE_M = 3e-3
COS_MIN_LARGE_M = 0.99999
SMALL_M_CUTOFF = 24
REL_MAX_SMALL_M = 8e-3
COS_MIN_SMALL_M = 0.9999
FAST_VS_GEN_REL_MAX = 3e-3
FAST_VS_GEN_COS_MIN = 0.99999
TP2_REL_MAX = 3e-3
TP2_COS_MIN = 0.99999

UNIFORM_MOE_CODES: tuple[str, ...] = ("fq1p5", "fq2", "fq2p5", "fq3", "fq4", "fq4p5", "fq6")
REMAINING_MOE_CODES: tuple[str, ...] = tuple(c for c in ALL_15_CODES if c not in UNIFORM_MOE_CODES)
MOE_BATCH_SIZES: tuple[int, ...] = (1, 6, 16, 24, 64)

_LOADED_SO_PATH: str | None = None
_LOADED_OPS: Any = None


def code_unit_f32(code: str) -> float:
    """Exact canonical IEEE-754 binary32 unit from FORMAT.md §2."""
    if code == "plain8":
        return 1.0
    ct = CODE_TYPES_V2[code]
    return float(struct.unpack(">f", struct.pack(">I", ct.unit_hex))[0])


def code_centre_f32(code: str) -> float:
    """Exact mathematical centre from FORMAT.md §2."""
    if code == "plain8":
        return 128.0
    return float(CODE_TYPES_V2[code].centre)


def clear_tile_pad_bits(words_u32: np.ndarray, code: str, ring_vals: int = 256) -> np.ndarray:
    """Ensure coarse/fine unused pad bits are zero (for full 256-value tiles all 15 codes have 0 pad bits)."""
    ct = CODE_TYPES_V2[code]
    n_steps = ring_vals // ct.V
    wc, wf = ring_word_counts(n_steps, ct)
    out = np.array(words_u32, dtype=np.uint32, copy=True)
    cpad = 32 * wc - n_steps * ct.kS_c
    if cpad > 0:
        out[..., wc - 1] &= np.uint32((~((1 << cpad) - 1)) & 0xFFFFFFFF)
    if ct.f_bits == 1 and (n_steps % 8) == 4:
        out[..., wc + wf - 1] &= np.uint32(0x0F0F0F0F)
    elif ct.f_bits == 3 and (n_steps % 8) == 4:
        out[..., wc + wf - 2] &= np.uint32(0x3F3F3F3F)
        out[..., wc + wf - 1] &= np.uint32(0x3F3F3F3F)
    return out


def deterministic_spec20_words(code: str, ring_vals: int = 256) -> np.ndarray:
    """Exact SHA-256 deterministic word generator from ref/fitq2/check_spec_20.py."""
    ct = CODE_TYPES_V2[code]
    n_steps = ring_vals // ct.V
    wc, wf = ring_word_counts(n_steps, ct)
    words = []
    for i in range(wc + wf):
        h = hashlib.sha256(f"fitq20-golden:{code}:{ring_vals}:{i}".encode("ascii")).digest()
        words.append(int.from_bytes(h[:4], "little"))
    return clear_tile_pad_bits(np.asarray(words, dtype=np.uint32), code, ring_vals)


def load_fitq2_ops(so_path: str | Path | None = None):
    """Load _fitq2_C.so and return torch.ops._fitq2_C."""
    global _LOADED_SO_PATH, _LOADED_OPS
    import torch

    if so_path is None:
        so_path = os.environ.get("FITQ2_SO") or os.environ.get("VLLM_DSV41_FITQ2_EXT")
    if so_path is None:
        raise RuntimeError("No _fitq2_C.so path specified (pass --so or set FITQ2_SO / VLLM_DSV41_FITQ2_EXT)")

    resolved = str(Path(so_path).resolve())
    if _LOADED_OPS is not None:
        if _LOADED_SO_PATH != resolved:
            raise RuntimeError(f"_fitq2_C already loaded from {_LOADED_SO_PATH}, cannot reload {resolved}")
        return _LOADED_OPS

    if not Path(resolved).is_file():
        raise FileNotFoundError(f"_fitq2_C shared library not found: {resolved}")

    loaded = False
    try:
        torch.ops.load_library(resolved)
        loaded = hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_code_id")
    except Exception:
        loaded = False

    if not loaded:
        spec = importlib.util.spec_from_file_location("_fitq2_C", resolved)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not create module spec for {resolved}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

    if not (hasattr(torch.ops, "_fitq2_C") and hasattr(torch.ops._fitq2_C, "fitq2_code_id")):
        raise RuntimeError(f"Loaded {resolved}, but torch.ops._fitq2_C ops were not registered")

    _LOADED_SO_PATH = resolved
    _LOADED_OPS = torch.ops._fitq2_C
    return _LOADED_OPS


def decode_input_major_tiles(streams_u32: np.ndarray, N: int, K: int, code: str) -> np.ndarray:
    """Decode FITQ 2.0 input-major streams [K/16, N/16, W] -> uint8 matrix [N, K]."""
    ct = CODE_TYPES_V2[code]
    arr = np.ascontiguousarray(streams_u32, dtype=np.uint32).reshape(K // 16, N // 16, ct.W)
    q_tiles = decode_rings(arr.reshape(-1, ct.W), 256, ct).reshape(K // 16, N // 16, 16, 16)
    return np.ascontiguousarray(q_tiles.transpose(1, 2, 0, 3).reshape(N, K))


def tile_plain8_expert_stream(q_u8: np.ndarray) -> np.ndarray:
    """Tile a plain8 expert [N, K] as [N/16][K/64][16][64], from the byte formula in fitq2_common.h.

    Written independently of serve/fitq2_loader.py::tile_plain8_expert so a layout mistake cannot cancel out.
    """
    N, K = q_u8.shape
    n, k = np.indices((N, K))
    tile_w = np.minimum(64, K - 64 * (k // 64))  # < 64 only in the last tile of a band when K % 64 != 0
    out = np.empty(N * K, dtype=np.uint8)
    out[(n // 16) * 16 * K + (k // 64) * 1024 + (n % 16) * tile_w + k % 64] = q_u8
    return out.view(np.uint32)


def metrics(got: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Compute max_abs_err, rel_err (L2), and cosine similarity in FP64."""
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    diff = g - r
    max_abs = float(np.abs(diff).max()) if diff.size else 0.0
    gn = float(np.linalg.norm(g))
    rn = float(np.linalg.norm(r))
    rel = float(np.linalg.norm(diff) / max(rn, 1e-30))
    if gn == 0.0 and rn == 0.0:
        cos = 1.0
    else:
        cos = float(np.dot(g, r) / max(gn * rn, 1e-30))
    return {"max_abs_err": max_abs, "rel_err": rel, "cos": cos, "ref_max": float(np.abs(r).max()) if r.size else 0.0}


# --------------------------------------------------------------------------- Gate 0 (CPU oracle)
def _extract_c99_decoder_source() -> str:
    """Extract the standalone C99_DECODER string from ref/fitq2/check_spec_20.py without importing fitq."""
    src = (REF_FITQ2 / "check_spec_20.py").read_text(encoding="utf-8")
    m = re.search(r'C99_DECODER\s*=\s*r"""(.*?)"""', src, re.S)
    if not m:
        raise RuntimeError("Could not locate C99_DECODER in ref/fitq2/check_spec_20.py")
    return m.group(1)


def run_c99_reference_decode(code: str, words_u32: np.ndarray, ring_vals: int = 256) -> np.ndarray | None:
    """Decode one or more rings with the compiled C99 reference from check_spec_20.py if `cc` exists."""
    if shutil.which("cc") is None:
        return None
    c99_body = _extract_c99_decoder_source()
    arr = np.ascontiguousarray(words_u32, dtype=np.uint32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_rings, nw = arr.shape
    lines = [
        c99_body,
        "int main(void) {",
        f'  const fq2_code *c = fq2_by_name("{code}");',
        "  if (!c) return 2;",
        f"  static const uint32_t W[{n_rings}][{nw}] = {{",
    ]
    for r in range(n_rings):
        ws = ", ".join(f"0x{int(x):08X}u" for x in arr[r])
        lines.append(f"    {{{ws}}},")
    lines += [
        "  };",
        "  uint8_t q[256];",
        f"  for (int r = 0; r < {n_rings}; r++) {{",
        f"    if (check_pad_bits_v2(c, W[r], {ring_vals}) != 0) return 3;",
        f"    decode_ring_v2(c, W[r], {ring_vals}, q);",
        f"    if (fwrite(q, 1, {ring_vals}, stdout) != {ring_vals}) return 4;",
        "  }",
        "  return 0;",
        "}",
    ]
    with tempfile.TemporaryDirectory(prefix="fitq2_c99_") as td:
        c_file = Path(td) / "dec.c"
        exe = Path(td) / "dec"
        c_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(
            ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Wno-unused-function", "-Werror",
             str(c_file), "-lm", "-o", str(exe)],
            check=True,
            capture_output=True,
            text=True,
        )
        res = subprocess.run([str(exe)], check=True, capture_output=True)
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape(n_rings, ring_vals)


def run_gate0_cpu_oracle(verbose: bool = False) -> list[str]:
    """Gate 0: verify FORMAT.md, vectors_v2/EXPECTED.json, e2e_256x512, and C99 oracle parity."""
    fails: list[str] = []
    print("[Gate 0] CPU spec & vectors_v2 oracle verification")

    # 1. Verify CODE_WORDS matches reader2 CODE_TYPES_V2
    for cid, cname in enumerate(ALL_15_CODES):
        ct = CODE_TYPES_V2[cname]
        if ct.W != CODE_WORDS[cid]:
            fails.append(f"Gate 0: {cname} W={ct.W} != frozen ABI {CODE_WORDS[cid]}")

    # 2. Run independent reader2 vector verifiers
    rc_v2 = run_vectors_v2(str(REF_FITQ2 / "FORMAT.md"), str(VECTORS_V2 / "EXPECTED.json"))
    if rc_v2 != 0:
        fails.append("Gate 0: reader2 run_vectors_v2 failed")
    rc_e2e = check_e2e_256x512(str(VECTORS_V2 / "e2e_256x512"))
    if rc_e2e != 0:
        fails.append("Gate 0: reader2 check_e2e_256x512 failed")

    # 3. Cross-check all 15 deterministic spec_20 tiles + block-128 A8 ties against compiled C99_DECODER
    if shutil.which("cc") is not None:
        c99_body = _extract_c99_decoder_source()
        # Deterministic 256-float A8 tie + 1e-8 zero-floor vector (matching check_spec_20.py)
        x_a8 = np.zeros(256, dtype=np.float32)
        x_a8[:8] = np.array([127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0], dtype=np.float32)
        for i in range(8, 128):
            x_a8[i] = np.float32(math.sin(i * 1.3) * 37.25)
        a_ref_py, sc_ref_py, _ = a8_quantize_block128(x_a8.reshape(1, 256), block_size=128)
        a_ref_list = [int(v) for v in a_ref_py.reshape(-1).tolist()]
        sc_ref_u32 = [int(v) for v in sc_ref_py.reshape(-1).view("<u4").tolist()]
        x_hex = ", ".join(f"u32_to_f32(0x{int(u):08X}u)" for u in x_a8.view("<u4").tolist())
        a_ref_s = ", ".join(str(v) for v in a_ref_list)
        sc_ref_s = ", ".join(f"0x{v:08X}u" for v in sc_ref_u32)

        driver = [
            c99_body,
            "int main(void) {",
            "  uint8_t q[256];",
        ]
        py_refs: list[tuple[str, np.ndarray]] = []
        for cname in ALL_15_CODES:
            w = deterministic_spec20_words(cname, 256)
            q_py = decode_rings(w[None, :], 256, CODE_TYPES_V2[cname])[0]
            py_refs.append((cname, q_py))
            ws = ", ".join(f"0x{int(x):08X}u" for x in w)
            driver += [
                f'  {{ static const uint32_t ww[{len(w)}] = {{{ws}}};',
                f'    const fq2_code *c = fq2_by_name("{cname}");',
                "    if (!c || check_pad_bits_v2(c, ww, 256) != 0) return 2;",
                "    decode_ring_v2(c, ww, 256, q);",
                "    if (fwrite(q, 1, 256, stdout) != 256) return 3;",
                "  }",
            ]
        driver += [
            f"  {{ float xa[256] = {{{x_hex}}};",
            "    int8_t ao[256]; float so[2];",
            f"    static const int8_t aref[256] = {{{a_ref_s}}};",
            f"    static const uint32_t sref[2] = {{{sc_ref_s}}};",
            "    quantize_a8_block128(xa, 256, ao, so);",
            "    for (int i = 0; i < 256; i++) if (ao[i] != aref[i]) return 40;",
            "    for (int b = 0; b < 2; b++) if (f32_to_u32(so[b]) != sref[b]) return 41;",
            "  }",
            "  return 0;",
            "}",
        ]
        with tempfile.TemporaryDirectory(prefix="fitq2_c99_all15_") as td:
            c_file = Path(td) / "all15.c"
            exe = Path(td) / "all15"
            c_file.write_text("\n".join(driver) + "\n", encoding="utf-8")
            cc_res = subprocess.run(
                ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_file), "-lm", "-o", str(exe)],
                capture_output=True,
                text=True,
            )
            if cc_res.returncode != 0:
                fails.append(f"Gate 0: C99_DECODER compile failed: {cc_res.stderr.strip()}")
            else:
                run_res = subprocess.run([str(exe)], capture_output=True)
                if run_res.returncode != 0 or len(run_res.stdout) != 15 * 256:
                    fails.append(f"Gate 0: C99_DECODER exec failed rc={run_res.returncode}")
                else:
                    q_c99_all = np.frombuffer(run_res.stdout, dtype=np.uint8).reshape(15, 256)
                    for idx, (cname, q_py) in enumerate(py_refs):
                        if not np.array_equal(q_c99_all[idx], q_py):
                            fails.append(f"Gate 0: C99 vs reader2 mismatch on {cname}")
                    if not fails:
                        print("    C99_DECODER vs reader2 (15/15 codes + block-128 A8 ties/zero-floor): 0-bit exact PASS")
    else:
        print("    (cc not found; skipped optional C99 cross-check — reader2 verified against frozen SHA-256)")

    if verbose and not fails:
        print("    Gate 0 PASS")
    return fails


# --------------------------------------------------------------------------- Gate 1 (GPU tile decode)
def run_gate1_tile_decode(ops, dev, verbose: bool = False) -> list[str]:
    """Gate 1: 0-bit exact tile decode across all 15 fq0p5..fq6 codes."""
    import torch

    fails: list[str] = []
    print("[Gate 1] 15-code tile decode (fitq2_code_id / fitq2_code_words / fitq2_debug_decode)")

    def record(ok: bool, msg: str) -> None:
        if not ok:
            fails.append(msg)
            print(f"    FAIL: {msg}")

    # 1. ABI code_id & code_words checks
    for cname, expected_cid in CODE_IDS.items():
        got_cid = int(ops.fitq2_code_id(cname))
        record(got_cid == expected_cid, f"fitq2_code_id({cname!r}) got {got_cid}, expected {expected_cid}")
    for cid, expected_w in enumerate(CODE_WORDS):
        got_w = int(ops.fitq2_code_words(cid))
        record(got_w == expected_w, f"fitq2_code_words({cid}/{ALL_15_CODES[cid]}) got {got_w}, expected {expected_w}")
    record(int(ops.fitq2_code_words(CODE_IDS["plain8"])) == 0,
           f"fitq2_code_words(15/plain8) got {int(ops.fitq2_code_words(CODE_IDS['plain8']))}, expected 0")
    for bad_name in ("t2", "t3", "t4", "t6", "fq7", "fq0", ""):
        threw = False
        try:
            ops.fitq2_code_id(bad_name)
        except Exception:
            threw = True
        record(threw, f"fitq2_code_id({bad_name!r}) must reject legacy/unknown code")

    # 2. Deterministic vectors from vectors_v2/single/
    fq_single = FitqFile(str(VECTORS_V2 / "single"))
    single_checked = 0
    for tname, rec in sorted(fq_single.tensors.items()):
        if rec["kind"] != "packed":
            continue
        code = rec["code"]
        cid = CODE_IDS[code]
        ct = CODE_TYPES_V2[code]
        N, K = rec["shape"]
        streams_u32 = fq_single.part(tname, "streams").view("<u4").reshape(K // 16, N // 16, ct.W)
        flat_u32 = np.ascontiguousarray(streams_u32).reshape(-1, ct.W)
        q_gpu = ops.fitq2_debug_decode(torch.from_numpy(flat_u32.view(np.int32)).to(dev), cid).cpu().numpy()
        q_ref = decode_rings(flat_u32, 256, ct)
        record(q_gpu.dtype == np.uint8 and q_gpu.shape == (flat_u32.shape[0], 256),
               f"vectors_v2/single {tname}: bad shape/dtype {q_gpu.shape}/{q_gpu.dtype}")
        record(np.array_equal(q_gpu, q_ref), f"vectors_v2/single {tname} ({code}): GPU decode != reader2")
        # Verify input-major reconstruction matches FitqFile.decode(tname)[0]
        q_mat_gpu = q_gpu.reshape(K // 16, N // 16, 16, 16).transpose(1, 2, 0, 3).reshape(N, K)
        q_mat_ref = fq_single.decode(tname)[0]
        record(np.array_equal(q_mat_gpu, q_mat_ref),
               f"vectors_v2/single {tname} ({code}): input-major [K/16,N/16] reconstruction mismatch")
        single_checked += 1
    print(f"    vectors_v2/single ({single_checked} packed tensors): {'PASS' if not fails else 'FAIL'}")

    # 3. Deterministic vectors from vectors_v2/e2e_256x512/ (15 codes x 512 tiles = 7,680 tiles)
    fq_e2e = FitqFile(str(VECTORS_V2 / "e2e_256x512"))
    e2e_tiles_total = 0
    for code in ALL_15_CODES:
        tname = f"model.language_model.layers.0.proj_{code}.weight"
        cid = CODE_IDS[code]
        ct = CODE_TYPES_V2[code]
        N, K = fq_e2e.tensors[tname]["shape"]
        streams_u32 = fq_e2e.part(tname, "streams").view("<u4").reshape(K // 16, N // 16, ct.W)
        flat_u32 = np.ascontiguousarray(streams_u32).reshape(-1, ct.W)
        q_gpu = ops.fitq2_debug_decode(torch.from_numpy(flat_u32.view(np.int32)).to(dev), cid).cpu().numpy()
        q_ref = decode_rings(flat_u32, 256, ct)
        record(np.array_equal(q_gpu, q_ref), f"vectors_v2/e2e_256x512 {code} (512 tiles): 0-bit mismatch")
        e2e_tiles_total += flat_u32.shape[0]
    print(f"    vectors_v2/e2e_256x512 ({e2e_tiles_total} tiles across 15 codes): {'PASS' if not fails else 'FAIL'}")

    # 4. check_spec_20.py SHA-256 vectors + edge patterns + 4096 random tiles stress per code
    rng = np.random.default_rng(20261226)
    for cid, code in enumerate(ALL_15_CODES):
        ct = CODE_TYPES_V2[code]
        W = ct.W
        spec_tile = deterministic_spec20_words(code, 256)[None, :]
        zeros_tile = np.zeros((1, W), dtype=np.uint32)
        ones_tile = clear_tile_pad_bits(np.full((1, W), 0xFFFFFFFF, dtype=np.uint32), code, 256)
        alt_tiles = np.stack([
            np.full(W, 0x55555555, dtype=np.uint32),
            np.full(W, 0xAAAAAAAA, dtype=np.uint32),
            np.full(W, 0x0F0F0F0F, dtype=np.uint32),
            np.full(W, 0xF0F0F0F0, dtype=np.uint32),
        ], axis=0)
        rnd_tiles = rng.integers(0, 2**32, size=(4096, W), dtype=np.uint64).astype(np.uint32)
        batch = np.ascontiguousarray(np.concatenate([spec_tile, zeros_tile, ones_tile, alt_tiles, rnd_tiles], axis=0))
        q_gpu = ops.fitq2_debug_decode(torch.from_numpy(batch.view(np.int32)).to(dev), cid).cpu().numpy()
        q_ref = decode_rings(batch, 256, ct)
        ok_zero = not q_gpu[1].any()
        ok_range = int(q_gpu.max()) <= CODE_QMAX[code]
        ok_exact = np.array_equal(q_gpu, q_ref)
        record(ok_zero, f"decode stress {code}: all-zero invariant failed (max={q_gpu[1].max()})")
        record(ok_range, f"decode stress {code}: q.max()={q_gpu.max()} > Q_MAX={CODE_QMAX[code]}")
        record(ok_exact, f"decode stress {code}: {batch.shape[0]} tiles 0-bit mismatch")
        if verbose or not (ok_zero and ok_range and ok_exact):
            print(f"    {code:6s} id={cid:2d} W={W:2d} ({batch.shape[0]} tiles, max_q={int(q_gpu.max()):3d}/{CODE_QMAX[code]:3d}): "
                  f"{'PASS' if (ok_zero and ok_range and ok_exact) else 'FAIL'}")

    # 5. Odd non-power-of-two tile counts (catches grid/tail launch bugs)
    for cid in (0, 4, 6, 10, 12, 14):
        code = ALL_15_CODES[cid]
        ct = CODE_TYPES_V2[code]
        for T in (1, 7, 17, 63, 257):
            tiles = rng.integers(0, 2**32, size=(T, ct.W), dtype=np.uint64).astype(np.uint32)
            q_gpu = ops.fitq2_debug_decode(torch.from_numpy(tiles.view(np.int32)).to(dev), cid).cpu().numpy()
            q_ref = decode_rings(tiles, 256, ct)
            record(np.array_equal(q_gpu, q_ref), f"decode odd T={T} {code}: 0-bit mismatch")

    print(f"    Gate 1 summary: {'PASS (0-bit exact across all 15 codes)' if not fails else f'FAIL ({len(fails)} issues)'}")
    return fails


# --------------------------------------------------------------------------- Gate 2 (256x512 linear A8)
def _linear_a8_reference_fp64(
    x_f32: np.ndarray,
    q_u8: np.ndarray,
    s_row_f32: np.ndarray,
    sig_in_bits: np.ndarray | None,
    sig_out_bits: np.ndarray | None,
    rot_in: int,
    rot_out: int,
    a8_block_size: int,
    unit: float,
    centre: float,
) -> np.ndarray:
    """Exact FITQ 2.0 linear forward reference (FORMAT.md §2.2 & §4, matching fitq_golden.py)."""
    M, K = x_f32.shape
    N = q_u8.shape[0]
    b_a8 = K if a8_block_size <= 0 else a8_block_size

    x64 = x_f32.astype(np.float64)
    if rot_in > 1:
        assert sig_in_bits is not None
        s_in = np.where(sig_in_bits, -1.0, 1.0)
        x_rot = _fwht(x64 * s_in[None, :], rot_in).astype(np.float32)
    else:
        x_rot = x_f32.astype(np.float32)

    x_q, x_scale, x_bsum = a8_quantize_block128(x_rot, block_size=b_a8)
    nb = K // b_a8
    x_q_blk = x_q.reshape(M, nb, b_a8).astype(np.int32)
    q_blk = q_u8.reshape(N, nb, b_a8).astype(np.int32)
    dot_u8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_blk, optimize=True).astype(np.int32)

    weighted_acc = (dot_u8.astype(np.float64) * x_scale[:, None, :].astype(np.float64)).sum(axis=-1)
    weighted_sum_a = (x_bsum.astype(np.float64) * x_scale.astype(np.float64)).sum(axis=-1)
    y_rot = (
        s_row_f32[None, :].astype(np.float64)
        * float(np.float32(unit))
        * (weighted_acc - float(np.float32(centre)) * weighted_sum_a[:, None])
    )
    if rot_out > 1:
        assert sig_out_bits is not None
        s_out = np.where(sig_out_bits, -1.0, 1.0)
        y = _fwht(y_rot, rot_out) * s_out[None, :]
    else:
        y = y_rot
    return y.astype(np.float32)


def run_gate2_linear_a8(ops, dev, verbose: bool = False) -> list[str]:
    """Gate 2: 256x512 E2E fitq2_linear_a8 across all 15 codes + plain8 + rotation/batch configs."""
    import torch

    fails: list[str] = []
    print("[Gate 2] 256x512 E2E linear forward (fitq2_linear_a8 vs reader2/fitq_golden.py)")

    def record(ok: bool, msg: str) -> None:
        if not ok:
            fails.append(msg)
            print(f"    FAIL: {msg}")

    e2e_dir = VECTORS_V2 / "e2e_256x512"
    exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
    fq = FitqFile(str(e2e_dir))
    N, K = int(exp["shape"][0]), int(exp["shape"][1])
    B_ROT_IN = int(exp["rot_in"])
    B_ROT_OUT = int(exp["rot_out"])
    A8_B = int(exp["a8_block_size"])
    sign_in_raw = fq.part(exp["sign_in"], "bits").view("<u4")
    sign_in_bits = sign_bits(sign_in_raw, K)
    sign_in_t = torch.from_numpy(np.ascontiguousarray(sign_in_raw).view(np.int32)).to(dev)

    with np.load(e2e_dir / exp["reference_npz"]) as ref_npz:
        X_f32 = ref_npz["X"].astype(np.float32)  # [4, 512]
        x_f32_t = torch.from_numpy(X_f32).to(dev)
        x_bf16 = torch.from_numpy(X_f32).to(torch.bfloat16).to(dev)
        X_from_bf16 = x_bf16.float().cpu().numpy()

        print(f"    {'code':7s} | {'max_abs(fp32)':>13s} | {'max_abs(bf16)':>13s} | {'rel(bf16)':>10s} | {'cos(bf16)':>10s} | status")
        print(f"    {'-'*7}-+-{'-'*13}-+-{'-'*13}-+-{'-'*10}-+-{'-'*10}-+-------")
        for code in E2E_CODES_20:
            cid = CODE_IDS[code]
            ct = CODE_TYPES_V2[code]
            tname = exp["codes"][code]["tensor"]
            rec = fq.tensors[tname]
            unit = float(rec["unit"])
            centre = float(ct.centre)

            streams_u32 = fq.part(tname, "streams").view("<u4").reshape(K // 16, N // 16, ct.W)
            s_row_f32 = fq.part(tname, "s_row").view("<f4").astype(np.float32)
            out_signs_u32 = fq.part(tname, "out_signs").view("<u4")
            out_signs_bits = sign_bits(out_signs_u32, N)

            streams_t = torch.from_numpy(np.ascontiguousarray(streams_u32).view(np.int32)).to(dev)
            s_row_t = torch.from_numpy(np.ascontiguousarray(s_row_f32)).to(dev)
            out_signs_t = torch.from_numpy(np.ascontiguousarray(out_signs_u32).view(np.int32)).to(dev)

            # A) Direct FP32 path vs frozen e2e_reference.npz y_a8__<code> (zero BF16 rounding noise!)
            out_f32 = torch.full((X_f32.shape[0], N), 7.25, dtype=torch.float32, device=dev)
            ops.fitq2_linear_a8(
                x_f32_t, streams_t, s_row_t, sign_in_t, out_signs_t,
                cid, B_ROT_IN, B_ROT_OUT, A8_B, unit, centre, out_f32,
            )

            # B) Primary BF16 path + determinism check
            out1 = torch.full((X_f32.shape[0], N), 7.25, dtype=torch.bfloat16, device=dev)
            out2 = torch.full((X_f32.shape[0], N), -3.5, dtype=torch.bfloat16, device=dev)
            ops.fitq2_linear_a8(
                x_bf16, streams_t, s_row_t, sign_in_t, out_signs_t,
                cid, B_ROT_IN, B_ROT_OUT, A8_B, unit, centre, out1,
            )
            ops.fitq2_linear_a8(
                x_bf16, streams_t, s_row_t, sign_in_t, out_signs_t,
                cid, B_ROT_IN, B_ROT_OUT, A8_B, unit, centre, out2,
            )
            torch.cuda.synchronize()
            det = bool(torch.equal(out1, out2))
            y_gpu_f32 = out_f32.cpu().numpy()
            y_gpu = out1.float().cpu().numpy()

            q_u8 = decode_input_major_tiles(streams_u32, N, K, code)
            y_ref_bf16x = _linear_a8_reference_fp64(
                X_from_bf16, q_u8, s_row_f32, sign_in_bits, out_signs_bits,
                B_ROT_IN, B_ROT_OUT, A8_B, unit, centre,
            )
            y_ref_npz = ref_npz[f"y_a8__{code}"].astype(np.float32)

            m_f32 = metrics(y_gpu_f32, y_ref_npz)
            m_bf16 = metrics(y_gpu, y_ref_bf16x)
            max_abs_f32_bar = max(1e-4, 2e-5 * m_f32["ref_max"])
            max_abs_bf16_bar = max(0.05, 0.03 * m_bf16["ref_max"])
            ok = (
                det
                and bool(np.isfinite(y_gpu_f32).all())
                and bool(np.isfinite(y_gpu).all())
                and m_f32["max_abs_err"] <= max_abs_f32_bar
                and m_f32["rel_err"] < 1e-4
                and m_bf16["rel_err"] < 6e-3
                and m_bf16["cos"] >= 0.99995
                and m_bf16["max_abs_err"] <= max_abs_bf16_bar
            )
            print(
                f"    {code:7s} | {m_f32['max_abs_err']:13.4e} | {m_bf16['max_abs_err']:13.4e} | "
                f"{m_bf16['rel_err']:10.3e} | {m_bf16['cos']:10.7f} | {'PASS' if ok else 'FAIL'}"
            )
            record(
                ok,
                f"Gate 2 e2e_256x512 {code}: det={det} f32_max={m_f32['max_abs_err']:.3e} "
                f"bf16_max={m_bf16['max_abs_err']:.3e} rel_bf16={m_bf16['rel_err']:.3e} cos={m_bf16['cos']:.7f}",
            )

    # 2. plain8 (code_id=15, uint8 [N, K]) at 256x512 (rotated 128/128 AND unrotated 1/1) + batch variations
    rng = np.random.default_rng(20261227)
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)

    q_p8 = rng.integers(0, 256, size=(N, K), dtype=np.uint8)
    s_row_p8 = rng.uniform(0.005, 0.02, size=N).astype(np.float32)
    out_signs_p8_u32 = rng.integers(0, 2**32, size=N // 32, dtype=np.uint64).astype(np.uint32)
    out_signs_p8_bits = sign_bits(out_signs_p8_u32, N)
    # plain8 payload: contiguous CUDA uint8 [N, K] (matches FORMAT.md <w>.q and fitq2_ref_ops.cu)
    p8_streams_t = torch.from_numpy(np.ascontiguousarray(q_p8)).to(dev)
    p8_srow_t = torch.from_numpy(s_row_p8).to(dev)
    p8_os_t = torch.from_numpy(out_signs_p8_u32.view(np.int32)).to(dev)

    for label, M_b, rin, rout in (
        ("plain8_rot128_M4", 4, 128, 128),
        ("plain8_rot128_M1", 1, 128, 128),
        ("plain8_unrot_M4", 4, 1, 1),
        ("plain8_rotin128_rout1_M17", 17, 128, 1),
        ("plain8_rot1_rout128_M64", 64, 1, 128),
    ):
        xb = (torch.randn(M_b, K, generator=torch.Generator().manual_seed(100 + M_b + rin)) * 0.5).to(torch.bfloat16).to(dev)
        out = torch.empty((M_b, N), dtype=torch.bfloat16, device=dev)
        si_t = sign_in_t if rin > 1 else empty_i32
        so_t = p8_os_t if rout > 1 else empty_i32
        ops.fitq2_linear_a8(xb, p8_streams_t, p8_srow_t, si_t, so_t, CODE_IDS["plain8"], rin, rout, 128, 1.0, 128.0, out)
        torch.cuda.synchronize()
        y_gpu = out.float().cpu().numpy()
        y_ref = _linear_a8_reference_fp64(
            xb.float().cpu().numpy(), q_p8, s_row_p8,
            sign_in_bits if rin > 1 else None,
            out_signs_p8_bits if rout > 1 else None,
            rin, rout, 128, 1.0, 128.0,
        )
        m = metrics(y_gpu, y_ref)
        # For unrotated rot_in=1, FORMAT.md §4 allows A16 execution as well as A8; check against A16 too if needed
        ok = bool(np.isfinite(y_gpu).all()) and m["rel_err"] < 8e-3 and m["cos"] >= 0.9999
        if not ok and rin == 1:
            w_p8 = s_row_p8[:, None].astype(np.float64) * (q_p8.astype(np.float64) - 128.0)
            y_a16 = xb.float().cpu().numpy().astype(np.float64) @ w_p8.T
            if rout > 1:
                y_a16 = _fwht(y_a16, rout) * np.where(out_signs_p8_bits, -1.0, 1.0)[None, :]
            m_a16 = metrics(y_gpu, y_a16)
            if bool(np.isfinite(y_gpu).all()) and m_a16["rel_err"] < 5e-3 and m_a16["cos"] >= 0.99998:
                ok = True
                m = m_a16
        if verbose or not ok:
            print(f"    {label:26s}: max_abs={m['max_abs_err']:.3e} rel={m['rel_err']:.3e} cos={m['cos']:.7f} {'PASS' if ok else 'FAIL'}")
        record(ok, f"Gate 2 {label}: max_abs={m['max_abs_err']:.3e} rel={m['rel_err']:.3e} cos={m['cos']:.7f}")

    # 3. Packed multi-batch & rotation boundary matrix (M=1, 17, 64; rot_in/rot_out combos)
    for code, M_b, rin, rout in (
        ("fq0p5", 1, 128, 128),
        ("fq2", 17, 1, 1),
        ("fq4", 64, 128, 1),
        ("fq6", 17, 1, 128),
        ("fq5", 64, 512, 256),
    ):
        cid = CODE_IDS[code]
        ct = CODE_TYPES_V2[code]
        tname = exp["codes"][code]["tensor"]
        rec = fq.tensors[tname]
        unit, centre = float(rec["unit"]), float(ct.centre)
        streams_u32 = fq.part(tname, "streams").view("<u4").reshape(K // 16, N // 16, ct.W)
        s_row_f32 = fq.part(tname, "s_row").view("<f4").astype(np.float32)
        out_signs_u32 = fq.part(tname, "out_signs").view("<u4")
        out_signs_bits = sign_bits(out_signs_u32, N)

        streams_t = torch.from_numpy(np.ascontiguousarray(streams_u32).view(np.int32)).to(dev)
        s_row_t = torch.from_numpy(np.ascontiguousarray(s_row_f32)).to(dev)
        si_t = sign_in_t if rin > 1 else empty_i32
        so_t = torch.from_numpy(np.ascontiguousarray(out_signs_u32).view(np.int32)).to(dev) if rout > 1 else empty_i32
        xb = (torch.randn(M_b, K, generator=torch.Generator().manual_seed(700 + cid + M_b)) * 0.5).to(torch.bfloat16).to(dev)
        out = torch.empty((M_b, N), dtype=torch.bfloat16, device=dev)
        ops.fitq2_linear_a8(xb, streams_t, s_row_t, si_t, so_t, cid, rin, rout, 128, unit, centre, out)
        torch.cuda.synchronize()
        y_gpu = out.float().cpu().numpy()
        q_u8 = decode_input_major_tiles(streams_u32, N, K, code)
        y_ref = _linear_a8_reference_fp64(
            xb.float().cpu().numpy(), q_u8, s_row_f32,
            sign_in_bits if rin > 1 else None,
            out_signs_bits if rout > 1 else None,
            rin, rout, 128, unit, centre,
        )
        m = metrics(y_gpu, y_ref)
        rmax = REL_MAX_LARGE_M if M_b >= SMALL_M_CUTOFF else REL_MAX_SMALL_M
        cmin = COS_MIN_LARGE_M if M_b >= SMALL_M_CUTOFF else COS_MIN_SMALL_M
        ok = bool(np.isfinite(y_gpu).all()) and m["rel_err"] < rmax and m["cos"] >= cmin
        if verbose or not ok:
            print(f"    {code:6s} M={M_b:2d} rot=({rin},{rout}): max_abs={m['max_abs_err']:.3e} rel={m['rel_err']:.3e} cos={m['cos']:.7f} {'PASS' if ok else 'FAIL'}")
        record(ok, f"Gate 2 {code} M={M_b} rot=({rin},{rout}): rel={m['rel_err']:.3e} cos={m['cos']:.7f}")

    print(f"    Gate 2 summary: {'PASS' if not fails else f'FAIL ({len(fails)} issues)'}")
    return fails


# --------------------------------------------------------------------------- Gate 3 (MoE exact parity)
def _torch_had_fp64(x, b: int):
    """Orthonormal Sylvester Hadamard on consecutive blocks of b along the last axis (torch, fp64)."""
    import torch

    if b <= 1:
        return x
    n = x.shape[-1]
    y = x.reshape(*x.shape[:-1], n // b, b)
    h = 1
    while h < b:
        y = y.reshape(*y.shape[:-1], b // (2 * h), 2, h)
        y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], dim=-2).reshape(*y.shape[:-3], b)
        h *= 2
    return (y / math.sqrt(b)).reshape(x.shape)


def _torch_a8_block_fp64(v, block_size: int):
    """FORMAT.md §4 normative FP32 ties-to-even block-B dynamic INT8 quantization, dequantized in FP64."""
    import torch

    K = v.shape[-1]
    b = K if block_size <= 0 else block_size
    assert K % b == 0, f"K={K} not divisible by a8_block_size={b}"
    v32 = v.float().reshape(*v.shape[:-1], K // b, b)
    amax = v32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s_inv = torch.tensor(127.0, dtype=torch.float32, device=v.device) / amax
    q = torch.clamp(torch.round(v32 * s_inv), -127.0, 127.0)
    scale = amax / torch.tensor(127.0, dtype=torch.float32, device=v.device)
    return (q.double() * scale.double()).reshape(v.shape)


def _sign_words_to_pm(words_u32: np.ndarray, n: int, dev):
    import torch

    idx = np.arange(n)
    bits = (words_u32[idx // 32] >> (idx % 32).astype(np.uint32)) & np.uint32(1)
    return torch.from_numpy(np.where(bits == 1, -1.0, 1.0)).to(dev)


class SynFitq2MoELayer:
    """Synthetic FITQ 2.0 MoE layer matching the frozen torch.ops._fitq2_C ABI contract.

    ABI details (locked across fitq2_common.h, fitq2_ref_ops.cu, fitq2_fast.cu):
      - gu_srow / dn_srow are RAW manifest FP32 s_row (kernel multiplies by code_unit(code_id)
        and subtracts code_centre(code_id)).
      - gu_streams / dn_streams are input_major [K/16, N/16, W] per local expert starting at
        gu_stream_word_off / dn_stream_word_off.
      - expert_meta is [Kl, 6] int64:
        [gu_code_id, dn_code_id, gu_stream_word_off, dn_stream_word_off, gu_srow_off, dn_srow_off].
      - expert_map is [E_global] int32 mapping global id -> local index in [0, Kl) or -1 (miss/hot).
    """

    def __init__(
        self,
        dev,
        D: int,
        I: int,
        gu_codes: list[str],
        dn_codes: list[str],
        n_miss: int = 2,
        seed: int = 42,
        scale_mult: float = 1.0,
        shared_dn_sign_in: bool = False,
        _prebuilt: dict[str, Any] | None = None,
    ):
        import torch

        self.dev = dev
        self.D = D
        self.I = I
        self.Kl = len(gu_codes)
        assert len(dn_codes) == self.Kl
        self.gu_codes = list(gu_codes)
        self.dn_codes = list(dn_codes)
        self.n_miss = n_miss
        self.E_global = self.Kl + n_miss
        self.shared_dn_sign_in = shared_dn_sign_in

        if _prebuilt is not None:
            self._init_from_prebuilt(_prebuilt)
            return

        rng = np.random.default_rng(seed)
        gu_stream_parts: list[np.ndarray] = []
        dn_stream_parts: list[np.ndarray] = []
        gu_srow_parts: list[np.ndarray] = []
        dn_srow_parts: list[np.ndarray] = []
        gu_os_list: list[np.ndarray] = []
        dn_os_list: list[np.ndarray] = []
        dn_is_list: list[np.ndarray] = []
        meta = np.zeros((self.Kl, 6), dtype=np.int64)

        self._raw_experts: list[dict[str, Any]] = []
        gu_word_off = 0
        dn_word_off = 0
        gu_srow_off = 0
        dn_srow_off = 0

        for e in range(self.Kl):
            gc, dc = gu_codes[e], dn_codes[e]
            gc_id, dc_id = CODE_IDS[gc], CODE_IDS[dc]

            # Input-major streams: gate_up [D/16, 2*I/16, Wg], down [I/16, D/16, Wd]; plain8 experts are tiled bytes
            gu_w, q_gu = self._random_weight(rng, 2 * I, D, gc, zero_corner=(e == 0))  # legal all-zero tiles (q == 0)
            dn_w, q_dn = self._random_weight(rng, D, I, dc)

            # Raw manifest FP32 s_row; scale ~ 2/sqrt(K) keeps activations O(1) after multiplying by canonical unit
            gu_sr = (rng.uniform(0.5, 1.5, size=2 * I) * (2.0 * scale_mult / math.sqrt(D))).astype(np.float32)
            dn_sr = (rng.uniform(0.5, 1.5, size=D) * (2.0 * scale_mult / math.sqrt(I))).astype(np.float32)

            gu_os = rng.integers(0, 2**32, size=(2 * I + 31) // 32, dtype=np.uint64).astype(np.uint32)
            dn_os = rng.integers(0, 2**32, size=(D + 31) // 32, dtype=np.uint64).astype(np.uint32)
            dn_is = rng.integers(0, 2**32, size=(I + 31) // 32, dtype=np.uint64).astype(np.uint32)

            # Rotated weights in exact FORMAT.md §2 FP32 chain (stored on CPU as FP32 to cap GPU VRAM)
            wt_gu = ((q_gu.astype(np.float32) - np.float32(code_centre_f32(gc))) * np.float32(code_unit_f32(gc))) * gu_sr[:, None]
            wt_dn = ((q_dn.astype(np.float32) - np.float32(code_centre_f32(dc))) * np.float32(code_unit_f32(dc))) * dn_sr[:, None]

            meta[e] = [gc_id, dc_id, gu_word_off, dn_word_off, gu_srow_off, dn_srow_off]
            gu_flat = gu_w.reshape(-1)
            dn_flat = dn_w.reshape(-1)
            gu_stream_parts.append(gu_flat)
            dn_stream_parts.append(dn_flat)
            gu_srow_parts.append(gu_sr)
            dn_srow_parts.append(dn_sr)
            gu_os_list.append(gu_os)
            dn_os_list.append(dn_os)
            dn_is_list.append(dn_is)
            gu_word_off += gu_flat.size
            dn_word_off += dn_flat.size
            gu_srow_off += 2 * I
            dn_srow_off += D

            self._raw_experts.append({
                "gu_code": gc, "dn_code": dc,
                "gu_w": gu_w, "dn_w": dn_w,
                "gu_sr": gu_sr, "dn_sr": dn_sr,
                "gu_os": gu_os, "dn_os": dn_os, "dn_is": dn_is,
                "wt_gu_cpu": wt_gu, "wt_dn_cpu": wt_dn,
            })

        gu_sign_in_u32 = rng.integers(0, 2**32, size=(D + 31) // 32, dtype=np.uint64).astype(np.uint32)
        if shared_dn_sign_in:
            shared_dn_is = dn_is_list[0].copy()
            for e in range(self.Kl):
                self._raw_experts[e]["dn_is"] = shared_dn_is
                dn_is_list[e] = shared_dn_is

        self._gu_sign_in_u32 = gu_sign_in_u32
        self._build_device_tensors(
            gu_stream_parts, dn_stream_parts, gu_srow_parts, dn_srow_parts,
            gu_os_list, dn_os_list, dn_is_list, meta, gu_sign_in_u32,
        )

    @staticmethod
    def _random_weight(rng, N: int, K: int, code: str, zero_corner: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Random expert matrix as (u32 stream words in fitq2_moe_fused layout, decoded uint8 [N, K])."""
        if code == "plain8":
            q = rng.integers(0, 256, size=(N, K), dtype=np.uint8)
            return tile_plain8_expert_stream(q), q
        w = rng.integers(0, 2**32, size=(K // 16, N // 16, CODE_TYPES_V2[code].W), dtype=np.uint64).astype(np.uint32)
        if zero_corner:
            w[:2, :2, :] = 0
        return w, decode_input_major_tiles(w, N, K, code)

    def _init_from_prebuilt(self, pb: dict[str, Any]) -> None:
        self._raw_experts = pb["raw_experts"]
        self._gu_sign_in_u32 = pb["gu_sign_in_u32"]
        self._build_device_tensors(
            pb["gu_stream_parts"], pb["dn_stream_parts"], pb["gu_srow_parts"], pb["dn_srow_parts"],
            pb["gu_os_list"], pb["dn_os_list"], pb["dn_is_list"], pb["meta"], pb["gu_sign_in_u32"],
        )

    def _build_device_tensors(
        self, gu_stream_parts, dn_stream_parts, gu_srow_parts, dn_srow_parts,
        gu_os_list, dn_os_list, dn_is_list, meta, gu_sign_in_u32,
    ) -> None:
        import torch

        self.gu_streams = torch.from_numpy(np.concatenate(gu_stream_parts).view(np.int32)).to(self.dev)
        self.dn_streams = torch.from_numpy(np.concatenate(dn_stream_parts).view(np.int32)).to(self.dev)
        self.gu_srow = torch.from_numpy(np.concatenate(gu_srow_parts)).to(self.dev)
        self.dn_srow = torch.from_numpy(np.concatenate(dn_srow_parts)).to(self.dev)
        self.gu_out_signs = torch.from_numpy(np.stack(gu_os_list, axis=0).view(np.int32)).to(self.dev)
        self.dn_out_signs = torch.from_numpy(np.stack(dn_os_list, axis=0).view(np.int32)).to(self.dev)
        self.gu_sign_in = torch.from_numpy(gu_sign_in_u32.view(np.int32)).to(self.dev)
        if self.shared_dn_sign_in:
            self.dn_sign_in = torch.from_numpy(dn_is_list[0].view(np.int32)).to(self.dev)
        else:
            self.dn_sign_in = torch.from_numpy(np.stack(dn_is_list, axis=0).view(np.int32)).to(self.dev)
        self.expert_meta = torch.from_numpy(meta).to(self.dev)
        # First n_miss global ids map to -1 (hot/remote miss), remaining Kl map to 0..Kl-1
        self.expert_map = torch.tensor([-1] * self.n_miss + list(range(self.Kl)), dtype=torch.int32, device=self.dev)
        self.empty_i32 = torch.empty((0,), dtype=torch.int32, device=self.dev)

        self.gu_sign_in_pm = _sign_words_to_pm(gu_sign_in_u32, self.D, self.dev)
        self.gu_os_pm = [_sign_words_to_pm(e["gu_os"], 2 * self.I, self.dev) for e in self._raw_experts]
        self.dn_os_pm = [_sign_words_to_pm(e["dn_os"], self.D, self.dev) for e in self._raw_experts]
        self.dn_is_pm = [_sign_words_to_pm(e["dn_is"], self.I, self.dev) for e in self._raw_experts]

    def tp_shard(self, rank: int, tp_size: int = 2) -> "SynFitq2MoELayer":
        """Slice a full layer along intermediate dimension I into exact TP rank shard."""
        assert self.I % tp_size == 0
        I_loc = self.I // tp_size
        assert I_loc % 32 == 0, "I_loc must be divisible by 32 for exact bit-word slicing"
        i0, i1 = rank * I_loc, (rank + 1) * I_loc
        t0, t1 = i0 // 16, i1 // 16
        nt_full = self.I // 16
        w0, w1 = i0 // 32, i1 // 32
        nw_full = self.I // 32

        gu_stream_parts, dn_stream_parts = [], []
        gu_srow_parts, dn_srow_parts = [], []
        gu_os_list, dn_os_list, dn_is_list = [], [], []
        raw_experts = []
        meta = np.zeros((self.Kl, 6), dtype=np.int64)
        gu_word_off = dn_word_off = gu_srow_off = dn_srow_off = 0

        for e, ex in enumerate(self._raw_experts):
            gc, dc = ex["gu_code"], ex["dn_code"]
            # gate_up input_major [D/16, 2*I/16, Wg]: concat gate slice and up slice along axis 1
            gu_w = np.ascontiguousarray(
                np.concatenate([ex["gu_w"][:, t0:t1, :], ex["gu_w"][:, nt_full + t0:nt_full + t1, :]], axis=1)
            )
            # down input_major [I/16, D/16, Wd]: contiguous slice along axis 0!
            dn_w = np.ascontiguousarray(ex["dn_w"][t0:t1, :, :])
            gu_sr = np.ascontiguousarray(np.concatenate([ex["gu_sr"][i0:i1], ex["gu_sr"][self.I + i0:self.I + i1]]))
            dn_sr = ex["dn_sr"].copy()
            gu_os = np.ascontiguousarray(np.concatenate([ex["gu_os"][w0:w1], ex["gu_os"][nw_full + w0:nw_full + w1]]))
            dn_os = ex["dn_os"].copy()
            dn_is = np.ascontiguousarray(ex["dn_is"][w0:w1])

            wt_gu = np.ascontiguousarray(
                np.concatenate([ex["wt_gu_cpu"][i0:i1, :], ex["wt_gu_cpu"][self.I + i0:self.I + i1, :]], axis=0)
            )
            wt_dn = np.ascontiguousarray(ex["wt_dn_cpu"][:, i0:i1])

            meta[e] = [CODE_IDS[gc], CODE_IDS[dc], gu_word_off, dn_word_off, gu_srow_off, dn_srow_off]
            gu_flat, dn_flat = gu_w.reshape(-1), dn_w.reshape(-1)
            gu_stream_parts.append(gu_flat)
            dn_stream_parts.append(dn_flat)
            gu_srow_parts.append(gu_sr)
            dn_srow_parts.append(dn_sr)
            gu_os_list.append(gu_os)
            dn_os_list.append(dn_os)
            dn_is_list.append(dn_is)
            gu_word_off += gu_flat.size
            dn_word_off += dn_flat.size
            gu_srow_off += 2 * I_loc
            dn_srow_off += self.D
            raw_experts.append({
                "gu_code": gc, "dn_code": dc,
                "gu_w": gu_w, "dn_w": dn_w,
                "gu_sr": gu_sr, "dn_sr": dn_sr,
                "gu_os": gu_os, "dn_os": dn_os, "dn_is": dn_is,
                "wt_gu_cpu": wt_gu, "wt_dn_cpu": wt_dn,
            })

        return SynFitq2MoELayer(
            self.dev, self.D, I_loc, self.gu_codes, self.dn_codes,
            n_miss=self.n_miss, shared_dn_sign_in=self.shared_dn_sign_in,
            _prebuilt={
                "raw_experts": raw_experts,
                "gu_sign_in_u32": self._gu_sign_in_u32.copy(),
                "gu_stream_parts": gu_stream_parts,
                "dn_stream_parts": dn_stream_parts,
                "gu_srow_parts": gu_srow_parts,
                "dn_srow_parts": dn_srow_parts,
                "gu_os_list": gu_os_list,
                "dn_os_list": dn_os_list,
                "dn_is_list": dn_is_list,
                "meta": meta,
            },
        )

    def run_fused(
        self,
        ops,
        x,
        topk_ids,
        topk_w,
        rot: tuple[int, int, int, int] = (128, 128, 128, 128),
        a8_block_size: int = 128,
        swiglu_limit: float = 10.0,
        out=None,
        ws=None,
    ):
        import torch

        gri, gro, dri, dro = rot
        M, T = topk_ids.shape
        if ws is None:
            ws_words = int(ops.fitq2_moe_workspace_size(max(M, 1), self.D, self.I, T, self.Kl, a8_block_size))
            ws = torch.empty((ws_words,), dtype=torch.int32, device=self.dev)
        if out is None:
            out = torch.full_like(x, 7.25)  # sentinel catches uninitialized / missed output rows
        ops.fitq2_moe_fused(
            x, topk_ids, topk_w,
            self.gu_streams, self.dn_streams,
            self.gu_srow, self.dn_srow,
            self.gu_out_signs if gro > 1 else self.empty_i32,
            self.dn_out_signs if dro > 1 else self.empty_i32,
            self.gu_sign_in if gri > 1 else self.empty_i32,
            self.dn_sign_in if dri > 1 else self.empty_i32,
            self.expert_meta, self.expert_map,
            gri, gro, dri, dro, a8_block_size, self.I, float(swiglu_limit), out, ws,
        )
        return out

    def reference_fp64(
        self,
        x,
        topk_ids,
        topk_w,
        rot: tuple[int, int, int, int] = (128, 128, 128, 128),
        a8_block_size: int = 128,
        swiglu_limit: float = 10.0,
    ):
        """Exact FP64 PyTorch reference for FITQ 2.0 MoE with block-128 A8 and clamped SwiGLU."""
        import torch

        gri, gro, dri, dro = rot
        xd = x.float().double()
        out = torch.zeros_like(xd)
        x_in = xd * self.gu_sign_in_pm if gri > 1 else xd
        x_rot = _torch_had_fp64(x_in, gri)
        xr = _torch_a8_block_fp64(x_rot, a8_block_size)

        emap = self.expert_map.cpu().numpy()
        ids_np = topk_ids.cpu().numpy()
        w_f64 = topk_w.float().double()

        for e in range(self.Kl):
            sel = np.argwhere(
                (ids_np >= 0) & (ids_np < len(emap)) & (emap[np.clip(ids_np, 0, len(emap) - 1)] == e)
            )
            if len(sel) == 0:
                continue
            rows = torch.from_numpy(sel[:, 0]).to(self.dev)
            cols = torch.from_numpy(sel[:, 1]).to(self.dev)
            wt_gu = torch.from_numpy(self._raw_experts[e]["wt_gu_cpu"]).to(self.dev).double()
            wt_dn = torch.from_numpy(self._raw_experts[e]["wt_dn_cpu"]).to(self.dev).double()

            h = _torch_had_fp64(xr[rows] @ wt_gu.T, gro)
            if gro > 1:
                h = h * self.gu_os_pm[e]
            gate, up = h[:, :self.I], h[:, self.I:]
            if swiglu_limit > 0.0:
                gate = gate.clamp(max=swiglu_limit)
                up = up.clamp(-swiglu_limit, swiglu_limit)
            act = gate * torch.sigmoid(gate) * up
            if dri > 1:
                act = act * self.dn_is_pm[e]
            ar = _torch_a8_block_fp64(_torch_had_fp64(act, dri), a8_block_size)
            y = _torch_had_fp64(ar @ wt_dn.T, dro)
            if dro > 1:
                y = y * self.dn_os_pm[e]
            out.index_add_(0, rows, y * w_f64[rows, cols][:, None])
            del wt_gu, wt_dn
        return out


def _make_moe_inputs(
    M: int, D: int, E_global: int, top_k: int, n_miss: int, dev, seed: int,
    non_unit_w: bool = False, include_all_miss_token: bool = True,
):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(M, D, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    ids = torch.stack([torch.randperm(E_global, generator=gen)[:top_k] for _ in range(M)]).to(torch.int32)
    if include_all_miss_token and M >= 3 and n_miss >= 1:
        # Force token 1 to select ONLY missed (-1) experts -> output row MUST be strictly 0.0!
        ids[1] = torch.arange(top_k, dtype=torch.int32) % n_miss
    ids = ids.to(dev)
    if non_unit_w:
        w = (torch.randn(M, top_k, generator=gen) * 0.75).to(torch.float32).to(dev)
    else:
        w = torch.softmax(torch.randn(M, top_k, generator=gen), dim=-1).to(torch.float32).to(dev)
    return x, ids, w


def run_gate3_moe_parity(ops, dev, verbose: bool = False) -> list[str]:
    """Gate 3: MoE exact parity (general vs FP64 ref, fast vs general, 3-code mix, TP=2, graphs)."""
    import torch

    fails: list[str] = []
    print("[Gate 3] MoE exact parity (fitq2_moe_fused: fast vs general vs FP64 reference)")

    def record(ok: bool, msg: str) -> None:
        if not ok:
            fails.append(msg)
            print(f"    FAIL: {msg}")

    def verify_case(
        layer: SynFitq2MoELayer,
        top_k: int,
        M: int,
        tag: str,
        rot: tuple[int, int, int, int] = (128, 128, 128, 128),
        a8_block_size: int = 128,
        swiglu_limit: float = 10.0,
        non_unit_w: bool = False,
        seed: int = 101,
        expect_fast: bool | None = True,
    ) -> None:
        x, ids, w = _make_moe_inputs(
            M, layer.D, layer.E_global, top_k, layer.n_miss, dev, seed=seed, non_unit_w=non_unit_w,
        )
        ws_words = int(ops.fitq2_moe_workspace_size(M, layer.D, layer.I, top_k, layer.Kl, a8_block_size))
        ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)
        ref = layer.reference_fp64(x, ids, w, rot=rot, a8_block_size=a8_block_size, swiglu_limit=swiglu_limit).cpu().numpy()

        rmax = REL_MAX_LARGE_M if M >= SMALL_M_CUTOFF else REL_MAX_SMALL_M
        cmin = COS_MIN_LARGE_M if M >= SMALL_M_CUTOFF else COS_MIN_SMALL_M

        out_fast_np = None
        out_gen_np = None
        try:
            # 1. Default path (must take fast path when expect_fast=True)
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
            out_fast = layer.run_fused(ops, x, ids, w, rot=rot, a8_block_size=a8_block_size, swiglu_limit=swiglu_limit, ws=ws)
            torch.cuda.synchronize()
            path_fast = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
            out_fast_np = out_fast.float().cpu().numpy()

            # 2. Forced general path (must report last_path == 2)
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
            out_gen = layer.run_fused(ops, x, ids, w, rot=rot, a8_block_size=a8_block_size, swiglu_limit=swiglu_limit, ws=ws)
            torch.cuda.synchronize()
            path_gen = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
            out_gen_np = out_gen.float().cpu().numpy()
        finally:
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)

        m_fast = metrics(out_fast_np, ref)
        m_gen = metrics(out_gen_np, ref)
        m_fg = metrics(out_fast_np, out_gen_np)

        if expect_fast is None:
            path_ok = path_fast in (PATH_FAST, PATH_GENERAL)
            want_desc = "1|2"
        else:
            want_fast = PATH_FAST if expect_fast else PATH_GENERAL
            path_ok = path_fast == want_fast
            want_desc = str(want_fast)

        miss_zero_fast = (float(np.abs(out_fast_np[1]).max()) == 0.0) if (M >= 3 and layer.n_miss >= 1) else True
        miss_zero_gen = (float(np.abs(out_gen_np[1]).max()) == 0.0) if (M >= 3 and layer.n_miss >= 1) else True

        ok_fast = (
            path_ok
            and bool(np.isfinite(out_fast_np).all())
            and miss_zero_fast
            and m_fast["rel_err"] < rmax
            and m_fast["cos"] >= cmin
        )
        ok_gen = (
            path_gen == PATH_GENERAL
            and bool(np.isfinite(out_gen_np).all())
            and miss_zero_gen
            and m_gen["rel_err"] < rmax
            and m_gen["cos"] >= cmin
        )
        ok_fg = m_fg["rel_err"] < FAST_VS_GEN_REL_MAX and m_fg["cos"] >= FAST_VS_GEN_COS_MIN

        if verbose or not (ok_fast and ok_gen and ok_fg):
            print(
                f"      {tag:36s} M={M:2d} | fast(p={path_fast}) rel={m_fast['rel_err']:.2e} max={m_fast['max_abs_err']:.2e} "
                f"| gen(p={path_gen}) rel={m_gen['rel_err']:.2e} | f-vs-g rel={m_fg['rel_err']:.2e} "
                f"| {'PASS' if (ok_fast and ok_gen and ok_fg) else 'FAIL'}"
            )
        record(ok_fast, f"{tag} M={M} fast: path={path_fast}(want {want_desc}) rel={m_fast['rel_err']:.3e} "
               f"cos={m_fast['cos']:.7f} max_abs={m_fast['max_abs_err']:.3e} miss_zero={miss_zero_fast}")
        record(ok_gen, f"{tag} M={M} general: path={path_gen}(want 2) rel={m_gen['rel_err']:.3e} "
               f"cos={m_gen['cos']:.7f} max_abs={m_gen['max_abs_err']:.3e} miss_zero={miss_zero_gen}")
        record(ok_fg, f"{tag} M={M} fast-vs-general: rel={m_fg['rel_err']:.3e} cos={m_fg['cos']:.7f} max_abs={m_fg['max_abs_err']:.3e}")

    # 3A. Uniform single-code layers on DeepSeek-V4.1 (D=5120, I=1152, top_k=6) and Hy4.1-Flash (D=1536, I=768, top_k=16)
    shape_specs = [
        ("DSV4.1", 5120, 1152, 6, 9, 3),
        ("Hy4.1F", 1536, 768, 16, 20, 4),
    ]
    for s_name, D, I, top_k, Kl, n_miss in shape_specs:
        print(f"    -- {s_name} (D={D}, I={I}, top_k={top_k}, Kl={Kl}+{n_miss} miss): uniform codes --")
        for c_idx, code in enumerate(UNIFORM_MOE_CODES):
            before = len(fails)
            layer = SynFitq2MoELayer(dev, D, I, [code] * Kl, [code] * Kl, n_miss=n_miss, seed=1000 + c_idx * 17 + D)
            for M in MOE_BATCH_SIZES:
                verify_case(layer, top_k, M, f"{s_name} uniform {code}", seed=2000 + M + c_idx)
            del layer
            torch.cuda.empty_cache()
            print(f"      {s_name} uniform {code:6s} M={list(MOE_BATCH_SIZES)} (fast + general): "
                  f"{'PASS' if len(fails) == before else 'FAIL'}")

    # 3B. Compact sweep of the remaining 8 codes (so ALL 15 codes are verified E2E through fitq2_moe_fused!)
    before = len(fails)
    for c_idx, code in enumerate(REMAINING_MOE_CODES):
        layer = SynFitq2MoELayer(dev, 512, 256, [code] * 6, [code] * 6, n_miss=2, seed=3000 + c_idx)
        for M in (1, 16):
            verify_case(layer, 4, M, f"compact uniform {code}", seed=3100 + M + c_idx, expect_fast=None)
        del layer
    torch.cuda.empty_cache()
    print(f"    -- Compact all-remaining 8 codes ({', '.join(REMAINING_MOE_CODES)}): "
          f"{'PASS' if len(fails) == before else 'FAIL'} --")

    # 3C. Heterogeneous 3-code per layer (--max-expert-codes 3) on BOTH DeepSeek-V4.1 and Hy4.1-Flash
    het_configs = [
        ("DSV4.1 het3 [fq1p5,fq2p5,fq4]", 5120, 1152, 6, 9, 3, ["fq1p5", "fq2p5", "fq4"], ["fq1p5", "fq2p5", "fq4"]),
        ("DSV4.1 het3 cross-gu/dn",       5120, 1152, 6, 9, 3, ["fq1p5", "fq2p5", "fq4"], ["fq2p5", "fq4", "fq1p5"]),
        ("Hy4.1F het3 [fq1p5,fq2p5,fq4]", 1536, 768, 16, 21, 3, ["fq1p5", "fq2p5", "fq4"], ["fq1p5", "fq2p5", "fq4"]),
        ("Hy4.1F het3 [fq4,fq4p5,fq5]",   1536, 768, 16, 21, 3, ["fq4", "fq4p5", "fq5"],   ["fq4", "fq4p5", "fq5"]),
    ]
    for h_idx, (tag, D, I, top_k, Kl, n_miss, g_pal, d_pal) in enumerate(het_configs):
        before = len(fails)
        gu_codes = [g_pal[e % len(g_pal)] for e in range(Kl)]
        dn_codes = [d_pal[e % len(d_pal)] for e in range(Kl)]
        layer = SynFitq2MoELayer(dev, D, I, gu_codes, dn_codes, n_miss=n_miss, seed=4000 + h_idx * 31)
        for M in MOE_BATCH_SIZES:
            verify_case(layer, top_k, M, tag, seed=4500 + h_idx * 100 + M)
        del layer
        torch.cuda.empty_cache()
        print(f"    -- {tag:34s} M={list(MOE_BATCH_SIZES)}: {'PASS' if len(fails) == before else 'FAIL'} --")

    # 3D. Exact TP=2 sharding invariance (full I=2304 vs sum of two I_loc=1152 shards)
    for tp_idx, (tp_tag, pal) in enumerate((
        ("TP2 uniform fq2p5", ["fq2p5"]),
        ("TP2 het3 [fq1p5,fq2p5,fq4]", ["fq1p5", "fq2p5", "fq4"]),
    )):
        before = len(fails)
        D, I_full, top_k, Kl, n_miss = 5120, 2304, 6, 9, 3
        codes = [pal[e % len(pal)] for e in range(Kl)]
        full_layer = SynFitq2MoELayer(dev, D, I_full, codes, codes, n_miss=n_miss, seed=5000 + tp_idx * 19)
        shard0 = full_layer.tp_shard(0, 2)
        shard1 = full_layer.tp_shard(1, 2)
        for M in (1, 6, 24):
            x, ids, w = _make_moe_inputs(M, D, full_layer.E_global, top_k, n_miss, dev, seed=5100 + tp_idx * 10 + M)
            ref_full = full_layer.reference_fp64(x, ids, w).cpu().numpy()
            ref_sum = (shard0.reference_fp64(x, ids, w) + shard1.reference_fp64(x, ids, w)).cpu().numpy()
            m_ref = metrics(ref_sum, ref_full)
            record(m_ref["rel_err"] < 1e-11, f"{tp_tag} M={M}: FP64 oracle TP2 invariance broken ({m_ref['rel_err']:.2e})")

            for force, pname in ((0, "fast"), (1, "general")):
                try:
                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, force)
                    out_full = full_layer.run_fused(ops, x, ids, w).float().cpu().numpy()
                    out_r0 = shard0.run_fused(ops, x, ids, w).float().cpu().numpy()
                    out_r1 = shard1.run_fused(ops, x, ids, w).float().cpu().numpy()
                    torch.cuda.synchronize()
                finally:
                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                out_sum = out_r0 + out_r1
                m_tp = metrics(out_sum, out_full)
                m_vs_ref = metrics(out_sum, ref_full)
                rmax = REL_MAX_LARGE_M if M >= SMALL_M_CUTOFF else REL_MAX_SMALL_M
                cmin = COS_MIN_LARGE_M if M >= SMALL_M_CUTOFF else COS_MIN_SMALL_M
                ok = (
                    m_tp["rel_err"] < TP2_REL_MAX
                    and m_tp["cos"] >= TP2_COS_MIN
                    and m_vs_ref["rel_err"] < rmax
                    and m_vs_ref["cos"] >= cmin
                )
                if verbose or not ok:
                    print(f"      {tp_tag} M={M:2d} {pname:7s}: sum-vs-full rel={m_tp['rel_err']:.2e} "
                          f"max_abs={m_tp['max_abs_err']:.2e} | sum-vs-ref rel={m_vs_ref['rel_err']:.2e}")
                record(ok, f"{tp_tag} M={M} {pname}: sum-vs-full rel={m_tp['rel_err']:.3e} cos={m_tp['cos']:.7f} "
                       f"sum-vs-ref rel={m_vs_ref['rel_err']:.3e}")
        del shard1, shard0, full_layer
        torch.cuda.empty_cache()
        print(f"    -- {tp_tag:34s} (I=2304 vs 2x I_loc=1152): {'PASS' if len(fails) == before else 'FAIL'} --")

    # 3E. expert_map all-miss batch + partial-miss slots + swiglu_limit clamping + rot=1 / shared dn_sign_in / bf16 topk_w
    before = len(fails)
    D, I, top_k, Kl, n_miss = 1536, 768, 8, 12, 4
    codes = [["fq1p5", "fq2p5", "fq4"][e % 3] for e in range(Kl)]

    # All-miss batch must strictly overwrite sentinel output with exact zeros
    layer_edge = SynFitq2MoELayer(dev, D, I, codes, codes, n_miss=n_miss, seed=6001)
    x_am = (torch.randn(4, D, generator=torch.Generator().manual_seed(6002)) * 0.5).to(torch.bfloat16).to(dev)
    ids_am = torch.randint(0, n_miss, (4, top_k), dtype=torch.int32, generator=torch.Generator().manual_seed(6003)).to(dev)
    w_am = torch.full((4, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)
    for force, pname in ((0, "fast"), (1, "general")):
        try:
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, force)
            out_am = layer_edge.run_fused(ops, x_am, ids_am, w_am)
            torch.cuda.synchronize()
        finally:
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
        record(float(out_am.abs().max().item()) == 0.0, f"all-miss batch ({pname}): non-zero output {out_am.abs().max().item()}")

    # swiglu_limit clamping: amplify weights so |gate|, |up| >> 1.0, then test limit=1.0 vs limit=0.0
    layer_lim = SynFitq2MoELayer(dev, 1024, 512, ["fq2p5"] * 8, ["fq2p5"] * 8, n_miss=2, seed=6100, scale_mult=4.0)
    x_l, ids_l, w_l = _make_moe_inputs(16, 1024, layer_lim.E_global, 4, 2, dev, seed=6101)
    ref_l1 = layer_lim.reference_fp64(x_l, ids_l, w_l, swiglu_limit=1.0).cpu().numpy()
    ref_l0 = layer_lim.reference_fp64(x_l, ids_l, w_l, swiglu_limit=0.0).cpu().numpy()
    delta_lim = metrics(ref_l1, ref_l0)["rel_err"]
    record(delta_lim > 0.2, f"swiglu_limit test sanity: limit=1.0 did not meaningfully clamp (delta={delta_lim:.3f})")
    for lim in (1.0, 10.0, 0.0):
        verify_case(layer_lim, 4, 16, f"swiglu_limit={lim}", swiglu_limit=lim, seed=6101, expect_fast=None)
    del layer_lim

    # Rotation edge cases (rot=1 empty signs), non-unit signed fp32 topk_w, and shared [I/32] dn_sign_in
    verify_case(layer_edge, top_k, 24, "rot=(1,1,1,1) empty signs", rot=(1, 1, 1, 1), seed=6200, expect_fast=None)
    verify_case(layer_edge, top_k, 24, "rot=(128,1,128,1) partial signs", rot=(128, 1, 128, 1), seed=6201, expect_fast=None)
    verify_case(layer_edge, top_k, 24, "signed non-unit fp32 topk_w", non_unit_w=True, seed=6202)
    del layer_edge

    layer_sdn = SynFitq2MoELayer(dev, 1024, 512, codes[:8], codes[:8], n_miss=2, seed=6300, shared_dn_sign_in=True)
    verify_case(layer_sdn, 4, 24, "shared [I/32] dn_sign_in", seed=6301, expect_fast=None)
    del layer_sdn
    torch.cuda.empty_cache()
    print(f"    -- Edge cases (all-miss, swiglu_limit, rot=1, non-unit w, shared dn_sign_in): "
          f"{'PASS' if len(fails) == before else 'FAIL'} --")

    # 3F. Determinism + CUDA Graph capture + replay (including mutated in-place inputs)
    before = len(fails)
    graph_cases = [
        ("DSV4.1 uniform fq3",          5120, 1152, 6,  9, 3, ["fq3"] * 9, ["fq3"] * 9),
        ("DSV4.1 het3 fq1p5/fq2p5/fq4", 5120, 1152, 6,  9, 3, [["fq1p5", "fq2p5", "fq4"][i % 3] for i in range(9)],
                                                               [["fq1p5", "fq2p5", "fq4"][i % 3] for i in range(9)]),
        ("Hy4.1F het3 fq4/fq4p5/fq5",   1536, 768, 16, 21, 3, [["fq4", "fq4p5", "fq5"][i % 3] for i in range(21)],
                                                               [["fq4", "fq4p5", "fq5"][i % 3] for i in range(21)]),
    ]
    for g_idx, (gtag, D, I, top_k, Kl, n_miss, gc, dc) in enumerate(graph_cases):
        layer = SynFitq2MoELayer(dev, D, I, gc, dc, n_miss=n_miss, seed=7000 + g_idx * 23)
        for M in (1, 24):
            x, ids, w = _make_moe_inputs(M, D, layer.E_global, top_k, n_miss, dev, seed=7100 + g_idx * 10 + M)
            x2, ids2, w2 = _make_moe_inputs(M, D, layer.E_global, top_k, n_miss, dev, seed=7200 + g_idx * 10 + M)
            ws_words = int(ops.fitq2_moe_workspace_size(M, D, I, top_k, Kl, 128))
            ws = torch.empty((ws_words,), dtype=torch.int32, device=dev)
            for force, pname in ((0, "fast"), (1, "general")):
                try:
                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, force)
                    o1 = layer.run_fused(ops, x, ids, w, ws=ws).clone()
                    o2 = layer.run_fused(ops, x, ids, w, ws=ws).clone()
                    torch.cuda.synchronize()
                    det_ok = bool(torch.equal(o1, o2)) and bool(torch.isfinite(o1).all())

                    x_buf = x.clone()
                    ids_buf = ids.clone()
                    w_buf = w.clone()
                    out_buf = torch.empty_like(x_buf)

                    # Warmup on side stream before CUDA graph capture (PyTorch best practice)
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        layer.run_fused(ops, x_buf, ids_buf, w_buf, out=out_buf, ws=ws)
                    torch.cuda.current_stream().wait_stream(s)

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        layer.run_fused(ops, x_buf, ids_buf, w_buf, out=out_buf, ws=ws)

                    out_buf.fill_(9.25)
                    graph.replay()
                    torch.cuda.synchronize()
                    replay1_ok = bool(torch.equal(out_buf, o1))

                    # Mutate inputs in-place and replay graph; must equal fresh eager run on (x2, ids2, w2)
                    x_buf.copy_(x2)
                    ids_buf.copy_(ids2)
                    w_buf.copy_(w2)
                    out_buf.fill_(-4.5)
                    graph.replay()
                    torch.cuda.synchronize()
                    o_mut_ref = layer.run_fused(ops, x2, ids2, w2, ws=ws).clone()
                    torch.cuda.synchronize()
                    replay2_ok = bool(torch.equal(out_buf, o_mut_ref))
                finally:
                    ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)

                record(det_ok and replay1_ok and replay2_ok,
                       f"CUDA Graph {gtag} M={M} {pname}: det={det_ok} replay1={replay1_ok} mutated_replay={replay2_ok}")
        del layer
        torch.cuda.empty_cache()
    print(f"    -- Determinism + CUDA Graph capture & mutated-input replay: {'PASS' if len(fails) == before else 'FAIL'} --")

    # 3G. Fast-kernel optimization sub-checks:
    #     - kKnobDecodeCtas = 3 parity vs kKnobDecodeCtas = 2 and FP64 reference
    #     - kKnobSplitMaxDn = 2 on DSV4.1 (I=1152 -> odd nb_K=9, M=1 -> uneven (5,4) split-K)
    #     - kKnobSplitMaxGu = 4 on M=1 with heterogeneous mix spanning both even & odd 2*centre parities
    #     - Prefill path (A > 384: M=80, top_k=6 -> A=480 on compact E_loc=16, D=512, I=256, TR=32 G=1..4)
    before = len(fails)
    saved_knobs = {
        k: int(ops.fitq2_moe_debug_knob(k, -1))
        for k in (KNOB_FORCE_GENERAL, KNOB_DECODE_CTAS, KNOB_SPLIT_MAX_GU, KNOB_SPLIT_MAX_DN)
    }
    try:
        # (a) kKnobDecodeCtas = 3 vs kKnobDecodeCtas = 2 and FP64 reference (DSV4.1 + Hy4.1)
        for tag, D, I, top_k, Kl, n_miss, pal in (
            ("DSV4.1 ctas=3 fq3",            5120, 1152, 6,  9, 3, ["fq3"]),
            ("DSV4.1 ctas=3 het3",           5120, 1152, 6,  9, 3, ["fq1p5", "fq2p5", "fq4"]),
            ("Hy4.1F ctas=3 fq4/fq4p5/fq5",  1536, 768, 16, 21, 3, ["fq4", "fq4p5", "fq5"]),
        ):
            codes = [pal[e % len(pal)] for e in range(Kl)]
            layer = SynFitq2MoELayer(dev, D, I, codes, codes, n_miss=n_miss, seed=8000 + D + len(pal))
            for M in (1, 6, 24):
                x, ids, w = _make_moe_inputs(M, D, layer.E_global, top_k, n_miss, dev, seed=8100 + D + M)
                ref = layer.reference_fp64(x, ids, w).cpu().numpy()
                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 2)
                out_c2 = layer.run_fused(ops, x, ids, w)
                p2 = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, 3)
                out_c3 = layer.run_fused(ops, x, ids, w)
                p3 = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                torch.cuda.synchronize()
                out_c2_np = out_c2.float().cpu().numpy()
                out_c3_np = out_c3.float().cpu().numpy()
                m_ref = metrics(out_c3_np, ref)
                m_23 = metrics(out_c3_np, out_c2_np)
                rmax = REL_MAX_LARGE_M if M >= SMALL_M_CUTOFF else REL_MAX_SMALL_M
                cmin = COS_MIN_LARGE_M if M >= SMALL_M_CUTOFF else COS_MIN_SMALL_M
                ok = (
                    p2 == PATH_FAST and p3 == PATH_FAST
                    and bool(np.isfinite(out_c3_np).all())
                    and m_ref["rel_err"] < rmax and m_ref["cos"] >= cmin
                    and m_23["rel_err"] < 1e-3 and m_23["cos"] >= 0.999995
                )
                if verbose or not ok:
                    print(f"      {tag:30s} M={M:2d} | c3-vs-ref rel={m_ref['rel_err']:.2e} "
                          f"| c3-vs-c2 rel={m_23['rel_err']:.2e} bit_eq={bool(torch.equal(out_c2, out_c3))} "
                          f"| {'PASS' if ok else 'FAIL'}")
                record(ok, f"{tag} M={M}: p2={p2} p3={p3} c3-vs-ref rel={m_ref['rel_err']:.3e} c3-vs-c2 rel={m_23['rel_err']:.3e}")
            del layer
            torch.cuda.empty_cache()

        # Restore decode_ctas before split-K checks
        ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, saved_knobs[KNOB_DECODE_CTAS])

        # (b) kKnobSplitMaxDn = 2 on DSV4.1 (I=1152 -> odd nb_K=9, M=1 -> uneven (5,4) split-K!)
        #     + (c) kKnobSplitMaxGu = 4 on M=1 with heterogeneous mix spanning BOTH even & odd 2*centre parities:
        #       even 2*centre: fq1p5(15.0), fq3(19.0), fq3p5(21.0), fq6(120.0)
        #       odd  2*centre: fq2(22.5), fq2p5(22.5), fq4(28.5), fq4p5(28.5), fq5(114.5), fq5p5(97.5)
        parity_mix_codes = ["fq1p5", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"]
        layer_split = SynFitq2MoELayer(
            dev, 5120, 1152, parity_mix_codes, list(reversed(parity_mix_codes)), n_miss=2, seed=8300,
        )
        # Deterministic M=1 routings covering ALL 10 mixed-parity local experts across 2 batches + M=6
        for split_label, sgu, sdn, ctas in (
            ("DSV4.1 split_dn=2 (odd nb_K=9)",      4, 2, 2),
            ("DSV4.1 split_gu=4 parity-mix",        4, 1, 2),
            ("DSV4.1 split_gu=4+dn=2+ctas=3 mix",   4, 2, 3),
        ):
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
            ops.fitq2_moe_debug_knob(KNOB_DECODE_CTAS, ctas)
            ops.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_GU, sgu)
            ops.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_DN, sdn)
            for case_idx, (M, fixed_ids) in enumerate((
                (1, [[2, 3, 4, 5, 6, 7]]),   # local experts 0..5: fq1p5,fq2,fq2p5,fq3,fq3p5,fq4 (even+odd c2)
                (1, [[6, 7, 8, 9, 10, 11]]), # local experts 4..9: fq3p5,fq4,fq4p5,fq5,fq5p5,fq6 (even+odd c2 + XOR)
                (6, None),
            )):
                x, ids, w = _make_moe_inputs(M, 5120, layer_split.E_global, 6, 2, dev, seed=8400 + case_idx * 17 + sdn * 3)
                if fixed_ids is not None:
                    ids = torch.tensor(fixed_ids, dtype=torch.int32, device=dev)
                ref = layer_split.reference_fp64(x, ids, w).cpu().numpy()

                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                out_fast = layer_split.run_fused(ops, x, ids, w)
                p_fast = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))

                # Compare against split=1 fast baseline and general path
                ops.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_GU, 1)
                ops.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_DN, 1)
                out_nosplit = layer_split.run_fused(ops, x, ids, w)

                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
                out_gen = layer_split.run_fused(ops, x, ids, w)
                p_gen = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                torch.cuda.synchronize()

                # Re-arm current combo for next loop iteration
                ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
                ops.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_GU, sgu)
                ops.fitq2_moe_debug_knob(KNOB_SPLIT_MAX_DN, sdn)

                f_np = out_fast.float().cpu().numpy()
                ns_np = out_nosplit.float().cpu().numpy()
                g_np = out_gen.float().cpu().numpy()
                m_ref = metrics(f_np, ref)
                m_ns = metrics(f_np, ns_np)
                m_fg = metrics(f_np, g_np)
                ok = (
                    p_fast == PATH_FAST and p_gen == PATH_GENERAL
                    and bool(np.isfinite(f_np).all())
                    and m_ref["rel_err"] < REL_MAX_SMALL_M and m_ref["cos"] >= COS_MIN_SMALL_M
                    and m_ns["rel_err"] < 2e-3 and m_ns["cos"] >= 0.99999
                    and m_fg["rel_err"] < FAST_VS_GEN_REL_MAX and m_fg["cos"] >= FAST_VS_GEN_COS_MIN
                )
                if verbose or not ok:
                    print(f"      {split_label:34s} M={M}#{case_idx} | ref={m_ref['rel_err']:.2e} "
                          f"| vs_s1={m_ns['rel_err']:.2e} | vs_gen={m_fg['rel_err']:.2e} | {'PASS' if ok else 'FAIL'}")
                record(ok, f"{split_label} M={M}#{case_idx}: p={p_fast}/{p_gen} ref={m_ref['rel_err']:.3e} "
                       f"vs_nosplit={m_ns['rel_err']:.3e} vs_gen={m_fg['rel_err']:.3e}")
        del layer_split
        torch.cuda.empty_cache()

        # Restore knobs before prefill check
        for k, v in saved_knobs.items():
            ops.fitq2_moe_debug_knob(k, v)

        # (d) Prefill path (A > 384: M=80, top_k=6 -> A=480 on compact E_loc=16, D=512, I=256 -> TR=32, G=1..4)
        for pf_idx, (pf_tag, pf_pal) in enumerate((
            ("Prefill A=480 uniform fq3", ["fq3"]),
            ("Prefill A=480 mixed parity", ["fq1p5", "fq2p5", "fq3", "fq4", "fq5", "fq6"]),
        )):
            Kl_pf, n_miss_pf, D_pf, I_pf, M_pf, T_pf = 16, 2, 512, 256, 80, 6
            pf_codes = [pf_pal[e % len(pf_pal)] for e in range(Kl_pf)]
            layer_pf = SynFitq2MoELayer(dev, D_pf, I_pf, pf_codes, pf_codes, n_miss=n_miss_pf, seed=8600 + pf_idx * 13)
            # Route M=80 tokens with top_k=6 (A=480 > 384) across 16 experts + 2 miss slots (~25-40 tokens/expert -> G=1..4!)
            x_pf, ids_pf, w_pf = _make_moe_inputs(M_pf, D_pf, layer_pf.E_global, T_pf, n_miss_pf, dev, seed=8700 + pf_idx)
            ref_pf = layer_pf.reference_fp64(x_pf, ids_pf, w_pf).cpu().numpy()
            ws_pf = torch.empty((int(ops.fitq2_moe_workspace_size(M_pf, D_pf, I_pf, T_pf, Kl_pf, 128)),),
                                dtype=torch.int32, device=dev)

            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
            out_pf_fast = layer_pf.run_fused(ops, x_pf, ids_pf, w_pf, ws=ws_pf).clone()
            p_pf_fast = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
            out_pf_fast2 = layer_pf.run_fused(ops, x_pf, ids_pf, w_pf, ws=ws_pf).clone()

            # Also verify CUDA Graph capture + replay on the TR=32 prefill path
            out_pf_g = torch.full_like(x_pf, 5.5)
            s_pf = torch.cuda.Stream()
            s_pf.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_pf):
                layer_pf.run_fused(ops, x_pf, ids_pf, w_pf, out=out_pf_g, ws=ws_pf)
            torch.cuda.current_stream().wait_stream(s_pf)
            g_pf = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_pf):
                layer_pf.run_fused(ops, x_pf, ids_pf, w_pf, out=out_pf_g, ws=ws_pf)
            out_pf_g.fill_(-2.5)
            g_pf.replay()

            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 1)
            out_pf_gen = layer_pf.run_fused(ops, x_pf, ids_pf, w_pf, ws=ws_pf).clone()
            p_pf_gen = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
            ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
            torch.cuda.synchronize()

            pf_f_np = out_pf_fast.float().cpu().numpy()
            pf_g_np = out_pf_gen.float().cpu().numpy()
            m_pf_ref = metrics(pf_f_np, ref_pf)
            m_pf_fg = metrics(pf_f_np, pf_g_np)
            det_pf = bool(torch.equal(out_pf_fast, out_pf_fast2))
            graph_pf = bool(torch.equal(out_pf_g, out_pf_fast))
            miss_zero_pf = float(np.abs(pf_f_np[1]).max()) == 0.0
            ok_pf = (
                p_pf_fast == PATH_FAST and p_pf_gen == PATH_GENERAL
                and det_pf and graph_pf and miss_zero_pf
                and bool(np.isfinite(pf_f_np).all())
                and m_pf_ref["rel_err"] < REL_MAX_LARGE_M and m_pf_ref["cos"] >= COS_MIN_LARGE_M
                and m_pf_fg["rel_err"] < FAST_VS_GEN_REL_MAX and m_pf_fg["cos"] >= FAST_VS_GEN_COS_MIN
            )
            if verbose or not ok_pf:
                print(f"      {pf_tag:30s} | p={p_pf_fast}/{p_pf_gen} ref={m_pf_ref['rel_err']:.2e} "
                      f"f-vs-g={m_pf_fg['rel_err']:.2e} det={det_pf} graph={graph_pf} | {'PASS' if ok_pf else 'FAIL'}")
            record(ok_pf, f"{pf_tag}: p={p_pf_fast}/{p_pf_gen} ref={m_pf_ref['rel_err']:.3e} "
                   f"cos={m_pf_ref['cos']:.7f} f-vs-g={m_pf_fg['rel_err']:.3e} det={det_pf} graph={graph_pf}")
            del layer_pf, ws_pf
            torch.cuda.empty_cache()
    finally:
        for k, v in saved_knobs.items():
            ops.fitq2_moe_debug_knob(k, v)
    print(f"    -- Fast-kernel optimization checks (ctas=3, split_dn=2 odd-nbK, split_gu=4 parity-mix, prefill A=480): "
          f"{'PASS' if len(fails) == before else 'FAIL'} --")

    # 3H. plain8 experts: known weights in the tiled [N/16][K/64][16][64] layout against the FP64 reference, on both
    #     paths. Random-byte parity tests cannot see a wrong stride; this can.
    before = len(fails)
    for p_idx, (tag, D, I, top_k, Kl, n_miss, g_pal, d_pal) in enumerate((
        ("DSV4.1 plain8 (odd nb_K=9)", 5120, 1152, 6, 9, 3, ["plain8"], ["plain8"]),
        ("Hy4.1F plain8+fq4 mix", 1536, 768, 16, 20, 4, ["plain8", "fq4"], ["fq4", "plain8", "plain8"]),
        ("Hy4.1F plain8 I=1536", 1536, 1536, 16, 20, 4, ["plain8"], ["plain8"]),
    )):
        layer = SynFitq2MoELayer(
            dev, D, I, [g_pal[e % len(g_pal)] for e in range(Kl)], [d_pal[e % len(d_pal)] for e in range(Kl)],
            n_miss=n_miss, seed=9000 + p_idx * 31,
        )
        for M in MOE_BATCH_SIZES:  # A = M * top_k up to 1024 on Hy4.1: decode (TR=8) and prefill (TR=32) tiles
            verify_case(layer, top_k, M, tag, seed=9100 + p_idx * 100 + M)
        del layer
        torch.cuda.empty_cache()
    # D % 64 and I % 64 != 0 (partial last tile) is only reachable on the general path.
    layer = SynFitq2MoELayer(dev, 208, 80, ["plain8"] * 6, ["plain8"] * 6, n_miss=2, seed=9400)
    verify_case(layer, 4, 16, "plain8 partial tile (D=208, I=80)", rot=(1, 1, 1, 1), a8_block_size=16, seed=9401,
                expect_fast=False)
    del layer
    print(f"    -- plain8 experts, tiled layout (fast + general vs FP64): {'PASS' if len(fails) == before else 'FAIL'} --")

    # 3I. kKnobHeavyFirst (widest tiles first) may only change the schedule: outputs must be bit-identical to expert
    #     order, eager and replayed from a CUDA graph. Ascending codes are the hard case: expert 0 is the lightest,
    #     so the tile that holds row 0 goes last while the down pass still has to start at tile 0.
    before = len(fails)
    saved_heavy = int(ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, -1))
    mix5 = ["fq4", "plain8", "fq4p5", "fq6", "fq5p5"]
    asc9 = ["fq0p5", "fq1", "fq2", "fq2p5", "fq3", "fq4", "fq5", "fq6", "plain8"]
    try:
        ops.fitq2_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
        for h_idx, (tag, D, I, top_k, n_miss, g_codes, d_codes) in enumerate((
            ("Hy4.1F heavy-first mix", 1536, 768, 16, 3,
             [mix5[e % 5] for e in range(21)], [mix5[(3 * e + 2) % 5] for e in range(21)]),
            ("DSV4.1 heavy-first ascending", 5120, 1152, 6, 3, asc9, asc9),
        )):
            layer = SynFitq2MoELayer(dev, D, I, g_codes, d_codes, n_miss=n_miss, seed=9500 + h_idx)
            for M in (1, 6, 24, 64):  # split-K, a single wave, work stealing, and TR=32 prefill tiles (Hy4.1F M=64)
                x, ids, w = _make_moe_inputs(M, D, layer.E_global, top_k, n_miss, dev, seed=9600 + 10 * M + h_idx)
                x2, ids2, w2 = _make_moe_inputs(M, D, layer.E_global, top_k, n_miss, dev, seed=9700 + 10 * M + h_idx)
                ws = torch.empty((int(ops.fitq2_moe_workspace_size(M, D, I, top_k, layer.Kl, 128)),),
                                 dtype=torch.int32, device=dev)
                ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 0)
                off1 = layer.run_fused(ops, x, ids, w, ws=ws).clone()
                off2 = layer.run_fused(ops, x2, ids2, w2, ws=ws).clone()

                ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 1)
                on1 = layer.run_fused(ops, x, ids, w, ws=ws).clone()
                path = int(ops.fitq2_moe_debug_knob(KNOB_LAST_PATH, 0))
                out_g = torch.full_like(x, 5.5)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):  # the graph keeps the order that is set at capture
                    layer.run_fused(ops, x, ids, w, out=out_g, ws=ws)
                ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, 0)

                g.replay()
                replay1 = out_g.clone()
                x.copy_(x2)
                ids.copy_(ids2)
                w.copy_(w2)
                out_g.fill_(-2.5)
                g.replay()
                torch.cuda.synchronize()

                eager_eq = bool(torch.equal(on1, off1))
                replay_eq = bool(torch.equal(replay1, off1))
                mutated_eq = bool(torch.equal(out_g, off2))
                ok = path == PATH_FAST and eager_eq and replay_eq and mutated_eq
                if verbose or not ok:
                    print(f"      {tag:30s} M={M:2d} | p={path} eager={eager_eq} replay={replay_eq} "
                          f"mutated_replay={mutated_eq} | {'PASS' if ok else 'FAIL'}")
                record(ok, f"{tag} M={M}: p={path} heavy-first vs expert order bit-equal: "
                           f"eager={eager_eq} replay={replay_eq} mutated_replay={mutated_eq}")
            del layer
            torch.cuda.empty_cache()
    finally:
        ops.fitq2_moe_debug_knob(KNOB_HEAVY_FIRST, saved_heavy)
    print(f"    -- Heaviest-first tile order bit-identical to expert order: {'PASS' if len(fails) == before else 'FAIL'} --")
    print(f"    Gate 3 summary: {'PASS' if not fails else f'FAIL ({len(fails)} issues)'}")
    return fails


# --------------------------------------------------------------------------- Pytest entry points
def _pytest_gpu_ops_and_dev():
    assert pytest is not None
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    so_path = os.environ.get("FITQ2_SO") or os.environ.get("VLLM_DSV41_FITQ2_EXT")
    if not so_path:
        pytest.skip("Set FITQ2_SO=/path/to/_fitq2_C.so to run GPU conformance tests under pytest")
    ops = load_fitq2_ops(so_path)
    return ops, torch.device("cuda", 0)


def test_gate0_cpu_spec_and_vectors_v2():
    fails = run_gate0_cpu_oracle(verbose=True)
    assert not fails, "\n".join(fails)


def test_gate1_gpu_15code_tile_decode():
    ops, dev = _pytest_gpu_ops_and_dev()
    fails = run_gate1_tile_decode(ops, dev, verbose=True)
    assert not fails, "\n".join(fails)


def test_gate2_gpu_256x512_linear_a8():
    ops, dev = _pytest_gpu_ops_and_dev()
    fails = run_gate2_linear_a8(ops, dev, verbose=True)
    assert not fails, "\n".join(fails)


def test_gate3_gpu_moe_exact_parity():
    ops, dev = _pytest_gpu_ops_and_dev()
    fails = run_gate3_moe_parity(ops, dev, verbose=True)
    assert not fails, "\n".join(fails)


# --------------------------------------------------------------------------- Standalone CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FITQ 2.0 Conformance Suite (Gates 0-3)")
    ap.add_argument("--so", type=Path, default=None, help="Path to built _fitq2_C.so (or set FITQ2_SO)")
    ap.add_argument("--cpu-only", action="store_true", help="Run Gate 0 CPU spec & vector verification only")
    ap.add_argument("--gates", default="0,1,2,3", help="Comma-separated gates to run (default: 0,1,2,3)")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-case metrics")
    ap.add_argument("--json", type=Path, default=None, help="Optional path to write JSON summary")
    args = ap.parse_args(argv)

    want_gates = {int(g.strip()) for g in args.gates.split(",") if g.strip()}
    all_fails: list[str] = []
    gate_results: dict[str, str] = {}

    if 0 in want_gates:
        f0 = run_gate0_cpu_oracle(verbose=args.verbose)
        gate_results["gate0_cpu_oracle"] = "PASS" if not f0 else f"FAIL ({len(f0)})"
        all_fails.extend(f0)

    if not args.cpu_only and (want_gates & {1, 2, 3}):
        import torch

        if not torch.cuda.is_available():
            print("ERROR: CUDA device not available (pass --cpu-only for Gate 0)", file=sys.stderr)
            return 2
        ops = load_fitq2_ops(args.so)
        dev = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(dev)
        print(f"GPU: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs), ext: {_LOADED_SO_PATH}")

        if 1 in want_gates:
            f1 = run_gate1_tile_decode(ops, dev, verbose=args.verbose)
            gate_results["gate1_tile_decode"] = "PASS" if not f1 else f"FAIL ({len(f1)})"
            all_fails.extend(f1)
        if 2 in want_gates:
            f2 = run_gate2_linear_a8(ops, dev, verbose=args.verbose)
            gate_results["gate2_linear_a8"] = "PASS" if not f2 else f"FAIL ({len(f2)})"
            all_fails.extend(f2)
        if 3 in want_gates:
            f3 = run_gate3_moe_parity(ops, dev, verbose=args.verbose)
            gate_results["gate3_moe_parity"] = "PASS" if not f3 else f"FAIL ({len(f3)})"
            all_fails.extend(f3)

    passed = len(all_fails) == 0
    print("\nFITQ2_CONFORMANCE_RESULT:", "PASS" if passed else f"FAIL ({len(all_fails)} failures)")
    for f in all_fails[:40]:
        print("  -", f)
    if len(all_fails) > 40:
        print(f"  ... ({len(all_fails) - 40} more failures)")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"pass": passed, "gates": gate_results, "failures": all_fails}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
