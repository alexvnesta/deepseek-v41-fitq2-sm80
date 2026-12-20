# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
#
# The kernel section below (CONFIGS, the inline-PTX E4M3 decode, `_wo_a_grouped_kernel`,
# `config_for`, `supports`, `grid_for`, `wo_a_grouped`) is adapted from
# Morrowmake/vllm-cmp170hx (https://github.com/Morrowmake/vllm-cmp170hx), tag
# dsv41-flash-recipe-1.0.2-plugin (e11b375), file
# vllm_sm80/models/deepseek_v41/ops/sm80_wo_a_grouped.py, lines 85-278:
#   SPDX-License-Identifier: Apache-2.0
#   SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#   Portions Copyright 2026 Morrowmake
# Changes from that file: the `vllm_sm80.capture` and `GroupedLinearMethod` wrappers and
# the `VllmJitKernel` warmup class are not ported; the kernel does not specialize on
# pointer alignment or strides; `wo_a_grouped` takes an optional output tensor.
#
# That file in turn carries this notice, which applies to the same portions:
#
# Portions adapted from GNmac-lab/deepseek-v41-flash-1017-cmp170hx
# (https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx) at bbaf367,
# patches/dsv41_wo_a.py (the E4M3 decode and the grouped tile loop):
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 GNmac-lab
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Grouped FP8 `wo_a` for DeepSeek-V4.1 attention on SM80 (`-sw4` item S1).

The shipped SM80 attention (`DeepseekV41AmpereAttention._o_proj`) projects the attention
output with `torch.bmm` on a BF16 copy of the MXFP8 `wo_a` weight that the emulation
kernel dequantizes at load: 4 groups x [1024, 4096] BF16 per layer and rank at TP=2,
32 MiB per layer, 1,376 MiB per GPU over the 43 layers, all of it read on every step.

With `VLLM_DSV41_WO_A_FP8_GEMM=1` the layer keeps the E4M3 codes and E8M0 scales as
loaded (16 MiB per layer) and

- steps of at most `VLLM_DSV41_WO_A_FP8_MAX_ROWS` rows run `wo_a_grouped`, one Triton
  W8A16 launch for all groups that decodes the weights in registers (half the bytes read);
- larger steps (prefill chunks) dequantize the layer into one shared BF16 scratch tensor
  (32 MiB per GPU, not per layer) and run the shipped `torch.bmm` on it. The scratch holds
  exactly the BF16 values the load-time dequantization produced, so those steps compute
  what `-sw3` computes, bit for bit.

Phase B, the default with the switch on, drops the per-layer BF16 copy: 688 MiB per GPU
are freed, 32 MiB go to the scratch. `VLLM_DSV41_WO_A_FP8_KEEP_BF16=1` is phase A: both
copies stay (688 MiB more than `-sw3`), larger steps use the BF16 copy directly; it
exists for A/B runs and is not a production setting.

Numerics of the FP8 kernel: weights are decoded exactly, products are accumulated in FP32
on the BF16 tensor cores and rounded once to BF16, as `bmm` does; only the order of the
FP32 sums differs. serve/test_wo_a_fp8_gpu.py compares both with an FP64 reference.

Every layer is checked at load: the BF16 weight this module derives from the codes and
scales it keeps must equal, bit for bit, the weight the shipped emulation kernel
dequantized. A layer that fails the check, or whose scales leave the range in which the
in-register decode is exact, stays on the shipped BF16 `bmm` (logged as an error).

Environment (read once at import):

  VLLM_DSV41_WO_A_FP8_GEMM=1          enable (default 0: the shipped BF16 `bmm`)
  VLLM_DSV41_WO_A_FP8_KEEP_BF16=0     1 = phase A (keep the BF16 copy as well)
  VLLM_DSV41_WO_A_FP8_MAX_ROWS=<n>    largest step on the FP8 kernel (default below)
  VLLM_DSV41_WO_A_FP8_DEQUANT=asm     scratch dequantization kernel: asm (in-register
                                      decode) or lut (two table reads per weight)
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch
import triton
import triton.language as tl

try:
    from vllm.logger import init_logger

    logger = init_logger("vllm.models.deepseek_v41.nvidia.dsv41_wo_a_fp8")
except Exception:  # noqa: BLE001  (standalone kernel tests)
    import logging

    logger = logging.getLogger("dsv41_wo_a_fp8")

ENABLED = os.environ.get("VLLM_DSV41_WO_A_FP8_GEMM", "0").strip() == "1"
KEEP_BF16 = os.environ.get("VLLM_DSV41_WO_A_FP8_KEEP_BF16", "0").strip() == "1"
# Largest step on the FP8 kernel. Above it the BF16 path runs (module docstring). The
# default is the measured crossover with "dequantize into the scratch, then bmm" on an A100
# (results/sweep-20261219/sw4-gpu-wo-a.json, CUDA graph replay, microseconds per call):
# 52 against 57 at 12 rows, 76 against 58 at 24 rows; the first kernel config ends at 16.
# The BF16 copy that phase B drops is faster than both at every size (25 at 6 rows).
DEFAULT_MAX_ROWS = 16
MAX_ROWS = int(os.environ.get("VLLM_DSV41_WO_A_FP8_MAX_ROWS", "").strip() or DEFAULT_MAX_ROWS)
DEQUANT = os.environ.get("VLLM_DSV41_WO_A_FP8_DEQUANT", "asm").strip().lower()
if DEQUANT not in ("asm", "lut"):
    raise ValueError(f"Invalid VLLM_DSV41_WO_A_FP8_DEQUANT={DEQUANT!r}; expected asm or lut.")
# E8M0 scale codes for which the in-register decode equals `dequant_mxfp8_to_bf16` for
# every E4M3 code: code 0 would decode to a zero scale instead of 2**-127, and outside
# this range a scaled weight can be subnormal or overflow in BF16.
MIN_SCALE_CODE = 10
MAX_SCALE_CODE = 246

# ---- kernel (adapted from Morrowmake/vllm-cmp170hx, see the header) -------------------

# (max rows, BM, MT, BN, BK, warps, stages), first match by row count: a row
# block is MT tiles of BM rows.
CONFIGS = (
    (16, 16, 1, 32, 256, 4, 3),
    (32, 16, 2, 32, 256, 4, 3),
    (48, 16, 3, 32, 128, 4, 3),
    (64, 16, 4, 32, 128, 4, 3),
    (256, 64, 1, 64, 64, 4, 3),
    (None, 128, 1, 128, 32, 8, 3),
)
# Every tile width divides R and every K step divides D for a supported shape.
_MAX_BN = max(c[3] for c in CONFIGS)
_MAX_BK = max(c[4] for c in CONFIGS)

# Four E4M3 bytes ($2) and their four E8M0 scale bytes ($3) to four scaled
# BF16 weights ($0: elements 0-1, $1: elements 2-3). Sign and the 7 exponent
# and mantissa bits move into BF16's top bits (exponent bias 7 instead of
# 127); each scale byte becomes the exponent field of a BF16 (``e << 7``).
# Then two exact multiplies with -0 as the addend (so subnormal codes and the
# sign of zero come out exact): by 2**120 (0x7B80) and by the scale.
_SCALED_E4M3_TO_BF16_ASM = tl.constexpr("""{
        .reg .b32 hi, lo, t, bias, nz, zero, s;
        mov.b32 bias, 0x7B807B80;
        mov.b32 nz, 0x80008000;
        mov.b32 zero, 0;
        and.b32 t, $2, 0x80008000;
        and.b32 hi, $2, 0x7F007F00;
        shr.b32 hi, hi, 4;
        or.b32 hi, hi, t;
        shl.b32 lo, $2, 8;
        and.b32 t, lo, 0x80008000;
        and.b32 lo, lo, 0x7F007F00;
        shr.b32 lo, lo, 4;
        or.b32 lo, lo, t;
        prmt.b32 $0, lo, hi, 0x5410;
        prmt.b32 $1, lo, hi, 0x7632;
        fma.rn.bf16x2 $0, $0, bias, nz;
        fma.rn.bf16x2 $1, $1, bias, nz;
        prmt.b32 s, $3, zero, 0x7170;
        shl.b32 s, s, 7;
        fma.rn.bf16x2 $0, $0, s, nz;
        prmt.b32 s, $3, zero, 0x7372;
        shl.b32 s, s, 7;
        fma.rn.bf16x2 $1, $1, s, nz;
        }""")


# Four scaled BF16 weights ($2: elements 0-1, $3: elements 2-3) and their
# four E4M3 code bytes ($4) to the same four weights: a copy, for the
# compiler only (see _scaled_e4m3_to_bf16).
_COPY_WITH_CODES_ASM = tl.constexpr("mov.b32 $0, $2; mov.b32 $1, $3;")


@triton.jit
def _scaled_e4m3_to_bf16(w_u8, e8m0, SHARED: tl.constexpr):
    """The scaled BF16 weights of a tile of codes. ``SHARED``: the tile feeds
    more than one ``tl.dot`` (row tiles). Triton 3.8 moves a pure decode into
    the MMA operand layout for some of those dots only and keeps a second
    decode, in the load layout, for the others. Not pure, the decode is never
    copied: it runs once, in the load layout, and every dot reads its result.
    The pure copy after it keeps the code bytes in the dot operand's backward
    slice, so the MMA operands keep the layout Triton gives 8-bit sources
    (kWidth 4) as with the pure decode: the same MMAs in the same K order."""
    if SHARED:
        w = tl.inline_asm_elementwise(
            asm=_SCALED_E4M3_TO_BF16_ASM,
            constraints="=r,=r,r,r",
            args=[w_u8, e8m0],
            dtype=tl.bfloat16,
            is_pure=False,
            pack=4,
        )
        return tl.inline_asm_elementwise(
            asm=_COPY_WITH_CODES_ASM,
            constraints="=r,=r,r,r,r",
            args=[w, w_u8],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=4,
        )
    return tl.inline_asm_elementwise(
        asm=_SCALED_E4M3_TO_BF16_ASM,
        constraints="=r,=r,r,r",
        args=[w_u8, e8m0],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _x_tile(x_rows, k, rows_ok):
    return tl.load(x_rows + k[None, :], mask=rows_ok[:, None], other=0.0)


@triton.jit
def _store_tile(o_ptr, offs_m, offs_n, acc, M, N: tl.constexpr):
    o = o_ptr + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    tl.store(o, acc.to(o_ptr.dtype.element_ty), mask=(offs_m < M)[:, None])


@triton.jit(
    do_not_specialize=["M", "stride_xm", "stride_xg"],
    do_not_specialize_on_alignment=["x_ptr", "w_ptr", "s_ptr", "o_ptr"],
)
def _wo_a_grouped_kernel(
    x_ptr, w_ptr, s_ptr, o_ptr, M, stride_xm, stride_xg,
    G: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, MT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, G, D] bf16 (unit stride on D); w: [G * R, D] e4m3 bytes;
    # s: [G * R, D / 32] e8m0 bytes; o: [M, G * R] contiguous.
    NB: tl.constexpr = G * R // BN
    pid = tl.program_id(0)
    pid_m = pid // NB
    pid_n = pid % NB
    g = pid_n // (R // BN)
    m0 = pid_m * BM * MT + tl.arange(0, BM)  # rows of tile 0; tile i: m0 + i * BM
    offs_n = pid_n * BN + tl.arange(0, BN)  # rows of w, columns of o
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, BK // 32)
    x_rows = x_ptr + m0.to(tl.int64)[:, None] * stride_xm + g * stride_xg
    x_tile = BM * stride_xm
    w_cols = w_ptr + offs_n[None, :] * D
    s_cols = s_ptr + offs_n[None, :] * (D // 32)
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    acc3 = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        wu = tl.load(w_cols + (k0 + offs_k)[:, None])  # [BK, BN]
        e = tl.load(s_cols + (k0 // 32 + offs_kb)[:, None])  # [BK / 32, BN]
        e = tl.reshape(tl.broadcast_to(e[:, None, :], (BK // 32, 32, BN)), (BK, BN))
        w = _scaled_e4m3_to_bf16(wu, e, MT > 1)
        k = k0 + offs_k
        acc0 = tl.dot(_x_tile(x_rows, k, m0 < M), w, acc0)
        if MT > 1:
            acc1 = tl.dot(_x_tile(x_rows + x_tile, k, m0 + BM < M), w, acc1)
        if MT > 2:
            acc2 = tl.dot(_x_tile(x_rows + 2 * x_tile, k, m0 + 2 * BM < M), w, acc2)
        if MT > 3:
            acc3 = tl.dot(_x_tile(x_rows + 3 * x_tile, k, m0 + 3 * BM < M), w, acc3)
    _store_tile(o_ptr, m0, offs_n, acc0, M, G * R)
    if MT > 1:
        _store_tile(o_ptr, m0 + BM, offs_n, acc1, M, G * R)
    if MT > 2:
        _store_tile(o_ptr, m0 + 2 * BM, offs_n, acc2, M, G * R)
    if MT > 3:
        _store_tile(o_ptr, m0 + 3 * BM, offs_n, acc3, M, G * R)


def config_for(rows: int) -> tuple[int, int, int, int, int, int]:
    """(BM, MT, BN, BK, warps, stages) of a call of ``rows`` rows."""
    for max_rows, *cfg in CONFIGS:
        if max_rows is None or rows <= max_rows:
            return tuple(cfg)  # type: ignore[return-value]
    raise AssertionError("the last config takes every row count")


# The smallest row count of each CONFIGS entry: the kernel does not specialise
# on M, so its config is all a call's row count puts into the cache key.
WARMUP_ROWS = (1, *(c[0] + 1 for c in CONFIGS if c[0] is not None))


def supports(groups: int, rows_per_group: int, inputs: int) -> str | None:
    """Why the kernel cannot take this ``wo_a`` shape, or None."""
    if groups < 1 or rows_per_group % _MAX_BN:
        return f"{rows_per_group} outputs per group are not a multiple of {_MAX_BN}"
    if inputs % _MAX_BK:
        return f"{inputs} inputs per group are not a multiple of {_MAX_BK}"
    return None


def grid_for(rows: int, outputs: int) -> tuple[int]:
    bm, mt, bn = config_for(rows)[:3]
    return (triton.cdiv(rows, bm * mt) * (outputs // bn),)


def wo_a_grouped(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``x`` [T, G, D] BF16 -> [T, G * R] (``weight`` [G * R, D] E4M3 bytes,
    ``scale`` [G * R, D / 32] E8M0 bytes, both contiguous). ``out``, if given, is a
    contiguous [T, G * R] tensor of ``x``'s dtype; only its T rows are written."""
    rows, groups, inputs = x.shape
    outputs = weight.shape[0]
    if x.stride(2) != 1:
        raise ValueError("wo_a_grouped reads unit-stride input rows")
    if out is None:
        out = torch.empty(rows, outputs, dtype=x.dtype, device=x.device)
    elif tuple(out.shape) != (rows, outputs) or not out.is_contiguous() or out.dtype != x.dtype:
        raise ValueError("wo_a_grouped writes a contiguous [T, G * R] tensor of x's dtype")
    if rows == 0:
        return out
    bm, mt, bn, bk, warps, stages = config_for(rows)
    _wo_a_grouped_kernel[grid_for(rows, outputs)](
        x, weight, scale, out, rows, x.stride(0), x.stride(1),
        G=groups, R=outputs // groups, D=inputs, BM=bm, MT=mt, BN=bn, BK=bk,
        num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return out


# ---- BF16 scratch for large steps (ours) ----------------------------------------------


@triton.jit(do_not_specialize_on_alignment=["w_ptr", "s_ptr", "o_ptr"])
def _dequant_asm_kernel(w_ptr, s_ptr, o_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    # Row `pid` of the weight through the GEMM kernel's own decode.
    row = tl.program_id(0).to(tl.int64)
    for k0 in range(0, K, BLOCK):
        k = k0 + tl.arange(0, BLOCK)
        code = tl.load(w_ptr + row * K + k)
        e = tl.load(s_ptr + row * (K // 32) + k // 32)
        tl.store(o_ptr + row * K + k, _scaled_e4m3_to_bf16(code, e, False))


@triton.jit(do_not_specialize_on_alignment=["w_ptr", "s_ptr", "o_ptr", "wlut_ptr", "slut_ptr"])
def _dequant_lut_kernel(w_ptr, s_ptr, o_ptr, wlut_ptr, slut_ptr,
                        K: tl.constexpr, BLOCK: tl.constexpr):
    # Row `pid` of the weight: o[k] = bf16(f32(e4m3 code) * exp2(e8m0 - 127)), the
    # arithmetic of `dequant_mxfp8_to_bf16`, with both conversions read from tables that
    # torch itself filled.
    row = tl.program_id(0).to(tl.int64)
    for k0 in range(0, K, BLOCK):
        k = k0 + tl.arange(0, BLOCK)
        code = tl.load(w_ptr + row * K + k).to(tl.int32)
        e = tl.load(s_ptr + row * (K // 32) + k // 32).to(tl.int32)
        value = tl.load(wlut_ptr + code) * tl.load(slut_ptr + e)
        tl.store(o_ptr + row * K + k, value.to(tl.bfloat16))


_scratch: dict[tuple, torch.Tensor] = {}
_luts: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_warmed: set[tuple] = set()
_announced = False
_stats = {"adopted": 0, "refused": 0}


def _lookup_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    luts = _luts.get(device)
    if luts is None:
        codes = torch.arange(256, dtype=torch.int16).to(torch.uint8)
        wlut = codes.view(torch.float8_e4m3fn).to(torch.float32)
        slut = torch.exp2(torch.arange(256, dtype=torch.float32) - 127.0)
        luts = (wlut.to(device).contiguous(), slut.to(device).contiguous())
        _luts[device] = luts
    return luts


def dequant_to(codes: torch.Tensor, scales: torch.Tensor, out: torch.Tensor,
               mode: str | None = None) -> torch.Tensor:
    """BF16 `out` [N, K] = the weight `dequant_mxfp8_to_bf16(codes, scales)` returns
    (`codes` [N, K] and `scales` [N, K / 32] as contiguous uint8)."""
    n, k = codes.shape
    block = 1024 if k % 1024 == 0 else 32
    if (mode or DEQUANT) == "asm":
        _dequant_asm_kernel[(n,)](codes, scales, out, K=k, BLOCK=block, num_warps=4)
    else:
        wlut, slut = _lookup_tables(codes.device)
        _dequant_lut_kernel[(n,)](codes, scales, out, wlut, slut, K=k, BLOCK=block, num_warps=4)
    return out


def scratch_for(codes: torch.Tensor) -> torch.Tensor:
    key = (codes.device, tuple(codes.shape))
    buf = _scratch.get(key)
    if buf is None:
        buf = torch.empty(codes.shape, dtype=torch.bfloat16, device=codes.device)
        _scratch[key] = buf
    return buf


# ---- layer glue (ours) ----------------------------------------------------------------


def _refusal(fp8: torch.Tensor, scales: torch.Tensor, groups: int) -> str | None:
    """Why this `wo_a` cannot run on the FP8 kernel, or None."""
    if fp8.element_size() != 1 or scales.element_size() != 1:
        return f"weight {fp8.dtype} / scale {scales.dtype} are not one byte per element"
    if fp8.ndim != 2 or scales.ndim != 2:
        return f"weight {list(fp8.shape)} with scales {list(scales.shape)}"
    n, k = fp8.shape
    if not groups or n % groups or k % 32 or tuple(scales.shape) != (n, k // 32):
        return f"weight {list(fp8.shape)} with scales {list(scales.shape)} and {groups} groups"
    if not fp8.is_contiguous() or not scales.is_contiguous():
        return "weight or scales are not contiguous"
    reason = supports(groups, n // groups, k)
    if reason is not None:
        return reason
    codes = scales.view(torch.uint8)
    low, high = int(codes.min()), int(codes.max())
    if low < MIN_SCALE_CODE or high > MAX_SCALE_CODE:
        return (f"scale codes {low}..{high} leave {MIN_SCALE_CODE}..{MAX_SCALE_CODE}, "
                "where the in-register decode is exact")
    if bool(((fp8.view(torch.uint8) & 0x7F) == 0x7F).any()):
        return "the weight holds NaN codes"
    if fp8.device.type != "cuda":
        return f"weights are on {fp8.device}"
    return None


def process_weights(layer: torch.nn.Module, groups: int | None,
                    shipped: Callable[[], None]) -> None:
    """`process_weights_after_loading` of the grouped `wo_a` (`BF16Mxfp8LinearMethod`):
    runs `shipped` (the method as shipped, which leaves the BF16 weight of the emulation
    kernel on the layer), then keeps the FP8 codes that were loaded, checks them against
    that BF16 weight and, in phase B, puts them back as the layer's weight."""
    global _announced
    fp8 = layer.weight.data
    was_fp8 = fp8.element_size() == 1
    shipped()
    held = getattr(layer, "dsv41_wo_a_codes", None)
    if not was_fp8:
        if held is not None:
            # A reload wrote into the BF16 copy (phase A); the codes here are stale.
            raise RuntimeError(
                "VLLM_DSV41_WO_A_FP8_KEEP_BF16=1 does not support reloading weights"
            )
        return
    bf16, scales = layer.weight.data, layer.weight_scale.data
    reason = None
    if bf16.dtype != torch.bfloat16 or bf16.shape != fp8.shape:
        reason = f"the shipped method left a {bf16.dtype} weight {list(bf16.shape)}"
    else:
        reason = _refusal(fp8, scales, groups or 0)
    if reason is None:
        codes, scale_u8 = fp8.view(torch.uint8), scales.view(torch.uint8)
        # The proof that codes + scales are this layer's weight and that the scratch
        # dequantization reproduces the shipped BF16 weight: bit equality, every layer.
        mine = dequant_to(codes, scale_u8, scratch_for(codes))
        if not torch.equal(mine.view(torch.int16), bf16.view(torch.int16)):
            differing = int((mine.view(torch.int16) != bf16.view(torch.int16)).sum())
            reason = (f"the dequantized codes differ from the shipped BF16 weight in "
                      f"{differing} of {bf16.numel()} elements")
    if reason is not None:
        _stats["refused"] += 1
        if held is not None:
            raise RuntimeError(f"reloaded wo_a no longer fits the FP8 kernel: {reason}")
        logger.error("VLLM_DSV41_WO_A_FP8_GEMM: wo_a stays on the BF16 bmm (%s)", reason)
        return
    if held is not None:
        # A weight reload: captured CUDA graphs read the first tensors by address.
        if held.data_ptr() != codes.data_ptr():
            held.copy_(codes)
        if layer.dsv41_wo_a_scales.data_ptr() != scale_u8.data_ptr():
            layer.dsv41_wo_a_scales.copy_(scale_u8)
        codes = held
    else:
        # Plain attributes, not parameters or buffers: nothing else enumerates them.
        layer.dsv41_wo_a_codes = codes
        layer.dsv41_wo_a_scales = scale_u8
    if not KEEP_BF16:
        # Phase B: the weight parameter is the FP8 codes again (the object and its loader
        # attributes are kept); the BF16 copy has no other owner and is freed here.
        layer.weight.data = codes.view(fp8.dtype)
    del bf16, mine
    warmup(layer.dsv41_wo_a_codes, layer.dsv41_wo_a_scales, groups)
    _stats["adopted"] += 1
    if not _announced:
        _announced = True
        n, k = codes.shape
        logger.info(
            "DeepSeek-V4.1 SM80: grouped FP8 wo_a on one Triton GEMM up to %d rows "
            "(VLLM_DSV41_WO_A_FP8_GEMM=1, %s), %d groups x [%d, %d]; every layer's codes "
            "are checked bit for bit against the shipped BF16 weight at load",
            MAX_ROWS,
            "phase A: BF16 copy kept" if KEEP_BF16
            else f"phase B: no BF16 copy, larger steps dequantize ({DEQUANT}) into one "
                 "shared scratch",
            groups, n // groups, k,
        )


def warmup(codes: torch.Tensor, scales: torch.Tensor, groups: int) -> None:
    """Compile every kernel variant a served step can ask for, once per shape, at weight
    load (before any CUDA graph capture): the row counts of `WARMUP_ROWS` that the row
    limit admits. (The dequantization kernel ran in the load check.)"""
    key = (codes.device, tuple(codes.shape), groups)
    if key in _warmed:
        return
    _warmed.add(key)
    k = codes.shape[1]
    for rows in WARMUP_ROWS:
        if rows > MAX_ROWS:
            continue
        x = torch.zeros(rows, groups, k, dtype=torch.bfloat16, device=codes.device)
        wo_a_grouped(x, codes, scales)
    torch.cuda.synchronize(codes.device)


def adopted(layer: torch.nn.Module) -> bool:
    return getattr(layer, "dsv41_wo_a_codes", None) is not None


def project(layer: torch.nn.Module, attn_out: torch.Tensor, groups: int,
            o_lora_rank: int) -> torch.Tensor:
    """`wo_a` of `DeepseekV41AmpereAttention._o_proj` for an adopted layer:
    `attn_out` [T, groups * D] BF16 -> [T, groups * o_lora_rank]."""
    codes, scales = layer.dsv41_wo_a_codes, layer.dsv41_wo_a_scales
    num_tokens = attn_out.shape[0]
    grouped = attn_out.view(num_tokens, groups, -1)
    if 0 < num_tokens <= MAX_ROWS and attn_out.dtype == torch.bfloat16:
        return wo_a_grouped(grouped, codes, scales)
    weight = layer.weight
    if weight.dtype != torch.bfloat16:          # phase B: the BF16 weight on the fly
        weight = dequant_to(codes, scales, scratch_for(codes))
    # The shipped projection.
    o = grouped.transpose(0, 1)
    z = torch.bmm(o, weight.view(groups, o_lora_rank, -1).transpose(1, 2))
    return z.transpose(0, 1).reshape(num_tokens, -1)
