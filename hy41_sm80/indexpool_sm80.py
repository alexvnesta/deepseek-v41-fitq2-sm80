# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 Orchestrated Biosciences (SM80 integer FP8 E4M3FN adaptation)
"""SM80-compatible fused Triton IndexPool kernels for Hy4.1-Flash.

Ports vLLM v0.36.0's ``quantize_query`` and ``pool_quantize_write`` Triton
kernels to Ampere (SM80) by replacing the four ``.to(tl.float8e4nv)`` casts
(which Triton rejects below SM89) with a pure integer round-to-nearest-even
E4M3FN encoder matching ``csrc/fp8_index.cu:21-25``, preserving:
  - BF16 rounding of FWHT outputs prior to ``amax`` (``fp8_index.cu:106``)
  - exact integer power-of-two scale calculation
  - null-page-0 guard (``live = live & (block != 0)``) before cache stores

``trim_groups_sm80`` additionally fuses the eager trim that follows ``decode_topk``
in ``PickGroupsWriting``.
"""
from __future__ import annotations

from typing import Any

import torch

from vllm.triton_utils import tl, tldevice, triton

INDEX_DIM = 128
_ROPE_DIM = 64
_HALF = 32


@triton.jit
def _butterfly(x, BM: tl.constexpr, S: tl.constexpr):
    y = tl.permute(tl.reshape(x, (BM, 16 // S, 2, S)), (0, 1, 3, 2))
    left, right = tl.split(y)
    y = tl.permute(tl.join(left + right, left - right), (0, 1, 3, 2))
    return tl.reshape(y, (BM, 32))


@triton.jit
def _fwht32(x, BM: tl.constexpr):
    """Hadamard butterflies with strides 1..16 inside each 32-wide row."""
    x = _butterfly(x, BM, 1)
    x = _butterfly(x, BM, 2)
    x = _butterfly(x, BM, 4)
    x = _butterfly(x, BM, 8)
    return _butterfly(x, BM, 16)


@triton.jit
def _to_e4m3(y):
    """Encode FP32 tensor (clamped to [-448, 448]) to uint8 E4M3FN (RNE).

    Matches ``csrc/fp8_index.cu:21-25`` for all in-range finite values without
    requiring SM89+ hardware FP8 conversion instructions.
    """
    bits = y.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    small = (tl.abs(y) * 512.0 + 8388608.0).to(tl.int32, bitcast=True) - 0x4B000000
    normal = ((mag + 0x7FFFF + ((mag >> 20) & 1)) >> 20) - 960
    return (((bits >> 24) & 0x80) | tl.where(mag < 0x3C800000, small, normal)).to(tl.uint8)


@triton.jit
def _rope_frequency(
    Pos,
    Inv,
    token,
    live,
    POS_PLANE,
    POS_STRIDE,
    THREE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    j = tl.arange(0, 32)
    inv = tl.load(Inv + j)
    t = tl.load(Pos + token * POS_STRIDE, live, 0).to(tl.float32)
    frequency = t[:, None] * inv[None, :]
    if THREE:
        h = tl.load(Pos + POS_PLANE + token * POS_STRIDE, live, 0).to(tl.float32)
        w = tl.load(Pos + 2 * POS_PLANE + token * POS_STRIDE, live, 0).to(tl.float32)
        if INTERLEAVED:
            is_h = (j % 3 == 1) & (j < S1 * 3)
            is_w = (j % 3 == 2) & (j < S2 * 3)
        else:
            is_h = (j >= S0) & (j < S0 + S1)
            is_w = j >= S0 + S1
        frequency = tl.where(is_h[None, :], h[:, None] * inv[None, :], frequency)
        frequency = tl.where(is_w[None, :], w[:, None] * inv[None, :], frequency)
    return frequency


@triton.jit
def _rotate_fwht_quantize_sm80(a0, a1, even, odd, frequency, BM: tl.constexpr):
    """RoPE the last 64 lanes, FWHT, BF16-round, and power-of-two E4M3FN quantize."""
    cos = tldevice.cos(frequency)
    sin = tldevice.sin(frequency)
    r0 = (even * cos + -odd * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (odd * cos + even * sin).to(tl.bfloat16).to(tl.float32)
    a0 = _fwht32(a0, BM)
    a1 = _fwht32(a1, BM)
    r0 = _fwht32(r0, BM)
    r1 = _fwht32(r1, BM)
    c0, c1 = a0 + a1, a0 - a1
    d0, d1 = r0 + r1, r0 - r1
    norm: tl.constexpr = 0.08838834764831845
    # Match fp8_index.cu:106: round FWHT output to BF16 before amax & scaling
    y0 = ((c0 + d0) * norm).to(tl.bfloat16).to(tl.float32)
    y1 = ((c1 + d1) * norm).to(tl.bfloat16).to(tl.float32)
    y2 = ((c0 - d0) * norm).to(tl.bfloat16).to(tl.float32)
    y3 = ((c1 - d1) * norm).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(y0), 1), tl.max(tl.abs(y1), 1)),
        tl.maximum(tl.max(tl.abs(y2), 1), tl.max(tl.abs(y3), 1)),
    )
    ratio = tldevice.div_rn(tl.maximum(amax, 1e-4), 448.0)
    scale_bits = (ratio.to(tl.int32, bitcast=True) + 0x7FFFFF) & 0x7F800000
    scale = scale_bits.to(tl.float32, bitcast=True)
    inverse = (1.0 / scale)[:, None]
    q0 = _to_e4m3(tl.clamp(y0 * inverse, -448.0, 448.0))
    q1 = _to_e4m3(tl.clamp(y1 * inverse, -448.0, 448.0))
    q2 = _to_e4m3(tl.clamp(y2 * inverse, -448.0, 448.0))
    q3 = _to_e4m3(tl.clamp(y3 * inverse, -448.0, 448.0))
    return q0, q1, q2, q3, scale


@triton.jit
def _store_quant_u8(Out, row_offset, q0, q1, q2, q3, mask):
    col = tl.arange(0, 32)[None, :]
    base = Out + row_offset[:, None] + col
    mask = mask[:, None]
    tl.store(base, q0, mask)
    tl.store(base + 32, q1, mask)
    tl.store(base + 64, q2, mask)
    tl.store(base + 96, q3, mask)


@triton.jit
def _encoded_scale(scale, MX: tl.constexpr):
    bits = scale.to(tl.int32, bitcast=True)
    if MX:
        bits = (bits >> 23) * 0x01010101
    return bits


@triton.jit
def _quantize_query_sm80_kernel(
    Query,
    HeadWeights,
    Pos,
    Inv,
    Quant,
    Weights,
    tokens,
    QUERY_TOKEN,
    HEAD_WEIGHT_TOKEN,
    POS_PLANE,
    POS_STRIDE,
    HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    THREE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BM: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    token = row // PADDED_HEADS
    head = row % PADDED_HEADS
    in_bounds = token < tokens
    live = in_bounds & (head < HEADS)
    token = tl.where(in_bounds, token, 0).to(tl.int64)
    source = Query + token[:, None] * QUERY_TOKEN + head[:, None] * 128
    col = tl.arange(0, 32)[None, :]
    mask = live[:, None]
    a0 = tl.load(source + col, mask, 0).to(tl.float32)
    a1 = tl.load(source + 32 + col, mask, 0).to(tl.float32)
    even = tl.load(source + 64 + 2 * col, mask, 0).to(tl.float32)
    odd = tl.load(source + 65 + 2 * col, mask, 0).to(tl.float32)
    frequency = _rope_frequency(
        Pos, Inv, token, live, POS_PLANE, POS_STRIDE, THREE, INTERLEAVED, S0, S1, S2
    )
    q0, q1, q2, q3, scale = _rotate_fwht_quantize_sm80(a0, a1, even, odd, frequency, BM)
    _store_quant_u8(Quant, row.to(tl.int64) * 128, q0, q1, q2, q3, in_bounds)
    weight = tl.load(HeadWeights + token * HEAD_WEIGHT_TOKEN + head, live, 0)
    weight = weight.to(tl.float32) * WEIGHT_SCALE * scale
    tl.store(Weights + row, tl.where(live, weight, 0.0), in_bounds)


@triton.jit
def _pool_lanes(value_row, Ape, lanes, mask, R: tl.constexpr, BM: tl.constexpr):
    gate_row = value_row + 128
    peak = tl.full((BM, 32), float("-inf"), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0).to(tl.float32)
        peak = tl.maximum(peak, logit + tl.load(Ape + r * 128 + lanes).to(tl.float32))
    total = tl.zeros((BM, 32), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0).to(tl.float32)
        total += tldevice.exp(logit + tl.load(Ape + r * 128 + lanes).to(tl.float32) - peak)
    pooled = tl.zeros((BM, 32), tl.float32)
    for r in tl.static_range(R):
        logit = tl.load(gate_row + r * 256 + lanes, mask, 0).to(tl.float32)
        weight = tldevice.exp(logit + tl.load(Ape + r * 128 + lanes).to(tl.float32) - peak) / total
        pooled += tl.load(value_row + r * 256 + lanes, mask, 0).to(tl.float32) * weight
    return pooled


@triton.jit
def _pool_quantize_write_sm80_kernel(
    Projection,
    Ape,
    NormWeight,
    Pos,
    Inv,
    Cache,
    CacheWords,
    Table,
    Owners,
    Groups,
    Active,
    slots,
    POS_PLANE,
    POS_STRIDE,
    CACHE_BLOCK,
    TABLE_ROW,
    TABLE_COLS,
    R: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    MX: tl.constexpr,
    THREE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BM: tl.constexpr,
):
    slot = tl.program_id(0) * BM + tl.arange(0, BM)
    in_bounds = slot < slots
    live = in_bounds & tl.load(Active + slot, in_bounds, 0).to(tl.int1)
    slot64 = tl.where(in_bounds, slot, 0).to(tl.int64)
    col = tl.arange(0, 32)[None, :]
    mask = live[:, None]

    value_row = Projection + slot64[:, None] * (R * 256)
    pooled0 = _pool_lanes(value_row, Ape, col, mask, R, BM)
    pooled1 = _pool_lanes(value_row, Ape, 32 + col, mask, R, BM)
    pooled2 = _pool_lanes(value_row, Ape, 64 + 2 * col, mask, R, BM)
    pooled3 = _pool_lanes(value_row, Ape, 65 + 2 * col, mask, R, BM)
    square = (
        tl.sum(pooled0 * pooled0, 1)
        + tl.sum(pooled1 * pooled1, 1)
        + tl.sum(pooled2 * pooled2, 1)
        + tl.sum(pooled3 * pooled3, 1)
    )
    rstd = tl.rsqrt(square / 128 + EPS)[:, None]
    a0 = (pooled0 * rstd * tl.load(NormWeight + col).to(tl.float32)).to(tl.bfloat16)
    a1 = (pooled1 * rstd * tl.load(NormWeight + 32 + col).to(tl.float32)).to(tl.bfloat16)
    even = (pooled2 * rstd * tl.load(NormWeight + 64 + 2 * col).to(tl.float32)).to(tl.bfloat16)
    odd = (pooled3 * rstd * tl.load(NormWeight + 65 + 2 * col).to(tl.float32)).to(tl.bfloat16)

    frequency = _rope_frequency(
        Pos, Inv, slot64, live, POS_PLANE, POS_STRIDE, THREE, INTERLEAVED, S0, S1, S2
    )
    q0, q1, q2, q3, scale = _rotate_fwht_quantize_sm80(
        a0.to(tl.float32),
        a1.to(tl.float32),
        even.to(tl.float32),
        odd.to(tl.float32),
        frequency,
        BM,
    )

    group = tl.load(Groups + slot64, live, 0).to(tl.int64)
    owner = tl.load(Owners + slot64, live, 0).to(tl.int64)
    column = tl.minimum(tl.maximum(group // PAGE, 0), TABLE_COLS - 1)
    block = tl.load(Table + owner * TABLE_ROW + column, live, 0).to(tl.int64)
    # Null-page-0 guard: page 0 can alias other layers' memory; never write to it.
    write_live = live & (block != 0)
    base = block * CACHE_BLOCK
    page_row = group % PAGE
    _store_quant_u8(Cache, base + page_row * 128, q0, q1, q2, q3, write_live)
    tl.store(
        CacheWords + (base + PAGE * 128 + page_row * 4) // 4,
        _encoded_scale(scale, MX),
        write_live,
    )


@triton.jit
def _trim_groups_sm80_kernel(
    Scores,
    Best,
    Out,
    SCORES_ROW,
    SCORES_COL,
    BEST_ROW,
    OUT_ROW,
    OUT_COL,
    WANTED: tl.constexpr,
    DROP: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    position = tl.arange(0, BN)
    real = position < WANTED
    best = tl.load(Best + row * BEST_ROW + position, real, -1)
    score = tl.load(
        Scores + row * SCORES_ROW + tl.maximum(best, 0) * SCORES_COL,
        real & (best >= 0),
        float("-inf"),
    )
    # Compare scores as order-preserving int32 keys, the total order torch.topk's radix select uses
    bits = score.to(tl.float32).to(tl.int32, bitcast=True)
    key = tl.where(real, bits ^ ((bits >> 31) & 0x7FFFFFFF), 0x7FFFFFFF)

    # cut: the lowest key that survives, i.e. the (DROP + 1)-th smallest counting duplicates
    cut = tl.min(key, 0)
    for step in tl.static_range(DROP):
        at_or_below = tl.sum((key <= cut).to(tl.int32), 0)
        following = tl.min(tl.where(key > cut, key, 0x7FFFFFFF), 0)
        cut = tl.where(at_or_below <= DROP, following, cut)

    # Everything above the cut in position order, then ties at the cut from the lowest position up
    above = real & (key > cut)
    tied = real & (key == cut)
    above_rank = tl.cumsum(above.to(tl.int32), 0)
    tied_rank = tl.sum(above.to(tl.int32), 0) + tl.cumsum(tied.to(tl.int32), 0)
    slot = tl.where(above, above_rank, tied_rank) - 1
    keep = above | (tied & (slot < WANTED - DROP))
    tl.store(Out + row * OUT_ROW + slot * OUT_COL, best, keep)


def trim_groups_sm80(scores: torch.Tensor, best: torch.Tensor, out: torch.Tensor) -> None:
    """Trim every row of ``best [rows, wanted]`` to the ``out.shape[1]`` best-scoring groups.

    ``best`` holds column indices into ``scores``, with ``-1`` in unused slots (scored ``-inf``). The lowest
    scores are dropped and ties drop the highest position in ``best``. Survivors are written in the order of
    ``torch.topk(..., sorted=False)`` on CUDA, so ``out`` matches the eager ``gather``/``masked_fill``/
    ``topk``/``gather``/``copy_`` chain of ``PickGroupsWriting`` element for element.
    """
    rows, wanted = best.shape
    count = out.shape[1]
    assert best.dtype == out.dtype and best.stride(1) == 1
    assert out.shape[0] == rows and 0 < count <= wanted
    if rows == 0:
        return
    _trim_groups_sm80_kernel[(rows,)](
        scores,
        best,
        out,
        SCORES_ROW=scores.stride(0),
        SCORES_COL=scores.stride(1),
        BEST_ROW=best.stride(0),
        OUT_ROW=out.stride(0),
        OUT_COL=out.stride(1),
        WANTED=wanted,
        DROP=wanted - count,
        BN=triton.next_power_of_2(wanted),
    )


_inverse_frequencies: dict[tuple[float, torch.device], torch.Tensor] = {}


def _rope_arguments(positions: torch.Tensor, parameters: dict[str, Any], device: torch.device) -> dict[str, Any]:
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = float(parameters.get("rope_theta", 10000.0))
    key = (theta, device)
    if key not in _inverse_frequencies:
        _inverse_frequencies[key] = theta ** (
            -torch.arange(0, _ROPE_DIM, 2, device=device, dtype=torch.float32)
            / _ROPE_DIM
        )
    three = positions.ndim == 2
    section = parameters.get("mrope_section") if three else (0, 0, 0)
    if three and (positions.shape[0] != 3 or section is None or sum(section) != _HALF):
        raise ValueError("IndexPool requires valid three-axis MRoPE sections")
    return dict(
        Inv=_inverse_frequencies[key],
        POS_PLANE=positions.stride(0) if three else 0,
        POS_STRIDE=positions.stride(-1),
        THREE=three,
        INTERLEAVED=bool(parameters.get("mrope_interleaved", True)),
        S0=section[0],
        S1=section[1],
        S2=section[2],
    )


def quantize_query_sm80(
    query: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    parameters: dict[str, Any],
    padded_heads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE, FWHT, and E4M3FN-quantize indexer queries on SM80 (returns uint8 codes + FP32 weights)."""
    tokens, heads, dim = query.shape
    p_heads = heads if padded_heads is None else int(padded_heads)
    assert dim == INDEX_DIM and query.stride(2) == 1 and query.stride(1) == dim
    assert head_weights.stride(-1) == 1
    quant = torch.empty((tokens, p_heads, dim), dtype=torch.uint8, device=query.device)
    weights = torch.empty((tokens, p_heads), dtype=torch.float32, device=query.device)
    rows = tokens * p_heads
    if rows:
        block = 16
        _quantize_query_sm80_kernel[(triton.cdiv(rows, block),)](
            query,
            head_weights,
            positions,
            Quant=quant,
            Weights=weights,
            tokens=tokens,
            QUERY_TOKEN=query.stride(0),
            HEAD_WEIGHT_TOKEN=head_weights.stride(0),
            HEADS=heads,
            PADDED_HEADS=p_heads,
            WEIGHT_SCALE=heads**-0.5 * INDEX_DIM**-0.5,
            BM=block,
            enable_fp_fusion=False,
            **_rope_arguments(positions, parameters, query.device),
        )
    return quant, weights


def pool_quantize_write_sm80(
    projection: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    parameters: dict[str, Any],
    cache: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    groups: torch.Tensor,
    active: torch.Tensor,
    mx_scales: bool = False,
) -> None:
    """Gate-pool raw keys, RoPE, FWHT, E4M3FN-quantize, and write pool pages on SM80."""
    slots, ratio, dim = projection.shape
    assert dim == 2 * INDEX_DIM and projection.is_contiguous()
    assert cache.dtype == torch.uint8 and cache.stride(0) % 4 == 0
    if slots == 0:
        return
    page = cache.shape[1]
    block = 16
    _pool_quantize_write_sm80_kernel[(triton.cdiv(slots, block),)](
        projection,
        ape.contiguous(),
        norm_weight.contiguous(),
        positions,
        Cache=cache,
        CacheWords=cache.view(torch.int32),
        Table=table,
        Owners=owners,
        Groups=groups,
        Active=active,
        slots=slots,
        CACHE_BLOCK=cache.stride(0),
        TABLE_ROW=table.stride(0),
        TABLE_COLS=table.shape[1],
        R=ratio,
        PAGE=page,
        EPS=eps,
        MX=mx_scales,
        BM=block,
        enable_fp_fusion=False,
        **_rope_arguments(positions, parameters, projection.device),
    )
