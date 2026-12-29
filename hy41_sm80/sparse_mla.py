# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
#
# Portions adapted from circuitbreaker77/vllm-fitq-a100
# (https://github.com/circuitbreaker77/vllm-fitq-a100, Apache-2.0,
# Copyright 2026 circuitbreaker77).
"""Sparse latent attention (MLA with indexer / sink) for Hy4.1-Flash on SM80 (A100).

Stock vLLM's FlashMLA / DeepGEMM sparse attention kernels require compute
capability >= 9.0 (Hopper/Blackwell). On A100 (`sm_80`), this module provides:

  1. Loader for ``_hy41_sm80_C`` (compiled from ``hy41_sm80/csrc/sparse_attention.cu``
     and ``hy41_sm80/csrc/fp8_index.cu``), exposing the exact op ABI:
       - ``sparse_attention(q, rows, index, counts, sinks, scale, values) -> Tensor``
       - ``sparse_attention_split(q, rows, index, counts, sinks, scale, values, splits, partial_o, partial_ref, partial_total) -> Tensor``
       - ``fp8_rotated(q, floor) -> (Tensor, Tensor)``
       - ``fp8_queries(q, weights, padded_heads, weights_scale, floor) -> (Tensor, Tensor)``
       - ``fp8_keys(k, gain, bias, eps, slots, cache, floor) -> None``
       - ``fp8_pooled_keys(k, gate, bias, slots, ring_slots, cache, rings, floor) -> None``
  2. ``attend_rows()``: dispatches to ``_hy41_sm80_C.sparse_attention`` for
     ``tokens >= FUSED`` (`heads in (16, 32, 64)`, `dim in (512, 576)`, `values == 512`),
     to ``_hy41_sm80_C.sparse_attention_split`` for small batches ``1 <= tokens < FUSED``
     (fixed `S=7` for DSA `width >= 1024`, `S=6` for SWA `width < 1024`, using preallocated
     static FP32 partial buffers safe for FULL CUDA graphs), and keeps the Triton
     two-part BF16 softmax + FP32-accumulated ``torch.bmm`` fallback behind
     ``HY41_ATTN_FALLBACK=1``.
  3. ``AmpereMLASparseBackend`` / ``AmpereMLASparseImpl`` / ``no_dense_workspace``
     matching vLLM's MLA sparse backend interface on BF16 KV caches.

All pure-Python helpers (op validation, workspace sizing) are importable on CPU
without ``torch``, ``triton``, or ``vllm`` installed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - CPU unit-test environments without torch
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU unit-test environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

try:
    from vllm.v1.attention.backends.mla.flashattn_mla_sparse import (
        FlashAttnMLASparseBackend as _FlashAttnMLASparseBackend,
        FlashAttnMLASparseImpl as _FlashAttnMLASparseImpl,
    )
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
except ImportError:  # pragma: no cover - CPU unit-test environments without vllm
    _FlashAttnMLASparseBackend = object  # type: ignore[assignment,misc]
    _FlashAttnMLASparseImpl = object  # type: ignore[assignment,misc]
    flat_kv_row_view = None  # type: ignore[assignment]


# Tokens threshold above which `_hy41_sm80_C.sparse_attention` beats chunked bmm.
FUSED = 64
# Small-batch split-K settings (`1 <= tokens < FUSED`): fixed split count per
# attention width class so outputs are batch-size invariant and FULL CUDA graph
# capture reuses preallocated static partial workspaces with zero allocation.
# One split is one CTA and one CTA fills an SM, so a 16-row decode step runs in a
# single wave on both A100s (124 / 128 SMs): DSA 16 x 7 = 112 CTAs (S=8 needed 128
# and spilled on the 124-SM card), SWA 16 x 6 = 96 CTAs (at most 3 rounds each, was 4).
SPLIT_MAX_TOKENS = FUSED
SPLIT_DSA_WIDTH_THRESHOLD = 1024
SPLIT_DSA_SPLITS = 7
SPLIT_SWA_SPLITS = 6
SPLIT_MAX_SPLITS = max(SPLIT_DSA_SPLITS, SPLIT_SWA_SPLITS)
# Chunk size for the small-batch gather + bmm fallback (~2.2 MB gathered rows/token).
AT_ONCE = 64
# Head counts specialized in `sparse_attention.cu` (16 for TP=2 DSA, 32 for PP=2 DSA / TP=2 SWA, 64 for PP=2 SWA).
SUPPORTED_FUSED_HEADS: tuple[int, ...] = (16, 32, 64)
SUPPORTED_FUSED_DIMS: tuple[int, ...] = (512, 576)
SUPPORTED_FUSED_VALUES: int = 512

# Required ops exported by `_hy41_sm80_C` (matching sparse_attention.cu + fp8_index.cu).
REQUIRED_HY41_SM80_OPS: tuple[str, ...] = (
    "sparse_attention",
    "sparse_attention_split",
    "fp8_rotated",
    "fp8_queries",
    "fp8_keys",
    "fp8_pooled_keys",
)

_HY41_SM80_OPS: Any = None
# Static FP32 split-K workspaces keyed by (device, heads, val_dim) so FULL CUDA
# graph capture never allocates temporary split buffers inside the graph.
_SPLIT_WORKSPACES: dict[tuple[Any, int, int], tuple[Any, Any, Any]] = {}


def _validate_hy41_sm80_ops(ops_ns: Any) -> Any:
    missing = [name for name in REQUIRED_HY41_SM80_OPS if not hasattr(ops_ns, name)]
    if missing:
        raise RuntimeError(
            f"_hy41_sm80_C ops namespace is missing required ops: {missing}. "
            f"Expected all of {REQUIRED_HY41_SM80_OPS}."
        )
    return ops_ns


def set_hy41_sm80_ops_for_testing(ops_ns: Any) -> None:
    """Inject a mock or custom ``_hy41_sm80_C`` ops namespace for unit testing."""
    global _HY41_SM80_OPS
    _HY41_SM80_OPS = None if ops_ns is None else _validate_hy41_sm80_ops(ops_ns)


def _candidate_so_paths() -> list[Path]:
    cands: list[Path] = []
    env_ext = os.environ.get("VLLM_HY41_SM80_EXT", "").strip()
    if env_ext:
        cands.append(Path(env_ext))
    here = Path(__file__).resolve().parent
    repo_root = here.parent
    for directory in (here, repo_root / "build", repo_root / "hy41_sm80" / "build"):
        if directory.is_dir():
            cands.extend(sorted(directory.glob("_hy41_sm80_C*.so")))
    return cands


def load_hy41_sm80_ops() -> Any:
    """Load and cache ``torch.ops._hy41_sm80_C`` (validated against required ops)."""
    global _HY41_SM80_OPS
    if _HY41_SM80_OPS is not None:
        return _HY41_SM80_OPS
    if torch is None:
        raise RuntimeError(
            "PyTorch is required to load _hy41_sm80_C (or inject via set_hy41_sm80_ops_for_testing)"
        )

    # 1. Already registered in torch.ops._hy41_sm80_C?
    ns = getattr(torch.ops, "_hy41_sm80_C", None)
    if ns is not None and all(hasattr(ns, op) for op in REQUIRED_HY41_SM80_OPS):
        _HY41_SM80_OPS = ns
        return _HY41_SM80_OPS

    # 2. Try loading compiled shared library via torch.ops.load_library.
    tried: list[str] = []
    for so_path in _candidate_so_paths():
        if not so_path.is_file():
            continue
        tried.append(str(so_path))
        torch.ops.load_library(str(so_path))
        ns = getattr(torch.ops, "_hy41_sm80_C", None)
        if ns is not None and all(hasattr(ns, op) for op in REQUIRED_HY41_SM80_OPS):
            _HY41_SM80_OPS = ns
            return _HY41_SM80_OPS

    # 3. Try direct Python extension module import (`import _hy41_sm80_C`).
    try:
        import _hy41_sm80_C  # type: ignore[import-not-found]

        ns = getattr(torch.ops, "_hy41_sm80_C", None)
        if ns is not None and all(hasattr(ns, op) for op in REQUIRED_HY41_SM80_OPS):
            _HY41_SM80_OPS = ns
            return _HY41_SM80_OPS
        _HY41_SM80_OPS = _validate_hy41_sm80_ops(_hy41_sm80_C)
        return _HY41_SM80_OPS
    except ImportError:
        pass

    raise RuntimeError(
        "Could not load _hy41_sm80_C CUDA extension "
        f"(checked VLLM_HY41_SM80_EXT and {tried or 'no .so files found'})."
    )


if triton is not None and tl is not None:

    @triton.jit
    def _weights(
        score,
        index,
        count,
        sink,
        out,
        scale,
        width,
        heads,
        BLOCK: tl.constexpr,
        BY_INDEX: tl.constexpr,
        SINK: tl.constexpr,
    ):
        """One row of scores -> softmax weights as sum of two BF16 parts (hi + lo).

        Valid entries: those < count[token], or (BY_INDEX) those with index >= 0.
        SINK: one extra virtual key with logit sink[head] and zero value.
        """
        row = tl.program_id(0)
        token = row // heads
        offs = tl.arange(0, BLOCK)
        inside = offs < width
        if BY_INDEX:
            ok = inside & (
                tl.load(index + token.to(tl.int64) * width + offs, mask=inside, other=-1) >= 0
            )
        else:
            ok = inside & (offs < tl.load(count + token))
        x = tl.load(score + row.to(tl.int64) * width + offs, mask=inside, other=0.0) * scale
        x = tl.where(ok, x, float("-inf"))
        top = tl.max(x, 0)
        if SINK:
            s = tl.load(sink + row % heads)
            top = tl.maximum(top, s)
        e = tl.where(ok, tl.exp(x - top), 0.0)
        total = tl.sum(e, 0)
        if SINK:
            total += tl.exp(s - top)
        w = tl.where(total > 0, e / total, 0.0)
        hi = w.to(tl.bfloat16)
        lo = (w - hi.to(tl.float32)).to(tl.bfloat16)
        base = out + (token.to(tl.int64) * 2 * heads + row % heads) * width
        tl.store(base + offs, hi, mask=inside)
        tl.store(base + heads * width + offs, lo, mask=inside)

else:  # pragma: no cover - CPU without triton
    _weights = None


def workspace(tokens: int, width: int, heads: int, dim: int, values: int) -> int:
    """Transient workspace bytes held at once by ``attend_rows()`` for ``tokens``."""
    return int(tokens) * (
        int(width) * (int(dim) * 2 + 8 + int(heads) * 4 + int(heads) * 4)
        + int(heads) * int(values) * 14
    )


def use_attn_fallback() -> bool:
    """Return True when ``HY41_ATTN_FALLBACK`` forces the Triton/bmm small-batch fallback."""
    return os.environ.get("HY41_ATTN_FALLBACK", "").strip().lower() in ("1", "true", "yes", "on")


def split_count_for_width(width: int) -> int:
    """Fixed split-K partition count for small-batch attention (independent of batch size)."""
    return SPLIT_DSA_SPLITS if int(width) >= SPLIT_DSA_WIDTH_THRESHOLD else SPLIT_SWA_SPLITS


def can_use_fused_sparse_attention(
    tokens: int,
    heads: int,
    dim: int,
    val_dim: int,
    *,
    rows_ptr_aligned: bool = True,
    rows_stride_aligned: bool = True,
) -> bool:
    """Return True iff ``attend_rows`` should dispatch to ``_hy41_sm80_C.sparse_attention``."""
    return (
        int(tokens) >= FUSED
        and int(heads) in SUPPORTED_FUSED_HEADS
        and int(dim) in SUPPORTED_FUSED_DIMS
        and int(val_dim) == SUPPORTED_FUSED_VALUES
        and bool(rows_ptr_aligned)
        and bool(rows_stride_aligned)
    )


def can_use_split_sparse_attention(
    tokens: int,
    heads: int,
    dim: int,
    val_dim: int,
    *,
    rows_ptr_aligned: bool = True,
    rows_stride_aligned: bool = True,
    allow_fallback_env: bool = True,
) -> bool:
    """Return True iff ``attend_rows`` should dispatch to ``_hy41_sm80_C.sparse_attention_split``."""
    if allow_fallback_env and use_attn_fallback():
        return False
    return (
        1 <= int(tokens) < FUSED
        and int(heads) in SUPPORTED_FUSED_HEADS
        and int(dim) in SUPPORTED_FUSED_DIMS
        and int(val_dim) == SUPPORTED_FUSED_VALUES
        and bool(rows_ptr_aligned)
        and bool(rows_stride_aligned)
    )


def clear_split_workspaces_for_testing() -> None:
    """Clear cached static split-K workspaces (for unit tests)."""
    _SPLIT_WORKSPACES.clear()


def _get_split_workspace(
    device: Any,
    heads: int,
    val_dim: int,
    *,
    q_like: Any = None,
) -> tuple[Any, Any, Any]:
    """Return preallocated static FP32 partial buffers for ``(device, heads, val_dim)``.

    Preallocated at ``(SPLIT_MAX_TOKENS, SPLIT_MAX_SPLITS, heads, val_dim)`` so
    FULL CUDA graph capture never allocates temporary split buffers inside the graph.
    """
    key = (device, int(heads), int(val_dim))
    ws = _SPLIT_WORKSPACES.get(key)
    if ws is not None:
        return ws
    if torch is not None and hasattr(torch, "empty") and hasattr(torch, "float32"):
        po = torch.empty(
            (SPLIT_MAX_TOKENS, SPLIT_MAX_SPLITS, int(heads), int(val_dim)),
            dtype=torch.float32,
            device=device,
        )
        pr = torch.empty(
            (SPLIT_MAX_TOKENS, SPLIT_MAX_SPLITS, int(heads)),
            dtype=torch.float32,
            device=device,
        )
        pt = torch.empty(
            (SPLIT_MAX_TOKENS, SPLIT_MAX_SPLITS, int(heads)),
            dtype=torch.float32,
            device=device,
        )
    elif q_like is not None:
        po = q_like.new_empty((SPLIT_MAX_TOKENS, SPLIT_MAX_SPLITS, int(heads), int(val_dim))).float()
        pr = q_like.new_empty((SPLIT_MAX_TOKENS, SPLIT_MAX_SPLITS, int(heads))).float()
        pt = q_like.new_empty((SPLIT_MAX_TOKENS, SPLIT_MAX_SPLITS, int(heads))).float()
    else:
        raise RuntimeError("PyTorch is required to allocate split-K workspace buffers")
    ws = (po, pr, pt)
    _SPLIT_WORKSPACES[key] = ws
    return ws


def attend_rows(
    q: Any,
    rows: Any,
    index: Any,
    scale: float,
    counts: Any = None,
    sinks: Any = None,
    values: int | None = None,
) -> Any:
    """Sparse MLA attention over gathered BF16 KV cache rows with FP32 accumulation.

    Args:
        q: ``[tokens, heads, dim]`` BF16 queries.
        rows: ``[num_rows, dim]`` BF16 flat KV cache view.
        index: ``[tokens, width]`` int32/int64 row indices (``-1`` = unused).
        scale: softmax attention scale.
        counts: optional ``[tokens]`` valid prefix counts (when None, ``index >= 0`` is used).
        sinks: optional ``[heads]`` FP32 learnable sink logits (zero-value extra key).
        values: value head dimension (defaults to ``dim``; ``512`` for absorbed Hy4.1 MLA).
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to execute attend_rows()")
    tokens, heads, dim = q.shape
    width = index.shape[1]
    val_dim = values or dim
    if tokens == 0:
        return q.new_empty((0, heads, val_dim))
    by_index = counts is None
    rows_ptr_aligned = rows.data_ptr() % 16 == 0
    rows_stride_aligned = rows.stride(0) % 8 == 0

    if can_use_fused_sparse_attention(
        tokens,
        heads,
        dim,
        val_dim,
        rows_ptr_aligned=rows_ptr_aligned,
        rows_stride_aligned=rows_stride_aligned,
    ):
        ops = load_hy41_sm80_ops()
        none = q.new_empty(0)
        return ops.sparse_attention(
            q.contiguous(),
            rows,
            index.int(),
            none.int() if by_index else counts.int().contiguous(),
            none.float() if sinks is None else sinks.float().contiguous(),
            float(scale),
            int(val_dim),
        )

    if can_use_split_sparse_attention(
        tokens,
        heads,
        dim,
        val_dim,
        rows_ptr_aligned=rows_ptr_aligned,
        rows_stride_aligned=rows_stride_aligned,
    ):
        ops = load_hy41_sm80_ops()
        splits = split_count_for_width(width)
        ws_o, ws_ref, ws_total = _get_split_workspace(
            getattr(q, "device", None), heads, val_dim, q_like=q
        )
        none = q.new_empty(0)
        return ops.sparse_attention_split(
            q.contiguous(),
            rows,
            index.int(),
            none.int() if by_index else counts.int().contiguous(),
            none.float() if sinks is None else sinks.float().contiguous(),
            float(scale),
            int(val_dim),
            int(splits),
            ws_o[:tokens, :splits],
            ws_ref[:tokens, :splits],
            ws_total[:tokens, :splits],
        )

    if triton is None or _weights is None:
        raise RuntimeError("Triton is required for small-batch attend_rows() fallback")

    out = q.new_empty((tokens, heads, val_dim))
    block = triton.next_power_of_2(width)
    index = index.contiguous()
    counts_arg = counts.contiguous() if counts is not None else index
    sinks_arg = sinks.contiguous() if sinks is not None else None
    for at in range(0, tokens, AT_ONCE):
        part = slice(at, min(at + AT_ONCE, tokens))
        n = part.stop - at
        kv = rows.index_select(0, index[part].clamp(min=0).reshape(-1)).view(n, width, dim)
        score = torch.bmm(q[part], kv.transpose(1, 2), out_dtype=torch.float32)
        weight = torch.empty(n, 2 * heads, width, dtype=torch.bfloat16, device=q.device)
        _weights[(n * heads,)](
            score,
            index[part],
            counts_arg[part],
            sinks_arg if sinks_arg is not None else score,
            weight,
            scale,
            width,
            heads,
            BLOCK=block,
            BY_INDEX=by_index,
            SINK=sinks_arg is not None,
        )
        both = torch.bmm(weight, kv[..., :val_dim], out_dtype=torch.float32).view(
            n, 2, heads, val_dim
        )
        out[part] = (both[:, 0] + both[:, 1]).to(q.dtype)
    return out


def attend(q: Any, rows: Any, index: Any, counts: Any, scale: float) -> Any:
    """Token ``t`` attends to ``rows[index[t, :counts[t]]]`` as keys and values."""
    return attend_rows(q, rows, index, scale, counts=counts.int())


class AmpereMLASparseBackend(_FlashAttnMLASparseBackend):  # type: ignore[misc]
    """SM80 (A100) BF16-KV sparse MLA backend."""

    supported_dtypes = [torch.bfloat16] if torch is not None else []
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "HY41_SM80_MLA_SPARSE"

    @classmethod
    def supports_hisparse(cls) -> bool:
        return False

    @staticmethod
    def get_impl_cls():
        return AmpereMLASparseImpl

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return capability.major == 8

    @classmethod
    def supports_combination(cls, head_size, dtype, kv_cache_dtype, *args, **kwargs):
        if kv_cache_dtype not in (None, "auto", "bfloat16"):
            return "Hy4.1 sparse MLA on SM80 requires --kv-cache-dtype bfloat16 (or auto)"
        return None


class AmpereMLASparseImpl(_FlashAttnMLASparseImpl):  # type: ignore[misc]
    """SM80 sparse MLA implementation (no dense MHA prefill workspace bloat)."""

    supports_shardq = False
    supports_dense_mha_prefill = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "qk_rope_head_dim", 0):
            raise NotImplementedError("AmpereMLASparseImpl does not support rotary dims; use SinkAttention")

    def reserve_workspace(self):
        super().reserve_workspace()
        width = self.topk_indices_buffer.shape[1]
        heads = self.num_heads
        dim = self.kv_lora_rank
        device = self.topk_indices_buffer.device
        torch.empty(
            workspace(AT_ONCE, width, heads, dim, dim),
            dtype=torch.uint8,
            device=device,
        )
        if heads in SUPPORTED_FUSED_HEADS and dim == SUPPORTED_FUSED_VALUES:
            _get_split_workspace(device, heads, dim)

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        # H4: never bake a short capture-time length into piecewise/full CUDA graphs.
        capturing = bool(torch.cuda.is_current_stream_capturing())
        self.longest = (
            None
            if capturing or attn_metadata.num_decode_tokens >= attn_metadata.num_actual_tokens
            else attn_metadata.max_seq_len
        )
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

    def _forward_mqa_kernel(
        self, q, kv_cache, topk_indices, valid_counts, *, layer, block_size, is_decode
    ):
        q = q[0] if isinstance(q, tuple) else q
        rows, _ = flat_kv_row_view(kv_cache, block_size)
        return attend(q, rows, topk_indices[:, : self.longest], valid_counts, self.scale), None


def no_dense_workspace(model: Any) -> None:
    """Zero out unused chunked-prefill dense workspace reservation on SM80 sparse layers."""
    for m in model.modules():
        if isinstance(getattr(m, "impl", None), AmpereMLASparseImpl):
            m._chunked_prefill_workspace_size = 0


def install() -> None:
    """Register ``AmpereMLASparseBackend`` for ``FLASH_ATTN_MLA_SPARSE`` on SM80."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    register_backend(
        AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE,
        f"{__name__}.AmpereMLASparseBackend",
    )
