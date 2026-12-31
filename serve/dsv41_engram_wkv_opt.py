# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Track 4 bit-exact Engram compute/comm optimizations for DeepSeek-V4.1 on SM80 (TP=2, FITQ 2.0).

All three optimizations are independently environment-gated and default OFF (``0``),
so leaving them unset runs the unmodified vLLM 0.35.0 Engram path with zero overhead:

  1. ``VLLM_DSV41_ENGRAM_WKV_COMPACT=1``:
     Bit-exact row compaction before the giant ``[M, 6144] -> [M, 25600]`` ``wkv`` linear
     projection on eager prefill steps (``M >= 64`` by default). Masks all-zero / inactive
     rows (padding, image sentinels, non-matching n-grams) and deduplicates bit-identical
     concatenated Engram vectors via deterministic 64-bit SplitMix64 row hashing plus exact
     adjacent-word bit verification, projects only the ``U <= M`` unique active rows, and
     scatters back to ``[M, 25600]``. Deterministic across TP ranks; automatically bypassed
     under CUDA graph capture.

  2. ``VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL=1``:
     Replicated-output ``wkv`` wrapper compatible with ``Fitq2LinearMethod`` (both native
     ``a8`` FITQ 2.0 buffers ``fitq2_{streams,srow,sign_in,out_signs}`` and ``bf16`` fallback)
     and generic ``ColumnParallelLinear`` methods. After each rank's local shard is processed
     at load time, gathers every rank's processed parameters/buffers once over TP into
     ``wkv_shards`` (~150 MiB/GPU for 2 layers of ``plain8``, ~113 MiB/GPU for ``fq6``,
     ~75 MiB/GPU for ``fq4``, ~300 MiB/GPU for ``bf16``). Decode and CUDA-graph steps
     (``M < min_rows``) keep the sharded path; eager prefill steps (``M >= min_rows``) run
     all local shard GEMMs and concatenate along ``dim=-1`` in rank order, eliminating the
     ``50 MiB/layer`` BF16 AllGather at ``M=1024`` with byte-identical output.

  3. ``VLLM_DSV41_ENGRAM_EARLY_GATHER=1``:
     Layer-scheduled async side-stream overlap using ``new_unpooled_stream()`` (PR #74126,
     outside PyTorch's 32-stream round-robin pool) to overlap Engram gather + ``wkv``
     projection behind decoder layer ``0`` (for Engram layer ``1``) and layers ``12..13``
     (for Engram layer ``14``), with explicit CUDA event synchronization, cross-stream
     allocator retention (``record_stream``), NCCL deadlock guards, and CUDA-graph safety.

Additional tuning knobs (optional):
  - ``VLLM_DSV41_ENGRAM_WKV_COMPACT_MIN_ROWS`` (default ``64``)
  - ``VLLM_DSV41_ENGRAM_WKV_COMPACT_MAX_RATIO`` (default ``0.90``)
  - ``VLLM_DSV41_ENGRAM_WKV_COMPACT_MIN_SAVED`` (default ``16``)
  - ``VLLM_DSV41_ENGRAM_WKV_REPLICATED_MIN_ROWS`` (default ``0`` = auto from vllm_config)
  - ``VLLM_DSV41_ENGRAM_EARLY_GATHER_LEAD_LAYERS`` (default ``2``; layer 1 -> trigger 0, layer 14 -> trigger 12)
  - ``VLLM_DSV41_ENGRAM_EARLY_GATHER_ALLOW_NCCL_SIDE`` (default ``0``; safe NCCL guard)
  - ``VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE`` (default ``1``; allow in FULL graphs, never PIECEWISE)
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import os
from collections.abc import Callable, Iterable
from itertools import islice
from typing import Any

import numpy as np
import torch
from torch import nn

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

try:
    from vllm.distributed.parallel_state import get_tp_group
except ImportError:
    get_tp_group = None  # type: ignore[assignment]

try:
    from vllm.forward_context import in_piecewise_cudagraph
except ImportError:
    def in_piecewise_cudagraph() -> bool:  # type: ignore[misc]
        return False

try:
    from vllm.model_executor.layers.linear import ColumnParallelLinear, LinearMethodBase
except ImportError:
    ColumnParallelLinear = None  # type: ignore[assignment]

    class LinearMethodBase:  # type: ignore[no-redef]
        pass


# ---------------------------------------------------------------------------
# Env flag helpers (all default OFF)
# ---------------------------------------------------------------------------

ENV_WKV_COMPACT = "VLLM_DSV41_ENGRAM_WKV_COMPACT"
ENV_WKV_REPLICATED = "VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL"
ENV_EARLY_GATHER = "VLLM_DSV41_ENGRAM_EARLY_GATHER"

ENV_WKV_COMPACT_MIN_ROWS = "VLLM_DSV41_ENGRAM_WKV_COMPACT_MIN_ROWS"
ENV_WKV_COMPACT_MAX_RATIO = "VLLM_DSV41_ENGRAM_WKV_COMPACT_MAX_RATIO"
ENV_WKV_COMPACT_MIN_SAVED = "VLLM_DSV41_ENGRAM_WKV_COMPACT_MIN_SAVED"
ENV_WKV_REPLICATED_MIN_ROWS = "VLLM_DSV41_ENGRAM_WKV_REPLICATED_MIN_ROWS"
ENV_EARLY_GATHER_LEAD_LAYERS = "VLLM_DSV41_ENGRAM_EARLY_GATHER_LEAD_LAYERS"
ENV_EARLY_GATHER_ALLOW_NCCL_SIDE = "VLLM_DSV41_ENGRAM_EARLY_GATHER_ALLOW_NCCL_SIDE"
ENV_EARLY_GATHER_CAPTURE = "VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE"


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


def wkv_compact_enabled() -> bool:
    return _env_flag(ENV_WKV_COMPACT, False)


def wkv_replicated_prefill_enabled() -> bool:
    return _env_flag(ENV_WKV_REPLICATED, False)


def engram_early_gather_enabled() -> bool:
    return _env_flag(ENV_EARLY_GATHER, False)


def any_engram_wkv_opt_enabled() -> bool:
    return (
        wkv_compact_enabled()
        or wkv_replicated_prefill_enabled()
        or engram_early_gather_enabled()
    )


def _is_cuda_graph_capturing() -> bool:
    cuda = getattr(torch, "cuda", None)
    if cuda is None:
        return False
    is_avail = getattr(cuda, "is_available", None)
    if callable(is_avail) and not is_avail():
        return False
    fn = getattr(cuda, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _current_cuda_stream() -> Any:
    try:
        from vllm.utils.torch_utils import current_stream

        return current_stream()
    except ImportError:
        pass
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and hasattr(cuda, "current_stream"):
        return cuda.current_stream()
    return None


def _log_info_once(msg: str, *args: Any) -> None:
    fn = getattr(logger, "info_once", None)
    if callable(fn):
        # vLLM's info_once uses @lru_cache on args; pre-format so list/dict args never raise TypeError.
        fn(msg % args if args else msg)
    else:
        logger.info(msg, *args)


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class EngramWkvOptStats:
    """Lightweight runtime counters for Track 4 Engram WKV optimizations."""

    compact_calls: int = 0
    compact_bypassed: int = 0
    compact_all_zero_fastpath: int = 0
    compact_orig_rows_total: int = 0
    compact_unique_rows_total: int = 0
    compact_zero_rows_skipped: int = 0
    replicated_calls: int = 0
    sharded_calls: int = 0
    early_launches: int = 0
    early_hits: int = 0
    early_inline_fallbacks: int = 0
    early_nccl_sync_embed: int = 0

    @property
    def compact_row_reduction_ratio(self) -> float:
        if self.compact_orig_rows_total <= 0:
            return 0.0
        saved = self.compact_orig_rows_total - self.compact_unique_rows_total
        return saved / float(self.compact_orig_rows_total)


# ---------------------------------------------------------------------------
# 1. WKV_COMPACT: Bit-exact row deduplication + zero-row masking
# ---------------------------------------------------------------------------

_HASH_COEFF_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _splitmix64_coeffs_i64(num_words: int) -> np.ndarray:
    """Deterministic odd 64-bit SplitMix64 multipliers (identical across TP ranks)."""
    mask = 0xFFFFFFFFFFFFFFFF
    out = np.empty((num_words,), dtype=np.uint64)
    state = 0x9E3779B97F4A7C15
    for i in range(num_words):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        out[i] = z | 1
    return out.view(np.int64)


def _get_hash_coeffs(num_words: int, device: Any) -> torch.Tensor:
    key = (int(num_words), str(device))
    cached = _HASH_COEFF_CACHE.get(key)
    if cached is not None:
        return cached
    arr = _splitmix64_coeffs_i64(int(num_words))
    t = torch.from_numpy(arr)
    if hasattr(t, "to"):
        t = t.to(device=device)
    _HASH_COEFF_CACHE[key] = t
    return t


def _view_rows_as_raw_words(x_2d: torch.Tensor) -> torch.Tensor:
    """Reinterpret contiguous 2-D tensor `[N, K]` as integer bit-pattern words `[N, W]`."""
    n_rows = int(x_2d.shape[0])
    # NumPy-backed tensor path (unit tests without PyTorch) or real PyTorch path.
    if not hasattr(x_2d, "element_size") or not hasattr(x_2d, "view"):
        arr = np.ascontiguousarray(x_2d.numpy())
        row_bytes = arr.shape[1] * arr.dtype.itemsize
        if row_bytes % 8 == 0:
            return torch.from_numpy(arr.view(np.int64).reshape(n_rows, row_bytes // 8))
        if row_bytes % 4 == 0:
            return torch.from_numpy(arr.view(np.int32).reshape(n_rows, row_bytes // 4))
        return torch.from_numpy(arr.view(np.uint8).reshape(n_rows, row_bytes))

    elem_bytes = int(x_2d.element_size())
    row_bytes = int(x_2d.shape[1]) * elem_bytes
    x_c = x_2d.contiguous()
    if row_bytes % 8 == 0:
        return x_c.view(torch.uint8).view(torch.int64).reshape(n_rows, row_bytes // 8)
    if row_bytes % 4 == 0:
        return x_c.view(torch.uint8).view(torch.int32).reshape(n_rows, row_bytes // 4)
    return x_c.view(torch.uint8).reshape(n_rows, row_bytes)


@dataclasses.dataclass
class CompactPlan:
    """Bit-exact compaction plan mapping `[M, K]` -> `[U, K]` and back."""

    orig_rows: int
    active_rows: int
    unique_rows: int
    should_compact: bool
    all_zero: bool
    nz_indices: torch.Tensor | None = None      # [nnz] int64 if nnz < M else None
    unique_nz_idx: torch.Tensor | None = None   # [U] int64 indices into x_nz
    inv_nz: torch.Tensor | None = None          # [nnz] int64 indices into [0..U-1]


def build_wkv_compact_plan(
    x_2d: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    skip_zero_rows: bool = True,
    min_rows: int = 64,
    max_unique_ratio: float = 0.90,
    min_saved_rows: int = 16,
) -> CompactPlan:
    """Build a deterministic, collision-proof, bit-exact row compaction plan for `[M, K]`.

    Guarantees:
      - Zero false merges: every deduplicated pair is explicitly verified bit-identical
        across all columns after sorting by a deterministic 64-bit SplitMix64 row hash.
      - Identical output across TP ranks for identical input tensors (uses exact integer
        reductions + stable sort, zero floating-point non-determinism).
      - Automatically skips all-zero / masked-out rows when ``skip_zero_rows=True``
        (exact when ``wkv`` has ``bias=None``).
    """
    M = int(x_2d.shape[0])
    if M < int(min_rows) or M == 0:
        return CompactPlan(
            orig_rows=M,
            active_rows=M,
            unique_rows=M,
            should_compact=False,
            all_zero=False,
        )

    device = x_2d.device
    nz_indices: torch.Tensor | None = None

    if skip_zero_rows:
        nz_mask = (x_2d != 0).any(dim=1)
        if active_mask is not None:
            am = active_mask
            if am.dtype != torch.bool:
                am = am.to(torch.bool)
            if str(am.device) != str(device):
                am = am.to(device=device)
            nz_mask = nz_mask & am[:M]
        nz_indices_full = torch.nonzero(nz_mask, as_tuple=False).reshape(-1)
        nnz = int(nz_indices_full.shape[0])
        if nnz == 0:
            return CompactPlan(
                orig_rows=M,
                active_rows=0,
                unique_rows=0,
                should_compact=True,
                all_zero=True,
            )
        if nnz < M:
            nz_indices = nz_indices_full.to(torch.int64)
            x_nz = x_2d.index_select(0, nz_indices)
        else:
            x_nz = x_2d
    else:
        nnz = M
        x_nz = x_2d

    # Fast deterministic 64-bit integer row hash + stable sort + exact adjacent bit check.
    raw_words = _view_rows_as_raw_words(x_nz)
    words_i64 = raw_words if raw_words.dtype == torch.int64 else raw_words.to(torch.int64)
    n_words = int(words_i64.shape[1])
    coeffs = _get_hash_coeffs(n_words, device)
    row_hashes = (words_i64 * coeffs).sum(dim=1)

    order = torch.argsort(row_hashes, stable=True)
    sorted_words = words_i64.index_select(0, order)

    if nnz == 1:
        unique_nz_idx = order
        inv_nz = torch.zeros((1,), dtype=torch.int64, device=device)
        U = 1
    else:
        same_as_prev = (sorted_words[1:] == sorted_words[:-1]).all(dim=1)
        first_head = torch.ones((1,), dtype=torch.bool, device=device)
        is_first = torch.cat((first_head, ~same_as_prev), dim=0)
        group_id_sorted = torch.cumsum(is_first.to(torch.int64), dim=0) - 1
        unique_sorted_pos = torch.nonzero(is_first, as_tuple=False).reshape(-1).to(torch.int64)
        U = int(unique_sorted_pos.shape[0])
        unique_nz_idx = order.index_select(0, unique_sorted_pos).to(torch.int64)
        inv_nz = torch.empty((nnz,), dtype=torch.int64, device=device)
        inv_nz[order] = group_id_sorted

    saved = M - U
    worth = (
        U < M
        and saved >= int(min_saved_rows)
        and (U <= int(M * float(max_unique_ratio)))
    )
    if not worth:
        return CompactPlan(
            orig_rows=M,
            active_rows=nnz,
            unique_rows=U,
            should_compact=False,
            all_zero=False,
        )

    return CompactPlan(
        orig_rows=M,
        active_rows=nnz,
        unique_rows=U,
        should_compact=True,
        all_zero=False,
        nz_indices=nz_indices,
        unique_nz_idx=unique_nz_idx,
        inv_nz=inv_nz,
    )


def compact_wkv_project(
    wkv_fn: Callable[[torch.Tensor], torch.Tensor],
    x_2d: torch.Tensor,
    *,
    output_size: int,
    active_mask: torch.Tensor | None = None,
    has_bias: bool = False,
    min_rows: int | None = None,
    max_unique_ratio: float | None = None,
    min_saved_rows: int | None = None,
    stats: EngramWkvOptStats | None = None,
) -> torch.Tensor:
    """Run ``wkv_fn(x_2d)`` with bit-exact row compaction + zero-row masking.

    Bypasses compaction automatically under CUDA graph capture or when below
    ``min_rows`` / savings thresholds.
    """
    M = int(x_2d.shape[0])
    eff_min_rows = _env_int(ENV_WKV_COMPACT_MIN_ROWS, 64) if min_rows is None else int(min_rows)
    eff_max_ratio = (
        _env_float(ENV_WKV_COMPACT_MAX_RATIO, 0.90)
        if max_unique_ratio is None
        else float(max_unique_ratio)
    )
    eff_min_saved = (
        _env_int(ENV_WKV_COMPACT_MIN_SAVED, 16)
        if min_saved_rows is None
        else int(min_saved_rows)
    )

    if M == 0 or _is_cuda_graph_capturing() or M < eff_min_rows:
        if stats is not None:
            stats.compact_bypassed += 1
        return wkv_fn(x_2d)

    plan = build_wkv_compact_plan(
        x_2d,
        active_mask=active_mask if not has_bias else None,
        skip_zero_rows=not has_bias,
        min_rows=eff_min_rows,
        max_unique_ratio=eff_max_ratio,
        min_saved_rows=eff_min_saved,
    )

    if not plan.should_compact:
        if stats is not None:
            stats.compact_bypassed += 1
        return wkv_fn(x_2d)

    if plan.all_zero:
        if stats is not None:
            stats.compact_calls += 1
            stats.compact_all_zero_fastpath += 1
            stats.compact_orig_rows_total += M
            stats.compact_zero_rows_skipped += M
        return torch.zeros((M, int(output_size)), dtype=x_2d.dtype, device=x_2d.device)

    assert plan.unique_nz_idx is not None and plan.inv_nz is not None
    x_nz = x_2d if plan.nz_indices is None else x_2d.index_select(0, plan.nz_indices)
    x_unique = x_nz.index_select(0, plan.unique_nz_idx).contiguous()

    kv_unique = wkv_fn(x_unique)

    if stats is not None:
        stats.compact_calls += 1
        stats.compact_orig_rows_total += M
        stats.compact_unique_rows_total += plan.unique_rows
        stats.compact_zero_rows_skipped += M - plan.active_rows

    if plan.nz_indices is None:
        return kv_unique.index_select(0, plan.inv_nz)

    out_width = int(kv_unique.shape[1])
    out = torch.zeros((M, out_width), dtype=kv_unique.dtype, device=kv_unique.device)
    kv_nz = kv_unique.index_select(0, plan.inv_nz)
    if hasattr(out, "index_copy_"):
        out.index_copy_(0, plan.nz_indices, kv_nz)
    else:
        out[plan.nz_indices] = kv_nz
    return out


# ---------------------------------------------------------------------------
# 2. REPLICATED_PREFILL: TP-replicated Engram wkv (Fitq2LinearMethod compatible)
# ---------------------------------------------------------------------------

def prefill_min_rows(vllm_config: Any) -> int:
    """Minimum batch rows taking the replicated ``wkv`` path (strictly above decode/graphs)."""
    override = _env_int(ENV_WKV_REPLICATED_MIN_ROWS, 0)
    if override > 0:
        return override
    scheduler = vllm_config.scheduler_config
    speculative = getattr(vllm_config, "speculative_config", None)
    drafts = (
        int(getattr(speculative, "num_speculative_tokens", 0) or 0)
        if speculative is not None
        else 0
    )
    decode_rows = int(scheduler.max_num_seqs) * (1 + drafts)
    comp = getattr(vllm_config, "compilation_config", None)
    captured = int(getattr(comp, "max_cudagraph_capture_size", 0) or 0) if comp is not None else 0
    return max(decode_rows, captured) + 1


def _gather_tp_bytes(tensor: torch.Tensor, group: Any | None = None) -> torch.Tensor:
    """Gather every TP rank's ``tensor`` into ``[tp_size, *tensor.shape]`` byte-for-byte."""
    tp_group = group if group is not None else (get_tp_group() if get_tp_group is not None else None)
    if tp_group is None or int(tp_group.world_size) <= 1:
        return tensor.unsqueeze(0)
    world_size = int(tp_group.world_size)
    if int(tensor.numel()) == 0:
        return tensor.new_empty((world_size, *tensor.shape))
    flat = tensor.contiguous().reshape(-1).view(torch.uint8)
    out = flat.new_empty((world_size, int(flat.numel())))
    torch.distributed.all_gather_into_tensor(out, flat, group=tp_group.device_group)
    return out.view(tensor.dtype).reshape(world_size, *tensor.shape)


def _iter_layer_tensors(layer: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect direct (non-recursive) non-None parameters and buffers of ``layer``."""
    params: dict[str, Any] = {}
    if hasattr(layer, "named_parameters"):
        for name, p in layer.named_parameters(recurse=False):
            if p is not None:
                params[name] = p
    buffers: dict[str, Any] = {}
    if hasattr(layer, "named_buffers"):
        for name, b in layer.named_buffers(recurse=False):
            if b is not None:
                buffers[name] = b
    elif hasattr(layer, "_buffers") and isinstance(layer._buffers, dict):
        for name, b in layer._buffers.items():
            if b is not None:
                buffers[name] = b
    return params, buffers


def estimate_replicated_wkv_extra_bytes(layer: Any) -> int:
    """Extra GPU bytes per rank needed to replicate the other ``tp_size - 1`` shards."""
    tp_size = int(getattr(layer, "tp_size", 1))
    if tp_size <= 1:
        return 0
    params, buffers = _iter_layer_tensors(layer)
    local_bytes = 0
    for t in (*params.values(), *buffers.values()):
        nbytes = getattr(t, "nbytes", None)
        if nbytes is None:
            nbytes = int(t.numel()) * int(t.element_size())
        local_bytes += int(nbytes)
    return local_bytes * (tp_size - 1)


def install_wkv_replica(layer: Any, stacked: dict[str, torch.Tensor]) -> int:
    """Install ``stacked`` (name -> ``[tp_size, ...]``) as ``layer.wkv_shards``.

    Rebinds ``layer``'s own parameters and buffers to its ``tp_rank`` slice (zero extra
    copy of the local shard) and stores shallow per-rank views in a plain list
    ``layer.wkv_shards`` (outside ``_modules``, invisible to ``state_dict`` / loaders).

    Compatible with:
      - ``Fitq2LinearMethod`` in ``a8`` mode (``fitq2_streams``, ``fitq2_srow``,
        ``fitq2_sign_in``, ``fitq2_out_signs`` and multi-part ``fitq2_p{i}_*`` buffers),
      - ``Fitq2LinearMethod`` in ``bf16`` mode (``weight``),
      - Any standard ``ColumnParallelLinear`` quant method.

    Returns the extra GPU memory in bytes added by the remote shards.
    """
    tp_size = int(getattr(layer, "tp_size", 1))
    tp_rank = int(getattr(layer, "tp_rank", 0))
    params, buffers = _iter_layer_tensors(layer)
    expected_keys = set(params) | set(buffers)
    if set(stacked) != expected_keys:
        raise ValueError(
            f"Replicated wkv keys {sorted(stacked)} do not match layer tensors {sorted(expected_keys)}"
        )
    for name, tensor in {**params, **buffers}.items():
        got_shape = tuple(int(d) for d in stacked[name].shape)
        want_shape = (tp_size, *(int(d) for d in tensor.shape))
        if got_shape != want_shape:
            raise ValueError(
                f"Replicated wkv tensor {name!r} has shape {got_shape}, expected {want_shape}"
            )

    extra_bytes = estimate_replicated_wkv_extra_bytes(layer)

    # Rebind local rank's parameters/buffers as views into stacked[name][tp_rank].
    for name, param in params.items():
        if hasattr(param, "data"):
            param.data = stacked[name][tp_rank]
        else:
            setattr(layer, name, stacked[name][tp_rank])
    for name in buffers:
        if hasattr(layer, "_buffers") and isinstance(layer._buffers, dict):
            layer._buffers[name] = stacked[name][tp_rank]
        if not isinstance(layer, nn.Module) or name in getattr(layer, "__dict__", ()):
            object.__setattr__(layer, name, stacked[name][tp_rank])

    shards: list[Any] = []
    param_cls = getattr(nn, "Parameter", None)
    for rank in range(tp_size):
        shard = copy.copy(layer)
        if hasattr(layer, "_parameters") and isinstance(layer._parameters, dict):
            new_params: dict[str, Any] = {}
            for name, p in layer._parameters.items():
                if p is None:
                    new_params[name] = None
                else:
                    sl = stacked[name][rank]
                    val = (
                        param_cls(sl, requires_grad=False)
                        if param_cls is not None and isinstance(p, param_cls)
                        else sl
                    )
                    new_params[name] = val
                    if name in getattr(shard, "__dict__", ()):
                        object.__setattr__(shard, name, val)
            object.__setattr__(shard, "_parameters", new_params)
        else:
            for name in params:
                object.__setattr__(shard, name, stacked[name][rank])

        if hasattr(layer, "_buffers") and isinstance(layer._buffers, dict):
            new_bufs = {name: stacked[name][rank] for name in buffers}
            object.__setattr__(shard, "_buffers", new_bufs)
            for name, val in new_bufs.items():
                if not isinstance(layer, nn.Module) or name in getattr(shard, "__dict__", ()):
                    object.__setattr__(shard, name, val)
        else:
            for name in buffers:
                object.__setattr__(shard, name, stacked[name][rank])

        if hasattr(layer, "_modules"):
            object.__setattr__(shard, "_modules", {})
        object.__setattr__(shard, "wkv_shards", None)
        object.__setattr__(shard, "tp_rank", rank)
        shards.append(shard)

    object.__setattr__(layer, "wkv_shards", shards)
    return extra_bytes


class ReplicatedFitq2WkvMethod(LinearMethodBase):
    """Wraps a ``wkv`` ``LinearMethodBase`` (including ``Fitq2LinearMethod``) to gather
    all TP shards once at ``process_weights_after_loading``."""

    def __init__(
        self,
        inner: Any,
        *,
        gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.inner = inner
        self._gather_fn = gather_fn

    def __getattr__(self, name: str) -> Any:
        # Delegate Fitq2LinearMethod / LinearMethodBase attributes transparently.
        return getattr(self.inner, name)

    @property
    def supports_pre_processed_weights(self) -> bool:
        return bool(getattr(self.inner, "supports_pre_processed_weights", False))

    @property
    def requires_device_loading(self) -> bool:
        return bool(getattr(self.inner, "requires_device_loading", False))

    def create_weights(self, *args: Any, **kwargs: Any) -> Any:
        return self.inner.create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer: Any) -> None:
        self.inner.process_weights_after_loading(layer)
        tp_size = int(getattr(layer, "tp_size", 1))
        if tp_size <= 1:
            return
        gather = self._gather_fn if self._gather_fn is not None else _gather_tp_bytes
        params, buffers = _iter_layer_tensors(layer)
        stacked: dict[str, torch.Tensor] = {}
        for name, p in params.items():
            t = p.data if hasattr(p, "data") else p
            stacked[name] = gather(t)
        for name, b in buffers.items():
            stacked[name] = gather(b)
        extra_bytes = install_wkv_replica(layer, stacked)
        _log_info_once(
            "DSV4.1 Engram replicated prefill wkv ready: tp_size=%d, extra_vram=%.2f MiB/layer "
            "(tensors=%s)",
            tp_size,
            extra_bytes / (1024.0 * 1024.0),
            sorted(stacked),
        )

    def apply(
        self,
        layer: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.inner.apply(layer, x, bias)


class ReplicatedPrefillWkvWrapper:
    """Mixin/adapter driving a TP-sharded ``wkv`` layer in sharded vs replicated prefill mode.

    Works seamlessly whether ``wkv`` is a real vLLM ``ColumnParallelLinear`` (with either
    ``gather_output=True`` OR SM80 Lamport ``_gather_columns`` with ``gather_output=False``)
    or a lightweight mock linear module in unit tests.
    """

    def __init__(
        self,
        wkv: Any,
        *,
        min_rows: int,
        stats: EngramWkvOptStats | None = None,
    ) -> None:
        if int(min_rows) < 1:
            raise ValueError(f"min_rows must be >= 1, got {min_rows}")
        self.wkv = wkv
        self.min_rows = int(min_rows)
        self.stats = stats

    @property
    def is_ready(self) -> bool:
        return getattr(self.wkv, "wkv_shards", None) is not None

    def should_replicate(self, num_rows: int, *, force_prefill_rows: int | None = None) -> bool:
        if not self.is_ready or _is_cuda_graph_capturing():
            return False
        eff_rows = int(force_prefill_rows) if force_prefill_rows is not None else int(num_rows)
        return eff_rows >= self.min_rows

    def forward_replicated(self, x: torch.Tensor) -> torch.Tensor:
        shards = getattr(self.wkv, "wkv_shards", None)
        if shards is None:
            raise RuntimeError(
                "ReplicatedPrefillWkvWrapper has no replica installed; "
                "ensure process_weights_after_loading() ran first"
            )
        qm = self.wkv.quant_method
        inner = qm.inner if isinstance(qm, ReplicatedFitq2WkvMethod) else qm
        bias = getattr(self.wkv, "bias", None)
        if bias is not None:
            raise ValueError("Replicated Engram wkv requires bias=None")
        outs = [inner.apply(shard, x, None) for shard in shards]
        if self.stats is not None:
            self.stats.replicated_calls += 1
        return torch.cat(outs, dim=-1)

    def __call__(
        self,
        x: torch.Tensor,
        *,
        force_prefill_rows: int | None = None,
    ) -> torch.Tensor:
        if self.should_replicate(int(x.shape[0]), force_prefill_rows=force_prefill_rows):
            return self.forward_replicated(x)
        if self.stats is not None:
            self.stats.sharded_calls += 1
        return self.wkv(x)


def adopt_replicated_wkv_layer(
    engram: Any,
    *,
    min_rows: int,
    gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    stats: EngramWkvOptStats | None = None,
) -> ReplicatedPrefillWkvWrapper | None:
    """Wrap ``engram.wkv.quant_method`` for TP-replicated prefill projection.

    Safe no-op returning ``None`` when ``tp_size < 2`` or when ``wkv`` has a bias.
    Compatible with BOTH ``gather_output=True`` and SM80 ``set_column_gather``
    (``gather_output=False`` + ``engram._gather_columns``).
    """
    if getattr(engram, "use_sequence_parallel", False) or getattr(engram, "_batch", None) is not None:
        raise ValueError("Replicated Engram wkv requires unbatched TP projection")
    embed_tokens = getattr(engram, "embed_tokens", None)
    if embed_tokens is not None and int(getattr(embed_tokens, "dp_size", 1)) != 1:
        raise ValueError("Replicated Engram wkv requires TP-only table sharding (dp_size == 1)")

    wkv = engram.wkv
    tp_size = int(getattr(wkv, "tp_size", 1))
    if tp_size < 2:
        _log_info_once(
            "VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL=1 skipped: tp_size=%d < 2", tp_size
        )
        return None
    if getattr(wkv, "bias", None) is not None or getattr(wkv, "return_bias", False):
        raise ValueError("Replicated Engram wkv requires bias=None, return_bias=False")

    if not isinstance(wkv.quant_method, ReplicatedFitq2WkvMethod):
        wkv.quant_method = ReplicatedFitq2WkvMethod(wkv.quant_method, gather_fn=gather_fn)
    if not hasattr(wkv, "wkv_shards"):
        object.__setattr__(wkv, "wkv_shards", None)

    wrapper = ReplicatedPrefillWkvWrapper(wkv, min_rows=min_rows, stats=stats)
    engram._track4_replicated_wkv = wrapper
    return wrapper


# ---------------------------------------------------------------------------
# 3. EARLY_GATHER: Layer-scheduled unpooled side-stream overlap (PR #74126)
# ---------------------------------------------------------------------------

_ENGRAM_SIDE_STREAMS: dict[int, Any] = {}


def get_engram_side_stream(device: Any | None = None) -> Any:
    """Return one dedicated unpooled CUDA stream per device (PR #74126 ``new_unpooled_stream``).

    Created outside PyTorch's 32-stream round-robin pool so CUDA-graph capture can never
    alias ``aux_stream()``, ``mhc_stream``, or sparse-MLA ``prefill_stream``.
    """
    dev_idx = 0
    if device is not None and getattr(device, "index", None) is not None:
        dev_idx = int(device.index)
    else:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and hasattr(cuda, "current_device"):
            try:
                dev_idx = int(cuda.current_device())
            except Exception:
                dev_idx = 0

    stream = _ENGRAM_SIDE_STREAMS.get(dev_idx)
    if stream is not None:
        return stream

    try:
        from vllm.utils.torch_utils import new_unpooled_stream

        stream = new_unpooled_stream(device if device is not None else torch.device("cuda", dev_idx))
    except Exception:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and hasattr(cuda, "Stream"):
            stream = cuda.Stream(device=dev_idx)
        else:
            stream = None
    if stream is not None:
        _ENGRAM_SIDE_STREAMS[dev_idx] = stream
    return stream


def reset_engram_side_stream_cache() -> None:
    """Clear cached side streams (for unit tests)."""
    _ENGRAM_SIDE_STREAMS.clear()


@dataclasses.dataclass
class _PendingEarlyKv:
    kv: torch.Tensor
    num_tokens: int
    done_event: Any


def compute_trigger_schedule(
    engram_layer_ids: Iterable[int],
    *,
    start_layer: int = 0,
    lead_layers: int = 2,
) -> dict[int, list[int]]:
    """Map ``trigger_layer_idx -> [engram_layer_id, ...]``.

    Default DeepSeek-V4.1 layout (``engram_layer_ids=(1, 14)``, ``start_layer=0``, ``lead_layers=2``):
      - Layer ``1`` launches before layer ``0`` (overlaps behind decoder layer ``0``).
      - Layer ``14`` launches before layer ``12`` (overlaps behind decoder layers ``12..13``).
    """
    lead = max(1, int(lead_layers))
    schedule: dict[int, list[int]] = {}
    for layer_id in sorted(int(x) for x in engram_layer_ids):
        if layer_id < int(start_layer):
            continue
        trigger = max(int(start_layer), layer_id - lead)
        # Never schedule strictly at or after the consumer if a prior layer exists.
        if layer_id > int(start_layer):
            trigger = min(trigger, layer_id - 1)
        schedule.setdefault(trigger, []).append(layer_id)
    return schedule


def _engram_embed_uses_nccl(engram: Any) -> bool:
    """True if ``engram.embed()`` will invoke an NCCL collective (unsafe on a concurrent side stream)."""
    emb = getattr(engram, "embed_tokens", None)
    if emb is None:
        return False
    tp_size = int(getattr(emb, "tp_size", 1))
    dp_size = int(getattr(emb, "dp_size", 1))
    if dp_size > 1:
        return True
    if tp_size > 1 and getattr(engram, "_gather_columns", None) is None:
        return True
    return False


def _engram_wkv_uses_nccl(
    engram: Any,
    num_tokens: int,
    replicated_wrapper: ReplicatedPrefillWkvWrapper | None,
) -> bool:
    """True if ``engram.wkv()`` will invoke an NCCL collective for ``num_tokens`` rows."""
    wkv = getattr(engram, "wkv", None)
    if wkv is None:
        return False
    tp_size = int(getattr(wkv, "tp_size", 1))
    if tp_size <= 1:
        return False
    # If SM80 Lamport column_gathers is active, wkv.gather_output is False (no NCCL).
    if getattr(engram, "_gather_columns", None) is not None and not getattr(wkv, "gather_output", True):
        return False
    # If ReplicatedPrefillWkv handles this step, no NCCL all_gather runs!
    if replicated_wrapper is not None and replicated_wrapper.should_replicate(num_tokens):
        return False
    return bool(getattr(wkv, "gather_output", True))


class EarlyEngramPrefetcher:
    """Coordinates layer-scheduled async Engram gather + ``wkv`` on an unpooled side stream."""

    def __init__(
        self,
        *,
        engrams_by_layer: dict[int, Any],
        start_layer: int,
        side_stream: Any,
        lead_layers: int = 2,
        allow_nccl_side: bool = False,
        allow_capture: bool = True,
        stats: EngramWkvOptStats | None = None,
    ) -> None:
        self.engrams_by_layer = dict(engrams_by_layer)
        self.side_stream = side_stream
        self.allow_nccl_side = bool(allow_nccl_side)
        self.allow_capture = bool(allow_capture)
        self.stats = stats
        self.schedule = compute_trigger_schedule(
            self.engrams_by_layer.keys(),
            start_layer=start_layer,
            lead_layers=lead_layers,
        )
        self._events: dict[int, Any] = {}
        self._pending: dict[int, _PendingEarlyKv] = {}
        event_cls = getattr(getattr(torch, "cuda", None), "Event", None)
        for layer_id in self.engrams_by_layer:
            self._events[layer_id] = event_cls() if event_cls is not None else None

    def clear_pending(self) -> None:
        """Discard any unconsumed early projections (e.g., after an aborted forward)."""
        self._pending.clear()

    def has_pending(self, layer_id: int) -> bool:
        return layer_id in self._pending

    def maybe_launch(
        self,
        decoder_layer_idx: int,
        engram_hashes: torch.Tensor,
        engram_mask: torch.Tensor | None = None,
    ) -> int:
        """Launch scheduled Engram layer(s) ahead of ``decoder_layer_idx``.

        Returns the number of Engram layers launched asynchronously on ``side_stream``.
        """
        targets = self.schedule.get(int(decoder_layer_idx))
        if not targets or self.side_stream is None:
            return 0
        if in_piecewise_cudagraph():
            return 0
        capturing = _is_cuda_graph_capturing()
        if capturing and not self.allow_capture:
            return 0

        main_stream = _current_cuda_stream()
        if main_stream is None:
            return 0

        num_tokens = int(engram_hashes.shape[0])
        if num_tokens == 0:
            return 0

        launched = 0
        cuda_stream_ctx = getattr(getattr(torch, "cuda", None), "stream", None)
        if cuda_stream_ctx is None:
            return 0

        for layer_id in targets:
            engram = self.engrams_by_layer[layer_id]
            # Clear stale state safely if a prior forward aborted early.
            if layer_id in self._pending:
                stale = self._pending.pop(layer_id)
                if stale.done_event is not None:
                    main_stream.wait_event(stale.done_event)

            replicated = getattr(engram, "_track4_replicated_wkv", None)
            embed_nccl = _engram_embed_uses_nccl(engram)
            wkv_nccl = _engram_wkv_uses_nccl(engram, num_tokens, replicated)

            if not self.allow_nccl_side and wkv_nccl:
                # Never run an NCCL AllGather on side_stream concurrently with decoder NCCL.
                if self.stats is not None:
                    self.stats.early_inline_fallbacks += 1
                continue

            layer_hashes = engram_hashes[:, engram.layer_hash_index]

            # If embed() needs NCCL (no Lamport column_gathers), run the small embed gather
            # synchronously on main_stream and overlap the heavy WKV GEMM on side_stream!
            pre_embedded: torch.Tensor | None = None
            if not self.allow_nccl_side and embed_nccl:
                pre_embedded = engram.embed(layer_hashes).flatten(-2)
                if self.stats is not None:
                    self.stats.early_nccl_sync_embed += 1

            self.side_stream.wait_stream(main_stream)
            if hasattr(layer_hashes, "record_stream"):
                layer_hashes.record_stream(self.side_stream)
            if engram_mask is not None and hasattr(engram_mask, "record_stream"):
                engram_mask.record_stream(self.side_stream)
            if pre_embedded is not None and hasattr(pre_embedded, "record_stream"):
                pre_embedded.record_stream(self.side_stream)

            with cuda_stream_ctx(self.side_stream):
                kv = project_engram_kv_inline(
                    engram,
                    layer_hashes,
                    engram_mask,
                    pre_embedded=pre_embedded,
                )
                done_event = self._events[layer_id]
                if done_event is not None:
                    done_event.record(self.side_stream)

            self._pending[layer_id] = _PendingEarlyKv(
                kv=kv,
                num_tokens=num_tokens,
                done_event=done_event,
            )
            launched += 1
            if self.stats is not None:
                self.stats.early_launches += 1

        return launched

    def consume(
        self,
        layer_id: int,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Join ``layer_id``'s side-stream event and return its projected ``kv`` tensor."""
        pending = self._pending.pop(int(layer_id), None)
        if pending is not None and pending.num_tokens == int(hash_ids.shape[0]):
            main_stream = _current_cuda_stream()
            if main_stream is not None and pending.done_event is not None:
                main_stream.wait_event(pending.done_event)
            if main_stream is not None and hasattr(pending.kv, "record_stream"):
                pending.kv.record_stream(main_stream)
            if self.stats is not None:
                self.stats.early_hits += 1
            return pending.kv

        if self.stats is not None:
            self.stats.early_inline_fallbacks += 1
        return project_engram_kv_inline(
            self.engrams_by_layer[int(layer_id)],
            hash_ids,
            token_mask,
        )


# ---------------------------------------------------------------------------
# Unified Engram projection & model adoption
# ---------------------------------------------------------------------------

def project_engram_kv_inline(
    engram: Any,
    hash_ids: torch.Tensor,
    token_mask: torch.Tensor | None = None,
    *,
    pre_embedded: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``engram``'s ``wkv`` output with active Track 4 WKV_COMPACT / REPLICATED opts."""
    if getattr(engram, "_batch", None) is not None:
        return engram.wkv(engram._batch.wkv_input(engram, hash_ids.shape[0]))

    if pre_embedded is not None:
        x_flat = pre_embedded
    else:
        emb = engram.embed(hash_ids)
        x_flat = emb.flatten(-2) if emb.ndim > 2 else emb
    orig_rows = int(x_flat.shape[0])
    replicated: ReplicatedPrefillWkvWrapper | None = getattr(
        engram, "_track4_replicated_wkv", None
    )
    use_compact: bool = bool(getattr(engram, "_track4_use_compact", False))
    stats: EngramWkvOptStats | None = getattr(engram, "_track4_stats", None)
    full_width = int(engram.dim) * (int(engram.hc_mult) + 1)
    gather_cols = getattr(engram, "_gather_columns", None)

    def _call_wkv(inp: torch.Tensor) -> torch.Tensor:
        if replicated is not None:
            # If the uncompacted step qualified for replicated prefill, keep the
            # unique compacted batch on the replicated path too (zero AllGather).
            out = replicated(inp, force_prefill_rows=orig_rows)
        else:
            out = engram.wkv(inp)
        # Apply SM80 Lamport column gather only when output is still TP-sharded.
        # Placing this inside _call_wkv also shrinks Lamport AllGather from M -> U rows
        # when WKV_COMPACT=1 and REPLICATED_PREFILL=0.
        if gather_cols is not None and int(out.shape[-1]) < full_width:
            out = gather_cols(out)
        return out

    if use_compact:
        return compact_wkv_project(
            _call_wkv,
            x_flat,
            output_size=full_width,
            active_mask=token_mask,
            has_bias=getattr(engram.wkv, "bias", None) is not None,
            stats=stats,
        )
    return _call_wkv(x_flat)


def adopt_engram_wkv_optimizations(
    model: Any,
    *,
    enable_compact: bool | None = None,
    enable_replicated: bool | None = None,
    enable_early_gather: bool | None = None,
    gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> EarlyEngramPrefetcher | None:
    """Adopt enabled Track 4 Engram optimizations on a ``DeepseekV4Model`` instance.

    Returns an ``EarlyEngramPrefetcher`` if ``VLLM_DSV41_ENGRAM_EARLY_GATHER=1`` is active
    (or ``None`` otherwise). Safe to call when all switches are off (returns ``None`` and
    leaves every module untouched).
    """
    use_compact = wkv_compact_enabled() if enable_compact is None else bool(enable_compact)
    use_replicated = (
        wkv_replicated_prefill_enabled() if enable_replicated is None else bool(enable_replicated)
    )
    use_early = (
        engram_early_gather_enabled() if enable_early_gather is None else bool(enable_early_gather)
    )
    if not (use_compact or use_replicated or use_early):
        return None

    start_layer = int(getattr(model, "start_layer", 0))
    end_layer = int(getattr(model, "end_layer", len(model.layers)))
    engrams_by_layer: dict[int, Any] = {}
    for layer_idx in range(start_layer, end_layer):
        layer = model.layers[layer_idx]
        engram = getattr(layer, "engram", None)
        if engram is not None:
            engrams_by_layer[layer_idx] = engram

    if not engrams_by_layer:
        return None

    stats = EngramWkvOptStats()
    model._track4_engram_stats = stats

    vllm_config = getattr(model, "vllm_config", None)

    if use_replicated:
        min_rows = prefill_min_rows(vllm_config) if vllm_config is not None else 65
        batched = (
            int(vllm_config.scheduler_config.max_num_batched_tokens)
            if vllm_config is not None
            else min_rows
        )
        if min_rows > batched:
            logger.warning(
                "VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL=1 skipped: min_rows=%d > "
                "max_num_batched_tokens=%d",
                min_rows,
                batched,
            )
            use_replicated = False
        else:
            for engram in engrams_by_layer.values():
                adopt_replicated_wkv_layer(
                    engram,
                    min_rows=min_rows,
                    gather_fn=gather_fn,
                    stats=stats,
                )

    prefetcher: EarlyEngramPrefetcher | None = None
    if use_early:
        allow_capture = _env_flag(ENV_EARLY_GATHER_CAPTURE, True)
        if vllm_config is not None:
            if getattr(vllm_config.parallel_config, "use_ubatching", False):
                raise ValueError("VLLM_DSV41_ENGRAM_EARLY_GATHER does not support microbatching")
            cg_mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
            if (
                allow_capture
                and cg_mode is not None
                and getattr(cg_mode, "has_piecewise_cudagraphs", lambda: False)()
            ):
                raise ValueError(
                    "VLLM_DSV41_ENGRAM_EARLY_GATHER requires eager or FULL CUDA graphs "
                    "(piecewise capture cannot keep a side-stream fork across breaks; "
                    "set VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE=0 for eager-prefill-only overlap)"
                )
        for engram in engrams_by_layer.values():
            if getattr(engram, "use_sequence_parallel", False) or getattr(engram, "_batch", None) is not None:
                raise ValueError("VLLM_DSV41_ENGRAM_EARLY_GATHER requires unbatched TP projection")
            if int(getattr(engram.embed_tokens, "dp_size", 1)) != 1:
                raise ValueError("VLLM_DSV41_ENGRAM_EARLY_GATHER requires TP-only table sharding")

        first_engram = next(iter(engrams_by_layer.values()))
        dev = getattr(getattr(first_engram, "staged_rows", None), "device", None)
        side_stream = get_engram_side_stream(dev)
        if side_stream is not None:
            # Share the same unpooled stream for cpu_offload lookups too so lookup -> wkv serializes cleanly.
            for engram in engrams_by_layer.values():
                if getattr(engram.embed_tokens, "cpu_offload", False):
                    engram._prefetch_stream = side_stream
            prefetcher = EarlyEngramPrefetcher(
                engrams_by_layer=engrams_by_layer,
                start_layer=start_layer,
                side_stream=side_stream,
                lead_layers=_env_int(ENV_EARLY_GATHER_LEAD_LAYERS, 2),
                allow_nccl_side=_env_flag(ENV_EARLY_GATHER_ALLOW_NCCL_SIDE, False),
                allow_capture=allow_capture,
                stats=stats,
            )

    for layer_idx, engram in engrams_by_layer.items():
        engram._track4_use_compact = use_compact
        engram._track4_stats = stats
        if prefetcher is not None:
            engram._track4_project_kv = (
                lambda h, m=None, _lid=layer_idx, _pf=prefetcher: _pf.consume(_lid, h, m)
            )
        else:
            engram._track4_project_kv = (
                lambda h, m=None, _e=engram: project_engram_kv_inline(_e, h, m)
            )

    _log_info_once(
        "DSV4.1 Track 4 Engram WKV opts active: compact=%s, replicated_prefill=%s, "
        "early_gather=%s (layers=%s, schedule=%s)",
        use_compact,
        use_replicated,
        prefetcher is not None,
        sorted(engrams_by_layer),
        prefetcher.schedule if prefetcher is not None else {},
    )
    return prefetcher
