# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
#
# Portions adapted from circuitbreaker77/vllm-fitq-a100
# (https://github.com/circuitbreaker77/vllm-fitq-a100, Apache-2.0,
# Copyright 2026 circuitbreaker77).
"""DFly 2.1 built-in drafter support for Hy4.1-Flash FITQ 2.0 on 2x A100 80GB.

Hy4.1-Flash includes 5 unquantized (``exact`` BF16) DFly 2.1 draft layers that
alias the KV caches and top-k snapshots of target sparse DSA layers
``(25, 29, 33, 37, 41)``.

Under ``PP=2`` with ``VLLM_PP_LAYER_PARTITION=25,17``:
  - Stage 0 owns decoder layers ``0..24`` (Engram layers ``1, 11, 21``).
  - Stage 1 owns decoder layers ``25..41`` (Engram layer ``31`` AND all 5 DFly 2.1
    target cache layers ``25, 29, 33, 37, 41``).

This module provides:
  1. Pure-Python PP-stage ownership and target-layer aliasing validators
     (``validate_dfly_pp_stage_ownership``, ``dfly_target_layer_map``).
  2. ``DraftAttention`` / ``DraftAttentionBackend`` (``windowed=True`` so the
     drafter's sparse list is never truncated across the gap between the
     target's top-2048 rows and the draft block's own tokens).
  3. ``Fitq2Hy4DFlyConfig`` (allows unquantized BF16 DFly 2.1 draft layers
     against a ``quantization="fitq"`` FITQ 2.0 target model).
  4. ``Fitq2Hy4DFlySpeculator`` (wires ``DraftAttentionBackend``, handles a
     FITQ 2.0 ``lm_head`` without a raw ``.weight`` attribute, and clears
     unused dense prefill workspace on draft layers).
"""
from __future__ import annotations

import re
from typing import Any, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU unit-test environments without torch
    torch = None  # type: ignore[assignment]

try:
    from vllm.models.hy_v4.nvidia import attention as _hy4_attention
    from vllm.models.hy_v4.nvidia.dfly_speculator import (
        HYV4DFlySpeculator as _HYV4DFlySpeculator,
    )
    from vllm.models.hy_v4_flash.dfly_config import (
        HYV4FlashDFlySpeculatorConfig as _HYV4FlashDFlySpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
except ImportError:  # pragma: no cover - CPU unit-test environments without vllm
    _hy4_attention = None  # type: ignore[assignment]

    class _HYV4DFlySpeculator:  # type: ignore[no-redef]
        pass

    class _HYV4FlashDFlySpeculatorConfig:  # type: ignore[no-redef]
        pass

    get_target_lm_head = None  # type: ignore[assignment]

from .sparse_mla import no_dense_workspace

DFLY_TARGET_LAYERS: tuple[int, ...] = (25, 29, 33, 37, 41)
DFLY_NUM_DRAFT_LAYERS: int = 5
DFLY_DEFAULT_SPEC_TOKENS: int = 4

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


# ---------------------------------------------------------------------------
# Pure-Python PP stage & target-layer aliasing helpers
# ---------------------------------------------------------------------------

def validate_dfly_pp_stage_ownership(
    pp_layer_partition: Sequence[int],
    *,
    total_layers: int = 42,
    target_layers: Sequence[int] = DFLY_TARGET_LAYERS,
) -> tuple[int, tuple[int, ...]]:
    """Verify all DFly 2.1 target cache layers reside on the final PP stage.

    Returns ``(final_stage_idx, tuple(target_layers))`` on success.
    Raises ``ValueError`` if ``pp_layer_partition`` does not sum to
    ``total_layers`` or if any DFly target layer falls on an earlier PP stage.
    """
    part = tuple(int(x) for x in pp_layer_partition)
    if not part or any(x <= 0 for x in part):
        raise ValueError(f"Invalid PP layer partition {pp_layer_partition!r}")
    if sum(part) != int(total_layers):
        raise ValueError(
            f"PP layer partition {part} sums to {sum(part)}, expected {total_layers}"
        )
    final_stage = len(part) - 1
    final_start = sum(part[:-1])
    final_end = total_layers
    targets = tuple(int(x) for x in target_layers)
    missing = [lid for lid in targets if not (final_start <= lid < final_end)]
    if missing:
        raise ValueError(
            f"DFly 2.1 target cache layers {missing} are outside final PP stage "
            f"{final_stage} [{final_start}, {final_end}) for partition {part}. "
            f"Use VLLM_PP_LAYER_PARTITION=25,17 on 2x A100 80GB."
        )
    return final_stage, targets


def dfly_target_layer_map(
    target_attn_layer_names: Sequence[str],
    *,
    target_layers: Sequence[int] = DFLY_TARGET_LAYERS,
) -> dict[int, str]:
    """Map DFly draft layer index ``0..4`` -> target sparse attention layer name.

    Validates that every required target layer in ``target_layers``
    (``(25, 29, 33, 37, 41)``) is present in ``target_attn_layer_names``.
    """
    by_layer: dict[int, str] = {}
    for name in target_attn_layer_names:
        m = _LAYER_IDX_RE.search(name)
        if m is not None:
            by_layer[int(m.group(1))] = str(name)

    mapping: dict[int, str] = {}
    missing: list[int] = []
    for draft_idx, target_lid in enumerate(target_layers):
        tid = int(target_lid)
        if tid not in by_layer:
            missing.append(tid)
        else:
            mapping[draft_idx] = by_layer[tid]
    if missing:
        raise ValueError(
            f"DFly 2.1 target sparse attention layers missing from stage: {missing} "
            f"(available layer indices: {sorted(by_layer.keys())})"
        )
    return mapping


# ---------------------------------------------------------------------------
# vLLM DFly 2.1 SM80 attention backend & speculator integration
# ---------------------------------------------------------------------------

def _get_sink_classes():
    from .hy41_vllm_plugin import SinkAttention, SinkAttentionBackend

    return SinkAttention, SinkAttentionBackend


class DraftAttentionBackend:
    """SM80 BF16-KV sparse sink attention backend for DFly 2.1 draft layers."""

    @staticmethod
    def get_name() -> str:
        return "HY41_SM80_MLA_SPARSE_SINK_DRAFT"

    @staticmethod
    def get_impl_cls():
        return _make_draft_attention_cls()

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_hisparse(cls) -> bool:
        return False

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return capability.major == 8

    @classmethod
    def supports_combination(cls, head_size, dtype, kv_cache_dtype, *args, **kwargs):
        if kv_cache_dtype not in (None, "auto", "bfloat16"):
            return "DFly 2.1 on SM80 requires --kv-cache-dtype bfloat16 (or auto)"
        return None


_DRAFT_ATTN_CLS: type | None = None


def _make_draft_attention_cls() -> type:
    global _DRAFT_ATTN_CLS
    if _DRAFT_ATTN_CLS is not None:
        return _DRAFT_ATTN_CLS
    SinkAttention, _ = _get_sink_classes()

    class DraftAttention(SinkAttention):  # type: ignore[valid-type,misc]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # A drafting token's list holds up to 2,048 rows chosen by the target
            # followed by the draft block's own tokens; there may be a gap on short
            # prompts, so never slice topk_indices to `self.longest`.
            self.windowed = True

    _DRAFT_ATTN_CLS = DraftAttention
    return DraftAttention


class Fitq2Hy4DFlyConfig(_HYV4FlashDFlySpeculatorConfig):  # type: ignore[misc]
    """DFly 2.1 speculator config bridging unquantized BF16 draft layers to FITQ 2.0."""

    speculator_class = "hy41_sm80.hy4dfly.Fitq2Hy4DFlySpeculator"

    @classmethod
    def adapt_draft_model_config(cls, spec: Any) -> Any:
        target = spec.target_model_config
        draft = spec.draft_model_config
        if getattr(target, "quantization", None) != "fitq":
            parent = getattr(super(), "adapt_draft_model_config", None)
            return parent(spec) if parent is not None else None
        target.quantization = None
        draft.quantization = None
        try:
            parent = getattr(super(), "adapt_draft_model_config", None)
            if parent is not None:
                return parent(spec)
            return None
        finally:
            target.quantization = "fitq"


_DRAFT_BACKEND_CLS: type | None = None


def get_draft_attention_backend() -> type:
    """Return a real SinkAttentionBackend subclass for DFly 2.1 (inherits is_mla, etc.)."""
    global _DRAFT_BACKEND_CLS
    if _DRAFT_BACKEND_CLS is not None:
        return _DRAFT_BACKEND_CLS
    _, SinkAttentionBackend = _get_sink_classes()

    class _DraftAttentionBackend(SinkAttentionBackend):  # type: ignore[valid-type,misc]
        @staticmethod
        def get_name() -> str:
            return "HY41_SM80_MLA_SPARSE_SINK_DRAFT"

        @staticmethod
        def get_impl_cls():
            return _make_draft_attention_cls()

    _DRAFT_BACKEND_CLS = _DraftAttentionBackend
    return _DraftAttentionBackend


class Fitq2Hy4DFlySpeculator(_HYV4DFlySpeculator):  # type: ignore[misc]
    """DFly 2.1 speculator on SM80: binds DraftAttentionBackend and FITQ 2.0 lm_head."""

    def load_draft_model(self, target_model: Any, target_attn_layer_names: Sequence[str]):
        if _hy4_attention is None or get_target_lm_head is None or torch is None:
            raise RuntimeError("vLLM and PyTorch are required to load DFly 2.1 draft model")
        # Verify all 5 DFly target layers (25, 29, 33, 37, 41) are present on this stage.
        dfly_target_layer_map(target_attn_layer_names)

        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        head = get_target_lm_head(target_model, language_model)
        bare = head is not None and not hasattr(head, "weight")
        stock_backend_fn = _hy4_attention.get_attn_backend
        draft_backend = get_draft_attention_backend()
        _hy4_attention.get_attn_backend = lambda *args, **kwargs: draft_backend
        if bare:
            head.weight = torch.empty(0, dtype=self.dtype)
        try:
            draft = super().load_draft_model(target_model, target_attn_layer_names)
        finally:
            _hy4_attention.get_attn_backend = stock_backend_fn
            if bare:
                del head.weight
        no_dense_workspace(draft)
        return draft
