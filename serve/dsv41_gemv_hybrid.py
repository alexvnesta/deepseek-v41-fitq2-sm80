# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Marlin + FP8 GEMV hybrid for dense MXFP8 linears on SM80 (`-sw4` item S2).

With `VLLM_DSV41_SM80_MXFP8_MODE=marlin` (production) every dense MXFP8 linear except
`wo_a` runs on Marlin W8A16 at every size. The image also ships an FP8 GEMV kernel for
steps of a few rows (`specialized_decode/ampere/gemv.py`, used by the `stock` mode next to
a BF16 copy of every weight). This module gives selected layers both: Marlin as shipped,
and the GEMV on a packed copy of the FP8 weight for steps of at most
`VLLM_DSV41_SM80_GEMV_MAX_ROWS` rows. The packed copy costs N x K bytes per layer.

  VLLM_DSV41_SM80_GEMV_LAYERS=<a,b,...>   layer name suffixes, e.g. `fused_wqa_wkv,down_proj`
                                          (a suffix matches a whole dotted tail of the
                                          layer prefix: `wq_b` matches `...attn.wq_b` and
                                          `...indexer.wq_b`; `indexer.wq_b` only the
                                          latter). Unset or empty: off, nothing changes.
  VLLM_DSV41_SM80_GEMV_MAX_ROWS=24        largest step on the GEMV (at most 48)

The gate of a call is the one the shipped `DecodeGemvMxfp8LinearKernel` uses; every other
call goes to Marlin unchanged. A selected layer the GEMV cannot take (shape, scales, or a
kernel other than Marlin) stays on its shipped kernel and is logged.

Numerics: the GEMV decodes the weights exactly and accumulates in FP32 like Marlin; the
order of the sums differs, so outputs agree to rounding, not bit for bit.
"""

from __future__ import annotations

import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

LAYERS = tuple(
    t.strip().strip(".")
    for t in os.environ.get("VLLM_DSV41_SM80_GEMV_LAYERS", "").split(",")
    if t.strip().strip(".")
)
MAX_ROWS = int(os.environ.get("VLLM_DSV41_SM80_GEMV_MAX_ROWS", "").strip() or 24)
if not 1 <= MAX_ROWS <= 48:
    raise ValueError(f"VLLM_DSV41_SM80_GEMV_MAX_ROWS={MAX_ROWS} is outside 1..48")

_stats = {"layers": 0, "refused": 0, "packed_bytes": 0}
_warmed: set[tuple] = set()


def selected(prefix: str) -> bool:
    """Whether `VLLM_DSV41_SM80_GEMV_LAYERS` names the layer with this prefix."""
    return any(prefix == t or prefix.endswith("." + t) for t in LAYERS)


def _warmup(blocks: torch.Tensor, factors: torch.Tensor, counters: torch.Tensor, k: int) -> None:
    """Compile every GEMV variant a step of 1..MAX_ROWS rows can ask for, once per weight
    shape and device, at load (before any CUDA graph capture)."""
    from .specialized_decode.ampere.gemv import TILE_ROWS, X_TILE, default_config, mxfp8_gemv

    n = blocks.shape[0] * TILE_ROWS
    seen = set()
    for rows in range(1, MAX_ROWS + 1):
        variant = ((rows + X_TILE - 1) // X_TILE, default_config(n, k, rows, blocks.device))
        key = (blocks.device, n, k, *variant)
        if key in _warmed or variant in seen:
            continue
        seen.add(variant)
        _warmed.add(key)
        x = torch.zeros(rows, k, dtype=torch.bfloat16, device=blocks.device)
        mxfp8_gemv(x, blocks, factors, counters=counters)
    if seen:
        torch.cuda.synchronize(blocks.device)


@functools.cache
def _hybrid_kernel_cls(base: type) -> type:
    from .quantization import pack_for_gemv
    from .specialized_decode.ampere.gemv import mxfp8_gemv

    class GemvHybridMxfp8LinearKernel(base):  # type: ignore[misc, valid-type]
        """The shipped kernel, and the FP8 GEMV on a packed copy of the FP8 weights for
        decode steps of at most MAX_ROWS rows."""

        # Packed weights, scale factors and the layer's own ticket counters, or None.
        gemv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        dsv41_prefix: str = ""

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight, scales = layer.weight.data, layer.weight_scale.data
            packed = None
            if weight.ndim == 2 and weight.element_size() == 1 and scales.ndim == 2:
                # From the FP8 weight as loaded, before the shipped kernel repacks it.
                packed = pack_for_gemv(weight, scales)
            k = weight.shape[-1]
            super().process_weights_after_loading(layer)
            if self.gemv is not None:
                # A weight reload: captured CUDA graphs read the first copy by address.
                if packed is None:
                    raise RuntimeError("reloaded MXFP8 weights no longer fit the FP8 GEMV")
                self.gemv[0].copy_(packed[0])
                self.gemv[1].copy_(packed[1])
                return
            if packed is None:
                _stats["refused"] += 1
                logger.warning(
                    "VLLM_DSV41_SM80_GEMV_LAYERS: %s stays on %s only (the FP8 GEMV cannot "
                    "take a %s weight %s)",
                    self.dsv41_prefix, base.__name__, weight.dtype, list(weight.shape),
                )
                return
            blocks, factors = packed
            counters = torch.zeros(blocks.shape[0], dtype=torch.int32, device=blocks.device)
            _warmup(blocks, factors, counters, k)
            self.gemv = (blocks, factors, counters)
            _stats["layers"] += 1
            _stats["packed_bytes"] += blocks.numel() + 4 * factors.numel() + 4 * counters.numel()
            # One line per layer kind and shape (info_once keys on the formatted arguments).
            logger.info_once(
                "DeepSeek-V4.1 SM80: %s plus the FP8 GEMV up to %d rows on %s [%d, %d] "
                "(VLLM_DSV41_SM80_GEMV_LAYERS=%s; packed copy %.1f MiB per layer)",
                base.__name__, MAX_ROWS, self.dsv41_prefix.rsplit(".", 1)[-1],
                blocks.shape[0] * 16, k, ",".join(LAYERS), blocks.numel() / 2**20,
            )

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            gemv = self.gemv
            if (
                gemv is not None
                and bias is None
                and x.dim() == 2
                and 0 < x.shape[0] <= MAX_ROWS
                and x.dtype == torch.bfloat16
                and x.stride(1) == 1
                and x.stride(0) % 8 == 0
                and x.data_ptr() % 16 == 0
            ):
                return mxfp8_gemv(x, gemv[0], gemv[1], counters=gemv[2])
            return super().apply_weights(layer, x, bias)

    return GemvHybridMxfp8LinearKernel


@functools.cache
def _method_cls() -> type:
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

    class GemvHybridMxfp8LinearMethod(ModelOptLinearMethod):
        """`ModelOptLinearMethod` whose Marlin MXFP8 kernel also holds the FP8 GEMV."""

        dsv41_prefix: str = ""

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            kernel = self.kernel
            if type(kernel) is not MarlinMxfp8LinearKernel:
                _stats["refused"] += 1
                logger.warning(
                    "VLLM_DSV41_SM80_GEMV_LAYERS: %s runs on %s, not Marlin MXFP8; left as "
                    "shipped", self.dsv41_prefix, type(kernel).__name__,
                )
                return
            # Same object and state, with the two methods above in front of Marlin's.
            kernel.__class__ = _hybrid_kernel_cls(type(kernel))
            kernel.dsv41_prefix = self.dsv41_prefix

    return GemvHybridMxfp8LinearMethod


def method_factory(prefix: str):
    """What `mxfp8_linear_method_cls` returns for a selected layer: called like the
    method class, it builds the hybrid method for the layer with this prefix."""
    cls = _method_cls()

    def make(*args, **kwargs):
        method = cls(*args, **kwargs)
        method.dsv41_prefix = prefix
        return method

    return make
