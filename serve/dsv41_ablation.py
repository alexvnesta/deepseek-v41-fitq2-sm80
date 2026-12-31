# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Out-of-place rank-1 orthogonal residual projection for DeepSeek-V4.1 on sm_80.

Applies y = x - scale * (x . r) * r to every target layer's attention and FFN/MoE
outputs before mHC residual fusion, leaving checkpoint weights, KV caches, Engram
tables, LM head, and the DSpark MTP drafter completely untouched.

Because rank-1 orthogonal projection is linear in x, applying it before TP=2
mHC AllReduce (P(x0 + x1) = P(x0) + P(x1)) is mathematically equivalent to
projecting post-AllReduce with zero extra collective communication.

Activated only when VLLM_DSV41_ABLATION_GGUF is set to a validated GGUF path.
"""
from __future__ import annotations

import logging
import os
from itertools import islice

import torch

try:
    from .dsv41_ablation_spec import DEFAULT_TENSOR_NAME, WIDTH, parse_gguf_direction
except ImportError:
    from dsv41_ablation_spec import DEFAULT_TENSOR_NAME, WIDTH, parse_gguf_direction

logger = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _project_5120_kernel(
        X_ptr,
        R_ptr,
        Y_ptr,
        scale,
        WIDTH_C: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        mask = i < WIDTH_C
        x = tl.load(X_ptr + row * WIDTH_C + i, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + i, mask=mask, other=0.0)
        dot = tl.sum(x * r, axis=0)
        y = x - (scale * dot) * r
        tl.store(Y_ptr + row * WIDTH_C + i, y, mask=mask)

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


@torch.library.custom_op("dsv41_residual_ablation::project", mutates_args=())
def project(x: torch.Tensor, r: torch.Tensor, scale: float) -> torch.Tensor:
    if x.ndim not in (2, 3) or x.shape[-1] != WIDTH:
        raise ValueError(f"dsv41 ablation expects [..., {WIDTH}], got {tuple(x.shape)}")
    if r.shape != (WIDTH,) or r.dtype != torch.float32 or x.device != r.device:
        raise ValueError(
            f"dsv41 ablation direction mismatch: r={tuple(r.shape)}/{r.dtype}/{r.device} vs x={x.device}"
        )
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"dsv41 ablation requires floating tensor, got {x.dtype}")

    x_contig = x.contiguous()
    if x_contig.numel() == 0:
        return torch.empty_like(x_contig)

    if x_contig.is_cuda and _HAS_TRITON:
        y = torch.empty_like(x_contig)
        n_rows = x_contig.numel() // WIDTH
        with torch.cuda.device(x_contig.device):
            _project_5120_kernel[(n_rows,)](
                x_contig,
                r,
                y,
                float(scale),
                WIDTH_C=WIDTH,
                BLOCK=8192,
                num_warps=8,
            )
        return y

    xf = x_contig.float()
    dot = torch.matmul(xf, r)
    yf = xf - (float(scale) * dot).unsqueeze(-1) * r
    return yf.to(x_contig.dtype).contiguous()


@project.register_fake
def _project_fake(x: torch.Tensor, r: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def configured_ablation(
    device: torch.device,
) -> tuple[torch.Tensor, float, dict[str, object]] | None:
    """Return (direction_fp32_on_device, scale, metadata) if enabled via env, else None."""
    gguf_path = os.environ.get("VLLM_DSV41_ABLATION_GGUF", "").strip()
    if not gguf_path:
        return None
    expected_sha = os.environ.get("VLLM_DSV41_ABLATION_SHA256", "").strip()
    if expected_sha.lower() in ("none", "skip"):
        expected_sha = ""
    tensor_name = os.environ.get("VLLM_DSV41_ABLATION_TENSOR", DEFAULT_TENSOR_NAME).strip()
    scale = float(os.environ.get("VLLM_DSV41_ABLATION_SCALE", "1.0"))
    values, meta = parse_gguf_direction(
        gguf_path,
        expected_sha256=expected_sha or None,
        tensor_name=tensor_name,
    )
    direction = torch.tensor(values, dtype=torch.float32, device=device)
    return direction, scale, meta


def install_ablation_on_model(model: torch.nn.Module, pp_missing_cls: type) -> int:
    """Attach configured runtime abliteration to target decoder layers only (drafter untouched)."""
    if not os.environ.get("VLLM_DSV41_ABLATION_GGUF", "").strip():
        return 0
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device.type == "cuda":
        ab_dev = first_param.device
    elif torch.cuda.is_available():
        ab_dev = torch.device("cuda", torch.cuda.current_device())
    else:
        ab_dev = torch.device("cpu")
    cfg = configured_ablation(ab_dev)
    if cfg is None:
        return 0
    ab_dir, ab_scale, ab_meta = cfg
    n_hooked = 0
    for layer in islice(model.layers, model.start_layer, model.end_layer):
        if not isinstance(layer, pp_missing_cls):
            if "_ablation_direction" in layer.__dict__:
                del layer.__dict__["_ablation_direction"]
            layer.register_buffer("_ablation_direction", ab_dir, persistent=False)
            layer._ablation_scale = ab_scale
            n_hooked += 1
    logger.info(
        "DeepSeek-V4.1 FITQ2 runtime abliteration active: %s "
        "(sha256=%s, scale=%.3f, device=%s, layers=%d, drafter=untouched)",
        ab_meta.get("general.name", "L25"),
        ab_meta.get("_sha256", "?"),
        ab_scale,
        ab_dev,
        n_hooked,
    )
    return n_hooked
