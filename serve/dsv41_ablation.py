# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Weightless runtime residual steering for DeepSeek-V4.1 on sm_80.

Supports two mutually exclusive modes (both CUDA-graph safe, zero checkpoint mutation,
DSpark MTP drafter untouched):

1. **CAST-ACE + L2-Norm + LiberShift (recommended, ``VLLM_DSV41_ABLATION_CAST_PATH``):**
   Applies layer-windowed, ReLU-gated affine steering directly on the replicated
   post-AllReduce mHC 4-stream residual ``[M, 4, 5120]`` at each hooked layer's entry:

     hbar = mean(residual, dim=1)                    # [M, 5120]
     g    = max(0.0, dot(hbar, r_l) - tau_l)         # scalar gate per token
     if g == 0:
       out = residual                                # bit-exact 0-ULP identity!
     else:
       gn  = min(g / delta_l, cap_l)
       z_s = h_s - (alpha_l * g) * r_l + (beta_l * gn) * a_l
       y_s = z_s * (||h_s||_2 / ||z_s||_2)           # L2 norm preservation

   Because ``residual`` is post-AllReduce and identical on TP0 and TP1, non-linear
   ReLU gating and L2-norm preservation remain mathematically identical across TP ranks
   with zero extra collective communication. Unhooked layers (e.g., L0-L15 and L33-L39)
   stay 100% pristine and retain ``ffn.defers_finalize``.

2. **Legacy unconditional rank-1 GGUF projection (``VLLM_DSV41_ABLATION_GGUF``):**
   Applies ``y = x - scale * (x . r) * r`` to hooked layers' attention and FFN outputs
   (optionally restricted via ``VLLM_DSV41_ABLATION_LAYERS``).

Also provides an opt-in diagnostic activation recorder (``VLLM_DSV41_ABLATION_CAPTURE_DIR``,
disabled unless set) to capture exact live post-AllReduce mHC mean residuals during
prefill and mid-``<think>`` decoding for fitting per-layer ``(r_l, tau_l, a_l)`` directly
on the quantized model.
"""
from __future__ import annotations

import logging
import os
from itertools import islice
from pathlib import Path

import torch

try:
    from .dsv41_ablation_spec import (
        DEFAULT_TENSOR_NAME,
        MHC_STREAMS,
        WIDTH,
        CastAceLayerParams,
        parse_cast_ace_bundle,
        parse_gguf_direction,
    )
except ImportError:
    from dsv41_ablation_spec import (
        DEFAULT_TENSOR_NAME,
        MHC_STREAMS,
        WIDTH,
        CastAceLayerParams,
        parse_cast_ace_bundle,
        parse_gguf_direction,
    )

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

    @triton.jit
    def _cast_ace_steer_mhc_kernel(
        X_ptr,
        R_ptr,
        A_ptr,
        Y_ptr,
        tau,
        alpha,
        beta,
        delta,
        cap,
        PRESERVE_NORM: tl.constexpr,
        WIDTH_C: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused CAST-ACE + L2-norm + LiberShift kernel over [M, 4, 5120] mHC residual.

        Exact 0-ULP bit-identity when ReLU gate g = max(0, hbar . r - tau) == 0.
        """
        tok = tl.program_id(0)
        i = tl.arange(0, BLOCK)
        mask = i < WIDTH_C
        base = tok * (4 * WIDTH_C)

        h0_raw = tl.load(X_ptr + base + 0 * WIDTH_C + i, mask=mask, other=0.0)
        h1_raw = tl.load(X_ptr + base + 1 * WIDTH_C + i, mask=mask, other=0.0)
        h2_raw = tl.load(X_ptr + base + 2 * WIDTH_C + i, mask=mask, other=0.0)
        h3_raw = tl.load(X_ptr + base + 3 * WIDTH_C + i, mask=mask, other=0.0)

        h0 = h0_raw.to(tl.float32)
        h1 = h1_raw.to(tl.float32)
        h2 = h2_raw.to(tl.float32)
        h3 = h3_raw.to(tl.float32)

        r = tl.load(R_ptr + i, mask=mask, other=0.0)
        hbar = 0.25 * (h0 + h1 + h2 + h3)
        proj = tl.sum(hbar * r, axis=0)
        g = tl.maximum(0.0, proj - tau)

        if g <= 0.0:
            tl.store(Y_ptr + base + 0 * WIDTH_C + i, h0_raw, mask=mask)
            tl.store(Y_ptr + base + 1 * WIDTH_C + i, h1_raw, mask=mask)
            tl.store(Y_ptr + base + 2 * WIDTH_C + i, h2_raw, mask=mask)
            tl.store(Y_ptr + base + 3 * WIDTH_C + i, h3_raw, mask=mask)
        else:
            w = tl.minimum(g / delta, cap)
            a_vec = tl.load(A_ptr + i, mask=mask, other=0.0)
            shift = (-alpha * w * proj) * r + (beta * w) * a_vec

            z0 = h0 + shift
            z1 = h1 + shift
            z2 = h2 + shift
            z3 = h3 + shift

            if PRESERVE_NORM:
                nh0 = tl.sqrt(tl.sum(h0 * h0, axis=0) + 1e-12)
                nz0 = tl.sqrt(tl.sum(z0 * z0, axis=0) + 1e-12)
                z0 = z0 * (nh0 / nz0)

                nh1 = tl.sqrt(tl.sum(h1 * h1, axis=0) + 1e-12)
                nz1 = tl.sqrt(tl.sum(z1 * z1, axis=0) + 1e-12)
                z1 = z1 * (nh1 / nz1)

                nh2 = tl.sqrt(tl.sum(h2 * h2, axis=0) + 1e-12)
                nz2 = tl.sqrt(tl.sum(z2 * z2, axis=0) + 1e-12)
                z2 = z2 * (nh2 / nz2)

                nh3 = tl.sqrt(tl.sum(h3 * h3, axis=0) + 1e-12)
                nz3 = tl.sqrt(tl.sum(z3 * z3, axis=0) + 1e-12)
                z3 = z3 * (nh3 / nz3)

            tl.store(Y_ptr + base + 0 * WIDTH_C + i, z0.to(h0_raw.dtype), mask=mask)
            tl.store(Y_ptr + base + 1 * WIDTH_C + i, z1.to(h1_raw.dtype), mask=mask)
            tl.store(Y_ptr + base + 2 * WIDTH_C + i, z2.to(h2_raw.dtype), mask=mask)
            tl.store(Y_ptr + base + 3 * WIDTH_C + i, z3.to(h3_raw.dtype), mask=mask)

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


@torch.library.custom_op("dsv41_residual_ablation::cast_ace_steer", mutates_args=())
def cast_ace_steer(
    residual: torch.Tensor,
    r: torch.Tensor,
    a: torch.Tensor,
    tau: float,
    alpha: float,
    beta: float,
    delta: float,
    cap: float,
    preserve_norm: bool,
) -> torch.Tensor:
    if residual.ndim != 3 or residual.shape[1] != MHC_STREAMS or residual.shape[2] != WIDTH:
        raise ValueError(
            f"dsv41 cast_ace_steer expects [M, {MHC_STREAMS}, {WIDTH}], got {tuple(residual.shape)}"
        )
    if r.shape != (WIDTH,) or r.dtype != torch.float32 or residual.device != r.device:
        raise ValueError(
            f"dsv41 cast_ace_steer r mismatch: r={tuple(r.shape)}/{r.dtype}/{r.device} vs {residual.device}"
        )
    if a.shape != (WIDTH,) or a.dtype != torch.float32 or residual.device != a.device:
        raise ValueError(
            f"dsv41 cast_ace_steer a mismatch: a={tuple(a.shape)}/{a.dtype}/{a.device} vs {residual.device}"
        )
    if residual.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"dsv41 cast_ace_steer requires floating tensor, got {residual.dtype}")

    x_contig = residual.contiguous()
    m_tokens = x_contig.shape[0]
    if m_tokens == 0:
        return torch.empty_like(x_contig)

    if x_contig.is_cuda and _HAS_TRITON:
        y = torch.empty_like(x_contig)
        with torch.cuda.device(x_contig.device):
            _cast_ace_steer_mhc_kernel[(m_tokens,)](
                x_contig,
                r,
                a,
                y,
                float(tau),
                float(alpha),
                float(beta),
                float(delta),
                float(cap),
                PRESERVE_NORM=bool(preserve_norm),
                WIDTH_C=WIDTH,
                BLOCK=8192,
                num_warps=8,
            )
        return y

    # CPU / fallback path (exact 0-ULP identity when g == 0)
    xf = x_contig.float()
    hbar = xf.mean(dim=1)
    proj = torch.matmul(hbar, r)
    g = torch.clamp(proj - float(tau), min=0.0)
    active = g > 0.0
    if not bool(active.any()):
        return x_contig.clone()
    out = x_contig.clone()
    proj_act = proj[active]
    w_act = torch.clamp(g[active] / float(delta), max=float(cap))
    shift = (-float(alpha) * w_act * proj_act).unsqueeze(-1) * r + (float(beta) * w_act).unsqueeze(-1) * a
    h_act = xf[active]
    z_act = h_act + shift.unsqueeze(1)
    if preserve_norm:
        nh = torch.sqrt((h_act * h_act).sum(dim=-1, keepdim=True) + 1e-12)
        nz = torch.sqrt((z_act * z_act).sum(dim=-1, keepdim=True) + 1e-12)
        z_act = z_act * (nh / nz)
    out[active] = z_act.to(x_contig.dtype)
    return out


@cast_ace_steer.register_fake
def _cast_ace_steer_fake(
    residual: torch.Tensor,
    r: torch.Tensor,
    a: torch.Tensor,
    tau: float,
    alpha: float,
    beta: float,
    delta: float,
    cap: float,
    preserve_norm: bool,
) -> torch.Tensor:
    return torch.empty_like(residual, memory_format=torch.contiguous_format)


def parse_ablation_layers(spec: str) -> set[int] | None:
    """Parse optional ``VLLM_DSV41_ABLATION_LAYERS`` filter (e.g. ``'16:32'`` or ``'18-30,35'``).

    Returns ``None`` when unset or ``'all'`` (meaning hook all decoder layers).
    Ranges ``a:b`` or ``a-b`` are inclusive on both ends.
    """
    raw = spec.strip().lower()
    if not raw or raw == "all":
        return None
    layers: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        sep = ":" if ":" in tok else ("-" if "-" in tok else "")
        if sep:
            lo_s, hi_s = tok.split(sep, 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid VLLM_DSV41_ABLATION_LAYERS range: {tok!r}")
            layers.update(range(lo, hi + 1))
        else:
            idx = int(tok)
            if idx < 0:
                raise ValueError(f"Invalid VLLM_DSV41_ABLATION_LAYERS index: {tok!r}")
            layers.add(idx)
    if not layers:
        raise ValueError(f"Empty VLLM_DSV41_ABLATION_LAYERS spec: {spec!r}")
    return layers


def configured_ablation(
    device: torch.device,
) -> tuple[torch.Tensor, float, dict[str, object]] | None:
    """Return legacy (direction_fp32_on_device, scale, metadata) if GGUF env set, else None."""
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


def configured_cast_ace(
    device: torch.device,
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor, tuple[float, float, float, float, float, bool]]], dict[str, object]] | None:
    """Return per-layer CAST-ACE tensors + params if ``VLLM_DSV41_ABLATION_CAST_PATH`` is set."""
    cast_path = os.environ.get("VLLM_DSV41_ABLATION_CAST_PATH", "").strip()
    if not cast_path:
        return None
    expected_sha = os.environ.get("VLLM_DSV41_ABLATION_CAST_SHA256", "").strip()
    if expected_sha.lower() in ("none", "skip"):
        expected_sha = ""
    layers_map, meta = parse_cast_ace_bundle(cast_path, expected_sha256=expected_sha or None)
    alpha_scale = float(os.environ.get("VLLM_DSV41_ABLATION_ALPHA_SCALE", "1.0"))
    beta_scale = float(os.environ.get("VLLM_DSV41_ABLATION_BETA_SCALE", "1.0"))
    tau_offset = float(os.environ.get("VLLM_DSV41_ABLATION_TAU_OFFSET", "0.0"))
    pnorm_env = os.environ.get("VLLM_DSV41_ABLATION_PRESERVE_NORM", "").strip().lower()

    out: dict[int, tuple[torch.Tensor, torch.Tensor, tuple[float, float, float, float, float, bool]]] = {}
    for lid, lp in layers_map.items():
        r_t = torch.tensor(lp.r, dtype=torch.float32, device=device)
        a_t = torch.tensor(lp.a, dtype=torch.float32, device=device)
        pnorm = lp.preserve_norm
        if pnorm_env in ("0", "false", "off"):
            pnorm = False
        elif pnorm_env in ("1", "true", "on"):
            pnorm = True
        params = (
            float(lp.tau + tau_offset),
            float(lp.alpha * alpha_scale),
            float(lp.beta * beta_scale),
            float(lp.delta),
            float(lp.cap),
            bool(pnorm),
        )
        out[lid] = (r_t, a_t, params)
    return out, meta


class _ResidualCaptureSession:
    """Opt-in TP0 activation recorder for fitting CAST-ACE on live mid-<think> states.

    Active ONLY when ``VLLM_DSV41_ABLATION_CAPTURE_DIR`` is explicitly set during
    calibration runs (``DSPARK_K=0``, ``--enforce-eager``, sequential ``c=1``).
    Detects request boundaries on prefill (``M > 1``) and saves exact post-AllReduce
    mHC mean residuals ``[5120]`` at configured decode offsets (default ``0,32,64,128``)
    plus sampled intermediate steps for accurate benign quantile calibration.
    """

    def __init__(self, out_dir: Path, layer_ids: list[int], capture_steps: set[int]) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.layer_ids = sorted(layer_ids)
        self.first_layer = self.layer_ids[0]
        self.capture_steps = set(capture_steps)
        self.req_idx = -1
        self.step = -1
        self.buf: dict[tuple[int, int], torch.Tensor] = {}  # (step, layer_id) -> fp16[5120]
        self.all_steps_seen = 0

    def _flush_current(self, clear: bool = False) -> None:
        if self.req_idx < 0 or not self.buf:
            if clear:
                self.buf.clear()
            return
        # Save as compact per-request .pt (only written during offline calibration)
        steps_present = sorted({s for s, _ in self.buf})
        payload: dict[str, object] = {
            "req_idx": self.req_idx,
            "layer_ids": self.layer_ids,
            "total_steps": self.step + 1,
            "steps": steps_present,
            "tensors": {},
        }
        tensors_dict: dict[str, torch.Tensor] = {}
        for s in steps_present:
            rows = [self.buf[(s, lid)] for lid in self.layer_ids if (s, lid) in self.buf]
            if len(rows) == len(self.layer_ids):
                tensors_dict[str(s)] = torch.stack(rows, dim=0)  # [n_layers, 5120] fp16
        if tensors_dict:
            payload["tensors"] = tensors_dict
            dst = self.out_dir / f"req_{self.req_idx:04d}.pt"
            tmp = self.out_dir / f".req_{self.req_idx:04d}.tmp.pt"
            torch.save(payload, tmp)
            os.replace(tmp, dst)
        if clear:
            self.buf.clear()

    def make_hook(self, layer_idx: int):
        def _hook(residual: torch.Tensor) -> None:
            m = int(residual.shape[0])
            if layer_idx == self.first_layer:
                if m > 1:
                    self._flush_current(clear=True)
                    self.req_idx += 1
                    self.step = 0
                else:
                    if self.req_idx < 0:
                        return
                    self.step += 1
            if self.req_idx < 0:
                return
            want = self.step in self.capture_steps or (
                self.step > 0 and self.step % 16 == 0 and self.step <= 144
            )
            if want:
                # Last token of prefill (m > 1) or current decode token (m == 1)
                vec = residual[-1].float().mean(dim=0).to(dtype=torch.float16, device="cpu")
                self.buf[(self.step, layer_idx)] = vec
                if layer_idx == self.layer_ids[-1]:
                    self._flush_current(clear=False)

        return _hook


def install_ablation_on_model(model: torch.nn.Module, pp_missing_cls: type) -> int:
    """Attach configured runtime steering or diagnostic capture to target layers only."""
    cast_path = os.environ.get("VLLM_DSV41_ABLATION_CAST_PATH", "").strip()
    gguf_path = os.environ.get("VLLM_DSV41_ABLATION_GGUF", "").strip()
    capture_dir = os.environ.get("VLLM_DSV41_ABLATION_CAPTURE_DIR", "").strip()
    if not (cast_path or gguf_path or capture_dir):
        return 0

    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device.type == "cuda":
        ab_dev = first_param.device
    elif torch.cuda.is_available():
        ab_dev = torch.device("cuda", torch.cuda.current_device())
    else:
        ab_dev = torch.device("cpu")

    layers_spec = os.environ.get("VLLM_DSV41_ABLATION_LAYERS", "").strip()
    allowed_layers = parse_ablation_layers(layers_spec)

    # Diagnostic activation capture mode (TP0 only; never active in production)
    if capture_dir:
        cap_layers = sorted(
            allowed_layers if allowed_layers is not None else set(range(12, 36))
        )
        # Skip Engram layers (1, 14) so we never interfere with Engram staging
        engram_ids = set(getattr(getattr(model, "config", None), "engram_layer_ids", ()) or ())
        cap_layers = [lid for lid in cap_layers if lid not in engram_ids]
        is_rank0 = (ab_dev.type != "cuda") or (ab_dev.index in (None, 0))
        if is_rank0 and cap_layers:
            steps_raw = os.environ.get("VLLM_DSV41_ABLATION_CAPTURE_STEPS", "0,32,64,128")
            cap_steps = {int(x.strip()) for x in steps_raw.split(",") if x.strip()}
            session = _ResidualCaptureSession(Path(capture_dir), cap_layers, cap_steps)
            model._ablation_capture_session = session
            for lid in cap_layers:
                if model.start_layer <= lid < model.end_layer:
                    layer = model.layers[lid]
                    if not isinstance(layer, pp_missing_cls):
                        layer._ablation_capture_hook = session.make_hook(lid)
                        if lid - 1 >= model.start_layer:
                            prev = model.layers[lid - 1]
                            if not isinstance(prev, pp_missing_cls):
                                prev._ablation_prev_forces_finalize = True
            logger.info(
                "DeepSeek-V4.1 FITQ2 residual capture active on rank0: dir=%s layers=%d [%d..%d] steps=%s",
                capture_dir,
                len(cap_layers),
                cap_layers[0],
                cap_layers[-1],
                sorted(cap_steps),
            )
        else:
            # Non-rank0 still forces finalize on prev layers so TP0/TP1 control flow matches identically
            for lid in cap_layers:
                if model.start_layer <= lid < model.end_layer:
                    layer = model.layers[lid]
                    if not isinstance(layer, pp_missing_cls):
                        layer._ablation_capture_hook = lambda _res: None
                        if lid - 1 >= model.start_layer:
                            prev = model.layers[lid - 1]
                            if not isinstance(prev, pp_missing_cls):
                                prev._ablation_prev_forces_finalize = True
        if not (cast_path or gguf_path):
            return len(cap_layers)

    # Mode 1: Layer-windowed, ReLU-gated CAST-ACE + L2-norm + LiberShift
    if cast_path:
        cfg_cast = configured_cast_ace(ab_dev)
        if cfg_cast is None:
            return 0
        layer_cfgs, meta = cfg_cast
        engram_ids = set(getattr(getattr(model, "config", None), "engram_layer_ids", ()) or ())
        n_hooked = 0
        hooked_indices: list[int] = []
        for layer_idx, layer in enumerate(
            islice(model.layers, model.start_layer, model.end_layer),
            start=model.start_layer,
        ):
            if isinstance(layer, pp_missing_cls):
                continue
            if layer_idx not in layer_cfgs:
                continue
            if allowed_layers is not None and layer_idx not in allowed_layers:
                continue
            if layer_idx in engram_ids:
                raise ValueError(
                    f"CAST-ACE layer {layer_idx} collides with Engram layer_ids={sorted(engram_ids)}"
                )
            r_t, a_t, params = layer_cfgs[layer_idx]
            for bname in ("_ablation_cast_r", "_ablation_cast_a"):
                if bname in layer.__dict__:
                    del layer.__dict__[bname]
            layer.register_buffer("_ablation_cast_r", r_t, persistent=False)
            layer.register_buffer("_ablation_cast_a", a_t, persistent=False)
            layer._ablation_cast_params = params
            if layer_idx - 1 >= model.start_layer:
                prev = model.layers[layer_idx - 1]
                if not isinstance(prev, pp_missing_cls):
                    prev._ablation_prev_forces_finalize = True
            n_hooked += 1
            hooked_indices.append(layer_idx)
        layer_desc = (
            f"{n_hooked} [{hooked_indices[0]}..{hooked_indices[-1]}]"
            if hooked_indices
            else "0"
        )
        logger.info(
            "DeepSeek-V4.1 FITQ2 CAST-ACE runtime steering active: sha256=%s "
            "device=%s layers=%s alpha_scale=%s beta_scale=%s tau_offset=%s drafter=untouched",
            meta.get("_sha256", "?"),
            ab_dev,
            layer_desc,
            os.environ.get("VLLM_DSV41_ABLATION_ALPHA_SCALE", "1.0"),
            os.environ.get("VLLM_DSV41_ABLATION_BETA_SCALE", "1.0"),
            os.environ.get("VLLM_DSV41_ABLATION_TAU_OFFSET", "0.0"),
        )
        return n_hooked

    # Mode 2: Legacy unconditional rank-1 GGUF projection
    cfg = configured_ablation(ab_dev)
    if cfg is None:
        return 0
    ab_dir, ab_scale, ab_meta = cfg
    n_hooked = 0
    hooked_indices = []
    for layer_idx, layer in enumerate(
        islice(model.layers, model.start_layer, model.end_layer),
        start=model.start_layer,
    ):
        if isinstance(layer, pp_missing_cls):
            continue
        if allowed_layers is not None and layer_idx not in allowed_layers:
            continue
        if "_ablation_direction" in layer.__dict__:
            del layer.__dict__["_ablation_direction"]
        layer.register_buffer("_ablation_direction", ab_dir, persistent=False)
        layer._ablation_scale = ab_scale
        n_hooked += 1
        hooked_indices.append(layer_idx)
    layer_desc = (
        f"{n_hooked} [{hooked_indices[0]}..{hooked_indices[-1]}]"
        if hooked_indices and allowed_layers is not None
        else str(n_hooked)
    )
    logger.info(
        "DeepSeek-V4.1 FITQ2 runtime abliteration active: %s "
        "(sha256=%s, scale=%.3f, device=%s, layers=%s, drafter=untouched)",
        ab_meta.get("general.name", "L25"),
        ab_meta.get("_sha256", "?"),
        ab_scale,
        ab_dev,
        layer_desc,
    )
    return n_hooked
