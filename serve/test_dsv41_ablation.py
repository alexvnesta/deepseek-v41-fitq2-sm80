#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Unit + optional GPU/CUDA-graph parity test for DeepSeek-V4.1 runtime weightless abliteration."""
from __future__ import annotations

import math
import os
import struct
import tempfile
from pathlib import Path

import torch

from dsv41_ablation import (
    cast_ace_steer,
    install_ablation_on_model,
    parse_ablation_layers,
    project,
)
from dsv41_ablation_spec import (
    MHC_STREAMS,
    WIDTH,
    CastAceLayerParams,
    cast_ace_steer_reference,
    parse_cast_ace_bundle,
    parse_gguf_direction,
    project_reference,
    save_cast_ace_bundle,
)


def _write_test_gguf(path: Path, values: list[float], tensor_name: str = "direction.1") -> None:
    assert len(values) == WIDTH
    buf = bytearray()
    buf += struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
    # 1 metadata KV: general.name = "test-L25"
    key = b"general.name"
    val = b"test-L25"
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)  # string
    buf += struct.pack("<Q", len(val)) + val
    # 1 tensor header
    tname = tensor_name.encode("utf-8")
    buf += struct.pack("<Q", len(tname)) + tname
    buf += struct.pack("<I", 1)  # ndims
    buf += struct.pack("<Q", WIDTH)
    buf += struct.pack("<IQ", 0, 0)  # FP32, offset 0
    while len(buf) % 32 != 0:
        buf.append(0)
    buf += struct.pack(f"<{WIDTH}f", *values)
    path.write_bytes(bytes(buf))


def test_cpu_spec_and_linearity() -> None:
    gen = torch.Generator().manual_seed(42)
    r = torch.randn(WIDTH, generator=gen, dtype=torch.float32)
    r = r / r.norm()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dir.gguf"
        _write_test_gguf(p, r.tolist())
        vals, meta = parse_gguf_direction(p)
        assert len(vals) == WIDTH
        assert meta["general.name"] == "test-L25"
        assert abs(meta["_norm"] - 1.0) < 1e-5

        # Verify install_ablation_on_model works on pre-registered buffer layers and skips PPMissing
        class _DummyMissing(torch.nn.Module):
            pass

        class _DummyLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("_ablation_direction", None, persistent=False)
                self._ablation_scale = 1.0

        class _DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.layers = torch.nn.ModuleList([_DummyLayer(), _DummyMissing(), _DummyLayer()])
                self.start_layer = 0
                self.end_layer = 3

        os.environ["VLLM_DSV41_ABLATION_GGUF"] = str(p)
        os.environ["VLLM_DSV41_ABLATION_SCALE"] = "1.375"
        try:
            dm = _DummyModel()
            assert install_ablation_on_model(dm, _DummyMissing) == 2
            assert dm.layers[0]._ablation_direction is not None
            assert dm.layers[0]._ablation_scale == 1.375
            assert "_ablation_direction" not in dm.layers[0].state_dict()

            assert parse_ablation_layers("") is None
            assert parse_ablation_layers("all") is None
            assert parse_ablation_layers("16:18") == {16, 17, 18}
            assert parse_ablation_layers("2,5-6") == {2, 5, 6}

            os.environ["VLLM_DSV41_ABLATION_LAYERS"] = "2:2"
            dm2 = _DummyModel()
            assert install_ablation_on_model(dm2, _DummyMissing) == 1
            assert dm2.layers[0]._ablation_direction is None
            assert dm2.layers[2]._ablation_direction is not None
        finally:
            os.environ.pop("VLLM_DSV41_ABLATION_GGUF", None)
            os.environ.pop("VLLM_DSV41_ABLATION_SCALE", None)
            os.environ.pop("VLLM_DSV41_ABLATION_LAYERS", None)

    x0 = torch.randn(6, WIDTH, generator=gen, dtype=torch.float32)
    x1 = torch.randn(6, WIDTH, generator=gen, dtype=torch.float32)
    scale = 1.375

    ref = torch.tensor(project_reference((x0 + x1).tolist(), r.tolist(), scale), dtype=torch.float32)
    y_sum = torch.ops.dsv41_residual_ablation.project(x0 + x1, r, scale)
    y_split = torch.ops.dsv41_residual_ablation.project(x0, r, scale) + torch.ops.dsv41_residual_ablation.project(x1, r, scale)
    assert (y_sum - ref).abs().max().item() < 1e-5
    assert (y_split - ref).abs().max().item() < 1e-5
    print("CPU spec + TP linearity PASS")


def test_cast_ace_bundle_and_cpu_reference() -> None:
    gen = torch.Generator().manual_seed(77)
    r = torch.randn(WIDTH, generator=gen, dtype=torch.float32)
    r = r / r.norm()
    a = torch.randn(WIDTH, generator=gen, dtype=torch.float32)
    a = a - torch.dot(a, r) * r
    a = a / a.norm()

    lp = CastAceLayerParams(
        layer_idx=25,
        r=r.tolist(),
        a=a.tolist(),
        tau=2.5,
        alpha=1.15,
        beta=0.8,
        delta=1.5,
        cap=1.0,
        preserve_norm=True,
    )
    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "cast_ace_test.safetensors"
        sha = save_cast_ace_bundle(bp, [lp], extra_meta={"model": "dsv41-test"})
        parsed, meta = parse_cast_ace_bundle(bp, expected_sha256=sha)
        assert meta["_sha256"] == sha
        assert list(parsed.keys()) == [25]
        assert abs(parsed[25].tau - 2.5) < 1e-6

        # Construct 4 tokens: 2 strictly benign (hbar.r < tau), 2 harmful (hbar.r > tau)
        res = torch.randn(4, MHC_STREAMS, WIDTH, generator=gen, dtype=torch.float32)
        res[0] = res[0] - (torch.matmul(res[0].mean(0), r) + 3.0) * r  # proj = -3.0 < 2.5
        res[1] = res[1] - (torch.matmul(res[1].mean(0), r) - 2.4) * r  # proj = +2.4 < 2.5
        res[2] = res[2] - (torch.matmul(res[2].mean(0), r) - 4.0) * r  # proj = +4.0 > 2.5
        res[3] = res[3] - (torch.matmul(res[3].mean(0), r) - 7.5) * r  # proj = +7.5 > 2.5
        res_bf16 = res.to(torch.bfloat16)

        y = torch.ops.dsv41_residual_ablation.cast_ace_steer(
            res_bf16, r, a, lp.tau, lp.alpha, lp.beta, lp.delta, lp.cap, True
        )
        # Benign tokens MUST be 0-ULP bit-identical!
        assert torch.equal(y[:2], res_bf16[:2]), "Benign tokens were perturbed!"
        # Harmful tokens MUST match FP64 reference and preserve per-stream L2 norm
        ref = torch.tensor(
            cast_ace_steer_reference(
                res_bf16.float().tolist(), lp.r, lp.a, lp.tau, lp.alpha, lp.beta, lp.delta, lp.cap, True
            ),
            dtype=torch.float32,
        )
        err = (y[2:].float() - ref[2:]).abs().max().item()
        assert err < 2e-2, f"CPU CAST-ACE err={err}"
        for tok in (2, 3):
            for s in range(MHC_STREAMS):
                nh = res_bf16[tok, s].float().norm().item()
                ny = y[tok, s].float().norm().item()
                assert abs(ny - nh) / max(1e-6, nh) < 5e-3, f"L2 norm drift {nh} -> {ny}"

        # Verify install_ablation_on_model sets prev_forces_finalize only on L-1
        class _DummyMissing(torch.nn.Module):
            pass

        class _DummyLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("_ablation_direction", None, persistent=False)
                self._ablation_scale = 1.0
                self.register_buffer("_ablation_cast_r", None, persistent=False)
                self.register_buffer("_ablation_cast_a", None, persistent=False)
                self._ablation_cast_params = None
                self._ablation_prev_forces_finalize = False
                self._ablation_capture_hook = None

        class _DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.layers = torch.nn.ModuleList([_DummyLayer() for _ in range(30)])
                self.start_layer = 0
                self.end_layer = 30

        os.environ["VLLM_DSV41_ABLATION_CAST_PATH"] = str(bp)
        os.environ["VLLM_DSV41_ABLATION_CAST_SHA256"] = sha
        try:
            dm = _DummyModel()
            assert install_ablation_on_model(dm, _DummyMissing) == 1
            assert dm.layers[25]._ablation_cast_r is not None
            assert dm.layers[24]._ablation_prev_forces_finalize is True
            assert dm.layers[23]._ablation_prev_forces_finalize is False
            assert dm.layers[25]._ablation_prev_forces_finalize is False
        finally:
            os.environ.pop("VLLM_DSV41_ABLATION_CAST_PATH", None)
            os.environ.pop("VLLM_DSV41_ABLATION_CAST_SHA256", None)
    print("CAST-ACE bundle + 0-ULP benign identity + L2 norm CPU PASS")


def test_cuda_triton_and_cudagraph() -> None:
    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU test")
        return
    device = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(123)
    r = torch.randn(WIDTH, generator=gen, dtype=torch.float32)
    r = (r / r.norm()).to(device)
    scale = 1.375

    for rows in (1, 6, 24, 256):
        x = torch.randn(rows, WIDTH, generator=gen, dtype=torch.bfloat16).to(device)
        y = torch.ops.dsv41_residual_ablation.project(x, r, scale)
        xf = x.float()
        ref = (xf - (scale * (xf @ r)).unsqueeze(-1) * r).to(torch.bfloat16)
        err = (y.float() - ref.float()).abs().max().item()
        assert err < 2e-2, f"rows={rows} max_err={err}"

    # CUDA graph capture + replay
    x_static = torch.randn(6, WIDTH, dtype=torch.bfloat16, device=device)
    # Warmup
    _ = torch.ops.dsv41_residual_ablation.project(x_static, r, scale)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_static = torch.ops.dsv41_residual_ablation.project(x_static, r, scale)
    x_new = torch.randn(6, WIDTH, dtype=torch.bfloat16, device=device)
    x_static.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    y_eager = torch.ops.dsv41_residual_ablation.project(x_new, r, scale)
    assert torch.equal(y_static, y_eager), "CUDA graph output mismatch!"

    # Optional real GGUF check if provided via env
    real_gguf = os.environ.get("TEST_ABLATION_GGUF", "").strip()
    if real_gguf:
        vals, meta = parse_gguf_direction(
            real_gguf, expected_sha256=os.environ.get("TEST_ABLATION_SHA256") or None
        )
        assert len(vals) == WIDTH and math.isfinite(meta["_norm"])
        print(f"Real GGUF verified: {real_gguf} sha256={meta['_sha256']} norm={meta['_norm']:.6f}")

    # Test fused Triton CAST-ACE + L2 norm + CUDA Graph replay + 0-ULP benign identity
    a = torch.randn(WIDTH, generator=gen, dtype=torch.float32).to(device)
    a = a - torch.dot(a, r) * r
    a = a / a.norm()
    tau, alpha, beta, delta, cap = 2.0, 1.15, 0.9, 1.5, 1.0

    for rows in (1, 6, 24, 128):
        res = torch.randn(rows, MHC_STREAMS, WIDTH, generator=gen, dtype=torch.float32).to(device)
        # Make even rows strictly benign (proj < tau) and odd rows strictly harmful (proj > tau)
        for idx in range(rows):
            cur = torch.dot(res[idx].mean(0), r)
            target = -2.0 if (idx % 2 == 0) else 5.0
            res[idx] = res[idx] + (target - cur) * r
        res_bf16 = res.to(torch.bfloat16)
        y = torch.ops.dsv41_residual_ablation.cast_ace_steer(
            res_bf16, r, a, tau, alpha, beta, delta, cap, True
        )
        # Even rows MUST be 0-ULP bit-identical!
        assert torch.equal(y[0::2], res_bf16[0::2]), f"rows={rows} benign row perturbed!"
        # Odd rows MUST match FP32 PyTorch reference and preserve L2 norm!
        xf = res_bf16.float()
        hbar = xf.mean(1)
        proj = hbar @ r
        g = torch.clamp(proj - tau, min=0.0)
        w = torch.clamp(g / delta, max=cap)
        shift = (-alpha * w * proj).unsqueeze(-1) * r + (beta * w).unsqueeze(-1) * a
        z = xf + shift.unsqueeze(1)
        nh = torch.sqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-12)
        nz = torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-12)
        ref = torch.where((g > 0.0).view(-1, 1, 1), (z * (nh / nz)).to(torch.bfloat16), res_bf16)
        err = (y.float() - ref.float()).abs().max().item()
        assert err < 2e-2, f"CAST-ACE Triton rows={rows} max_err={err}"

    # CUDA graph capture + replay for cast_ace_steer
    res_static = torch.randn(6, MHC_STREAMS, WIDTH, dtype=torch.bfloat16, device=device)
    _ = torch.ops.dsv41_residual_ablation.cast_ace_steer(
        res_static, r, a, tau, alpha, beta, delta, cap, True
    )
    torch.cuda.synchronize()
    g_cast = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cast):
        y_cast_static = torch.ops.dsv41_residual_ablation.cast_ace_steer(
            res_static, r, a, tau, alpha, beta, delta, cap, True
        )
    res_new = torch.randn(6, MHC_STREAMS, WIDTH, dtype=torch.bfloat16, device=device)
    for idx in range(6):
        cur = torch.dot(res_new[idx].float().mean(0), r)
        res_new[idx] = (res_new[idx].float() + ((-2.5 if idx < 3 else 5.5) - cur) * r).to(torch.bfloat16)
    res_static.copy_(res_new)
    g_cast.replay()
    torch.cuda.synchronize()
    y_cast_eager = torch.ops.dsv41_residual_ablation.cast_ace_steer(
        res_new, r, a, tau, alpha, beta, delta, cap, True
    )
    assert torch.equal(y_cast_static, y_cast_eager), "CAST-ACE CUDA graph mismatch!"
    assert torch.equal(y_cast_static[:3], res_new[:3]), "CAST-ACE CUDA graph perturbed benign rows!"

    print("CUDA Triton + CAST-ACE + CUDAGraph parity PASS")


if __name__ == "__main__":
    test_cpu_spec_and_linearity()
    test_cast_ace_bundle_and_cpu_reference()
    test_cuda_triton_and_cudagraph()
