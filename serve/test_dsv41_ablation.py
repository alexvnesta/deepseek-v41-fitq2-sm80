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

from dsv41_ablation import install_ablation_on_model, project
from dsv41_ablation_spec import WIDTH, parse_gguf_direction, project_reference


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
        finally:
            os.environ.pop("VLLM_DSV41_ABLATION_GGUF", None)
            os.environ.pop("VLLM_DSV41_ABLATION_SCALE", None)

    x0 = torch.randn(6, WIDTH, generator=gen, dtype=torch.float32)
    x1 = torch.randn(6, WIDTH, generator=gen, dtype=torch.float32)
    scale = 1.375

    ref = torch.tensor(project_reference((x0 + x1).tolist(), r.tolist(), scale), dtype=torch.float32)
    y_sum = torch.ops.dsv41_residual_ablation.project(x0 + x1, r, scale)
    y_split = torch.ops.dsv41_residual_ablation.project(x0, r, scale) + torch.ops.dsv41_residual_ablation.project(x1, r, scale)
    assert (y_sum - ref).abs().max().item() < 1e-5
    assert (y_split - ref).abs().max().item() < 1e-5
    print("CPU spec + TP linearity PASS")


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

    print("CUDA Triton + CUDAGraph parity PASS")


if __name__ == "__main__":
    test_cpu_spec_and_linearity()
    test_cuda_triton_and_cudagraph()
