# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU tests for dsv41_gemv_hybrid.py (`-sw4` item S2).

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_sm80_gemv_hybrid.py

Tested here: which layers the environment selects, the row limit, and the kernel wrapper's
dispatch and reload bookkeeping with the GEMV and the packing replaced by recorders (both
need a GPU). The patch chain is in test_wo_a_fp8.py; kernel timing and numerics are in
tools/sm80_gemv_bench.py, which needs an A100.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent

pytest.importorskip("vllm.logger")


def load(monkeypatch, layers=None, max_rows=None):
    for name, value in (("VLLM_DSV41_SM80_GEMV_LAYERS", layers),
                        ("VLLM_DSV41_SM80_GEMV_MAX_ROWS", max_rows)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    package = "dsv41_gemv_hybrid_under_test"
    spec = importlib.util.spec_from_file_location(
        f"{package}.dsv41_gemv_hybrid", HERE / "dsv41_gemv_hybrid.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selection(monkeypatch):
    mod = load(monkeypatch)
    assert mod.LAYERS == () and not mod.selected("model.layers.0.attn.wq_b") and mod.MAX_ROWS == 24
    mod = load(monkeypatch, " fused_wqa_wkv, down_proj ,,indexer.wq_b.")
    assert mod.LAYERS == ("fused_wqa_wkv", "down_proj", "indexer.wq_b")
    assert mod.selected("model.layers.3.attn.fused_wqa_wkv")
    assert mod.selected("down_proj") and mod.selected("layers.1.ffn.shared.down_proj")
    assert mod.selected("layers.2.attn.indexer.wq_b")
    assert not mod.selected("layers.2.attn.wq_b")
    assert not mod.selected("layers.2.attn.xfused_wqa_wkv")
    assert not mod.selected("layers.2.attn.fused_wqa_wkv.lora")
    mod = load(monkeypatch, "wq_b")
    assert mod.selected("layers.2.attn.wq_b") and mod.selected("layers.2.attn.indexer.wq_b")


def test_row_limit(monkeypatch):
    assert load(monkeypatch, "wq_b", "12").MAX_ROWS == 12
    for bad in ("0", "49"):
        with pytest.raises(ValueError):
            load(monkeypatch, "wq_b", bad)


class Base:
    """Stands in for MarlinMxfp8LinearKernel."""

    def __init__(self):
        self.processed = 0

    def process_weights_after_loading(self, layer):
        self.processed += 1
        layer.weight.data = torch.zeros(3, dtype=torch.int32)     # "repacked"

    def apply_weights(self, layer, x, bias=None):
        return ("base", tuple(x.shape))


def wrapped(monkeypatch, pack, max_rows="24"):
    mod = load(monkeypatch, "wq_b", max_rows)
    calls = []
    quantization = types.ModuleType("q")
    quantization.pack_for_gemv = pack
    gemv = types.ModuleType("g")
    gemv.mxfp8_gemv = lambda x, blocks, factors, counters=None: (
        calls.append(tuple(x.shape)) or ("gemv", tuple(x.shape)))
    gemv.TILE_ROWS, gemv.X_TILE = 16, 8
    gemv.default_config = lambda n, k, rows, device: "config"
    package = types.ModuleType("dsv41_gemv_hybrid_under_test")
    package.__path__ = []
    sd = types.ModuleType("sd"); sd.__path__ = []
    amp = types.ModuleType("amp"); amp.__path__ = []
    names = {
        "dsv41_gemv_hybrid_under_test": package,
        "dsv41_gemv_hybrid_under_test.quantization": quantization,
        "dsv41_gemv_hybrid_under_test.specialized_decode": sd,
        "dsv41_gemv_hybrid_under_test.specialized_decode.ampere": amp,
        "dsv41_gemv_hybrid_under_test.specialized_decode.ampere.gemv": gemv,
    }
    for name, module in names.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(mod, "__package__", "dsv41_gemv_hybrid_under_test", raising=False)
    monkeypatch.setattr(mod.torch.cuda, "synchronize", lambda *a, **k: None)
    kernel = Base()
    kernel.__class__ = mod._hybrid_kernel_cls(Base)
    return mod, kernel, calls


def layer(n=64, k=128):
    out = torch.nn.Module()
    out.weight = torch.nn.Parameter(torch.zeros(n, k, dtype=torch.uint8).view(torch.float8_e4m3fn),
                                    requires_grad=False)
    out.weight_scale = torch.nn.Parameter(torch.full((n, k // 32), 120, dtype=torch.uint8),
                                          requires_grad=False)
    return out


def test_dispatch_and_reload(monkeypatch):
    packs = []

    def pack(weight, scales):
        packs.append(weight.dtype)
        return torch.zeros(4, 4, 512, dtype=torch.uint8), torch.zeros(2, 4, dtype=torch.int32)

    mod, kernel, calls = wrapped(monkeypatch, pack)
    lyr = layer()
    kernel.process_weights_after_loading(lyr)
    assert kernel.processed == 1 and packs == [torch.float8_e4m3fn]     # packed before the repack
    assert kernel.gemv is not None and mod._stats["layers"] == 1
    warm = len(calls)
    assert 1 <= warm <= 3                                               # one per 8-row tile count
    x = torch.zeros(6, 128, dtype=torch.bfloat16)
    assert kernel.apply_weights(lyr, x)[0] == "gemv"
    assert kernel.apply_weights(lyr, torch.zeros(24, 128, dtype=torch.bfloat16))[0] == "gemv"
    assert kernel.apply_weights(lyr, torch.zeros(25, 128, dtype=torch.bfloat16))[0] == "base"
    assert kernel.apply_weights(lyr, torch.zeros(0, 128, dtype=torch.bfloat16))[0] == "base"
    assert kernel.apply_weights(lyr, torch.zeros(2, 3, 128, dtype=torch.bfloat16))[0] == "base"
    assert kernel.apply_weights(lyr, x.float())[0] == "base"
    assert kernel.apply_weights(lyr, x, bias=torch.zeros(64))[0] == "base"
    assert kernel.apply_weights(lyr, torch.zeros(6, 256, dtype=torch.bfloat16)[:, ::2])[0] == "base"
    # A reload refills the first packed copy in place.
    first = kernel.gemv[0]
    lyr.weight.data = torch.zeros(64, 128, dtype=torch.uint8).view(torch.float8_e4m3fn)
    kernel.process_weights_after_loading(lyr)
    assert kernel.gemv[0] is first and kernel.processed == 2


def test_refused_weight_stays_on_the_shipped_kernel(monkeypatch):
    mod, kernel, calls = wrapped(monkeypatch, lambda weight, scales: None)
    lyr = layer()
    kernel.process_weights_after_loading(lyr)
    assert kernel.processed == 1 and kernel.gemv is None and mod._stats["refused"] == 1
    assert kernel.apply_weights(lyr, torch.zeros(6, 128, dtype=torch.bfloat16))[0] == "base"
    assert calls == []
