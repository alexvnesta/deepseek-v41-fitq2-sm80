# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU tests for dsv41_wo_a_fp8.py and patch_wo_a_fp8.py (`-sw4` item S1).

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_wo_a_fp8.py

The Triton kernels cannot run on the CPU. Tested here: the kernel's launch arithmetic
(configs, grids, warm-up rows), every reason a layer is refused, the load hook's
bookkeeping on a layer that is refused, the large-step projection against the shipped
formula, and the patch chain (shared_topk -> wo_a_fp8 -> sm80_gemv_hybrid). Kernel
numerics, the bit-for-bit dequantization and the adopted path are in
test_wo_a_fp8_gpu.py, which needs an A100.
"""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

pytest.importorskip("triton")

import dsv41_wo_a_fp8 as mod  # noqa: E402

G, R, D = 4, 128, 256


class Layer(torch.nn.Module):
    pass


def fp8_layer(n=G * R, k=D, scale_code=120):
    gen = torch.Generator().manual_seed(7)
    codes = torch.randint(0, 0x78, (n, k), dtype=torch.uint8, generator=gen)
    layer = Layer()
    layer.weight = torch.nn.Parameter(codes.view(torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(
        torch.full((n, k // 32), scale_code, dtype=torch.uint8), requires_grad=False)
    return layer


def dequant(layer):
    w = layer.weight.data.to(torch.float32).view(layer.weight.shape[0], -1, 32)
    f = torch.exp2(layer.weight_scale.data.to(torch.float32) - 127.0)
    return (w * f.unsqueeze(-1)).view(layer.weight.shape).to(torch.bfloat16)


def emulation(layer):
    """What the shipped method leaves on the layer: the BF16 weight in a new storage."""
    def shipped():
        layer.weight.data = dequant(layer)
    return shipped


def test_configs_cover_every_row_count():
    assert mod.WARMUP_ROWS == (1, 17, 33, 49, 65, 257)
    seen = set()
    for rows in range(1, 2049):
        bm, mt, bn, bk, warps, stages = mod.config_for(rows)
        seen.add((bm, mt, bn, bk))
        assert (G * 1024) % bn == 0 and 4096 % bk == 0 and bk % 32 == 0
        (grid,) = mod.grid_for(rows, G * 1024)
        assert grid * bm * mt * bn >= rows * G * 1024          # every output element has a CTA
        assert (grid // (G * 1024 // bn) - 1) * bm * mt < rows   # and no row block is empty
    assert seen == {tuple(mod.config_for(r)[:4]) for r in mod.WARMUP_ROWS}
    assert mod.supports(4, 1024, 4096) is None
    assert mod.supports(4, 1000, 4096) is not None
    assert mod.supports(4, 1024, 4000) is not None


@pytest.mark.parametrize("change, expected", [
    (lambda l: None, "weights are on cpu"),
    (lambda l: l.weight_scale.data.__setitem__((3, 1), 9), "scale codes 9..120"),
    (lambda l: l.weight_scale.data.__setitem__((3, 1), 247), "scale codes 120..247"),
    (lambda l: l.weight.data.view(torch.uint8).__setitem__((0, 0), 0xFF), "NaN codes"),
    (lambda l: l.weight.data.view(torch.uint8).__setitem__((0, 0), 0x7F), "NaN codes"),
])
def test_refusal_reasons(change, expected):
    layer = fp8_layer()
    change(layer)
    reason = mod._refusal(layer.weight.data, layer.weight_scale.data, G)
    assert reason is not None and expected in reason


def test_refusal_shapes():
    layer = fp8_layer()
    w, s = layer.weight.data, layer.weight_scale.data
    assert "groups" in mod._refusal(w, s, 3)
    assert "groups" in mod._refusal(w, s, 0)
    assert "with scales" in mod._refusal(w, s[:, :-1].contiguous(), G)
    assert "not one byte" in mod._refusal(w.to(torch.bfloat16), s, G)
    assert mod._refusal(w.t(), s, G) is not None       # a transposed view
    odd = fp8_layer(n=G * 96)                         # 96 outputs per group: not whole tiles
    assert "multiple" in mod._refusal(odd.weight.data, odd.weight_scale.data, G)


def test_load_hook_refused_layer_stays_as_shipped(monkeypatch):
    before = dict(mod._stats)
    layer = fp8_layer()
    want = dequant(layer)
    calls = []
    shipped = emulation(layer)
    mod.process_weights(layer, G, lambda: (calls.append(1), shipped()))
    assert calls == [1]
    assert layer.weight.dtype == torch.bfloat16 and torch.equal(layer.weight.data, want)
    assert not mod.adopted(layer)
    assert mod._stats["refused"] == before["refused"] + 1
    assert mod._stats["adopted"] == before["adopted"]


def test_load_hook_leaves_a_non_fp8_weight_alone():
    layer = fp8_layer()
    layer.weight.data = dequant(layer)
    calls = []
    mod.process_weights(layer, G, lambda: calls.append(1))
    assert calls == [1] and not mod.adopted(layer) and layer.weight.dtype == torch.bfloat16


def test_load_hook_rejects_an_unexpected_shipped_result():
    layer = fp8_layer()
    mod.process_weights(layer, G, lambda: None)       # the shipped method left FP8 behind
    assert not mod.adopted(layer)


def test_large_step_projection_is_the_shipped_formula(monkeypatch):
    layer = fp8_layer()
    codes, scales = layer.weight.data.view(torch.uint8), layer.weight_scale.data
    weight = dequant(layer)
    layer.weight.data = weight
    layer.dsv41_wo_a_codes, layer.dsv41_wo_a_scales = codes, scales
    monkeypatch.setattr(mod, "MAX_ROWS", 0)
    for tokens in (1, 5, 70):
        attn_out = torch.randn(tokens, G * D).to(torch.bfloat16)
        got = mod.project(layer, attn_out, G, R)
        o = attn_out.view(tokens, G, -1).transpose(0, 1)
        z = torch.bmm(o, weight.view(G, R, -1).transpose(1, 2))
        assert torch.equal(got, z.transpose(0, 1).reshape(tokens, -1))
        assert got.shape == (tokens, G * R)


# ---- the patch chain ----------------------------------------------------------------

CHAIN = ("patch_shared_topk", "patch_wo_a_fp8", "patch_sm80_gemv_hybrid")


def pristine_tree(tmp_path, modules):
    """The `-sw3` files the chain patches, taken from the installed package (from the
    earliest backup when the image already carries the chain)."""
    installed = Path(next(iter(importlib.util.find_spec("vllm").submodule_search_locations)))
    root = tmp_path / "vllm"
    first: dict[str, tuple[str, str]] = {}
    for module in modules:
        for patch in module.PATCHES:
            first.setdefault(patch.target, (patch.backup_suffix, patch.pristine_sha256))
    for target, (suffix, digest) in first.items():
        src = installed / target
        backup = src.with_name(src.name + suffix)
        dst = root / target
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup if backup.is_file() else src, dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == digest, target
    return root, first


def test_patch_chain_apply_check_revert(tmp_path):
    pytest.importorskip("vllm")
    modules = [__import__(name) for name in CHAIN]
    root, first = pristine_tree(tmp_path, modules)
    args = ["--vllm-root", str(root)]
    # Out of order: each later patch is pinned to what the earlier one leaves.
    assert modules[1].main(modules[1].OVERLAY, ["--apply", *args]) != 0
    assert modules[2].main(modules[2].OVERLAY, ["--apply", *args]) != 0
    for module in modules:
        assert module.main(module.OVERLAY, ["--check", *args]) == 1
        assert module.main(module.OVERLAY, ["--apply", *args]) == 0
        assert module.main(module.OVERLAY, ["--check", *args]) == 0
    # A later patch must not disturb what an earlier one checks (as in the built image).
    for module in modules:
        assert module.main(module.OVERLAY, ["--check", *args]) == 0
        assert module.main(module.OVERLAY, ["--apply", *args]) == 0
    quant = (root / "models/deepseek_v41/nvidia/quantization.py").read_text()
    attn = (root / "models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py").read_text()
    for text, marker in ((quant, modules[1].MARKER), (attn, modules[1].MARKER), (quant, modules[2].MARKER)):
        assert text.count(marker) == 1
    # Off by default, and nothing of ours is imported then.
    assert '_DSV41_WO_A_FP8 = os.environ.get("VLLM_DSV41_WO_A_FP8_GEMM", "0").strip() == "1"' in quant
    assert "if _DSV41_WO_A_FP8:\n    from vllm.models.deepseek_v41.nvidia import dsv41_wo_a_fp8" in attn
    assert "if _DSV41_WO_A_FP8 and _dsv41_wo_a_fp8.adopted(self.wo_a):" in attn
    assert quant.count("import dsv41_wo_a_fp8") == 1 and quant.count("import dsv41_gemv_hybrid") == 1
    compile(quant, "quantization.py", "exec")
    compile(attn, "attention.py", "exec")
    for module in reversed(modules):
        assert module.main(module.OVERLAY, ["--revert", *args]) == 0
    for target, (_, digest) in first.items():
        assert hashlib.sha256((root / target).read_bytes()).hexdigest() == digest
    for name in ("dsv41_wo_a_fp8.py", "dsv41_gemv_hybrid.py"):
        assert not (root / "models/deepseek_v41/nvidia" / name).exists()
