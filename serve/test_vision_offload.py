# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU-only tests for dsv41_vision_offload.py and patch_vision_offload.py.

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_vision_offload.py

The patch tests use the real vLLM 0.35.0 ``vl_model.py``: the installed package if
there is one, else ``$VLLM_ROOT``. They never modify the installed file.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import os
import shutil
from pathlib import Path

import pytest
import torch
from torch import nn

import dsv41_vision_offload as vo
import patch_vision_offload as pvo

DIM, INTER, OUT, LAYERS = 16, 24, 32, 5


class TupleLinear(nn.Module):
    """Like vLLM's parallel linears: forward returns ``(output, None)``."""

    def __init__(self, n_in: int, n_out: int, dtype=torch.float32):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in, dtype=dtype))
        self.bias = nn.Parameter(torch.randn(n_out, dtype=dtype))

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias), None


class PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = TupleLinear(12, DIM)
        self.register_buffer("mean", torch.full((12,), 0.5))

    def forward(self, x):
        out, _ = self.proj(x.flatten(1) - self.mean)
        return out


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(DIM) + 0.5)

    def forward(self, x):
        return x * self.weight


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = Norm()
        self.w1 = TupleLinear(DIM, INTER)
        self.w2 = TupleLinear(INTER, DIM)
        self.seen_ptrs: list[int] = []
        self.fail = False

    def forward(self, x, cos, sin, cu_seqlens=None, max_seqlen=None):
        self.seen_ptrs.append(self.w1.weight.data_ptr())
        if self.fail:
            raise RuntimeError("boom")
        hidden, _ = self.w1(self.norm1(x) * cos + sin)
        out, _ = self.w2(torch.tanh(hidden))
        return x + out


class FakeViT(nn.Module):
    """Same call structure as DeepseekV4ViT: eager ``forward`` and ``forward_packed``."""

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = Norm()

    def forward(self, patches, n_h, n_w):
        x = self.patch_embed(patches)
        cos = torch.ones(1, DIM)
        sin = torch.zeros(1, DIM)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)

    def forward_packed(self, patches, cos, sin, cu_seqlens, max_seqlen):
        x = self.patch_embed(patches)
        for block in self.blocks:
            x = block(x, cos, sin, cu_seqlens, max_seqlen)
        return self.norm(x)


class FakeAligner(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = TupleLinear(DIM, OUT, dtype=torch.bfloat16)
        self.w2 = TupleLinear(OUT, OUT, dtype=torch.bfloat16)

    def forward(self, x, n_h, n_w):
        hidden, _ = self.w1(x.to(torch.bfloat16))
        out, _ = self.w2(torch.nn.functional.gelu(hidden))
        return out

    def forward_packed(self, x, merge_idx, merge_mask):
        hidden, _ = self.w1(x.to(torch.bfloat16))
        out, _ = self.w2(torch.nn.functional.gelu(hidden))
        return out


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = FakeViT()
        self.aligner = FakeAligner()
        self.image_start = nn.Parameter(torch.randn(OUT))

    def eager(self, patches):
        return self.aligner(self.vision(patches, 2, 3), 2, 3)

    def packed(self, patches):
        cos, sin = torch.ones(1, DIM), torch.zeros(1, DIM)
        hidden = self.vision.forward_packed(patches, cos, sin, None, None)
        return self.aligner.forward_packed(hidden, None, None)


def clone_mover(host, device):
    return host.clone()


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(vo.ENV_ENABLE, "1")


@pytest.fixture
def model():
    torch.manual_seed(0)
    return FakeModel().eval()


@pytest.fixture
def patches():
    torch.manual_seed(1)
    return torch.randn(6, 3, 2, 2)


def install(model, **kwargs):
    kwargs.setdefault("pin", False)
    kwargs.setdefault("mover", clone_mover)
    kwargs.setdefault("force_upload", True)
    return vo.install(model, **kwargs)


def in_arena(offload, tensor) -> bool:
    start = offload.arena.data_ptr()
    return start <= tensor.data_ptr() < start + offload.arena.numel()


# --- runtime module ------------------------------------------------------------------


def test_disabled_is_a_noop(monkeypatch, model):
    monkeypatch.delenv(vo.ENV_ENABLE, raising=False)
    assert not vo.enabled()
    assert isinstance(vo.construction_device(), contextlib.nullcontext)
    before = [p.data_ptr() for p in model.parameters()]
    assert vo.install(model) is None
    assert [p.data_ptr() for p in model.parameters()] == before
    assert not hasattr(model, "_dsv41_vision_offload")


def test_construction_device_is_cpu_when_enabled(on):
    device = vo.construction_device()
    assert device == torch.device("cpu")
    with device:
        assert nn.Linear(2, 2).weight.device.type == "cpu"


def test_encoder_cudagraph_conflict_is_rejected(on):
    class Compilation:
        cudagraph_mm_encoder = True

    class Config:
        compilation_config = Compilation()

    with pytest.raises(ValueError, match="cudagraph_mm_encoder"):
        vo.construction_device(Config())
    Compilation.cudagraph_mm_encoder = False
    assert vo.construction_device(Config()) == torch.device("cpu")


@pytest.mark.parametrize("path", ["eager", "packed"])
def test_outputs_are_bit_identical(on, model, patches, path):
    with torch.inference_mode():
        want = getattr(model, path)(patches).clone()
    offload = install(model)
    with torch.inference_mode():
        got = getattr(model, path)(patches)
    assert torch.equal(got, want)
    assert offload.stats.uploads == LAYERS + 4  # patch_embed, blocks, norm, w1, w2


@pytest.mark.parametrize("path", ["eager", "packed"])
def test_one_stage_resident_at_a_time(on, model, patches, path):
    offload = install(model)
    with torch.inference_mode():
        getattr(model, path)(patches)
    stats = offload.stats
    assert stats.uploads == stats.releases == len(offload.stages) == LAYERS + 4
    assert stats.resident_bytes == 0
    assert stats.peak_resident_bytes == offload.largest_stage_bytes < offload.nbytes
    assert stats.uploaded_bytes == offload.nbytes


def test_weights_live_in_the_arena_except_during_their_stage(on, model, patches):
    offload = install(model)
    tower = [*model.vision.parameters(), *model.aligner.parameters(), *model.vision.buffers()]
    assert all(in_arena(offload, t) for t in tower)
    with torch.inference_mode():
        model.eager(patches)
    # Inside its forward, each block saw a device copy, not the arena tensor.
    for block in model.vision.blocks:
        (seen,) = block.seen_ptrs
        start = offload.arena.data_ptr()
        assert not start <= seen < start + offload.arena.numel()
    assert all(in_arena(offload, t) and t.device.type == "cpu" for t in tower)
    # Tensors outside the tower are untouched.
    assert not in_arena(offload, model.image_start)


def test_stage_is_released_when_forward_raises(on, model, patches):
    offload = install(model)
    model.vision.blocks[2].fail = True
    with torch.inference_mode(), pytest.raises(RuntimeError, match="boom"):
        model.eager(patches)
    assert offload.stats.resident_bytes == 0
    assert offload.stats.uploads == offload.stats.releases
    assert all(not stage.resident for stage in offload.stages)
    assert all(in_arena(offload, p) for p in model.vision.parameters())


def test_cpu_inputs_run_in_place_without_upload(on, model, patches):
    with torch.inference_mode():
        want = model.eager(patches).clone()
    offload = install(model, force_upload=False)
    with torch.inference_mode():
        got = model.eager(patches)
    assert torch.equal(got, want)
    assert offload.stats.uploads == 0


def test_arena_alignment_dtypes_and_values(on, model):
    want = {n: t.clone() for n, t in model.state_dict().items()}
    offload = install(model)
    assert offload.arena.dtype == torch.uint8 and not offload.pinned
    for stage in offload.stages:
        for slot in stage.slots:
            assert (slot.host.data_ptr() - offload.arena.data_ptr()) % vo.ARENA_ALIGN == 0
    got = model.state_dict()
    assert got.keys() == want.keys()
    for name, tensor in want.items():
        assert got[name].dtype == tensor.dtype and torch.equal(got[name], tensor), name
    assert model.aligner.w1.weight.dtype == torch.bfloat16
    assert offload.nbytes == sum(
        t.numel() * t.element_size()
        for n, t in want.items()
        if n.startswith(("vision.", "aligner."))
    )


def test_tensor_outside_every_stage_is_rejected(on, model):
    model.vision.pos_embed = nn.Parameter(torch.zeros(4))
    with pytest.raises(RuntimeError, match="vision.pos_embed"):
        install(model)


def test_unexpected_tower_layout_is_rejected(on, model):
    del model.vision.blocks
    with pytest.raises(RuntimeError, match="vision.blocks"):
        install(model)


def test_stubbed_tower_is_skipped(on, model):
    model.vision = nn.Identity()  # what --language-model-only leaves behind
    assert install(model) is None


def test_device_resident_tower_is_rejected(on, model):
    model.aligner.w1.weight = nn.Parameter(torch.empty(OUT, DIM, device="meta"))
    with pytest.raises(RuntimeError, match="expected the CPU"):
        install(model)


def test_install_is_idempotent_and_hidden_from_module_registry(on, model):
    first = install(model)
    assert install(model) is first
    assert "_dsv41_vision_offload" not in dict(model.named_modules())
    assert "_dsv41_vision_offload" not in model.state_dict()
    first.remove()


# --- patch script, against the real vLLM 0.35.0 file -----------------------------------


def real_vllm_root() -> Path | None:
    if os.environ.get("VLLM_ROOT"):
        return Path(os.environ["VLLM_ROOT"])
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


@pytest.fixture
def tree(tmp_path):
    root = real_vllm_root()
    if root is None or not (root / pvo.TARGET).is_file():
        pytest.skip("no vLLM 0.35.0 tree available (install vllm or set VLLM_ROOT)")
    target = tmp_path / "vllm" / pvo.TARGET
    target.parent.mkdir(parents=True)
    shutil.copyfile(root / pvo.TARGET, target)
    return tmp_path / "vllm"


RUNTIME = Path(__file__).with_name(pvo.RUNTIME_NAME)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_target_is_the_file_the_patch_was_written_against(tree):
    assert digest(tree / pvo.TARGET) == pvo.PRISTINE_SHA256


def test_apply_check_revert_round_trip(tree):
    target = tree / pvo.TARGET
    assert pvo.main(["--check", "--vllm-root", str(tree)]) == 1
    assert pvo.main(["--apply", "--vllm-root", str(tree)]) == 0
    patched = target.read_bytes()
    assert pvo.main(["--apply", "--vllm-root", str(tree)]) == 0  # idempotent
    assert target.read_bytes() == patched
    assert pvo.main(["--check", "--vllm-root", str(tree)]) == 0
    assert target.with_name(pvo.RUNTIME_NAME).read_bytes() == RUNTIME.read_bytes()
    assert pvo.main(["--revert", "--vllm-root", str(tree)]) == 0
    assert digest(target) == pvo.PRISTINE_SHA256
    assert not target.with_name(pvo.RUNTIME_NAME).exists()
    assert not target.with_name(target.name + pvo.BACKUP_SUFFIX).exists()


def test_patched_module_structure(tree):
    assert pvo.main(["--apply", "--vllm-root", str(tree)]) == 0
    module = ast.parse((tree / pvo.TARGET).read_text())

    def dotted(node) -> str:
        return ast.unparse(node)

    (cls,) = [n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41ForCausalLM"]
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    # The tower is built inside construction_device(), itself inside _mark_tower_model().
    (mark,) = [
        n
        for n in ast.walk(methods["__init__"])
        if isinstance(n, ast.With) and "_mark_tower_model" in dotted(n.items[0].context_expr)
    ]
    (cpu,) = [
        n
        for n in ast.walk(mark)
        if isinstance(n, ast.With)
        and dotted(n.items[0].context_expr) == "_vision_offload.construction_device(vllm_config)"
    ]
    assert [dotted(stmt.targets[0]) for stmt in cpu.body] == ["self.vision", "self.aligner"]
    # The delimiter vectors and dtype casts stay outside the CPU scope.
    assert "image_start" not in dotted(cpu) and "image_start" in dotted(mark)

    # install() runs after the weights are loaded and before the method returns.
    body = [dotted(stmt) for stmt in methods["load_weights"].body]
    assert body[-2:] == ["_vision_offload.install(self)", "return loaded"]
    assert body[-3].startswith("loaded = loader.load_weights(")

    imports = [n for n in module.body if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module is None]
    assert [(a.name, a.asname) for n in imports for a in n.names] == [
        ("dsv41_vision_offload", "_vision_offload")
    ]


def test_runtime_module_only_needs_torch():
    tree_ = ast.parse(RUNTIME.read_text())
    top_level = {
        (n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
        for n in tree_.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in n.names
    }
    assert top_level <= {"__future__", "contextlib", "os", "collections", "dataclasses", "torch"}


def test_changed_anchor_fails_loudly(tree, capsys):
    target = tree / pvo.TARGET
    target.write_text(target.read_text().replace("AutoWeightsLoader(self)", "AutoWeightsLoader(self )"))
    assert pvo.main(["--apply", "--vllm-root", str(tree)]) == 1
    assert "sha256" in capsys.readouterr().err
    assert pvo.main(["--apply", "--force", "--vllm-root", str(tree)]) == 1
    assert "matched 0 times" in capsys.readouterr().err
    assert pvo.MARKER not in target.read_text()  # nothing was written
