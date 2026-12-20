# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU-only tests for dsv41_vision_offload.py and patch_vision_offload.py.

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_vision_offload.py

The patch tests use the real vLLM 0.35.0 ``vl_model.py``: the installed package if
there is one, else ``$VLLM_ROOT``. They never modify the installed file.

In an image whose ``vl_model.py`` is already patched (``-vo1`` and later), give the patch
tests the pristine file the image keeps next to it:
  V=$(python3 -c 'import importlib.util as u, pathlib; \
      print(pathlib.Path(u.find_spec("vllm").origin).parent)')
  mkdir -p /tmp/pristine/vllm/models/deepseek_v41/nvidia
  cp $V/models/deepseek_v41/nvidia/vl_model.py.orig-vision-offload \
     /tmp/pristine/vllm/models/deepseek_v41/nvidia/vl_model.py
  VLLM_ROOT=/tmp/pristine/vllm python3 -m pytest -q -p no:cacheprovider test_vision_offload.py

The prefetch tests (``VLLM_DSV41_VISION_OFFLOAD_PREFETCH``) replace the CUDA streams with
a recorder and with a two-stream simulation; ``test_vision_offload_gpu.py`` is the GPU run.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import importlib.util
import logging
import os
import random
import shutil
import weakref
from collections import deque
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


# --- prefetch path: recorded schedule (operations run at once, in program order) -------

N_STAGES = LAYERS + 4  # patch_embed, blocks, norm, aligner.w1, aligner.w2


class Event:
    def __init__(self, tag):
        self.tag = tag
        self.done = False


class RecordingBackend:
    """Stands in for the CUDA streams: runs every operation immediately and logs it."""

    needs_pinned_arena = False

    def __init__(self, *, capturing=False, oom_on_alloc=(), corrupt_copy=None, supported=True):
        self.log: list[tuple] = []
        self.blocks: list[weakref.ref] = []
        self.max_live = 0
        self.is_capturing = capturing
        self.oom_on_alloc = set(oom_on_alloc)  # 1-based numbers of the allocations that fail
        self.corrupt_copy = corrupt_copy  # stage whose copy on the copy stream is damaged
        self.supported = supported
        self.allocs = 0

    def live(self) -> int:
        return sum(ref() is not None for ref in self.blocks)

    def supports(self, device) -> bool:
        return self.supported

    def capturing(self) -> bool:
        return self.is_capturing

    def main_stream(self, device):
        return "main"

    def new_copy_stream(self, device):
        return "copy"

    def alloc(self, nbytes, device):
        self.allocs += 1
        if self.allocs in self.oom_on_alloc:
            raise torch.OutOfMemoryError("fake: out of memory")
        block = torch.full((nbytes,), 0xA5, dtype=torch.uint8)
        self.blocks.append(weakref.ref(block))
        self.max_live = max(self.max_live, self.live())
        self.log.append(("alloc", nbytes))
        return block

    def copy(self, dst, src, stream, tag):
        self.log.append(("copy", stream, tag))
        dst.copy_(src)
        if stream == "copy" and tag == self.corrupt_copy:
            dst[3] ^= 0x01  # an exponent bit of the stage's first float32 weight

    def record(self, stream, tag):
        self.log.append(("record", stream, tag))
        return Event(tag)

    def wait(self, stream, event):
        self.log.append(("wait", stream, event.tag))

    def synchronize(self, stream):
        self.log.append(("sync", stream))

    def matches(self, device_bytes, host_bytes) -> bool:
        return torch.equal(device_bytes, host_bytes)


def bound(slot) -> torch.Tensor:
    """The tensor a stage's forward would read for this slot right now."""
    if slot.is_buffer:
        return slot.owner._buffers[slot.name]
    return slot.owner._parameters[slot.name].data


def mark_computes(offload, log: list) -> None:
    """Log ("compute", i) when stage i's forward starts (after the offload's pre-hook)."""
    for stage in offload.stages:
        stage.module.register_forward_pre_hook(
            lambda module, args, index=stage.index: log.append(("compute", index))
        )


def expected_pass(sizes) -> list[tuple]:
    """Section 5.2's schedule for one in-order pass over the tower."""
    log: list[tuple] = [("alloc", sizes[0]), ("alloc", sizes[1]), ("record", "main", ("A", 0))]
    for i in range(N_STAGES):
        log.append(("copy", "main", 0) if i == 0 else ("wait", "main", ("U", i)))
        if i + 1 < N_STAGES:
            # The buffer of stage i+1 was last read by stage i-1 (or is fresh: event A).
            log.append(("wait", "copy", ("C", i - 1) if i >= 1 else ("A", 0)))
            log.append(("copy", "copy", i + 1))
            log.append(("record", "copy", ("U", i + 1)))
        log.append(("compute", i))
        log.append(("record", "main", ("C", i)))
    return log


def prefetching(model, backend=None, **kwargs):
    backend = backend or RecordingBackend()
    offload = install(model, prefetch=True, prefetch_backend=backend, **kwargs)
    assert offload.prefetch is not None
    return offload, backend


def call_stage(model, index: int):
    """Call one stage module directly, the way an unexpected call order would."""
    x = torch.ones(6, DIM)
    if index == 0:
        return model.vision.patch_embed(torch.ones(6, 3, 2, 2))
    if index <= LAYERS:
        return model.vision.blocks[index - 1](x, torch.ones(1, DIM), torch.zeros(1, DIM))
    if index == LAYERS + 1:
        return model.vision.norm(x)
    if index == LAYERS + 2:
        return model.aligner.w1(x.to(torch.bfloat16))
    return model.aligner.w2(torch.ones(6, OUT, dtype=torch.bfloat16))


def test_torch_has_the_stream_api_the_cuda_backend_calls():
    # Attribute checks only: no GPU is needed to see that the names exist.
    assert callable(torch.cuda.Stream.wait_event)
    assert callable(torch.cuda.Stream.synchronize)
    assert callable(torch.cuda.Event.record)
    assert callable(torch.cuda.stream)
    assert callable(torch.cuda.current_stream)
    assert callable(torch.cuda.is_current_stream_capturing)
    assert issubclass(torch.OutOfMemoryError, RuntimeError)
    backend = vo._CudaBackend()
    assert backend.needs_pinned_arena
    assert not backend.supports(torch.device("cpu")) and backend.supports(torch.device("cuda:0"))
    assert {name for name in vars(vo._CudaBackend) if not name.startswith("_")} == {
        name for name in vars(RecordingBackend) if not name.startswith("_")
    } - {"live"}


def test_prefetch_is_off_by_default(on, monkeypatch, model, patches):
    monkeypatch.delenv(vo.ENV_PREFETCH, raising=False)
    offload = install(model, prefetch_backend=RecordingBackend())
    assert offload.prefetch is None
    with torch.inference_mode():
        model.eager(patches)
    stats = offload.stats
    assert stats.buffered_stages == stats.peak_buffer_bytes == 0
    assert stats.uploads == N_STAGES


def test_prefetch_env_switches(on, monkeypatch, model, caplog):
    monkeypatch.setenv(vo.ENV_PREFETCH, "1")
    monkeypatch.setenv(vo.ENV_PREFETCH_VERIFY, "3")
    caplog.set_level(logging.INFO)
    offload = install(model, prefetch_backend=RecordingBackend())
    assert offload.prefetch is not None and offload.prefetch.verify_left == 3
    assert sum("prefetch enabled: two device buffers" in m for m in caplog.messages) == 1


def test_stage_ranges_tile_the_arena(on, model):
    offload, _ = prefetching(model)
    end = 0
    for index, stage in enumerate(offload.stages):
        assert stage.index == index and stage.offset == end and stage.offset % vo.ARENA_ALIGN == 0
        for slot in stage.slots:
            assert slot.rel % vo.ARENA_ALIGN == 0
            assert slot.host.data_ptr() == offload.arena.data_ptr() + stage.offset + slot.rel
        last = stage.slots[-1]
        assert stage.span == last.rel + last.nbytes >= stage.nbytes
        end = stage.offset + -(-stage.span // vo.ARENA_ALIGN) * vo.ARENA_ALIGN
    assert end == offload.arena.numel()
    spans = [stage.span for stage in offload.stages]
    assert offload.prefetch.sizes == (max(spans[0::2]), max(spans[1::2]))


@pytest.mark.parametrize("path", ["eager", "packed"])
def test_prefetch_schedule_matches_the_design(on, model, patches, path):
    offload, backend = prefetching(model)
    mark_computes(offload, backend.log)
    with torch.inference_mode():
        getattr(model, path)(patches)
        getattr(model, path)(patches)
    log = backend.log
    one_pass = expected_pass(offload.prefetch.sizes)
    assert log == one_pass * 2  # the buffers are allocated again for the second pass

    first = log[: len(one_pass)]
    for i in range(N_STAGES):
        compute = first.index(("compute", i))
        if i == 0:
            assert first.index(("copy", "main", 0)) < compute
            continue
        # wait(U_i) precedes stage i, and U_i was recorded behind the copy of stage i.
        copied = first.index(("copy", "copy", i))
        assert first[copied + 1] == ("record", "copy", ("U", i))
        assert copied + 1 < first.index(("wait", "main", ("U", i))) < compute
        # copy(i) follows the wait for the last reader of its buffer: C_(i-2), or A.
        assert first[copied - 1] == ("wait", "copy", ("C", i - 2) if i >= 2 else ("A", 0))
        if i >= 2:
            assert first.index(("record", "main", ("C", i - 2))) < copied
    assert ("copy", "copy", 0) not in log and ("sync", "copy") not in log


@pytest.mark.parametrize("path", ["eager", "packed"])
def test_prefetch_outputs_are_bit_identical(on, model, patches, path):
    with torch.inference_mode():
        want = getattr(model, path)(patches).clone()
    offload, backend = prefetching(model)
    with torch.inference_mode():
        for _ in range(3):
            assert torch.equal(getattr(model, path)(patches), want)
    stats = offload.stats
    assert stats.uploads == stats.releases == stats.buffered_stages == 3 * N_STAGES
    assert stats.prefetched_stages == 3 * (N_STAGES - 1)  # all but the first stage of a pass
    assert stats.stale_prefetches == 0 and stats.resident_bytes == 0
    assert stats.uploaded_bytes == 3 * offload.nbytes


def test_prefetch_never_holds_more_than_two_buffers(on, model, patches):
    offload, backend = prefetching(model)
    lives = []
    for block in model.vision.blocks:
        block.register_forward_pre_hook(lambda module, args: lives.append(backend.live()))
    with torch.inference_mode():
        for _ in range(3):
            model.eager(patches)
            assert backend.live() == 0 and offload.prefetch.buffers is None
            assert offload.stats.buffer_bytes == 0
    assert lives == [2] * (3 * LAYERS) and backend.max_live == 2
    assert backend.allocs == 6  # two per pass, whatever the number of stages
    sizes = offload.prefetch.sizes
    assert [entry for entry in backend.log if entry[0] == "alloc"] == [
        ("alloc", sizes[0]),
        ("alloc", sizes[1]),
    ] * 3
    assert offload.stats.peak_buffer_bytes == sum(sizes) < offload.nbytes


def test_prefetch_binds_the_same_weights_as_the_shipped_path(on, model, patches):
    def run(tower, **kwargs):
        offload = install(tower, **kwargs)
        seen: dict[str, list] = {}

        def watch(stage):
            def hook(module, args):
                tensors = [bound(slot) for slot in stage.slots]
                assert not any(in_arena(offload, t) for t in tensors)
                names = [slot.name for slot in stage.slots]
                seen[stage.label] = [(name, t.clone()) for name, t in zip(names, tensors)]
                if offload.prefetch is not None:
                    buffer = offload.prefetch.buffers[stage.index % 2]
                    for slot, tensor in zip(stage.slots, tensors):
                        assert tensor.data_ptr() == buffer.data_ptr() + slot.rel

            return hook

        for stage in offload.stages:
            stage.module.register_forward_pre_hook(watch(stage))
        with torch.inference_mode():
            out = tower.eager(patches).clone()
        return seen, out

    shipped, want = run(copy.deepcopy(model))
    buffered, got = run(model, prefetch=True, prefetch_backend=RecordingBackend())
    assert torch.equal(got, want)
    assert list(buffered) == list(shipped) and len(shipped) == N_STAGES
    for label, tensors in shipped.items():
        assert len(tensors) == len(buffered[label])
        for (name, a), (other, b) in zip(tensors, buffered[label]):
            assert name == other and a.dtype == b.dtype and a.shape == b.shape, (label, name)
            assert torch.equal(a, b), (label, name)
    assert any(a.dtype == torch.bfloat16 for a in (t for ts in shipped.values() for _, t in ts))


def test_stale_prefetch_is_ordered_then_ignored(on, model, patches):
    reference = copy.deepcopy(model)
    with torch.inference_mode():
        want_block = call_stage(reference, 3).clone()
        want = reference.eager(patches).clone()
    offload, backend = prefetching(model)
    prefetch = offload.prefetch
    with torch.inference_mode():
        call_stage(model, 0)  # queues the copy of stage 1 ...
        assert list(prefetch.pending) == [1]
        backend.log.clear()
        got_block = call_stage(model, 3)  # ... but stage 3 comes next
        assert torch.equal(got_block, want_block)
        assert backend.log == [
            ("wait", "main", ("U", 1)),  # compute stream ordered after the unused copy
            ("copy", "main", 3),  # stage 3 itself: inline on the compute stream
            ("wait", "copy", ("C", 0)),
            ("copy", "copy", 4),
            ("record", "copy", ("U", 4)),
            ("record", "main", ("C", 3)),
        ]
        assert offload.stats.stale_prefetches == 1 and list(prefetch.pending) == [4]
        assert backend.live() == 2  # an unfinished pass keeps its two buffers, no more
        # A full pass afterwards: the queued copy of stage 4 is stale too, and nothing leaks.
        assert torch.equal(model.eager(patches), want)
    assert offload.stats.stale_prefetches == 2 and not prefetch.pending
    assert backend.live() == 0 and backend.max_live == 2 and backend.allocs == 2


def test_raising_stage_leaves_nothing_pending(on, model, patches, caplog):
    with torch.inference_mode():
        want = model.eager(patches).clone()
    offload, backend = prefetching(model)
    prefetch = offload.prefetch
    model.vision.blocks[2].fail = True
    for _ in range(2):
        with torch.inference_mode(), pytest.raises(RuntimeError, match="boom"):
            model.eager(patches)
        assert not prefetch.pending and prefetch.buffers is None and prefetch.active is None
        assert backend.live() == 0
        # The copy of stage 4 was queued when stage 3 raised: drained before the release.
        assert backend.log[-3:] == [
            ("copy", "copy", 4),
            ("record", "copy", ("U", 4)),
            ("sync", "copy"),
        ]
    stats = offload.stats
    assert stats.resident_bytes == 0 and stats.uploads == stats.releases
    assert all(not stage.resident and not stage.buffered for stage in offload.stages)
    assert all(in_arena(offload, p) for p in model.vision.parameters())
    assert sum("vision.blocks.2 raised" in m for m in caplog.messages) == 1  # logged once
    # The next pass uses the buffers again and is correct.
    model.vision.blocks[2].fail = False
    before = stats.buffered_stages
    with torch.inference_mode():
        assert torch.equal(model.eager(patches), want)
    assert stats.buffered_stages == before + N_STAGES and backend.live() == 0


def test_verify_counts_stages_and_logs_one_line(on, model, patches, caplog):
    caplog.set_level(logging.INFO)
    with torch.inference_mode():
        want = model.eager(patches).clone()
    offload, backend = prefetching(model, prefetch_verify=2)
    prefetch = offload.prefetch
    with torch.inference_mode():
        for done in (1, 2, 2):  # the third pass is past the verify budget
            assert torch.equal(model.eager(patches), want)
            assert prefetch.verified_passes == done
    assert prefetch.verified_stages == 2 * N_STAGES and prefetch.mismatches == 0
    assert prefetch.disabled is None and prefetch.verify_left == 0
    lines = [m for m in caplog.messages if "prefetch verified" in m]
    assert lines == [
        f"DSV4.1 vision offload: prefetch verified passes=2 stages={2 * N_STAGES} mismatches=0"
    ]
    assert offload.stats.buffered_stages == 3 * N_STAGES


def test_verify_detects_a_corrupted_upload(on, model, patches, caplog):
    caplog.set_level(logging.INFO)
    with torch.inference_mode():
        want = model.eager(patches).clone()
    # Without verify, the damaged copy of stage 3 changes the output: the fault is real.
    blind = copy.deepcopy(model)
    install(blind, prefetch=True, prefetch_backend=RecordingBackend(corrupt_copy=3))
    with torch.inference_mode():
        assert not torch.equal(blind.eager(patches), want)

    offload, backend = prefetching(model, RecordingBackend(corrupt_copy=3), prefetch_verify=5)
    prefetch = offload.prefetch
    with torch.inference_mode():
        # Caught before stage 3 computes; that stage and the rest take the shipped path.
        assert torch.equal(model.eager(patches), want)
        assert offload.stats.buffered_stages == 3 and offload.stats.uploads == N_STAGES
        assert prefetch.mismatches == 1 and prefetch.disabled == "verify mismatch"
        assert prefetch.buffers is None and not prefetch.pending and backend.live() == 0
        assert ("sync", "copy") in backend.log
        assert torch.equal(model.eager(patches), want)  # and for good
    assert offload.stats.buffered_stages == 3 and offload.stats.uploads == 2 * N_STAGES
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "MISMATCH at stage 3 (vision.blocks.2) after the upload" in (
        errors[0].getMessage()
    )
    lines = [m for m in caplog.messages if "prefetch verified" in m]
    assert lines == ["DSV4.1 vision offload: prefetch verified passes=0 stages=3 mismatches=1"]


def test_verify_detects_an_overwrite_during_the_stage(on, model, patches, caplog):
    caplog.set_level(logging.INFO)
    with torch.inference_mode():
        want = model.eager(patches).clone()
    offload, backend = prefetching(model, prefetch_verify=1)
    prefetch = offload.prefetch

    def scribble(module, args):  # runs after the upload was verified, before the forward
        if prefetch.buffers is not None:
            prefetch.buffers[4 % 2][5] ^= 0x01

    handle = model.vision.blocks[3].register_forward_pre_hook(scribble)  # stage 4
    with torch.inference_mode():
        model.eager(patches)
        assert prefetch.mismatches == 1 and prefetch.disabled == "verify mismatch"
        assert offload.stats.buffered_stages == 5 and backend.live() == 0
        handle.remove()
        assert torch.equal(model.eager(patches), want)
    assert offload.stats.buffered_stages == 5
    assert any(
        "MISMATCH at stage 4 (vision.blocks.3) after the compute" in m for m in caplog.messages
    )
    lines = [m for m in caplog.messages if "prefetch verified" in m]
    assert lines == ["DSV4.1 vision offload: prefetch verified passes=0 stages=4 mismatches=1"]


@pytest.mark.parametrize("failing", [1, 2])
def test_buffer_allocation_oom_falls_back_for_that_pass(on, model, patches, caplog, failing):
    with torch.inference_mode():
        want = model.eager(patches).clone()
    offload, backend = prefetching(model, RecordingBackend(oom_on_alloc={failing}))
    with torch.inference_mode():
        assert torch.equal(model.eager(patches), want)
        assert offload.stats.buffered_stages == 0 and offload.stats.uploads == N_STAGES
        assert backend.live() == 0 and offload.prefetch.buffers is None
        assert backend.allocs == failing  # one attempt per pass, not one per stage
        assert torch.equal(model.eager(patches), want)  # the next pass tries again
    assert offload.stats.buffered_stages == N_STAGES
    assert offload.stats.peak_resident_bytes == offload.largest_stage_bytes
    assert sum("out of memory allocating the two buffers" in m for m in caplog.messages) == 1


@pytest.mark.parametrize(
    "backend, text",
    [
        (RecordingBackend(capturing=True), "capturing a CUDA graph"),
        (RecordingBackend(supported=False), "not a CUDA device"),
    ],
)
def test_unusable_stream_or_device_takes_shipped_path(on, model, patches, caplog, backend, text):
    with torch.inference_mode():
        want = model.eager(patches).clone()
    offload, _ = prefetching(model, backend)
    with torch.inference_mode():
        for _ in range(2):
            assert torch.equal(model.eager(patches), want)
    stats = offload.stats
    assert stats.buffered_stages == 0 and backend.allocs == 0 and backend.log == []
    assert stats.uploads == stats.releases == 2 * N_STAGES
    assert stats.peak_resident_bytes == offload.largest_stage_bytes
    assert sum(text in m for m in caplog.messages) == 1  # logged once, not per stage


def test_real_backend_needs_a_page_locked_arena_and_a_cuda_input(on, model, patches, caplog):
    with torch.inference_mode():
        want = model.eager(patches).clone()
    # The engine's backend with a pageable arena: refused at install, one log line.
    offload = install(model, prefetch=True)
    assert offload.prefetch is None and not offload.pinned
    assert sum("arena is not page-locked" in m for m in caplog.messages) == 1
    with torch.inference_mode():
        assert torch.equal(model.eager(patches), want)
    assert offload.stats.uploads == N_STAGES


def test_buffers_above_the_cap_take_the_shipped_path(on, monkeypatch, model, patches, caplog):
    backend = RecordingBackend()
    offload = install(model, prefetch=True, prefetch_backend=backend, prefetch_max_mb=1e-4)
    assert offload.prefetch is None
    assert sum(f"above {vo.ENV_PREFETCH_MAX_MB}=0.0001" in m for m in caplog.messages) == 1
    with torch.inference_mode():
        model.eager(patches)
    assert offload.stats.uploads == N_STAGES and backend.allocs == 0
    # The cap comes from the environment by default: 160 MiB.
    assert vo._env_number(vo.ENV_PREFETCH_MAX_MB, vo.PREFETCH_MAX_MB_DEFAULT) == 160
    monkeypatch.setenv(vo.ENV_PREFETCH_MAX_MB, "0.0001")
    other = FakeModel().eval()
    assert install(other, prefetch=True, prefetch_backend=RecordingBackend()).prefetch is None


def test_nested_stage_takes_the_shipped_path(on, model, patches, caplog):
    with torch.inference_mode():
        want = model.eager(patches).clone()
        want_norm = model.vision.norm(torch.ones(6, DIM)).clone()
    offload, backend = prefetching(model)
    inner = []

    def reenter(module, args):  # another stage is called while vision.blocks.1 is active
        assert offload.prefetch.active.label == "vision.blocks.1"
        inner.append(model.vision.norm(torch.ones(6, DIM)).clone())
        assert offload.prefetch.active.label == "vision.blocks.1"

    model.vision.blocks[1].register_forward_pre_hook(reenter)
    with torch.inference_mode():
        for _ in range(2):
            assert torch.equal(model.eager(patches), want)
    assert all(torch.equal(out, want_norm) for out in inner) and len(inner) == 2
    stats = offload.stats
    assert stats.buffered_stages == 2 * N_STAGES and stats.uploads == 2 * (N_STAGES + 1)
    assert stats.resident_bytes == 0 and backend.live() == 0 and backend.max_live == 2
    assert sum("vision.norm was called inside vision.blocks.1" in m for m in caplog.messages) == 1


def test_remove_drops_the_buffers(on, model):
    offload, backend = prefetching(model)
    with torch.inference_mode():
        call_stage(model, 0)
    assert backend.live() == 2 and offload.prefetch.pending
    offload.remove()
    assert backend.live() == 0 and not offload.prefetch.pending
    assert backend.log[-1] == ("sync", "copy")


def test_buffers_left_by_inference_mode_are_replaced_outside_it(on, model, patches):
    with torch.inference_mode():
        want = model.eager(patches).clone()
    offload, backend = prefetching(model)
    with torch.inference_mode():
        call_stage(model, 0)  # an unfinished pass: its buffers are inference tensors
    with torch.no_grad():  # writing to those in place would raise here
        assert torch.equal(model.eager(patches), want)
    assert backend.allocs == 4 and ("sync", "copy") in backend.log and backend.live() == 0


# --- prefetch path: simulated streams (operations deferred, as on a GPU) --------------------


class SimBackend:
    """Two simulated streams and a caching-allocator model.

    Nothing runs when it is issued. ``drain`` executes the queued operations in an order
    picked by ``policy``, subject only to the event waits: any order a GPU could produce
    while Python runs arbitrarily far ahead. A block is reusable as soon as the host drops
    it, whatever is still queued, like blocks of torch's CUDA allocator.
    ``drop_waits`` removes one class of waits, to show that the tests notice.
    """

    needs_pinned_arena = False

    def __init__(self, seed=0, policy="random", drop_waits=()):
        self.queues = {"main": deque(), "copy": deque()}
        self.rng = random.Random(seed)
        self.policy = policy
        self.drop_waits = set(drop_waits)  # (stream, event kind) pairs
        self.pool: list[list] = []  # [block, weakref to the handle the host holds]
        self.reads: list[tuple[int, bool]] = []
        self.reused = 0

    def supports(self, device) -> bool:
        return True

    def capturing(self) -> bool:
        return False

    def main_stream(self, device):
        return "main"

    def new_copy_stream(self, device):
        return "copy"

    def alloc(self, nbytes, device):
        for entry in self.pool:
            if entry[1]() is None and entry[0].numel() == nbytes:
                self.reused += 1
                break
        else:
            entry = [torch.full((nbytes,), 0xA5, dtype=torch.uint8), None]
            self.pool.append(entry)
        handle = entry[0][:]
        entry[1] = weakref.ref(handle)
        return handle

    def copy(self, dst, src, stream, tag):
        self.queues[stream].append(("run", lambda: dst.copy_(src)))

    def record(self, stream, tag):
        event = Event(tag)
        self.queues[stream].append(("record", event))
        return event

    def wait(self, stream, event):
        if (stream, event.tag[0]) not in self.drop_waits:
            self.queues[stream].append(("wait", event))

    def synchronize(self, stream):
        self.drain(until=stream)

    def matches(self, device_bytes, host_bytes) -> bool:
        self.drain()
        return torch.equal(device_bytes, host_bytes)

    def on_main(self, fn) -> None:
        self.queues["main"].append(("run", fn))

    def foreign(self, sizes) -> None:
        """Another user of the compute stream: allocate, queue writes, free at once."""
        handles = [self.alloc(nbytes, None) for nbytes in sizes]
        blocks = [handle[:] for handle in handles]  # what the queued kernel keeps
        self.on_main(lambda: [block.fill_(0xFF) for block in blocks])

    def drain(self, until=None) -> None:
        def unfinished():
            return self.queues[until] if until else any(self.queues.values())

        while unfinished():
            ready = [
                name
                for name, queue in self.queues.items()
                if queue and not (queue[0][0] == "wait" and not queue[0][1].done)
            ]
            assert ready, "deadlock: every stream waits for an event that cannot complete"
            if self.policy == "random":
                name = self.rng.choice(ready)
            else:
                first = "copy" if self.policy == "copy-first" else "main"
                name = first if first in ready else ready[0]
            kind, payload = self.queues[name].popleft()
            if kind == "run":
                payload()
            elif kind == "record":
                payload.done = True


def watch_reads(offload, sim: SimBackend) -> None:
    """Queue, on the compute stream, a check of the weights each stage's kernels will read."""

    def watch(stage):
        def hook(module, args):
            pairs = [(bound(slot), slot.host) for slot in stage.slots]
            sim.on_main(
                lambda: sim.reads.append((stage.index, all(torch.equal(a, b) for a, b in pairs)))
            )

        return hook

    for stage in offload.stages:
        stage.module.register_forward_pre_hook(watch(stage))


def simulate(model, patches, sim: SimBackend, passes: int = 3, order=None) -> SimBackend:
    tower = copy.deepcopy(model)
    offload = install(tower, prefetch=True, prefetch_backend=sim)
    watch_reads(offload, sim)
    with torch.no_grad():  # not inference mode: the queued copies run after this block
        for _ in range(passes):
            sim.foreign(offload.prefetch.sizes)  # freed blocks, writes still queued: bait
            if order is None:
                tower.eager(patches)
            else:
                for index in order:
                    call_stage(tower, index)
        # Python is `passes` passes ahead of the "GPU": nothing has executed yet.
        assert not sim.reads and sim.queues["main"]
    sim.drain()
    assert offload.stats.buffered_stages == len(sim.reads)
    return sim


SCHEDULES = [("copy-first", 0), ("main-first", 0)] + [("random", seed) for seed in range(25)]


@pytest.mark.parametrize("policy, seed", SCHEDULES)
def test_simulated_streams_always_read_the_right_weights(on, model, patches, policy, seed):
    sim = simulate(model, patches, SimBackend(seed, policy))
    assert len(sim.reads) == 3 * N_STAGES and all(ok for _, ok in sim.reads)
    assert sim.reused >= 4  # the buffers did land on blocks other work had just freed


@pytest.mark.parametrize("seed", range(10))
def test_simulated_streams_survive_any_call_order(on, model, patches, seed):
    rng = random.Random(seed)
    order = [rng.randrange(N_STAGES) for _ in range(40)]
    for policy in ("copy-first", "main-first", "random"):
        sim = simulate(model, patches, SimBackend(seed, policy), passes=2, order=order)
        assert len(sim.reads) == 80 and all(ok for _, ok in sim.reads)


@pytest.mark.parametrize(
    "dropped, policy",
    [
        (("main", "U"), "main-first"),  # compute before its own upload
        (("copy", "C"), "copy-first"),  # upload over a buffer that is still being read
        (("copy", "A"), "copy-first"),  # upload into a block an older kernel still writes
    ],
)
def test_simulation_notices_each_missing_wait(on, model, patches, dropped, policy):
    # Negative control: remove one class of waits and the same check must fail.
    sim = simulate(model, patches, SimBackend(0, policy, drop_waits={dropped}))
    assert not all(ok for _, ok in sim.reads)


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
