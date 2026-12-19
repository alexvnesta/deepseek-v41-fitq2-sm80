# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Host-RAM residency for the DeepSeek-V4.1 vision tower, streamed to the GPU per stage.

Enabled with ``VLLM_DSV41_OFFLOAD_VISION_EMBED=1`` (off by default). Written from
scratch against vLLM 0.35.0's ``models/deepseek_v4/common/vision.py`` and
``models/deepseek_v41/nvidia/vl_model.py``; ``patch_vision_offload.py`` wires it in.
The environment variable name matches the one community SM80 overlays use, so
launch scripts stay portable; no code is shared with them.

What it does
  * The ViT and the aligner are *constructed on the CPU*, so their weights never
    occupy VRAM: not at load, not during vLLM's KV-cache sizing, not while idle.
  * After the checkpoint is loaded, every tower tensor is packed into one host
    arena (page-locked when CUDA is up).
  * The tower is split into *stages*: ``vision.patch_embed``, each
    ``vision.blocks[i]``, ``vision.norm``, ``aligner.w1``, ``aligner.w2``. A
    forward pre-hook copies one stage's tensors to the device of its input and a
    forward hook hands the parameters back to the host arena. Only one stage is
    resident at a time, so the transient is the largest stage (the aligner's first
    projection), not the whole tower.

Why stages and not the two top-level modules: vLLM runs multi-image batches
through ``vision.forward_packed`` / ``aligner.forward_packed``, which are plain
methods and bypass hooks on ``vision`` / ``aligner``. Every stage above is invoked
through ``__call__`` on both the eager and the packed path.

Safe with the language model's CUDA graphs (the encoder runs outside them, in
``EncoderRunner.execute_mm_encoder``) and with tensor parallelism (hooks are
rank-local; the TP all-reduces inside ``RowParallelLinear`` keep their order).
Not compatible with encoder CUDA graphs (``cudagraph_mm_encoder``), which bake
weight addresses into the graph: that combination is rejected at startup.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import torch
from torch import nn

try:  # vLLM's logger inside the engine; stdlib logging in unit tests.
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - exercised only outside vLLM
    import logging

    logger = logging.getLogger(__name__)

ENV_ENABLE = "VLLM_DSV41_OFFLOAD_VISION_EMBED"
ENV_PIN = "VLLM_DSV41_VISION_OFFLOAD_PIN"  # "0" keeps the arena pageable
ARENA_ALIGN = 64  # bytes; a multiple of every tensor element size

Mover = Callable[[torch.Tensor, torch.device], torch.Tensor]


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "0") == "1"


def check_config(vllm_config) -> None:
    """Reject engine configurations the offload cannot honor.

    Raises:
        ValueError: encoder CUDA graphs are enabled. A captured graph replays
            with the weight addresses it saw at capture time; offloaded weights
            are at a different (or no) device address on every call.
    """
    compilation = getattr(vllm_config, "compilation_config", None)
    if compilation is not None and getattr(compilation, "cudagraph_mm_encoder", False):
        raise ValueError(
            f"{ENV_ENABLE}=1 cannot be combined with cudagraph_mm_encoder=True: "
            "encoder CUDA graphs need the vision weights resident at fixed device "
            "addresses. Disable one of the two."
        )


def construction_device(vllm_config=None):
    """Context manager for building the tower: the CPU when offloading, else a no-op.

    Under vLLM's loader the default device is the GPU; entering ``torch.device("cpu")``
    makes the tower's parameters host tensors from the start, so no VRAM is ever
    allocated for them (and no hole is left in the allocator's segments).
    """
    if not enabled():
        return contextlib.nullcontext()
    if vllm_config is not None:
        check_config(vllm_config)
    return torch.device("cpu")


def _default_mover(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Page-locked source: the copy is queued on the current stream and the
    # kernels that follow on that stream see the data. Pageable source: torch
    # performs the copy synchronously. Either way no explicit sync is needed.
    return host.to(device=device, non_blocking=True)


@dataclass
class _Slot:
    """One parameter or buffer of a stage and its host-side tensor."""

    owner: nn.Module
    name: str
    is_buffer: bool
    host: torch.Tensor

    @property
    def nbytes(self) -> int:
        return self.host.numel() * self.host.element_size()

    def bind(self, tensor: torch.Tensor) -> None:
        if self.is_buffer:
            self.owner._buffers[self.name] = tensor
        else:
            self.owner._parameters[self.name].data = tensor


@dataclass
class OffloadStats:
    uploads: int = 0
    releases: int = 0
    uploaded_bytes: int = 0
    resident_bytes: int = 0
    peak_resident_bytes: int = 0


@dataclass
class _Stage:
    label: str
    module: nn.Module
    slots: list[_Slot] = field(default_factory=list)
    resident: bool = False

    @property
    def nbytes(self) -> int:
        return sum(slot.nbytes for slot in self.slots)


def _first_tensor_device(args: tuple, kwargs: dict) -> torch.device | None:
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor):
            return value.device
    return None


def _tensor_names(module: nn.Module, prefix: str) -> Iterator[tuple[str, nn.Module, str, bool]]:
    """Yield (qualified name, owner module, attribute, is_buffer) for every tensor."""
    for sub_name, sub in module.named_modules():
        base = f"{prefix}.{sub_name}" if sub_name else prefix
        for name, param in sub._parameters.items():
            if param is not None:
                yield f"{base}.{name}", sub, name, False
        for name, buf in sub._buffers.items():
            if buf is not None:
                yield f"{base}.{name}", sub, name, True


def tower_stages(vision: nn.Module, aligner: nn.Module) -> list[tuple[str, nn.Module]]:
    """The modules whose ``__call__`` brackets every weight access of the tower.

    Matches ``DeepseekV4ViT`` (``patch_embed``, ``blocks``, ``norm``) and
    ``DeepseekV4Aligner`` (``w1``, ``w2``) in vLLM 0.35.0.
    """
    missing = [
        f"{owner}.{attr}"
        for owner, mod, attrs in (
            ("vision", vision, ("patch_embed", "blocks", "norm")),
            ("aligner", aligner, ("w1", "w2")),
        )
        for attr in attrs
        if not isinstance(getattr(mod, attr, None), nn.Module)
    ]
    if missing:
        raise RuntimeError(
            "DSV4.1 vision offload: unexpected tower layout, missing "
            f"{', '.join(missing)}. This vLLM build is not the one the patch targets."
        )
    stages = [("vision.patch_embed", vision.patch_embed)]
    stages += [(f"vision.blocks.{i}", block) for i, block in enumerate(vision.blocks)]
    stages += [
        ("vision.norm", vision.norm),
        ("aligner.w1", aligner.w1),
        ("aligner.w2", aligner.w2),
    ]
    return stages


class VisionOffload:
    """Host arena plus per-stage upload/release hooks for one model's tower."""

    def __init__(
        self,
        stages: Iterable[tuple[str, nn.Module]],
        *,
        roots: Iterable[tuple[str, nn.Module]] = (),
        pin: bool | None = None,
        mover: Mover = _default_mover,
        force_upload: bool = False,
    ):
        self.mover = mover
        # Test hook: treat CPU inputs as a device to upload to, so the streaming
        # logic can be exercised without a GPU. Never set in the engine.
        self.force_upload = force_upload
        self.stats = OffloadStats()
        self.stages: list[_Stage] = []
        self.arena: torch.Tensor | None = None
        self.pinned = False
        self._handles: list = []

        claimed: dict[int, str] = {}
        for label, module in stages:
            stage = _Stage(label, module)
            for qualified, owner, name, is_buffer in _tensor_names(module, label):
                tensor = owner._buffers[name] if is_buffer else owner._parameters[name]
                if id(tensor) in claimed:
                    raise RuntimeError(
                        f"DSV4.1 vision offload: {qualified} is shared with "
                        f"{claimed[id(tensor)]}; tied tensors across stages are not supported."
                    )
                claimed[id(tensor)] = qualified
                stage.slots.append(_Slot(owner, name, is_buffer, tensor.detach()))
            if stage.slots:
                self.stages.append(stage)

        # Every tensor of the tower must belong to a stage. One that does not
        # would be read on the host while its input is on the GPU.
        uncovered = [
            qualified
            for prefix, root in roots
            for qualified, owner, name, is_buffer in _tensor_names(root, prefix)
            if id(owner._buffers[name] if is_buffer else owner._parameters[name]) not in claimed
        ]
        if uncovered:
            raise RuntimeError(
                "DSV4.1 vision offload: tensors outside every stage: "
                f"{', '.join(uncovered[:8])}{' ...' if len(uncovered) > 8 else ''}"
            )
        if not self.stages:
            raise RuntimeError("DSV4.1 vision offload: the tower has no tensors.")

        self._pack(pin)
        for stage in self.stages:
            self._handles.append(
                stage.module.register_forward_pre_hook(self._pre_hook(stage), with_kwargs=True)
            )
            # always_call: release even when the stage raises (e.g. out of memory),
            # so a failed image request cannot strand weights on the GPU.
            self._handles.append(
                stage.module.register_forward_hook(self._post_hook(stage), always_call=True)
            )

    # -- host arena -----------------------------------------------------------------

    @property
    def nbytes(self) -> int:
        return sum(stage.nbytes for stage in self.stages)

    @property
    def largest_stage_bytes(self) -> int:
        return max(stage.nbytes for stage in self.stages)

    def _pack(self, pin: bool | None) -> None:
        slots = [slot for stage in self.stages for slot in stage.slots]
        offsets: list[int] = []
        total = 0
        for slot in slots:
            offsets.append(total)
            total += -(-slot.nbytes // ARENA_ALIGN) * ARENA_ALIGN
        if pin is None:
            pin = os.environ.get(ENV_PIN, "1") != "0" and torch.cuda.is_available()
        arena = None
        if pin:
            try:
                arena = torch.empty(total, dtype=torch.uint8, pin_memory=True)
                self.pinned = True
            except Exception as exc:  # page-lock limit, no CUDA runtime, ...
                logger.warning(
                    "DSV4.1 vision offload: page-locked arena unavailable (%s); "
                    "using pageable host memory (slower uploads).",
                    exc,
                )
        if arena is None:
            arena = torch.empty(total, dtype=torch.uint8)
        for slot, offset in zip(slots, offsets):
            source = slot.host
            view = arena[offset : offset + slot.nbytes].view(source.dtype).view(source.shape)
            view.copy_(source)
            slot.host = view
            slot.bind(view)
        self.arena = arena

    # -- hooks ----------------------------------------------------------------------

    def _pre_hook(self, stage: _Stage):
        def hook(module, args, kwargs):
            device = _first_tensor_device(args, kwargs)
            if device is None or stage.resident:
                return None
            if device.type == "cpu" and not self.force_upload:
                return None  # input already on the host: run the stage in place
            for slot in stage.slots:
                slot.bind(self.mover(slot.host, device))
            stage.resident = True
            stats = self.stats
            stats.uploads += 1
            stats.uploaded_bytes += stage.nbytes
            stats.resident_bytes += stage.nbytes
            stats.peak_resident_bytes = max(stats.peak_resident_bytes, stats.resident_bytes)
            return None

        return hook

    def _post_hook(self, stage: _Stage):
        def hook(module, args, output):
            if stage.resident:
                for slot in stage.slots:
                    slot.bind(slot.host)
                stage.resident = False
                self.stats.releases += 1
                self.stats.resident_bytes -= stage.nbytes
            return None

        return hook

    def remove(self) -> None:
        """Detach the hooks (tensors stay on the host). For tests and teardown."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def install(
    model: nn.Module,
    *,
    pin: bool | None = None,
    mover: Mover = _default_mover,
    force_upload: bool = False,
):
    """Offload ``model.vision`` and ``model.aligner``; a no-op unless enabled.

    Call once, after the checkpoint has been loaded into the model. Returns the
    ``VisionOffload`` (also stored on ``model._dsv41_vision_offload``) or None when
    disabled or when the tower is stubbed out (``--language-model-only``, image
    limit 0, or a pipeline stage after the first).
    """
    if not enabled():
        return None
    existing = getattr(model, "_dsv41_vision_offload", None)
    if existing is not None:
        return existing
    vision = getattr(model, "vision", None)
    aligner = getattr(model, "aligner", None)
    if not (
        isinstance(vision, nn.Module)
        and isinstance(aligner, nn.Module)
        and next(vision.parameters(), None) is not None
        and next(aligner.parameters(), None) is not None
    ):
        logger.info(
            "DSV4.1 vision offload: no vision tower on this rank (images disabled); nothing to do."
        )
        return None
    on_device = sorted(
        {
            str(p.device)
            for tower in (vision, aligner)
            for p in tower.parameters()
            if p.device.type != "cpu"
        }
    )
    if on_device:
        # construction_device() was not applied (partial patch) or another
        # offloader mapped the weights; refuse rather than double-manage them.
        raise RuntimeError(
            f"DSV4.1 vision offload: tower weights are on {on_device}, expected the CPU. "
            "Apply patch_vision_offload.py completely and do not combine it with "
            "--cpu-offload-gb for the tower."
        )
    offload = VisionOffload(
        tower_stages(vision, aligner),
        roots=(("vision", vision), ("aligner", aligner)),
        pin=pin,
        mover=mover,
        force_upload=force_upload,
    )
    # object.__setattr__: keep the helper out of nn.Module's submodule registry.
    object.__setattr__(model, "_dsv41_vision_offload", offload)
    gib = 1 << 30
    logger.info(
        "DSV4.1 vision offload: %d tensors in %d stages, %.3f GiB in %s host memory, "
        "0 B on the GPU at rest; largest per-stage transient %.1f MiB.",
        sum(len(s.slots) for s in offload.stages),
        len(offload.stages),
        offload.nbytes / gib,
        "page-locked" if offload.pinned else "pageable",
        offload.largest_stage_bytes / (1 << 20),
    )
    return offload
