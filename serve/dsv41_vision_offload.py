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

Optional prefetch (``VLLM_DSV41_VISION_OFFLOAD_PREFETCH=1``, off by default)
  The default path uploads a stage tensor by tensor on the compute stream, so the
  GPU timeline is copy(i), compute(i), copy(i+1), ... . With the switch on, stage
  i+1 is copied while stage i computes: two fixed device buffers (stage i lives in
  buffer ``i % 2``), one memcpy per stage from the page-locked arena on a dedicated
  copy stream, and explicit events for the ordering (see ``_Prefetch``). At most the
  two buffers are resident, and they are dropped at the end of every pass.
  ``VLLM_DSV41_VISION_OFFLOAD_PREFETCH_MAX_MB`` (default 160) caps the two buffers;
  ``VLLM_DSV41_VISION_OFFLOAD_PREFETCH_VERIFY=N`` compares every buffer with a fresh
  upload during the first N passes (slow: it synchronizes) and logs one summary line.
  Whenever a precondition fails the stage takes the default per-tensor path.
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
ENV_PREFETCH = "VLLM_DSV41_VISION_OFFLOAD_PREFETCH"  # "1": copy stage i+1 during stage i
ENV_PREFETCH_MAX_MB = "VLLM_DSV41_VISION_OFFLOAD_PREFETCH_MAX_MB"
ENV_PREFETCH_VERIFY = "VLLM_DSV41_VISION_OFFLOAD_PREFETCH_VERIFY"  # passes to verify
PREFETCH_MAX_MB_DEFAULT = 160.0

Mover = Callable[[torch.Tensor, torch.device], torch.Tensor]


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "0") == "1"


def prefetch_enabled() -> bool:
    return os.environ.get(ENV_PREFETCH, "0") == "1"


def _env_number(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("DSV4.1 vision offload: ignoring %s=%r (not a number).", name, raw)
        return default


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
    rel: int = 0  # byte offset inside the stage's arena range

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
    # Prefetch path only (all zero while it is off).
    buffered_stages: int = 0  # stages that ran from a device buffer
    prefetched_stages: int = 0  # ... whose copy was queued ahead on the copy stream
    stale_prefetches: int = 0  # queued copies the next stage did not use
    buffer_bytes: int = 0  # device buffers currently allocated
    peak_buffer_bytes: int = 0


@dataclass
class _Stage:
    label: str
    module: nn.Module
    slots: list[_Slot] = field(default_factory=list)
    resident: bool = False
    index: int = 0  # position in VisionOffload.stages
    offset: int = 0  # the stage's contiguous arena range is [offset, offset + span)
    span: int = 0
    buffered: bool = False  # resident through a prefetch buffer, not per-tensor uploads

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


class _CudaBackend:
    """The stream and event operations of the prefetch path.

    They sit behind one small object so the CPU tests can substitute a recorder or a
    simulated pair of streams. ``tag`` arguments only label an operation for those.
    """

    needs_pinned_arena = True  # a pageable source would make every copy block the host

    def supports(self, device: torch.device) -> bool:
        return device.type == "cuda"

    def capturing(self) -> bool:
        return torch.cuda.is_current_stream_capturing()

    def main_stream(self, device: torch.device):
        return torch.cuda.current_stream(device)

    def new_copy_stream(self, device: torch.device):
        return torch.cuda.Stream(device=device)

    def alloc(self, nbytes: int, device: torch.device) -> torch.Tensor:
        # Called under the compute stream: the block belongs to that stream's pool.
        return torch.empty(nbytes, dtype=torch.uint8, device=device)

    def copy(self, dst: torch.Tensor, src: torch.Tensor, stream, tag: int) -> None:
        """Queue one host-to-device memcpy on ``stream`` (page-locked source: no host wait)."""
        with torch.cuda.stream(stream):
            dst.copy_(src, non_blocking=True)

    def record(self, stream, tag: tuple[str, int]):
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def wait(self, stream, event) -> None:
        stream.wait_event(event)  # orders the stream's *future* work; returns at once

    def synchronize(self, stream) -> None:
        stream.synchronize()

    def matches(self, device_bytes: torch.Tensor, host_bytes: torch.Tensor) -> bool:
        """Verify mode: compare with a fresh blocking upload on the current stream."""
        return bool(torch.equal(device_bytes, host_bytes.to(device_bytes.device)))


class _Prefetch:
    """Two fixed device buffers plus stream events: stage i+1 is copied while stage i computes.

    Stage i lives in ``buffers[i % 2]``. Events: ``U_i`` is recorded on the copy stream
    behind the upload of stage i; ``C_i`` on the compute stream behind the kernels of stage
    i; ``A`` on the compute stream right after the buffers were allocated.

      compute stream: wait U_i, compute i, record C_i, wait U_(i+1), compute i+1, ...
      copy stream:    wait C_(i-1) (or A), copy i+1, record U_(i+1), ...

    * No deadlock: ``U_(i+1)`` needs ``C_(i-1)``, which needs ``U_(i-1)``; every dependency
      points backward.
    * No overwrite: a buffer is written only after the event of its last reader and read
      only after the event of its writer.
    * No allocator reuse hazard on acquire: the caching allocator hands a block the compute
      stream has just freed to the next allocation on that stream, while kernels queued
      there may still touch it. Only work on the compute stream is ordered after them, so
      the copy stream waits for ``A`` before its first write into a new buffer.
    * Safe release: the buffers return to the compute stream's pool after the last stage,
      whose kernels waited for the last copy; on any irregular exit only after the copy
      stream has been synchronized.
    * Bounded VRAM: the two buffers, however far Python runs ahead of the GPU.

    Not thread-safe: like the hooks, it is driven by the one thread that runs the encoder.
    """

    def __init__(
        self,
        stages: list[_Stage],
        arena: torch.Tensor,
        stats: OffloadStats,
        backend,
        verify_passes: int = 0,
    ):
        self.stages = stages
        self.stats = stats
        self.backend = backend
        self.host = [arena[stage.offset : stage.offset + stage.span] for stage in stages]
        self.sizes = (
            max(stage.span for stage in stages[0::2]),
            max((stage.span for stage in stages[1::2]), default=0),
        )
        self.verify_left = max(0, verify_passes)
        self.verified_passes = 0
        self.verified_stages = 0
        self.mismatches = 0
        self.disabled: str | None = None  # the reason, once the path is off for good
        self.suspended = False  # buffer allocation ran out of memory: off until the next pass
        self.device: torch.device | None = None
        self.alloc_stream = None  # compute stream the buffers were allocated under
        self.main = None  # compute stream of the active stage
        self.copy_stream = None
        self.buffers: list[torch.Tensor] | None = None
        self.pending: dict[int, object] = {}  # stage index -> U event of a queued copy
        self.last_use: list = [None, None]  # per buffer: A, or C of its latest reader
        self.active: _Stage | None = None
        self._logged: set[str] = set()

    # -- stage entry and exit -------------------------------------------------------

    def begin(self, stage: _Stage, device: torch.device) -> bool:
        """Pre-hook: put ``stage`` in its buffer and bind it. False: use per-tensor uploads."""
        if self.disabled is not None:
            return False
        if stage.index == 0:
            self.suspended = False
        elif self.suspended:
            return False
        backend = self.backend
        if not backend.supports(device):
            return self._decline("device", f"the stage input is on {device}, not a CUDA device")
        if self.active is not None:
            return self._decline(
                "nested", f"{stage.label} was called inside {self.active.label}"
            )
        if backend.capturing():
            return self._decline("capturing", "the current stream is capturing a CUDA graph")
        main = backend.main_stream(device)
        try:
            self._ensure_buffers(device, main)
        except torch.OutOfMemoryError:
            self.suspended = True
            return self._decline(
                "oom",
                f"out of memory allocating the two buffers ({self._sizes_text()}); "
                "retried at the next pass",
            )
        assert self.buffers is not None
        index = stage.index
        self.active, self.main = stage, main
        try:
            event = self.pending.pop(index, None)
            for stale in self.pending.values():
                # Unexpected call order: order the compute stream after every queued copy.
                backend.wait(main, stale)
            self.stats.stale_prefetches += len(self.pending)
            self.pending.clear()
            buffer = self.buffers[index % 2]
            if event is not None:
                backend.wait(main, event)  # the weights are in the buffer before the first kernel
                self.stats.prefetched_stages += 1
            else:
                # First stage of a pass, or nothing was queued: inline, ordered as today.
                backend.copy(buffer[: stage.span], self.host[index], main, index)
            if self.verify_left > 0 and not self._verify(stage, "after the upload"):
                return False
            for slot in stage.slots:
                view = buffer[slot.rel : slot.rel + slot.nbytes]
                slot.bind(view.view(slot.host.dtype).view(slot.host.shape))
            following = index + 1
            if following < len(self.stages):
                target = self.buffers[following % 2]
                last_use = self.last_use[following % 2]
                if last_use is not None:
                    backend.wait(self.copy_stream, last_use)
                span = self.stages[following].span
                backend.copy(target[:span], self.host[following], self.copy_stream, following)
                self.pending[following] = backend.record(self.copy_stream, ("U", following))
        except BaseException:
            for slot in stage.slots:
                slot.bind(slot.host)
            self.abort()
            raise
        self.stats.buffered_stages += 1
        return True

    def end(self, stage: _Stage, raised: bool) -> None:
        """Post-hook of a buffered stage, after its slots went back to the host arena."""
        self.active = None
        if self.buffers is None:
            return
        if raised:
            self._warn_once(
                "raised",
                f"{stage.label} raised; queued copies were drained and the buffers dropped",
            )
            self.abort()
            return
        if self.verify_left > 0 and not self._verify(stage, "after the compute"):
            return
        if self.verify_left > 0:
            self.verified_stages += 1
        self.last_use[stage.index % 2] = self.backend.record(self.main, ("C", stage.index))
        if stage.index == len(self.stages) - 1:
            self._finish_pass()

    def abort(self) -> None:
        """Forget every queued copy and drop the buffers. Safe at any point."""
        if self.buffers is not None and self.copy_stream is not None:
            try:
                # The buffers go back to the compute stream's pool: no copy may be in flight.
                self.backend.synchronize(self.copy_stream)
            except Exception as exc:  # e.g. a CUDA error that also failed the stage
                logger.warning("DSV4.1 vision offload: copy stream synchronize failed: %s", exc)
        self.pending.clear()
        self._drop_buffers()
        self.active = None

    # -- internals ----------------------------------------------------------------------

    def _ensure_buffers(self, device: torch.device, main) -> None:
        if self.buffers is not None and (
            device != self.device
            or main != self.alloc_stream
            # In-place writes to an inference tensor are only legal in inference mode.
            or (self.buffers[0].is_inference() and not torch.is_inference_mode_enabled())
        ):
            self.abort()
        if self.buffers is not None:
            return
        backend = self.backend
        if self.copy_stream is None or device != self.device:
            self.copy_stream = backend.new_copy_stream(device)
        buffers: list[torch.Tensor] = []
        try:
            for size in self.sizes:
                buffers.append(backend.alloc(size, device))
        except BaseException:
            buffers.clear()  # free a partial allocation before the fallback allocates
            raise
        self.buffers, self.device, self.alloc_stream = buffers, device, main
        born = backend.record(main, ("A", 0))
        self.last_use = [born, born]
        stats = self.stats
        stats.buffer_bytes = sum(self.sizes)
        stats.peak_buffer_bytes = max(stats.peak_buffer_bytes, stats.buffer_bytes)
        if "active" not in self._logged:
            self._logged.add("active")
            logger.info(
                "DSV4.1 vision offload: prefetch active on %s: device buffers %s, "
                "allocated for each pass and dropped after its last stage.",
                device,
                self._sizes_text(),
            )

    def _drop_buffers(self) -> None:
        self.buffers = None
        self.last_use = [None, None]
        self.stats.buffer_bytes = 0

    def _finish_pass(self) -> None:
        if self.pending:  # cannot happen: the last stage queues nothing
            self.abort()
        else:
            self._drop_buffers()
        if self.verify_left > 0:
            self.verified_passes += 1
            self.verify_left -= 1
            if self.verify_left == 0:
                self._log_verify()

    def _verify(self, stage: _Stage, when: str) -> bool:
        assert self.buffers is not None
        device_bytes = self.buffers[stage.index % 2][: stage.span]
        if self.backend.matches(device_bytes, self.host[stage.index]):
            return True
        self.mismatches += 1
        self.verify_left = 0
        self.disabled = "verify mismatch"
        logger.error(
            "DSV4.1 vision offload: prefetch verify MISMATCH at stage %d (%s) %s: the "
            "device buffer differs from the host arena. Prefetch is off for the rest of "
            "this process; per-tensor uploads from here on.",
            stage.index,
            stage.label,
            when,
        )
        self._log_verify()
        self.abort()
        return False

    def _log_verify(self) -> None:
        logger.info(
            "DSV4.1 vision offload: prefetch verified passes=%d stages=%d mismatches=%d",
            self.verified_passes,
            self.verified_stages,
            self.mismatches,
        )

    def _sizes_text(self) -> str:
        mib = 1 << 20
        return f"{self.sizes[0] / mib:.1f} + {self.sizes[1] / mib:.1f} MiB"

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.warning("DSV4.1 vision offload: prefetch: %s (logged once).", message)

    def _decline(self, key: str, reason: str) -> bool:
        self._warn_once(key, f"not used, {reason}; per-tensor uploads instead")
        return False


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
        prefetch: bool | None = None,
        prefetch_backend=None,
        prefetch_max_mb: float | None = None,
        prefetch_verify: int | None = None,
    ):
        self.mover = mover
        # Test hook: treat CPU inputs as a device to upload to, so the streaming
        # logic can be exercised without a GPU. Never set in the engine.
        self.force_upload = force_upload
        self.stats = OffloadStats()
        self.stages: list[_Stage] = []
        self.arena: torch.Tensor | None = None
        self.pinned = False
        self.prefetch: _Prefetch | None = None  # None: the per-tensor path only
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
        if prefetch_enabled() if prefetch is None else prefetch:
            self.prefetch = self._make_prefetch(prefetch_backend, prefetch_max_mb, prefetch_verify)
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
        # The arena is laid out stage by stage, so a stage is one contiguous range.
        cursor = 0
        for index, stage in enumerate(self.stages):
            stage.index = index
            stage.offset = offsets[cursor]
            for slot in stage.slots:
                slot.rel = offsets[cursor] - stage.offset
                stage.span = slot.rel + slot.nbytes
                cursor += 1

    def _make_prefetch(
        self, backend, max_mb: float | None, verify: int | None
    ) -> _Prefetch | None:
        """The two-buffer path, or None (with one log line) when it cannot be used here."""
        if backend is None:
            backend = _CudaBackend()
        if backend.needs_pinned_arena and not self.pinned:
            logger.warning(
                "DSV4.1 vision offload: prefetch not used: the host arena is not page-locked, "
                "so every copy would block the host; per-tensor uploads instead."
            )
            return None
        if max_mb is None:
            max_mb = _env_number(ENV_PREFETCH_MAX_MB, PREFETCH_MAX_MB_DEFAULT)
        if verify is None:
            verify = int(_env_number(ENV_PREFETCH_VERIFY, 0))
        assert self.arena is not None
        state = _Prefetch(self.stages, self.arena, self.stats, backend, verify_passes=verify)
        if sum(state.sizes) > max_mb * (1 << 20):
            logger.warning(
                "DSV4.1 vision offload: prefetch not used: the two buffers need %s, above "
                "%s=%g; per-tensor uploads instead.",
                state._sizes_text(),
                ENV_PREFETCH_MAX_MB,
                max_mb,
            )
            return None
        logger.info(
            "DSV4.1 vision offload: prefetch enabled: two device buffers, %s (stage i in "
            "buffer i %% 2), one copy per stage on a dedicated stream; verify passes=%d.",
            state._sizes_text(),
            state.verify_left,
        )
        return state

    # -- hooks ----------------------------------------------------------------------

    def _pre_hook(self, stage: _Stage):
        def hook(module, args, kwargs):
            device = _first_tensor_device(args, kwargs)
            if device is None or stage.resident:
                return None
            if device.type == "cpu" and not self.force_upload:
                return None  # input already on the host: run the stage in place
            if self.prefetch is not None and self.prefetch.begin(stage, device):
                stage.buffered = True  # bound to views of a device buffer
            else:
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
                if stage.buffered:
                    stage.buffered = False
                    # A stage that raised reaches this hook with output None (always_call).
                    self.prefetch.end(stage, raised=output is None)
            return None

        return hook

    def remove(self) -> None:
        """Detach the hooks (tensors stay on the host). For tests and teardown."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self.prefetch is not None:
            self.prefetch.abort()


def install(
    model: nn.Module,
    *,
    pin: bool | None = None,
    mover: Mover = _default_mover,
    force_upload: bool = False,
    prefetch: bool | None = None,
    prefetch_backend=None,
    prefetch_max_mb: float | None = None,
    prefetch_verify: int | None = None,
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
        prefetch=prefetch,
        prefetch_backend=prefetch_backend,
        prefetch_max_mb=prefetch_max_mb,
        prefetch_verify=prefetch_verify,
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
