# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Copy-Engine PCIe TP=2 AllReduce and eager split-half prefill overlap for SM80.

Designed for DeepSeek-V4.1-Flash FITQ 2.0 on dual NVIDIA A100 80GB PCIe
(``sm_80``, PCIe Gen4 x16 P2P ``NODE`` topology, TP=2, vLLM 0.35.0).

Why this module exists
----------------------
On PCIe-only TP=2 A100, every eager prefill chunk of DeepSeek-V4.1 runs ~80
AllReduces of shape ``[M, 5120]`` BF16 (``5.0 MiB`` at ``M=512``, ``10.0 MiB``
at ``M=1024``, ``20.0 MiB`` at ``M=2048``):
  - For ``129 <= M <= 819`` (``< 8 MiB``, including ``M=512`` and SWA replay
    layers), vLLM's ``CustomAllreduce`` executes ``cross_device_reduce`` using
    SM-driven remote PCIe reads (``~6.6 GB/s``, ``0.79 ms/call``, ``~63 ms/step``).
  - For ``M >= 820`` (``>= 8 MiB``, ``M=1024..2048``), vLLM falls through to
    PyNCCL Ring (``~0.48-1.05 ms/call``, ``~43-84 ms/step``), which also
    occupies SMs and cannot safely run on a side stream alongside compute.

``AmpereCEAllReduce`` replaces eager prefill TP=2 AllReduces with a symmetric
1-hop **Copy-Engine DMA push** on a dedicated unpooled CUDA side stream
(``new_unpooled_stream()``):
  1. Zero local staging copy of ``x``: DMA pushes ``x`` directly from local
     memory into the peer's ``symm_mem`` receive slot via UVA P2P DMA
     (``cuMemcpyDtoDAsync`` / ``cudaMemcpyPeerAsync`` -> hardware Copy Engine,
     0 SMs during the transfer, full-duplex PCIe Gen4 ~22-25 GB/s).
  2. **Zero PyTorch ``CUDACachingAllocator`` touches on ``ce_stream``:**
     ``ce_stream`` ONLY runs driver DMA + ``symm_mem``/memop sync into
     pre-allocated ``symm_mem`` slots — NEVER allocates tensors on ``ce_stream``
     and NEVER calls ``record_stream(ce_stream)``. This avoids creating a
     separate per-stream allocator pool (which otherwise fragments reservations
     by ``~0.8–0.9 GiB`` during ``profile_run`` and shrinks GPU KV cache).
  3. Local IEEE FP32-accumulated BF16 sum (``torch.add(x, recv, out=out)``)
     and peer ``FREE`` signaling run strictly on the caller stream AFTER
     ``caller_stream.wait_event(copy_done_ev)``, yielding bit-identical outputs
     on both ranks (zero ``--use_fast_math``) with zero races.
  4. **Strict Eager-Only:** NEVER runs inside CUDA graphs
     (``torch.cuda.is_current_stream_capturing()`` MUST be False).

Split-Half Prefill Compute-AllReduce Overlap (Zero MoE Double Weight Reads!)
----------------------------------------------------------------------------
At ``M=512..2048``, splitting the 384-expert routed MoE into two ``M/2`` calls
would read ``~1.80 GB`` of routed expert weights TWICE per layer (``+1.0 ms``
HBM penalty > ``0.22-0.43 ms`` AR saved -> net regression!). Instead, we keep
routed MoE strictly **monolithic** (1 read of 384 experts per layer) and split
ONLY the tiny-weight, compute-bound dense projections around both AR boundaries:
  - **Boundary B (Attention -> FFN):**
    * Overlap ``CE_AR(x_attn[0:M0])`` with ``attn._o_proj(H1)`` (``wo_a + wo_b``).
    * Overlap ``CE_AR(x_attn[M0:M])`` with ``mhc_ffn(H0)`` + ``shared_experts(H0)``
      + ``gate(H0)``.
    * Run ONE monolithic ``routed_experts`` on full ``h_ffn [0:M]``.
  - **Boundary A (FFN -> Next-Layer Attention, ``mode="full"``):**
    * Immediately after ``routed_out[:M0] += shared_0``, launch
      ``CE_AR(x_ffn[0:M0])`` and overlap it with ``shared_experts(H1)``.
    * Launch ``CE_AR(x_ffn[M0:M])`` and hand ``PendingSplitAR`` to Layer ``i+1``,
      which overlaps ``CE_AR(x_ffn[M0:M])`` with ``mhc_attn(H0)`` +
      ``attn._run_parallel_input_projections(H0)`` + ``_split_qkv_and_norm(H0)``
      + ``attn._wq_b_proj(H0)``.
    * Run KV insert, compressor, indexer, and ``sparse_mla`` ONCE on full ``M``.

Environment Variables
---------------------
  - ``VLLM_DSV41_PREFILL_AR_OVERLAP``: ``0`` (default) or ``1`` to enable.
  - ``VLLM_DSV41_PREFILL_AR_OVERLAP_MIN_M``: minimum eager tokens for CE-AR
    (default ``512``).
  - ``VLLM_DSV41_PREFILL_AR_OVERLAP_SPLIT_MIN_M``: minimum tokens for split-half
    overlap (default ``max(MIN_M, 1536)`` so mixed ``LPT=512/1024`` steps stay
    on zero-split ``ce_only`` with zero extra launch overhead while ``M=2048``
    solo prefill chunks engage ``mode=full`` split-half overlap).
  - ``VLLM_DSV41_PREFILL_AR_OVERLAP_MODE``: ``full`` (default), ``attn``, or
    ``ce_only``.
  - ``VLLM_DSV41_CE_AR_SLOT_ROWS``: rows per ping-pong slot (default ``1024``;
    ``2 * 1024 * 5120 * 2B = 20 MiB``/GPU; ``M > slot_rows`` auto-chunks).
  - ``VLLM_DSV41_CE_AR_SYNC_MODE``: ``auto`` (default -> ``symm_mem``),
    ``symm_mem``, or ``memop``.
  - ``VLLM_DSV41_CE_AR_COPY_API``: ``auto`` (default -> ``dtod``), ``dtod``,
    or ``peer``.
  - ``VLLM_DSV41_CE_AR_TIMEOUT_MS``: ``symm_mem`` signal timeout in ms
    (default ``30000``).
"""

from __future__ import annotations

import logging
import os
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # standalone / CPU unit-test environments without vllm
    logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment variable names & constants
# ---------------------------------------------------------------------------

ENV_ENABLE = "VLLM_DSV41_PREFILL_AR_OVERLAP"
ENV_MIN_M = "VLLM_DSV41_PREFILL_AR_OVERLAP_MIN_M"
ENV_SPLIT_MIN_M = "VLLM_DSV41_PREFILL_AR_OVERLAP_SPLIT_MIN_M"
ENV_MODE = "VLLM_DSV41_PREFILL_AR_OVERLAP_MODE"
ENV_SLOT_ROWS = "VLLM_DSV41_CE_AR_SLOT_ROWS"
ENV_SYNC_MODE = "VLLM_DSV41_CE_AR_SYNC_MODE"
ENV_COPY_API = "VLLM_DSV41_CE_AR_COPY_API"
ENV_TIMEOUT_MS = "VLLM_DSV41_CE_AR_TIMEOUT_MS"

DEFAULT_MIN_M = 512
DEFAULT_SPLIT_MIN_M = 1536  # mixed LPT=512/1024 -> zero-split ce_only; M=2048 -> full overlap
MIN_HALF_M_FOR_PREFILL_LINEAR = 192  # fitq2_linear_prefill_a8 threshold
DEFAULT_SLOT_ROWS = 1024
NUM_SLOTS = 2
FLAG_STRIDE_BYTES = 128  # cacheline-padded uint32 flags in memop mode
FLAG_TAIL_BYTES = 4096

MODE_TO_ID: dict[str, int] = {"ce_only": 0, "attn": 1, "full": 2}
SYNC_TO_ID: dict[str, int] = {"auto": 0, "symm_mem": 1, "memop": 2}
COPY_TO_ID: dict[str, int] = {"auto": 0, "dtod": 1, "peer": 2}

# Process-wide singleton built by init_ce_all_reduce()
_ce_all_reduce: "AmpereCEAllReduce | None" = None


# ---------------------------------------------------------------------------
# Configuration parsing & validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefillARConfig:
    """Validated runtime settings for SM80 Copy-Engine AR & split-half overlap."""

    enabled: bool
    min_m: int
    split_min_m: int
    mode: str  # "ce_only" | "attn" | "full"
    slot_rows: int
    sync_mode: str  # "auto" | "symm_mem" | "memop"
    copy_api: str  # "auto" | "dtod" | "peer"
    timeout_ms: int

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "PrefillARConfig":
        src = os.environ if env is None else env
        raw_en = src.get(ENV_ENABLE, "0").strip().lower()
        if raw_en in ("", "0", "false", "no", "off"):
            enabled = False
        elif raw_en in ("1", "true", "yes", "on"):
            enabled = True
        else:
            raise ValueError(f"{ENV_ENABLE} must be 0 or 1, got {raw_en!r}")

        min_m = int(src.get(ENV_MIN_M, str(DEFAULT_MIN_M)).strip() or DEFAULT_MIN_M)
        if min_m < 1:
            raise ValueError(f"{ENV_MIN_M} must be >= 1, got {min_m}")

        default_split_min = max(min_m, DEFAULT_SPLIT_MIN_M)
        raw_split = src.get(ENV_SPLIT_MIN_M, "").strip()
        split_min_m = int(raw_split) if raw_split else default_split_min
        if split_min_m < 32:
            raise ValueError(f"{ENV_SPLIT_MIN_M} must be >= 32, got {split_min_m}")

        mode = (src.get(ENV_MODE, "full").strip().lower() or "full")
        if mode == "split_attn":
            mode = "attn"
        if mode not in MODE_TO_ID:
            raise ValueError(
                f"{ENV_MODE} must be one of {sorted(MODE_TO_ID)}, got {mode!r}"
            )

        slot_rows = int(
            src.get(ENV_SLOT_ROWS, str(DEFAULT_SLOT_ROWS)).strip() or DEFAULT_SLOT_ROWS
        )
        if slot_rows < 64:
            raise ValueError(f"{ENV_SLOT_ROWS} must be >= 64, got {slot_rows}")

        sync_mode = (src.get(ENV_SYNC_MODE, "auto").strip().lower() or "auto")
        if sync_mode not in SYNC_TO_ID:
            raise ValueError(
                f"{ENV_SYNC_MODE} must be one of {sorted(SYNC_TO_ID)}, got {sync_mode!r}"
            )

        copy_api = (src.get(ENV_COPY_API, "auto").strip().lower() or "auto")
        if copy_api not in COPY_TO_ID:
            raise ValueError(
                f"{ENV_COPY_API} must be one of {sorted(COPY_TO_ID)}, got {copy_api!r}"
            )

        timeout_ms = int(src.get(ENV_TIMEOUT_MS, "30000").strip() or "30000")
        if timeout_ms < 0:
            raise ValueError(f"{ENV_TIMEOUT_MS} must be >= 0, got {timeout_ms}")

        return cls(
            enabled=enabled,
            min_m=min_m,
            split_min_m=split_min_m,
            mode=mode,
            slot_rows=slot_rows,
            sync_mode=sync_mode,
            copy_api=copy_api,
            timeout_ms=timeout_ms,
        )

    def agreement_vector(self) -> list[int]:
        """Signed vector for collective MIN/MAX equality verification across ranks."""
        vals = [
            int(self.enabled),
            self.min_m,
            self.split_min_m,
            MODE_TO_ID[self.mode],
            self.slot_rows,
            SYNC_TO_ID[self.sync_mode],
        ]
        out: list[int] = []
        for v in vals:
            out.append(v)
            out.append(-v)
        return out


def compute_split_m0(num_tokens: int, align: int = 16) -> int:
    """Split ``num_tokens`` into two halves ``(m0, num_tokens - m0)`` with
    ``m0`` aligned to ``align`` rows (default 16 -> 160 KiB / 16B aligned)."""
    if num_tokens < 2 * align:
        return num_tokens // 2
    half = num_tokens // 2
    m0 = (half // align) * align
    if m0 <= 0:
        m0 = align
    if num_tokens - m0 <= 0:
        m0 = half
    return m0


# ---------------------------------------------------------------------------
# CUDA Driver / Runtime thin helpers (zero GPU work at import time)
# ---------------------------------------------------------------------------


def _check_cuda_err(res: Any, op_name: str) -> Any:
    """Unpack a ``cuda.bindings`` return tuple and raise on non-zero status."""
    if isinstance(res, tuple):
        err = res[0]
        rest = res[1:]
    else:
        err = res
        rest = ()
    if int(err) != 0:
        raise RuntimeError(f"{op_name} failed with CUDA error {err!r} ({int(err)})")
    if len(rest) == 0:
        return None
    if len(rest) == 1:
        return rest[0]
    return rest


def _create_unpooled_stream(device: torch.device) -> torch.cuda.Stream:
    """Create a CUDA stream outside PyTorch's 32-stream round-robin pool."""
    try:
        from vllm.utils.torch_utils import new_unpooled_stream

        return new_unpooled_stream(device)
    except Exception:
        return torch.cuda.Stream(device=device)


def _is_stream_capturing() -> bool:
    """True when the current CUDA stream is recording a CUDA graph."""
    if not torch.cuda.is_available():
        return False
    return bool(torch.cuda.is_current_stream_capturing())


# ---------------------------------------------------------------------------
# Async AllReduce handles
# ---------------------------------------------------------------------------


class CEAllReduceHandle:
    """In-flight Copy-Engine AllReduce handle returned by ``all_reduce_async``.

    ``ce_stream`` only performs P2P DMA + peer readiness signaling and records
    ``copy_done_event`` — ZERO PyTorch ``CUDACachingAllocator`` operations or
    ``record_stream`` calls touch ``ce_stream``. ``wait()`` synchronizes the
    caller stream on ``copy_done_event``, executes the local BF16 sum on the
    caller stream, signals peer slot-free on the caller stream, and releases
    the strong Python reference to ``x``.
    """

    __slots__ = (
        "_owner",
        "_x",
        "_x_chunk",
        "_out",
        "_out_chunk",
        "_slot",
        "_seq",
        "_chunk_numel",
        "done_event",
        "_waited",
    )

    def __init__(
        self,
        out: torch.Tensor | None,
        done_event: Any,
        keepalive: tuple[torch.Tensor, ...] = (),
        *,
        owner: Any = None,
        x: torch.Tensor | None = None,
        x_chunk: torch.Tensor | None = None,
        out_chunk: torch.Tensor | None = None,
        slot: int = -1,
        seq: int = 0,
        chunk_numel: int = 0,
    ) -> None:
        self._owner = owner
        self._x = x if x is not None else (keepalive[0] if keepalive else None)
        self._x_chunk = x_chunk
        self._out = out
        self._out_chunk = out_chunk
        self._slot = int(slot)
        self._seq = int(seq)
        self._chunk_numel = int(chunk_numel)
        self.done_event = done_event
        self._waited = False

    @property
    def out(self) -> torch.Tensor | None:
        return self._out

    def wait(self, stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        """Wait for P2P DMA on ``stream`` (default: current stream), run the
        local BF16 add and peer ``FREE`` signal strictly on ``stream``, and
        return the reduced tensor."""
        if not self._waited:
            owner = self._owner
            if owner is not None:
                owner._finalize_handle(self, stream=stream)
            else:
                if self.done_event is not None and self._out is not None:
                    target = (
                        stream
                        if stream is not None
                        else torch.cuda.current_stream(self._out.device)
                    )
                    target.wait_event(self.done_event)
                self._x = None
                self._x_chunk = None
                self._out_chunk = None
                self._waited = True
        assert self._out is not None
        return self._out


@dataclass
class PendingSplitAR:
    """Deferred split-half FFN AllReduce handed from Layer ``i`` to Layer ``i+1``.

    Both halves write directly into disjoint slices ``out_full[:m0]`` and
    ``out_full[m0:]``, so ``materialize()`` performs zero copies.
    """

    h0: CEAllReduceHandle
    h1: CEAllReduceHandle
    out_full: torch.Tensor
    m0: int

    @property
    def shape(self) -> torch.Size:
        return self.out_full.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.out_full.dtype

    @property
    def device(self) -> torch.device:
        return self.out_full.device

    def materialize(self, stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        """Wait for both halves and return the contiguous reduced ``[M, H]`` tensor."""
        self.h0.wait(stream=stream)
        self.h1.wait(stream=stream)
        return self.out_full


# ---------------------------------------------------------------------------
# AmpereCEAllReduce: Copy-Engine PCIe TP=2 AllReduce on an unpooled side stream
# ---------------------------------------------------------------------------


class AmpereCEAllReduce:
    """Copy-Engine PCIe TP=2 AllReduce on a dedicated unpooled CUDA stream.

    Strict invariants:
      - TP ``world_size == 2`` only.
      - Strictly eager-only (NEVER runs while ``is_current_stream_capturing()``).
      - Zero NCCL calls on the side stream.
      - Zero local staging copy of ``x`` (pushes directly from ``x`` into the
        peer's pre-registered ``symm_mem`` receive slot via hardware Copy Engine).
      - Bit-identical IEEE FP32-accumulated BF16 sum on both ranks.
    """

    def __init__(
        self,
        group: Any,
        hidden: int,
        device: torch.device,
        config: PrefillARConfig | None = None,
        *,
        run_self_test: bool = True,
    ) -> None:
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        self.group = group
        self.world_size = int(dist.get_world_size(group))
        self.rank = int(dist.get_rank(group))
        if self.world_size != 2:
            raise ValueError(
                f"AmpereCEAllReduce requires world_size == 2, got {self.world_size}"
            )
        self.peer = 1 - self.rank
        self.hidden = int(hidden)
        self.device = torch.device(device)
        self.self_dev = (
            int(self.device.index)
            if self.device.index is not None
            else int(torch.cuda.current_device())
        )
        self.config = config if config is not None else PrefillARConfig.from_env()
        self.enabled = bool(self.config.enabled)
        self.min_m = int(self.config.min_m)
        self.split_min_m = int(self.config.split_min_m)
        self.mode = str(self.config.mode)
        self.num_slots = NUM_SLOTS
        self.slot_rows = int(self.config.slot_rows)
        self.slot_numel = self.slot_rows * self.hidden
        self.slot_bytes = self.slot_numel * 2  # BF16 = 2 bytes
        self.timeout_ms = int(self.config.timeout_ms)

        # 1. Collective startup agreement check across TP=2 ranks:
        #    prevents rank divergence deadlocks if env vars differ across workers.
        agree = torch.tensor(
            self.config.agreement_vector() + [self.self_dev],
            dtype=torch.int32,
            device=self.device,
        )
        agree_min = agree[:-1].clone()
        dist.all_reduce(agree_min, op=dist.ReduceOp.MIN, group=group)
        vals = agree_min.tolist()
        for idx in range(0, len(vals), 2):
            if vals[idx] != -vals[idx + 1]:
                raise RuntimeError(
                    "VLLM_DSV41_PREFILL_AR_OVERLAP* configuration differs across "
                    f"TP=2 ranks (rank {self.rank} has {self.config}); set identical "
                    "values on both ranks."
                )

        # Exchange visible CUDA device ordinals for optional cudaMemcpyPeerAsync.
        dev_gather = [
            torch.zeros(1, dtype=torch.int32, device=self.device)
            for _ in range(self.world_size)
        ]
        dist.all_gather(dev_gather, agree[-1:], group=group)
        self.peer_dev = int(dev_gather[self.peer].item())

        # 2. Import CUDA Python bindings (driver + runtime).
        import cuda.bindings.driver as cu_drv
        import cuda.bindings.runtime as cu_rt

        self._cu = cu_drv
        self._cudart = cu_rt

        # 3. Allocate symmetric IPC receive slots (+ 4 KiB flag tail for memop).
        total_bytes = self.num_slots * self.slot_bytes + FLAG_TAIL_BYTES
        self._raw_buf = symm_mem.empty(
            (total_bytes,), dtype=torch.uint8, device=self.device
        )
        self._raw_buf[self.num_slots * self.slot_bytes :].zero_()
        self._handle = symm_mem.rendezvous(self._raw_buf, group)

        self._local_base = int(self._handle.buffer_ptrs[self.rank])
        self._peer_base = int(self._handle.buffer_ptrs[self.peer])
        assert self._local_base == int(self._raw_buf.data_ptr()), (
            "symm_mem local buffer_ptr mismatch"
        )

        # Pre-slice BF16 tensor views for each local receive slot.
        self._local_recv_slots: list[torch.Tensor] = [
            self._raw_buf[s * self.slot_bytes : (s + 1) * self.slot_bytes].view(
                torch.bfloat16
            )
            for s in range(self.num_slots)
        ]
        self._peer_recv_ptrs: list[int] = [
            self._peer_base + s * self.slot_bytes for s in range(self.num_slots)
        ]

        # Pre-compute cacheline-spaced uint32 flag pointers in the 4 KiB tail.
        flag_base_off = self.num_slots * self.slot_bytes
        self._local_ready_ptrs: list[int] = [
            self._local_base + flag_base_off + s * FLAG_STRIDE_BYTES
            for s in range(self.num_slots)
        ]
        self._local_free_ptrs: list[int] = [
            self._local_base
            + flag_base_off
            + (self.num_slots + s) * FLAG_STRIDE_BYTES
            for s in range(self.num_slots)
        ]
        self._peer_ready_ptrs: list[int] = [
            self._peer_base + flag_base_off + s * FLAG_STRIDE_BYTES
            for s in range(self.num_slots)
        ]
        self._peer_free_ptrs: list[int] = [
            self._peer_base
            + flag_base_off
            + (self.num_slots + s) * FLAG_STRIDE_BYTES
            for s in range(self.num_slots)
        ]
        # Local 4-byte staging slots for 0-SM Copy-Engine flag writes in memop mode,
        # placed inside the same symm_mem 4 KiB tail (zero CUDACachingAllocator use).
        self._local_seq_scratch_ptrs: list[tuple[int, int]] = [
            (
                self._local_base
                + flag_base_off
                + (2 * self.num_slots + 2 * s) * FLAG_STRIDE_BYTES,
                self._local_base
                + flag_base_off
                + (2 * self.num_slots + 2 * s + 1) * FLAG_STRIDE_BYTES,
            )
            for s in range(self.num_slots)
        ]

        # 4. Unpooled dedicated side stream + pre-allocated CUDA events.
        self.ce_stream = _create_unpooled_stream(self.device)
        self._cu_stream = cu_drv.CUstream(int(self.ce_stream.cuda_stream))
        self._rt_stream = int(self.ce_stream.cuda_stream)
        self._ready_events: list[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=False) for _ in range(self.num_slots * 2)
        ]
        self._done_events: list[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=False) for _ in range(self.num_slots * 2)
        ]
        self._event_cursor = 0

        # Monotonic transfer sequence number (incremented identically on both ranks)
        # and FIFO of in-flight handles to guarantee slot-reuse deadlock freedom.
        self._seq = 0
        self._unwaited_handles: deque[CEAllReduceHandle] = deque()

        # 5. Resolve copy API and sync mode.
        self._can_flush_remote_writes = self._probe_flush_remote_writes()
        self._can_stream_mem_ops = self._probe_stream_mem_ops()
        self.copy_api = self._resolve_copy_api(self.config.copy_api)
        self.sync_mode = self._resolve_sync_mode(self.config.sync_mode)

        torch.cuda.synchronize(self.device)
        dist.barrier(group=group)

        if run_self_test:
            self._run_startup_self_test()

        logger.info(
            "DSV4.1 SM80 CE AllReduce: rank %d/%d ready (min_m=%d, split_min_m=%d, "
            "mode=%s, slot_rows=%d [%.1f MiB], copy_api=%s, sync_mode=%s, "
            "flush_remote=%s).",
            self.rank,
            self.world_size,
            self.min_m,
            self.split_min_m,
            self.mode,
            self.slot_rows,
            total_bytes / (1024.0 * 1024.0),
            self.copy_api,
            self.sync_mode,
            self._can_flush_remote_writes,
        )

    def _probe_stream_mem_ops(self) -> bool:
        attr = getattr(
            self._cu.CUdevice_attribute,
            "CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1",
            None,
        )
        if attr is None:
            return False
        try:
            val = _check_cuda_err(
                self._cu.cuDeviceGetAttribute(attr, self.self_dev),
                "cuDeviceGetAttribute(CAN_USE_STREAM_MEM_OPS_V1)",
            )
            return bool(val)
        except Exception:
            return False

    def _probe_flush_remote_writes(self) -> bool:
        attr = getattr(
            self._cu.CUdevice_attribute,
            "CU_DEVICE_ATTRIBUTE_CAN_USE_FLUSH_REMOTE_WRITES",
            None,
        )
        if attr is None:
            return False
        try:
            val = _check_cuda_err(
                self._cu.cuDeviceGetAttribute(attr, self.self_dev),
                "cuDeviceGetAttribute(CAN_USE_FLUSH_REMOTE_WRITES)",
            )
            return bool(val)
        except Exception:
            return False

    def _resolve_copy_api(self, requested: str) -> str:
        # "dtod" (cuMemcpyDtoDAsync over symm_mem UVA peer mapping) uses the
        # hardware Copy Engine with ZERO peer CUDA context creation (~300 MiB saved).
        if requested in ("auto", "dtod"):
            return "dtod"
        if requested == "peer":
            if (
                self.peer_dev != self.self_dev
                and 0 <= self.peer_dev < torch.cuda.device_count()
            ):
                return "peer"
            logger.warning(
                "CE AllReduce: copy_api='peer' requested but peer_dev=%d is not "
                "distinct/visible (self_dev=%d); falling back to 'dtod'.",
                self.peer_dev,
                self.self_dev,
            )
            return "dtod"
        raise ValueError(f"Unsupported copy_api={requested!r}")

    def _resolve_sync_mode(self, requested: str) -> str:
        has_symm_sig = hasattr(self._handle, "put_signal") and hasattr(
            self._handle, "wait_signal"
        )
        if requested == "auto":
            if has_symm_sig:
                return "symm_mem"
            if self._can_stream_mem_ops:
                return "memop"
            raise RuntimeError(
                "Neither symm_mem put_signal/wait_signal nor CUDA stream mem ops "
                "are available on this device."
            )
        if requested == "symm_mem":
            if not has_symm_sig:
                raise RuntimeError("symm_mem handle lacks put_signal/wait_signal")
            return "symm_mem"
        if requested == "memop":
            if not self._can_stream_mem_ops:
                raise RuntimeError(
                    "CUDA stream memory ops (cuStreamWaitValue32) are not supported "
                    "on this device; use VLLM_DSV41_CE_AR_SYNC_MODE=symm_mem."
                )
            return "memop"
        raise ValueError(f"Unsupported sync_mode={requested!r}")

    def _copy_p2p_async_on_stream(
        self,
        dst_ptr: int,
        src_ptr: int,
        nbytes: int,
        cu_stream: Any,
        rt_stream: int,
    ) -> None:
        """Issue an async Copy-Engine P2P DMA write on an explicit CUDA stream."""
        if self.copy_api == "peer":
            _check_cuda_err(
                self._cudart.cudaMemcpyPeerAsync(
                    dst_ptr,
                    self.peer_dev,
                    src_ptr,
                    self.self_dev,
                    nbytes,
                    rt_stream,
                ),
                "cudaMemcpyPeerAsync",
            )
        else:
            _check_cuda_err(
                self._cu.cuMemcpyDtoDAsync(
                    self._cu.CUdeviceptr(dst_ptr),
                    self._cu.CUdeviceptr(src_ptr),
                    nbytes,
                    cu_stream,
                ),
                "cuMemcpyDtoDAsync",
            )

    def _copy_p2p_async(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        """Issue an async Copy-Engine P2P DMA write on ``self.ce_stream``."""
        self._copy_p2p_async_on_stream(
            dst_ptr, src_ptr, nbytes, self._cu_stream, self._rt_stream
        )

    def _wait_flag_memop(self, local_flag_ptr: int, target_seq: int, flush: bool) -> None:
        flags = int(self._cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)
        if flush and self._can_flush_remote_writes:
            flags |= int(self._cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_FLUSH)
        _check_cuda_err(
            self._cu.cuStreamWaitValue32(
                self._cu_stream,
                self._cu.CUdeviceptr(local_flag_ptr),
                int(target_seq & 0xFFFFFFFF),
                flags,
            ),
            "cuStreamWaitValue32",
        )

    def _signal_peer_memop_on_stream(
        self,
        cu_stream: Any,
        rt_stream: int,
        peer_flag_ptr: int,
        local_scratch_ptr: int,
        seq: int,
    ) -> None:
        # 1. Stream write with default memory barrier ensures preceding ops on
        #    `cu_stream` completed before writing `seq` into our 4-byte scratch.
        _check_cuda_err(
            self._cu.cuStreamWriteValue32(
                cu_stream,
                self._cu.CUdeviceptr(local_scratch_ptr),
                int(seq & 0xFFFFFFFF),
                int(self._cu.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT),
            ),
            "cuStreamWriteValue32",
        )
        # 2. Push the 4-byte flag via Copy Engine behind preceding writes (0 SMs).
        self._copy_p2p_async_on_stream(
            peer_flag_ptr, local_scratch_ptr, 4, cu_stream, rt_stream
        )

    def _signal_peer_memop(
        self, peer_flag_ptr: int, local_scratch_ptr: int, seq: int
    ) -> None:
        self._signal_peer_memop_on_stream(
            self._cu_stream, self._rt_stream, peer_flag_ptr, local_scratch_ptr, seq
        )

    def _run_startup_self_test(self) -> None:
        """Exercise all ping-pong slots + wrap-around once at init to verify
        bit-exact TP=2 P2P DMA parity before serving traffic, leaving 0 cached
        CUDACachingAllocator blocks behind."""
        import torch.distributed as dist

        rows = min(16, self.slot_rows)
        val = float(self.rank + 1)
        expected_val = 3.0  # rank 0 (1.0) + rank 1 (2.0)
        for it in range(self.num_slots + 2):
            probe = torch.full(
                (rows, self.hidden),
                val + float(it),
                dtype=torch.bfloat16,
                device=self.device,
            )
            out = self.all_reduce_async(probe).wait()
            torch.cuda.synchronize(self.device)
            expected = torch.full_like(out, expected_val + 2.0 * float(it))
            ok = torch.equal(out, expected)
            max_err = 0.0 if ok else (out.float() - expected.float()).abs().max().item()
            del probe, out, expected
            if not ok:
                raise RuntimeError(
                    f"AmpereCEAllReduce startup self-test mismatch on rank {self.rank} "
                    f"iter {it}: max_abs_err={max_err}"
                )
        torch.cuda.empty_cache()
        dist.barrier(group=self.group)

    def should_use(self, x: torch.Tensor) -> bool:
        """True iff ``x`` qualifies for eager Copy-Engine TP=2 AllReduce."""
        if not self.enabled:
            return False
        if _is_stream_capturing():
            return False
        return (
            x.dim() == 2
            and x.shape[0] >= self.min_m
            and x.shape[1] == self.hidden
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.is_contiguous()
        )

    def should_split_overlap(self, num_tokens: int) -> bool:
        """True iff split-half overlap should run for ``num_tokens`` eager rows."""
        if not self.enabled or self.mode == "ce_only":
            return False
        if _is_stream_capturing():
            return False
        return num_tokens >= self.split_min_m

    def _launch_single_chunk(
        self,
        x_owner: torch.Tensor,
        x_chunk: torch.Tensor,
        out_owner: torch.Tensor | None,
        out_chunk: torch.Tensor | None,
        caller_stream: torch.cuda.Stream,
    ) -> CEAllReduceHandle:
        """Enqueue ONE <=slot_numel DMA exchange on ``self.ce_stream`` with
        ZERO PyTorch CUDACachingAllocator ops on ``self.ce_stream``."""
        # Prevent slot-reuse deadlock if caller already has NUM_SLOTS handles unwaited.
        while len(self._unwaited_handles) >= self.num_slots:
            self._unwaited_handles[0].wait(stream=caller_stream)

        chunk_numel = int(x_chunk.numel())
        chunk_bytes = chunk_numel * 2
        ev_idx = self._event_cursor
        self._event_cursor = (ev_idx + 1) % len(self._ready_events)
        ready_ev = self._ready_events[ev_idx]
        copy_done_ev = self._done_events[ev_idx]

        ready_ev.record(caller_stream)
        self.ce_stream.wait_event(ready_ev)

        self._seq += 1
        seq = self._seq
        slot = (seq - 1) % self.num_slots
        prev_seq = seq - self.num_slots
        use_symm = self.sync_mode == "symm_mem"

        # Pure Copy-Engine DMA + peer sync ONLY on ce_stream (0 allocator touches!).
        if use_symm:
            with torch.cuda.stream(self.ce_stream):
                if prev_seq > 0:
                    self._handle.wait_signal(
                        self.peer,
                        channel=2 * slot + 1,
                        timeout_ms=self.timeout_ms,
                    )
                self._copy_p2p_async(
                    self._peer_recv_ptrs[slot],
                    int(x_chunk.data_ptr()),
                    chunk_bytes,
                )
                self._handle.put_signal(
                    self.peer,
                    channel=2 * slot,
                    timeout_ms=self.timeout_ms,
                )
                self._handle.wait_signal(
                    self.peer,
                    channel=2 * slot,
                    timeout_ms=self.timeout_ms,
                )
                copy_done_ev.record(self.ce_stream)
        else:
            if prev_seq > 0:
                self._wait_flag_memop(
                    self._local_free_ptrs[slot], prev_seq, flush=False
                )
            self._copy_p2p_async(
                self._peer_recv_ptrs[slot],
                int(x_chunk.data_ptr()),
                chunk_bytes,
            )
            self._signal_peer_memop(
                self._peer_ready_ptrs[slot],
                self._local_seq_scratch_ptrs[slot][0],
                seq,
            )
            self._wait_flag_memop(self._local_ready_ptrs[slot], seq, flush=True)
            copy_done_ev.record(self.ce_stream)

        handle = CEAllReduceHandle(
            out=out_owner,
            done_event=copy_done_ev,
            owner=self,
            x=x_owner,
            x_chunk=x_chunk,
            out_chunk=out_chunk,
            slot=slot,
            seq=seq,
            chunk_numel=chunk_numel,
        )
        self._unwaited_handles.append(handle)
        return handle

    def _finalize_handle(
        self,
        handle: CEAllReduceHandle,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Complete ``handle`` strictly on ``stream`` (main stream): wait for
        ``copy_done_ev``, allocate ``out`` (if needed) + run ``torch.add`` on
        ``stream``, signal peer ``FREE`` on ``stream``, and release ``x``."""
        if handle._waited:
            return
        try:
            self._unwaited_handles.remove(handle)
        except ValueError:
            pass

        x_chunk = handle._x_chunk
        assert x_chunk is not None
        target = (
            stream
            if stream is not None
            else torch.cuda.current_stream(x_chunk.device)
        )
        if handle.done_event is not None:
            target.wait_event(handle.done_event)

        slot = handle._slot
        seq = handle._seq
        chunk_numel = handle._chunk_numel

        # All tensor allocations and torch.add stay 100% on `target` (main stream)!
        with torch.cuda.stream(target):
            if handle._out is None:
                assert handle._x is not None
                handle._out = torch.empty_like(handle._x)
                out_chunk = handle._out.view(-1)
            elif handle._out_chunk is not None:
                out_chunk = handle._out_chunk
            else:
                out_chunk = handle._out.view(-1)

            torch.add(
                x_chunk,
                self._local_recv_slots[slot][:chunk_numel],
                out=out_chunk,
            )

            # Signal peer AFTER main stream's torch.add finished reading recv_slot[slot].
            if self.sync_mode == "symm_mem":
                self._handle.put_signal(
                    self.peer,
                    channel=2 * slot + 1,
                    timeout_ms=self.timeout_ms,
                )
            else:
                self._signal_peer_memop_on_stream(
                    self._cu.CUstream(int(target.cuda_stream)),
                    int(target.cuda_stream),
                    self._peer_free_ptrs[slot],
                    self._local_seq_scratch_ptrs[slot][1],
                    seq,
                )

        # Drop strong refs immediately so main stream's allocator can reuse x right away.
        handle._x = None
        handle._x_chunk = None
        handle._out_chunk = None
        handle._owner = None
        handle._waited = True

    def all_reduce_async(
        self,
        x: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> CEAllReduceHandle:
        """Launch Copy-Engine TP=2 AllReduce DMA of contiguous BF16 ``x`` on
        ``self.ce_stream`` (ZERO allocator ops on ``ce_stream``) and return an
        async handle finalized on the caller stream by ``handle.wait()``.

        Supports both out-of-place (``out=None`` or distinct ``out``) and
        in-place (``out is x``) reductions safely. NEVER call while
        ``torch.cuda.is_current_stream_capturing()`` is True.
        """
        if _is_stream_capturing():
            raise RuntimeError(
                "AmpereCEAllReduce is strictly eager-only and must never run "
                "inside CUDA graph capture."
            )
        if not (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()):
            raise ValueError(
                "AmpereCEAllReduce requires a contiguous CUDA bfloat16 tensor, "
                f"got device={x.device}, dtype={x.dtype}, contiguous={x.is_contiguous()}"
            )
        if out is not None and (
            out.shape != x.shape
            or out.dtype != x.dtype
            or out.device != x.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "out must match x's shape, dtype, device, and contiguity"
            )

        total_numel = int(x.numel())
        if total_numel == 0:
            res = out if out is not None else torch.empty_like(x)
            return CEAllReduceHandle(out=res, done_event=None)

        caller_stream = torch.cuda.current_stream(self.device)
        x_flat = x.view(-1)

        # Fast path: single chunk (all M <= slot_rows and both halves of M=2048).
        if total_numel <= self.slot_numel:
            out_chunk = out.view(-1) if out is not None else None
            return self._launch_single_chunk(
                x_owner=x,
                x_chunk=x_flat,
                out_owner=out,
                out_chunk=out_chunk,
                caller_stream=caller_stream,
            )

        # Multi-chunk pipelined path (e.g. ce_only at M=2048 with slot_rows=1024):
        # launch next chunk on ce_stream BEFORE waiting on previous chunk on
        # main_stream so chunk c's torch.add overlaps chunk c+1's PCIe DMA,
        # while keeping at most 1 slot unwaited upon return.
        if out is None:
            out = torch.empty_like(x)
        out_flat = out.view(-1)

        prev_handle: CEAllReduceHandle | None = None
        offset = 0
        while offset < total_numel:
            chunk = min(self.slot_numel, total_numel - offset)
            cur_handle = self._launch_single_chunk(
                x_owner=x,
                x_chunk=x_flat[offset : offset + chunk],
                out_owner=out,
                out_chunk=out_flat[offset : offset + chunk],
                caller_stream=caller_stream,
            )
            if prev_handle is not None:
                prev_handle.wait(stream=caller_stream)
            prev_handle = cur_handle
            offset += chunk

        assert prev_handle is not None
        return prev_handle

    def __call__(
        self,
        x: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synchronous-on-current-stream Copy-Engine TP=2 AllReduce."""
        return self.all_reduce_async(x, out=out).wait()


# ---------------------------------------------------------------------------
# Process-wide lifecycle helpers (called from ops/mhc.py)
# ---------------------------------------------------------------------------


def get_ce_all_reduce() -> AmpereCEAllReduce | None:
    """Return the active ``AmpereCEAllReduce`` singleton, or ``None`` if disabled."""
    return _ce_all_reduce


def set_ce_all_reduce_for_testing(ce_ar: Any | None) -> None:
    """Inject a mock or test ``AmpereCEAllReduce`` for unit tests."""
    global _ce_all_reduce
    _ce_all_reduce = ce_ar


def init_ce_all_reduce(
    group: Any,
    hidden: int,
    device: torch.device,
) -> AmpereCEAllReduce | None:
    """Initialize the process-wide ``AmpereCEAllReduce`` if opted in on TP=2.

    Collective over ``group``: verifies every rank has the same enable switch
    before allocating symmetric memory. When ``VLLM_DSV41_PREFILL_AR_OVERLAP``
    is ``0`` / unset, allocates 0 bytes and returns ``None``.
    """
    global _ce_all_reduce
    import torch.distributed as dist

    cfg = PrefillARConfig.from_env()
    world_size = int(dist.get_world_size(group))

    # Collective mismatch guard even when one rank has 0 and another has 1.
    flag = torch.tensor(
        [int(cfg.enabled), -int(cfg.enabled)], dtype=torch.int32, device=device
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    lo, neg_hi = flag.tolist()
    if lo != -neg_hi:
        raise RuntimeError(
            f"{ENV_ENABLE} differs across TP ranks (this rank has {int(cfg.enabled)}); "
            "set it identically on all ranks."
        )
    if not cfg.enabled:
        _ce_all_reduce = None
        return None
    if world_size != 2:
        logger.info_once(
            "DSV4.1 SM80 CE AllReduce: %s=1 ignored because world_size=%d != 2.",
            ENV_ENABLE,
            world_size,
        )
        _ce_all_reduce = None
        return None

    _ce_all_reduce = AmpereCEAllReduce(
        group=group,
        hidden=hidden,
        device=device,
        config=cfg,
        run_self_test=True,
    )
    return _ce_all_reduce


# ---------------------------------------------------------------------------
# Eager split-half prefill compute-AllReduce overlap for DeepseekV4DecoderLayer
# ---------------------------------------------------------------------------


def can_split_attn_frontend(attn: Any) -> bool:
    """Whether ``attn`` supports hoisting row-independent front-end projections
    (``_run_parallel_input_projections`` + ``_split_qkv_and_norm`` + ``_wq_b_proj``)
    across token halves before KV insert and ``sparse_mla``."""
    return (
        not getattr(attn, "shard_fused_wqa_wkv", False)
        and not getattr(attn, "use_pcp", False)
        and not getattr(attn, "_can_fuse_query_quant", False)
        and hasattr(attn, "_alloc_attn_out")
        and hasattr(attn, "_run_parallel_input_projections")
        and hasattr(attn, "_split_qkv_and_norm")
        and hasattr(attn, "_wq_b_proj")
        and hasattr(attn, "_fused_qnorm_rope_kv_insert")
        and hasattr(attn, "_sparse_indexer_and_attn")
        and hasattr(attn, "_o_proj")
    )


def can_split_ffn_shared(ffn: Any, hidden_size: int) -> bool:
    """Whether ``ffn`` can run row-independent ``shared_experts`` + ``gate`` in
    two halves while keeping routed MoE strictly monolithic (1 read of all
    routed expert weights per layer)."""
    if getattr(ffn, "use_native_mega_moe", True):
        return False
    shared_experts = getattr(ffn, "shared_experts", None)
    experts = getattr(ffn, "experts", None)
    if shared_experts is None or experts is None:
        return False
    if getattr(experts, "_fse_fuse_gate", False):
        return False
    if getattr(experts, "gate", None) is None:
        return False
    if getattr(experts, "shared_expert_gate", None) is not None:
        return False
    if getattr(experts, "routed_input_transform", None) is not None:
        return False
    if getattr(experts, "routed_output_transform", None) is not None:
        return False
    if float(getattr(experts, "routed_scaling_factor", 1.0)) != 1.0:
        return False
    if getattr(experts, "_fused_output_is_reduced", False):
        return False
    router = getattr(experts, "router", None)
    routed = getattr(experts, "routed_experts", None)
    moe_cfg = getattr(experts, "moe_config", None)
    if router is None or routed is None or moe_cfg is None:
        return False
    if hasattr(router, "zero_expert_output"):
        return False
    qm = getattr(routed, "quant_method", None)
    if qm is None or getattr(qm, "is_monolithic", True):
        return False
    if getattr(qm, "mk_can_overlap_shared_experts", False):
        return False
    if getattr(moe_cfg, "is_sequence_parallel", True):
        return False
    if not getattr(moe_cfg, "skip_final_all_reduce", False):
        return False
    if int(getattr(moe_cfg, "pcp_size", 1)) != 1:
        return False
    if int(getattr(moe_cfg, "ep_size", 1)) != 1:
        return False
    if int(getattr(moe_cfg, "hidden_dim", hidden_size)) != hidden_size:
        return False
    return True


def can_split_overlap_layer(
    layer: Any,
    ce_ar: Any | None,
    x: Any,
    positions: torch.Tensor,
    mhc_stream: Any | None,
    in_piecewise_cg: bool = False,
) -> bool:
    """Strict gate deciding whether ``DeepseekV4DecoderLayer.forward`` runs
    eager split-half prefill compute-AllReduce overlap."""
    if ce_ar is None:
        return False
    if mhc_stream is not None or in_piecewise_cg or _is_stream_capturing():
        return False
    if getattr(layer, "use_sequence_parallel", False):
        return False
    if not getattr(layer, "fuse_mhc_all_reduce", False):
        return False
    num_tokens = int(positions.shape[0])
    if not ce_ar.should_split_overlap(num_tokens):
        return False
    attn = getattr(layer, "attn", None)
    if attn is None or not hasattr(attn, "_prepare_and_attn") or not hasattr(attn, "_o_proj"):
        return False
    if getattr(attn, "gemm_rs", None) is not None:
        return False
    if isinstance(x, PendingSplitAR):
        return x.shape[0] == num_tokens and x.dtype == torch.bfloat16
    if not isinstance(x, torch.Tensor):
        return False
    if x.dtype != torch.bfloat16 or x.shape[0] != num_tokens:
        return False
    if x.dim() == 2 and x.shape[1] != layer.hidden_size:
        return False
    return True


def _apply_ablation_if_present(layer: Any, x: torch.Tensor) -> torch.Tensor:
    direction = getattr(layer, "_ablation_direction", None)
    if direction is None:
        return x
    return torch.ops.dsv41_residual_ablation.project(
        x, direction, float(getattr(layer, "_ablation_scale", 1.0))
    )


def _run_attn_up_to_o_proj(
    attn: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Execute ``DeepseekV4Attention`` up to ``_o_proj`` and return ``attn_out``."""
    attn_out = attn._alloc_attn_out(hidden_states.shape[0], hidden_states)
    qr_kv, kv_score, indexer_weights = attn._run_parallel_input_projections(hidden_states)
    qr, qr_scale, kv = attn._split_qkv_and_norm(qr_kv)
    attn._prepare_and_attn(
        hidden_states,
        qr,
        kv,
        qr_scale,
        kv_score,
        indexer_weights,
        positions,
        attn_out,
    )
    return attn_out


def _run_attn_from_preprojected_q(
    attn: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    q_full: torch.Tensor,
    qr_full: torch.Tensor,
    kv_full: torch.Tensor,
    kv_score_full: torch.Tensor | None,
    indexer_weights_full: torch.Tensor | None,
) -> torch.Tensor:
    """Run KV insert, compressor, indexer, and sparse MLA from precomputed Q/KV."""
    try:
        from vllm.forward_context import get_forward_context
        from vllm.utils.multi_stream_utils import maybe_execute_in_parallel

        attn_metadata = get_forward_context().attn_metadata
    except Exception:
        attn_metadata = None

        def maybe_execute_in_parallel(fn1, fn2, *_args, **_kwargs):
            return fn1(), fn2()

    attn_out = attn._alloc_attn_out(hidden_states.shape[0], hidden_states)
    q_3d = q_full.view(-1, attn.n_local_heads, attn.head_dim)
    aux_streams = getattr(attn, "aux_stream_list", None)
    aux_stream = (
        aux_streams[0]
        if aux_streams is not None and not getattr(attn, "use_pcp", False)
        else None
    )

    def cache_kv_and_q() -> torch.Tensor:
        return attn._fused_qnorm_rope_kv_insert(q_3d, kv_full, positions, attn_metadata)

    compressor = getattr(attn, "compressor", None)
    indexer = getattr(attn, "indexer", None)
    latent: torch.Tensor | None = None
    if compressor is not None:
        q_ready, latent = maybe_execute_in_parallel(
            cache_kv_and_q,
            lambda: compressor(kv_score_full, positions),
            attn.ln_events[0],
            attn.ln_events[1],
            aux_stream,
        )
    else:
        q_ready = cache_kv_and_q()

    def prepare_indexer():
        if indexer is None:
            return None, None, None
        return indexer(
            qr_full,
            latent,
            indexer_weights_full,
            positions,
            attn.indexer_rotary_emb,
            None,
            cache_latent=latent,
            cache_positions=positions,
        )

    if compressor is not None:
        indexer_result, _ = maybe_execute_in_parallel(
            prepare_indexer,
            lambda: compressor.insert_cache(latent, positions, attn.rotary_emb),
            attn.ln_events[0],
            attn.ln_events[1],
            aux_stream,
        )
    else:
        indexer_result = prepare_indexer()

    index_q, index_q_scale, index_weights_out = indexer_result
    attn._sparse_indexer_and_attn(
        hidden_states,
        index_q,
        index_q_scale,
        index_weights_out,
        q_ready,
        kv_full,
        positions,
        attn_out,
    )
    return attn_out


def run_decoder_layer_prefill_overlap(
    layer: Any,
    ce_ar: Any,
    x: torch.Tensor | PendingSplitAR,
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
    post_mix: torch.Tensor | None,
    res_mix: torch.Tensor | None,
    residual: torch.Tensor | None,
    engram_hashes: torch.Tensor | None,
    engram_mask: torch.Tensor | None,
    *,
    capture_previous_aux: bool,
    mega_gate_metadata: Any,
    mhc_pre: Callable,
    mhc_post_tilelang: Callable,
    mhc_shifted_post_pre: Callable,
    hc_expand: Callable,
    boundary_all_reduce: Callable,
    defer_ffn_ar: bool = False,
) -> tuple[
    torch.Tensor | PendingSplitAR,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Eager split-half prefill execution for ``DeepseekV4DecoderLayer.forward``.

    Preserves exact mathematical equivalence with stock ``DeepseekV4DecoderLayer``
    (including mHC, Engram, runtime ablation, and aux-hidden capture) while:
      - Keeping routed MoE strictly monolithic (ZERO double expert weight reads).
      - Overlapping Attention AR with split-half ``_o_proj``, ``mhc_ffn``,
        ``shared_experts``, and ``gate``.
      - In ``mode="full"``, overlapping FFN AR with ``shared_experts(H1)`` and
        Layer ``i+1``'s split-half ``mhc_attn`` + attention input/query projections.
    """
    num_tokens = int(positions.shape[0])
    m0 = compute_split_m0(num_tokens)
    previous_aux: torch.Tensor | None = None
    attn = layer.attn
    full_mode = ce_ar.mode == "full"

    # =========================================================================
    # BOUNDARY A + ATTENTION (up through sparse_mla -> attn_out)
    # =========================================================================
    if residual is None:
        if isinstance(x, PendingSplitAR):
            x = x.materialize()
        if x.dim() == 2:
            assert layer.hc_attn_fn_broadcast is not None
            residual = hc_expand(x, layer.hc_mult)
            post_mix, res_mix, h_attn, attn_pre = mhc_pre(
                residual,
                layer.hc_attn_fn_broadcast,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                layer.rms_norm_eps,
                layer.hc_eps,
                layer.hc_eps,
                layer.hc_post_alpha,
                layer.hc_sinkhorn_iters,
                x=x,
                norm_weight=layer.attn_norm.weight,
                norm_eps=layer.attn_norm.variance_epsilon,
            )
        else:
            residual = x
            if layer.engram is not None and engram_hashes is not None:
                residual = layer.engram(
                    residual,
                    engram_hashes[:, layer.engram.layer_hash_index],
                    engram_mask,
                )
            post_mix, res_mix, h_attn, attn_pre = mhc_pre(
                residual,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                layer.rms_norm_eps,
                layer.hc_eps,
                layer.hc_eps,
                layer.hc_post_alpha,
                layer.hc_sinkhorn_iters,
                pre_mix=pre_mix,
                norm_weight=layer.attn_norm.weight,
                norm_eps=layer.attn_norm.variance_epsilon,
            )
        attn_out = _run_attn_up_to_o_proj(attn, positions, h_attn)

    elif layer.engram is not None and engram_hashes is not None:
        if isinstance(x, PendingSplitAR):
            x_red = x.materialize()
        else:
            x_red = boundary_all_reduce(x) if layer.fuse_mhc_all_reduce else x
        previous_post = mhc_post_tilelang(x_red, residual, post_mix, res_mix)
        if capture_previous_aux:
            previous_aux = previous_post.mean(dim=1)
        residual = layer.engram(
            previous_post,
            engram_hashes[:, layer.engram.layer_hash_index],
            engram_mask,
        )
        del previous_post
        post_mix, res_mix, h_attn, attn_pre = mhc_pre(
            residual,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
        )
        attn_out = _run_attn_up_to_o_proj(attn, positions, h_attn)

    elif (
        getattr(layer, "_ablation_cast_r", None) is not None
        or getattr(layer, "_ablation_capture_hook", None) is not None
    ):
        if isinstance(x, PendingSplitAR):
            x_red = x.materialize()
        else:
            x_red = boundary_all_reduce(x) if layer.fuse_mhc_all_reduce else x
        residual = mhc_post_tilelang(x_red, residual, post_mix, res_mix)
        del x_red
        if capture_previous_aux:
            previous_aux = residual.mean(dim=1)
        _cap_hook = getattr(layer, "_ablation_capture_hook", None)
        if _cap_hook is not None:
            _cap_hook(residual)
        if getattr(layer, "_ablation_cast_r", None) is not None:
            _cp = layer._ablation_cast_params
            residual = torch.ops.dsv41_residual_ablation.cast_ace_steer(
                residual,
                layer._ablation_cast_r,
                layer._ablation_cast_a,
                _cp[0],
                _cp[1],
                _cp[2],
                _cp[3],
                _cp[4],
                _cp[5],
            )
        post_mix, res_mix, h_attn, attn_pre = mhc_pre(
            residual,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
        )
        attn_out = _run_attn_up_to_o_proj(attn, positions, h_attn)
        del h_attn

    elif full_mode and can_split_attn_frontend(attn):
        # Split-half Boundary A -> Attention front-end overlapped with FFN AR Half 1.
        # Release half-sized intermediates eagerly to match stock peak VRAM.
        if isinstance(x, PendingSplitAR):
            h_ffn_ar0 = x.h0
            h_ffn_ar1 = x.h1
            a_m0 = x.m0
            x = None  # type: ignore[assignment]
        else:
            a_m0 = m0
            x_red_buf = torch.empty_like(x)
            h_ffn_ar0 = ce_ar.all_reduce_async(x[:a_m0], out=x_red_buf[:a_m0])
            h_ffn_ar1 = ce_ar.all_reduce_async(x[a_m0:], out=x_red_buf[a_m0:])
            del x_red_buf
            x = None  # type: ignore[assignment]

        # Wait for Half 0 of FFN AR; overlap Half 0 front-end with Half 1 DMA!
        x0_red = h_ffn_ar0.wait()
        res0, post0, comb0, h_attn0, attn_pre0, aux0 = mhc_shifted_post_pre(
            x0_red,
            residual[:a_m0],
            post_mix[:a_m0],
            res_mix[:a_m0],
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            pre_mix=pre_mix[:a_m0] if pre_mix is not None else None,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
            capture_aux=capture_previous_aux,
            stream=None,
            reduce_results=False,
            boundary_weight=layer.hc_attn_boundary_weight,
        )
        del x0_red, h_ffn_ar0
        res_full = torch.empty_like(residual)
        res_full[:a_m0].copy_(res0)
        del res0
        h_attn = torch.empty(
            (num_tokens, layer.hidden_size), dtype=h_attn0.dtype, device=h_attn0.device
        )
        h_attn[:a_m0].copy_(h_attn0)
        aux_full: torch.Tensor | None = None
        if capture_previous_aux:
            aux_full = torch.empty(
                (num_tokens, aux0.shape[1]), dtype=aux0.dtype, device=aux0.device
            )
            aux_full[:a_m0].copy_(aux0)
        del aux0

        qr_kv0, kv_score0, idx_w0 = attn._run_parallel_input_projections(h_attn0)
        del h_attn0
        qr0, qr_scale0, kv0 = attn._split_qkv_and_norm(qr_kv0)
        del qr_kv0
        q0 = attn._wq_b_proj(qr0, qr_scale0)

        q_full = torch.empty(
            (num_tokens, *q0.shape[1:]), dtype=q0.dtype, device=q0.device
        )
        q_full[:a_m0].copy_(q0)
        del q0
        qr_full = torch.empty(
            (num_tokens, *qr0.shape[1:]), dtype=qr0.dtype, device=qr0.device
        )
        qr_full[:a_m0].copy_(qr0)
        del qr0
        kv_full = torch.empty(
            (num_tokens, *kv0.shape[1:]), dtype=kv0.dtype, device=kv0.device
        )
        kv_full[:a_m0].copy_(kv0)
        del kv0
        kv_score_full: torch.Tensor | None = None
        if kv_score0 is not None:
            kv_score_full = torch.empty(
                (num_tokens, *kv_score0.shape[1:]),
                dtype=kv_score0.dtype,
                device=kv_score0.device,
            )
            kv_score_full[:a_m0].copy_(kv_score0)
        del kv_score0
        idx_w_full: torch.Tensor | None = None
        if idx_w0 is not None:
            idx_w_full = torch.empty(
                (num_tokens, *idx_w0.shape[1:]),
                dtype=idx_w0.dtype,
                device=idx_w0.device,
            )
            idx_w_full[:a_m0].copy_(idx_w0)
        del idx_w0

        # Wait for Half 1 of FFN AR (usually already finished!).
        x1_red = h_ffn_ar1.wait()
        res1, post1, comb1, h_attn1, attn_pre1, aux1 = mhc_shifted_post_pre(
            x1_red,
            residual[a_m0:],
            post_mix[a_m0:],
            res_mix[a_m0:],
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            pre_mix=pre_mix[a_m0:] if pre_mix is not None else None,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
            capture_aux=capture_previous_aux,
            stream=None,
            reduce_results=False,
            boundary_weight=layer.hc_attn_boundary_weight,
        )
        del x1_red, h_ffn_ar1
        res_full[a_m0:].copy_(res1)
        del res1
        residual = res_full
        del res_full
        h_attn[a_m0:].copy_(h_attn1)
        post_mix = torch.cat([post0, post1], dim=0)
        res_mix = torch.cat([comb0, comb1], dim=0)
        attn_pre = torch.cat([attn_pre0, attn_pre1], dim=0)
        del post0, post1, comb0, comb1, attn_pre0, attn_pre1
        if capture_previous_aux and aux_full is not None:
            aux_full[a_m0:].copy_(aux1)
            previous_aux = aux_full
        del aux1, aux_full

        qr_kv1, kv_score1, idx_w1 = attn._run_parallel_input_projections(h_attn1)
        del h_attn1
        qr1, qr_scale1, kv1 = attn._split_qkv_and_norm(qr_kv1)
        del qr_kv1
        q1 = attn._wq_b_proj(qr1, qr_scale1)

        q_full[a_m0:].copy_(q1)
        del q1
        qr_full[a_m0:].copy_(qr1)
        del qr1
        kv_full[a_m0:].copy_(kv1)
        del kv1
        if kv_score_full is not None and kv_score1 is not None:
            kv_score_full[a_m0:].copy_(kv_score1)
        del kv_score1
        if idx_w_full is not None and idx_w1 is not None:
            idx_w_full[a_m0:].copy_(idx_w1)
        del idx_w1

        attn_out = _run_attn_from_preprojected_q(
            attn,
            positions,
            h_attn,
            q_full,
            qr_full,
            kv_full,
            kv_score_full,
            idx_w_full,
        )
        del h_attn, q_full, qr_full, kv_full, kv_score_full, idx_w_full
    else:
        already_reduced = isinstance(x, PendingSplitAR)
        x_in = x.materialize() if already_reduced else x
        residual, post_mix, res_mix, h_attn, attn_pre, aux = mhc_shifted_post_pre(
            x_in,
            residual,
            post_mix,
            res_mix,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
            capture_aux=capture_previous_aux,
            stream=None,
            reduce_results=layer.fuse_mhc_all_reduce and not already_reduced,
            boundary_weight=layer.hc_attn_boundary_weight,
        )
        del x_in
        if capture_previous_aux:
            previous_aux = aux
        del aux
        attn_out = _run_attn_up_to_o_proj(attn, positions, h_attn)
        del h_attn

    # =========================================================================
    # BOUNDARY B: Split-half _o_proj + in-place CE_AR + mhc_ffn + shared(H0)
    # =========================================================================
    x_attn0 = _apply_ablation_if_present(
        layer, attn._o_proj(attn_out[:m0], positions[:m0])
    )
    # In-place reduction on freshly allocated x_attn0 saves 20 MiB at M=2048.
    h_attn_ar0 = ce_ar.all_reduce_async(x_attn0, out=x_attn0)

    # Overlaps CE_AR(x_attn0) with _o_proj(H1)!
    x_attn1 = _apply_ablation_if_present(
        layer, attn._o_proj(attn_out[m0:], positions[m0:])
    )
    # Free 64 MiB attn_out immediately before mhc_ffn + routed MoE!
    del attn_out

    x_attn0_red = h_attn_ar0.wait()
    del h_attn_ar0
    h_attn_ar1 = ce_ar.all_reduce_async(x_attn1, out=x_attn1)

    # Overlaps CE_AR(x_attn1) with mhc_ffn(H0) + shared_experts(H0) + gate(H0)!
    res0, post0, comb0, h_ffn0, ffn_pre0, _ = mhc_shifted_post_pre(
        x_attn0_red,
        residual[:m0],
        post_mix[:m0],
        res_mix[:m0],
        layer.hc_ffn_fn,
        layer.hc_ffn_scale,
        layer.hc_ffn_base,
        layer.rms_norm_eps,
        layer.hc_eps,
        layer.hc_eps,
        layer.hc_post_alpha,
        layer.hc_sinkhorn_iters,
        pre_mix=attn_pre[:m0],
        norm_weight=layer.ffn_norm.weight,
        norm_eps=layer.ffn_norm.variance_epsilon,
        stream=None,
        reduce_results=False,
        boundary_weight=layer.hc_ffn_boundary_weight,
    )
    del x_attn0, x_attn0_red
    res_full = torch.empty_like(residual)
    res_full[:m0].copy_(res0)
    del res0
    h_ffn = torch.empty(
        (num_tokens, layer.hidden_size), dtype=h_ffn0.dtype, device=h_ffn0.device
    )
    h_ffn[:m0].copy_(h_ffn0)

    split_ffn = can_split_ffn_shared(layer.ffn, layer.hidden_size)
    shared0: torch.Tensor | None = None
    router_logits0: torch.Tensor | None = None
    if split_ffn:
        shared0 = layer.ffn.shared_experts(h_ffn0)
        router_logits0, _ = layer.ffn.experts.gate(h_ffn0)
    del h_ffn0

    x_attn1_red = h_attn_ar1.wait()
    del h_attn_ar1
    res1, post1, comb1, h_ffn1, ffn_pre1, _ = mhc_shifted_post_pre(
        x_attn1_red,
        residual[m0:],
        post_mix[m0:],
        res_mix[m0:],
        layer.hc_ffn_fn,
        layer.hc_ffn_scale,
        layer.hc_ffn_base,
        layer.rms_norm_eps,
        layer.hc_eps,
        layer.hc_eps,
        layer.hc_post_alpha,
        layer.hc_sinkhorn_iters,
        pre_mix=attn_pre[m0:],
        norm_weight=layer.ffn_norm.weight,
        norm_eps=layer.ffn_norm.variance_epsilon,
        stream=None,
        reduce_results=False,
        boundary_weight=layer.hc_ffn_boundary_weight,
    )
    del x_attn1, x_attn1_red
    res_full[m0:].copy_(res1)
    del res1
    residual = res_full
    del res_full
    h_ffn[m0:].copy_(h_ffn1)
    del h_ffn1
    post_mix = torch.cat([post0, post1], dim=0)
    res_mix = torch.cat([comb0, comb1], dim=0)
    ffn_pre = torch.cat([ffn_pre0, ffn_pre1], dim=0)
    del post0, post1, comb0, comb1, ffn_pre0, ffn_pre1, attn_pre

    # =========================================================================
    # FFN: Monolithic Routed MoE (ZERO double weight reads!) + Shared H1 overlap
    # =========================================================================
    x_out: torch.Tensor | PendingSplitAR
    if split_ffn:
        assert shared0 is not None and router_logits0 is not None
        experts = layer.ffn.experts
        router_logits1, _ = experts.gate(h_ffn[m0:])
        router_logits = torch.cat([router_logits0, router_logits1], dim=0)
        del router_logits0, router_logits1

        experts.routed_experts._ensure_moe_quant_config_init()
        topk_weights, topk_ids = experts.router.select_experts(
            hidden_states=h_ffn,
            router_logits=router_logits,
            topk_indices_dtype=experts.routed_experts.quant_method.topk_indices_dtype,
            input_ids=input_ids,
        )
        del router_logits
        # Single monolithic MoE call over all M tokens (reads 384 experts ONCE!).
        routed_out = experts.routed_experts.forward_modular(
            x=h_ffn,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        )
        del topk_weights, topk_ids
        if full_mode and defer_ffn_ar:
            # Combine Half 0 immediately and overlap CE_AR(H0) with shared_experts(H1)!
            routed_out[:m0].add_(shared0)
            del shared0
            has_ablation = getattr(layer, "_ablation_direction", None) is not None
            if not has_ablation:
                # In-place reduction on disjoint routed_out halves saves 20 MiB at M=2048.
                h_ffn_ar0 = ce_ar.all_reduce_async(
                    routed_out[:m0], out=routed_out[:m0]
                )
                shared1 = layer.ffn.shared_experts(h_ffn[m0:])
                del h_ffn
                routed_out[m0:].add_(shared1)
                del shared1
                h_ffn_ar1 = ce_ar.all_reduce_async(
                    routed_out[m0:], out=routed_out[m0:]
                )
                x_out = PendingSplitAR(
                    h0=h_ffn_ar0, h1=h_ffn_ar1, out_full=routed_out, m0=m0
                )
            else:
                x_ffn0 = _apply_ablation_if_present(layer, routed_out[:m0])
                ffn_red = torch.empty(
                    (num_tokens, layer.hidden_size),
                    dtype=routed_out.dtype,
                    device=routed_out.device,
                )
                h_ffn_ar0 = ce_ar.all_reduce_async(x_ffn0, out=ffn_red[:m0])
                del x_ffn0

                shared1 = layer.ffn.shared_experts(h_ffn[m0:])
                del h_ffn
                routed_out[m0:].add_(shared1)
                del shared1
                x_ffn1 = _apply_ablation_if_present(layer, routed_out[m0:])
                del routed_out
                h_ffn_ar1 = ce_ar.all_reduce_async(x_ffn1, out=ffn_red[m0:])
                del x_ffn1
                x_out = PendingSplitAR(
                    h0=h_ffn_ar0, h1=h_ffn_ar1, out_full=ffn_red, m0=m0
                )
        else:
            shared1 = layer.ffn.shared_experts(h_ffn[m0:])
            del h_ffn
            routed_out[:m0].add_(shared0)
            del shared0
            routed_out[m0:].add_(shared1)
            del shared1
            x_out = _apply_ablation_if_present(layer, routed_out)
    else:
        x_ffn = layer.ffn(h_ffn, input_ids, mega_gate_metadata)
        del h_ffn
        x_out = _apply_ablation_if_present(layer, x_ffn)

    return x_out, residual, post_mix, res_mix, ffn_pre, previous_aux
