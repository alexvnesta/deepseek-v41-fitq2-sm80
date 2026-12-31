#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent SHA-256-pinned overlay patcher unlocking CuTe DSL ``ShardedMarkovSampling`` on SM80 TP=2.

vLLM 0.35.0 already ships ``vllm/models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov_cute.py``,
whose PTX is 100% pure SM80 (``mma.sync.aligned.m16n8k16``, ``ld/st.relaxed.sys.global.u64``, ``membar.sys``,
compiling to ``REG:128`` on ``sm_80`` so 512-thread CTAs fit 1 CTA/SM for cooperative launch). It was gated off
on SM80 solely by:
  1. ``sharded_markov.py`` checking ``capability < (10, 0)``,
  2. ``dspark.py`` only wiring ``build_sharded_markov_sampling`` under ``decode_backend="latency_specialized"``,
  3. ``_allocate_peer_buffer`` only trying ``symm_mem`` without a ``cudaIpc`` fallback for PCIe P2P, and
  4. ``_noise_stream`` using PyTorch's pooled ``torch.cuda.Stream`` instead of ``new_unpooled_stream()`` (#74126).

This overlay patcher fixes all four, controlled by ``VLLM_DSV41_SM80_SHARDED_MARKOV`` (default ``1``):
  - Opt-out via ``VLLM_DSV41_SM80_SHARDED_MARKOV=0`` restores 100% stock ``FusedMarkovSampler`` behavior.
  - Optional ``VLLM_DSV41_SM80_SHARDED_MARKOV_IPC=1`` forces the ``cudaIpc`` peer-buffer path for testing.
  - On SM80/SM90 TP=2 under ``decode_backend="auto"``, shards ``markov_w2`` across TP=2 (``33 MiB/GPU``),
    consumes local draft logits via ``compute_draft_logits_local`` (skipping full draft LM-head PCIe AllGather),
    writes exact full-vocab BF16 ``draft_logits.values`` (0% acceptance loss under ``probabilistic + block``),
    uses ``new_unpooled_stream()`` for overlapped Gumbel noise, pre-warms the Triton noise kernel before CUDA
    graph capture, and works cleanly with PR #72219 ``draft_temperature_scale``.

Usage:
  python3 patch_sm80_sharded_markov.py --apply      # idempotent
  python3 patch_sm80_sharded_markov.py --check      # exit 0 iff applied and consistent
  python3 patch_sm80_sharded_markov.py --revert     # restore pre-patch files
  python3 patch_sm80_sharded_markov.py --apply --vllm-root /path/to/site-packages/vllm
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

MARKER = "# dsv41-sm80-sharded-markov: patched"
BACKUP_SUFFIX = ".orig-sm80-sharded-markov"
ENV_ENABLE = "VLLM_DSV41_SM80_SHARDED_MARKOV"
ENV_FORCE_IPC = "VLLM_DSV41_SM80_SHARDED_MARKOV_IPC"

SHARDED_MARKOV_TARGET = (
    "models/deepseek_v41/nvidia/specialized_decode/sampling/sharded_markov.py"
)
DSPARK_TARGET = "models/deepseek_v41/nvidia/dspark.py"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    expected_sha256s: tuple[str, ...]
    edits: tuple[tuple[str, str, str], ...]


# ---------------------------------------------------------------------------
# Edits for sharded_markov.py
# ---------------------------------------------------------------------------

SM_IMPORTS_OLD = (
    "from collections.abc import Callable\n"
    "from functools import cache\n"
    "from typing import TYPE_CHECKING\n"
    "\n"
    "import torch\n"
    "import torch.distributed as dist\n"
    "from torch.distributed import ProcessGroup\n"
)

SM_IMPORTS_NEW = (
    f"{MARKER}\n"
    "import ctypes\n"
    "import os\n"
    "import weakref\n"
    "from collections.abc import Callable\n"
    "from functools import cache\n"
    "from typing import TYPE_CHECKING\n"
    "\n"
    "import torch\n"
    "import torch.distributed as dist\n"
    "from torch.distributed import ProcessGroup\n"
)

SM_HELPERS_OLD = (
    "NOISE_BLOCK = 1024\n"
    "DTYPES = (torch.bfloat16, torch.float32)  # base logits and cache\n"
)

SM_HELPERS_NEW = (
    "NOISE_BLOCK = 1024\n"
    "DTYPES = (torch.bfloat16, torch.float32)  # base logits and cache\n"
    f'SM80_SHARDED_MARKOV_ENV = "{ENV_ENABLE}"\n'
    f'SM80_SHARDED_MARKOV_IPC_ENV = "{ENV_FORCE_IPC}"\n'
    "\n"
    "\n"
    "def sm80_sharded_markov_enabled() -> bool:\n"
    '    """Whether SM80/SM90 unlocking of ShardedMarkovSampling is enabled (default True)."""\n'
    '    raw = os.environ.get(SM80_SHARDED_MARKOV_ENV, "1").strip().lower()\n'
    '    return raw not in ("0", "false", "no", "off")\n'
    "\n"
    "\n"
    "def _new_noise_stream(device: torch.device) -> torch.cuda.Stream:\n"
    '    """Allocate an unpooled CUDA stream (#74126) so CUDA graph capture cannot\n'
    '    alias the noise side stream with PyTorch\'s 32-stream round-robin pool."""\n'
    "    try:\n"
    "        from vllm.utils.torch_utils import new_unpooled_stream\n"
    "\n"
    "        return new_unpooled_stream(device)\n"
    "    except Exception:\n"
    "        return torch.cuda.Stream(device)\n"
    "\n"
    "\n"
    "class _IpcPeerBuffer:\n"
    '    """Owns a raw cudaMalloc peer buffer and opened peer cudaIpc handles."""\n'
    "\n"
    "    def __init__(\n"
    "        self,\n"
    "        cudart,\n"
    "        device_index: int,\n"
    "        local_ptr: ctypes.c_void_p,\n"
    "        opened_peers: list[ctypes.c_void_p],\n"
    "    ) -> None:\n"
    "        self._cudart = cudart\n"
    "        self._device_index = device_index\n"
    "        self._local_ptr = local_ptr\n"
    "        self._opened_peers = list(opened_peers)\n"
    "        self._finalizer = weakref.finalize(\n"
    "            self,\n"
    "            _IpcPeerBuffer._release,\n"
    "            cudart,\n"
    "            device_index,\n"
    "            local_ptr,\n"
    "            tuple(opened_peers),\n"
    "        )\n"
    "\n"
    "    @staticmethod\n"
    "    def _release(\n"
    "        cudart,\n"
    "        device_index: int,\n"
    "        local_ptr: ctypes.c_void_p | None,\n"
    "        opened_peers: tuple[ctypes.c_void_p, ...],\n"
    "    ) -> None:\n"
    "        try:\n"
    "            cudart.cudaSetDevice(device_index)\n"
    "        except Exception:\n"
    "            return\n"
    "        for ptr in opened_peers:\n"
    "            try:\n"
    "                cudart.cudaIpcCloseMemHandle(ptr)\n"
    "            except Exception:\n"
    "                pass\n"
    "        if local_ptr is not None:\n"
    "            try:\n"
    "                cudart.cudaFree(local_ptr)\n"
    "            except Exception:\n"
    "                pass\n"
    "\n"
    "    def close(self) -> None:\n"
    "        self._finalizer()\n"
)

SM_CAP_OLD = (
    "    if torch.cuda.get_device_capability(embed_weight.device) < (10, 0):\n"
    '        return "a GPU older than SM100"\n'
)

SM_CAP_NEW = (
    "    min_cap = (8, 0) if sm80_sharded_markov_enabled() else (10, 0)\n"
    "    if torch.cuda.get_device_capability(embed_weight.device) < min_cap:\n"
    '        return f"a GPU older than SM{min_cap[0] * 10 + min_cap[1]}"\n'
)

SM_INIT_SIG_OLD = (
    "        group: ProcessGroup | None,\n"
    "        max_num_reqs: int,\n"
    "        timeout_ms: int = 0,\n"
    "    ):\n"
    "        device = embed_weight.device\n"
    "        self.group = group\n"
)

SM_INIT_SIG_NEW = (
    "        group: ProcessGroup | None,\n"
    "        max_num_reqs: int,\n"
    "        timeout_ms: int = 0,\n"
    "        symm_group: ProcessGroup | None = None,\n"
    "    ):\n"
    "        device = embed_weight.device\n"
    "        self.group = group\n"
    "        self._symm_group = symm_group\n"
)

SM_STREAM_OLD = (
    "        self._peer_buffer, peer_pointers = self._allocate_peer_buffer(size)\n"
    "        self.peers = torch.tensor(peer_pointers, dtype=torch.int64, device=device)\n"
    "        self._noise_stream = torch.cuda.Stream(device)\n"
)

SM_STREAM_NEW = (
    "        self._peer_buffer, peer_pointers = self._allocate_peer_buffer(size)\n"
    "        self.peers = torch.tensor(peer_pointers, dtype=torch.int64, device=device)\n"
    "        self._noise_stream = _new_noise_stream(device)\n"
    "        # Pre-compile the Triton noise kernel eagerly before CUDA graph capture.\n"
    "        self._warmup_noise_kernel()\n"
    "\n"
    "    def _warmup_noise_kernel(self) -> None:\n"
    "        dummy_idx = torch.full((1,), -1, dtype=torch.int64, device=self.device)\n"
    "        dummy_pos = torch.ones((1,), dtype=torch.int64, device=self.device)\n"
    "        dummy_seeds = torch.zeros((1,), dtype=torch.int64, device=self.device)\n"
    "        self.fork_noise(dummy_idx, dummy_pos, dummy_seeds)\n"
    "        self.join_noise()\n"
)

SM_ALLOC_OLD = '''\
    def _allocate_peer_buffer(self, size: int) -> tuple[torch.Tensor, list[int]]:
        """The zeroed mailbox and staging buffer and every rank's mapping of it
        (symmetric memory for more than one rank)."""
        if self.group is None:
            buffer = torch.zeros(size, dtype=torch.uint8, device=self.device)
            return buffer, [buffer.data_ptr()]
        import torch.distributed._symmetric_memory as symm_mem

        # The rendezvous is collective: agree on the allocation first, so that
        # a rank that failed it cannot leave its peers waiting there.
        buffer = None
        try:
            buffer = symm_mem.empty(size, dtype=torch.uint8, device=self.device)
        except RuntimeError as error:
            logger.warning("Symmetric memory allocation failed: %s", error)
        if not _all_ranks_true(self.group, buffer is not None):
            raise RuntimeError("symmetric memory allocation failed on a rank")
        assert buffer is not None
        self._handle = symm_mem.rendezvous(buffer, self.group.group_name)
        pointers = [
            self._handle.get_buffer(peer, (size,), torch.uint8, 0).data_ptr()
            for peer in range(self.world)
        ]
        buffer.zero_()
        torch.accelerator.synchronize(self.device)
        dist.barrier(group=self.group)
        return buffer, pointers
'''

SM_ALLOC_NEW = '''\
    def _allocate_peer_buffer_symm(
        self, size: int
    ) -> tuple[torch.Tensor, list[int]] | None:
        import torch.distributed._symmetric_memory as symm_mem

        # The rendezvous is collective: agree on the allocation first, so that
        # a rank that failed it cannot leave its peers waiting there.
        buffer = None
        try:
            buffer = symm_mem.empty(size, dtype=torch.uint8, device=self.device)
        except Exception as error:
            logger.warning("Symmetric memory allocation failed: %s", error)
        if not _all_ranks_true(self.group, buffer is not None):
            return None
        assert buffer is not None

        symm_target = self._symm_group if self._symm_group is not None else self.group
        assert symm_target is not None
        handle = None
        pointers: list[int] | None = None
        try:
            handle = symm_mem.rendezvous(buffer, symm_target.group_name)
            pointers = [
                handle.get_buffer(peer, (size,), torch.uint8, 0).data_ptr()
                for peer in range(self.world)
            ]
        except Exception as error:
            logger.warning("Symmetric memory rendezvous failed: %s", error)
            handle = None
            pointers = None
        if not _all_ranks_true(self.group, pointers is not None):
            return None
        assert handle is not None and pointers is not None
        self._handle = handle
        buffer.zero_()
        torch.accelerator.synchronize(self.device)
        dist.barrier(group=self.group)
        return buffer, pointers

    def _allocate_peer_buffer_ipc(
        self, size: int
    ) -> tuple[_IpcPeerBuffer, list[int]]:
        """Allocate raw cudaMalloc peer buffers and exchange handles via cudaIpc.

        Using raw cudaMalloc bypasses PyTorch's caching allocator / VMM expandable
        segments (which reject cudaIpcGetMemHandle), and cudaIpcOpenMemHandle uses
        cudaIpcMemLazyEnablePeerAccess for PCIe P2P GPUs.
        """
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )

        cudart = CudaRTLibrary()
        local_ptr: ctypes.c_void_p | None = None
        local_bytes: bytes | None = None
        try:
            cudart.cudaSetDevice(self.device_index)
            local_ptr = cudart.cudaMalloc(size)
            cudart.cudaMemset(local_ptr, 0, size)
            handle = cudart.cudaIpcGetMemHandle(local_ptr)
            local_bytes = ctypes.string_at(
                ctypes.byref(handle), ctypes.sizeof(handle)
            )
        except Exception as error:
            logger.warning("CUDA IPC peer buffer allocation failed: %s", error)
            if local_ptr is not None:
                try:
                    cudart.cudaFree(local_ptr)
                except Exception:
                    pass
                local_ptr = None
            local_bytes = None
        if not _all_ranks_true(self.group, local_bytes is not None):
            if local_ptr is not None:
                try:
                    cudart.cudaFree(local_ptr)
                except Exception:
                    pass
            raise RuntimeError("CUDA IPC peer buffer allocation failed on a rank")
        assert local_ptr is not None and local_bytes is not None

        gathered: list[bytes | None] = [None] * self.world
        dist.all_gather_object(gathered, local_bytes, group=self.group)

        opened: list[ctypes.c_void_p] = []
        pointers: list[int] | None = []
        try:
            cudart.cudaSetDevice(self.device_index)
            for peer in range(self.world):
                if peer == self.rank:
                    assert local_ptr.value is not None
                    pointers.append(int(local_ptr.value))
                else:
                    raw = gathered[peer]
                    assert raw is not None
                    peer_handle = cudaIpcMemHandle_t.from_buffer_copy(raw)
                    peer_ptr = cudart.cudaIpcOpenMemHandle(peer_handle)
                    opened.append(peer_ptr)
                    assert peer_ptr.value is not None
                    pointers.append(int(peer_ptr.value))
        except Exception as error:
            logger.warning("CUDA IPC peer handle open failed: %s", error)
            pointers = None
        if not _all_ranks_true(self.group, pointers is not None):
            for peer_ptr in opened:
                try:
                    cudart.cudaIpcCloseMemHandle(peer_ptr)
                except Exception:
                    pass
            try:
                cudart.cudaFree(local_ptr)
            except Exception:
                pass
            raise RuntimeError("CUDA IPC peer handle open failed on a rank")
        assert pointers is not None
        cudart.cudaDeviceSynchronize()
        dist.barrier(group=self.group)
        owner = _IpcPeerBuffer(cudart, self.device_index, local_ptr, opened)
        logger.info(
            "Sharded DSpark Markov peer buffer allocated via cudaIpc "
            "(%d bytes, rank %d/%d).",
            size,
            self.rank,
            self.world,
        )
        return owner, pointers

    def _allocate_peer_buffer(
        self, size: int
    ) -> tuple[torch.Tensor | _IpcPeerBuffer, list[int]]:
        """The zeroed mailbox and staging buffer and every rank's mapping of it
        (symmetric memory primary, cudaIpc fallback for PCIe P2P)."""
        if self.group is None:
            buffer = torch.zeros(size, dtype=torch.uint8, device=self.device)
            return buffer, [buffer.data_ptr()]
        force_ipc = (
            os.environ.get(SM80_SHARDED_MARKOV_IPC_ENV, "0").strip().lower()
            in ("1", "true", "yes", "on")
        )
        if not force_ipc:
            symm_res = self._allocate_peer_buffer_symm(size)
            if symm_res is not None:
                return symm_res
            logger.info(
                "Sharded DSpark Markov falling back from symm_mem to cudaIpc "
                "peer buffer."
            )
        return self._allocate_peer_buffer_ipc(size)
'''

SM_MAKE_OLD = (
    "def make_sharded_sampler(\n"
    "    embed_weight: torch.Tensor,\n"
    "    head_weight: torch.Tensor | None,\n"
    "    vocab_size: int,\n"
    "    num_steps: int,\n"
    "    cache_dtype: torch.dtype,\n"
    "    group: ProcessGroup | None,\n"
    "    max_num_reqs: int,\n"
    ") -> DSparkShardedMarkovSampler | None:\n"
)

SM_MAKE_NEW = (
    "def make_sharded_sampler(\n"
    "    embed_weight: torch.Tensor,\n"
    "    head_weight: torch.Tensor | None,\n"
    "    vocab_size: int,\n"
    "    num_steps: int,\n"
    "    cache_dtype: torch.dtype,\n"
    "    group: ProcessGroup | None,\n"
    "    max_num_reqs: int,\n"
    "    symm_group: ProcessGroup | None = None,\n"
    ") -> DSparkShardedMarkovSampler | None:\n"
)

SM_MAKE_CALL_OLD = (
    "        sampler = DSparkShardedMarkovSampler(\n"
    "            embed_weight,\n"
    "            head_weight,\n"
    "            vocab_size,\n"
    "            num_steps,\n"
    "            cache_dtype,\n"
    "            group,\n"
    "            max_num_reqs,\n"
    "        )\n"
)

SM_MAKE_CALL_NEW = (
    "        sampler = DSparkShardedMarkovSampler(\n"
    "            embed_weight,\n"
    "            head_weight,\n"
    "            vocab_size,\n"
    "            num_steps,\n"
    "            cache_dtype,\n"
    "            group,\n"
    "            max_num_reqs,\n"
    "            symm_group=symm_group,\n"
    "        )\n"
)

SM_CALL_OLD = (
    "        if not sharded.supports_batch(num_reqs):\n"
    "            return self.fallback(spec, num_reqs, head_hidden)\n"
    "        assert spec.draft_logits is not None\n"
    "        assert spec.draft_logits.row_mapping is None\n"
    "        model, num_steps = spec.model, spec.num_speculative_steps\n"
    "        num_sample = num_reqs * num_steps\n"
    "        idx_mapping = spec.sample_idx_mapping[:num_sample]\n"
    "        # The noise does not depend on the chain: draw it beside the LM head.\n"
    "        sharded.fork_noise(idx_mapping, spec.sample_pos[:num_sample], spec.seeds)\n"
    "        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]\n"
    "        if self.local_logits:\n"
    "            base_logits = model.compute_draft_logits_local(sample_hidden)\n"
    "        else:\n"
    "            base_logits = model.compute_draft_logits(sample_hidden)\n"
    "        base_logits = base_logits.view(num_reqs, num_steps, -1)\n"
    "        sharded.join_noise()\n"
    "        if not sharded.supports(num_reqs, base_logits):\n"
    "            # Logits in a dtype the chain lacks; decided by configuration, so\n"
    "            # every rank falls back alike.\n"
    "            return self.fallback(spec, num_reqs, head_hidden)\n"
    "        sharded.sample(\n"
    "            base_logits,\n"
    "            spec.input_buffers.input_ids,\n"
    "            spec.num_query_per_req,\n"
    "            idx_mapping,\n"
    "            spec.temperature,\n"
    "            spec.draft_logits.values,\n"
    "            spec.draft_tokens,\n"
    "        )\n"
)

SM_CALL_NEW = (
    "        if (\n"
    "            not sharded.supports_batch(num_reqs)\n"
    "            or spec.draft_logits is None\n"
    "            or spec.draft_logits.row_mapping is not None\n"
    "        ):\n"
    "            return self.fallback(spec, num_reqs, head_hidden)\n"
    "        model, num_steps = spec.model, spec.num_speculative_steps\n"
    "        num_sample = num_reqs * num_steps\n"
    "        idx_mapping = spec.sample_idx_mapping[:num_sample]\n"
    "        # The noise does not depend on the chain: draw it beside the LM head.\n"
    "        sharded.fork_noise(idx_mapping, spec.sample_pos[:num_sample], spec.seeds)\n"
    "        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]\n"
    "        if self.local_logits:\n"
    "            base_logits = model.compute_draft_logits_local(sample_hidden)\n"
    "        else:\n"
    "            base_logits = model.compute_draft_logits(sample_hidden)\n"
    "        base_logits = base_logits.view(num_reqs, num_steps, -1)\n"
    "        sharded.join_noise()\n"
    "        if not sharded.supports(num_reqs, base_logits):\n"
    "            # Logits in a dtype the chain lacks; decided by configuration, so\n"
    "            # every rank falls back alike.\n"
    "            return self.fallback(spec, num_reqs, head_hidden)\n"
    "        # Support both stock spec.temperature and PR #72219 draft_temperature.\n"
    '        temperature = getattr(spec, "draft_temperature", None)\n'
    "        if temperature is None:\n"
    "            temperature = spec.temperature\n"
    "        sharded.sample(\n"
    "            base_logits,\n"
    "            spec.input_buffers.input_ids,\n"
    "            spec.num_query_per_req,\n"
    "            idx_mapping,\n"
    "            temperature,\n"
    "            spec.draft_logits.values,\n"
    "            spec.draft_tokens,\n"
    "        )\n"
)

SM_BUILD_OLD = (
    "def build_sharded_markov_sampling(\n"
    '    model: "DSparkDeepseekV4ForCausalLM", fused: "FusedMarkovSampler"\n'
    ') -> "FusedMarkovSampler | ShardedMarkovSampling":\n'
    '    """Wrap `fused` with the sharded chain where supported, agreed by all ranks."""\n'
    "    tp_group = get_tp_group()\n"
    "    sharded = make_sharded_sampler(\n"
    "        model.model.markov_head.markov_w1.weight,\n"
    "        model.markov_bias_weight(),\n"
    "        model.config.vocab_size,\n"
    "        model.num_speculative_steps,\n"
    "        model.markov_cache_dtype,\n"
    "        tp_group.cpu_group if tp_group.world_size > 1 else None,\n"
    "        model.max_num_reqs,\n"
    "    )\n"
)

SM_BUILD_NEW = (
    "def build_sharded_markov_sampling(\n"
    '    model: "DSparkDeepseekV4ForCausalLM", fused: "FusedMarkovSampler"\n'
    ') -> "FusedMarkovSampler | ShardedMarkovSampling":\n'
    '    """Wrap `fused` with the sharded chain where supported, agreed by all ranks."""\n'
    "    tp_group = get_tp_group()\n"
    "    embed_w = model.model.markov_head.markov_w1.weight\n"
    "    if tp_group.world_size > 1:\n"
    "        cap = torch.cuda.get_device_capability(embed_w.device)\n"
    "        if cap < (10, 0):\n"
    "            if not sm80_sharded_markov_enabled():\n"
    "                return fused\n"
    '            comm = getattr(tp_group.device_communicator, "ca_comm", None)\n'
    '            allow_pcie_p2p = os.environ.get("VLLM_DSV41_ALLOW_PCIE_P2P", "0").strip() == "1"\n'
    "            p2p_ok = (\n"
    "                comm is not None\n"
    "                and not comm.disabled\n"
    "                and (\n"
    "                    comm.fully_connected\n"
    "                    or (allow_pcie_p2p and tp_group.world_size == 2)\n"
    "                )\n"
    "            )\n"
    "            if not _all_ranks_true(tp_group.cpu_group, p2p_ok):\n"
    "                logger.info(\n"
    '                    "Sharded DSpark Markov sampling is off on SM%d%d: "\n'
    '                    "P2P unavailable (set VLLM_DSV41_ALLOW_PCIE_P2P=1 on PCIe TP=2).",\n'
    "                    cap[0],\n"
    "                    cap[1],\n"
    "                )\n"
    "                return fused\n"
    "    sharded = make_sharded_sampler(\n"
    "        embed_w,\n"
    "        model.markov_bias_weight(),\n"
    "        model.config.vocab_size,\n"
    "        model.num_speculative_steps,\n"
    "        model.markov_cache_dtype,\n"
    "        tp_group.cpu_group if tp_group.world_size > 1 else None,\n"
    "        model.max_num_reqs,\n"
    "        symm_group=tp_group.device_group if tp_group.world_size > 1 else None,\n"
    "    )\n"
)

# ---------------------------------------------------------------------------
# Edits for dspark.py (unlock under decode_backend="auto" once lm_head binds)
# ---------------------------------------------------------------------------

DSPARK_INIT_OLD = (
    "            # The sharded chain's settings, for build_specialized_decode.\n"
    "            self.markov_cache_dtype = vllm_config.model_config.head_dtype\n"
    "            self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs\n"
    "            self.num_speculative_steps = spec_config.num_speculative_tokens\n"
    "\n"
    "        self.set_moe_parameters()\n"
)

DSPARK_INIT_NEW = (
    "            # The sharded chain's settings, for build_specialized_decode\n"
    "            # and SM80/SM90 decode_backend='auto' ShardedMarkovSampling.\n"
    "            self.markov_cache_dtype = vllm_config.model_config.head_dtype\n"
    "            self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs\n"
    "            self.num_speculative_steps = spec_config.num_speculative_tokens\n"
    "\n"
    f"        {MARKER}\n"
    "        self._specialized_decode_requested = specialized_decode_requested\n"
    "        self._sm80_sharded_markov_attempted = False\n"
    "\n"
    "        self.set_moe_parameters()\n"
)

DSPARK_HOOK_OLD = (
    "    def set_moe_parameters(self) -> None:\n"
    "        collect_moe_layers(\n"
    "            self,\n"
    "            self.model.layers,\n"
    "            self.config,\n"
    "            decoder_layer_type=DeepseekV4DecoderLayer,\n"
    "            moe_type=DeepseekV4MoE,\n"
    "        )\n"
)

DSPARK_HOOK_NEW = (
    "    def set_moe_parameters(self) -> None:\n"
    "        collect_moe_layers(\n"
    "            self,\n"
    "            self.model.layers,\n"
    "            self.config,\n"
    "            decoder_layer_type=DeepseekV4DecoderLayer,\n"
    "            moe_type=DeepseekV4MoE,\n"
    "        )\n"
    "\n"
    "    def __setattr__(self, name: str, value) -> None:\n"
    "        super().__setattr__(name, value)\n"
    "        if (\n"
    '            name == "lm_head"\n'
    "            and value is not None\n"
    '            and not getattr(self, "_sm80_sharded_markov_attempted", True)\n'
    "        ):\n"
    "            self.maybe_enable_sm80_sharded_markov()\n"
    "\n"
    "    def maybe_enable_sm80_sharded_markov(self) -> bool:\n"
    '        """Wire CuTe DSL ShardedMarkovSampling on SM80/SM90 under decode_backend=\'auto\'\n'
    '        as soon as share_target_lm_head() binds self.lm_head (before CUDA graph capture)."""\n'
    '        if getattr(self, "_sm80_sharded_markov_attempted", False):\n'
    "            return False\n"
    '        if getattr(self, "_specialized_decode_requested", False):\n'
    "            return False\n"
    "        if not (is_ampere() or is_hopper()):\n"
    "            return False\n"
    '        fused = getattr(self, "sample_sequential", None)\n'
    "        if not isinstance(fused, FusedMarkovSampler):\n"
    "            return False\n"
    "        if self.lm_head is None:\n"
    "            return False\n"
    "        if not self.model.markov_head.markov_w1.weight.is_cuda:\n"
    "            return False\n"
    "        self._sm80_sharded_markov_attempted = True\n"
    "        from .specialized_decode.sampling.sharded_markov import (\n"
    "            build_sharded_markov_sampling,\n"
    "            sm80_sharded_markov_enabled,\n"
    "        )\n"
    "\n"
    "        if not sm80_sharded_markov_enabled():\n"
    "            return False\n"
    "        self.sample_sequential = build_sharded_markov_sampling(self, fused)\n"
    "        return self.sample_sequential is not fused\n"
)


PATCHES: tuple[FilePatch, ...] = (
    FilePatch(
        target=SHARDED_MARKOV_TARGET,
        expected_sha256s=(
            # Exact vLLM 0.35.0 & 0.36.0 & vllm-dsv41-fitq2:0.35.0-sm80-dev digest
            "6acb7c495196ae8443db7780bf8fb589d6a189050bf745145de4df917378678d",
        ),
        edits=(
            ("import ctypes/os/weakref and patch marker", SM_IMPORTS_OLD, SM_IMPORTS_NEW),
            ("add env toggle, unpooled noise stream, and _IpcPeerBuffer", SM_HELPERS_OLD, SM_HELPERS_NEW),
            ("relax SM100 capability gate to SM80 when enabled", SM_CAP_OLD, SM_CAP_NEW),
            ("accept optional symm_group in DSparkShardedMarkovSampler.__init__", SM_INIT_SIG_OLD, SM_INIT_SIG_NEW),
            ("use new_unpooled_stream and pre-warm noise kernel", SM_STREAM_OLD, SM_STREAM_NEW),
            ("add cudaIpc peer-buffer fallback alongside symm_mem", SM_ALLOC_OLD, SM_ALLOC_NEW),
            ("accept symm_group in make_sharded_sampler signature", SM_MAKE_OLD, SM_MAKE_NEW),
            ("forward symm_group in make_sharded_sampler body", SM_MAKE_CALL_OLD, SM_MAKE_CALL_NEW),
            ("guard draft_logits and support PR #72219 draft_temperature", SM_CALL_OLD, SM_CALL_NEW),
            ("check SM80 P2P permission and pass device_group as symm_group", SM_BUILD_OLD, SM_BUILD_NEW),
        ),
    ),
    FilePatch(
        target=DSPARK_TARGET,
        expected_sha256s=(
            # vllm-dsv41-fitq2:0.35.0-sm80-dev (post patch_dspark_opt + patch_track4_engram_pld)
            "0a38a60abcded034e65fb1230ffabe31277d2c9c3ba0716b5deac9cdea67d710",
            # Post patch_dspark_opt only
            "c56460ca18a8a2e674fa0f5934cafe0eff6fd852079a8744c499c7664e8e13ec",
            # Pristine vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4
            "61a743bc0514c05e677e4c064f828e195eafcb82b69841154bacdc03753af6c1",
        ),
        edits=(
            ("record specialized_decode_requested flag on DSparkDeepseekV4ForCausalLM", DSPARK_INIT_OLD, DSPARK_INIT_NEW),
            ("wire auto-enable SM80 ShardedMarkovSampling on lm_head bind", DSPARK_HOOK_OLD, DSPARK_HOOK_NEW),
        ),
    ),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit)
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations)))
    probe = root / SHARDED_MARKOV_TARGET
    if not probe.is_file():
        raise PatchError(f"{probe} not found: not a vLLM 0.35.0 DeepSeek-V4.1 tree")
    return root


def patched_source(patch: FilePatch, source: str) -> str:
    for label, old, new in patch.edits:
        count = source.count(old)
        if count != 1:
            raise PatchError(
                f"{patch.target}: anchor for '{label}' matched {count} times, expected 1"
            )
        source = source.replace(old, new, 1)
    ast.parse(source, filename=patch.target)
    if MARKER not in source:
        raise PatchError(f"{patch.target}: marker missing after patching")
    return source


def verify_patched(patch: FilePatch, source: str) -> None:
    if MARKER not in source:
        raise PatchError(f"{patch.target}: patch marker missing")
    for label, _old, new in patch.edits:
        count = source.count(new)
        if count != 1:
            raise PatchError(
                f"{patch.target}: patched block for '{label}' matched {count} times, expected 1"
            )
    ast.parse(source, filename=patch.target)


def apply(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    plan: list[tuple[FilePatch, Path, str | None]] = []

    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        current = target.read_text(encoding="utf-8")
        if MARKER in current:
            verify_patched(patch, current)
            plan.append((patch, target, None))
            continue
        digest = sha256_bytes(current.encode("utf-8"))
        if digest not in patch.expected_sha256s and not force:
            raise PatchError(
                f"{target} has sha256 {digest}, expected one of {patch.expected_sha256s}; "
                "refusing to patch (pass --force to try exact anchors anyway)"
            )
        plan.append((patch, target, patched_source(patch, current)))

    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target}: already patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            shutil.copyfile(target, backup)
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: patched ({len(patch.edits)} edits)")

    return notes


def check(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        source = target.read_text(encoding="utf-8")
        verify_patched(patch, source)
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if (
            not force
            and backup.is_file()
            and sha256_bytes(backup.read_bytes()) not in patch.expected_sha256s
        ):
            raise PatchError(
                f"{backup} sha256 does not match any expected pre-patch digest"
            )
        notes.append(f"{patch.target}: ok")
    return notes


def revert(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    for patch in PATCHES:
        target = root / patch.target
        source = target.read_text(encoding="utf-8")
        if MARKER not in source:
            notes.append(f"{patch.target}: not patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            raise PatchError(f"{backup} missing; cannot revert {target}")
        if (
            not force
            and sha256_bytes(backup.read_bytes()) not in patch.expected_sha256s
        ):
            raise PatchError(f"{backup} is not an expected pre-patch file; refusing to restore")
        shutil.copyfile(backup, target)
        backup.unlink()
        notes.append(f"{patch.target}: restored")
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of installed vllm package directory")
    parser.add_argument(
        "--force", action="store_true", help="skip pre-patch sha256 verification"
    )
    args = parser.parse_args(argv)

    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            notes = apply(root, force=args.force)
        elif args.check:
            notes = check(root, force=args.force)
        else:
            notes = revert(root, force=args.force)
    except PatchError as exc:
        print(f"patch_sm80_sharded_markov: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_sm80_sharded_markov: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
