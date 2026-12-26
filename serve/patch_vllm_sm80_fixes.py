#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher backporting 5 high-priority upstream vLLM fixes onto v0.35.0.

Pinned to pristine SHA-256 digests from ``vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4`` and
100% orthogonal to ``patch_fitq2_vllm.py`` (zero overlapping target files):

  1. PR #73388 — ``v1/attention/backends/mla/compressor_utils.py``:
     Guard ``CompressedSlotMappingKernel`` with ``other=0`` and ``block_numbers != 0``
     so dummy/padded rows never clobber shared reserved physical null block 0.
  2. PR #74126 — ``utils/torch_utils.py``, ``v1/attention/backends/mla/index_group.py``:
     Add ``new_unpooled_stream()`` via ``CudaRTLibrary.cudaStreamCreateWithFlags``
     outside PyTorch's 32-stream round-robin pool, eliminating hidden CUDA-graph
     stream-aliasing edges for ``aux_stream()`` and sparse-MLA ``prefill_stream`` /
     ``side_stream``.
  3. PR #74588 — ``v1/worker/gpu/spec_decode/rejection_sampler_utils.py``:
     Propagate and reject ``NaN`` draft logits in speculative rejection sampling
     (prevents IEEE ``minNum`` from turning ``NaN`` into unconditional acceptance or
     resampling ``token_id=0`` under ``temperature > 0``).
  4. PR #77451 — ``tokenizers/deepseek_v41_encoding.py``:
     Emit the ``<｜Assistant｜>`` (+ thinking) turn header on leading ``system``
     messages when trailing or followed directly by an ``assistant`` turn.
  5. PR #70550 — ``utils/host_memory.py``, ``models/deepseek_v41/common/engram.py``:
     Drain pending CUDA error via ``cudaGetLastError()`` after failed
     ``cudaHostRegister`` / ``cudaHostUnregister`` so subsequent kernel launch checks
     cannot be poisoned.

Usage:
  python3 patch_vllm_sm80_fixes.py --apply      # idempotent
  python3 patch_vllm_sm80_fixes.py --check      # exit 0 iff applied and consistent
  python3 patch_vllm_sm80_fixes.py --revert     # restore pristine files
  python3 patch_vllm_sm80_fixes.py --apply --vllm-root /path/to/site-packages/vllm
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

MARKER = "# dsv41-sm80-fix:"
BACKUP_SUFFIX = ".orig-sm80-fix"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    pr: str
    target: str
    pristine_sha256: str
    edits: tuple[tuple[str, str, str], ...]


# Pristine SHA-256 digests from vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4
PATCHES: tuple[FilePatch, ...] = (
    # ------------------------------------------------------------------
    # 1. PR #73388: null-block-0 KV corruption guard in compressor_utils.py
    # ------------------------------------------------------------------
    FilePatch(
        pr="#73388",
        target="v1/attention/backends/mla/compressor_utils.py",
        pristine_sha256="197e0689ed558359fa18021664128862ab3526b55458ba1420922497e4c1d5bf",
        edits=(
            (
                "#73388 guard block_numbers != 0 in CompressedSlotMappingKernel",
                "            block_numbers = tl.load(\n"
                "                block_table_ptr + batch_idx * block_table_stride + block_ids,\n"
                "                mask=mask & is_valid,\n"
                "            )\n"
                "            slot_ids = block_numbers.to(tl.int64) * block_size + (\n"
                "                pos_after_compress % block_size\n"
                "            )\n"
                "\n"
                "            # NOTE\n"
                "            slot_ids = tl.where(is_valid, slot_ids, PAD_ID)\n",
                "            block_numbers = tl.load(\n"
                "                block_table_ptr + batch_idx * block_table_stride + block_ids,\n"
                "                mask=mask & is_valid,\n"
                "                other=0,\n"
                "            )\n"
                "            slot_ids = block_numbers.to(tl.int64) * block_size + (\n"
                "                pos_after_compress % block_size\n"
                "            )\n"
                "\n"
                f"            {MARKER} #73388 skip reserved null block 0\n"
                "            # Block 0 is the reserved null block; dummy or padded rows whose\n"
                "            # block_table entry is 0 must map to PAD_ID rather than writing\n"
                "            # into overlaid physical block 0.\n"
                "            slot_ids = tl.where(is_valid & (block_numbers != 0), slot_ids, PAD_ID)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 2. PR #74126: unpooled CUDA streams outside PyTorch's 32-stream pool
    # ------------------------------------------------------------------
    FilePatch(
        pr="#74126",
        target="utils/torch_utils.py",
        pristine_sha256="4d51c04de3f6e7952987cc8d3aa993aa42413875240d4d9a6a75ba80c234638c",
        edits=(
            (
                "#74126 import functools in utils/torch_utils.py",
                "import array\n"
                "import contextlib\n"
                "import os\n",
                "import array\n"
                "import contextlib\n"
                f"import functools  {MARKER} #74126\n"
                "import os\n",
            ),
            (
                "#74126 add new_unpooled_stream() and wire aux_stream()",
                "    return _current_stream_tls.value\n"
                "\n"
                "\n"
                "# Global auxiliary stream for running operations in background streams.\n"
                "# We have single global auxiliary stream to avoid an explosion of streams\n"
                "# for every layer (and make profiling look sane).\n"
                "#\n"
                "# aux_stream() is currently used for:\n"
                "#   - MoE shared_expert overlap with router\n"
                "_aux_stream: torch.cuda.Stream | None = None\n"
                "\n"
                "\n"
                "def aux_stream() -> torch.cuda.Stream | None:\n"
                '    """Ensures aux_stream is initialized only once."""\n'
                "    global _aux_stream\n"
                "\n"
                "    from vllm.platforms import current_platform\n"
                "\n"
                "    if _aux_stream is None and current_platform.is_cuda_alike():\n"
                "        _aux_stream = torch.cuda.Stream()\n"
                "\n"
                "    return _aux_stream\n",
                "    return _current_stream_tls.value\n"
                "\n"
                "\n"
                f"_CUDA_STREAM_NON_BLOCKING = 0x01  {MARKER} #74126\n"
                "\n"
                "\n"
                "@functools.cache\n"
                "def _cuda_rt_library():\n"
                "    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary\n"
                "\n"
                "    return CudaRTLibrary()\n"
                "\n"
                "\n"
                "def new_unpooled_stream(\n"
                "    device: torch.device | str | int | None = None,\n"
                ") -> torch.Stream:\n"
                '    """Create a stream that no `torch.Stream()` call can return: on NVIDIA GPUs\n'
                "    it is created outside torch's 32-stream pool; other platforms get\n"
                "    `torch.Stream(device=device)`. The stream is never destroyed, so create it\n"
                '    once per process."""\n'
                "    from vllm.platforms import current_platform\n"
                "\n"
                "    if device is None:\n"
                "        device = torch.device(current_platform.device_type)\n"
                "    elif not isinstance(device, torch.device):\n"
                "        device = torch.device(device)\n"
                '    if not current_platform.is_cuda() or device.type != "cuda":\n'
                "        return torch.Stream(device=device)\n"
                "    # Pass an explicit index: on CUDA 12+ torch can defer a device switch, and\n"
                "    # device_index(None) does not apply it, so the CUDA runtime could create the\n"
                "    # stream on another device.\n"
                "    index = (\n"
                "        torch.accelerator.current_device_index()\n"
                "        if device.index is None\n"
                "        else device.index\n"
                "    )\n"
                "    with torch.accelerator.device_index(index):\n"
                "        handle = _cuda_rt_library().cudaStreamCreateWithFlags(\n"
                "            _CUDA_STREAM_NON_BLOCKING\n"
                "        )\n"
                '    return torch.cuda.ExternalStream(handle, device=torch.device("cuda", index))\n'
                "\n"
                "\n"
                "# Global auxiliary stream for running operations in background streams.\n"
                "# We have single global auxiliary stream to avoid an explosion of streams\n"
                "# for every layer (and make profiling look sane).\n"
                "#\n"
                "# aux_stream() is currently used for:\n"
                "#   - MoE shared_expert overlap with router\n"
                "_aux_stream: torch.cuda.Stream | None = None\n"
                "\n"
                "\n"
                "def aux_stream() -> torch.cuda.Stream | None:\n"
                '    """Ensures aux_stream is initialized only once. On NVIDIA GPUs it is created\n'
                "    with `new_unpooled_stream()`, outside torch's stream pool; on other platforms\n"
                '    it behaves the same as `torch.Stream`."""\n'
                "    global _aux_stream\n"
                "\n"
                "    from vllm.platforms import current_platform\n"
                "\n"
                "    if _aux_stream is None and current_platform.is_cuda_alike():\n"
                "        _aux_stream = (\n"
                "            new_unpooled_stream()\n"
                "            if current_platform.is_cuda()\n"
                "            else torch.cuda.Stream()\n"
                "        )\n"
                "\n"
                "    return _aux_stream\n",
            ),
        ),
    ),
    FilePatch(
        pr="#74126",
        target="v1/attention/backends/mla/index_group.py",
        pristine_sha256="17b63afe797e142c21d2578f328dfa8d2eee6a4a4e9d50ca2be99fc81c5fdc18",
        edits=(
            (
                "#74126 import new_unpooled_stream in index_group.py",
                "from vllm.utils.torch_utils import current_stream\n",
                f"from vllm.utils.torch_utils import current_stream, new_unpooled_stream  {MARKER} #74126\n",
            ),
            (
                "#74126 use new_unpooled_stream for prefill_stream",
                "        if self.prefill_stream is None:\n"
                "            self.prefill_stream = torch.Stream(device=self.logical_topk_indices.device)\n",
                "        if self.prefill_stream is None:\n"
                "            self.prefill_stream = new_unpooled_stream(self.logical_topk_indices.device)\n",
            ),
            (
                "#74126 use new_unpooled_stream for side_stream",
                "                side_stream=torch.Stream(device=self.logical_topk_indices.device),\n",
                "                side_stream=new_unpooled_stream(self.logical_topk_indices.device),\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 3. PR #74588: reject NaN draft logits in speculative rejection sampling
    # ------------------------------------------------------------------
    FilePatch(
        pr="#74588",
        target="v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        pristine_sha256="5059fa1d31b875a4b225a33a96c1357981b9882063ebd1da757ef5107deb3717",
        edits=(
            (
                "#74588 propagate NaN in _compute_max_and_sumexp",
                "@triton.jit\n"
                "def _compute_max_and_sumexp(logits):\n"
                "    max = tl.max(logits, axis=0)\n"
                "    sumexp = tl.where(\n"
                '        max > float("-inf"),\n'
                "        tl.sum(tl.exp(logits - max)),\n"
                "        0.0,\n"
                "    )\n"
                "    return max, sumexp\n",
                "@triton.jit\n"
                "def _compute_max_and_sumexp(logits):\n"
                "    max = tl.max(logits, axis=0)\n"
                f"    {MARKER} #74588 propagate NaN so global LSE flags invalid distributions\n"
                "    has_nan = tl.sum((logits != logits).to(tl.int32), axis=0) > 0\n"
                "    sumexp = tl.where(\n"
                "        has_nan,\n"
                '        float("nan"),\n'
                "        tl.where(\n"
                '            max > float("-inf"),\n'
                "            tl.sum(tl.exp(logits - max)),\n"
                "            0.0,\n"
                "        ),\n"
                "    )\n"
                "    return max, sumexp\n",
            ),
            (
                "#74588 reject NaN log_ratio in _compute_cumulative_log_p_kernel",
                "            log_p = tl.minimum(log_p + (target_logprob - draft_logprob), 0.0)\n"
                "        tl.store(cumulative_log_p_ptr + logit_idx, log_p)\n",
                "            log_ratio = log_p + (target_logprob - draft_logprob)\n"
                "            # IEEE minNum maps tl.minimum(NaN, 0.0) to 0.0; reject NaN steps.\n"
                "            log_p = tl.where(\n"
                "                log_ratio == log_ratio,\n"
                "                tl.minimum(log_ratio, 0.0),\n"
                '                float("-inf"),\n'
                "            )\n"
                "        tl.store(cumulative_log_p_ptr + logit_idx, log_p)\n",
            ),
            (
                "#74588 clamp NaN draft_log_probs in _compute_local_residual_mass_kernel",
                "    m_b = tl.exp(target_log_probs)\n"
                "    m_s = tl.exp(draft_log_probs)\n"
                "    partial = tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0)\n",
                "    m_b = tl.exp(target_log_probs)\n"
                "    m_s = tl.where(\n"
                "        draft_log_probs == draft_log_probs,\n"
                "        tl.exp(draft_log_probs),\n"
                "        0.0,\n"
                "    )\n"
                "    partial = tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0)\n",
            ),
            (
                "#74588 reject NaN residual_mass/prefix_joint_ratio in _rejection_kernel",
                "                    denom = residual_mass + 1.0 - prefix_joint_ratio\n"
                "                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)\n",
                "                    denom = residual_mass + 1.0 - prefix_joint_ratio\n"
                "                    is_nan = (residual_mass != residual_mass) | (\n"
                "                        prefix_joint_ratio != prefix_joint_ratio\n"
                "                    )\n"
                "                    h = tl.where(\n"
                "                        is_nan,\n"
                "                        0.0,\n"
                "                        tl.where(denom > 0.0, residual_mass / denom, 1.0),\n"
                "                    )\n",
            ),
            (
                "#74588 fall back to target_logits when draft_lse is NaN in _resample_kernel",
                "    elif HAS_DRAFT_LOGITS:\n"
                "        # draft_logits is stored pre-temperature, so apply scale first.\n"
                "        draft_logits = (\n"
                "            tl.load(\n"
                "                draft_logits_ptr\n"
                "                + tl.maximum(\n"
                "                    draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0\n"
                "                )\n"
                "                * draft_logits_stride_0\n"
                "                + resample_idx * draft_logits_stride_1\n"
                "                + block,\n"
                "                mask=mask,\n"
                '                other=float("-inf"),\n'
                "            ).to(tl.float32)\n"
                "            / temp\n"
                "        )\n"
                "        target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx)\n"
                "        draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx)\n"
                "        target_log_probs = target_logits - target_lse\n"
                "        if USE_BLOCK_VERIFICATION:\n"
                "            # Block residual is:\n"
                "            #   max(p_tau * M_b(x) - M_s(x), 0) / Z.\n"
                "            # Scale the target logprobs by log(p_tau). p_0 = 1, so skip\n"
                "            # shifting when nothing was accepted (tau == 0).\n"
                "            log_p_tau = 0.0\n"
                "            if resample_idx > 0:\n"
                "                log_p_tau = tl.load(cumulative_log_p_ptr + resample_token_idx - 1).to(\n"
                "                    tl.float32\n"
                "                )\n"
                "            target_log_probs += log_p_tau\n"
                "        draft_log_probs = draft_logits - draft_lse\n"
                "        # Compute the residual:\n"
                "        #   r(x) = max(p(x) - q(x), 0)\n"
                "        # Gumbel sampling needs logits, so we compute it in log space:\n"
                "        #   log(r(x)) = log(max(exp(log_p(x)) - exp(log_q(x)), 0))\n"
                "        # The more numerically stable form is:\n"
                "        #   log(max(exp(a) - exp(b), 0)) = a + log(max(1 - exp(b - a), 0))\n"
                "        ratio = tl.exp(draft_log_probs - target_log_probs)\n"
                "        residual_logits = tl.where(\n"
                "            ratio < 1.0,\n"
                "            target_log_probs + tldevice.log1p(-ratio),\n"
                '            float("-inf"),\n'
                "        ).to(tl.float32)\n",
                "    elif HAS_DRAFT_LOGITS:\n"
                "        draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx)\n"
                "        if draft_lse != draft_lse:\n"
                "            # Distribution-level fallback when draft logits are NaN/invalid.\n"
                "            residual_logits = target_logits\n"
                "        else:\n"
                "            # draft_logits is stored pre-temperature, so apply scale first.\n"
                "            draft_logits = (\n"
                "                tl.load(\n"
                "                    draft_logits_ptr\n"
                "                    + tl.maximum(\n"
                "                        draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0\n"
                "                    )\n"
                "                    * draft_logits_stride_0\n"
                "                    + resample_idx * draft_logits_stride_1\n"
                "                    + block,\n"
                "                    mask=mask,\n"
                '                    other=float("-inf"),\n'
                "                ).to(tl.float32)\n"
                "                / temp\n"
                "            )\n"
                "            target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx)\n"
                "            target_log_probs = target_logits - target_lse\n"
                "            if USE_BLOCK_VERIFICATION:\n"
                "                # Block residual is:\n"
                "                #   max(p_tau * M_b(x) - M_s(x), 0) / Z.\n"
                "                # Scale the target logprobs by log(p_tau). p_0 = 1, so skip\n"
                "                # shifting when nothing was accepted (tau == 0).\n"
                "                log_p_tau = 0.0\n"
                "                if resample_idx > 0:\n"
                "                    log_p_tau = tl.load(\n"
                "                        cumulative_log_p_ptr + resample_token_idx - 1\n"
                "                    ).to(tl.float32)\n"
                "                target_log_probs += log_p_tau\n"
                "            draft_log_probs = draft_logits - draft_lse\n"
                "            # Compute the residual:\n"
                "            #   r(x) = max(p(x) - q(x), 0)\n"
                "            # Gumbel sampling needs logits, so we compute it in log space:\n"
                "            #   log(r(x)) = log(max(exp(log_p(x)) - exp(log_q(x)), 0))\n"
                "            # The more numerically stable form is:\n"
                "            #   log(max(exp(a) - exp(b), 0)) = a + log(max(1 - exp(b - a), 0))\n"
                "            ratio = tl.exp(draft_log_probs - target_log_probs)\n"
                "            residual_logits = tl.where(\n"
                "                ratio < 1.0,\n"
                "                target_log_probs + tldevice.log1p(-ratio),\n"
                '                float("-inf"),\n'
                "            ).to(tl.float32)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 4. PR #77451: missing <|Assistant|> header on leading system turn
    # ------------------------------------------------------------------
    FilePatch(
        pr="#77451",
        target="tokenizers/deepseek_v41_encoding.py",
        pristine_sha256="5f4aaa378ccdc4393c6cdfe16da20030707227aa030337b01ca17c2cc916137f",
        edits=(
            (
                "#77451 emit Assistant header on trailing or pre-assistant leading system turn",
                "    elif (\n"
                '        messages[index].get("role") in ["user", "developer"]\n'
                '        or (messages[index].get("role") == "system" and index > 0)\n'
                "        # A final assistant message left open by wo_eos is not followed by a turn.\n"
                '        or (is_last and role == "assistant" and not wo_eos)\n'
                "    ):\n"
                "        # Normal generation: append Assistant + thinking token\n"
                "        # (mid-conversation system messages also trigger the assistant header)\n",
                f"    elif (  {MARKER} #77451\n"
                '        role in ["user", "developer"]\n'
                "        or (\n"
                '            role == "system"\n'
                '            and (index > 0 or is_last or messages[index + 1].get("role") == "assistant")\n'
                "        )\n"
                "        # A final assistant message left open by wo_eos is not followed by a turn.\n"
                '        or (is_last and role == "assistant" and not wo_eos)\n'
                "    ):\n"
                "        # Normal generation: append Assistant + thinking token. A system message\n"
                "        # also opens a turn when it is mid-conversation, trailing, or precedes\n"
                "        # an assistant turn.\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 5. PR #70550: clear pending CUDA error after failed host (un)registration
    # ------------------------------------------------------------------
    FilePatch(
        pr="#70550",
        target="utils/host_memory.py",
        pristine_sha256="eca7a045968e784bfa79d4037c9a2f4650b1b0daefd63b8c2e04313c789551ab",
        edits=(
            (
                "#70550 add ctypes/functools/CudaRTLibrary imports to host_memory.py",
                "import math\n"
                "import mmap\n"
                "\n"
                "import torch\n"
                "\n"
                "from vllm.logger import init_logger\n",
                f"import ctypes  {MARKER} #70550\n"
                "import functools\n"
                "import math\n"
                "import mmap\n"
                "from typing import TYPE_CHECKING\n"
                "\n"
                "import torch\n"
                "\n"
                "from vllm.logger import init_logger\n"
                "\n"
                "if TYPE_CHECKING:\n"
                "    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary\n",
            ),
            (
                "#70550 add register_host_range/unregister_host_range/host_error_text helpers",
                "def pin_tensor(tensor: torch.Tensor) -> None:\n"
                '    """Register one CPU range, bypassing the caching host allocator\'s rounding."""\n'
                "    err = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), tensor.nbytes, 0)\n"
                "    if err.value != 0:\n"
                '        raise RuntimeError(f"cudaHostRegister failed: {err}")\n'
                "\n"
                "\n"
                "def unpin_tensor(tensor: torch.Tensor) -> None:\n"
                '    """Unregister exactly the range passed to pin_tensor."""\n'
                "    cudart = torch.cuda.cudart()\n"
                "    err = cudart.cudaHostUnregister(tensor.data_ptr())\n"
                "    if err.value != 0:\n"
                "        cudart.cudaGetLastError()\n"
                '        raise RuntimeError(f"cudaHostUnregister failed (code={err.value}).")\n',
                "@functools.cache\n"
                'def _cudart() -> "CudaRTLibrary":\n'
                "    # torch.cuda.cudart() has no cudaGetLastError to drain a failure with.\n"
                "    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary\n"
                "\n"
                "    return CudaRTLibrary()\n"
                "\n"
                "\n"
                "def register_host_range(ptr: int, nbytes: int) -> int:\n"
                '    """Register a host range; return the error code, clearing it on failure\n'
                '    so the next kernel launch check does not raise it."""\n'
                "    cudart = _cudart()\n"
                "    err = cudart.cudaHostRegister(ptr, nbytes, 0)\n"
                "    if err != 0:\n"
                "        cudart.cudaGetLastError()\n"
                "    return err\n"
                "\n"
                "\n"
                "def unregister_host_range(ptr: int) -> int:\n"
                '    """Unregister a range from register_host_range; return the error code."""\n'
                "    cudart = _cudart()\n"
                "    err = cudart.cudaHostUnregister(ptr)\n"
                "    if err != 0:\n"
                "        cudart.cudaGetLastError()\n"
                "    return err\n"
                "\n"
                "\n"
                "def host_error_text(err: int) -> str:\n"
                '    """Describe an error code returned by the (un)register helpers."""\n'
                '    return f"{_cudart().cudaGetErrorString(ctypes.c_int(err))} (code={err})"\n'
                "\n"
                "\n"
                "def pin_tensor(tensor: torch.Tensor) -> None:\n"
                '    """Register one CPU range, bypassing the caching host allocator\'s rounding."""\n'
                "    if (err := register_host_range(tensor.data_ptr(), tensor.nbytes)) != 0:\n"
                '        raise RuntimeError(f"cudaHostRegister failed: {host_error_text(err)}.")\n'
                "\n"
                "\n"
                "def unpin_tensor(tensor: torch.Tensor) -> None:\n"
                '    """Unregister exactly the range passed to pin_tensor."""\n'
                "    if (err := unregister_host_range(tensor.data_ptr())) != 0:\n"
                '        raise RuntimeError(f"cudaHostUnregister failed: {host_error_text(err)}.")\n',
            ),
        ),
    ),
    FilePatch(
        pr="#70550",
        target="models/deepseek_v41/common/engram.py",
        pristine_sha256="b2413386eb419a0ef1e7ca1858f615a93c22d2e5cdd9b14cf1c1651bc6c491f7",
        edits=(
            (
                "#70550 import host_memory registration helpers in engram.py",
                "from vllm.utils.cpu_resource_utils import get_available_memory\n"
                "from vllm.utils.platform_utils import is_uva_available\n",
                "from vllm.utils.cpu_resource_utils import get_available_memory\n"
                f"from vllm.utils.host_memory import (  {MARKER} #70550\n"
                "    host_error_text,\n"
                "    register_host_range,\n"
                "    unregister_host_range,\n"
                ")\n"
                "from vllm.utils.platform_utils import is_uva_available\n",
            ),
            (
                "#70550 drain CUDA error on failed DPSharedEngramStorage register",
                "                result = torch.cuda.cudart().cudaHostRegister(pointer, num_bytes, 0)\n"
                "                if result.value != 0:\n"
                '                    raise RuntimeError(f"cudaHostRegister failed: {result}")\n',
                "                if (err := register_host_range(pointer, num_bytes)) != 0:\n"
                "                    raise RuntimeError(\n"
                '                        f"cudaHostRegister failed: {host_error_text(err)}"\n'
                "                    )\n",
            ),
            (
                "#70550 drain CUDA error on failed DPSharedEngramStorage._unregister",
                "        result = torch.cuda.cudart().cudaHostUnregister(pointer)\n"
                "        if result.value != 0:\n"
                '            logger.warning("Engram cudaHostUnregister failed: %s", result)\n',
                "        if (err := unregister_host_range(pointer)) != 0:\n"
                '            logger.warning("Engram cudaHostUnregister failed: %s", host_error_text(err))\n',
            ),
            (
                "#70550 drain CUDA error on failed _allocate_huge_page_storage register",
                "    result = torch.cuda.cudart().cudaHostRegister(pointer, num_bytes, 0)\n"
                "    if result.value != 0:\n"
                "        logger.warning(\n"
                '            "Engram cudaHostRegister failed (%s); using pinned memory.", result\n'
                "        )\n",
                "    if (err := register_host_range(pointer, num_bytes)) != 0:\n"
                "        logger.warning(\n"
                '            "Engram cudaHostRegister failed: %s; using pinned memory.",\n'
                "            host_error_text(err),\n"
                "        )\n",
            ),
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
    probe = root / PATCHES[0].target
    if not probe.is_file():
        raise PatchError(f"{probe} not found: not a vLLM 0.35.0 installation")
    return root


def patched_source(patch: FilePatch, source: str) -> str:
    for label, old, new in patch.edits:
        count = source.count(old)
        if count != 1:
            raise PatchError(
                f"{patch.target} ({patch.pr}): anchor for '{label}' matched {count} times, expected 1"
            )
        source = source.replace(old, new, 1)
    ast.parse(source, filename=patch.target)
    if MARKER not in source:
        raise PatchError(f"{patch.target}: marker missing after patching")
    return source


def verify_patched(patch: FilePatch, source: str) -> None:
    if MARKER not in source:
        raise PatchError(f"{patch.target} ({patch.pr}): patch marker missing")
    for label, _old, new in patch.edits:
        count = source.count(new)
        if count != 1:
            raise PatchError(
                f"{patch.target} ({patch.pr}): patched block for '{label}' matched {count} times, expected 1"
            )
    ast.parse(source, filename=patch.target)


def apply(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    plan: list[tuple[FilePatch, Path, str | None]] = []

    # Validate every patch BEFORE mutating anything on disk.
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
        if digest != patch.pristine_sha256 and not force:
            raise PatchError(
                f"{target} ({patch.pr}) has sha256 {digest}, expected pristine {patch.pristine_sha256}; "
                "refusing to patch (pass --force to try exact anchors anyway)"
            )
        plan.append((patch, target, patched_source(patch, current)))

    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target} ({patch.pr}): already patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            shutil.copyfile(target, backup)
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target} ({patch.pr}): patched ({len(patch.edits)} edits)")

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
            and sha256_bytes(backup.read_bytes()) != patch.pristine_sha256
        ):
            raise PatchError(
                f"{backup} ({patch.pr}) sha256 does not match pristine {patch.pristine_sha256}"
            )
        notes.append(f"{patch.target} ({patch.pr}): ok")
    return notes


def revert(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    for patch in PATCHES:
        target = root / patch.target
        source = target.read_text(encoding="utf-8")
        if MARKER not in source:
            notes.append(f"{patch.target} ({patch.pr}): not patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            raise PatchError(f"{backup} missing; cannot revert {target}")
        if not force and sha256_bytes(backup.read_bytes()) != patch.pristine_sha256:
            raise PatchError(f"{backup} is not pristine; refusing to restore")
        shutil.copyfile(backup, target)
        backup.unlink()
        notes.append(f"{patch.target} ({patch.pr}): restored")
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of installed vllm package directory")
    parser.add_argument("--force", action="store_true", help="skip pristine sha256 verification")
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
        print(f"patch_vllm_sm80_fixes: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_vllm_sm80_fixes: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
