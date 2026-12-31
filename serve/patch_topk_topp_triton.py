#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher backporting vLLM 0.36.0 PR #66792 (hierarchical-histogram exact Triton top-k/top-p).

Applies cleanly ON TOP OF ``vllm-dsv41-fitq2:0.35.0-sm80-dev`` and composes in
any order with ``patch_draft_temp_scale.py`` (disjoint anchors + exact
reverse-edit revert).

What this updates:
  1. ``v1/sample/ops/topk_topp_triton.py``:
     Replaces v0.35.0's Qrita pivot-search Triton kernel with v0.36.0's exact
     2-launch hierarchical group-maxima + persistent cooperative histogram
     Triton kernel (verified against exact upstream SHA-256 ``d9d71e34e6539e75...``).
  2. ``v1/sample/ops/topk_topp_sampler.py``:
     Wires ``register_top_k_top_p_warmups()``, ``maybe_reserve_topk_topp_workspace()``,
     and ``topk_topp_triton.is_supported()`` / ``apply_top_k_top_p_triton()``
     (retaining optional ignored ``has_topp_only_rows: bool = True`` for backward
     compatibility with CPU/external callers).
  3. ``v1/worker/gpu/sample/{states.py,sampler.py}``,
     ``v1/watermarking/gpu_sampler.py``,
     ``model_executor/models/diffusion_gemma.py``:
     Removes obsolete ``has_topp_only_rows`` per-step scan and plumbing from GPU
     sampling paths.
  4. ``v1/worker/gpu/model_runner.py``:
     Reserves Triton top-k/top-p workspace during memory profiling for
     speculative verification (``1 + K`` rows/req) and registers warmups on CUDA.

Usage:
  python3 patch_topk_topp_triton.py --apply
  python3 patch_topk_topp_triton.py --check
  python3 patch_topk_topp_triton.py --revert
  python3 patch_topk_topp_triton.py --apply --vllm-root /path/to/site-packages/vllm
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import os
import shutil
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

MARKER = "# dsv41-topk-topp-triton:"
TRITON_TARGET = "v1/sample/ops/topk_topp_triton.py"
TRITON_BACKUP_SUFFIX = ".orig-topk-topp-triton"
TRITON_V035_SHA256 = "0a0976c21b48626f6fb53a1de9b425c9f7a89c21de3c30af7aa42edf2724db98"
TRITON_V036_SHA256 = "d9d71e34e6539e75ad59027cc0eb5421a5258b0674b40ed8fb68b289821fe8ea"

# Exact vLLM v0.36.0 vllm/v1/sample/ops/topk_topp_triton.py (zlib + base64).
_TOPK_TOPP_TRITON_V036_ZLIB_B64 = (
    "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"
    "mimAsF/+H+yUjdQ="
)


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    edits: tuple[tuple[str, str, str], ...]


PATCHES: tuple[FilePatch, ...] = (
    # ------------------------------------------------------------------
    # 1. v1/sample/ops/topk_topp_sampler.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/sample/ops/topk_topp_sampler.py",
        edits=(
            (
                "import TYPE_CHECKING in topk_topp_sampler.py",
                "# SPDX-License-Identifier: Apache-2.0\n"
                "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
                "\n"
                "\n"
                "import torch\n",
                "# SPDX-License-Identifier: Apache-2.0\n"
                "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
                "\n"
                f"from typing import TYPE_CHECKING  {MARKER} #66792\n"
                "\n"
                "import torch\n",
            ),
            (
                "update topk_topp_triton import and add VllmConfig TYPE_CHECKING",
                "if HAS_TRITON:\n"
                "    from vllm.v1.sample.ops.topk_topp_triton import (\n"
                "        _topk_topp,\n"
                "        _topp_split_mask,\n"
                "        _topp_split_stats,\n"
                "        _topp_split_step,\n"
                "        apply_top_k_top_p_triton,\n"
                "    )\n",
                "if HAS_TRITON:\n"
                f"    from vllm.v1.sample.ops import topk_topp_triton  {MARKER} #66792\n"
                "\n"
                "if TYPE_CHECKING:\n"
                "    from vllm.config import VllmConfig\n",
            ),
            (
                "update register_top_k_top_p_warmups and add maybe_reserve_topk_topp_workspace",
                "def register_top_k_top_p_warmups() -> None:\n"
                '    """Register every native accelerator sampling kernel used at runtime."""\n'
                "    if HAS_TRITON:\n"
                "        _topk_topp.register_warmup()\n"
                "        if current_platform.is_cuda_alike():\n"
                "            _topp_split_stats.register_warmup()\n"
                "            _topp_split_step.register_warmup()\n"
                "            _topp_split_mask.register_warmup()\n",
                "def register_top_k_top_p_warmups() -> None:\n"
                '    """Register every native accelerator sampling kernel used at runtime."""\n'
                "    if HAS_TRITON:\n"
                f"        topk_topp_triton.register_warmups()  {MARKER} #66792\n"
                "\n"
                "\n"
                "def maybe_reserve_topk_topp_workspace(\n"
                '    vllm_config: "VllmConfig", device: torch.device, vocab_size: int\n'
                ") -> None:\n"
                '    """Spec-decode verification filters 1 + K rows per request, more than the dummy\n'
                "    sampler run does, so allocate the Triton filter's workspace for them while\n"
                '    memory profiling counts it."""\n'
                "    if not HAS_TRITON:\n"
                "        return\n"
                "    if not topk_topp_triton.is_supported(vocab_size):\n"
                "        return\n"
                "    spec = vllm_config.speculative_config\n"
                "    if spec is None:\n"
                "        return\n"
                "    scheduler = vllm_config.scheduler_config\n"
                "    rows_per_req = 1 + spec.num_speculative_tokens\n"
                "    rows = min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * rows_per_req)\n"
                "    topk_topp_triton.reserve_workspace(device, rows, vocab_size)\n",
            ),
            (
                "dispatch apply_top_k_top_p through topk_topp_triton.is_supported",
                "    if HAS_TRITON:\n"
                "        return apply_top_k_top_p_triton(\n"
                "            logits, k, p, has_topp_only_rows=has_topp_only_rows\n"
                "        )\n",
                f"    if HAS_TRITON and topk_topp_triton.is_supported(logits.shape[-1]):  {MARKER} #66792\n"
                "        return topk_topp_triton.apply_top_k_top_p_triton(logits, k, p)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 2. v1/worker/gpu/sample/states.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/sample/states.py",
        edits=(
            (
                "simplify SamplingStates.get_top_k_top_p and apply_top_k_top_p",
                "    def get_top_k_top_p(\n"
                "        self,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "        vocab_size: int,\n"
                "    ) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:\n"
                '        """Returns (top_k, top_p, has_topp_only_rows)."""\n'
                "        top_k_np = self.top_k.np[idx_mapping_np]\n"
                "        top_p_np = self.top_p.np[idx_mapping_np]\n"
                "        do_top_k = np.any(top_k_np != self.vocab_size)\n"
                "        do_top_p = np.any(top_p_np != 1.0)\n"
                "        top_k = self.top_k.gpu[expanded_idx_mapping] if do_top_k else None\n"
                "        top_p = self.top_p.gpu[expanded_idx_mapping] if do_top_p else None\n"
                "        has_topp_only_rows = bool(\n"
                "            do_top_p and np.any((top_k_np >= vocab_size) & (top_p_np < 1.0))\n"
                "        )\n"
                "        return top_k, top_p, has_topp_only_rows\n"
                "\n"
                "    def apply_top_k_top_p(\n"
                "        self,\n"
                "        logits: torch.Tensor,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "    ) -> torch.Tensor:\n"
                "        top_k, top_p, has_topp_only_rows = self.get_top_k_top_p(\n"
                "            expanded_idx_mapping, idx_mapping_np, logits.shape[-1]\n"
                "        )\n"
                "        if top_k is None and top_p is None:\n"
                "            return logits\n"
                "        return apply_top_k_top_p(\n"
                "            logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows\n"
                "        )\n",
                f"    def get_top_k_top_p(  {MARKER} #66792\n"
                "        self,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:\n"
                "        top_k_np = self.top_k.np[idx_mapping_np]\n"
                "        top_p_np = self.top_p.np[idx_mapping_np]\n"
                "        do_top_k = np.any(top_k_np != self.vocab_size)\n"
                "        do_top_p = np.any(top_p_np != 1.0)\n"
                "        top_k = self.top_k.gpu[expanded_idx_mapping] if do_top_k else None\n"
                "        top_p = self.top_p.gpu[expanded_idx_mapping] if do_top_p else None\n"
                "        return top_k, top_p\n"
                "\n"
                "    def apply_top_k_top_p(\n"
                "        self,\n"
                "        logits: torch.Tensor,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "    ) -> torch.Tensor:\n"
                "        top_k, top_p = self.get_top_k_top_p(expanded_idx_mapping, idx_mapping_np)\n"
                "        if top_k is None and top_p is None:\n"
                "            return logits\n"
                "        return apply_top_k_top_p(logits, top_k, top_p)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 3. v1/worker/gpu/sample/sampler.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/sample/sampler.py",
        edits=(
            (
                "drop has_topp_only_rows from Sampler.sample and _sample_random",
                "        top_k, top_p, has_topp_only_rows = self.sampling_states.get_top_k_top_p(\n"
                "            expanded_idx_mapping, idx_mapping_np, logits.shape[-1]\n"
                "        )\n"
                "        # Don't use a fused sampler if no requests use top_k/top_p, if there are\n"
                "        # any greedy requests or per-request seeds, or if post-processed\n"
                "        # logprobs need to be returned for any requests.\n"
                "        fused_sampler_eligible = not (\n"
                "            (top_k is None and top_p is None)\n"
                "            or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)\n"
                "            or self.sampling_states.any_greedy(idx_mapping_np)\n"
                "            or self.sampling_states.any_explicit_seed(idx_mapping_np)\n"
                "        )\n"
                "        use_fused_sampler = (\n"
                "            self.use_flashinfer or self.use_xpu_sampler\n"
                "        ) and fused_sampler_eligible\n"
                "\n"
                "        return self._sample_random(\n"
                "            processed_logits,\n"
                "            expanded_idx_mapping,\n"
                "            idx_mapping_np,\n"
                "            pos,\n"
                "            top_k,\n"
                "            top_p,\n"
                "            has_topp_only_rows,\n"
                "            use_fused_sampler,\n"
                "        )\n"
                "\n"
                "    def _sample_random(\n"
                "        self,\n"
                "        processed_logits: torch.Tensor,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "        pos: torch.Tensor,\n"
                "        top_k: torch.Tensor | None,\n"
                "        top_p: torch.Tensor | None,\n"
                "        has_topp_only_rows: bool,\n"
                "        use_fused_sampler: bool,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                "        if use_fused_sampler:\n"
                "            if self.use_flashinfer:\n"
                "                sampled = flashinfer_sample(processed_logits, top_k, top_p).to(\n"
                "                    torch.int64\n"
                "                )\n"
                "            else:  # Use XPU sampler\n"
                "                sampled, _ = xpu_sample(processed_logits, top_k, top_p)\n"
                "        else:\n"
                "            processed_logits = apply_top_k_top_p(\n"
                "                processed_logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows\n"
                "            )\n",
                f"        top_k, top_p = self.sampling_states.get_top_k_top_p(  {MARKER} #66792\n"
                "            expanded_idx_mapping, idx_mapping_np\n"
                "        )\n"
                "        # Don't use a fused sampler if no requests use top_k/top_p, if there are\n"
                "        # any greedy requests or per-request seeds, or if post-processed\n"
                "        # logprobs need to be returned for any requests.\n"
                "        fused_sampler_eligible = not (\n"
                "            (top_k is None and top_p is None)\n"
                "            or (return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES)\n"
                "            or self.sampling_states.any_greedy(idx_mapping_np)\n"
                "            or self.sampling_states.any_explicit_seed(idx_mapping_np)\n"
                "        )\n"
                "        use_fused_sampler = (\n"
                "            self.use_flashinfer or self.use_xpu_sampler\n"
                "        ) and fused_sampler_eligible\n"
                "\n"
                "        return self._sample_random(\n"
                "            processed_logits,\n"
                "            expanded_idx_mapping,\n"
                "            idx_mapping_np,\n"
                "            pos,\n"
                "            top_k,\n"
                "            top_p,\n"
                "            use_fused_sampler,\n"
                "        )\n"
                "\n"
                "    def _sample_random(\n"
                "        self,\n"
                "        processed_logits: torch.Tensor,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "        pos: torch.Tensor,\n"
                "        top_k: torch.Tensor | None,\n"
                "        top_p: torch.Tensor | None,\n"
                "        use_fused_sampler: bool,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                "        if use_fused_sampler:\n"
                "            if self.use_flashinfer:\n"
                "                sampled = flashinfer_sample(processed_logits, top_k, top_p).to(\n"
                "                    torch.int64\n"
                "                )\n"
                "            else:  # Use XPU sampler\n"
                "                sampled, _ = xpu_sample(processed_logits, top_k, top_p)\n"
                "        else:\n"
                "            processed_logits = apply_top_k_top_p(processed_logits, top_k, top_p)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 4. v1/watermarking/gpu_sampler.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/watermarking/gpu_sampler.py",
        edits=(
            (
                "drop has_topp_only_rows from GPUWatermarkSampler._sample_random",
                "    def _sample_random(\n"
                "        self,\n"
                "        processed_logits: torch.Tensor,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "        pos: torch.Tensor,\n"
                "        top_k: torch.Tensor | None,\n"
                "        top_p: torch.Tensor | None,\n"
                "        has_topp_only_rows: bool,\n"
                "        use_fused_sampler: bool,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                "        enabled = self.watermarking.np[idx_mapping_np] & (\n"
                "            self.sampling_states.temperature.np[idx_mapping_np] != 0\n"
                "        )\n"
                "        if not np.any(enabled):\n"
                "            return super()._sample_random(\n"
                "                processed_logits,\n"
                "                expanded_idx_mapping,\n"
                "                idx_mapping_np,\n"
                "                pos,\n"
                "                top_k,\n"
                "                top_p,\n"
                "                has_topp_only_rows,\n"
                "                use_fused_sampler,\n"
                "            )\n"
                "\n"
                "        processed_logits = apply_top_k_top_p(\n"
                "            processed_logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows\n"
                "        )\n",
                f"    def _sample_random(  {MARKER} #66792\n"
                "        self,\n"
                "        processed_logits: torch.Tensor,\n"
                "        expanded_idx_mapping: torch.Tensor,\n"
                "        idx_mapping_np: np.ndarray,\n"
                "        pos: torch.Tensor,\n"
                "        top_k: torch.Tensor | None,\n"
                "        top_p: torch.Tensor | None,\n"
                "        use_fused_sampler: bool,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                "        enabled = self.watermarking.np[idx_mapping_np] & (\n"
                "            self.sampling_states.temperature.np[idx_mapping_np] != 0\n"
                "        )\n"
                "        if not np.any(enabled):\n"
                "            return super()._sample_random(\n"
                "                processed_logits,\n"
                "                expanded_idx_mapping,\n"
                "                idx_mapping_np,\n"
                "                pos,\n"
                "                top_k,\n"
                "                top_p,\n"
                "                use_fused_sampler,\n"
                "            )\n"
                "\n"
                "        processed_logits = apply_top_k_top_p(processed_logits, top_k, top_p)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 5. model_executor/models/diffusion_gemma.py
    # ------------------------------------------------------------------
    FilePatch(
        target="model_executor/models/diffusion_gemma.py",
        edits=(
            (
                "drop has_topp_only_rows in diffusion_gemma.py",
                "                top_k, top_p, has_topp_only_rows = self.sampling_states.get_top_k_top_p(\n"
                "                    tile_slots.repeat_interleave(W, output_size=n * W),\n"
                "                    decode_slots_np[sel_np],\n"
                "                    tile_logits.shape[-1],\n"
                "                )\n"
                "                if top_k is not None or top_p is not None:\n"
                "                    tile_logits = apply_top_k_top_p(\n"
                "                        tile_logits.float(),\n"
                "                        top_k,\n"
                "                        top_p,\n"
                "                        has_topp_only_rows=has_topp_only_rows,\n"
                "                    )\n",
                f"                top_k, top_p = self.sampling_states.get_top_k_top_p(  {MARKER} #66792\n"
                "                    tile_slots.repeat_interleave(W, output_size=n * W),\n"
                "                    decode_slots_np[sel_np],\n"
                "                )\n"
                "                if top_k is not None or top_p is not None:\n"
                "                    tile_logits = apply_top_k_top_p(\n"
                "                        tile_logits.float(), top_k, top_p\n"
                "                    )\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 6. v1/worker/gpu/model_runner.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/model_runner.py",
        edits=(
            (
                "import maybe_reserve_topk_topp_workspace in model_runner.py",
                "from vllm.v1.outputs import (\n"
                "    DraftTokenIds,\n"
                "    ECConnectorOutput,\n"
                "    ModelRunnerOutput,\n"
                ")\n"
                "from vllm.v1.watermarking import create_watermarker\n",
                "from vllm.v1.outputs import (\n"
                "    DraftTokenIds,\n"
                "    ECConnectorOutput,\n"
                "    ModelRunnerOutput,\n"
                ")\n"
                f"from vllm.v1.sample.ops.topk_topp_sampler import (  {MARKER} #66792\n"
                "    maybe_reserve_topk_topp_workspace,\n"
                ")\n"
                "from vllm.v1.watermarking import create_watermarker\n",
            ),
            (
                "register topk_topp warmups on CUDA and ROCm",
                "            # Speculative verification uses native top-k/top-p masking even\n"
                "            # when target-only sampling can use FlashInfer's fused sampler.\n"
                "            # CPU has no fused sampler, so it always masks with the kernel.\n"
                "            if (\n"
                "                current_platform.is_rocm()\n"
                "                or current_platform.is_cpu()\n"
                "                or (current_platform.is_cuda() and self.speculative_config is not None)\n"
                "            ):\n",
                "            # Speculative verification and seeded sampling use native top-k/top-p\n"
                "            # masking even when target-only sampling uses FlashInfer's fused sampler.\n"
                f"            if current_platform.is_rocm() or current_platform.is_cuda():  {MARKER} #66792\n",
            ),
            (
                "reserve Triton topk/topp workspace during dummy sampler profiling",
                "        num_reqs = hidden_states.shape[0]\n"
                "        logits = self.model.compute_logits(hidden_states)\n"
                "        dummy_input_batch = InputBatch.make_dummy(\n",
                "        num_reqs = hidden_states.shape[0]\n"
                "        logits = self.model.compute_logits(hidden_states)\n"
                f"        maybe_reserve_topk_topp_workspace(  {MARKER} #66792\n"
                "            self.vllm_config, logits.device, logits.shape[-1]\n"
                "        )\n"
                "        dummy_input_batch = InputBatch.make_dummy(\n",
            ),
        ),
    ),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unpack_v036_topk_topp_triton() -> bytes:
    data = zlib.decompress(base64.b64decode(_TOPK_TOPP_TRITON_V036_ZLIB_B64))
    digest = sha256_bytes(data)
    if digest != TRITON_V036_SHA256:
        raise PatchError(
            f"embedded topk_topp_triton.py sha256 mismatch: {digest} != {TRITON_V036_SHA256}"
        )
    return data


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations))).resolve()
    probe = root / TRITON_TARGET
    if not probe.is_file():
        raise PatchError(f"{probe} not found: not a vLLM 0.35.0 installation")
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


def reverted_source(patch: FilePatch, source: str) -> str:
    for label, old, new in reversed(patch.edits):
        count = source.count(new)
        if count != 1:
            raise PatchError(
                f"{patch.target}: patched block for '{label}' matched {count} times, expected 1"
            )
        source = source.replace(new, old, 1)
    ast.parse(source, filename=patch.target)
    if MARKER in source:
        raise PatchError(f"{patch.target}: marker still present after reverting")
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
    triton_path = root / TRITON_TARGET
    if not triton_path.is_file():
        raise PatchError(f"target file missing: {triton_path}")
    new_triton = unpack_v036_topk_topp_triton()
    ast.parse(new_triton.decode("utf-8"), filename=TRITON_TARGET)

    cur_triton_sha = sha256_bytes(triton_path.read_bytes())
    install_triton = cur_triton_sha != TRITON_V036_SHA256
    if install_triton and cur_triton_sha != TRITON_V035_SHA256 and not force:
        raise PatchError(
            f"{triton_path} has sha256 {cur_triton_sha}, expected v0.35.0 "
            f"{TRITON_V035_SHA256} (pass --force to replace anyway)"
        )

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
        plan.append((patch, target, patched_source(patch, current)))

    if install_triton:
        backup = triton_path.with_name(triton_path.name + TRITON_BACKUP_SUFFIX)
        if not backup.is_file():
            shutil.copyfile(triton_path, backup)
        tmp = triton_path.with_name(triton_path.name + f".tmp.{os.getpid()}")
        tmp.write_bytes(new_triton)
        os.replace(tmp, triton_path)
        notes.append(f"{TRITON_TARGET}: installed v0.36.0 PR #66792 ({len(new_triton)} bytes)")
    else:
        notes.append(f"{TRITON_TARGET}: already v0.36.0 PR #66792")

    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target}: already patched")
            continue
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: patched ({len(patch.edits)} edits)")

    return notes


def check(root: Path) -> list[str]:
    notes: list[str] = []
    triton_path = root / TRITON_TARGET
    if not triton_path.is_file():
        raise PatchError(f"target file missing: {triton_path}")
    cur_sha = sha256_bytes(triton_path.read_bytes())
    if cur_sha != TRITON_V036_SHA256:
        raise PatchError(
            f"{triton_path} sha256 {cur_sha} != expected v0.36.0 {TRITON_V036_SHA256}"
        )
    ast.parse(triton_path.read_text(encoding="utf-8"), filename=TRITON_TARGET)
    notes.append(f"{TRITON_TARGET}: ok (v0.36.0 PR #66792)")

    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        source = target.read_text(encoding="utf-8")
        verify_patched(patch, source)
        notes.append(f"{patch.target}: ok")
    return notes


def revert(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    triton_path = root / TRITON_TARGET
    backup = triton_path.with_name(triton_path.name + TRITON_BACKUP_SUFFIX)

    plan: list[tuple[FilePatch, Path, str | None]] = []
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        current = target.read_text(encoding="utf-8")
        if MARKER not in current:
            plan.append((patch, target, None))
            continue
        plan.append((patch, target, reverted_source(patch, current)))

    cur_triton_sha = sha256_bytes(triton_path.read_bytes())
    if cur_triton_sha == TRITON_V036_SHA256:
        if not backup.is_file():
            raise PatchError(f"{backup} missing; cannot revert {triton_path}")
        if not force and sha256_bytes(backup.read_bytes()) != TRITON_V035_SHA256:
            raise PatchError(f"{backup} does not match pristine v0.35.0 sha256")
        shutil.copyfile(backup, triton_path)
        backup.unlink()
        notes.append(f"{TRITON_TARGET}: restored")
    else:
        notes.append(f"{TRITON_TARGET}: not patched")

    for patch, target, restored in plan:
        if restored is None:
            notes.append(f"{patch.target}: not patched")
            continue
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(restored, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: reverted")

    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of installed vllm package directory")
    parser.add_argument(
        "--force", action="store_true", help="skip v0.35.0 topk_topp_triton.py sha256 check"
    )
    args = parser.parse_args(argv)

    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            notes = apply(root, force=args.force)
        elif args.check:
            notes = check(root)
        else:
            notes = revert(root, force=args.force)
    except PatchError as exc:
        print(f"patch_topk_topp_triton: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_topk_topp_triton: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
