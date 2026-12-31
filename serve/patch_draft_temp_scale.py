#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher backporting vLLM 0.36.0 PR #72219 (draft_temperature_scale).

Applies cleanly ON TOP OF ``vllm-dsv41-fitq2:0.35.0-sm80-dev`` (preserving the
PR #74588 NaN draft-logit guard in ``rejection_sampler_utils.py``) and composes
in any order with ``patch_topk_topp_triton.py`` (disjoint anchors + exact
reverse-edit revert).

What this adds:
  1. ``config/speculative.py``:
     - Adds ``draft_temperature_scale: float | None = Field(default=None, ge=0, allow_inf_nan=False)``
       to ``SpeculativeConfig``, registers it in ``_METHOD_SPECIFIC_OPTIONS`` and
       ``compute_hash()`` ignored factors, and validates ``0`` (greedy override)
       vs positive scale (requires ``draft_sample_method='probabilistic'``).
     - Also supports env fallback ``VLLM_DSV41_DRAFT_TEMP_SCALE`` (default ``1.0``)
       when ``draft_temperature_scale`` is not set in ``--speculative-config``.
  2. ``v1/worker/gpu/spec_decode/{speculator_config.py,dspark/config.py,eagle/config.py}``:
     - Enables ``draft_temperature_scale`` on ``DraftModelSpeculatorConfig``,
       ``DSparkSpeculatorConfig``, and ``EagleSpeculatorConfig``.
  3. ``v1/worker/gpu/sample/{states.py,sampler.py}``:
     - Computes per-request ``draft_temperature = max(T_target * scale, _MAX_TEMP)``
       (or ``0.0`` when ``T_target == 0`` or ``scale == 0``), aliasing ``temperature``
       zero-cost when ``scale == 1.0``.
  4. ``v1/worker/gpu/model_runner.py``:
     - Passes ``sampling_states.draft_temperature.gpu`` to ``speculator.propose()``
       (both live and dummy runs).
  5. ``v1/worker/gpu/spec_decode/{rejection_sampler.py,rejection_sampler_utils.py}``:
     - Threads ``draft_temperature`` into ``rejection_sample()`` and all five Triton
       verification/resampling kernels so ``draft_logits / draft_temp`` matches the
       drafter's exact sampling distribution (100% lossless / 0% KL bias under
       ``probabilistic + block`` and standard rejection sampling), while preserving
       every PR #74588 NaN guard.

Usage:
  python3 patch_draft_temp_scale.py --apply
  python3 patch_draft_temp_scale.py --check
  python3 patch_draft_temp_scale.py --revert
  python3 patch_draft_temp_scale.py --apply --vllm-root /path/to/site-packages/vllm
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

MARKER = "# dsv41-draft-temp-scale:"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    edits: tuple[tuple[str, str, str], ...]


PATCHES: tuple[FilePatch, ...] = (
    # ------------------------------------------------------------------
    # 1. config/speculative.py
    # ------------------------------------------------------------------
    FilePatch(
        target="config/speculative.py",
        edits=(
            (
                "import math in config/speculative.py",
                "import copy\n"
                "import functools\n"
                "import os\n",
                "import copy\n"
                "import functools\n"
                f"import math  {MARKER} #72219\n"
                "import os\n",
            ),
            (
                "register draft_temperature_scale in _METHOD_SPECIFIC_OPTIONS",
                "_METHOD_SPECIFIC_OPTIONS = (\n"
                '    "dspark_draft_topk",\n',
                "_METHOD_SPECIFIC_OPTIONS = (\n"
                f'    "draft_temperature_scale",  {MARKER} #72219\n'
                '    "dspark_draft_topk",\n',
            ),
            (
                "add draft_temperature_scale field to SpeculativeConfig",
                "    during rejection sampling. This comes at the cost of additional GPU memory\n"
                '    usage."""\n'
                "\n"
                "    dspark_draft_topk: int | None = Field(default=None, ge=1)\n",
                "    during rejection sampling. This comes at the cost of additional GPU memory\n"
                '    usage."""\n'
                "\n"
                f"    draft_temperature_scale: float | None = Field(  {MARKER} #72219\n"
                "        default=None, ge=0, allow_inf_nan=False\n"
                "    )\n"
                '    """Scale each request\'s target temperature for draft proposals:\n'
                "    `T_draft = draft_temperature_scale * T_target`. Unset preserves existing\n"
                "    behavior: greedy drafts use argmax and probabilistic drafts inherit the\n"
                "    target temperature. Positive scales require draft_sample_method='probabilistic';\n"
                "    zero selects greedy drafting without caching draft logits. Positive resolved\n"
                "    draft temperatures have a minimum of 0.01, matching regular temperatures.\n"
                "    Only valid for model-based speculators. Target sampling parameters are\n"
                '    unchanged."""\n'
                "\n"
                "    dspark_draft_topk: int | None = Field(default=None, ge=1)\n",
            ),
            (
                "add draft_temperature_scale to SpeculativeConfig.compute_hash ignored_factors",
                '            "enable_adaptive_verification",\n'
                '            "draft_sample_method",\n'
                '            "dspark_draft_topk",\n',
                '            "enable_adaptive_verification",\n'
                '            "draft_sample_method",\n'
                f'            "draft_temperature_scale",  {MARKER} #72219\n'
                '            "dspark_draft_topk",\n',
            ),
            (
                "env fallback and validation in SpeculativeConfig.__post_init__",
                "    def __post_init__(self):\n"
                '        # Note: "method" is a new parameter that helps to extend the\n',
                "    def __post_init__(self):\n"
                f"        if self.draft_temperature_scale is None:  {MARKER} #72219\n"
                '            _env_dts = os.environ.get("VLLM_DSV41_DRAFT_TEMP_SCALE", "").strip()\n'
                "            if _env_dts:\n"
                "                _env_dts_val = float(_env_dts)\n"
                "                if not math.isfinite(_env_dts_val) or _env_dts_val < 0.0:\n"
                "                    raise ValueError(\n"
                '                        f"VLLM_DSV41_DRAFT_TEMP_SCALE must be finite and >= 0, "\n'
                '                        f"got {_env_dts!r}."\n'
                "                    )\n"
                "                if _env_dts_val != 1.0:\n"
                "                    self.draft_temperature_scale = _env_dts_val\n"
                "        if self.draft_temperature_scale == 0.0:\n"
                '            if self.draft_sample_method == "probabilistic":\n'
                "                logger.info(\n"
                '                    "draft_temperature_scale=0 selects greedy drafting; "\n'
                "                    \"overriding draft_sample_method='probabilistic'.\"\n"
                "                )\n"
                '            self.draft_sample_method = "greedy"\n'
                "        elif (\n"
                "            self.draft_temperature_scale is not None\n"
                '            and self.draft_sample_method != "probabilistic"\n'
                "        ):\n"
                "            raise ValueError(\n"
                '                "A positive draft_temperature_scale requires "\n'
                "                \"draft_sample_method='probabilistic'.\"\n"
                "            )\n"
                "\n"
                '        # Note: "method" is a new parameter that helps to extend the\n',
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 2. v1/worker/gpu/spec_decode/speculator_config.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/spec_decode/speculator_config.py",
        edits=(
            (
                "allow draft_temperature_scale on DraftModelSpeculatorConfig",
                "class DraftModelSpeculatorConfig(SpeculatorConfig):\n"
                '    """A speculator whose draft model is loaded from the `model` checkpoint."""\n'
                "\n"
                "    # The draft model takes the target's positions, so its\n",
                "class DraftModelSpeculatorConfig(SpeculatorConfig):\n"
                '    """A speculator whose draft model is loaded from the `model` checkpoint."""\n'
                "\n"
                f'    supported_options = frozenset({{"draft_temperature_scale"}})  {MARKER} #72219\n'
                "\n"
                "    # The draft model takes the target's positions, so its\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 3. v1/worker/gpu/spec_decode/dspark/config.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/spec_decode/dspark/config.py",
        edits=(
            (
                "inherit DraftModelSpeculatorConfig.supported_options in DSparkSpeculatorConfig",
                '    supported_options = frozenset({"dspark_draft_topk", "draft_lm_head_quantization"})\n',
                f"    supported_options = DFlashSpeculatorConfig.supported_options | {{  {MARKER} #72219\n"
                '        "dspark_draft_topk",\n'
                '        "draft_lm_head_quantization",\n'
                "    }\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 4. v1/worker/gpu/spec_decode/eagle/config.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/spec_decode/eagle/config.py",
        edits=(
            (
                "inherit DraftModelSpeculatorConfig.supported_options in EagleSpeculatorConfig",
                '    supported_options = frozenset({"draft_lm_head_quantization"})\n',
                f"    supported_options = DraftModelSpeculatorConfig.supported_options | {{  {MARKER} #72219\n"
                '        "draft_lm_head_quantization"\n'
                "    }\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 5. v1/worker/gpu/sample/states.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/sample/states.py",
        edits=(
            (
                "import TYPE_CHECKING, _MAX_TEMP, SpeculativeConfig in states.py",
                "import numpy as np\n"
                "import torch\n"
                "\n"
                "from vllm.sampling_params import SamplingParams\n"
                "from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p\n"
                "from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor\n"
                "from vllm.v1.worker.gpu.sample.gumbel import apply_temperature\n"
                "from vllm.v1.worker.gpu.sample.min_p import apply_min_p\n",
                f"from typing import TYPE_CHECKING  {MARKER} #72219\n"
                "\n"
                "import numpy as np\n"
                "import torch\n"
                "\n"
                "from vllm.sampling_params import _MAX_TEMP, SamplingParams\n"
                "from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p\n"
                "from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor\n"
                "from vllm.v1.worker.gpu.sample.gumbel import apply_temperature\n"
                "from vllm.v1.worker.gpu.sample.min_p import apply_min_p\n"
                "\n"
                "if TYPE_CHECKING:\n"
                "    from vllm.config import SpeculativeConfig\n",
            ),
            (
                "init draft_temperature in SamplingStates.__init__",
                "class SamplingStates:\n"
                "    def __init__(self, max_num_reqs: int, vocab_size: int):\n"
                "        self.max_num_reqs = max_num_reqs\n"
                "        self.vocab_size = vocab_size\n"
                "\n"
                "        self.temperature = UvaBackedTensor(max_num_reqs, dtype=torch.float32)\n",
                "class SamplingStates:\n"
                "    def __init__(\n"
                "        self,\n"
                "        max_num_reqs: int,\n"
                "        vocab_size: int,\n"
                f'        speculative_config: "SpeculativeConfig | None" = None,  {MARKER} #72219\n'
                "    ):\n"
                "        self.max_num_reqs = max_num_reqs\n"
                "        self.vocab_size = vocab_size\n"
                "\n"
                "        self.temperature = UvaBackedTensor(max_num_reqs, dtype=torch.float32)\n"
                "        self.draft_temperature_scale = 1.0\n"
                "        if (\n"
                "            speculative_config is not None\n"
                "            and speculative_config.draft_temperature_scale is not None\n"
                "        ):\n"
                "            self.draft_temperature_scale = speculative_config.draft_temperature_scale\n"
                "        self.draft_temperature = self.temperature\n"
                "        if self.draft_temperature_scale != 1.0:\n"
                "            self.draft_temperature = UvaBackedTensor(max_num_reqs, dtype=torch.float32)\n",
            ),
            (
                "compute draft_temperature in SamplingStates.add_request",
                "        self.temperature.np[req_idx] = temperature\n"
                "        self.top_p.np[req_idx] = top_p\n",
                "        self.temperature.np[req_idx] = temperature\n"
                f"        if self.draft_temperature is not self.temperature:  {MARKER} #72219\n"
                "            self.draft_temperature.np[req_idx] = (\n"
                "                max(temperature * self.draft_temperature_scale, _MAX_TEMP)\n"
                "                if temperature != 0.0 and self.draft_temperature_scale != 0.0\n"
                "                else 0.0\n"
                "            )\n"
                "        self.top_p.np[req_idx] = top_p\n",
            ),
            (
                "sync draft_temperature in SamplingStates.apply_staged_writes",
                "    def apply_staged_writes(self) -> None:\n"
                "        self.temperature.copy_to_uva()\n"
                "        self.top_p.copy_to_uva()\n",
                "    def apply_staged_writes(self) -> None:\n"
                "        self.temperature.copy_to_uva()\n"
                f"        if self.draft_temperature is not self.temperature:  {MARKER} #72219\n"
                "            self.draft_temperature.copy_to_uva()\n"
                "        self.top_p.copy_to_uva()\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 6. v1/worker/gpu/sample/sampler.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/sample/sampler.py",
        edits=(
            (
                "pass speculative_config into SamplingStates in Sampler.__init__",
                "        self.req_states = req_states\n"
                "        self.sampling_states = SamplingStates(max_num_reqs, vocab_size)\n",
                "        self.req_states = req_states\n"
                f"        self.sampling_states = SamplingStates(  {MARKER} #72219\n"
                "            max_num_reqs, vocab_size, vllm_config.speculative_config\n"
                "        )\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 7. v1/worker/gpu/model_runner.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/model_runner.py",
        edits=(
            (
                "pass draft_temperature.gpu to speculator.propose in dummy run",
                "                    next_prefill_tokens=self.req_states.next_prefill_tokens,\n"
                "                    temperature=self.sampler.sampling_states.temperature.gpu,\n"
                "                    seeds=self.sampler.sampling_states.seeds.gpu,\n",
                "                    next_prefill_tokens=self.req_states.next_prefill_tokens,\n"
                f"                    temperature=self.sampler.sampling_states.draft_temperature.gpu,  {MARKER} #72219\n"
                "                    seeds=self.sampler.sampling_states.seeds.gpu,\n",
            ),
            (
                "pass draft_temperature.gpu to speculator.propose in sample_tokens",
                "                    self.req_states.last_sampled_tokens,\n"
                "                    self.req_states.next_prefill_tokens,\n"
                "                    self.sampler.sampling_states.temperature.gpu,\n"
                "                    self.sampler.sampling_states.seeds.gpu,\n",
                "                    self.req_states.last_sampled_tokens,\n"
                "                    self.req_states.next_prefill_tokens,\n"
                f"                    self.sampler.sampling_states.draft_temperature.gpu,  {MARKER} #72219\n"
                "                    self.sampler.sampling_states.seeds.gpu,\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 8. v1/worker/gpu/spec_decode/rejection_sampler.py
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/spec_decode/rejection_sampler.py",
        edits=(
            (
                "pass draft_temperature to rejection_sample in RejectionSampler._verify",
                "            self.num_speculative_steps,\n"
                "            self.synthetic_conditional_rates,\n"
                "            use_fp64=self.sampler.use_fp64_gumbel,\n",
                "            self.num_speculative_steps,\n"
                "            self.synthetic_conditional_rates,\n"
                f"            draft_temperature=self.sampler.sampling_states.draft_temperature.gpu,  {MARKER} #72219\n"
                "            use_fp64=self.sampler.use_fp64_gumbel,\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 9. v1/worker/gpu/spec_decode/rejection_sampler_utils.py
    #    (Applied ON TOP OF PR #74588 NaN guards; preserves all 5 guards!)
    # ------------------------------------------------------------------
    FilePatch(
        target="v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        edits=(
            (
                "use draft_temp in _compute_global_logprobs_and_logsumexp",
                "def _compute_global_logprobs_and_logsumexp(\n"
                "    token,\n"
                "    mask,\n"
                "    logit_idx,\n"
                "    req_state_idx,\n"
                "    draft_step,\n"
                "    temp,\n",
                "def _compute_global_logprobs_and_logsumexp(\n"
                "    token,\n"
                "    mask,\n"
                "    logit_idx,\n"
                "    req_state_idx,\n"
                "    draft_step,\n"
                f"    draft_temp,  {MARKER} #72219\n",
            ),
            (
                "divide draft_logit by draft_temp in _compute_global_logprobs_and_logsumexp",
                "                + draft_step * draft_logits_stride_1\n"
                "                + token,\n"
                "                mask=mask,\n"
                '                other=float("-inf"),\n'
                "            ).to(tl.float32)\n"
                "            / temp\n",
                "                + draft_step * draft_logits_stride_1\n"
                "                + token,\n"
                "                mask=mask,\n"
                '                other=float("-inf"),\n'
                "            ).to(tl.float32)\n"
                f"            / draft_temp  {MARKER} #72219\n",
            ),
            (
                "add draft_temp_ptr to _compute_local_max_and_sumexp_kernel",
                "    num_logits,\n"
                "    BLOCK_SIZE: tl.constexpr,\n"
                "    HAS_DRAFT_LOGITS: tl.constexpr,\n"
                "):\n"
                "    logit_idx = tl.program_id(0).to(tl.int64)\n"
                "\n"
                "    if _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):\n"
                "        # Max/argmax and summed exponentials are not needed.\n"
                "        return\n"
                "\n"
                "    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)\n"
                "    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n",
                "    num_logits,\n"
                "    BLOCK_SIZE: tl.constexpr,\n"
                "    HAS_DRAFT_LOGITS: tl.constexpr,\n"
                f"    draft_temp_ptr,  {MARKER} #72219\n"
                "):\n"
                "    logit_idx = tl.program_id(0).to(tl.int64)\n"
                "\n"
                "    if _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):\n"
                "        # Max/argmax and summed exponentials are not needed.\n"
                "        return\n"
                "\n"
                "    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)\n"
                "    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n"
                "    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)\n",
            ),
            (
                "divide draft_logits by draft_temp in _compute_local_max_and_sumexp_kernel",
                "                    + draft_step_idx * draft_logits_stride_1\n"
                "                    + block_offsets,\n"
                "                    mask=mask,\n"
                '                    other=float("-inf"),\n'
                "                ).to(tl.float32)\n"
                "                / temp\n",
                "                    + draft_step_idx * draft_logits_stride_1\n"
                "                    + block_offsets,\n"
                "                    mask=mask,\n"
                '                    other=float("-inf"),\n'
                "                ).to(tl.float32)\n"
                f"                / draft_temp  {MARKER} #72219\n",
            ),
            (
                "add draft_temp_ptr to _compute_cumulative_log_p_kernel",
                "    vocab_num_blocks,\n"
                "    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,\n"
                "    HAS_DRAFT_LOGITS: tl.constexpr,\n"
                "):\n"
                "    req_idx = tl.program_id(0)\n"
                "    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)\n"
                "    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)\n"
                "    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)\n"
                "    num_draft_tokens = end_idx - start_idx - 1\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n"
                "    if temp == 0.0:\n"
                "        return\n"
                "\n"
                "    log_p = tl.zeros((), tl.float32)\n"
                "    for step in range(num_draft_tokens):\n"
                "        logit_idx = start_idx + step\n"
                "        draft_token = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)\n"
                "        # -1 placeholder tokens can never be accepted. Skip their reductions\n"
                "        # and carry the last valid cumulative value.\n"
                "        if draft_token >= 0:\n"
                "            target_logprob, draft_logprob, _, _ = (\n"
                "                _compute_global_logprobs_and_logsumexp(\n"
                "                    draft_token,\n"
                "                    True,  # mask\n"
                "                    logit_idx,\n"
                "                    req_state_idx,\n"
                "                    step,\n"
                "                    temp,\n",
                "    vocab_num_blocks,\n"
                "    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,\n"
                "    HAS_DRAFT_LOGITS: tl.constexpr,\n"
                f"    draft_temp_ptr,  {MARKER} #72219\n"
                "):\n"
                "    req_idx = tl.program_id(0)\n"
                "    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)\n"
                "    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)\n"
                "    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)\n"
                "    num_draft_tokens = end_idx - start_idx - 1\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n"
                "    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)\n"
                "    if temp == 0.0:\n"
                "        return\n"
                "\n"
                "    log_p = tl.zeros((), tl.float32)\n"
                "    for step in range(num_draft_tokens):\n"
                "        logit_idx = start_idx + step\n"
                "        draft_token = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)\n"
                "        # -1 placeholder tokens can never be accepted. Skip their reductions\n"
                "        # and carry the last valid cumulative value.\n"
                "        if draft_token >= 0:\n"
                "            target_logprob, draft_logprob, _, _ = (\n"
                "                _compute_global_logprobs_and_logsumexp(\n"
                "                    draft_token,\n"
                "                    True,  # mask\n"
                "                    logit_idx,\n"
                "                    req_state_idx,\n"
                "                    step,\n"
                "                    draft_temp,\n",
            ),
            (
                "add draft_temp_ptr to _compute_local_residual_mass_kernel",
                "    vocab_num_blocks,\n"
                "    BLOCK_SIZE: tl.constexpr,\n"
                "    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,\n"
                "):\n"
                "    logit_idx = tl.program_id(0).to(tl.int64)\n"
                "    # Adaptive verification can end before num_speculative_steps.\n"
                "    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)\n"
                "    if draft_step_idx == 0 or _is_bonus_logit(\n"
                "        expanded_local_pos_ptr, logit_idx, num_logits\n"
                "    ):\n"
                "        # The acceptance threshold, h, looks one position ahead and sums\n"
                "        # over: max(p_i * M_b(x|x_{<i}) - M_s(x|x_{<i}), 0). Tokens at the\n"
                "        # first and last (bonus) positions aren't needed for this computation.\n"
                "        return\n"
                "\n"
                "    if tl.load(draft_sampled_ptr + logit_idx + 1) < 0:\n"
                "        # -1 placeholder token. The rejection kernel treats the preceding token\n"
                "        # as the end of the block, so this position's residual mass is unused.\n"
                "        return\n"
                "\n"
                "    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n"
                "    if temp == 0.0:\n"
                "        return\n"
                "\n"
                "    block_idx = tl.program_id(1)\n"
                "    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
                "    mask = block_offsets < vocab_size\n"
                "    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(\n"
                "        block_offsets,\n"
                "        mask,\n"
                "        logit_idx,\n"
                "        req_state_idx,\n"
                "        draft_step_idx,\n"
                "        temp,\n",
                "    vocab_num_blocks,\n"
                "    BLOCK_SIZE: tl.constexpr,\n"
                "    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,\n"
                f"    draft_temp_ptr,  {MARKER} #72219\n"
                "):\n"
                "    logit_idx = tl.program_id(0).to(tl.int64)\n"
                "    # Adaptive verification can end before num_speculative_steps.\n"
                "    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)\n"
                "    if draft_step_idx == 0 or _is_bonus_logit(\n"
                "        expanded_local_pos_ptr, logit_idx, num_logits\n"
                "    ):\n"
                "        # The acceptance threshold, h, looks one position ahead and sums\n"
                "        # over: max(p_i * M_b(x|x_{<i}) - M_s(x|x_{<i}), 0). Tokens at the\n"
                "        # first and last (bonus) positions aren't needed for this computation.\n"
                "        return\n"
                "\n"
                "    if tl.load(draft_sampled_ptr + logit_idx + 1) < 0:\n"
                "        # -1 placeholder token. The rejection kernel treats the preceding token\n"
                "        # as the end of the block, so this position's residual mass is unused.\n"
                "        return\n"
                "\n"
                "    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n"
                "    if temp == 0.0:\n"
                "        return\n"
                "    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)\n"
                "\n"
                "    block_idx = tl.program_id(1)\n"
                "    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
                "    mask = block_offsets < vocab_size\n"
                "    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(\n"
                "        block_offsets,\n"
                "        mask,\n"
                "        logit_idx,\n"
                "        req_state_idx,\n"
                "        draft_step_idx,\n"
                "        draft_temp,\n",
            ),
            (
                "add draft_temp_ptr to _rejection_kernel signature and load",
                "    SYNTHETIC_MODE: tl.constexpr,\n"
                "    USE_BLOCK_VERIFICATION: tl.constexpr,\n"
                "    FLY_WINDOW_SIZE: tl.constexpr,\n"
                "):\n"
                "    req_idx = tl.program_id(0)\n"
                "    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)\n"
                "    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)\n"
                "    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)\n"
                "    num_draft_tokens = end_idx - start_idx - 1\n"
                "    seed = tl.load(seed_ptr + req_state_idx)\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n",
                "    SYNTHETIC_MODE: tl.constexpr,\n"
                "    USE_BLOCK_VERIFICATION: tl.constexpr,\n"
                "    FLY_WINDOW_SIZE: tl.constexpr,\n"
                f"    draft_temp_ptr,  {MARKER} #72219\n"
                "):\n"
                "    req_idx = tl.program_id(0)\n"
                "    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)\n"
                "    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)\n"
                "    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)\n"
                "    num_draft_tokens = end_idx - start_idx - 1\n"
                "    seed = tl.load(seed_ptr + req_state_idx)\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n"
                "    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)\n",
            ),
            (
                "pass draft_temp to _compute_global_logprobs_and_logsumexp in _rejection_kernel",
                "                target_logprob, draft_logprob, step_target_lse, step_draft_lse = (\n"
                "                    _compute_global_logprobs_and_logsumexp(\n"
                "                        draft_sampled,\n"
                "                        is_valid_draft,\n"
                "                        logit_idx,\n"
                "                        req_state_idx,\n"
                "                        i,\n"
                "                        temp,\n",
                "                target_logprob, draft_logprob, step_target_lse, step_draft_lse = (\n"
                "                    _compute_global_logprobs_and_logsumexp(\n"
                "                        draft_sampled,\n"
                "                        is_valid_draft,\n"
                "                        logit_idx,\n"
                "                        req_state_idx,\n"
                "                        i,\n"
                f"                        draft_temp,  {MARKER} #72219\n",
            ),
            (
                "add draft_temp_ptr to _resample_kernel signature and load",
                "    WATERMARK: tl.constexpr,\n"
                "    DEDUPLICATE_CONTEXTS: tl.constexpr,\n"
                "    SKIP_MASKED_BLOCKS: tl.constexpr,\n"
                "):\n"
                "    req_idx = tl.program_id(0)\n"
                "    resample_idx = tl.load(rejected_step_ptr + req_idx)\n"
                "    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)\n"
                "    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)\n"
                "    resample_token_idx = start_idx + resample_idx\n"
                "    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)\n"
                "\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n",
                "    WATERMARK: tl.constexpr,\n"
                "    DEDUPLICATE_CONTEXTS: tl.constexpr,\n"
                "    SKIP_MASKED_BLOCKS: tl.constexpr,\n"
                f"    draft_temp_ptr,  {MARKER} #72219\n"
                "):\n"
                "    req_idx = tl.program_id(0)\n"
                "    resample_idx = tl.load(rejected_step_ptr + req_idx)\n"
                "    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)\n"
                "    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)\n"
                "    resample_token_idx = start_idx + resample_idx\n"
                "    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)\n"
                "\n"
                "    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)\n"
                "    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)\n",
            ),
            (
                "divide draft_logits by draft_temp in _resample_kernel (preserving #74588 NaN guard)",
                "                    + resample_idx * draft_logits_stride_1\n"
                "                    + block,\n"
                "                    mask=mask,\n"
                '                    other=float("-inf"),\n'
                "                ).to(tl.float32)\n"
                "                / temp\n",
                "                    + resample_idx * draft_logits_stride_1\n"
                "                    + block,\n"
                "                    mask=mask,\n"
                '                    other=float("-inf"),\n'
                "                ).to(tl.float32)\n"
                f"                / draft_temp  {MARKER} #72219\n",
            ),
            (
                "add draft_temperature param to rejection_sample()",
                "    fly_entropy_threshold: float = 0.3,\n"
                "    fly_entropy_top_k: int = 3,\n"
                "    skip_masked_vocab_blocks: bool = False,\n"
                ") -> tuple[torch.Tensor, torch.Tensor]:\n"
                "    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1\n",
                "    fly_entropy_threshold: float = 0.3,\n"
                "    fly_entropy_top_k: int = 3,\n"
                "    skip_masked_vocab_blocks: bool = False,\n"
                f"    draft_temperature: torch.Tensor | None = None,  {MARKER} #72219\n"
                ") -> tuple[torch.Tensor, torch.Tensor]:\n"
                "    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1\n"
                "    if draft_temperature is None:\n"
                "        draft_temperature = temperature\n"
                "    assert draft_temperature.shape == temperature.shape\n",
            ),
            (
                "pass draft_temp_ptr to _compute_local_max_and_sumexp_kernel launch",
                "        num_logits,\n"
                "        BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n"
                "        HAS_DRAFT_LOGITS=has_draft_logits,\n"
                "    )\n",
                "        num_logits,\n"
                "        BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n"
                "        HAS_DRAFT_LOGITS=has_draft_logits,\n"
                f"        draft_temp_ptr=draft_temperature,  {MARKER} #72219\n"
                "    )\n",
            ),
            (
                "pass draft_temp_ptr to _compute_cumulative_log_p_kernel launch",
                "            vocab_num_blocks,\n"
                "            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,\n"
                "            HAS_DRAFT_LOGITS=has_draft_logits,\n"
                "            num_warps=1,\n"
                "        )\n",
                "            vocab_num_blocks,\n"
                "            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,\n"
                "            HAS_DRAFT_LOGITS=has_draft_logits,\n"
                f"            draft_temp_ptr=draft_temperature,  {MARKER} #72219\n"
                "            num_warps=1,\n"
                "        )\n",
            ),
            (
                "pass draft_temp_ptr to _compute_local_residual_mass_kernel launch",
                "                vocab_num_blocks,\n"
                "                BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n"
                "                PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,\n"
                "            )\n",
                "                vocab_num_blocks,\n"
                "                BLOCK_SIZE=VOCAB_BLOCK_SIZE,\n"
                "                PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,\n"
                f"                draft_temp_ptr=draft_temperature,  {MARKER} #72219\n"
                "            )\n",
            ),
            (
                "pass draft_temp_ptr to _rejection_kernel launch",
                "        USE_BLOCK_VERIFICATION=use_block_verification,\n"
                "        FLY_WINDOW_SIZE=fly_window_size,\n"
                "        num_warps=1,\n"
                "    )\n",
                "        USE_BLOCK_VERIFICATION=use_block_verification,\n"
                "        FLY_WINDOW_SIZE=fly_window_size,\n"
                "        num_warps=1,\n"
                f"        draft_temp_ptr=draft_temperature,  {MARKER} #72219\n"
                "    )\n",
            ),
            (
                "pass draft_temp_ptr to _resample_kernel launch",
                "        WATERMARK=watermark,\n"
                "        DEDUPLICATE_CONTEXTS=watermarking_skip_mask is not None,\n"
                "        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,\n"
                "    )\n",
                "        WATERMARK=watermark,\n"
                "        DEDUPLICATE_CONTEXTS=watermarking_skip_mask is not None,\n"
                "        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,\n"
                f"        draft_temp_ptr=draft_temperature,  {MARKER} #72219\n"
                "    )\n",
            ),
        ),
    ),
)


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations))).resolve()
    probe = root / PATCHES[0].target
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


def apply(root: Path) -> list[str]:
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
        plan.append((patch, target, patched_source(patch, current)))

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
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        source = target.read_text(encoding="utf-8")
        verify_patched(patch, source)
        notes.append(f"{patch.target}: ok")
    return notes


def revert(root: Path) -> list[str]:
    notes: list[str] = []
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
    args = parser.parse_args(argv)

    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            notes = apply(root)
        elif args.check:
            notes = check(root)
        else:
            notes = revert(root)
    except PatchError as exc:
        print(f"patch_draft_temp_scale: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_draft_temp_scale: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
