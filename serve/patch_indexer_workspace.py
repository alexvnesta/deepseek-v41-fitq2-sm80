#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Let the sparse-indexer key-gather workspace be sized in rows of max_model_len.

vLLM 0.35.0 sizes the workspace that a prefill chunk gathers its index keys into as
`8 * sparse_mla_prefill_workspace_factor * max_model_len` rows, and the factor cannot be
set below 2. At max_model_len 327,680 that is 5.24M rows (340 MiB at 68 bytes per MXFP4
key row) held for the life of the engine on each GPU, while the GPU KV cache of this
deployment holds about 1.3M to 1.6M tokens: no step can gather more keys than that.
`VLLM_DEBUG_WORKSPACE=1` on the 2026-12-20 boot showed it as the largest workspace user
(120 MiB of MoE buffers -> 171 -> 341 MiB from `_reserve_profile_memory`), and the
memory profile charges both it and the two blocks its growth leaves behind against the
KV cache.

With VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT=N (an integer >= 1) the workspace is
`N * max_model_len` rows instead. The one function patched feeds both the profile-time
reservation and the prefill chunk planner's key limit, so the two cannot disagree. The
planner already splits a step whose requests' keys exceed the limit into more chunks,
and a request's top-k does not depend on which chunk it is in, so results do not change;
N >= 1 always fits one maximum-length request. Unset (or empty) keeps 0.35.0's sizing.

  python3 patch_indexer_workspace.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, main  # noqa: E402

MARKER = "# indexer-workspace: patched"

PATCHES = [
    FilePatch(
        target="v1/attention/backends/mla/indexer.py",
        pristine_sha256="bea02336ec4f18726d04fee58d85332749d915e12d6b11617a005cc5714ebd5b",
        marker=MARKER,
        backup_suffix=".orig-indexer-workspace",
        edits=[
            (
                "rows multiplier",
                "def get_max_prefill_buffer_size(vllm_config: VllmConfig):\n"
                "    max_model_len = vllm_config.model_config.max_model_len\n",
                f"def _workspace_rows_mult() -> int | None:  {MARKER}\n"
                '    """VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT, or None to keep the stock size."""\n'
                "    import os\n"
                "\n"
                '    raw = os.environ.get("VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT", "").strip()\n'
                "    if not raw:\n"
                "        return None\n"
                "    mult = int(raw)\n"
                "    if mult < 1:\n"
                "        # Below 1 a maximum-length request would not fit its own keys.\n"
                "        raise ValueError(\n"
                '            "VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT must be an integer >= 1, "\n'
                '            f"got {raw!r}"\n'
                "        )\n"
                "    return mult\n"
                "\n"
                "\n"
                "def get_max_prefill_buffer_size(vllm_config: VllmConfig):\n"
                "    max_model_len = vllm_config.model_config.max_model_len\n"
                "    rows_mult = _workspace_rows_mult()\n"
                "    if rows_mult is not None:\n"
                "        return max_model_len * rows_mult\n",
            ),
        ],
    ),
]

OVERLAY = Overlay(name="indexer_workspace", patches=PATCHES)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))
