#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wire dsv41_shared_topk.py into the SM80 attention layer (`-sw4` item S3).

`DeepseekV41AmpereAttention.forward_mqa` converts the indexer's local top-k indices to
global compressed-cache slots on every compressed layer, although the layers between two
index sources compute the same table. With VLLM_DSV41_SHARE_GLOBAL_TOPK=1 the first layer
of a group computes it and the rest reuse it within the running forward (see
dsv41_shared_topk.py for the cache key, its scope and the verification mode).

Three anchored edits to specialized_decode/ampere/attention.py and one installed file.
With the switch unset the module is not even imported and the patched function makes the
call the shipped file makes.

  python3 patch_shared_topk.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, RuntimeFile, main  # noqa: E402

MARKER = "# dsv41-shared-topk: patched"
AMPERE = "models/deepseek_v41/nvidia/specialized_decode/ampere"

IMPORT_OLD = "from .sparse_mla import sparse_mla\n"
IMPORT_NEW = (
    "from .sparse_mla import sparse_mla\n"
    "\n"
    f"{MARKER}\n"
    "# Optional: one global top-k table per index-source group (dsv41_shared_topk.py, next\n"
    "# to this file). Not imported unless VLLM_DSV41_SHARE_GLOBAL_TOPK=1.\n"
    "import os as _os\n"
    "\n"
    '_DSV41_SHARE_TOPK = _os.environ.get("VLLM_DSV41_SHARE_GLOBAL_TOPK", "0").strip() == "1"\n'
    "if _DSV41_SHARE_TOPK:\n"
    "    from . import dsv41_shared_topk as _dsv41_shared_topk\n"
)

PROFILE_OLD = (
    "        if not isinstance(attn_metadata, dict):\n"
    "            # Profile run: no metadata and nothing to read.\n"
    "            output.zero_()\n"
    "            return\n"
    "        swa_metadata = cast(\n"
)
PROFILE_NEW = (
    "        if not isinstance(attn_metadata, dict):\n"
    "            # Profile run: no metadata and nothing to read.\n"
    "            output.zero_()\n"
    "            if _DSV41_SHARE_TOPK:\n"
    "                _dsv41_shared_topk.prepare(output.device)\n"
    "            return\n"
    "        swa_metadata = cast(\n"
)

CALL_OLD = (
    "                compressed_indices, compressed_lens = (\n"
    "                    compute_global_topk_indices_and_lens(\n"
    "                        self.topk_indices_buffer[rows],\n"
    "                        swa_metadata.token_to_req_indices[rows],\n"
    "                        compressed_metadata.block_table,\n"
    "                        compressed_metadata.block_size // self.compress_ratio,\n"
    "                        swa_metadata.is_valid_token[rows],\n"
    "                    )\n"
    "                )\n"
)
CALL_NEW = (
    "                if _DSV41_SHARE_TOPK:\n"
    "                    compressed_indices, compressed_lens = _dsv41_shared_topk.global_topk(\n"
    "                        self, attn_metadata, swa_metadata, compressed_metadata, start, count\n"
    "                    )\n"
    "                else:\n"
    "                    compressed_indices, compressed_lens = (\n"
    "                        compute_global_topk_indices_and_lens(\n"
    "                            self.topk_indices_buffer[rows],\n"
    "                            swa_metadata.token_to_req_indices[rows],\n"
    "                            compressed_metadata.block_table,\n"
    "                            compressed_metadata.block_size // self.compress_ratio,\n"
    "                            swa_metadata.is_valid_token[rows],\n"
    "                        )\n"
    "                    )\n"
)

PATCHES = [
    FilePatch(
        target=f"{AMPERE}/attention.py",
        # as in vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3
        pristine_sha256="450f153fe296f34ebd52b13578f3426b7a2ca80cd3fad3815d127dc87d5fc1d5",
        marker=MARKER,
        backup_suffix=".orig-shared-topk",
        edits=[
            ("import switch", IMPORT_OLD, IMPORT_NEW),
            ("counter set-up in the profile run", PROFILE_OLD, PROFILE_NEW),
            ("shared conversion", CALL_OLD, CALL_NEW),
        ],
    ),
]

OVERLAY = Overlay(
    name="shared_topk",
    patches=PATCHES,
    runtime=[RuntimeFile(HERE / "dsv41_shared_topk.py", f"{AMPERE}/dsv41_shared_topk.py")],
)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))
