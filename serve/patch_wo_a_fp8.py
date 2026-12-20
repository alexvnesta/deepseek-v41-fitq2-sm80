#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wire dsv41_wo_a_fp8.py into the SM80 MXFP8 method and attention (`-sw4` item S1).

With VLLM_DSV41_WO_A_FP8_GEMM=1 the grouped `wo_a` of `DeepseekV41AmpereAttention` runs
on a Triton W8A16 GEMM that reads the FP8 codes (dsv41_wo_a_fp8.py holds the kernel, the
load-time check against the shipped BF16 weight, and the fallback for large steps), and
the per-layer BF16 copy of the weight is not kept. With the switch unset the module is not
imported and both patched functions do what the shipped files do.

Edits (each anchor must match exactly once):

- nvidia/quantization.py: `BF16Mxfp8LinearMethod.process_weights_after_loading`. The hook
  is on the method, not on `DecodeGemvMxfp8LinearKernel`: for a grouped (`is_bmm`) layer
  `ModelOptLinearMethod.process_weights_after_loading` replaces the kernel object with
  the one `init_mxfp8_linear_kernel` picks before it processes the weights.
- specialized_decode/ampere/attention.py: `_o_proj`. Pinned to the file as
  patch_shared_topk.py leaves it, so that patch is applied first.

  python3 patch_wo_a_fp8.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, RuntimeFile, main  # noqa: E402

MARKER = "# dsv41-wo-a-fp8: patched"
NVIDIA = "models/deepseek_v41/nvidia"

Q_SWITCH_OLD = "logger = init_logger(__name__)\n\n\ndef sm80_mxfp8_mode() -> str:\n"
Q_SWITCH_NEW = (
    "logger = init_logger(__name__)\n"
    "\n"
    f"{MARKER}\n"
    "# Optional: grouped FP8 wo_a on SM80 (dsv41_wo_a_fp8.py, next to this file). Not\n"
    "# imported unless VLLM_DSV41_WO_A_FP8_GEMM=1.\n"
    '_DSV41_WO_A_FP8 = os.environ.get("VLLM_DSV41_WO_A_FP8_GEMM", "0").strip() == "1"\n'
    "\n"
    "\n"
    "def sm80_mxfp8_mode() -> str:\n"
)

Q_METHOD_OLD = (
    "            self.kernel = DecodeGemvMxfp8LinearKernel(\n"
    "                Mxfp8LinearLayerConfig(\n"
    "                    weight_shape=self.fmt.kernel_weight_shape(layer),\n"
    '                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),\n'
    "                )\n"
    "            )\n"
    "\n"
    "    return BF16Mxfp8LinearMethod\n"
)
Q_METHOD_NEW = (
    "            self.kernel = DecodeGemvMxfp8LinearKernel(\n"
    "                Mxfp8LinearLayerConfig(\n"
    "                    weight_shape=self.fmt.kernel_weight_shape(layer),\n"
    '                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),\n'
    "                )\n"
    "            )\n"
    "\n"
    "        def process_weights_after_loading(self, layer) -> None:\n"
    "            shipped = super().process_weights_after_loading\n"
    "            if (\n"
    "                _DSV41_WO_A_FP8\n"
    '                and getattr(layer, "is_bmm", False)\n'
    "                and current_platform.is_device_capability(80)\n"
    "            ):\n"
    "                from . import dsv41_wo_a_fp8\n"
    "\n"
    "                dsv41_wo_a_fp8.process_weights(\n"
    '                    layer, getattr(layer, "bmm_batch_size", None), lambda: shipped(layer)\n'
    "                )\n"
    "            else:\n"
    "                shipped(layer)\n"
    "\n"
    "    return BF16Mxfp8LinearMethod\n"
)

A_SWITCH_OLD = "    from . import dsv41_shared_topk as _dsv41_shared_topk\n"
A_SWITCH_NEW = (
    "    from . import dsv41_shared_topk as _dsv41_shared_topk\n"
    "\n"
    f"{MARKER}\n"
    "# Optional: grouped FP8 wo_a (nvidia/dsv41_wo_a_fp8.py). Not imported unless\n"
    "# VLLM_DSV41_WO_A_FP8_GEMM=1.\n"
    '_DSV41_WO_A_FP8 = _os.environ.get("VLLM_DSV41_WO_A_FP8_GEMM", "0").strip() == "1"\n'
    "if _DSV41_WO_A_FP8:\n"
    "    from vllm.models.deepseek_v41.nvidia import dsv41_wo_a_fp8 as _dsv41_wo_a_fp8\n"
)

A_PROJ_OLD = (
    "        assert isinstance(attn_out, torch.Tensor)\n"
    "        weight = self.wo_a.weight\n"
    "        assert isinstance(weight, torch.Tensor)\n"
    "        assert weight.dtype == torch.bfloat16, (\n"
)
A_PROJ_NEW = (
    "        assert isinstance(attn_out, torch.Tensor)\n"
    "        if _DSV41_WO_A_FP8 and _dsv41_wo_a_fp8.adopted(self.wo_a):\n"
    "            return self._wo_b_proj(\n"
    "                _dsv41_wo_a_fp8.project(\n"
    "                    self.wo_a, attn_out, self.n_local_groups, self.o_lora_rank\n"
    "                )\n"
    "            )\n"
    "        weight = self.wo_a.weight\n"
    "        assert isinstance(weight, torch.Tensor)\n"
    "        assert weight.dtype == torch.bfloat16, (\n"
)

PATCHES = [
    FilePatch(
        target=f"{NVIDIA}/quantization.py",
        # as in vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3
        pristine_sha256="0c56f9b89f499b78199efab8eda8779fcace596754d7ab6e2116d9c9b9185055",
        marker=MARKER,
        backup_suffix=".orig-wo-a-fp8",
        edits=[
            ("switch", Q_SWITCH_OLD, Q_SWITCH_NEW),
            ("load hook on the BF16 method", Q_METHOD_OLD, Q_METHOD_NEW),
        ],
    ),
    FilePatch(
        target=f"{NVIDIA}/specialized_decode/ampere/attention.py",
        # the -sw3 file after patch_shared_topk.py
        pristine_sha256="70b39fcf4e048753843051f9a120c262e399cd11e8aeeb8e1a17e09c582bccf8",
        marker=MARKER,
        backup_suffix=".orig-wo-a-fp8",
        edits=[
            ("import switch", A_SWITCH_OLD, A_SWITCH_NEW),
            ("wo_a projection", A_PROJ_OLD, A_PROJ_NEW),
        ],
    ),
]

OVERLAY = Overlay(
    name="wo_a_fp8",
    patches=PATCHES,
    runtime=[RuntimeFile(HERE / "dsv41_wo_a_fp8.py", f"{NVIDIA}/dsv41_wo_a_fp8.py")],
)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))
