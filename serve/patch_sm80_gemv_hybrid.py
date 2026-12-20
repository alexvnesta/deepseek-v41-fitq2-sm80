#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wire dsv41_gemv_hybrid.py into the SM80 MXFP8 method selection (`-sw4` item S2).

With VLLM_DSV41_SM80_GEMV_LAYERS=<suffixes> the named dense MXFP8 linears keep their
Marlin kernel and also run decode steps of at most VLLM_DSV41_SM80_GEMV_MAX_ROWS rows on
the image's FP8 GEMV (see dsv41_gemv_hybrid.py). With the variable unset or empty the
module is not imported and `mxfp8_linear_method_cls` returns what the shipped file returns.

One anchored edit to nvidia/quantization.py, pinned to the file as patch_wo_a_fp8.py
leaves it (that patch is applied first), and one installed file.

  python3 patch_sm80_gemv_hybrid.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, RuntimeFile, main  # noqa: E402

MARKER = "# dsv41-gemv-hybrid: patched"
NVIDIA = "models/deepseek_v41/nvidia"

SELECT_OLD = (
    "    if mxfp8_linear_as_bf16(layer=layer, prefix=prefix):\n"
    "        return bf16_mxfp8_linear_method_cls()\n"
    "    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod\n"
    "\n"
    "    return ModelOptLinearMethod\n"
)
SELECT_NEW = (
    "    if mxfp8_linear_as_bf16(layer=layer, prefix=prefix):\n"
    "        return bf16_mxfp8_linear_method_cls()\n"
    f"    {MARKER}\n"
    "    # Optional: Marlin + FP8 GEMV on selected dense MXFP8 linears (dsv41_gemv_hybrid.py,\n"
    "    # next to this file). Not imported unless VLLM_DSV41_SM80_GEMV_LAYERS names layers.\n"
    "    if (\n"
    '        os.environ.get("VLLM_DSV41_SM80_GEMV_LAYERS", "").strip(" ,.")\n'
    "        and current_platform.is_device_capability(80)\n"
    '        and sm80_mxfp8_mode() == "marlin"\n'
    "    ):\n"
    "        from . import dsv41_gemv_hybrid\n"
    "\n"
    "        if dsv41_gemv_hybrid.selected(prefix):\n"
    "            return dsv41_gemv_hybrid.method_factory(prefix)  # type: ignore[return-value]\n"
    "    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod\n"
    "\n"
    "    return ModelOptLinearMethod\n"
)

PATCHES = [
    FilePatch(
        target=f"{NVIDIA}/quantization.py",
        # the -sw3 file after patch_wo_a_fp8.py
        pristine_sha256="a2060ee35ec37957225f491bef232315992c7398f26245fe5218dfee822991a8",
        marker=MARKER,
        backup_suffix=".orig-gemv-hybrid",
        # One edit, inside `mxfp8_linear_method_cls`, so that the text patch_wo_a_fp8.py
        # wrote stays as that patch's --check expects it.
        edits=[("method selection", SELECT_OLD, SELECT_NEW)],
    ),
]

OVERLAY = Overlay(
    name="sm80_gemv_hybrid",
    patches=PATCHES,
    runtime=[RuntimeFile(HERE / "dsv41_gemv_hybrid.py", f"{NVIDIA}/dsv41_gemv_hybrid.py")],
)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))
