#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher wiring runtime weightless abliteration into vLLM 0.35.0.

Installs ``dsv41_ablation_spec.py`` and ``dsv41_ablation.py`` into
``vllm/models/deepseek_v41/nvidia/`` and patches ``vllm/models/deepseek_v41/nvidia/model.py``
so target decoder layers apply rank-1 orthogonal residual projection when
``VLLM_DSV41_ABLATION_GGUF`` is set (no-op when unset; DSpark drafter always untouched).

Usage:
  python3 patch_dsv41_ablation.py --apply
  python3 patch_dsv41_ablation.py --check
  python3 patch_dsv41_ablation.py --revert
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import shutil
import sys
from pathlib import Path

MARKER = "# dsv41-ablation: patched"
BACKUP_SUFFIX = ".orig-dsv41-ablation"
RUNTIME_MODULES = ("dsv41_ablation_spec.py", "dsv41_ablation.py")

EDITS: tuple[tuple[str, str, str], ...] = (
    (
        "init default ablation attributes on DeepseekV4DecoderLayer",
        "        self.hc_post_alpha = 2.0\n",
        "        self.hc_post_alpha = 2.0\n"
        f'        self.register_buffer("_ablation_direction", None, persistent=False)  {MARKER}\n'
        f"        self._ablation_scale: float = 1.0  {MARKER}\n",
    ),
    (
        "project post-attention output in DeepseekV4DecoderLayer.forward",
        "        if self.use_sequence_parallel and self.attn.gemm_rs is None:\n"
        "            x = sp_reduce_scatter(x)\n"
        "\n"
        "        if mhc_stream is not None:\n",
        "        if self.use_sequence_parallel and self.attn.gemm_rs is None:\n"
        "            x = sp_reduce_scatter(x)\n"
        f"        if self._ablation_direction is not None:  {MARKER}\n"
        "            x = torch.ops.dsv41_residual_ablation.project(\n"
        "                x, self._ablation_direction, self._ablation_scale\n"
        "            )\n"
        "\n"
        "        if mhc_stream is not None:\n",
    ),
    (
        "project post-FFN output in DeepseekV4DecoderLayer.forward",
        "        if self.fuse_mhc_all_reduce and self.ffn.defers_finalize(x.shape[0]):\n"
        "            # The next layer's first boundary finalizes it with the all-reduce.\n"
        "            x = self.ffn.forward_unfinalized(x, input_ids)\n"
        "        else:\n"
        "            x = self.ffn(x, input_ids, mega_gate_metadata)\n"
        "        if mhc_stream is not None:\n",
        f"        if (  {MARKER}\n"
        "            self.fuse_mhc_all_reduce\n"
        "            and self._ablation_direction is None\n"
        "            and self.ffn.defers_finalize(x.shape[0])\n"
        "        ):\n"
        "            # The next layer's first boundary finalizes it with the all-reduce.\n"
        "            x = self.ffn.forward_unfinalized(x, input_ids)\n"
        "        else:\n"
        "            x = self.ffn(x, input_ids, mega_gate_metadata)\n"
        f"        if self._ablation_direction is not None:  {MARKER}\n"
        "            x = torch.ops.dsv41_residual_ablation.project(\n"
        "                x, self._ablation_direction, self._ablation_scale\n"
        "            )\n"
        "        if mhc_stream is not None:\n",
    ),
    (
        "install runtime ablation on DeepseekV41LLMForCausalLM target layers only",
        "        self.set_moe_parameters()\n"
        "\n"
        "    def set_moe_parameters(self) -> None:\n",
        "        self.set_moe_parameters()\n"
        f"        from .dsv41_ablation import install_ablation_on_model  {MARKER}\n"
        "\n"
        "        install_ablation_on_model(self.model, PPMissingLayer)\n"
        "\n"
        "    def set_moe_parameters(self) -> None:\n",
    ),
)


def resolve_vllm_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RuntimeError("Could not locate installed vllm package; pass --vllm-root")
    return Path(spec.origin).resolve().parent


def target_paths(vllm_root: Path) -> tuple[Path, Path]:
    nvidia_dir = vllm_root / "models/deepseek_v41/nvidia"
    return nvidia_dir / "model.py", nvidia_dir


def is_patched(text: str) -> bool:
    return MARKER in text and all(new in text for _, _, new in EDITS)


def apply_patch(vllm_root: Path, src_dir: Path) -> None:
    model_py, nvidia_dir = target_paths(vllm_root)
    if not model_py.is_file():
        raise RuntimeError(f"Missing target file: {model_py}")

    for mod in RUNTIME_MODULES:
        src = src_dir / mod
        if not src.is_file():
            raise RuntimeError(f"Missing runtime module source: {src}")
        shutil.copy2(src, nvidia_dir / mod)

    text = model_py.read_text(encoding="utf-8")
    if is_patched(text):
        print(f"OK (already patched): {model_py}")
        return

    backup = model_py.with_name(model_py.name + BACKUP_SUFFIX)
    if not backup.exists():
        shutil.copy2(model_py, backup)

    updated = text
    for desc, old, new in EDITS:
        count = updated.count(old)
        if count != 1:
            raise RuntimeError(f"Anchor mismatch ({count} hits) for '{desc}' in {model_py}")
        updated = updated.replace(old, new, 1)

    ast.parse(updated, filename=str(model_py))
    model_py.write_text(updated, encoding="utf-8")
    print(f"OK (patched): {model_py}")


def check_patch(vllm_root: Path, src_dir: Path) -> None:
    model_py, nvidia_dir = target_paths(vllm_root)
    text = model_py.read_text(encoding="utf-8")
    if not is_patched(text):
        raise SystemExit(f"FAIL: {model_py} is not patched with {MARKER}")
    ast.parse(text, filename=str(model_py))
    for mod in RUNTIME_MODULES:
        dst = nvidia_dir / mod
        if not dst.is_file():
            raise SystemExit(f"FAIL: missing installed module {dst}")
        if (src_dir / mod).is_file() and dst.read_bytes() != (src_dir / mod).read_bytes():
            raise SystemExit(f"FAIL: installed module {dst} differs from source")
    print(f"CHECK PASS: {model_py} + {RUNTIME_MODULES}")


def revert_patch(vllm_root: Path) -> None:
    model_py, nvidia_dir = target_paths(vllm_root)
    backup = model_py.with_name(model_py.name + BACKUP_SUFFIX)
    if backup.is_file():
        shutil.copy2(backup, model_py)
        backup.unlink()
        print(f"REVERTED: {model_py}")
    for mod in RUNTIME_MODULES:
        dst = nvidia_dir / mod
        if dst.is_file():
            dst.unlink()
            print(f"REMOVED: {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    ap.add_argument("--vllm-root", default=None)
    args = ap.parse_args()

    vllm_root = resolve_vllm_root(args.vllm_root)
    src_dir = Path(__file__).resolve().parent
    if args.apply:
        apply_patch(vllm_root, src_dir)
    elif args.check:
        check_patch(vllm_root, src_dir)
    else:
        revert_patch(vllm_root)


if __name__ == "__main__":
    main()
