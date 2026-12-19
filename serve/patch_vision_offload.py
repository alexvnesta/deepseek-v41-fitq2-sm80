#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wire dsv41_vision_offload.py into an installed vLLM 0.35.0 (DeepSeek-V4.1, NVIDIA).

Three anchored edits to ``vllm/models/deepseek_v41/nvidia/vl_model.py`` plus one new
file next to it. Nothing changes at runtime unless ``VLLM_DSV41_OFFLOAD_VISION_EMBED=1``.

  python3 patch_vision_offload.py --apply      # idempotent
  python3 patch_vision_offload.py --check      # exit 0 if applied and consistent
  python3 patch_vision_offload.py --revert     # restore the pristine file
  python3 patch_vision_offload.py --apply --vllm-root /path/to/site-packages/vllm

The edits are exact-string replacements, each of which must match exactly once; any
other vLLM build fails loudly instead of being patched approximately.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path

TARGET = "models/deepseek_v41/nvidia/vl_model.py"
RUNTIME_NAME = "dsv41_vision_offload.py"
BACKUP_SUFFIX = ".orig-vision-offload"
MARKER = "# dsv41-vision-offload: patched"
# sha256 of vl_model.py as shipped in vllm/vllm-openai:v0.35.0 (and unchanged by
# the 13 ToyBox456/vllm-dsv41-fitq patches). Other contents are refused unless
# --force is given; the anchors below must still match exactly once.
PRISTINE_SHA256 = "371095fc38d5139b3344d8d82f55ebef98f7e4b36b159634cf751750109751ba"

EDITS: list[tuple[str, str, str]] = [
    (
        "import",
        "from ..decoder_replay_layers import DecoderReplayLayers\n",
        "from ..decoder_replay_layers import DecoderReplayLayers\n"
        f"from . import dsv41_vision_offload as _vision_offload  {MARKER}\n",
    ),
    (
        "construct tower on the CPU when offloading",
        "            self.vision = DeepseekV4ViT(config)\n"
        "            self.aligner = DeepseekV4Aligner(config)\n",
        "            with _vision_offload.construction_device(vllm_config):\n"
        "                self.vision = DeepseekV4ViT(config)\n"
        "                self.aligner = DeepseekV4Aligner(config)\n",
    ),
    (
        "install after the checkpoint is loaded",
        "        loader = AutoWeightsLoader(self)\n"
        "        return loader.load_weights(self.hf_to_vllm_mapper.apply(weights))\n",
        "        loader = AutoWeightsLoader(self)\n"
        "        loaded = loader.load_weights(self.hf_to_vllm_mapper.apply(weights))\n"
        "        _vision_offload.install(self)\n"
        "        return loaded\n",
    ),
]


class PatchError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit)
    else:
        spec = importlib.util.find_spec("vllm")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations)))
    if not (root / TARGET).is_file():
        raise PatchError(f"{root / TARGET} not found: not a vLLM 0.35.0 DeepSeek-V4.1 tree")
    return root


def patched_source(source: str) -> str:
    """Apply every edit to pristine source; raise if an anchor is missing or ambiguous."""
    for label, old, new in EDITS:
        count = source.count(old)
        if count != 1:
            raise PatchError(f"anchor for '{label}' matched {count} times, expected exactly 1")
        source = source.replace(old, new)
    ast.parse(source)
    return source


def is_patched(source: str) -> bool:
    return MARKER in source


def verify_patched(source: str) -> None:
    """Structural check of a patched file (used by --check and after --apply)."""
    for label, _old, new in EDITS:
        if source.count(new) != 1:
            raise PatchError(f"patched text for '{label}' not present exactly once")
    tree = ast.parse(source)
    calls = {
        f"{node.func.value.id}.{node.func.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
    }
    for needed in ("_vision_offload.construction_device", "_vision_offload.install"):
        if needed not in calls:
            raise PatchError(f"call to {needed} missing from the patched module")


def apply(root: Path, runtime_src: Path, force: bool = False) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    runtime_dst = target.with_name(RUNTIME_NAME)
    if not runtime_src.is_file():
        raise PatchError(f"{runtime_src} not found (it must sit next to this script)")
    current = target.read_text()
    if is_patched(current):
        verify_patched(current)
        shutil.copyfile(runtime_src, runtime_dst)  # refresh the runtime module
        return "already applied; runtime module refreshed"
    digest = sha256(current.encode())
    if digest != PRISTINE_SHA256 and not force:
        raise PatchError(
            f"{target} has sha256 {digest}, not the v0.35.0 file this patch was written "
            "against. Inspect the difference, then re-run with --force if the anchors "
            "still apply."
        )
    new = patched_source(current)
    verify_patched(new)
    shutil.copyfile(target, backup)
    shutil.copyfile(runtime_src, runtime_dst)
    target.write_text(new)
    return f"applied 3 edits to {target}; backup at {backup.name}"


def check(root: Path, runtime_src: Path) -> str:
    target = root / TARGET
    source = target.read_text()
    if not is_patched(source):
        raise PatchError(f"{target} is not patched")
    verify_patched(source)
    runtime_dst = target.with_name(RUNTIME_NAME)
    if not runtime_dst.is_file():
        raise PatchError(f"{runtime_dst} is missing")
    ast.parse(runtime_dst.read_text())
    if runtime_src.is_file() and runtime_dst.read_bytes() != runtime_src.read_bytes():
        raise PatchError(f"{runtime_dst} differs from {runtime_src}")
    return f"patched and consistent: {target}"


def revert(root: Path) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    runtime_dst = target.with_name(RUNTIME_NAME)
    if not is_patched(target.read_text()):
        return "not patched; nothing to revert"
    if not backup.is_file():
        raise PatchError(f"{backup} is missing; reinstall vLLM to restore the file")
    shutil.copyfile(backup, target)
    backup.unlink()
    runtime_dst.unlink(missing_ok=True)
    return f"reverted {target}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of the installed vllm package directory")
    parser.add_argument(
        "--runtime", help=f"path of {RUNTIME_NAME} (default: next to this script)"
    )
    parser.add_argument("--force", action="store_true", help="skip the pristine-hash check")
    args = parser.parse_args(argv)
    runtime_src = Path(args.runtime) if args.runtime else Path(__file__).with_name(RUNTIME_NAME)
    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            message = apply(root, runtime_src, force=args.force)
        elif args.check:
            message = check(root, runtime_src)
        else:
            message = revert(root)
    except PatchError as exc:
        print(f"patch_vision_offload: ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"patch_vision_offload: {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
