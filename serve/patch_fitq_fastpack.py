#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wire fitq_fastpack.py into an installed vLLM 0.35.0 + ToyBox456 FITQ patches.

Two anchored edits to ``vllm/models/deepseek_v41/nvidia/fitq_moe.py`` plus one new
file next to it. The shipped packer body is left untouched: the patched function
returns early through the zero-copy packer for real weights, and falls through to
the shipped code for dummy weights or when ``VLLM_DSV41_FITQ_FASTPACK=0``.

  python3 patch_fitq_fastpack.py --apply      # idempotent
  python3 patch_fitq_fastpack.py --check      # exit 0 if applied and consistent
  python3 patch_fitq_fastpack.py --revert     # restore the pristine file
  python3 patch_fitq_fastpack.py --apply --vllm-root /path/to/site-packages/vllm

The edits are exact-string replacements, each of which must match exactly once; any
other build of the file fails loudly instead of being patched approximately.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path

TARGET = "models/deepseek_v41/nvidia/fitq_moe.py"
RUNTIME_NAME = "fitq_fastpack.py"
BACKUP_SUFFIX = ".orig-fitq-fastpack"
MARKER = "# dsv41-fitq-fastpack: patched"
# sha256 of fitq_moe.py as installed by ToyBox456/vllm-dsv41-fitq@78da0397
# (patches/dsv41_fitq_moe.py) in vllm-dsv41-fitq:0.35.0-sm80 and -sm80-vo1.
PRISTINE_SHA256 = "4657b6b0d82600bbb71f6b9377d0a470fedc3c4e432b0f5feb346ea5b499ca26"

EDITS: list[tuple[str, str, str]] = [
    (
        "loader for the fastpack module",
        "_SHARED_WS: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}\n",
        "_SHARED_WS: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}\n"
        f"_FASTPACK = None  {MARKER}\n"
        "\n"
        "\n"
        "def _fitq_fastpack():\n"
        '    """Load fitq_fastpack.py (installed next to this file) on first use."""\n'
        "    global _FASTPACK\n"
        "    if _FASTPACK is None:\n"
        '        path = Path(__file__).resolve().with_name("fitq_fastpack.py")\n'
        "        spec = importlib.util.spec_from_file_location(\n"
        '            "vllm_dsv41_fitq_fastpack", str(path)\n'
        "        )\n"
        "        assert spec is not None and spec.loader is not None\n"
        "        mod = importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(mod)\n"
        "        _FASTPACK = mod\n"
        "    return _FASTPACK\n",
    ),
    (
        "early return through the zero-copy packer",
        "    fitq_ops = _load_fitq_ops()\n"
        "    manifest = _get_manifest(manifest_path)\n"
        '    l_meta = manifest["layers"][str(layer_idx)]\n',
        "    fitq_ops = _load_fitq_ops()\n"
        "    manifest = _get_manifest(manifest_path)\n"
        '    if not is_dummy and os.environ.get("VLLM_DSV41_FITQ_FASTPACK", "1") != "0":\n'
        "        return _fitq_fastpack().pack_fitq_layer_for_tp_fast(\n"
        "            manifest_path, manifest, layer_idx, tp_rank, tp_size, hidden_size,\n"
        "            intermediate_size_per_partition, device, fitq_ops,\n"
        "        )\n"
        '    l_meta = manifest["layers"][str(layer_idx)]\n',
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
        raise PatchError(f"{root / TARGET} not found: not a vLLM 0.35.0 FITQ tree")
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
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if "_fitq_fastpack" not in funcs:
        raise PatchError("_fitq_fastpack() missing from the patched module")
    pack = funcs.get("_pack_fitq_layer_for_tp")
    if pack is None:
        raise PatchError("_pack_fitq_layer_for_tp() missing from the patched module")
    called = {
        node.func.attr
        for node in ast.walk(pack)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    if "pack_fitq_layer_for_tp_fast" not in called:
        raise PatchError("the packer does not call pack_fitq_layer_for_tp_fast")


def verify_runtime(path: Path) -> None:
    tree = ast.parse(path.read_text())
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "pack_fitq_layer_for_tp_fast" not in names:
        raise PatchError(f"{path} does not define pack_fitq_layer_for_tp_fast")


def apply(root: Path, runtime_src: Path, force: bool = False) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    runtime_dst = target.with_name(RUNTIME_NAME)
    if not runtime_src.is_file():
        raise PatchError(f"{runtime_src} not found (it must sit next to this script)")
    verify_runtime(runtime_src)
    current = target.read_text()
    if is_patched(current):
        verify_patched(current)
        shutil.copyfile(runtime_src, runtime_dst)  # refresh the runtime module
        return "already applied; runtime module refreshed"
    digest = sha256(current.encode())
    if digest != PRISTINE_SHA256 and not force:
        raise PatchError(
            f"{target} has sha256 {digest}, not the ToyBox456 file this patch was written "
            "against. Inspect the difference, then re-run with --force if the anchors "
            "still apply."
        )
    new = patched_source(current)
    verify_patched(new)
    shutil.copyfile(target, backup)
    shutil.copyfile(runtime_src, runtime_dst)
    target.write_text(new)
    return f"applied {len(EDITS)} edits to {target}; backup at {backup.name}"


def check(root: Path, runtime_src: Path) -> str:
    target = root / TARGET
    source = target.read_text()
    if not is_patched(source):
        raise PatchError(f"{target} is not patched")
    verify_patched(source)
    runtime_dst = target.with_name(RUNTIME_NAME)
    if not runtime_dst.is_file():
        raise PatchError(f"{runtime_dst} is missing")
    verify_runtime(runtime_dst)
    if runtime_src.is_file() and runtime_dst.read_bytes() != runtime_src.read_bytes():
        raise PatchError(f"{runtime_dst} differs from {runtime_src}")
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if backup.is_file() and sha256(backup.read_bytes()) != PRISTINE_SHA256:
        raise PatchError(f"{backup} is not the pristine file")
    return f"patched and consistent: {target}"


def revert(root: Path) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    runtime_dst = target.with_name(RUNTIME_NAME)
    if not is_patched(target.read_text()):
        return "not patched; nothing to revert"
    if not backup.is_file():
        raise PatchError(f"{backup} is missing; reinstall the FITQ patches to restore the file")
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
        print(f"patch_fitq_fastpack: ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"patch_fitq_fastpack: {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
