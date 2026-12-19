#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Add a scale for the torch-reservation-growth holdback of the extensible KV cache.

vLLM 0.35.0 sizes the GPU KV cache after warmup as

    KV = min(requested - non_kv_used, headroom - margin) - max(peak, growth)

where ``peak`` is the allocated transient peak and ``growth`` is how far torch's
*reserved* memory grew during the sizing steps (allocated peak plus allocator
fragmentation). On this stack growth (1.28 GiB) exceeds peak (0.96 GiB), so 0.32 GiB
per GPU is withheld for fragmentation on top of the 1 GiB margin. This patch scales
the growth term, in the spirit of the open upstream PR vllm-project/vllm#73419:

    KV = ... - max(peak, growth * VLLM_EXTENSIBLE_KV_CACHE_TORCH_RESERVE_SCALE)

The default scale is 1.0, which is byte-for-byte the stock arithmetic. Values are
clamped to [0, 1]; the allocated peak and the margin are never reduced.

Three anchored edits to ``vllm/v1/worker/extensible_kv_cache.py``; no new files.

  python3 patch_kv_reserve_scale.py --apply      # idempotent
  python3 patch_kv_reserve_scale.py --check      # exit 0 if applied and consistent
  python3 patch_kv_reserve_scale.py --revert     # restore the pristine file
  python3 patch_kv_reserve_scale.py --apply --vllm-root /path/to/site-packages/vllm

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

TARGET = "v1/worker/extensible_kv_cache.py"
BACKUP_SUFFIX = ".orig-kv-reserve-scale"
MARKER = "# kv-reserve-scale: patched"
ENV_NAME = "VLLM_EXTENSIBLE_KV_CACHE_TORCH_RESERVE_SCALE"
# sha256 of extensible_kv_cache.py in vllm/vllm-openai:v0.35.0 (unchanged by the
# ToyBox456 FITQ patches and by the other overlay patches in this directory).
PRISTINE_SHA256 = "71d2d3303c95ac54dfc462f5f5ed008ad4425f98f19a26a4d1f60c8093174b83"

EDITS: list[tuple[str, str, str]] = [
    (
        "scale helper",
        "KV_CACHE_WARMUP_RESERVE_FRACTION = 0.1\n",
        "KV_CACHE_WARMUP_RESERVE_FRACTION = 0.1\n"
        "\n"
        "\n"
        f"def _torch_reserve_scale() -> float:  {MARKER}\n"
        '    """Share of the measured torch reservation growth kept out of the KV\n'
        "    cache (1.0 = stock behavior). The allocated transient peak and the\n"
        '    sizing margin are kept in full regardless."""\n'
        "    import os\n"
        "\n"
        f'    raw = os.environ.get("{ENV_NAME}", "").strip()\n'
        "    if not raw:\n"
        "        return 1.0\n"
        "    return min(max(float(raw), 0.0), 1.0)\n",
    ),
    (
        "scaled holdback in measure_kv_cache_bytes",
        "    available -= max(transient_peak_bytes, torch_reserve_growth_bytes)\n",
        "    available -= max(\n"
        "        transient_peak_bytes,\n"
        "        int(torch_reserve_growth_bytes * _torch_reserve_scale()),\n"
        "    )\n",
    ),
    (
        "report the scaled holdback",
        "        format_gib(max(transient_peak, kv_cache.torch_reserve_growth_bytes)),\n",
        "        format_gib(\n"
        "            max(\n"
        "                transient_peak,\n"
        "                int(kv_cache.torch_reserve_growth_bytes * _torch_reserve_scale()),\n"
        "            )\n"
        "        ),\n",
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
        raise PatchError(f"{root / TARGET} not found: not a vLLM 0.35.0 tree")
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
    for name in ("_torch_reserve_scale", "measure_kv_cache_bytes", "measure_kv_cache_blocks"):
        if name not in funcs:
            raise PatchError(f"{name}() missing from the patched module")
        if name == "_torch_reserve_scale":
            continue
        called = {
            node.func.id
            for node in ast.walk(funcs[name])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        if "_torch_reserve_scale" not in called:
            raise PatchError(f"{name}() does not use _torch_reserve_scale()")


def apply(root: Path, force: bool = False) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    current = target.read_text()
    if is_patched(current):
        verify_patched(current)
        return "already applied"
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
    target.write_text(new)
    return f"applied {len(EDITS)} edits to {target}; backup at {backup.name}"


def check(root: Path) -> str:
    target = root / TARGET
    source = target.read_text()
    if not is_patched(source):
        raise PatchError(f"{target} is not patched")
    verify_patched(source)
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if backup.is_file() and sha256(backup.read_bytes()) != PRISTINE_SHA256:
        raise PatchError(f"{backup} is not the pristine file")
    return f"patched and consistent: {target}"


def revert(root: Path) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if not is_patched(target.read_text()):
        return "not patched; nothing to revert"
    if not backup.is_file():
        raise PatchError(f"{backup} is missing; reinstall vLLM to restore the file")
    shutil.copyfile(backup, target)
    backup.unlink()
    return f"reverted {target}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of the installed vllm package directory")
    parser.add_argument("--force", action="store_true", help="skip the pristine-hash check")
    args = parser.parse_args(argv)
    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            message = apply(root, force=args.force)
        elif args.check:
            message = check(root)
        else:
            message = revert(root)
    except PatchError as exc:
        print(f"patch_kv_reserve_scale: ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"patch_kv_reserve_scale: {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
