# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Shared machinery for the sha256-pinned overlay patches of the `-sw3` image.

A patch is a list of `FilePatch` (exact-string edits to one installed vLLM file, pinned to
the sha256 of the file they were written against) plus optional `RuntimeFile`s copied into
the package. Every anchor must match exactly once; any other build of a file fails loudly
instead of being patched approximately. Each patch script exposes the same commands:

  python3 patch_<name>.py --apply      # idempotent
  python3 patch_<name>.py --check      # exit 0 if applied and consistent
  python3 patch_<name>.py --revert     # restore the pristine files, remove runtime files
  python3 patch_<name>.py --apply --vllm-root /path/to/site-packages/vllm
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str                       # path relative to the vllm package
    pristine_sha256: str
    edits: Sequence[tuple[str, str, str]]   # (label, old text, new text)
    marker: str                       # a string that only the patched file contains
    backup_suffix: str


@dataclass(frozen=True)
class RuntimeFile:
    source: Path                      # file to install (may be built by `prepare`)
    dest: str                         # path relative to the vllm package


@dataclass
class Overlay:
    name: str
    patches: Sequence[FilePatch]
    runtime: Sequence[RuntimeFile] = field(default_factory=tuple)
    prepare: Callable[[], None] | None = None      # builds runtime files before --apply
    verify: Callable[[Path], None] | None = None   # extra checks after --apply / in --check


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_vllm_root(explicit: str | None, probe: str) -> Path:
    if explicit:
        root = Path(explicit)
    else:
        spec = importlib.util.find_spec("vllm")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations)))
    if not (root / probe).is_file():
        raise PatchError(f"{root / probe} not found: not the vLLM 0.35.0 tree this patch targets")
    return root


def patched_source(patch: FilePatch, source: str) -> str:
    for label, old, new in patch.edits:
        count = source.count(old)
        if count != 1:
            raise PatchError(f"{patch.target}: anchor for '{label}' matched {count} times, expected exactly 1")
        source = source.replace(old, new)
    if patch.target.endswith(".py"):
        ast.parse(source)
    if patch.marker not in source:
        raise PatchError(f"{patch.target}: marker missing after patching")
    return source


def verify_patched(patch: FilePatch, source: str) -> None:
    for label, _old, new in patch.edits:
        if source.count(new) != 1:
            raise PatchError(f"{patch.target}: patched text for '{label}' not present exactly once")
    if patch.target.endswith(".py"):
        ast.parse(source)


def apply(overlay: Overlay, root: Path, force: bool = False) -> list[str]:
    notes = []
    # Validate everything before writing anything.
    plan: list[tuple[FilePatch, Path, str | None]] = []
    for patch in overlay.patches:
        target = root / patch.target
        current = target.read_text(encoding="utf-8")
        if patch.marker in current:
            verify_patched(patch, current)
            plan.append((patch, target, None))
            continue
        digest = sha256(current.encode("utf-8"))
        if digest != patch.pristine_sha256 and not force:
            raise PatchError(
                f"{target} has sha256 {digest}, not the file this patch was written against "
                f"({patch.pristine_sha256}); refusing to patch (use --force to try the anchors anyway)"
            )
        plan.append((patch, target, patched_source(patch, current)))
    if overlay.prepare is not None:
        overlay.prepare()
    for item in overlay.runtime:
        if not item.source.is_file():
            raise PatchError(f"runtime file {item.source} is missing")
    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target}: already patched")
            continue
        shutil.copyfile(target, target.with_name(target.name + patch.backup_suffix))
        target.write_text(new_source, encoding="utf-8")
        notes.append(f"{patch.target}: patched")
    for item in overlay.runtime:
        dest = root / item.dest
        # A new file moved into place, never a rewrite of the old one: a process that has
        # the old shared library mapped keeps its copy instead of crashing on changed pages.
        staged = dest.with_name(dest.name + ".installing")
        shutil.copyfile(item.source, staged)
        os.replace(staged, dest)
        notes.append(f"{item.dest}: installed")
    if overlay.verify is not None:
        overlay.verify(root)
    return notes


def check(overlay: Overlay, root: Path) -> list[str]:
    notes = []
    for patch in overlay.patches:
        target = root / patch.target
        source = target.read_text(encoding="utf-8")
        if patch.marker not in source:
            raise PatchError(f"{target} is not patched")
        verify_patched(patch, source)
        backup = target.with_name(target.name + patch.backup_suffix)
        if backup.is_file() and sha256(backup.read_bytes()) != patch.pristine_sha256:
            raise PatchError(f"{backup} is not the pristine file")
        notes.append(f"{patch.target}: ok")
    for item in overlay.runtime:
        dest = root / item.dest
        if not dest.is_file():
            raise PatchError(f"{dest} is missing")
        if item.source.is_file() and item.source.read_bytes() != dest.read_bytes():
            raise PatchError(f"{dest} differs from {item.source}")
        notes.append(f"{item.dest}: ok")
    if overlay.verify is not None:
        overlay.verify(root)
    return notes


def revert(overlay: Overlay, root: Path) -> list[str]:
    notes = []
    for patch in overlay.patches:
        target = root / patch.target
        source = target.read_text(encoding="utf-8")
        if patch.marker not in source:
            notes.append(f"{patch.target}: not patched")
            continue
        backup = target.with_name(target.name + patch.backup_suffix)
        if not backup.is_file():
            raise PatchError(f"{backup} is missing; reinstall the image layer to restore the file")
        if sha256(backup.read_bytes()) != patch.pristine_sha256:
            raise PatchError(f"{backup} is not the pristine file; not restoring it")
        shutil.copyfile(backup, target)
        backup.unlink()
        notes.append(f"{patch.target}: restored")
    for item in overlay.runtime:
        dest = root / item.dest
        if dest.is_file():
            dest.unlink()
            notes.append(f"{item.dest}: removed")
    return notes


def main(overlay: Overlay, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"overlay patch: {overlay.name}")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of the installed vllm package directory")
    parser.add_argument("--force", action="store_true", help="apply to a file with another sha256")
    args = parser.parse_args(argv)
    try:
        root = find_vllm_root(args.vllm_root, overlay.patches[0].target)
        if args.apply:
            notes = apply(overlay, root, force=args.force)
        elif args.check:
            notes = check(overlay, root)
        else:
            notes = revert(overlay, root)
    except PatchError as exc:
        print(f"{overlay.name}: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"{overlay.name}: {note}")
    return 0
