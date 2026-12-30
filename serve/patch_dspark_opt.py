#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent SHA-256-pinned overlay patcher wiring Track 2 DSpark optimizations into vLLM 0.35.0.

Patches ``vllm/models/deepseek_v41/nvidia/dspark.py`` (pinned to exact SHA-256 from
``vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4``) and installs ``dsv41_dspark_opt.py`` as
``vllm/models/deepseek_v41/nvidia/dspark_opt.py``.

When all three env switches are unset or ``0`` (the default):
  - ``VLLM_DSV41_DSPARK_ADAPTIVE_K``
  - ``VLLM_DSV41_DSPARK_CONFIDENCE_MASK``
  - ``VLLM_DSV41_DSPARK_INT8_SHORTLIST``
``dspark_opt.py`` is never even imported and runtime behavior is 100% identical to stock.

Usage:
  python3 patch_dspark_opt.py --apply      # idempotent
  python3 patch_dspark_opt.py --check      # exit 0 iff applied and consistent
  python3 patch_dspark_opt.py --revert     # restore pristine dspark.py and remove runtime
  python3 patch_dspark_opt.py --apply --vllm-root /path/to/site-packages/vllm
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

MARKER = "# dsv41-dspark-opt: patched"
BACKUP_SUFFIX = ".orig-dspark-opt"
TARGET = "models/deepseek_v41/nvidia/dspark.py"
RUNTIME_SRC_NAME = "dsv41_dspark_opt.py"
RUNTIME_DST_REL = "models/deepseek_v41/nvidia/dspark_opt.py"

# Exact pristine SHA-256 of vllm/models/deepseek_v41/nvidia/dspark.py
# in vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4 (vLLM 0.35.0 + ToyBox456 aliased embed/lm_head).
PRISTINE_SHA256 = "61a743bc0514c05e677e4c064f828e195eafcb82b69841154bacdc03753af6c1"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    pristine_sha256: str
    edits: tuple[tuple[str, str, str], ...]


IMPORT_OLD = "from .ops.fused_markov import FusedMarkovSampler\n"
IMPORT_NEW = (
    "from .ops.fused_markov import FusedMarkovSampler\n"
    "\n"
    f"{MARKER}\n"
    "# Optional Track 2 DSpark optimizations (dspark_opt.py, sibling to this file).\n"
    "# Not imported unless one of the VLLM_DSV41_DSPARK_* switches is enabled.\n"
    "import os as _dspark_opt_os\n"
    "\n"
    "_DSV41_DSPARK_OPT = any(\n"
    '    _dspark_opt_os.environ.get(k, "0").strip().lower() in ("1", "true", "yes", "on")\n'
    "    for k in (\n"
    '        "VLLM_DSV41_DSPARK_ADAPTIVE_K",\n'
    '        "VLLM_DSV41_DSPARK_CONFIDENCE_MASK",\n'
    '        "VLLM_DSV41_DSPARK_INT8_SHORTLIST",\n'
    "    )\n"
    ")\n"
    "if _DSV41_DSPARK_OPT:\n"
    "    from . import dspark_opt as _dsv41_dspark_opt\n"
)

INIT_OLD = "        self.set_moe_parameters()\n"
INIT_NEW = (
    "        self.set_moe_parameters()\n"
    "        if _DSV41_DSPARK_OPT:\n"
    "            _dsv41_dspark_opt.attach_dspark_opt(self, vllm_config)\n"
)

SPECIALIZED_OLD = (
    "            self.sample_sequential = build_sharded_markov_sampling(self, fused)\n"
)
SPECIALIZED_NEW = (
    "            self.sample_sequential = build_sharded_markov_sampling(self, fused)\n"
    "        if _DSV41_DSPARK_OPT:\n"
    "            _dsv41_dspark_opt.preserve_dspark_opt_after_specialized_decode(self)\n"
)

LOAD_WEIGHTS_OLD = (
    '        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))\n'
    "        return loaded_params\n"
)
LOAD_WEIGHTS_NEW = (
    "        if _DSV41_DSPARK_OPT:\n"
    "            _dsv41_dspark_opt.on_dspark_weights_loaded(self)\n"
    '        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))\n'
    "        return loaded_params\n"
)

PATCHES: tuple[FilePatch, ...] = (
    FilePatch(
        target=TARGET,
        pristine_sha256=PRISTINE_SHA256,
        edits=(
            ("import env-gated dspark_opt hook", IMPORT_OLD, IMPORT_NEW),
            ("attach Track 2 DSpark opt in __init__", INIT_OLD, INIT_NEW),
            (
                "preserve Track 2 DSpark opt across build_specialized_decode",
                SPECIALIZED_OLD,
                SPECIALIZED_NEW,
            ),
            ("quantize INT8 shortlist weights after load_weights", LOAD_WEIGHTS_OLD, LOAD_WEIGHTS_NEW),
        ),
    ),
)

RUNTIME_FILES: tuple[tuple[str, str], ...] = ((RUNTIME_SRC_NAME, RUNTIME_DST_REL),)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit)
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations)))
    probe = root / TARGET
    if not probe.is_file():
        raise PatchError(f"{probe} not found: not a vLLM 0.35.0 DeepSeek-V4.1 tree")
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


def apply(root: Path, src_dir: Path, force: bool = False) -> list[str]:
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
        digest = sha256_bytes(current.encode("utf-8"))
        if digest != patch.pristine_sha256 and not force:
            raise PatchError(
                f"{target} has sha256 {digest}, expected pristine {patch.pristine_sha256}; "
                "refusing to patch (pass --force to try exact anchors anyway)"
            )
        plan.append((patch, target, patched_source(patch, current)))

    runtime_sources: list[tuple[Path, Path]] = []
    for src_name, dst_rel in RUNTIME_FILES:
        src_path = src_dir / src_name
        if not src_path.is_file():
            raise PatchError(f"runtime source file missing: {src_path}")
        ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        runtime_sources.append((src_path, root / dst_rel))

    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target}: already patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            shutil.copyfile(target, backup)
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: patched ({len(patch.edits)} edits)")

    for src_path, dst_path in runtime_sources:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        staged = dst_path.with_name(dst_path.name + f".installing.{os.getpid()}")
        shutil.copyfile(src_path, staged)
        os.replace(staged, dst_path)
        notes.append(f"{dst_path.relative_to(root)}: installed")

    return notes


def check(root: Path, src_dir: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        source = target.read_text(encoding="utf-8")
        verify_patched(patch, source)
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if (
            not force
            and backup.is_file()
            and sha256_bytes(backup.read_bytes()) != patch.pristine_sha256
        ):
            raise PatchError(
                f"{backup} sha256 does not match pristine {patch.pristine_sha256}"
            )
        notes.append(f"{patch.target}: ok")

    for src_name, dst_rel in RUNTIME_FILES:
        dst_path = root / dst_rel
        if not dst_path.is_file():
            raise PatchError(f"installed runtime file missing: {dst_path}")
        ast.parse(dst_path.read_text(encoding="utf-8"), filename=str(dst_path))
        src_path = src_dir / src_name
        if src_path.is_file() and src_path.read_bytes() != dst_path.read_bytes():
            raise PatchError(f"{dst_path} differs from {src_path}")
        notes.append(f"{dst_rel}: ok")

    return notes


def revert(root: Path, force: bool = False) -> list[str]:
    notes: list[str] = []
    for patch in PATCHES:
        target = root / patch.target
        source = target.read_text(encoding="utf-8")
        if MARKER not in source:
            notes.append(f"{patch.target}: not patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            raise PatchError(f"{backup} missing; cannot revert {target}")
        if not force and sha256_bytes(backup.read_bytes()) != patch.pristine_sha256:
            raise PatchError(f"{backup} is not pristine; refusing to restore")
        shutil.copyfile(backup, target)
        backup.unlink()
        notes.append(f"{patch.target}: restored")

    for _src_name, dst_rel in RUNTIME_FILES:
        dst_path = root / dst_rel
        if dst_path.is_file():
            dst_path.unlink()
            notes.append(f"{dst_rel}: removed")

    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of installed vllm package directory")
    parser.add_argument(
        "--src-dir",
        help=f"directory containing {RUNTIME_SRC_NAME} (default: next to script)",
    )
    parser.add_argument(
        "--force", action="store_true", help="skip pristine sha256 verification"
    )
    args = parser.parse_args(argv)

    src_dir = Path(args.src_dir).resolve() if args.src_dir else Path(__file__).resolve().parent
    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            notes = apply(root, src_dir, force=args.force)
        elif args.check:
            notes = check(root, src_dir, force=args.force)
        else:
            notes = revert(root, force=args.force)
    except PatchError as exc:
        print(f"patch_dspark_opt: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_dspark_opt: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
