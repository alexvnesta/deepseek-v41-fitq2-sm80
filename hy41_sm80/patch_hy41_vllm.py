#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent backport patcher for Hy4.1-Flash + DFly 2.1 + SM80 fixes on vLLM v0.36.0.

Applies four filtered upstream vLLM unified diffs cleanly (zero fuzz, AST-verified):
  1. PR #77374 (commit a8a0566cc6, 7 production files):
       - vllm/models/hy_v4/nvidia/dfly.py
       - vllm/models/hy_v4/dfly_config.py
       - vllm/models/hy_v4/common/dfly_speculator.py
       - vllm/models/hy_v4_flash/common/model.py
       - vllm/models/hy_v4_flash/dfly_config.py
       - vllm/v1/worker/gpu/spec_decode/dfly/config.py
       - vllm/v1/worker/gpu/spec_decode/speculator.py
  2. PR #73388 (null block 0 KV corruption guard):
       - vllm/v1/attention/backends/mla/compressor_utils.py
  3. PR #74126 (unpooled CUDA streams outside PyTorch's 32-stream pool):
       - vllm/utils/torch_utils.py
       - vllm/v1/attention/backends/mla/index_group.py
  4. PR #74588 (reject NaN draft logits in speculative rejection sampling):
       - vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py

Usage:
  python3 hy41_sm80/patch_hy41_vllm.py --apply
  python3 hy41_sm80/patch_hy41_vllm.py --check
  python3 hy41_sm80/patch_hy41_vllm.py --revert
  python3 hy41_sm80/patch_hy41_vllm.py --apply --vllm-root /path/to/site-packages/vllm
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH_DIR = HERE / "patches"
BACKUP_SUFFIX = ".orig-hy41"

PATCH_FILES: tuple[tuple[str, str], ...] = (
    ("#77374", "pr77374_hy41_dfly21.patch"),
    ("#73388", "pr73388_null_block_guard.patch"),
    ("#74126", "pr74126_unpooled_streams.patch"),
    ("#74588", "pr74588_nan_draft_logits.patch"),
    ("hy41-pp-split", "hy41_pp_decode_split.patch"),
)


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]


@dataclass(frozen=True)
class FileDiff:
    pr: str
    rel_path: str  # relative to vllm/ package root (without leading "vllm/")
    hunks: tuple[Hunk, ...]


def _parse_unified_diff(pr: str, text: str) -> list[FileDiff]:
    chunks = re.split(r"(?=^diff --git )", text, flags=re.M)
    diffs: list[FileDiff] = []
    for chunk in chunks:
        if not chunk.startswith("diff --git "):
            continue
        lines = chunk.splitlines(keepends=True)
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", lines[0])
        if not m:
            raise PatchError(f"{pr}: malformed diff header: {lines[0]!r}")
        b_path = m.group(2)
        if not b_path.startswith("vllm/"):
            raise PatchError(f"{pr}: unexpected non-vllm path in patch: {b_path}")
        rel_path = b_path[len("vllm/") :]

        hunks: list[Hunk] = []
        i = 1
        while i < len(lines):
            hm = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
            if not hm:
                i += 1
                continue
            old_start = int(hm.group(1))
            old_count = int(hm.group(2)) if hm.group(2) is not None else 1
            new_start = int(hm.group(3))
            new_count = int(hm.group(4)) if hm.group(4) is not None else 1
            i += 1
            old_l: list[str] = []
            new_l: list[str] = []
            while i < len(lines) and not lines[i].startswith("@@ ") and not lines[i].startswith("diff --git "):
                line = lines[i]
                if line.startswith("\\ No newline at end of file"):
                    i += 1
                    continue
                prefix = line[0]
                payload = line[1:]
                if prefix == " ":
                    old_l.append(payload)
                    new_l.append(payload)
                elif prefix == "-":
                    old_l.append(payload)
                elif prefix == "+":
                    new_l.append(payload)
                else:
                    raise PatchError(f"{pr} {rel_path}: unexpected hunk line {line!r}")
                i += 1
            if len(old_l) != old_count or len(new_l) != new_count:
                raise PatchError(
                    f"{pr} {rel_path}: hunk count mismatch "
                    f"(-{old_count}/+{new_count} vs parsed -{len(old_l)}/+{len(new_l)})"
                )
            hunks.append(
                Hunk(
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    old_lines=tuple(old_l),
                    new_lines=tuple(new_l),
                )
            )
        diffs.append(FileDiff(pr=pr, rel_path=rel_path, hunks=tuple(hunks)))
    return diffs


def _find_subseq(haystack: list[str], needle: tuple[str, ...], hint_idx: int) -> list[int]:
    n = len(needle)
    if n == 0:
        return [max(0, min(hint_idx, len(haystack)))]
    needle_list = list(needle)
    if 0 <= hint_idx <= len(haystack) - n and haystack[hint_idx : hint_idx + n] == needle_list:
        return [hint_idx]
    matches: list[int] = []
    for idx in range(0, len(haystack) - n + 1):
        if haystack[idx : idx + n] == needle_list:
            matches.append(idx)
    return matches


def _apply_hunks(
    file_lines: list[str], diff: FileDiff
) -> tuple[list[str], str]:
    """Return (new_lines, status) where status in {'applied', 'already_applied'}."""
    # First check if all hunks are already cleanly in the post-patch state.
    already_all = True
    offset = 0
    for h in diff.hunks:
        hint = max(0, h.new_start - 1)
        m_new = _find_subseq(file_lines, h.new_lines, hint)
        m_old = _find_subseq(file_lines, h.old_lines, max(0, h.old_start - 1))
        if not m_new or (m_old and h.old_lines != h.new_lines):
            already_all = False
            break
    if already_all:
        return file_lines, "already_applied"

    out = list(file_lines)
    delta = 0
    for idx_h, h in enumerate(diff.hunks, start=1):
        hint = max(0, h.old_start - 1 + delta)
        matches = _find_subseq(out, h.old_lines, hint)
        if len(matches) == 0:
            raise PatchError(
                f"{diff.pr} vllm/{diff.rel_path} hunk #{idx_h} "
                f"(@@ -{h.old_start},{h.old_count} +{h.new_start},{h.new_count} @@): "
                "context not found (0 matches)"
            )
        if len(matches) > 1:
            # Prefer exact proximity to hint if uniquely closest
            matches_sorted = sorted(matches, key=lambda pos: abs(pos - hint))
            if abs(matches_sorted[0] - hint) == abs(matches_sorted[1] - hint):
                raise PatchError(
                    f"{diff.pr} vllm/{diff.rel_path} hunk #{idx_h}: "
                    f"ambiguous context ({len(matches)} matches at {matches})"
                )
            pos = matches_sorted[0]
        else:
            pos = matches[0]
        out[pos : pos + len(h.old_lines)] = list(h.new_lines)
        delta += len(h.new_lines) - len(h.old_lines)

    return out, "applied"


def _resolve_vllm_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_dir():
            raise PatchError(f"--vllm-root does not exist: {p}")
        return p
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise PatchError("Could not locate installed `vllm` package; pass --vllm-root")
    return Path(spec.origin).resolve().parent


def _load_all_diffs() -> list[FileDiff]:
    all_diffs: list[FileDiff] = []
    for pr, fname in PATCH_FILES:
        path = PATCH_DIR / fname
        if not path.is_file():
            raise PatchError(f"Missing patch file: {path}")
        all_diffs.extend(_parse_unified_diff(pr, path.read_text(encoding="utf-8")))
    return all_diffs


def cmd_apply(vllm_root: Path) -> None:
    diffs = _load_all_diffs()
    # Validate all hunks in-memory first so partial writes never occur.
    staged: list[tuple[FileDiff, Path, str, str]] = []
    for diff in diffs:
        target = vllm_root / diff.rel_path
        if not target.is_file():
            raise PatchError(f"{diff.pr}: target file missing: {target}")
        raw = target.read_text(encoding="utf-8")
        new_lines, status = _apply_hunks(raw.splitlines(keepends=True), diff)
        new_text = "".join(new_lines)
        try:
            ast.parse(new_text, filename=str(target))
        except SyntaxError as exc:
            raise PatchError(f"{diff.pr} vllm/{diff.rel_path}: AST syntax error after patch: {exc}") from exc
        staged.append((diff, target, new_text, status))

    for diff, target, new_text, status in staged:
        if status == "already_applied":
            print(f"[SKIP] {diff.pr} vllm/{diff.rel_path} (already applied)")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.exists():
            shutil.copy2(target, backup)
        target.write_text(new_text, encoding="utf-8")
        print(f"[OK]   {diff.pr} vllm/{diff.rel_path} ({len(diff.hunks)} hunks applied)")


def cmd_check(vllm_root: Path) -> None:
    diffs = _load_all_diffs()
    ok = True
    for diff in diffs:
        target = vllm_root / diff.rel_path
        if not target.is_file():
            print(f"[FAIL] {diff.pr} vllm/{diff.rel_path}: missing", file=sys.stderr)
            ok = False
            continue
        raw = target.read_text(encoding="utf-8")
        try:
            ast.parse(raw, filename=str(target))
        except SyntaxError as exc:
            print(f"[FAIL] {diff.pr} vllm/{diff.rel_path}: syntax error: {exc}", file=sys.stderr)
            ok = False
            continue
        lines = raw.splitlines(keepends=True)
        for idx_h, h in enumerate(diff.hunks, start=1):
            if not _find_subseq(lines, h.new_lines, max(0, h.new_start - 1)):
                print(
                    f"[FAIL] {diff.pr} vllm/{diff.rel_path}: hunk #{idx_h} not present",
                    file=sys.stderr,
                )
                ok = False
                break
        else:
            print(f"[PASS] {diff.pr} vllm/{diff.rel_path} ({len(diff.hunks)} hunks verified)")
    if not ok:
        raise PatchError("One or more patches failed verification")


def cmd_revert(vllm_root: Path) -> None:
    diffs = _load_all_diffs()
    for diff in diffs:
        target = vllm_root / diff.rel_path
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if backup.is_file():
            shutil.move(str(backup), str(target))
            print(f"[REVERT] vllm/{diff.rel_path}")
        else:
            print(f"[SKIP]   vllm/{diff.rel_path} (no backup)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Backport Hy4.1-Flash + DFly 2.1 + SM80 fixes onto vLLM v0.36.0")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true", help="Apply patches idempotently")
    mode.add_argument("--check", action="store_true", help="Verify all patches are applied cleanly")
    mode.add_argument("--revert", action="store_true", help="Revert patched files from backups")
    ap.add_argument("--vllm-root", default=None, help="Explicit path to vllm package directory")
    args = ap.parse_args()

    vllm_root = _resolve_vllm_root(args.vllm_root)
    if args.apply:
        cmd_apply(vllm_root)
    elif args.check:
        cmd_check(vllm_root)
    elif args.revert:
        cmd_revert(vllm_root)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
