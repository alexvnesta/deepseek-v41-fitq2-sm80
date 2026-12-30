#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher wiring Track 4 Engram WKV opts & Hybrid PLD into vLLM 0.35.0.

All runtime features default OFF (unset / ``0``) so applying this overlay keeps the
shipped vLLM 0.35.0 + FITQ 2.0 execution path byte-identical until explicitly enabled:
  - ``VLLM_DSV41_ENGRAM_WKV_COMPACT=1``
  - ``VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL=1``
  - ``VLLM_DSV41_ENGRAM_EARLY_GATHER=1``
  - ``VLLM_DSV41_PLD_ENABLED=1``

Patched vLLM 0.35.0 files (SHA-256 pinned to BOTH post-FITQ2+SM80-fixes live image
AND pristine ``vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4``; disjoint from ``patch_fitq2_vllm.py``
and ``patch_vllm_sm80_fixes.py``):
  1. ``models/deepseek_v41/common/engram.py``:
     Route ``Engram.forward`` through ``_track4_project_kv`` when adopted and skip
     ``_gather_columns`` when ``kv`` is already full-width (replicated prefill).
  2. ``models/deepseek_v41/nvidia/model.py``:
     Adopt enabled Track 4 Engram WKV opts at the end of ``DeepseekV4Model.__init__``
     and invoke ``_engram_early_prefetch.maybe_launch(idx, ...)`` inside
     ``DeepseekV4Model._run_layers`` (triggers layer 1 before layer 0, layer 14 before
     layer 12).
  3. ``models/deepseek_v41/nvidia/dspark.py``:
     Attach optional ``HybridPLDDrafter`` (when ``VLLM_DSV41_PLD_ENABLED=1``) to
     ``DSparkDeepseekV4ForCausalLM`` and expose ``try_pld_draft``,
     ``observe_pld_verification``, and ``finish_pld_requests`` hooks.

Installed runtime modules inside ``vllm/models/deepseek_v41/``:
  - ``common/dsv41_engram_wkv_opt.py`` (from ``dsv41_engram_wkv_opt.py``)
  - ``nvidia/dsv41_pld_drafter.py`` (from ``dsv41_pld_drafter.py``)

Usage:
  python3 patch_track4_engram_pld.py --apply      # idempotent
  python3 patch_track4_engram_pld.py --check      # exit 0 iff applied and consistent
  python3 patch_track4_engram_pld.py --revert     # restore pre-patch files & remove runtime
  python3 patch_track4_engram_pld.py --apply --vllm-root /path/to/site-packages/vllm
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

MARKER = "# dsv41-track4-engram-pld: patched"
BACKUP_SUFFIX = ".orig-track4-engram-pld"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    expected_sha256s: tuple[str, ...]
    edits: tuple[tuple[str, str, str], ...]


# Accepted pre-patch SHA-256 digests:
#   - Live vllm-dsv41-fitq2:0.35.0-sm80-dev (after patch_fitq2_vllm.py + patch_vllm_sm80_fixes.py)
#   - Pristine vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4 (before those overlays)
PATCHES: tuple[FilePatch, ...] = (
    # ------------------------------------------------------------------
    # 1. models/deepseek_v41/common/engram.py
    # ------------------------------------------------------------------
    FilePatch(
        target="models/deepseek_v41/common/engram.py",
        expected_sha256s=(
            "141370ee2c937709d53086e891ba691366484214d23ae6786993c54112706de9",  # post-sm80-fixes
            "b2413386eb419a0ef1e7ca1858f615a93c22d2e5cdd9b14cf1c1651bc6c491f7",  # pristine -sw4
        ),
        edits=(
            (
                "dispatch Engram.forward through Track 4 _track4_project_kv and guard column gather",
                "        if self._batch is not None:\n"
                "            kv = self.wkv(self._batch.wkv_input(self, hash_ids.shape[0]))\n"
                "        else:\n"
                "            kv = self.wkv(self.embed(hash_ids).flatten(-2))\n"
                "        if self._gather_columns is not None:\n"
                "            kv = self._gather_columns(kv)\n",
                f"        _track4_proj = getattr(self, \"_track4_project_kv\", None)  {MARKER}\n"
                "        if _track4_proj is not None:\n"
                "            kv = _track4_proj(hash_ids, token_mask)\n"
                "        elif self._batch is not None:\n"
                "            kv = self.wkv(self._batch.wkv_input(self, hash_ids.shape[0]))\n"
                "        else:\n"
                "            kv = self.wkv(self.embed(hash_ids).flatten(-2))\n"
                "        if self._gather_columns is not None and kv.shape[-1] < self.dim * (self.hc_mult + 1):\n"
                "            kv = self._gather_columns(kv)\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 2. models/deepseek_v41/nvidia/model.py
    # ------------------------------------------------------------------
    FilePatch(
        target="models/deepseek_v41/nvidia/model.py",
        expected_sha256s=(
            "7e6fe7ee4de5328c4a82e851a579dc6fe55405195243cea402c9650f5390a834",  # post-fitq2
            "90499f27b6d4b1ae445eff3ac5c0c8a26fa66cb1a40033eeb6a619e540ce0243",  # pristine -sw4
        ),
        edits=(
            (
                "adopt Track 4 Engram WKV opts in DeepseekV4Model.__init__",
                "        if self.column_gathers:\n"
                "            self._init_engram_column_gathers(vllm_config)\n",
                "        if self.column_gathers:\n"
                "            self._init_engram_column_gathers(vllm_config)\n"
                f"        {MARKER}\n"
                "        self._engram_early_prefetch = None\n"
                "        if self.engram_layout is not None:\n"
                "            from ..common.dsv41_engram_wkv_opt import (\n"
                "                adopt_engram_wkv_optimizations,\n"
                "                any_engram_wkv_opt_enabled,\n"
                "            )\n"
                "\n"
                "            if any_engram_wkv_opt_enabled():\n"
                "                self._engram_early_prefetch = adopt_engram_wkv_optimizations(self)\n",
            ),
            (
                "launch layer-scheduled early Engram gather+wkv in DeepseekV4Model._run_layers",
                "        mega_gate_metadata = self._mega_gate_metadata(input_ids)\n"
                "        for idx in layer_ids:\n"
                "            hidden_states, residual, post_mix, res_mix, pre_mix, previous_aux = (\n",
                "        mega_gate_metadata = self._mega_gate_metadata(input_ids)\n"
                f"        _early_engram = getattr(self, \"_engram_early_prefetch\", None)  {MARKER}\n"
                "        for idx in layer_ids:\n"
                "            if _early_engram is not None and engram_hashes is not None:\n"
                "                _early_engram.maybe_launch(idx, engram_hashes, engram_mask)\n"
                "            hidden_states, residual, post_mix, res_mix, pre_mix, previous_aux = (\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 3. models/deepseek_v41/nvidia/dspark.py
    # ------------------------------------------------------------------
    FilePatch(
        target="models/deepseek_v41/nvidia/dspark.py",
        expected_sha256s=(
            "c56460ca18a8a2e674fa0f5934cafe0eff6fd852079a8744c499c7664e8e13ec",  # post-track2 dspark_opt
            "61a743bc0514c05e677e4c064f828e195eafcb82b69841154bacdc03753af6c1",  # live & -sw4
        ),
        edits=(
            (
                "attach optional HybridPLDDrafter in DSparkDeepseekV4ForCausalLM.__init__",
                "        self.set_moe_parameters()\n",
                "        self.set_moe_parameters()\n"
                f"        {MARKER}\n"
                "        from .dsv41_pld_drafter import maybe_create_pld_drafter\n"
                "\n"
                "        self.pld_drafter = maybe_create_pld_drafter(vllm_config)\n",
            ),
            (
                "expose PLD draft/observe/finish hooks on DSparkDeepseekV4ForCausalLM",
                "    # --- Hooks used by the speculator -------------------------------------\n"
                "\n"
                "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n",
                "    # --- Hooks used by the speculator -------------------------------------\n"
                "\n"
                f"    def try_pld_draft(  {MARKER}\n"
                "        self,\n"
                "        req_ids,\n"
                "        new_tokens_per_req,\n"
                "        pending_tokens,\n"
                "        num_draft_tokens: int,\n"
                "        *,\n"
                "        sampling_metas=None,\n"
                "        fallback_fn=None,\n"
                "    ):\n"
                '        """Run zero-cost PLD edit-copy lookup before DSpark neural drafting."""\n'
                "        if self.pld_drafter is None:\n"
                "            if fallback_fn is not None:\n"
                "                return fallback_fn()\n"
                "            return None\n"
                "        return self.pld_drafter.try_draft_batch(\n"
                "            req_ids=req_ids,\n"
                "            new_tokens_per_req=new_tokens_per_req,\n"
                "            pending_tokens=pending_tokens,\n"
                "            num_draft_tokens=num_draft_tokens,\n"
                "            sampling_metas=sampling_metas,\n"
                "            fallback_fn=fallback_fn,\n"
                "        )\n"
                "\n"
                "    def observe_pld_verification(\n"
                "        self,\n"
                "        req_ids,\n"
                "        accepted_counts,\n"
                "        used_pld_mask=None,\n"
                "        actual_first_rejected=None,\n"
                "    ) -> None:\n"
                '        """Feed target verification accept counts back into the PLD gate."""\n'
                "        if self.pld_drafter is not None:\n"
                "            self.pld_drafter.observe_verification(\n"
                "                req_ids=req_ids,\n"
                "                accepted_counts=accepted_counts,\n"
                "                used_pld_mask=used_pld_mask,\n"
                "                actual_first_rejected=actual_first_rejected,\n"
                "            )\n"
                "\n"
                "    def finish_pld_requests(self, req_ids) -> None:\n"
                '        """Release per-request PLD ring state on request completion/abort."""\n'
                "        if self.pld_drafter is not None:\n"
                "            self.pld_drafter.finish_requests(req_ids)\n"
                "\n"
                "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n",
            ),
        ),
    ),
)

RUNTIME_FILES: tuple[tuple[str, str], ...] = (
    ("dsv41_engram_wkv_opt.py", "models/deepseek_v41/common/dsv41_engram_wkv_opt.py"),
    ("dsv41_pld_drafter.py", "models/deepseek_v41/nvidia/dsv41_pld_drafter.py"),
)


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
    probe = root / PATCHES[0].target
    if not probe.is_file():
        raise PatchError(f"{probe} not found: not a vLLM 0.35.0 installation")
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

    # Validate EVERY target file, anchor, AST, and runtime module BEFORE mutating disk.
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
        if digest not in patch.expected_sha256s and not force:
            raise PatchError(
                f"{target} has sha256 {digest}, expected one of {patch.expected_sha256s}; "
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
            and sha256_bytes(backup.read_bytes()) not in patch.expected_sha256s
        ):
            raise PatchError(
                f"{backup} sha256 does not match expected pre-patch digests {patch.expected_sha256s}"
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
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        source = target.read_text(encoding="utf-8")
        if MARKER not in source:
            notes.append(f"{patch.target}: not patched")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            raise PatchError(f"{backup} missing; cannot revert {target}")
        if not force and sha256_bytes(backup.read_bytes()) not in patch.expected_sha256s:
            raise PatchError(f"{backup} sha256 does not match expected pre-patch digests; refusing to restore")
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
        help="directory containing dsv41_engram_wkv_opt.py and dsv41_pld_drafter.py (default: next to script)",
    )
    parser.add_argument("--force", action="store_true", help="skip pre-patch sha256 verification")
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
        print(f"patch_track4_engram_pld: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_track4_engram_pld: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
