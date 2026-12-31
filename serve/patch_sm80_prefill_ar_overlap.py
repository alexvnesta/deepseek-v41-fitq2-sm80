#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher for SM80 Copy-Engine PCIe TP=2 prefill AR overlap.

Installs ``sm80_ce_all_reduce.py`` into
``vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/`` and applies
surgical, reversible hooks into:

  1. ``models/deepseek_v41/nvidia/ops/mhc.py``:
     - Initialize process-wide ``AmpereCEAllReduce`` from ``init_ampere_all_reduce``
       when ``VLLM_DSV41_PREFILL_AR_OVERLAP=1`` on TP=2 (no-op / 0 B allocated
       when unset or ``0``).
     - Dispatch eager prefill ``boundary_all_reduce(x)`` calls (``M >= MIN_M``,
       outside CUDA graphs) through ``AmpereCEAllReduce`` instead of slow PCIe
       ``CustomAllreduce`` (``< 8 MiB``) or SM-contending NCCL (``>= 8 MiB``).
     - Route ``mhc_shifted_post_pre``'s eager fallback all-reduce through
       ``boundary_all_reduce(x)`` so ``mode=ce_only``, Engram, SWA replay, and
       final collapse all benefit uniformly.
  2. ``models/deepseek_v41/nvidia/model.py`` (composes cleanly AFTER both
     ``patch_dsv41_ablation.py`` and ``patch_sm80_runtime_hygiene.py``):
     - Accept optional ``defer_ffn_ar: bool = False`` on
       ``DeepseekV4DecoderLayer.forward`` and pass ``idx + 1 < layer_ids.stop``
       from ``DeepseekV4Model._run_layers`` so interior layers can pipeline FFN
       AR Half 0/1 with ``shared_experts(H1)`` and Layer ``i+1``'s attention
       front-end without breaking ``decoder_replay_layers`` or ``_collapse``.
     - Delegate strictly eager, non-graph, ``M >= SPLIT_MIN_M`` TP=2 layers to
       ``sm80_ce_all_reduce.run_decoder_layer_prefill_overlap(...)`` (zero MoE
       double weight reads; 100% untouched stock path for decode / CUDA graphs /
       ``VLLM_DSV41_PREFILL_AR_OVERLAP=0``).

Usage:
  python3 patch_sm80_prefill_ar_overlap.py --apply [--vllm-root DIR]
  python3 patch_sm80_prefill_ar_overlap.py --check [--vllm-root DIR]
  python3 patch_sm80_prefill_ar_overlap.py --revert [--vllm-root DIR]
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

MARKER = "# dsv41-sm80-prefill-ar-overlap:"
RUNTIME_MODULE = "sm80_ce_all_reduce.py"
RUNTIME_INSTALL_REL = (
    "models/deepseek_v41/nvidia/specialized_decode/ampere/sm80_ce_all_reduce.py"
)


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    edits: tuple[tuple[str, str, str], ...]


PATCHES: tuple[FilePatch, ...] = (
    # ------------------------------------------------------------------
    # 1. models/deepseek_v41/nvidia/ops/mhc.py
    # ------------------------------------------------------------------
    FilePatch(
        target="models/deepseek_v41/nvidia/ops/mhc.py",
        edits=(
            (
                "init_ce_all_reduce inside init_ampere_all_reduce",
                "    logger.info_once(\n"
                '        "DSV4.1 mHC: CuTe DSL two-shot Lamport all-reduce for up to %d tokens.",\n'
                "        _ampere_all_reduce.capacity,\n"
                "    )\n",
                "    logger.info_once(\n"
                '        "DSV4.1 mHC: CuTe DSL two-shot Lamport all-reduce for up to %d tokens.",\n'
                "        _ampere_all_reduce.capacity,\n"
                "    )\n"
                f"    from ..specialized_decode.ampere.sm80_ce_all_reduce import (  {MARKER} init\n"
                "        init_ce_all_reduce,\n"
                "    )\n"
                "\n"
                "    init_ce_all_reduce(\n"
                "        group.device_group, config.hidden_size, group.device\n"
                "    )\n",
            ),
            (
                "dispatch eager prefill boundary_all_reduce to AmpereCEAllReduce",
                "def boundary_all_reduce(x: torch.Tensor) -> torch.Tensor:\n"
                '    """The TP all-reduce of a partial sum the model reduces itself (a\n'
                "    sublayer output, the embedding's vocabulary shards): the SM80 two-shot\n"
                '    Lamport kernel for the rows it takes, else the TP group\'s."""\n'
                "    if _ampere_all_reduce is not None and _ampere_all_reduce.supports(x):\n"
                "        return _ampere_all_reduce(x)\n"
                "    return get_tp_group().all_reduce(x)\n",
                "def boundary_all_reduce(x: torch.Tensor) -> torch.Tensor:\n"
                '    """The TP all-reduce of a partial sum the model reduces itself (a\n'
                "    sublayer output, the embedding's vocabulary shards): the SM80 two-shot\n"
                "    Lamport kernel for decode rows, Copy-Engine PCIe AR for eager prefill\n"
                '    when enabled, else the TP group\'s."""\n'
                "    if _ampere_all_reduce is not None and _ampere_all_reduce.supports(x):\n"
                "        return _ampere_all_reduce(x)\n"
                f"    from ..specialized_decode.ampere.sm80_ce_all_reduce import (  {MARKER} dispatch\n"
                "        get_ce_all_reduce,\n"
                "    )\n"
                "\n"
                "    ce_ar = get_ce_all_reduce()\n"
                "    if ce_ar is not None and ce_ar.should_use(x):\n"
                "        return ce_ar(x)\n"
                "    return get_tp_group().all_reduce(x)\n",
            ),
            (
                "route eager mhc_shifted_post_pre fallback through boundary_all_reduce",
                "            residual, layer_input = _all_reduce_mhc(\n"
                "                x,\n"
                "                residual,\n"
                "                post_layer_mix,\n"
                "                comb_res_mix,\n"
                "                pre_mix,\n"
                "                norm_weight,\n"
                "                norm_eps,\n"
                "            )\n"
                "        else:\n"
                "            x = get_tp_group().all_reduce(x)\n",
                "            residual, layer_input = _all_reduce_mhc(\n"
                "                x,\n"
                "                residual,\n"
                "                post_layer_mix,\n"
                "                comb_res_mix,\n"
                "                pre_mix,\n"
                "                norm_weight,\n"
                "                norm_eps,\n"
                "            )\n"
                "        else:\n"
                f"            x = boundary_all_reduce(x)  {MARKER} eager-ce-ar\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 2. models/deepseek_v41/nvidia/model.py
    #    (composes cleanly AFTER patch_dsv41_ablation.py + patch_sm80_runtime_hygiene.py)
    # ------------------------------------------------------------------
    FilePatch(
        target="models/deepseek_v41/nvidia/model.py",
        edits=(
            (
                "add defer_ffn_ar kwarg and eager split-half overlap fast path on DeepseekV4DecoderLayer.forward",
                "        *,\n"
                "        capture_previous_aux: bool = False,\n"
                "        mega_gate_metadata: MegaGateRoutingMetadata | None = None,\n"
                "    ) -> tuple[\n"
                "        torch.Tensor | MoEOutput,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor | None,\n"
                "    ]:\n"
                "        previous_aux: torch.Tensor | None = None\n"
                "        mhc_stream = self.mhc_stream\n"
                "        if mhc_stream is not None and (\n"
                "            in_piecewise_cudagraph()\n"
                "            or not 0 < positions.shape[0] <= self.mhc_overlap_max_tokens\n"
                "            or not torch.cuda.is_current_stream_capturing()\n"
                "        ):\n"
                "            # Use overlap only in FULL graphs; eager warmup initializes Mega mHC.\n"
                "            mhc_stream = None\n"
                "        mhc_pre: Callable[\n"
                "            ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]\n"
                "        ]\n"
                "        if self.ampere_mhc:\n"
                "            mhc_pre = partial(mhc_pre_delayed_ampere, stream=mhc_stream)\n"
                "        else:\n"
                "            mhc_pre = (\n"
                "                partial(mhc_pre_delayed_overlap, stream=mhc_stream)\n"
                "                if mhc_stream is not None\n"
                "                else mhc_pre_delayed_tilelang\n"
                "            )\n",
                "        *,\n"
                "        capture_previous_aux: bool = False,\n"
                "        mega_gate_metadata: MegaGateRoutingMetadata | None = None,\n"
                f"        defer_ffn_ar: bool = False,  {MARKER} forward-arg\n"
                "    ) -> tuple[\n"
                "        torch.Tensor | MoEOutput,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor,\n"
                "        torch.Tensor | None,\n"
                "    ]:\n"
                "        previous_aux: torch.Tensor | None = None\n"
                "        mhc_stream = self.mhc_stream\n"
                "        if mhc_stream is not None and (\n"
                "            in_piecewise_cudagraph()\n"
                "            or not 0 < positions.shape[0] <= self.mhc_overlap_max_tokens\n"
                "            or not torch.cuda.is_current_stream_capturing()\n"
                "        ):\n"
                "            # Use overlap only in FULL graphs; eager warmup initializes Mega mHC.\n"
                "            mhc_stream = None\n"
                "        mhc_pre: Callable[\n"
                "            ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]\n"
                "        ]\n"
                "        if self.ampere_mhc:\n"
                "            mhc_pre = partial(mhc_pre_delayed_ampere, stream=mhc_stream)\n"
                "        else:\n"
                "            mhc_pre = (\n"
                "                partial(mhc_pre_delayed_overlap, stream=mhc_stream)\n"
                "                if mhc_stream is not None\n"
                "                else mhc_pre_delayed_tilelang\n"
                "            )\n"
                f"        from .specialized_decode.ampere.sm80_ce_all_reduce import (  {MARKER} layer-dispatch\n"
                "            PendingSplitAR,\n"
                "            can_split_overlap_layer,\n"
                "            get_ce_all_reduce,\n"
                "            run_decoder_layer_prefill_overlap,\n"
                "        )\n"
                "\n"
                "        _ce_ar = get_ce_all_reduce()\n"
                "        if can_split_overlap_layer(\n"
                "            self, _ce_ar, x, positions, mhc_stream, in_piecewise_cudagraph()\n"
                "        ):\n"
                "            return run_decoder_layer_prefill_overlap(\n"
                "                self,\n"
                "                _ce_ar,\n"
                "                x,\n"
                "                positions,\n"
                "                input_ids,\n"
                "                pre_mix,\n"
                "                post_mix,\n"
                "                res_mix,\n"
                "                residual,\n"
                "                engram_hashes,\n"
                "                engram_mask,\n"
                "                capture_previous_aux=capture_previous_aux,\n"
                "                mega_gate_metadata=mega_gate_metadata,\n"
                "                mhc_pre=mhc_pre,\n"
                "                mhc_post_tilelang=mhc_post_tilelang,\n"
                "                mhc_shifted_post_pre=mhc_shifted_post_pre,\n"
                "                hc_expand=hc_expand,\n"
                "                boundary_all_reduce=boundary_all_reduce,\n"
                "                defer_ffn_ar=defer_ffn_ar,\n"
                "            )  # type: ignore[return-value]\n"
                "        if isinstance(x, PendingSplitAR):\n"
                '            raise RuntimeError("PendingSplitAR reached non-overlap decoder path")\n',
            ),
            (
                "pass defer_ffn_ar for interior layers in DeepseekV4Model._run_layers",
                "                    capture_previous_aux=idx in self.aux_hidden_state_layers,\n"
                "                    mega_gate_metadata=mega_gate_metadata,\n"
                "                )\n",
                "                    capture_previous_aux=idx in self.aux_hidden_state_layers,\n"
                "                    mega_gate_metadata=mega_gate_metadata,\n"
                "                    defer_ffn_ar=(\n"
                "                        idx + 1 < layer_ids.stop\n"
                "                        and isinstance(self.layers[idx + 1], DeepseekV4DecoderLayer)\n"
                f"                    ),  {MARKER} defer-ffn-ar\n"
                "                )\n",
            ),
        ),
    ),
)


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations))).resolve()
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


def reverted_source(patch: FilePatch, source: str) -> str:
    for label, old, new in reversed(patch.edits):
        count = source.count(new)
        if count != 1:
            raise PatchError(
                f"{patch.target}: patched block for '{label}' matched {count} times, expected 1"
            )
        source = source.replace(new, old, 1)
    ast.parse(source, filename=patch.target)
    if MARKER in source:
        raise PatchError(f"{patch.target}: marker still present after reverting")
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


def apply(root: Path, src_dir: Path) -> list[str]:
    notes: list[str] = []
    mod_src = src_dir / RUNTIME_MODULE
    if not mod_src.is_file():
        raise PatchError(f"runtime module source missing: {mod_src}")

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
        plan.append((patch, target, patched_source(patch, current)))

    mod_dst = root / RUNTIME_INSTALL_REL
    mod_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mod_src, mod_dst)
    ast.parse(mod_dst.read_text(encoding="utf-8"), filename=str(mod_dst))
    notes.append(f"{RUNTIME_INSTALL_REL}: installed")

    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target}: already patched")
            continue
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: patched ({len(patch.edits)} edits)")

    return notes


def check(root: Path, src_dir: Path) -> list[str]:
    notes: list[str] = []
    mod_dst = root / RUNTIME_INSTALL_REL
    if not mod_dst.is_file():
        raise PatchError(f"installed runtime module missing: {mod_dst}")
    ast.parse(mod_dst.read_text(encoding="utf-8"), filename=str(mod_dst))
    mod_src = src_dir / RUNTIME_MODULE
    if mod_src.is_file() and mod_dst.read_bytes() != mod_src.read_bytes():
        raise PatchError(f"installed runtime module {mod_dst} differs from {mod_src}")
    notes.append(f"{RUNTIME_INSTALL_REL}: ok")

    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        source = target.read_text(encoding="utf-8")
        verify_patched(patch, source)
        notes.append(f"{patch.target}: ok")
    return notes


def revert(root: Path) -> list[str]:
    notes: list[str] = []
    plan: list[tuple[FilePatch, Path, str | None]] = []
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        current = target.read_text(encoding="utf-8")
        if MARKER not in current:
            plan.append((patch, target, None))
            continue
        plan.append((patch, target, reverted_source(patch, current)))

    for patch, target, restored in plan:
        if restored is None:
            notes.append(f"{patch.target}: not patched")
            continue
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(restored, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: reverted")

    mod_dst = root / RUNTIME_INSTALL_REL
    if mod_dst.is_file():
        mod_dst.unlink()
        notes.append(f"{RUNTIME_INSTALL_REL}: removed")
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of installed vllm package directory")
    args = parser.parse_args(argv)

    src_dir = Path(__file__).resolve().parent
    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            notes = apply(root, src_dir)
        elif args.check:
            notes = check(root, src_dir)
        else:
            notes = revert(root)
    except PatchError as exc:
        print(f"patch_sm80_prefill_ar_overlap: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_sm80_prefill_ar_overlap: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
