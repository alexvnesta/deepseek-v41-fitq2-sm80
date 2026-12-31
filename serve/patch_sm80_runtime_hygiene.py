#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher for SM80 DeepSeek-V4.1 runtime hygiene & prefill speedup.

Applies cleanly ON TOP OF ``vllm-dsv41-fitq2:0.35.0-sm80-dev`` (requires PR #74126's
``vllm.utils.torch_utils.new_unpooled_stream``):

  1. ``models/deepseek_v41/nvidia/model.py``:
     Switch ``aux_stream_list`` (3 streams) and ``mhc_stream`` from PyTorch's
     32-stream round-robin pool (``torch.cuda.Stream()``) to ``new_unpooled_stream()``
     (PR #74126), eliminating hidden CUDA-graph stream-aliasing edges.
  2. ``models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py``:
     Add candidate-only prefill scoring in ``_prefill_topk`` for upper-layer
     candidate consumers (L24, L28, L32, L36: ``candidate_blocks is not None`` and
     ``not candidate_write``), reusing existing ``candidate_mqa_logits`` +
     ``decode_topk`` whenever ``chunk.max_seqlen_k > candidate_blocks.shape[1] * candidate_block_size``
     (16,384 keys on DeepSeek-V4.1). Small contexts (``<= 16K``) stay on the
     existing dense path; 128K-409.6K contexts get an 8x-25x indexer FLOP/HBM
     reduction and skip gathering full compressed KV caches on those layers.
     Opt-out via ``VLLM_DSV41_PREFILL_CAND_ONLY=0`` (default ``1``).

Usage:
  python3 patch_sm80_runtime_hygiene.py --apply
  python3 patch_sm80_runtime_hygiene.py --check
  python3 patch_sm80_runtime_hygiene.py --revert
  python3 patch_sm80_runtime_hygiene.py --apply --vllm-root /path/to/site-packages/vllm
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

MARKER = "# dsv41-sm80-hygiene:"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    edits: tuple[tuple[str, str, str], ...]


PATCHES: tuple[FilePatch, ...] = (
    # ------------------------------------------------------------------
    # 1. models/deepseek_v41/nvidia/model.py — unpooled aux & mhc streams
    # ------------------------------------------------------------------
    FilePatch(
        target="models/deepseek_v41/nvidia/model.py",
        edits=(
            (
                "import new_unpooled_stream in deepseek_v41/nvidia/model.py",
                "from vllm.sequence import IntermediateTensors\n"
                "from vllm.utils.math_utils import cdiv\n",
                "from vllm.sequence import IntermediateTensors\n"
                "from vllm.utils.math_utils import cdiv\n"
                f"from vllm.utils.torch_utils import new_unpooled_stream  {MARKER} #74126\n",
            ),
            (
                "switch aux_stream_list and mhc_stream to new_unpooled_stream()",
                "        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]\n"
                "        # Keep mHC independent of the streams used inside attention.\n"
                "        mhc_overlap = supports_mhc_overlap(vllm_config)\n"
                "        ampere_mhc_overlap = supports_ampere_mhc_overlap(vllm_config)\n"
                "        mhc_stream = torch.cuda.Stream() if mhc_overlap or ampere_mhc_overlap else None\n",
                f"        aux_stream_list = [new_unpooled_stream() for _ in range(3)]  {MARKER} #74126\n"
                "        # Keep mHC independent of the streams used inside attention.\n"
                "        mhc_overlap = supports_mhc_overlap(vllm_config)\n"
                "        ampere_mhc_overlap = supports_ampere_mhc_overlap(vllm_config)\n"
                "        mhc_stream = (\n"
                f"            new_unpooled_stream() if mhc_overlap or ampere_mhc_overlap else None  {MARKER} #74126\n"
                "        )\n",
            ),
        ),
    ),
    # ------------------------------------------------------------------
    # 2. models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py
    #    — upper-layer prefill candidate-only scoring (L24, L28, L32, L36)
    # ------------------------------------------------------------------
    FilePatch(
        target="models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py",
        edits=(
            (
                "import os and chunk_elements in ampere/indexer.py",
                "from collections.abc import Callable\n"
                "from typing import TYPE_CHECKING, Any, ClassVar, cast\n",
                f"import os  {MARKER} prefill-cand-only\n"
                "from collections.abc import Callable\n"
                "from typing import TYPE_CHECKING, Any, ClassVar, cast\n",
            ),
            (
                "import chunk_elements from .topk",
                "from .topk import decode_topk, workspace_bytes\n",
                f"from .topk import chunk_elements, decode_topk, workspace_bytes  {MARKER} prefill-cand-only\n",
            ),
            (
                "candidate-only prefill scoring in _prefill_topk",
                "def _prefill_topk(\n"
                "    metadata: DeepseekV32IndexerMetadata,\n"
                "    kv_cache: torch.Tensor,\n"
                "    q_values: torch.Tensor,\n"
                "    q_scales: torch.Tensor,\n"
                "    weights: torch.Tensor,\n"
                "    topk_tokens: int,\n"
                "    topk_indices_buffer: torch.Tensor,\n"
                "    candidate_blocks: torch.Tensor | None,\n"
                "    candidate_block_size: int,\n"
                "    candidate_write: bool,\n"
                "    topk_backend: str,\n"
                ") -> None:\n"
                '    """Top-k of the prefill tokens, chunk by chunk over gathered keys."""\n'
                "    prefill = metadata.prefill\n"
                "    assert prefill is not None\n"
                "    num_decode_tokens = metadata.num_decode_tokens\n"
                "    # Sized for this step's largest chunk, at the workspace head.\n"
                "    max_keys = max(c.max_local_total_seq_lens for c in prefill.chunks)\n"
                "    k_values_all, k_scales_all = current_workspace_manager().get_simultaneous(\n"
                "        ((max_keys, _VALUE_BYTES), torch.uint8),\n"
                "        ((max_keys, _SCALE_BYTES), torch.uint8),\n"
                "    )\n"
                "    # The rows are split over the TP ranks, candidate rows included: the\n"
                "    # candidate consumers read their source's index K cache, so they narrow\n"
                "    # by the source's metadata, a rank's consumers read only the candidate\n"
                "    # blocks its own source wrote, and only the top-k indices are exchanged.\n"
                "    row_shard = PrefillRowShard.from_metadata(prefill, num_decode_tokens)\n"
                "    for chunk in prefill.chunks:\n"
                "        k_values = k_values_all[: chunk.max_local_total_seq_lens]\n"
                "        k_scales = k_scales_all[: chunk.max_local_total_seq_lens]\n"
                "        if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:\n"
                "            assert chunk.block_table is not None\n"
                "            assert chunk.local_cu_seq_lens is not None\n"
                "            ops.cp_gather_indexer_k_quant_cache(\n"
                "                kv_cache, k_values, k_scales, chunk.block_table, chunk.local_cu_seq_lens\n"
                "            )\n"
                "        row_start, row_end = chunk.token_start, chunk.token_end\n"
                "        row_ks, row_ke = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke\n"
                "        if row_shard is not None:\n"
                "            narrowed = row_shard.narrow(chunk)\n"
                "            if narrowed is None:\n"
                "                continue\n"
                "            row_start, row_end, row_ks, row_ke = narrowed\n"
                "        topk = topk_indices_buffer[row_start:row_end, :topk_tokens]\n"
                "        if chunk.local_total_seq_lens == 0 or row_end == row_start:\n"
                "            topk.fill_(-1)\n"
                "            continue\n"
                "        step = dense_logits_rows(chunk.max_seqlen_k)\n"
                "        for sub in range(0, row_end - row_start, step):\n"
                "            rows = slice(sub, min(sub + step, row_end - row_start))\n"
                "            tokens = slice(row_start + rows.start, row_start + rows.stop)\n"
                "            # Row m's scores start at column zero.\n"
                "            logits = logits_kernels.mqa_logits(\n"
                "                q_values[tokens],\n"
                "                q_scales[tokens],\n"
                "                k_values,\n"
                "                k_scales,\n"
                "                weights[tokens].contiguous(),\n"
                "                row_ks[rows],\n"
                "                row_ke[rows],\n"
                "                chunk.max_seqlen_k,\n"
                "            )\n"
                "            row_ends = row_ke[rows] - row_ks[rows]\n"
                "            _select(\n"
                "                logits,\n"
                "                row_ends,\n"
                "                candidate_blocks[tokens] if candidate_blocks is not None else None,\n"
                "                candidate_block_size,\n"
                "                candidate_write,\n"
                "                topk_backend,\n"
                "            )\n"
                "            ops.top_k_per_row_prefill(\n"
                "                logits,\n"
                "                torch.zeros_like(row_ends),\n"
                "                row_ends,\n"
                "                topk[rows],\n"
                "                logits.shape[0],\n"
                "                logits.stride(0),\n"
                "                logits.stride(1),\n"
                "                topk_tokens,\n"
                "            )\n"
                "            del logits\n",
                f"def _prefill_cand_only_enabled() -> bool:  {MARKER} prefill-cand-only\n"
                "    return os.environ.get(\n"
                '        "VLLM_DSV41_PREFILL_CAND_ONLY", "1"\n'
                '    ).strip().lower() not in ("0", "false", "no", "off")\n'
                "\n"
                "\n"
                "def _prefill_topk(\n"
                "    metadata: DeepseekV32IndexerMetadata,\n"
                "    kv_cache: torch.Tensor,\n"
                "    q_values: torch.Tensor,\n"
                "    q_scales: torch.Tensor,\n"
                "    weights: torch.Tensor,\n"
                "    topk_tokens: int,\n"
                "    topk_indices_buffer: torch.Tensor,\n"
                "    candidate_blocks: torch.Tensor | None,\n"
                "    candidate_block_size: int,\n"
                "    candidate_write: bool,\n"
                "    topk_backend: str,\n"
                f"    head_dim: int = 128,  {MARKER} prefill-cand-only\n"
                ") -> None:\n"
                '    """Top-k of the prefill tokens, chunk by chunk over gathered keys\n'
                '    (or paged candidate keys only for long-context candidate consumers)."""\n'
                "    prefill = metadata.prefill\n"
                "    assert prefill is not None\n"
                "    num_decode_tokens = metadata.num_decode_tokens\n"
                "    cand_width = (\n"
                "        candidate_blocks.shape[1] * candidate_block_size\n"
                "        if candidate_blocks is not None and candidate_block_size > 0\n"
                "        else 0\n"
                "    )\n"
                "    cand_only_eligible = (\n"
                "        _prefill_cand_only_enabled()\n"
                '        and topk_backend == "auto"\n'
                "        and candidate_blocks is not None\n"
                "        and not candidate_write\n"
                "        and candidate_block_size > 0\n"
                "        and logits_kernels.KEYS % candidate_block_size == 0\n"
                "        and topk_tokens % 4 == 0\n"
                "        and cand_width >= topk_tokens\n"
                "        and cand_width <= chunk_elements(topk_tokens, 1)\n"
                "    )\n"
                "    chunk_cand_only = [\n"
                "        cand_only_eligible\n"
                "        and chunk.max_seqlen_k > cand_width\n"
                "        and chunk.block_table is not None\n"
                "        and chunk.pcp_deinterleave_idx is None\n"
                "        and (chunk.num_reqs == 1 or chunk.token_to_seq is not None)\n"
                "        for chunk in prefill.chunks\n"
                "    ]\n"
                "    need_dense = [not c for c in chunk_cand_only]\n"
                "    for ci in range(len(prefill.chunks) - 1, 0, -1):\n"
                "        if need_dense[ci] and prefill.chunks[ci].skip_kv_gather:\n"
                "            need_dense[ci - 1] = True\n"
                "    k_values_all = k_scales_all = None\n"
                "    if any(need_dense):\n"
                "        # Sized for this step's largest dense chunk, at the workspace head.\n"
                "        max_keys = max(\n"
                "            c.max_local_total_seq_lens\n"
                "            for c, d in zip(prefill.chunks, need_dense)\n"
                "            if d\n"
                "        )\n"
                "        k_values_all, k_scales_all = (\n"
                "            current_workspace_manager().get_simultaneous(\n"
                "                ((max_keys, _VALUE_BYTES), torch.uint8),\n"
                "                ((max_keys, _SCALE_BYTES), torch.uint8),\n"
                "            )\n"
                "        )\n"
                "    k_cache_quant = (\n"
                "        kv_cache_as_quant_view(kv_cache, head_dim, True)\n"
                "        if any(chunk_cand_only)\n"
                "        else None\n"
                "    )\n"
                "    # The rows are split over the TP ranks, candidate rows included: the\n"
                "    # candidate consumers read their source's index K cache, so they narrow\n"
                "    # by the source's metadata, a rank's consumers read only the candidate\n"
                "    # blocks its own source wrote, and only the top-k indices are exchanged.\n"
                "    row_shard = PrefillRowShard.from_metadata(prefill, num_decode_tokens)\n"
                "    for ci, chunk in enumerate(prefill.chunks):\n"
                "        k_values = k_scales = None\n"
                "        if need_dense[ci]:\n"
                "            assert k_values_all is not None and k_scales_all is not None\n"
                "            k_values = k_values_all[: chunk.max_local_total_seq_lens]\n"
                "            k_scales = k_scales_all[: chunk.max_local_total_seq_lens]\n"
                "            if not chunk.skip_kv_gather and chunk.local_total_seq_lens > 0:\n"
                "                assert chunk.block_table is not None\n"
                "                assert chunk.local_cu_seq_lens is not None\n"
                "                ops.cp_gather_indexer_k_quant_cache(\n"
                "                    kv_cache,\n"
                "                    k_values,\n"
                "                    k_scales,\n"
                "                    chunk.block_table,\n"
                "                    chunk.local_cu_seq_lens,\n"
                "                )\n"
                "        row_start, row_end = chunk.token_start, chunk.token_end\n"
                "        row_ks, row_ke = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke\n"
                "        if row_shard is not None:\n"
                "            narrowed = row_shard.narrow(chunk)\n"
                "            if narrowed is None:\n"
                "                continue\n"
                "            row_start, row_end, row_ks, row_ke = narrowed\n"
                "        topk = topk_indices_buffer[row_start:row_end, :topk_tokens]\n"
                "        if chunk.local_total_seq_lens == 0 or row_end == row_start:\n"
                "            topk.fill_(-1)\n"
                "            continue\n"
                "        if chunk_cand_only[ci]:\n"
                "            assert candidate_blocks is not None and k_cache_quant is not None\n"
                "            assert chunk.block_table is not None\n"
                "            cand_step = dense_logits_rows(cand_width)\n"
                "            for sub in range(0, row_end - row_start, cand_step):\n"
                "                rows = slice(sub, min(sub + cand_step, row_end - row_start))\n"
                "                tokens = slice(row_start + rows.start, row_start + rows.stop)\n"
                "                num_sub_rows = rows.stop - rows.start\n"
                "                row_ends = (row_ke[rows] - row_ks[rows]).contiguous()\n"
                "                if chunk.num_reqs == 1:\n"
                "                    row_block_table = chunk.block_table\n"
                "                    next_n = num_sub_rows\n"
                "                else:\n"
                "                    assert chunk.token_to_seq is not None\n"
                "                    req_ids = chunk.token_to_seq[\n"
                "                        row_ks[rows].clamp(max=chunk.token_to_seq.numel() - 1)\n"
                "                    ]\n"
                "                    row_block_table = chunk.block_table.index_select(\n"
                "                        0, req_ids.to(torch.int64)\n"
                "                    )\n"
                "                    next_n = 1\n"
                "                cand_sub = candidate_blocks[tokens]\n"
                "                logits, compact_lens = logits_kernels.candidate_mqa_logits(\n"
                "                    q_values[tokens],\n"
                "                    q_scales[tokens],\n"
                "                    k_cache_quant,\n"
                "                    weights[tokens].contiguous(),\n"
                "                    row_ends,\n"
                "                    row_block_table,\n"
                "                    next_n,\n"
                "                    cand_sub,\n"
                "                    candidate_block_size,\n"
                "                )\n"
                "                decode_topk(\n"
                "                    logits,\n"
                "                    compact_lens,\n"
                "                    topk[rows],\n"
                "                    1,\n"
                "                    cand_sub,\n"
                "                    candidate_block_size,\n"
                "                    row_ends,\n"
                "                )\n"
                "                del logits, compact_lens\n"
                "            continue\n"
                "        assert k_values is not None and k_scales is not None\n"
                "        step = dense_logits_rows(chunk.max_seqlen_k)\n"
                "        for sub in range(0, row_end - row_start, step):\n"
                "            rows = slice(sub, min(sub + step, row_end - row_start))\n"
                "            tokens = slice(row_start + rows.start, row_start + rows.stop)\n"
                "            # Row m's scores start at column zero.\n"
                "            logits = logits_kernels.mqa_logits(\n"
                "                q_values[tokens],\n"
                "                q_scales[tokens],\n"
                "                k_values,\n"
                "                k_scales,\n"
                "                weights[tokens].contiguous(),\n"
                "                row_ks[rows],\n"
                "                row_ke[rows],\n"
                "                chunk.max_seqlen_k,\n"
                "            )\n"
                "            row_ends = row_ke[rows] - row_ks[rows]\n"
                "            _select(\n"
                "                logits,\n"
                "                row_ends,\n"
                "                candidate_blocks[tokens] if candidate_blocks is not None else None,\n"
                "                candidate_block_size,\n"
                "                candidate_write,\n"
                "                topk_backend,\n"
                "            )\n"
                "            ops.top_k_per_row_prefill(\n"
                "                logits,\n"
                "                torch.zeros_like(row_ends),\n"
                "                row_ends,\n"
                "                topk[rows],\n"
                "                logits.shape[0],\n"
                "                logits.stride(0),\n"
                "                logits.stride(1),\n"
                "                topk_tokens,\n"
                "            )\n"
                "            del logits\n",
            ),
            (
                "pass head_dim to _prefill_topk from dsv41_ampere_sparse_attn_indexer",
                "    if metadata.num_prefills > 0:\n"
                "        _prefill_topk(\n"
                "            metadata,\n"
                "            kv_cache,\n"
                "            q_values,\n"
                "            q_scales,\n"
                "            weights,\n"
                "            topk_tokens,\n"
                "            topk_indices_buffer,\n"
                "            *selection,\n"
                "        )\n",
                "    if metadata.num_prefills > 0:\n"
                "        _prefill_topk(\n"
                "            metadata,\n"
                "            kv_cache,\n"
                "            q_values,\n"
                "            q_scales,\n"
                "            weights,\n"
                "            topk_tokens,\n"
                "            topk_indices_buffer,\n"
                "            *selection,\n"
                f"            head_dim=head_dim,  {MARKER} prefill-cand-only\n"
                "        )\n",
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


def apply(root: Path) -> list[str]:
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
        plan.append((patch, target, patched_source(patch, current)))

    for patch, target, new_source in plan:
        if new_source is None:
            notes.append(f"{patch.target}: already patched")
            continue
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: patched ({len(patch.edits)} edits)")

    return notes


def check(root: Path) -> list[str]:
    notes: list[str] = []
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
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of installed vllm package directory")
    args = parser.parse_args(argv)

    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            notes = apply(root)
        elif args.check:
            notes = check(root)
        else:
            notes = revert(root)
    except PatchError as exc:
        print(f"patch_sm80_runtime_hygiene: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_sm80_runtime_hygiene: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
