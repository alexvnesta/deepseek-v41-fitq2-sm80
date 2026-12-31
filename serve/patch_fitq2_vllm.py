#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher wiring FITQ 2.0 into vLLM 0.35.0 (``-sw4`` image).

Coexists cleanly with FITQ 1.0 (``dsv41_fitq_moe.py`` / Modcall V2 ``deepseek-hosted``):
  - Auto-detects FITQ 2.0 checkpoints via ``fitq_manifest.json`` (``version == 2``,
    ``tile_order == "input_major"``) and safetensors ``__metadata__.format == "fitq"``.
  - Leaves FITQ 1.0 and native MXFP4/MXFP8 checkpoints 100% untouched.

Patched vLLM files (each sha256-pinned to ``vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4``):
  1. ``model_executor/layers/quantization/__init__.py``:
     Register ``"fitq"`` in ``QuantizationMethods`` and ``get_quantization_config()``
     pointing to ``Fitq2Config``.
  2. ``models/deepseek_v41/quant_config.py``:
     Dispatch ``RoutedExperts`` and ``LinearBase`` to ``maybe_fitq2_moe_method`` /
     ``maybe_fitq2_linear_method`` when a FITQ 2.0 manifest is present (before
     FITQ 1.0 ``maybe_fitq_hybrid_moe_method`` and MXFP8 linear dispatch).
  3. ``model_executor/model_loader/weight_utils.py``:
     Detect FITQ 2.0 sharded safetensors headers in ``safetensors_weights_iterator``
     and route through ``iter_fitq2_safetensors_shard`` (zero-mmap exact tensors,
     skip pad/quantized parts, emit zero-row sentinels for ``int8row``/``packedrow``
     Engram tables).
  4. ``models/deepseek_v41/common/disk_engram.py``:
     Bind, advise (``posix_fadvise``), and stage FITQ 2.0 ``int8row``/``packedrow``/``exact``
     Engram tables via ``Fitq2TableReader`` while keeping FITQ 1.0 FP8/MXFP4 + FastIO untouched.
  5. ``models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py``:
     Dispatch FITQ 2.0 grouped ``wo_a`` (``VLLM_FITQ2_WO_A_A8=1``) in ``_o_proj`` directly
     through ``apply_fitq2_grouped_wo_a`` (saving ``+0.78 GiB/GPU`` at ``fq6``).
  6. ``models/deepseek_v41/nvidia/model.py``:
     Pass ``quant_config`` into ``ParallelLMHead`` ONLY when ``quant_method == "fitq"``
     so ``VLLM_FITQ2_LM_HEAD_A8=1`` keeps ``lm_head`` in native ``fq6``/``plain8``
     (saving ``+0.39 GiB/GPU``) while leaving FITQ 1.0 byte-identical.

(ABI 3 ``dsv41_engram_fastio.py`` + ``libengram_fastio.so`` are installed by
``patch_engram_fastio.py`` and natively support FITQ 2.0 ``int8row`` tables while
cleanly skipping non-``int8row`` FITQ 2.0 tables.)

Installed runtime modules inside ``vllm/models/deepseek_v41/nvidia/``:
  - ``fitq2_loader.py`` (from ``fitq2_loader.py``)
  - ``fitq2_moe.py`` (from ``dsv41_fitq2_moe.py``)

Usage:
  python3 patch_fitq2_vllm.py --apply      # idempotent
  python3 patch_fitq2_vllm.py --check      # exit 0 iff applied and consistent
  python3 patch_fitq2_vllm.py --revert     # restore pristine files and remove runtime
  python3 patch_fitq2_vllm.py --apply --vllm-root /path/to/site-packages/vllm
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

MARKER = "# dsv41-fitq2: patched"
BACKUP_SUFFIX = ".orig-fitq2"


class PatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePatch:
    target: str
    pristine_sha256: str
    edits: tuple[tuple[str, str, str], ...]


# Pristine SHA-256 digests from vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4
PATCHES: tuple[FilePatch, ...] = (
    FilePatch(
        target="model_executor/layers/quantization/__init__.py",
        pristine_sha256="94c605123de23a038392239304d3a2a40db0cb45c03f87a801fcfaa91240386e",
        edits=(
            (
                "register 'fitq' in QuantizationMethods Literal",
                '    "deepseek_v4_fp8",\n'
                '    "inkling2",\n',
                '    "deepseek_v4_fp8",\n'
                f'    "fitq",  {MARKER}\n'
                '    "inkling2",\n',
            ),
            (
                "register 'fitq': Fitq2Config in get_quantization_config()",
                '        "deepseek_v4_fp8": deepseek_config,\n'
                '        "inkling2": Inkling2QuantConfig,\n',
                '        "deepseek_v4_fp8": deepseek_config,\n'
                '        "fitq": __import__(\n'
                '            "vllm.models.deepseek_v41.nvidia.fitq2_moe",\n'
                '            fromlist=["Fitq2Config"],\n'
                '        ).Fitq2Config,\n'
                '        "inkling2": Inkling2QuantConfig,\n',
            ),
        ),
    ),
    FilePatch(
        target="models/deepseek_v41/quant_config.py",
        pristine_sha256="6976cdfbc1a6fd4053f4b65803ea7c66575e5250ea94801f96b3f975a828cbb1",
        edits=(
            (
                "dispatch FITQ 2.0 LinearBase before MXFP8 linear",
                "    def get_quant_method(self, layer, prefix):\n"
                "        if (\n"
                "            isinstance(layer, LinearBase)\n"
                "            and self.weight_block_size == [32, 32]\n"
                "            and self.is_scale_e8m0\n"
                "        ):\n",
                f"    def get_quant_method(self, layer, prefix):  {MARKER}\n"
                "        if isinstance(layer, LinearBase) and current_platform.is_cuda():\n"
                "            from .nvidia.fitq2_moe import maybe_fitq2_linear_method\n"
                "\n"
                "            fitq2_lin = maybe_fitq2_linear_method(prefix, layer=layer)\n"
                "            if fitq2_lin is not None:\n"
                "                return fitq2_lin\n"
                "        if (\n"
                "            isinstance(layer, LinearBase)\n"
                "            and self.weight_block_size == [32, 32]\n"
                "            and self.is_scale_e8m0\n"
                "        ):\n",
            ),
            (
                "dispatch FITQ 2.0 RoutedExperts before FITQ 1.0 and MXFP4",
                "        if isinstance(layer, RoutedExperts):\n"
                "            if is_layer_skipped(\n"
                "                prefix=prefix,\n"
                "                ignored_layers=self.ignored_layers,\n"
                "                fused_mapping=self.packed_modules_mapping,\n"
                "            ):\n"
                "                return UnquantizedFusedMoEMethod(layer.moe_config)\n"
                '            if self.expert_dtype == "fp4":\n',
                "        if isinstance(layer, RoutedExperts):\n"
                "            if is_layer_skipped(\n"
                "                prefix=prefix,\n"
                "                ignored_layers=self.ignored_layers,\n"
                "                fused_mapping=self.packed_modules_mapping,\n"
                "            ):\n"
                "                return UnquantizedFusedMoEMethod(layer.moe_config)\n"
                "            if current_platform.is_cuda():\n"
                "                from .nvidia.fitq2_moe import maybe_fitq2_moe_method\n"
                "\n"
                "                fitq2_method = maybe_fitq2_moe_method(\n"
                "                    layer.moe_config, prefix\n"
                "                )\n"
                "                if fitq2_method is not None:\n"
                "                    return fitq2_method\n"
                '            if self.expert_dtype == "fp4":\n',
            ),
        ),
    ),
    FilePatch(
        target="model_executor/model_loader/weight_utils.py",
        pristine_sha256="fd8c24eb3b7d087660e4074832be6b9cf3a438a8d9cdce30a0bff1f81d770687",
        edits=(
            (
                "route FITQ 2.0 safetensors shards through zero-mmap iterator",
                "            _handled_disk_engram = False\n"
                "            if _engram_cfg is not None and _engram_cfg.disk_offload:\n",
                f"            _handled_disk_engram = False  {MARKER}\n"
                "            from vllm.models.deepseek_v41.nvidia.fitq2_moe import (\n"
                "                is_fitq2_safetensors_shard,\n"
                "                iter_fitq2_safetensors_shard,\n"
                "            )\n"
                "\n"
                "            if is_fitq2_safetensors_shard(st_file):\n"
                "                _handled_disk_engram = True\n"
                "                yield from iter_fitq2_safetensors_shard(\n"
                "                    st_file,\n"
                "                    should_skip=lambda n: should_skip_weight(\n"
                "                        n, local_expert_ids\n"
                "                    ),\n"
                "                    disk_engram_offload=bool(\n"
                "                        _engram_cfg is not None and _engram_cfg.disk_offload\n"
                "                    ),\n"
                "                )\n"
                "            if not _handled_disk_engram and _engram_cfg is not None and _engram_cfg.disk_offload:\n",
            ),
        ),
    ),
    FilePatch(
        target="models/deepseek_v41/common/disk_engram.py",
        pristine_sha256="a2936a8680f5d66a1c813f4ab95a18e756291bb227fced50dec1b03cc7bc8d26",
        edits=(
            (
                "add _fitq2_reader slot, is_bound, and close support",
                "        self._weight_file: tuple[int, int, int, int] | None = None\n"
                "        self._scale_file: tuple[int, int, int, int] | None = None\n"
                "\n"
                "    @property\n"
                "    def is_bound(self) -> bool:\n"
                "        return self._weight_file is not None and self._scale_file is not None\n"
                "\n"
                "    def close(self) -> None:\n"
                "        self._finalizer()\n"
                "        self._weight_file = None\n"
                "        self._scale_file = None\n",
                "        self._weight_file: tuple[int, int, int, int] | None = None\n"
                "        self._scale_file: tuple[int, int, int, int] | None = None\n"
                f"        self._fitq2_reader: Any = None  {MARKER}\n"
                "\n"
                "    @property\n"
                "    def is_bound(self) -> bool:\n"
                "        return (\n"
                "            self._fitq2_reader is not None\n"
                "            or (self._weight_file is not None and self._scale_file is not None)\n"
                "        )\n"
                "\n"
                "    def close(self) -> None:\n"
                "        if self._fitq2_reader is not None:\n"
                "            self._fitq2_reader.close()\n"
                "            self._fitq2_reader = None\n"
                "        self._finalizer()\n"
                "        self._weight_file = None\n"
                "        self._scale_file = None\n",
            ),
            (
                "bind FITQ 2.0 int8row/packedrow Engram sentinel in bind_from_tensor",
                '        if kind not in ("weight", "scale"):\n'
                '            raise ValueError(f"Unknown Engram plane {kind!r}")\n'
                "        source: DiskEngramSource | None = getattr(\n"
                '            loaded_weight, "_disk_engram_source", None\n'
                "        )\n",
                '        if kind not in ("weight", "scale"):\n'
                '            raise ValueError(f"Unknown Engram plane {kind!r}")\n'
                '        fitq2_spec = getattr(loaded_weight, "_fitq2_engram_table_spec", None)\n'
                "        if fitq2_spec is not None:\n"
                '            if kind == "weight":\n'
                "                from ..nvidia.fitq2_moe import create_fitq2_engram_reader\n"
                "\n"
                "                self._fitq2_reader = create_fitq2_engram_reader(fitq2_spec)\n"
                "                logger.info_once(\n"
                '                    "Bound FITQ 2.0 disk-offloaded Engram %s (%s): %d rows x %d @ %s",\n'
                "                    fitq2_spec.tensor_name,\n"
                "                    fitq2_spec.kind,\n"
                "                    self._fitq2_reader.num_rows,\n"
                "                    self._fitq2_reader.dim,\n"
                "                    fitq2_spec.shard_path,\n"
                "                )\n"
                "            return\n"
                "        source: DiskEngramSource | None = getattr(\n"
                '            loaded_weight, "_disk_engram_source", None\n'
                "        )\n",
            ),
            (
                "delegate posix_fadvise on FITQ 2.0 Engram tables to Fitq2TableReader.advise_rows",
                "    def advise_rows(self, unique_ids_np: np.ndarray) -> None:\n"
                '        """Issue coalesced `posix_fadvise(WILLNEED)` for weight and scale planes."""\n'
                "        if unique_ids_np.size == 0 or not self.is_bound:\n"
                "            return\n",
                "    def advise_rows(self, unique_ids_np: np.ndarray) -> None:\n"
                '        """Issue coalesced `posix_fadvise(WILLNEED)` for weight and scale planes."""\n'
                "        if unique_ids_np.size == 0 or not self.is_bound:\n"
                "            return\n"
                "        if self._fitq2_reader is not None:\n"
                "            self._fitq2_reader.advise_rows(unique_ids_np)\n"
                "            return\n",
            ),
            (
                "stage FITQ 2.0 int8row/packedrow rows in DiskEngramStager.stage_step",
                "        for idx, engram in enumerate(self.engrams):\n"
                "            table = engram.embed_tokens._disk_table\n"
                "            assert table is not None\n"
                "            unique_ids_np, row_map = plans[idx]\n"
                "            num_unique = int(unique_ids_np.size)\n"
                "            host_w = self._host_weight[idx]\n"
                "            host_s = self._host_scale[idx]\n"
                "            host_map = self._host_row_map[idx]\n"
                "            if num_unique > 0:\n"
                "                table.read_unique_rows(\n"
                "                    unique_ids_np, host_w, host_s, executor=self._executor\n"
                "                )\n"
                "                host_map[:num_rows].copy_(row_map)\n"
                "            self._decode_to_staged_rows(\n"
                "                engram, num_tokens, num_unique, host_w, host_s, host_map\n"
                "            )\n"
                "            if num_tokens_after_padding > num_tokens:\n"
                "                engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()\n",
                "        for idx, engram in enumerate(self.engrams):\n"
                "            table = engram.embed_tokens._disk_table\n"
                "            assert table is not None\n"
                "            unique_ids_np, row_map = plans[idx]\n"
                "            if table._fitq2_reader is not None:\n"
                "                from ..nvidia.fitq2_moe import stage_fitq2_engram_layer\n"
                "\n"
                "                stage_fitq2_engram_layer(\n"
                "                    table,\n"
                "                    engram,\n"
                "                    unique_ids_np,\n"
                "                    row_map,\n"
                "                    num_tokens,\n"
                "                    num_tokens_after_padding,\n"
                "                    self.part_n_hash_cols,\n"
                "                )\n"
                "                continue\n"
                "            num_unique = int(unique_ids_np.size)\n"
                "            host_w = self._host_weight[idx]\n"
                "            host_s = self._host_scale[idx]\n"
                "            host_map = self._host_row_map[idx]\n"
                "            if num_unique > 0:\n"
                "                table.read_unique_rows(\n"
                "                    unique_ids_np, host_w, host_s, executor=self._executor\n"
                "                )\n"
                "                host_map[:num_rows].copy_(row_map)\n"
                "            self._decode_to_staged_rows(\n"
                "                engram, num_tokens, num_unique, host_w, host_s, host_map\n"
                "            )\n"
                "            if num_tokens_after_padding > num_tokens:\n"
                "                engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()\n",
            ),
        ),
    ),
    FilePatch(
        target="models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py",
        pristine_sha256="0698c04fcf4524fc6fb277a2f7d66cb12ceec69c7d206031425c982cdbfe79d5",
        edits=(
            (
                "dispatch FITQ 2.0 native a8 grouped wo_a in _o_proj",
                "        assert isinstance(attn_out, torch.Tensor)\n"
                "        if _DSV41_WO_A_FP8 and _dsv41_wo_a_fp8.adopted(self.wo_a):\n",
                f"        assert isinstance(attn_out, torch.Tensor)  {MARKER}\n"
                '        if getattr(self.wo_a, "fitq2_wo_a_grouped", False):\n'
                "            from vllm.models.deepseek_v41.nvidia.fitq2_moe import (\n"
                "                apply_fitq2_grouped_wo_a,\n"
                "            )\n"
                "\n"
                "            return self._wo_b_proj(\n"
                "                apply_fitq2_grouped_wo_a(\n"
                "                    self.wo_a, attn_out, self.n_local_groups, self.o_lora_rank\n"
                "                )\n"
                "            )\n"
                "        if _DSV41_WO_A_FP8 and _dsv41_wo_a_fp8.adopted(self.wo_a):\n",
            ),
        ),
    ),
    FilePatch(
        target="models/deepseek_v41/nvidia/model.py",
        pristine_sha256="90499f27b6d4b1ae445eff3ac5c0c8a26fa66cb1a40033eeb6a619e540ce0243",
        edits=(
            (
                "pass Fitq2Config to ParallelLMHead when quant_method == 'fitq'",
                "        if get_pp_group().is_last_rank:\n"
                "            self.lm_head = ParallelLMHead(\n"
                "                config.vocab_size,\n"
                "                config.hidden_size,\n"
                '                prefix=maybe_prefix(prefix, "lm_head"),\n'
                "            )\n",
                f"        if get_pp_group().is_last_rank:  {MARKER}\n"
                "            _fitq2_lm_qc = (\n"
                "                vllm_config.quant_config\n"
                '                if getattr(vllm_config.quant_config, "get_name", lambda: None)() == "fitq"\n'
                "                else None\n"
                "            )\n"
                "            self.lm_head = ParallelLMHead(\n"
                "                config.vocab_size,\n"
                "                config.hidden_size,\n"
                "                quant_config=_fitq2_lm_qc,\n"
                '                prefix=maybe_prefix(prefix, "lm_head"),\n'
                "            )\n",
            ),
        ),
    ),
    FilePatch(
        target="models/deepseek_v4/nvidia/model.py",
        pristine_sha256="0dd6db7d147dac5ed38353d40ac848748244992265666cffae854301a30ad0af",
        edits=(
            (
                "dispatch FITQ 2.0 cooperative-grid shared MLP on decode M <= 32",
                "    def forward(self, x):\n"
                "        gate_up, _ = self.gate_up_proj(x)\n"
                "        x = self.act_fn(gate_up)\n"
                "        x, _ = self.down_proj(x)\n"
                "        return x\n",
                f"    def forward(self, x):  {MARKER}\n"
                "        if x.is_cuda and x.shape[0] <= 32:\n"
                "            from vllm.models.deepseek_v41.nvidia.fitq2_moe import (\n"
                "                apply_fitq2_shared_mlp,\n"
                "            )\n"
                "\n"
                "            fused = apply_fitq2_shared_mlp(self, x)\n"
                "            if fused is not None:\n"
                "                return fused\n"
                "        gate_up, _ = self.gate_up_proj(x)\n"
                "        x = self.act_fn(gate_up)\n"
                "        x, _ = self.down_proj(x)\n"
                "        return x\n",
            ),
        ),
    ),
)

RUNTIME_FILES: tuple[tuple[str, str], ...] = (
    ("fitq2_loader.py", "models/deepseek_v41/nvidia/fitq2_loader.py"),
    ("dsv41_fitq2_moe.py", "models/deepseek_v41/nvidia/fitq2_moe.py"),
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
    plan: list[tuple[FilePatch, Path, str | None, str]] = []

    # Validate every patch & runtime file BEFORE mutating anything on disk.
    for patch in PATCHES:
        target = root / patch.target
        if not target.is_file():
            raise PatchError(f"target file missing: {target}")
        current = target.read_text(encoding="utf-8")
        if MARKER in current:
            try:
                verify_patched(patch, current)
                plan.append((patch, target, None, "already patched"))
                continue
            except PatchError:
                backup = target.with_name(target.name + BACKUP_SUFFIX)
                if not backup.is_file():
                    raise
                backup_bytes = backup.read_bytes()
                if not force and sha256_bytes(backup_bytes) != patch.pristine_sha256:
                    raise PatchError(
                        f"{backup} sha256 does not match pristine {patch.pristine_sha256}; "
                        "refusing to upgrade patched file"
                    )
                plan.append((patch, target, patched_source(patch, backup_bytes.decode("utf-8")), "upgraded"))
                continue
        digest = sha256_bytes(current.encode("utf-8"))
        if digest != patch.pristine_sha256 and not force:
            raise PatchError(
                f"{target} has sha256 {digest}, expected pristine {patch.pristine_sha256}; "
                "refusing to patch (pass --force to try exact anchors anyway)"
            )
        plan.append((patch, target, patched_source(patch, current), "patched"))

    runtime_sources: list[tuple[Path, Path]] = []
    for src_name, dst_rel in RUNTIME_FILES:
        src_path = src_dir / src_name
        if not src_path.is_file():
            raise PatchError(f"runtime source file missing: {src_path}")
        ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        runtime_sources.append((src_path, root / dst_rel))

    for patch, target, new_source, action in plan:
        if new_source is None:
            notes.append(f"{patch.target}: {action}")
            continue
        backup = target.with_name(target.name + BACKUP_SUFFIX)
        if not backup.is_file():
            shutil.copyfile(target, backup)
        tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
        tmp.write_text(new_source, encoding="utf-8")
        os.replace(tmp, target)
        notes.append(f"{patch.target}: {action} ({len(patch.edits)} edits)")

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
            raise PatchError(f"{backup} sha256 does not match pristine {patch.pristine_sha256}")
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
        help="directory containing fitq2_loader.py and dsv41_fitq2_moe.py (default: next to script)",
    )
    parser.add_argument("--force", action="store_true", help="skip pristine sha256 verification")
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
        print(f"patch_fitq2_vllm: ERROR: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"patch_fitq2_vllm: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
