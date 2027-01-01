#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent overlay patcher wiring runtime weightless steering into vLLM 0.35.0.

Installs ``dsv41_ablation_spec.py`` and ``dsv41_ablation.py`` into
``vllm/models/deepseek_v41/nvidia/`` and patches ``vllm/models/deepseek_v41/nvidia/model.py``
so target decoder layers support:
  - Layer-windowed, ReLU-gated CAST-ACE + L2-norm + LiberShift steering on the
    replicated post-AllReduce mHC residual stream (``VLLM_DSV41_ABLATION_CAST_PATH``)
  - Legacy unconditional rank-1 GGUF projection (``VLLM_DSV41_ABLATION_GGUF``)
  - Diagnostic post-AllReduce residual capture (``VLLM_DSV41_ABLATION_CAPTURE_DIR``)
(all no-op when unset; DSpark drafter always untouched; unhooked layers keep
``ffn.defers_finalize``).

Usage:
  python3 patch_dsv41_ablation.py --apply
  python3 patch_dsv41_ablation.py --check
  python3 patch_dsv41_ablation.py --revert
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import shutil
import sys
from pathlib import Path

MARKER = "# dsv41-ablation: patched"
BACKUP_SUFFIX = ".orig-dsv41-ablation"
RUNTIME_MODULES = ("dsv41_ablation_spec.py", "dsv41_ablation.py")

EDITS: tuple[tuple[str, str, str], ...] = (
    (
        "init default ablation attributes on DeepseekV4DecoderLayer",
        "        self.hc_post_alpha = 2.0\n",
        "        self.hc_post_alpha = 2.0\n"
        f'        self.register_buffer("_ablation_direction", None, persistent=False)  {MARKER}\n'
        f"        self._ablation_scale: float = 1.0  {MARKER}\n"
        f'        self.register_buffer("_ablation_cast_r", None, persistent=False)  {MARKER}\n'
        f'        self.register_buffer("_ablation_cast_a", None, persistent=False)  {MARKER}\n'
        f"        self._ablation_cast_params = None  {MARKER}\n"
        f"        self._ablation_prev_forces_finalize: bool = False  {MARKER}\n"
        f"        self._ablation_capture_hook = None  {MARKER}\n",
    ),
    (
        "apply CAST-ACE gated steering or residual capture on post-AR mHC residual at layer entry",
        "        else:\n"
        "            # The collapse already reads the post-mapped streams, so the mean\n"
        "            # aux consumers want comes out of the same kernel.\n",
        f"        elif self._ablation_cast_r is not None or self._ablation_capture_hook is not None:  {MARKER}\n"
        "            assert isinstance(x, torch.Tensor)\n"
        "            if self.fuse_mhc_all_reduce:\n"
        "                x = boundary_all_reduce(x)\n"
        "            residual = mhc_post_tilelang(x, residual, post_mix, res_mix)\n"
        "            if capture_previous_aux:\n"
        "                previous_aux = residual.mean(dim=1)\n"
        "            if self._ablation_capture_hook is not None:\n"
        "                self._ablation_capture_hook(residual)\n"
        "            if self._ablation_cast_r is not None:\n"
        "                _cp = self._ablation_cast_params\n"
        "                residual = torch.ops.dsv41_residual_ablation.cast_ace_steer(\n"
        "                    residual,\n"
        "                    self._ablation_cast_r,\n"
        "                    self._ablation_cast_a,\n"
        "                    _cp[0],\n"
        "                    _cp[1],\n"
        "                    _cp[2],\n"
        "                    _cp[3],\n"
        "                    _cp[4],\n"
        "                    _cp[5],\n"
        "                )\n"
        "            post_mix, res_mix, x, attn_pre = mhc_pre(\n"
        "                residual,\n"
        "                self.hc_attn_fn,\n"
        "                self.hc_attn_scale,\n"
        "                self.hc_attn_base,\n"
        "                self.rms_norm_eps,\n"
        "                self.hc_eps,\n"
        "                self.hc_eps,\n"
        "                self.hc_post_alpha,\n"
        "                self.hc_sinkhorn_iters,\n"
        "                pre_mix=pre_mix,\n"
        "                norm_weight=self.attn_norm.weight,\n"
        "                norm_eps=self.attn_norm.variance_epsilon,\n"
        "            )\n"
        "        else:\n"
        "            # The collapse already reads the post-mapped streams, so the mean\n"
        "            # aux consumers want comes out of the same kernel.\n",
    ),
    (
        "project post-attention output in DeepseekV4DecoderLayer.forward (legacy GGUF mode)",
        "        if self.use_sequence_parallel and self.attn.gemm_rs is None:\n"
        "            x = sp_reduce_scatter(x)\n"
        "\n"
        "        if mhc_stream is not None:\n",
        "        if self.use_sequence_parallel and self.attn.gemm_rs is None:\n"
        "            x = sp_reduce_scatter(x)\n"
        f"        if self._ablation_direction is not None:  {MARKER}\n"
        "            x = torch.ops.dsv41_residual_ablation.project(\n"
        "                x, self._ablation_direction, self._ablation_scale\n"
        "            )\n"
        "\n"
        "        if mhc_stream is not None:\n",
    ),
    (
        "project post-FFN output & finalize guard in DeepseekV4DecoderLayer.forward",
        "        if self.fuse_mhc_all_reduce and self.ffn.defers_finalize(x.shape[0]):\n"
        "            # The next layer's first boundary finalizes it with the all-reduce.\n"
        "            x = self.ffn.forward_unfinalized(x, input_ids)\n"
        "        else:\n"
        "            x = self.ffn(x, input_ids, mega_gate_metadata)\n"
        "        if mhc_stream is not None:\n",
        f"        if (  {MARKER}\n"
        "            self.fuse_mhc_all_reduce\n"
        "            and self._ablation_direction is None\n"
        "            and not self._ablation_prev_forces_finalize\n"
        "            and self.ffn.defers_finalize(x.shape[0])\n"
        "        ):\n"
        "            # The next layer's first boundary finalizes it with the all-reduce.\n"
        "            x = self.ffn.forward_unfinalized(x, input_ids)\n"
        "        else:\n"
        "            x = self.ffn(x, input_ids, mega_gate_metadata)\n"
        f"        if self._ablation_direction is not None:  {MARKER}\n"
        "            x = torch.ops.dsv41_residual_ablation.project(\n"
        "                x, self._ablation_direction, self._ablation_scale\n"
        "            )\n"
        "        if mhc_stream is not None:\n",
    ),
    (
        "install runtime ablation on DeepseekV41LLMForCausalLM target layers only",
        "        self.set_moe_parameters()\n"
        "\n"
        "    def set_moe_parameters(self) -> None:\n",
        "        self.set_moe_parameters()\n"
        f"        from .dsv41_ablation import install_ablation_on_model  {MARKER}\n"
        "\n"
        "        install_ablation_on_model(self.model, PPMissingLayer)\n"
        "\n"
        "    def set_moe_parameters(self) -> None:\n",
    ),
)


def resolve_vllm_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        raise RuntimeError("Could not locate installed vllm package; pass --vllm-root")
    return Path(spec.origin).resolve().parent


def target_paths(vllm_root: Path) -> tuple[Path, Path]:
    nvidia_dir = vllm_root / "models/deepseek_v41/nvidia"
    return nvidia_dir / "model.py", nvidia_dir


def is_patched(text: str) -> bool:
    return MARKER in text and all(new in text for _, _, new in EDITS)


def _strip_old_ablation_edits(text: str, backup: Path) -> str:
    """Restore pristine base (preserving later independent patches if any) or use backup."""
    if not backup.is_file():
        raise RuntimeError(f"Cannot upgrade existing {MARKER} patch without backup {backup}")
    # Preserve downstream patches applied AFTER ablation (e.g. sm80_prefill_ar_overlap)
    # by reversing only our previous v1 ablation edits if present!
    old_edits = (
        (
            "        self.hc_post_alpha = 2.0\n"
            f'        self.register_buffer("_ablation_direction", None, persistent=False)  {MARKER}\n'
            f"        self._ablation_scale: float = 1.0  {MARKER}\n",
            "        self.hc_post_alpha = 2.0\n",
        ),
        (
            "        if self.use_sequence_parallel and self.attn.gemm_rs is None:\n"
            "            x = sp_reduce_scatter(x)\n"
            f"        if self._ablation_direction is not None:  {MARKER}\n"
            "            x = torch.ops.dsv41_residual_ablation.project(\n"
            "                x, self._ablation_direction, self._ablation_scale\n"
            "            )\n"
            "\n"
            "        if mhc_stream is not None:\n",
            "        if self.use_sequence_parallel and self.attn.gemm_rs is None:\n"
            "            x = sp_reduce_scatter(x)\n"
            "\n"
            "        if mhc_stream is not None:\n",
        ),
        (
            f"        if (  {MARKER}\n"
            "            self.fuse_mhc_all_reduce\n"
            "            and self._ablation_direction is None\n"
            "            and self.ffn.defers_finalize(x.shape[0])\n"
            "        ):\n"
            "            # The next layer's first boundary finalizes it with the all-reduce.\n"
            "            x = self.ffn.forward_unfinalized(x, input_ids)\n"
            "        else:\n"
            "            x = self.ffn(x, input_ids, mega_gate_metadata)\n"
            f"        if self._ablation_direction is not None:  {MARKER}\n"
            "            x = torch.ops.dsv41_residual_ablation.project(\n"
            "                x, self._ablation_direction, self._ablation_scale\n"
            "            )\n"
            "        if mhc_stream is not None:\n",
            "        if self.fuse_mhc_all_reduce and self.ffn.defers_finalize(x.shape[0]):\n"
            "            # The next layer's first boundary finalizes it with the all-reduce.\n"
            "            x = self.ffn.forward_unfinalized(x, input_ids)\n"
            "        else:\n"
            "            x = self.ffn(x, input_ids, mega_gate_metadata)\n"
            "        if mhc_stream is not None:\n",
        ),
        (
            "        self.set_moe_parameters()\n"
            f"        from .dsv41_ablation import install_ablation_on_model  {MARKER}\n"
            "\n"
            "        install_ablation_on_model(self.model, PPMissingLayer)\n"
            "\n"
            "    def set_moe_parameters(self) -> None:\n",
            "        self.set_moe_parameters()\n"
            "\n"
            "    def set_moe_parameters(self) -> None:\n",
        ),
    )
    cleaned = text
    for old, orig in old_edits:
        if old in cleaned:
            cleaned = cleaned.replace(old, orig, 1)
    if MARKER in cleaned:
        raise RuntimeError(
            "Could not cleanly strip previous ablation edits without disturbing later patches"
        )
    return cleaned


def apply_patch(vllm_root: Path, src_dir: Path) -> None:
    model_py, nvidia_dir = target_paths(vllm_root)
    if not model_py.is_file():
        raise RuntimeError(f"Missing target file: {model_py}")

    for mod in RUNTIME_MODULES:
        src = src_dir / mod
        if not src.is_file():
            raise RuntimeError(f"Missing runtime module source: {src}")
        shutil.copy2(src, nvidia_dir / mod)

    text = model_py.read_text(encoding="utf-8")
    if is_patched(text):
        print(f"OK (already patched): {model_py}")
        return

    backup = model_py.with_name(model_py.name + BACKUP_SUFFIX)
    if MARKER in text:
        base_text = _strip_old_ablation_edits(text, backup)
        action = "upgraded"
    else:
        if not backup.exists():
            shutil.copy2(model_py, backup)
        base_text = text
        action = "patched"

    updated = base_text
    for desc, old, new in EDITS:
        count = updated.count(old)
        if count != 1:
            raise RuntimeError(f"Anchor mismatch ({count} hits) for '{desc}' in {model_py}")
        updated = updated.replace(old, new, 1)

    ast.parse(updated, filename=str(model_py))
    model_py.write_text(updated, encoding="utf-8")
    print(f"OK ({action}): {model_py}")


def check_patch(vllm_root: Path, src_dir: Path) -> None:
    model_py, nvidia_dir = target_paths(vllm_root)
    text = model_py.read_text(encoding="utf-8")
    if not is_patched(text):
        raise SystemExit(f"FAIL: {model_py} is not patched with {MARKER}")
    ast.parse(text, filename=str(model_py))
    for mod in RUNTIME_MODULES:
        dst = nvidia_dir / mod
        if not dst.is_file():
            raise SystemExit(f"FAIL: missing installed module {dst}")
        if (src_dir / mod).is_file() and dst.read_bytes() != (src_dir / mod).read_bytes():
            raise SystemExit(f"FAIL: installed module {dst} differs from source")
    print(f"CHECK PASS: {model_py} + {RUNTIME_MODULES}")


def revert_patch(vllm_root: Path) -> None:
    model_py, nvidia_dir = target_paths(vllm_root)
    backup = model_py.with_name(model_py.name + BACKUP_SUFFIX)
    if backup.is_file():
        shutil.copy2(backup, model_py)
        backup.unlink()
        print(f"REVERTED: {model_py}")
    for mod in RUNTIME_MODULES:
        dst = nvidia_dir / mod
        if dst.is_file():
            dst.unlink()
            print(f"REMOVED: {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    ap.add_argument("--vllm-root", default=None)
    args = ap.parse_args()

    vllm_root = resolve_vllm_root(args.vllm_root)
    src_dir = Path(__file__).resolve().parent
    if args.apply:
        apply_patch(vllm_root, src_dir)
    elif args.check:
        check_patch(vllm_root, src_dir)
    else:
        revert_patch(vllm_root)


if __name__ == "__main__":
    main()
