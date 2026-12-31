# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU-only unit tests for serve/patch_topk_topp_triton.py (vLLM 0.36.0 PR #66792).

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_topk_topp_triton.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import patch_topk_topp_triton as pttt  # noqa: E402


def _vllm_installed_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("vllm is not installed in this environment")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _copy_targets(src_root: Path, dst_root: Path, rels: list[str]) -> dict[str, str]:
    shas: dict[str, str] = {}
    for rel in rels:
        src = src_root / rel
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        shas[rel] = hashlib.sha256(dst.read_bytes()).hexdigest()
    return shas


def _build_symlinked_vllm_overlay(src_root: Path, dst_root: Path, copy_rels: set[str]) -> None:
    dst_root.mkdir(parents=True, exist_ok=True)
    real_dirs: set[Path] = {Path(".")}
    for rel in copy_rels:
        p = Path(rel).parent
        while p != Path("."):
            real_dirs.add(p)
            p = p.parent

    def populate(rel_dir: Path) -> None:
        sdir = src_root / rel_dir
        ddir = dst_root / rel_dir
        ddir.mkdir(parents=True, exist_ok=True)
        for entry in sdir.iterdir():
            if entry.name == "__pycache__":
                continue
            rel_entry = rel_dir / entry.name if rel_dir != Path(".") else Path(entry.name)
            rel_str = rel_entry.as_posix()
            dst_entry = ddir / entry.name
            if rel_str in copy_rels:
                shutil.copyfile(entry, dst_entry)
            elif entry.is_dir() and rel_entry in real_dirs:
                populate(rel_entry)
            else:
                dst_entry.symlink_to(entry)

    populate(Path("."))


def test_embedded_payload_matches_v036_sha256():
    data = pttt.unpack_v036_topk_topp_triton()
    assert hashlib.sha256(data).hexdigest() == pttt.TRITON_V036_SHA256
    text = data.decode("utf-8")
    assert "def apply_top_k_top_p_triton(" in text
    assert "def _levels_kernel(" in text
    assert "def _filter_kernel(" in text
    assert "def maybe_reserve" not in text  # lives in topk_topp_sampler.py
    assert "def reserve_workspace(" in text


def test_patch_apply_check_revert_and_drift_guard(tmp_path):
    installed = _vllm_installed_root()
    vroot = tmp_path / "vllm"
    rels = [pttt.TRITON_TARGET] + [p.target for p in pttt.PATCHES]
    orig_shas = _copy_targets(installed, vroot, rels)

    assert pttt.main(["--check", "--vllm-root", str(vroot)]) == 1
    assert pttt.main(["--apply", "--vllm-root", str(vroot)]) == 0
    assert pttt.main(["--check", "--vllm-root", str(vroot)]) == 0
    # Idempotent re-apply
    assert pttt.main(["--apply", "--vllm-root", str(vroot)]) == 0
    assert pttt.main(["--check", "--vllm-root", str(vroot)]) == 0

    assert (
        hashlib.sha256((vroot / pttt.TRITON_TARGET).read_bytes()).hexdigest()
        == pttt.TRITON_V036_SHA256
    )

    assert pttt.main(["--revert", "--vllm-root", str(vroot)]) == 0
    assert pttt.main(["--check", "--vllm-root", str(vroot)]) == 1
    for rel, sha in orig_shas.items():
        assert hashlib.sha256((vroot / rel).read_bytes()).hexdigest() == sha, rel

    # Drifted topk_topp_triton.py is refused without --force
    triton_file = vroot / pttt.TRITON_TARGET
    triton_file.write_text(triton_file.read_text() + "\n# drift\n")
    assert pttt.main(["--apply", "--vllm-root", str(vroot)]) == 1
    assert pttt.main(["--apply", "--force", "--vllm-root", str(vroot)]) == 0


def test_live_patched_topk_topp_imports_and_cpu_parity(tmp_path):
    """Import patched topk_topp_triton + topk_topp_sampler + states + sampler +
    gpu_sampler in a clean subprocess and verify APIs and exact CPU masking parity."""
    installed = _vllm_installed_root()
    overlay_pkg_root = tmp_path / "overlay"
    vroot = overlay_pkg_root / "vllm"
    copy_rels = {pttt.TRITON_TARGET} | {p.target for p in pttt.PATCHES}
    _build_symlinked_vllm_overlay(installed, vroot, copy_rels)
    assert pttt.main(["--apply", "--vllm-root", str(vroot)]) == 0

    probe = r"""
import inspect, types
import numpy as np
import torch

from vllm.v1.sample.ops import topk_topp_triton as ttt
from vllm.v1.sample.ops.topk_topp_sampler import (
    apply_top_k_top_p,
    apply_top_k_top_p_pytorch,
    maybe_reserve_topk_topp_workspace,
    register_top_k_top_p_warmups,
)
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler

# 1. Verify v0.36.0 hierarchical-histogram API surface & vocab bounds
import triton as _real_triton
assert ttt.is_supported(1) is False
assert ttt.is_supported(1 << 20) is False
# On CPU-only containers without GPUs, vllm.triton_utils exports TritonPlaceholder;
# bind real triton (installed in the image) to exercise split_chunk/num_splits math.
_orig_triton = ttt.triton
ttt.triton = _real_triton
try:
    assert ttt.split_chunk(129280, 4) % ttt.BLOCK == 0
    assert 1 <= ttt.num_splits(1, 108) <= ttt.MAX_SPLITS
    assert ttt.num_splits(1, 108) == ttt.MAX_SPLITS
    assert ttt.num_splits(512, 108) == 1
finally:
    ttt.triton = _orig_triton
ttt.reset_buffer_cache()

# 2. Verify maybe_reserve_topk_topp_workspace handles spec=None cleanly on CPU
cfg_no_spec = types.SimpleNamespace(speculative_config=None)
maybe_reserve_topk_topp_workspace(cfg_no_spec, torch.device("cpu"), 129280)

# 3. Verify signature consistency between Sampler._sample_random and GPUWatermarkSampler._sample_random
s_params = list(inspect.signature(Sampler._sample_random).parameters)
w_params = list(inspect.signature(GPUWatermarkSampler._sample_random).parameters)
assert s_params == w_params, (s_params, w_params)
assert "has_topp_only_rows" not in s_params

g_params = list(inspect.signature(SamplingStates.get_top_k_top_p).parameters)
assert g_params == ["self", "expanded_idx_mapping", "idx_mapping_np"], g_params

# 4. Verify apply_top_k_top_p accepts both new 3-arg and legacy has_topp_only_rows kwarg
#    and matches apply_top_k_top_p_pytorch identically on CPU.
torch.manual_seed(2026)
logits = torch.randn(4, 256, dtype=torch.float32)
k = torch.tensor([5, 256, 32, 1], dtype=torch.int32)
p = torch.tensor([0.9, 0.8, 1.0, 0.5], dtype=torch.float32)
ref = apply_top_k_top_p_pytorch(logits.clone(), k, p)

# Temporarily disable Triton path on CPU tensor to verify wrapper + legacy kwarg compatibility
import vllm.v1.sample.ops.topk_topp_sampler as tts
orig_supported = ttt.is_supported
ttt.is_supported = lambda vocab: False
try:
    out_new = apply_top_k_top_p(logits.clone(), k, p)
    out_legacy = apply_top_k_top_p(logits.clone(), k, p, has_topp_only_rows=True)
finally:
    ttt.is_supported = orig_supported

assert torch.equal(out_new, ref)
assert torch.equal(out_legacy, ref)

print("TOPK_TOPP_LIVE_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{overlay_pkg_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    res = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "TOPK_TOPP_LIVE_OK" in res.stdout
