# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU-only unit tests for serve/patch_draft_temp_scale.py (vLLM 0.36.0 PR #72219).

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_draft_temp_scale.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import patch_draft_temp_scale as pdts  # noqa: E402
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
    """Create a lightweight temp vllm package tree symlinking untouched entries and
    copying target files so a fresh subprocess can import the patched vllm live."""
    dst_root.mkdir(parents=True, exist_ok=True)
    # Build set of ancestor dirs that must be real directories (not symlinks).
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


def test_patch_apply_check_revert_and_preserves_74588(tmp_path):
    """Apply, idempotent re-apply, check, verify PR #74588 NaN guards survive, and
    revert cleanly to exact original SHA-256 digests."""
    installed = _vllm_installed_root()
    vroot = tmp_path / "vllm"
    rels = [p.target for p in pdts.PATCHES]
    orig_shas = _copy_targets(installed, vroot, rels)

    assert pdts.main(["--check", "--vllm-root", str(vroot)]) == 1
    assert pdts.main(["--apply", "--vllm-root", str(vroot)]) == 0
    assert pdts.main(["--check", "--vllm-root", str(vroot)]) == 0
    # Idempotent re-apply
    assert pdts.main(["--apply", "--vllm-root", str(vroot)]) == 0
    assert pdts.main(["--check", "--vllm-root", str(vroot)]) == 0

    # Verify PR #74588 NaN draft-logit guards are preserved alongside PR #72219.
    rsu = (vroot / "v1/worker/gpu/spec_decode/rejection_sampler_utils.py").read_text()
    assert "# dsv41-sm80-fix: #74588" in rsu
    assert "if draft_lse != draft_lse:" in rsu
    assert "log_ratio == log_ratio" in rsu
    assert "draft_log_probs == draft_log_probs" in rsu
    assert "prefix_joint_ratio != prefix_joint_ratio" in rsu
    assert "/ draft_temp" in rsu
    assert "/ temp" not in rsu  # every draft-logit temperature division uses draft_temp

    assert pdts.main(["--revert", "--vllm-root", str(vroot)]) == 0
    assert pdts.main(["--check", "--vllm-root", str(vroot)]) == 1
    for rel, sha in orig_shas.items():
        assert hashlib.sha256((vroot / rel).read_bytes()).hexdigest() == sha, rel


def test_composes_with_topk_topp_triton_both_orders(tmp_path):
    """patch_draft_temp_scale and patch_topk_topp_triton share states.py, sampler.py,
    and model_runner.py on disjoint lines; verify both apply/revert orders."""
    installed = _vllm_installed_root()
    all_rels = sorted({p.target for p in pdts.PATCHES} | {p.target for p in pttt.PATCHES} | {pttt.TRITON_TARGET})

    for name, first, second in [
        ("draft_first", pdts, pttt),
        ("topk_first", pttt, pdts),
    ]:
        vroot = tmp_path / name / "vllm"
        orig = _copy_targets(installed, vroot, all_rels)
        assert first.main(["--apply", "--vllm-root", str(vroot)]) == 0
        assert second.main(["--apply", "--vllm-root", str(vroot)]) == 0
        assert first.main(["--check", "--vllm-root", str(vroot)]) == 0
        assert second.main(["--check", "--vllm-root", str(vroot)]) == 0
        # Revert first BEFORE second (out-of-order!)
        assert first.main(["--revert", "--vllm-root", str(vroot)]) == 0
        assert second.main(["--check", "--vllm-root", str(vroot)]) == 0
        assert second.main(["--revert", "--vllm-root", str(vroot)]) == 0
        for rel, sha in orig.items():
            assert hashlib.sha256((vroot / rel).read_bytes()).hexdigest() == sha, (name, rel)


def test_live_patched_config_and_sampling_states(tmp_path):
    """Import patched vllm modules in a clean subprocess and verify SpeculativeConfig
    (explicit + VLLM_DSV41_DRAFT_TEMP_SCALE env fallback) and SamplingStates."""
    installed = _vllm_installed_root()
    overlay_pkg_root = tmp_path / "overlay"
    vroot = overlay_pkg_root / "vllm"
    copy_rels = {p.target for p in pdts.PATCHES}
    _build_symlinked_vllm_overlay(installed, vroot, copy_rels)
    assert pdts.main(["--apply", "--vllm-root", str(vroot)]) == 0

    probe = r"""
import os, sys, types
import numpy as np
import pytest
import torch

from vllm.config.speculative import SpeculativeConfig, _METHOD_SPECIFIC_OPTIONS
from vllm.sampling_params import SamplingParams, _MAX_TEMP
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import DraftModelSpeculatorConfig

assert "draft_temperature_scale" in _METHOD_SPECIFIC_OPTIONS
assert "draft_temperature_scale" in DraftModelSpeculatorConfig.supported_options
assert "draft_temperature_scale" in DSparkSpeculatorConfig.supported_options
assert "draft_temperature_scale" in EagleSpeculatorConfig.supported_options

# Test SamplingStates directly with CPU-backed mock UvaBackedTensor so no GPU is required.
import vllm.v1.worker.gpu.sample.states as st_mod

class _CpuUva:
    def __init__(self, shape, dtype):
        self.cpu = torch.zeros(shape, dtype=dtype)
        self.gpu = self.cpu
        self.np = self.cpu.numpy()
        self.copies = 0
    def copy_to_uva(self):
        self.copies += 1

st_mod.UvaBackedTensor = _CpuUva

# 1. Default / scale=1.0 -> aliases temperature tensor zero-cost
s1 = st_mod.SamplingStates(4, 1000, types.SimpleNamespace(draft_temperature_scale=None))
assert s1.draft_temperature_scale == 1.0
assert s1.draft_temperature is s1.temperature

s1b = st_mod.SamplingStates(4, 1000, types.SimpleNamespace(draft_temperature_scale=1.0))
assert s1b.draft_temperature is s1b.temperature

# 2. scale=0.7 -> independent buffer with _MAX_TEMP floor and 0 -> 0 preservation
s7 = st_mod.SamplingStates(4, 1000, types.SimpleNamespace(draft_temperature_scale=0.7))
assert s7.draft_temperature is not s7.temperature
s7.add_request(0, SamplingParams(temperature=1.0))
s7.add_request(1, SamplingParams(temperature=0.0))
s7.add_request(2, SamplingParams(temperature=0.01))
s7.apply_staged_writes()
assert np.isclose(s7.draft_temperature.np[0], 0.7, atol=1e-6)
assert s7.draft_temperature.np[1] == 0.0
assert np.isclose(s7.draft_temperature.np[2], _MAX_TEMP, atol=1e-6)
assert s7.draft_temperature.copies == 1

# 3. scale=0.0 -> all draft temperatures 0.0
s0 = st_mod.SamplingStates(4, 1000, types.SimpleNamespace(draft_temperature_scale=0.0))
s0.add_request(0, SamplingParams(temperature=1.0))
assert s0.draft_temperature.np[0] == 0.0

# 4. Validate SpeculativeConfig __post_init__ env + explicit rules on minimal object
def _run_post_init_prefix(draft_sample_method, draft_temperature_scale, env_val=None):
    if env_val is None:
        os.environ.pop("VLLM_DSV41_DRAFT_TEMP_SCALE", None)
    else:
        os.environ["VLLM_DSV41_DRAFT_TEMP_SCALE"] = env_val
    # Exercise exact __post_init__ validation block via a dummy instance up to subfolder check.
    obj = object.__new__(SpeculativeConfig)
    obj.draft_sample_method = draft_sample_method
    obj.draft_temperature_scale = draft_temperature_scale
    obj.subfolder = "stop_sentinel"
    obj.model = "stop_sentinel"
    try:
        SpeculativeConfig.__post_init__(obj)
    except ValueError as exc:
        if "cannot be combined with model" in str(exc):
            return obj.draft_sample_method, obj.draft_temperature_scale
        raise
    return obj.draft_sample_method, obj.draft_temperature_scale

assert _run_post_init_prefix("probabilistic", 0.7) == ("probabilistic", 0.7)
assert _run_post_init_prefix("probabilistic", 0.0) == ("greedy", 0.0)
assert _run_post_init_prefix("probabilistic", None, "0.75") == ("probabilistic", 0.75)
assert _run_post_init_prefix("probabilistic", 0.6, "0.75") == ("probabilistic", 0.6)
assert _run_post_init_prefix("greedy", None, "1.0") == ("greedy", None)
assert _run_post_init_prefix("probabilistic", None, "0.0") == ("greedy", 0.0)

for bad_args in [
    ("greedy", 0.7, None),
    ("greedy", None, "0.7"),
    ("probabilistic", None, "-0.2"),
    ("probabilistic", None, "nan"),
]:
    try:
        _run_post_init_prefix(*bad_args)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Expected ValueError for {bad_args}")

print("LIVE_SUBPROCESS_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{overlay_pkg_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    res = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "LIVE_SUBPROCESS_OK" in res.stdout


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=-1, keepdims=True)


@pytest.mark.parametrize("scale", [0.5, 0.7, 1.0, 1.3])
def test_lossless_standard_and_block_verification_exact_marginal(scale: float):
    """Analytically prove 0% KL bias for both standard and block speculative verification
    when draft tokens are drawn from softmax(z_d / T_draft) and verified with
    draft_logits / T_draft (T_target = 1.0, T_draft = scale * T_target)."""
    rng = np.random.default_rng(20261231)
    V = 32
    T_target = 1.0
    T_draft = scale * T_target

    z_t = rng.normal(0.0, 1.5, size=V).astype(np.float64)
    z_d = z_t + rng.normal(0.0, 0.6, size=V).astype(np.float64)

    p = _softmax(z_t / T_target)
    q = _softmax(z_d / T_draft)

    # 1. Exact single-step (standard) rejection sampling marginal:
    #    P_out(x) = q(x) * min(1, p(x)/q(x)) + (1 - sum_y min(p(y), q(y))) * r(x)
    #    where r(x) = max(p(x) - q(x), 0) / Z.
    accept = np.minimum(p, q)
    residual = np.maximum(p - q, 0.0)
    Z = residual.sum()
    p_out_std = accept + (1.0 - accept.sum()) * (residual / Z if Z > 0 else 0.0)
    kl_std = float(np.sum(p * np.log(np.clip(p, 1e-15, None) / np.clip(p_out_std, 1e-15, None))))
    assert np.allclose(p_out_std, p, atol=1e-12)
    assert abs(kl_std) < 1e-12

    # 2. Exact 2-step block verification marginal (Sun et al., block verification):
    #    Joint target P(x1, x2) = p1(x1) p2(x2|x1), draft Q(x1, x2) = q1(x1) q2(x2|x1).
    #    Verify marginal on x1 and joint on (x1, x2) match P identically!
    z_t2 = rng.normal(0.0, 1.4, size=(V, V)).astype(np.float64)
    z_d2 = z_t2 + rng.normal(0.0, 0.5, size=(V, V)).astype(np.float64)
    p2 = _softmax(z_t2 / T_target)
    q2 = _softmax(z_d2 / T_draft)

    # Step 1 cumulative ratio p_1(x1) = min(1, p1(x1)/q1(x1))
    # Residual mass at step 2: R2(x1) = sum_{x2} max(p_1(x1) * p2(x2|x1) - q2(x2|x1), 0)
    # Block acceptance prob at step 1: h1(x1) = R2(x1) / (R2(x1) + 1 - p_1(x1)) if denom > 0 else 1
    p_joint_out = np.zeros((V, V), dtype=np.float64)
    p1_ratio = np.minimum(1.0, p / q)
    # Probability of rejecting at step 0 (before accepting x1) and resampling from r1:
    prob_reject_0 = 0.0
    for x1 in range(V):
        r2 = np.maximum(p1_ratio[x1] * p2[x1] - q2[x1], 0.0)
        R2 = r2.sum()
        denom = R2 + 1.0 - p1_ratio[x1]
        h1 = (R2 / denom) if denom > 0 else 1.0
        # Given draft (x1, x2):
        # - With prob min(1, p_1(x1) * p2(x2|x1) / q2(x2|x1)), both accepted!
        p_both_cond = np.minimum(1.0, p1_ratio[x1] * p2[x1] / q2[x1])
        # - Otherwise, step 2 rejected; with prob h1 accept x1 and resample x2 from r2/R2;
        #   with prob (1 - h1) reject x1 too (contributes to step-0 resample).
        prob_acc2 = q[x1] * np.sum(q2[x1] * p_both_cond)
        prob_rej2 = q[x1] - prob_acc2
        # Accepted both -> lands on (x1, x2)
        p_joint_out[x1] += q[x1] * q2[x1] * p_both_cond
        # Accepted x1 only -> resamples x2 from r2/R2
        if R2 > 0:
            p_joint_out[x1] += prob_rej2 * h1 * (r2 / R2)
        prob_reject_0 += prob_rej2 * (1.0 - h1)
    # Resampled at step 0 -> x1 ~ residual/Z, then next step draws x2 ~ p2[x1]
    if Z > 0:
        for x1 in range(V):
            p_joint_out[x1] += prob_reject_0 * (residual[x1] / Z) * p2[x1]

    p_joint_true = p[:, None] * p2
    assert np.allclose(p_joint_out, p_joint_true, atol=1e-11)
    kl_block = float(
        np.sum(
            p_joint_true
            * np.log(np.clip(p_joint_true, 1e-15, None) / np.clip(p_joint_out, 1e-15, None))
        )
    )
    assert abs(kl_block) < 1e-11

    # 3. Contrast: dividing draft logits by T_target instead of T_draft when scale != 1.0
    #    corrupts the verification ratio and introduces measurable bias!
    if not math.isclose(scale, 1.0):
        q_wrong = _softmax(z_d / T_target)
        accept_wrong = np.minimum(1.0, p / q_wrong)
        res_wrong = np.maximum(p - q_wrong, 0.0)
        Zw = res_wrong.sum()
        p_out_wrong = q * accept_wrong + (1.0 - np.sum(q * accept_wrong)) * (res_wrong / Zw)
        tv_wrong = 0.5 * float(np.sum(np.abs(p_out_wrong - p)))
        assert tv_wrong > 1e-2, f"Expected mismatch with unscaled draft_temp, got TV={tv_wrong}"
