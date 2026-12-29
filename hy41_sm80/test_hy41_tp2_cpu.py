# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Pure-CPU unit tests for Hy4.1-Flash SM80 TP=2 support.

Verifies without requiring GPUs or vLLM:
  1. TP=2 (PP=1) Engram head-range slicing (0..8 / 8..16), full 4-layer
     ownership (1, 11, 21, 31) on both ranks, and half LRU cache budget
     (total_cache_mib // 2 per rank) via Hy41OffloadFlashEmbeddingBridge.
  2. LatentUpProjection commutative-reduce guard (`reduce_commutative=False`)
     for non-linear FITQ 2.0 dynamic activation quantization under TP=2.
  3. H=16 dispatch logic in sparse_mla.py (`H in {16, 32, 64}`, `D in {512, 576}`,
     `values == 512`) and sparse_attention.cu `H=16` specialization.
  4. launch_hy41_tp2.sh bash syntax (`bash -n`) and `--smoke` / `--prod`
     `--dry-run` CLI output.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "serve"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hy41_sm80.hy41_vllm_plugin as plugin_mod
import hy41_sm80.sparse_mla as sparse_mla
from hy41_sm80.hy41_vllm_plugin import (
    HY41_DEFAULT_ENGRAM_CACHE_MIB,
    HY41_ENGRAM_LAYERS,
    HY41_NUM_LAYERS,
    Hy41OffloadFlashEmbeddingBridge,
    check_hy41_vllm_config,
    disable_latent_up_proj_commutative_reduce,
    engram_tp_head_range,
    stage_cache_budget_mib,
    stage_engram_layers,
)
from hy41_sm80.sparse_mla import (
    FUSED,
    REQUIRED_HY41_SM80_OPS,
    SPLIT_DSA_SPLITS,
    SPLIT_SWA_SPLITS,
    SUPPORTED_FUSED_HEADS,
    attend_rows,
    can_use_fused_sparse_attention,
    can_use_split_sparse_attention,
    clear_split_workspaces_for_testing,
    set_hy41_sm80_ops_for_testing,
    split_count_for_width,
)
from hy41_sm80.test_hy41_vllm_plugin_cpu import _build_synthetic_hy41_checkpoint


# ---------------------------------------------------------------------------
# 1. TP=2 Engram head-range, layer ownership, and LRU cache budget tests
# ---------------------------------------------------------------------------

def test_tp2_engram_head_range_and_budget():
    assert engram_tp_head_range(0, 1) == (0, 16)
    assert engram_tp_head_range(0, 2) == (0, 8)
    assert engram_tp_head_range(1, 2) == (8, 16)

    with pytest.raises(ValueError, match="tp_size"):
        engram_tp_head_range(0, 0)
    with pytest.raises(ValueError, match="out of range"):
        engram_tp_head_range(2, 2)
    with pytest.raises(ValueError, match="divisible"):
        engram_tp_head_range(0, 3)

    # PP=1, TP=2: both ranks own all 4 Engram layers and split total_cache_mib in half.
    assert stage_engram_layers((HY41_NUM_LAYERS,), 0) == HY41_ENGRAM_LAYERS == (1, 11, 21, 31)
    r0_mib = stage_cache_budget_mib(HY41_DEFAULT_ENGRAM_CACHE_MIB, (HY41_NUM_LAYERS,), 0, tp_size=2)
    r1_mib = stage_cache_budget_mib(HY41_DEFAULT_ENGRAM_CACHE_MIB, (HY41_NUM_LAYERS,), 0, tp_size=2)
    assert r0_mib == pytest.approx(HY41_DEFAULT_ENGRAM_CACHE_MIB / 2.0)
    assert r1_mib == pytest.approx(HY41_DEFAULT_ENGRAM_CACHE_MIB / 2.0)
    assert r0_mib + r1_mib == pytest.approx(HY41_DEFAULT_ENGRAM_CACHE_MIB)


def test_tp2_offload_bridge_layer_ownership_and_head_slices(tmp_path):
    ckpt_dir, ground_truth = _build_synthetic_hy41_checkpoint(tmp_path, num_rows=256, dim=96)

    bridge_tp0 = Hy41OffloadFlashEmbeddingBridge(
        ckpt_dir,
        pp_size=1,
        pp_rank=0,
        tp_size=2,
        tp_rank=0,
        total_cache_mib=8.0,  # 4.0 MiB per TP rank
        max_staged_tokens=32,
        pin_memory=False,
    )
    bridge_tp1 = Hy41OffloadFlashEmbeddingBridge(
        ckpt_dir,
        pp_size=1,
        pp_rank=0,
        tp_size=2,
        tp_rank=1,
        total_cache_mib=8.0,
        max_staged_tokens=32,
        pin_memory=False,
    )
    try:
        for rank, bridge, expected_heads in (
            (0, bridge_tp0, (0, 8)),
            (1, bridge_tp1, (8, 16)),
        ):
            assert bridge.pp_size == 1
            assert bridge.pp_partition == (42,)
            assert bridge.tp_size == 2
            assert bridge.tp_rank == rank
            assert bridge.local_layers == (1, 11, 21, 31)
            assert bridge.local_cache_mib == pytest.approx(4.0)
            assert (bridge.head_start, bridge.head_end) == expected_heads

            # Every Engram layer (1, 11, 21, 31) binds with 0 GPU bytes on both TP ranks.
            for lid in (1, 11, 21, 31):
                dummy_param = types.SimpleNamespace(data=np.ones((256, 96), dtype="<u2"))
                dummy_mod = types.SimpleNamespace(fp8=True, _uva_weight="old", _uva_scale="old")
                binding = bridge.bind_flash_embedding(dummy_mod, lid, dummy_param)
                assert binding.layer_idx == lid
                assert binding.gpu_table_bytes == 0
                assert dummy_param.data.shape == (0, 96)
                assert dummy_param.data.nbytes == 0

        # Full 16-head hash tensor split across TP0 (heads 0..7) and TP1 (heads 8..15).
        full_hashes = np.array(
            [[0, 1, 2, -1, 4, 5, 6, 7, 100, 101, 102, 103, -1, 200, 254, 255]],
            dtype=np.int64,
        )
        h0 = full_hashes[:, bridge_tp0.head_start : bridge_tp0.head_end]
        h1 = full_hashes[:, bridge_tp1.head_start : bridge_tp1.head_end]
        assert h0.shape == (1, 8)
        assert h1.shape == (1, 8)

        bridge_tp0.prefetch_step({lid: h0 for lid in (1, 11, 21, 31)})
        bridge_tp1.prefetch_step({lid: h1 for lid in (1, 11, 21, 31)})

        for lid in (1, 11, 21, 31):
            got0 = bridge_tp0.wait_and_fetch_u16(lid)
            got1 = bridge_tp1.wait_and_fetch_u16(lid)
            assert got0.shape == (1, 8, 96)
            assert got1.shape == (1, 8, 96)
            np.testing.assert_array_equal(got0[0, 0], ground_truth[lid][0])
            assert np.all(got0[0, 3] == 0)  # -1 padding on TP0
            np.testing.assert_array_equal(got1[0, 0], ground_truth[lid][100])
            assert np.all(got1[0, 4] == 0)  # -1 padding on TP1
            np.testing.assert_array_equal(got1[0, 7], ground_truth[lid][255])
    finally:
        bridge_tp0.close()
        bridge_tp1.close()


def test_tp2_check_config_ignores_stale_pp_env(monkeypatch):
    # Even if VLLM_PP_LAYER_PARTITION=26,16 is stale in env, PP=1 TP=2 should not fail.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "26,16")
    vllm_cfg = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(method="dfly"),
        parallel_config=types.SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=2),
    )
    check_hy41_vllm_config(vllm_cfg)


# ---------------------------------------------------------------------------
# 2. LatentUpProjection reduce_commutative=False guard
# ---------------------------------------------------------------------------

def test_disable_latent_up_proj_commutative_reduce():
    class LatentUpProjection:
        def __init__(self, rc: bool = True):
            self.reduce_commutative = rc

    class ReadOnlyLatentUpProjection:
        @property
        def reduce_commutative(self) -> bool:
            return True

    class OtherModule:
        def __init__(self):
            self.reduce_commutative = True

    up1 = LatentUpProjection(True)
    up2 = LatentUpProjection(False)
    ro = ReadOnlyLatentUpProjection()
    ro.fc2_latent_proj = object()
    other = OtherModule()

    fake_model = types.SimpleNamespace(modules=lambda: [up1, up2, ro, other])
    patched = disable_latent_up_proj_commutative_reduce(fake_model)
    assert patched == 2
    assert up1.reduce_commutative is False
    assert up2.reduce_commutative is False
    assert ro.reduce_commutative is False
    assert other.reduce_commutative is True


# ---------------------------------------------------------------------------
# 3. H=16 sparse_mla.py dispatch & sparse_attention.cu specialization checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("heads", [16, 32, 64])
@pytest.mark.parametrize("dim", [512, 576])
def test_can_use_fused_sparse_attention_supported_shapes(heads, dim):
    assert SUPPORTED_FUSED_HEADS == (16, 32, 64)
    assert can_use_fused_sparse_attention(FUSED, heads, dim, 512) is True
    assert can_use_fused_sparse_attention(FUSED + 17, heads, dim, 512) is True
    assert can_use_fused_sparse_attention(FUSED - 1, heads, dim, 512) is False


@pytest.mark.parametrize(
    "tokens,heads,dim,val_dim,ptr_ok,stride_ok",
    [
        (FUSED, 8, 576, 512, True, True),
        (FUSED, 24, 576, 512, True, True),
        (FUSED, 128, 576, 512, True, True),
        (FUSED, 16, 256, 512, True, True),
        (FUSED, 16, 576, 256, True, True),
        (FUSED, 16, 576, 512, False, True),
        (FUSED, 16, 576, 512, True, False),
    ],
)
def test_can_use_fused_sparse_attention_rejects_unsupported(
    tokens, heads, dim, val_dim, ptr_ok, stride_ok
):
    assert (
        can_use_fused_sparse_attention(
            tokens,
            heads,
            dim,
            val_dim,
            rows_ptr_aligned=ptr_ok,
            rows_stride_aligned=stride_ok,
        )
        is False
    )


def test_attend_rows_dispatches_h16_32_64_to_cuda_op(monkeypatch):
    calls: list[dict[str, Any]] = []

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], *, ptr: int = 64, stride0: int = 576):
            self.shape = shape
            self._ptr = ptr
            self._stride0 = stride0

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self, dim: int) -> int:
            assert dim == 0
            return self._stride0

        def contiguous(self):
            return self

        def int(self):
            return self

        def float(self):
            return self

        def new_empty(self, size: int):
            return _FakeTensor((size,))

    def _fake_sparse_attention(q, rows, index, counts, sinks, scale, values):
        calls.append(
            {
                "q_shape": q.shape,
                "rows_shape": rows.shape,
                "index_shape": index.shape,
                "scale": scale,
                "values": values,
            }
        )
        return _FakeTensor((q.shape[0], q.shape[1], values))

    fake_ops = types.SimpleNamespace(
        **{
            op: (_fake_sparse_attention if op == "sparse_attention" else (lambda *a, **k: None))
            for op in REQUIRED_HY41_SM80_OPS
        }
    )
    if sparse_mla.torch is None:
        monkeypatch.setattr(sparse_mla, "torch", types.SimpleNamespace())
    set_hy41_sm80_ops_for_testing(fake_ops)
    try:
        for heads in (16, 32, 64):
            q = _FakeTensor((FUSED, heads, 576))
            rows = _FakeTensor((1024, 576), ptr=64, stride0=576)
            index = _FakeTensor((FUSED, 512))
            sinks = _FakeTensor((heads,))
            out = attend_rows(q, rows, index, 0.125, sinks=sinks, values=512)
            assert out.shape == (FUSED, heads, 512)
        assert [c["q_shape"] for c in calls] == [
            (FUSED, 16, 576),
            (FUSED, 32, 576),
            (FUSED, 64, 576),
        ]
    finally:
        set_hy41_sm80_ops_for_testing(None)


def test_sparse_attention_cu_has_h16_and_no_fast_math():
    cu_text = (_REPO_ROOT / "hy41_sm80" / "csrc" / "sparse_attention.cu").read_text(encoding="utf-8")
    assert "heads == 16 || heads == 32 || heads == 64" in cu_text
    assert "std::integral_constant<int, 16> h16" in cu_text
    assert "if (heads == 16) dim == 512 ? run(h16, d512, two, n32) : run(h16, d576, two, n32);" in cu_text
    assert "attend_block_split" in cu_text
    assert "merge_attention_splits" in cu_text
    assert "sparse_attention_split(" in cu_text

    setup_text = (_REPO_ROOT / "hy41_sm80" / "setup_hy41_sm80.py").read_text(encoding="utf-8")
    assert '"--use_fast_math"' not in setup_text


def test_split_sparse_attention_dispatch_and_workspace_reuse(monkeypatch):
    monkeypatch.delenv("HY41_ATTN_FALLBACK", raising=False)
    assert "sparse_attention_split" in REQUIRED_HY41_SM80_OPS
    assert split_count_for_width(2048) == SPLIT_DSA_SPLITS == 7
    assert split_count_for_width(1024) == SPLIT_DSA_SPLITS == 7
    assert split_count_for_width(512) == SPLIT_SWA_SPLITS == 6
    # A 16-row decode step must fit one wave (one CTA per SM) on the 124-SM A100.
    assert 16 * max(SPLIT_DSA_SPLITS, SPLIT_SWA_SPLITS) <= 124

    for heads in (16, 32, 64):
        for dim in (512, 576):
            assert can_use_split_sparse_attention(1, heads, dim, 512) is True
            assert can_use_split_sparse_attention(FUSED - 1, heads, dim, 512) is True
            assert can_use_split_sparse_attention(0, heads, dim, 512) is False
            assert can_use_split_sparse_attention(FUSED, heads, dim, 512) is False

    monkeypatch.setenv("HY41_ATTN_FALLBACK", "1")
    assert can_use_split_sparse_attention(8, 32, 576, 512) is False
    monkeypatch.delenv("HY41_ATTN_FALLBACK", raising=False)

    calls: list[dict[str, Any]] = []

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], *, ptr: int = 64, stride0: int = 576, device: str = "cuda:0"):
            self.shape = shape
            self._ptr = ptr
            self._stride0 = stride0
            self.device = device

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self, dim: int) -> int:
            assert dim == 0
            return self._stride0

        def contiguous(self):
            return self

        def int(self):
            return self

        def float(self):
            return self

        def new_empty(self, size):
            shape = (size,) if isinstance(size, int) else tuple(size)
            return _FakeTensor(shape, ptr=self._ptr, device=self.device)

        def __getitem__(self, key):
            assert isinstance(key, tuple) and len(key) == 2
            s0, s1 = key
            n0 = s0.stop if isinstance(s0, slice) else 1
            n1 = s1.stop if isinstance(s1, slice) else 1
            return _FakeTensor((n0, n1) + self.shape[2:], ptr=self._ptr, device=self.device)

    def _fake_sparse_attention_split(
        q, rows, index, counts, sinks, scale, values, splits, po, pr, pt
    ):
        calls.append(
            {
                "q_shape": q.shape,
                "width": index.shape[1],
                "splits": splits,
                "po_shape": po.shape,
                "pr_shape": pr.shape,
                "pt_shape": pt.shape,
            }
        )
        return _FakeTensor((q.shape[0], q.shape[1], values))

    fake_ops = types.SimpleNamespace(
        **{
            op: (_fake_sparse_attention_split if op == "sparse_attention_split" else (lambda *a, **k: None))
            for op in REQUIRED_HY41_SM80_OPS
        }
    )
    # Use a minimal torch namespace without torch.empty so _get_split_workspace uses q.new_empty.
    monkeypatch.setattr(sparse_mla, "torch", types.SimpleNamespace())
    clear_split_workspaces_for_testing()
    set_hy41_sm80_ops_for_testing(fake_ops)
    try:
        q_dsa = _FakeTensor((8, 32, 576))
        rows_dsa = _FakeTensor((1024, 576), ptr=64, stride0=576)
        idx_dsa = _FakeTensor((8, 2048))
        out_dsa = attend_rows(q_dsa, rows_dsa, idx_dsa, 0.125, values=512)
        assert out_dsa.shape == (8, 32, 512)

        q_swa = _FakeTensor((8, 64, 512))
        rows_swa = _FakeTensor((1024, 512), ptr=64, stride0=512)
        idx_swa = _FakeTensor((8, 512))
        out_swa = attend_rows(q_swa, rows_swa, idx_swa, 0.125, sinks=_FakeTensor((64,)), values=512)
        assert out_swa.shape == (8, 64, 512)

        # Second call with same (device, H=32, V=512) reuses the cached static workspace.
        assert len(sparse_mla._SPLIT_WORKSPACES) == 2
        _ = attend_rows(_FakeTensor((16, 32, 576)), rows_dsa, _FakeTensor((16, 2048)), 0.125, values=512)
        assert len(sparse_mla._SPLIT_WORKSPACES) == 2

        assert calls[0]["splits"] == 7
        assert calls[0]["po_shape"] == (8, 7, 32, 512)
        assert calls[1]["splits"] == 6
        assert calls[1]["po_shape"] == (8, 6, 64, 512)
        assert calls[2]["splits"] == 7
        assert calls[2]["po_shape"] == (16, 7, 32, 512)
    finally:
        set_hy41_sm80_ops_for_testing(None)
        clear_split_workspaces_for_testing()


# ---------------------------------------------------------------------------
# 4. launch_hy41_tp2.sh syntax & --smoke / --prod dry-run validation
# ---------------------------------------------------------------------------

def test_launch_hy41_tp2_script_syntax_and_modes():
    script = _REPO_ROOT / "hy41_sm80" / "launch_hy41_tp2.sh"
    assert script.is_file()

    # Syntax check
    chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, chk.stderr

    # --smoke --dry-run
    smoke_raw = subprocess.run(
        ["bash", str(script), "--smoke", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    smoke_args = shlex.split(smoke_raw)
    assert not any(a.startswith("VLLM_PP_LAYER_PARTITION=") for a in smoke_args)
    assert "hy41-sm80-tp2" in smoke_args
    assert "vllm-hy41-fitq2:0.36.0-sm80" in smoke_args
    assert "/data2/models/Hy4.1-flash-FITQ2-4bpw" in smoke_args
    assert smoke_args[smoke_args.index("--tensor-parallel-size") + 1] == "2"
    assert smoke_args[smoke_args.index("--pipeline-parallel-size") + 1] == "1"
    assert smoke_args[smoke_args.index("--max-model-len") + 1] == "16384"
    assert "--enforce-eager" in smoke_args
    assert "--speculative-config" not in smoke_args

    # --prod --dry-run
    prod_raw = subprocess.run(
        ["bash", str(script), "--prod", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    prod_args = shlex.split(prod_raw)
    assert not any(a.startswith("VLLM_PP_LAYER_PARTITION=") for a in prod_args)
    assert "hy41-sm80-tp2" in prod_args
    assert prod_args[prod_args.index("--tensor-parallel-size") + 1] == "2"
    assert prod_args[prod_args.index("--pipeline-parallel-size") + 1] == "1"
    assert prod_args[prod_args.index("--max-model-len") + 1] == "262144"
    assert "--enforce-eager" not in prod_args
    assert "--speculative-config" in prod_args
    spec_val = json.loads(prod_args[prod_args.index("--speculative-config") + 1])
    assert spec_val == {"method": "dfly", "num_speculative_tokens": 7}
    assert "-cc.cudagraph_mode=PIECEWISE" in prod_args
    assert "--enable-auto-tool-choice" in prod_args
    assert prod_args[prod_args.index("--reasoning-parser") + 1] == "hy_v4"
    assert prod_args[prod_args.index("--tool-call-parser") + 1] == "hy_v4"
