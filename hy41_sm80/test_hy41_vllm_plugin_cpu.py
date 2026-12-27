# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Pure-CPU unit tests for the Hy4.1-Flash SM80 vLLM plugin stack.

Verifies without requiring GPUs, PyTorch, or vLLM:
  1. PP=2 (25,17) decoder-layer, Engram-table, and 6 GiB LRU budget ownership.
  2. DFly 2.1 target cache layer aliasing (25, 29, 33, 37, 41) on Stage 1 and
     config quantization bridging.
  3. FITQ 2.0 weight-role dispatch for kv_b_proj, .engram_layer., int8row
     embed_tokens, plain8 lm_head, fq* MoE experts (d_latent=1536, top-16,
     512 experts, TP=1), and giant Engram tables.
  4. Zero full-table GPU allocation via Hy41OffloadFlashEmbeddingBridge on a
     synthetic 4-table FITQ 2.0 Hy4.1 checkpoint (Stage 0 + Stage 1).
  5. _hy41_sm80_C op ABI validation, sparse_mla workspace sizing, and indexer
     runs() / e4m3_values() math.
  6. launch_hy41_pp2.sh bash syntax and --smoke / --prod --dry-run CLI output.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import struct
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

from fitq2_loader import (  # type: ignore[import-not-found]
    FITQ2_ALIGN_BYTES,
    FITQ2_SHARD_ALIGN_BYTES,
    logical_weights_sha256_v2,
)
from hy41_sm80.hy41_engram_offload import f32_to_bf16_u16
from hy41_sm80.hy41_vllm_plugin import (
    HY41_DEFAULT_ENGRAM_CACHE_MIB,
    HY41_DEFAULT_ENGRAM_PREFETCH_WORKERS,
    HY41_DEFAULT_PP_PARTITION,
    HY41_DFLY_TARGET_LAYERS,
    HY41_ENGRAM_LAYERS,
    HY41_MOE_D_LATENT,
    HY41_MOE_NUM_EXPERTS,
    HY41_MOE_TOP_K,
    HY41_NUM_LAYERS,
    Fitq2Hy4FlashConfig,
    Hy41OffloadFlashEmbeddingBridge,
    check_hy41_vllm_config,
    classify_hy41_weight_role,
    e4m3_values,
    is_engram_preload_enabled,
    is_engram_table_weight,
    is_engram_verify_enabled,
    parse_pp_layer_partition,
    prepare_hy41_vllm_config,
    runs,
    should_unpack_hy41_to_bf16,
    stage_cache_budget_mib,
    stage_dfly_target_layers,
    stage_engram_layers,
    stage_layer_range,
)
from hy41_sm80.hy4dfly import (
    DFLY_TARGET_LAYERS,
    Fitq2Hy4DFlyConfig,
    dfly_target_layer_map,
    validate_dfly_pp_stage_ownership,
)
from hy41_sm80.sparse_mla import (
    REQUIRED_HY41_SM80_OPS,
    load_hy41_sm80_ops,
    set_hy41_sm80_ops_for_testing,
    workspace,
)


# ---------------------------------------------------------------------------
# Synthetic 4-table FITQ 2.0 Hy4.1 checkpoint builder (matches manifest layout)
# ---------------------------------------------------------------------------

def _align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _write_fitq2_shard(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
) -> tuple[int, int, str]:
    st_hdr: dict[str, Any] = {
        "__metadata__": {"format": "fitq", "tile_order": "input_major"}
    }
    chunks: list[bytes] = []
    pos = 0
    pad_idx = 0
    for name, dtype, shape, raw in entries:
        aligned = _align_up(pos, FITQ2_ALIGN_BYTES)
        if aligned > pos:
            pad_len = aligned - pos
            st_hdr[f"__fitq_pad_{pad_idx}"] = {
                "dtype": "U8",
                "shape": [pad_len],
                "data_offsets": [pos, aligned],
            }
            chunks.append(b"\x00" * pad_len)
            pos = aligned
            pad_idx += 1
        st_hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [pos, pos + len(raw)],
        }
        chunks.append(raw)
        pos += len(raw)

    hdr_bytes = json.dumps(st_hdr, separators=(",", ":")).encode("utf-8")
    pad_hdr = _align_up(8 + len(hdr_bytes), FITQ2_ALIGN_BYTES) - (8 + len(hdr_bytes))
    hdr_bytes += b" " * pad_hdr
    data_offset = 8 + len(hdr_bytes)

    total_unaligned = data_offset + pos
    total_aligned = _align_up(total_unaligned, FITQ2_SHARD_ALIGN_BYTES)
    if total_aligned > total_unaligned:
        pad_len = total_aligned - total_unaligned
        st_hdr["__fitq_shard_pad"] = {
            "dtype": "U8",
            "shape": [pad_len],
            "data_offsets": [pos, pos + pad_len],
        }
        chunks.append(b"\x00" * pad_len)
        hdr_bytes = json.dumps(st_hdr, separators=(",", ":")).encode("utf-8")
        pad_hdr = _align_up(8 + len(hdr_bytes), FITQ2_ALIGN_BYTES) - (8 + len(hdr_bytes))
        hdr_bytes += b" " * pad_hdr
        data_offset = 8 + len(hdr_bytes)
        total_aligned = _align_up(data_offset + pos + pad_len, FITQ2_SHARD_ALIGN_BYTES)
        extra = total_aligned - (data_offset + pos + pad_len)
        if extra > 0:
            chunks[-1] = b"\x00" * (pad_len + extra)
            st_hdr["__fitq_shard_pad"]["data_offsets"] = [pos, pos + pad_len + extra]
            st_hdr["__fitq_shard_pad"]["shape"] = [pad_len + extra]
            hdr_bytes = json.dumps(st_hdr, separators=(",", ":")).encode("utf-8")
            pad_hdr = _align_up(8 + len(hdr_bytes), FITQ2_ALIGN_BYTES) - (8 + len(hdr_bytes))
            hdr_bytes += b" " * pad_hdr
            data_offset = 8 + len(hdr_bytes)

    payload = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    path.write_bytes(payload)
    sha = hashlib.sha256(payload).hexdigest()
    return data_offset, len(payload), sha


def _build_synthetic_hy41_checkpoint(
    tmp_path: Path,
    *,
    num_rows: int = 256,
    dim: int = 96,
) -> tuple[Path, dict[int, np.ndarray]]:
    rng = np.random.default_rng(42)
    folder = tmp_path / "hy41_synth_ckpt"
    folder.mkdir(parents=True, exist_ok=True)

    (folder / "config.json").write_text(
        json.dumps(
            {
                "model_type": "hy_v4_flash",
                "num_hidden_layers": HY41_NUM_LAYERS,
                "engram_layer_ids": [lid + 1 for lid in HY41_ENGRAM_LAYERS],
            }
        ),
        encoding="utf-8",
    )

    shards_meta: list[dict[str, Any]] = []
    tensors_meta: dict[str, Any] = {}
    tensor_sha256: dict[str, str] = {}
    weight_map: dict[str, str] = {}
    ground_truth: dict[int, np.ndarray] = {}

    for shard_idx, lid in enumerate(HY41_ENGRAM_LAYERS):
        tname = f"model.layers.{lid}.engram_layer.multi_head_embedding.embedding.weight"
        arr_f32 = rng.standard_normal((num_rows, dim), dtype=np.float32)
        arr_u16 = f32_to_bf16_u16(arr_f32)
        ground_truth[lid] = arr_u16
        raw = arr_u16.tobytes()

        shard_file = f"model-{shard_idx + 1:05d}-of-{len(HY41_ENGRAM_LAYERS):05d}.safetensors"
        data_offset, nbytes, sha = _write_fitq2_shard(
            folder / shard_file,
            [(tname, "BF16", [num_rows, dim], raw)],
        )
        shards_meta.append(
            {
                "file": shard_file,
                "bytes": nbytes,
                "data_offset": data_offset,
                "sha256": sha,
                "group": "tables",
            }
        )
        tensors_meta[tname] = {
            "kind": "exact",
            "role": "table",
            "layer": lid,
            "dtype": "BF16",
            "shape": [num_rows, dim],
            "shard": shard_idx,
            "parts": {"data": tname},
        }
        tensor_sha256[tname] = hashlib.sha256(raw).hexdigest()
        weight_map[tname] = shard_file

    weights_sha = logical_weights_sha256_v2(tensor_sha256, tensors_meta)
    manifest: dict[str, Any] = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "snapshot": "2.0",
            "a8_block_size": 128,
            "partial": None,
            "names": {
                "embedding": "model.embed_tokens.weight",
                "experts": "mlp.experts",
                "head": "lm_head.weight",
                "layers": "model.layers.",
            },
            "shards": shards_meta,
            "tensor_sha256": tensor_sha256,
            "weights_sha256": weights_sha,
            "signature": "0" * 64,
        },
        "tensors": tensors_meta,
    }
    placeholder = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["meta"]["signature"] = hashlib.sha256(placeholder).hexdigest()
    (folder / "fitq_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )
    return folder, ground_truth


# ---------------------------------------------------------------------------
# 1. PP=2 (25,17) layer, Engram, and cache budget ownership tests
# ---------------------------------------------------------------------------

def test_pp2_25_17_layer_and_engram_ownership():
    part = parse_pp_layer_partition("25,17")
    assert part == HY41_DEFAULT_PP_PARTITION == (25, 17)
    assert stage_layer_range(part, 0) == (0, 25)
    assert stage_layer_range(part, 1) == (25, 42)

    assert stage_engram_layers(part, 0) == (1, 11, 21)
    assert stage_engram_layers(part, 1) == (31,)

    # 6144 MiB total -> 4608 MiB (4.5 GiB) Stage 0 + 1536 MiB (1.5 GiB) Stage 1
    s0_mib = stage_cache_budget_mib(HY41_DEFAULT_ENGRAM_CACHE_MIB, part, 0)
    s1_mib = stage_cache_budget_mib(HY41_DEFAULT_ENGRAM_CACHE_MIB, part, 1)
    assert s0_mib == pytest.approx(4608.0)
    assert s1_mib == pytest.approx(1536.0)
    assert s0_mib + s1_mib == pytest.approx(HY41_DEFAULT_ENGRAM_CACHE_MIB)


def test_parse_pp_layer_partition_rejects_invalid():
    with pytest.raises(ValueError, match="sums to"):
        parse_pp_layer_partition("20,20")
    with pytest.raises(ValueError, match="positive"):
        parse_pp_layer_partition("0,42")
    with pytest.raises(ValueError, match="Non-integer"):
        parse_pp_layer_partition("25,abc")
    with pytest.raises(ValueError, match="out of range"):
        stage_layer_range((25, 17), 2)


# ---------------------------------------------------------------------------
# 2. DFly 2.1 target layer aliasing & config bridging tests
# ---------------------------------------------------------------------------

def test_dfly_pp2_stage1_ownership_and_aliasing():
    part = parse_pp_layer_partition("25,17")
    assert stage_dfly_target_layers(part, 0) == ()
    assert stage_dfly_target_layers(part, 1) == DFLY_TARGET_LAYERS == (25, 29, 33, 37, 41)

    final_stage, targets = validate_dfly_pp_stage_ownership(part)
    assert final_stage == 1
    assert targets == (25, 29, 33, 37, 41)

    # Putting layer 25 on Stage 0 must fail validation loudly.
    with pytest.raises(ValueError, match="outside final PP stage"):
        validate_dfly_pp_stage_ownership((26, 16))

    # Target attention layer name aliasing map for Stage 1 sparse DSA layers.
    stage1_attn_names = [
        f"model.layers.{lid}.self_attn.attn" for lid in range(25, 42)
    ]
    mapping = dfly_target_layer_map(stage1_attn_names)
    assert mapping == {
        0: "model.layers.25.self_attn.attn",
        1: "model.layers.29.self_attn.attn",
        2: "model.layers.33.self_attn.attn",
        3: "model.layers.37.self_attn.attn",
        4: "model.layers.41.self_attn.attn",
    }

    # Missing layer 25 must fail loudly.
    with pytest.raises(ValueError, match="missing from stage"):
        dfly_target_layer_map([f"model.layers.{lid}.self_attn.attn" for lid in (29, 33, 37, 41)])


def test_dfly_config_adapt_preserves_target_fitq_and_clears_draft(monkeypatch):
    seen: dict[str, object] = {}

    @classmethod  # type: ignore[misc]
    def _fake_parent_adapt(cls, spec):
        seen["target_during"] = spec.target_model_config.quantization
        seen["draft_during"] = spec.draft_model_config.quantization
        spec.draft_model_config.model_weights = spec.target_model_config.model_weights

    base_cls = Fitq2Hy4DFlyConfig.__mro__[1]
    monkeypatch.setattr(base_cls, "adapt_draft_model_config", _fake_parent_adapt, raising=False)

    spec = types.SimpleNamespace(
        target_model_config=types.SimpleNamespace(
            quantization="fitq",
            model_weights="/data2/models/Hy4.1-flash-FITQ2-4bpw",
        ),
        draft_model_config=types.SimpleNamespace(
            quantization="fitq",
            model_weights="",
        ),
    )
    Fitq2Hy4DFlyConfig.adapt_draft_model_config(spec)
    assert seen == {"target_during": None, "draft_during": None}
    assert spec.target_model_config.quantization == "fitq"
    assert spec.draft_model_config.quantization is None
    assert spec.draft_model_config.model_weights == "/data2/models/Hy4.1-flash-FITQ2-4bpw"


def test_check_and_prepare_hy41_vllm_config(monkeypatch):
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "25,17")
    text_cfg = types.SimpleNamespace(head_dtype="float32")
    hf_cfg = types.SimpleNamespace(head_dtype="float32", get_text_config=lambda: text_cfg)
    vllm_cfg = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(method="dfly"),
        model_config=types.SimpleNamespace(hf_config=hf_cfg),
    )
    prepare_hy41_vllm_config(vllm_cfg)
    assert hf_cfg.head_dtype == "model"
    assert text_cfg.head_dtype == "model"

    bad_spec_cfg = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(method="eagle"),
        model_config=types.SimpleNamespace(hf_config=hf_cfg),
    )
    with pytest.raises(NotImplementedError, match="DFly 2.1"):
        check_hy41_vllm_config(bad_spec_cfg)


# ---------------------------------------------------------------------------
# 3. FITQ 2.0 weight-role dispatch tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "name,rec,expected_role,expected_unpack",
    [
        (
            "model.layers.5.self_attn.kv_b_proj.weight",
            {"kind": "packed", "role": "attn"},
            "unpack_bf16_kv_b_proj",
            True,
        ),
        (
            "model.layers.1.engram_layer.value_proj.weight",
            {"kind": "packed", "role": "engram"},
            "unpack_bf16_engram_proj",
            True,
        ),
        (
            "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
            {"kind": "exact", "role": "table"},
            "engram_table_offload",
            False,
        ),
        (
            "model.embed_tokens.weight",
            {"kind": "int8row", "role": "embedding"},
            "unpack_bf16_embed_int8row",
            True,
        ),
        (
            "lm_head.weight",
            {"kind": "plain8", "role": "head"},
            "fitq2_lm_head_plain8",
            False,
        ),
        (
            "model.layers.1.mlp.experts.0.gate_up_proj.weight",
            {"kind": "packed", "code": "fq4p5", "role": "expert"},
            "fitq2_moe_expert",
            False,
        ),
        (
            "model.layers.0.self_attn.q_a_proj.weight",
            {"kind": "packed", "role": "attn"},
            "fitq2_linear",
            False,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            {"kind": "exact", "role": "norm"},
            "exact_passthrough",
            False,
        ),
        (
            "draft_model.layers.0.mlp.down_proj.weight",
            {"kind": "exact", "role": "dfly"},
            "exact_passthrough",
            False,
        ),
    ],
)
def test_hy41_weight_role_dispatch(name, rec, expected_role, expected_unpack):
    assert classify_hy41_weight_role(name, rec) == expected_role
    assert should_unpack_hy41_to_bf16(name, rec) is expected_unpack


def test_fitq2_hy4_flash_config_quant_method_and_moe_geometry():
    cfg = Fitq2Hy4FlashConfig()
    assert cfg.may_unpack("model.layers.9.self_attn.kv_b_proj.weight") is True
    assert cfg.may_unpack("model.layers.11.engram_layer.key_proj.weight") is True
    assert cfg.may_unpack("model.layers.11.engram_layer.multi_head_embedding.embedding.weight") is False
    assert is_engram_table_weight("model.layers.31.engram_layer.multi_head_embedding.embedding.weight") is True

    # kv_b_proj & engram_layer projections bypass FITQ2 linear and unpack to BF16.
    assert cfg.get_quant_method(object(), "model.layers.5.self_attn.kv_b_proj") is not None
    assert cfg.get_quant_method(object(), "model.layers.1.engram_layer.value_proj") is not None

    # Verify Hy4.1-Flash Latent MoE constants (d_latent=1536, top-16, 512 experts).
    assert (HY41_MOE_D_LATENT, HY41_MOE_NUM_EXPERTS, HY41_MOE_TOP_K) == (1536, 512, 16)


# ---------------------------------------------------------------------------
# 4. Zero full-table GPU allocation & host-streaming Engram offload bridge
# ---------------------------------------------------------------------------

def test_offload_bridge_zero_gpu_allocation_and_pp2_split(tmp_path):
    ckpt_dir, ground_truth = _build_synthetic_hy41_checkpoint(tmp_path, num_rows=256, dim=96)

    bridge_s0 = Hy41OffloadFlashEmbeddingBridge(
        ckpt_dir,
        pp_partition=(25, 17),
        pp_rank=0,
        total_cache_mib=8.0,  # 6 MiB Stage 0 / 2 MiB Stage 1
        max_staged_tokens=32,
        pin_memory=False,
    )
    bridge_s1 = Hy41OffloadFlashEmbeddingBridge(
        ckpt_dir,
        pp_partition=(25, 17),
        pp_rank=1,
        total_cache_mib=8.0,
        max_staged_tokens=32,
        pin_memory=False,
    )
    try:
        assert bridge_s0.local_layers == (1, 11, 21)
        assert bridge_s1.local_layers == (31,)
        assert bridge_s0.local_cache_mib == pytest.approx(6.0)
        assert bridge_s1.local_cache_mib == pytest.approx(2.0)

        # Simulate FlashEmbedding._load_shard binding: parameter MUST become 0 rows (0 bytes).
        for bridge, expected_layers in ((bridge_s0, (1, 11, 21)), (bridge_s1, (31,))):
            for lid in expected_layers:
                dummy_param = types.SimpleNamespace(data=np.ones((256, 96), dtype="<u2"))
                dummy_mod = types.SimpleNamespace(fp8=True, _uva_weight="old", _uva_scale="old")
                binding = bridge.bind_flash_embedding(dummy_mod, lid, dummy_param)
                assert binding.layer_idx == lid
                assert binding.gpu_table_bytes == 0
                assert dummy_param.data.shape == (0, 96)
                assert dummy_param.data.nbytes == 0
                assert dummy_mod._hy41_offload_layer == lid
                assert dummy_mod.fp8 is False

        # Binding a layer owned by the other stage must raise KeyError.
        with pytest.raises(KeyError):
            bridge_s0.bind_flash_embedding(types.SimpleNamespace(), 31, types.SimpleNamespace())

        # Async prefetch + wait must return bit-exact BF16 rows on both stages.
        hashes = np.array([[0, 5, 17, -1, 255, 42] + [1] * 10], dtype=np.int64)
        bridge_s0.prefetch_step({1: hashes, 11: hashes, 21: hashes})
        bridge_s1.prefetch_step({31: hashes})

        for bridge, layers in ((bridge_s0, (1, 11, 21)), (bridge_s1, (31,))):
            for lid in layers:
                got = bridge.wait_and_fetch_u16(lid)
                assert got.shape == (1, 16, 96)
                # Valid bucket checks
                np.testing.assert_array_equal(got[0, 0], ground_truth[lid][0])
                np.testing.assert_array_equal(got[0, 1], ground_truth[lid][5])
                np.testing.assert_array_equal(got[0, 4], ground_truth[lid][255])
                # Negative padding ID must zero out without disk error
                assert np.all(got[0, 3] == 0)
    finally:
        bridge_s0.close()
        bridge_s1.close()


def test_stage_step_fixed_buffers_bounds_zero_padding_and_verify(tmp_path, monkeypatch):
    ckpt_dir, ground_truth = _build_synthetic_hy41_checkpoint(tmp_path, num_rows=256, dim=96)
    rng = np.random.default_rng(7)

    assert HY41_DEFAULT_ENGRAM_PREFETCH_WORKERS == 3
    monkeypatch.delenv("HY41_ENGRAM_PRELOAD", raising=False)
    monkeypatch.delenv("HY41_ENGRAM_VERIFY", raising=False)
    assert is_engram_preload_enabled() is True
    assert is_engram_verify_enabled() is False

    bridge_s0 = Hy41OffloadFlashEmbeddingBridge(
        ckpt_dir,
        pp_partition=(25, 17),
        pp_rank=0,
        total_cache_mib=8.0,
        max_staged_tokens=16,
        pin_memory=False,
    )
    bridge_s1 = Hy41OffloadFlashEmbeddingBridge(
        ckpt_dir,
        pp_partition=(25, 17),
        pp_rank=1,
        total_cache_mib=8.0,
        max_staged_tokens=16,
        pin_memory=False,
    )
    try:
        assert bridge_s0.prefetch_workers == 3
        assert bridge_s1.prefetch_workers == 3

        # Bind all local layers: fixed persistent buffers must be preallocated up front.
        for bridge in (bridge_s0, bridge_s1):
            for lid in bridge.local_layers:
                dummy_param = types.SimpleNamespace(data=np.ones((256, 96), dtype="<u2"))
                dummy_mod = types.SimpleNamespace(head_start=0, head_end=16, dim=96)
                bridge.bind_flash_embedding(dummy_mod, lid, dummy_param)
                assert lid in bridge.gpu_rows
                assert bridge.gpu_rows[lid].shape == (16, 16, 96)
            assert bridge._hash_cpu is not None
            assert bridge._hash_cpu.shape == (4 * 16 * 16,)

        buf_ids_s0 = {lid: id(bridge_s0.gpu_rows[lid]) for lid in bridge_s0.local_layers}
        buf_ids_s1 = {lid: id(bridge_s1.gpu_rows[lid]) for lid in bridge_s1.local_layers}

        # Step 1: full batch (n_actual=8, n_padded=8) across all 4 Engram layers.
        h8 = rng.integers(0, 256, size=(4, 8, 16), dtype=np.int64)
        h8[:, 2, 3] = -1  # explicit skipped/pad bucket
        bridge_s0.stage_step(h8, n_actual=8, n_padded=8, engram_layer_ids=(2, 12, 22, 32))
        bridge_s1.stage_step(h8, n_actual=8, n_padded=8, engram_layer_ids=(2, 12, 22, 32))

        for bridge in (bridge_s0, bridge_s1):
            for lid in bridge.local_layers:
                l_idx = HY41_ENGRAM_LAYERS.index(lid)
                staged = bridge.gpu_rows[lid][:8]
                # Verify bit-exact rows & zeroed -1 bucket.
                assert bridge.verify_staged_layer(lid, h8[l_idx], staged) == 0
                np.testing.assert_array_equal(staged[0, 0], ground_truth[lid][h8[l_idx, 0, 0]])
                assert np.all(staged[2, 3] == 0)

        # Step 2: smaller batch with padding (n_actual=3, n_padded=8) simulating c=4 -> c=1.
        # Buffer object identity must NOT change, rows [0:3] must match new hashes,
        # and rows [3:8] MUST be zeroed (no stale rows from step 1).
        h3 = rng.integers(0, 256, size=(4, 8, 16), dtype=np.int64)
        bridge_s0.stage_step(h3, n_actual=3, n_padded=8, engram_layer_ids=(2, 12, 22, 32))
        bridge_s1.stage_step(h3, n_actual=3, n_padded=8, engram_layer_ids=(2, 12, 22, 32))

        for bridge, orig_ids in ((bridge_s0, buf_ids_s0), (bridge_s1, buf_ids_s1)):
            for lid in bridge.local_layers:
                assert id(bridge.gpu_rows[lid]) == orig_ids[lid]
                l_idx = HY41_ENGRAM_LAYERS.index(lid)
                staged_live = bridge.gpu_rows[lid][:3]
                staged_pad = bridge.gpu_rows[lid][3:8]
                assert bridge.verify_staged_layer(lid, h3[l_idx, :3], staged_live) == 0
                assert np.all(staged_pad == 0)

        # Step 3: stage_zero (capture / warmup) zeroes [:n_padded].
        bridge_s0.stage_zero(8)
        for lid in bridge_s0.local_layers:
            assert np.all(bridge_s0.gpu_rows[lid][:8] == 0)

        # Bounds check: n_padded > max_rows MUST raise RuntimeError loudly.
        with pytest.raises(RuntimeError, match="Engram staging buffer too small"):
            bridge_s0.stage_step(h8, n_actual=8, n_padded=17)
        with pytest.raises(RuntimeError, match="Engram staging buffer too small"):
            bridge_s0.stage_zero(17)

        # VERIFY mode must raise loudly when a staged row is corrupted.
        bridge_s0.stage_step(h3, n_actual=3, n_padded=4)
        bridge_s0.gpu_rows[1][0, 0, 0] ^= np.uint16(1)
        with pytest.raises(RuntimeError, match="HY41_ENGRAM_VERIFY mismatch"):
            bridge_s0.verify_staged_layer(1, h3[0, :3], bridge_s0.gpu_rows[1][:3])
    finally:
        bridge_s0.close()
        bridge_s1.close()


# ---------------------------------------------------------------------------
# 5. _hy41_sm80_C op ABI, sparse_mla workspace, and indexer helpers
# ---------------------------------------------------------------------------

def test_hy41_sm80_ops_abi_validation():
    good_ops = types.SimpleNamespace(**{op: (lambda *a, **k: None) for op in REQUIRED_HY41_SM80_OPS})
    try:
        set_hy41_sm80_ops_for_testing(good_ops)
        assert load_hy41_sm80_ops() is good_ops
        for op_name in ("sparse_attention", "fp8_rotated", "fp8_queries", "fp8_keys", "fp8_pooled_keys"):
            assert hasattr(load_hy41_sm80_ops(), op_name)

        bad_ops = types.SimpleNamespace(sparse_attention=lambda *a: None)
        with pytest.raises(RuntimeError, match="missing required ops"):
            set_hy41_sm80_ops_for_testing(bad_ops)
    finally:
        set_hy41_sm80_ops_for_testing(None)


def test_sparse_mla_workspace_and_indexer_helpers():
    # Hy4.1-Flash DSA: 64 tokens, width 2048, 32 heads, dim 576, values 512
    ws_bytes = workspace(64, 2048, 32, 576, 512)
    assert ws_bytes > 0
    assert ws_bytes == 64 * (2048 * (576 * 2 + 8 + 32 * 4 + 32 * 4) + 32 * 512 * 14)

    # runs(): long request (>16 tokens) isolated, short requests coalesced
    assert runs(None, 12) == [(0, 12, None)]
    assert runs([0, 4, 30, 35, 38], 38) == [(0, 4, None), (4, 30, 1), (30, 38, None)]

    # E4M3 lookup table has 256 finite values, symmetric sign bit, and exact 0.0 / 1.0
    tbl = e4m3_values()
    assert tbl.shape == (256,)
    assert float(tbl[0]) == 0.0
    assert float(tbl[0x38]) == pytest.approx(1.0)
    assert float(tbl[0xB8]) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# 6. launch_hy41_pp2.sh syntax & --smoke / --prod dry-run validation
# ---------------------------------------------------------------------------

def test_launch_hy41_pp2_script_syntax_and_modes():
    script = _REPO_ROOT / "hy41_sm80" / "launch_hy41_pp2.sh"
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
    assert "VLLM_PP_LAYER_PARTITION=25,17" in smoke_args
    assert "vllm-hy41-fitq2:0.36.0-sm80" in smoke_args
    assert "/data2/models/Hy4.1-flash-FITQ2-4bpw" in smoke_args
    assert "--pipeline-parallel-size" in smoke_args
    assert smoke_args[smoke_args.index("--pipeline-parallel-size") + 1] == "2"
    assert "--tensor-parallel-size" in smoke_args
    assert smoke_args[smoke_args.index("--tensor-parallel-size") + 1] == "1"
    assert "--enforce-eager" in smoke_args
    assert "--speculative-config" not in smoke_args

    # --prod --dry-run (defaults: HY41_ENGRAM_PREFETCH_WORKERS=3, CUDAGRAPH_MODE=FULL_AND_PIECEWISE)
    prod_raw = subprocess.run(
        ["bash", str(script), "--prod", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    prod_args = shlex.split(prod_raw)
    assert "VLLM_PP_LAYER_PARTITION=25,17" in prod_args
    assert "HY41_ENGRAM_PREFETCH_WORKERS=3" in prod_args
    assert "vllm-hy41-fitq2:0.36.0-sm80" in prod_args
    assert "/data2/models/Hy4.1-flash-FITQ2-4bpw" in prod_args
    assert "--enforce-eager" not in prod_args
    assert "--speculative-config" in prod_args
    spec_val = json.loads(prod_args[prod_args.index("--speculative-config") + 1])
    assert spec_val == {"method": "dfly", "num_speculative_tokens": 7}
    assert "-cc.cudagraph_mode=FULL_AND_PIECEWISE" in prod_args
    assert "--enable-auto-tool-choice" in prod_args
    assert prod_args[prod_args.index("--reasoning-parser") + 1] == "hy_v4"
    assert prod_args[prod_args.index("--tool-call-parser") + 1] == "hy_v4"

    # --prod --dry-run rollback via CUDAGRAPH_MODE=PIECEWISE
    rollback_env = dict(os.environ, CUDAGRAPH_MODE="PIECEWISE")
    rollback_raw = subprocess.run(
        ["bash", str(script), "--prod", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        env=rollback_env,
    ).stdout
    rollback_args = shlex.split(rollback_raw)
    assert "-cc.cudagraph_mode=PIECEWISE" in rollback_args
