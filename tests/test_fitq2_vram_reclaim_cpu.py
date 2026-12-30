# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU unit tests for Phase 1 FITQ 2.0 VRAM reclaim & Track A exact-MXFP MTP delegation.

Verifies:
  1. ``VLLM_FITQ2_WO_A_A8=1``: 4-group ``wo_a`` slicing (``packed`` fq6 and ``plain8`` with
     ``rot_in=128, rot_out=128``) matches BF16 ``torch.bmm`` numerically.
  2. ``VLLM_FITQ2_LM_HEAD_A8=1``: ``ParallelLMHead`` TP=2 col-sharded ``a8`` dispatch and
     shard-iterator skip of ``dequant_head``.
  3. ``VLLM_FITQ2_EMBED_INT8=1``: ``Fitq2Int8EmbeddingMethod`` TP=2 shard slicing matches
     ``_dequantize_embedding_to_bf16_tensor`` bit-for-bit and skips BF16 yield.
  4. Track A exact MXFP4/MXFP8 MTP delegation: ``Fitq2Config.weight_block_size == [32, 32]``,
     exact MTP MoE & MXFP8 linear delegation to fallback ``DeepseekV4FP8Config``, and
     ``F8_E8M0`` safetensors ``.scale`` emission in ``iter_fitq2_safetensors_shard``.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_DIR = REPO_ROOT / "serve"

if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

import fitq2_loader as fl  # noqa: E402


def _write_fitq2_shard(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
    snapshot: str = "2.0",
) -> dict[str, Any]:
    aligned_entries = []
    tiny_entries = []
    for name, dt, sh, raw in entries:
        if len(raw) >= 256 or name.endswith((".streams", ".q", ".s_row", ".scales")):
            aligned_entries.append((name, dt, sh, raw))
        else:
            tiny_entries.append((name, dt, sh, raw))
    ordered = aligned_entries + tiny_entries
    header: dict[str, Any] = {
        "__metadata__": {
            "format": "fitq",
            "version": snapshot,
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        }
    }
    chunks: list[bytes] = []
    pos = 0
    pad_idx = 0
    for name, dt, sh, raw in ordered:
        need_align = len(raw) >= 256 or name.endswith((".streams", ".q", ".s_row", ".scales"))
        if need_align and (pos % 256) != 0:
            pad_len = 256 - (pos % 256)
            header[f"__fitq_pad_{pad_idx}"] = {
                "dtype": "U8",
                "shape": [pad_len],
                "data_offsets": [pos, pos + pad_len],
            }
            chunks.append(b"\x00" * pad_len)
            pos += pad_len
            pad_idx += 1
        header[name] = {"dtype": dt, "shape": sh, "data_offsets": [pos, pos + len(raw)]}
        chunks.append(raw)
        pos += len(raw)

    def _encode_hdr(h: dict[str, Any]) -> bytes:
        raw_h = json.dumps(h, sort_keys=True, separators=(",", ":")).encode("utf-8")
        rem = (8 + len(raw_h)) % 256
        if rem:
            raw_h += b" " * (256 - rem)
        return raw_h

    hdr_bytes = _encode_hdr(header)
    tot = 8 + len(hdr_bytes) + pos
    if tot % 16384 != 0:
        shard_pad = 16384 - (tot % 16384)
        for _ in range(16):
            h2 = dict(header)
            h2["__fitq_shard_pad"] = {
                "dtype": "U8",
                "shape": [shard_pad],
                "data_offsets": [pos, pos + shard_pad],
            }
            hb2 = _encode_hdr(h2)
            tot2 = 8 + len(hb2) + pos + shard_pad
            if tot2 % 16384 == 0:
                header = h2
                hdr_bytes = hb2
                chunks.append(b"\x00" * shard_pad)
                pos += shard_pad
                break
            shard_pad += 16384 - (tot2 % 16384)
    blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    assert len(blob) % 16384 == 0
    path.write_bytes(blob)
    return {
        "file": path.name,
        "bytes": len(blob),
        "data_offset": 8 + len(hdr_bytes),
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def _sign_manifest_bytes(doc: dict[str, Any]) -> bytes:
    doc["meta"]["signature"] = "0" * 64
    raw = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    doc["meta"]["signature"] = hashlib.sha256(raw).hexdigest()
    return json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _build_phase1_checkpoint(
    root: Path,
    *,
    exact_mxfp_mtp: bool = True,
    wo_a_kind: str = "packed",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    shard_entries: list[tuple[str, str, list[int], bytes]] = []
    tensors: dict[str, dict[str, Any]] = {}
    tensor_sha256: dict[str, str] = {}
    weight_map: dict[str, str] = {}
    shard_name = "model.safetensors"

    def _add(name: str, rec: dict[str, Any], parts_data: dict[str, tuple[str, str, list[int], bytes]]) -> None:
        rec = dict(rec)
        rec["shard"] = 0
        rec["parts"] = {}
        h = hashlib.sha256()
        for pn in sorted(parts_data):
            st_key, dt, sh, raw = parts_data[pn]
            rec["parts"][pn] = st_key
            shard_entries.append((st_key, dt, sh, raw))
            weight_map[st_key] = shard_name
            h.update(raw)
        tensors[name] = rec
        tensor_sha256[name] = h.hexdigest()

    # Shared sign_in for wo_a & head (K=256)
    sign_woa = rng.integers(0, 1 << 32, size=(256 // 32,), dtype=np.uint64).astype("<u4")
    _add(
        "L0.in.attn.wo_a",
        {"kind": "signs", "layer": 0, "role": "signs", "n": 256, "block": 128, "shape": [256]},
        {"bits": ("L0.in.attn.wo_a.signs", "U32", [8], sign_woa.tobytes())},
    )

    # wo_a: [N_full=1024, K=256] -> TP=2 col-sharded [512, 256] = 4 groups x [128, 256]
    woa_srow = rng.uniform(0.01, 0.2, size=(1024,)).astype("<f4")
    woa_os = rng.integers(0, 1 << 32, size=(1024 // 32,), dtype=np.uint64).astype("<u4")
    if wo_a_kind == "packed":
        spec = fl.fitq2_code_spec("fq6")
        streams = rng.integers(
            0, 1 << 32, size=(256 // 16, 1024 // 16, spec.W), dtype=np.uint64
        ).astype("<u4")
        _add(
            "layers.0.attn.wo_a.weight",
            {
                "kind": "packed",
                "code": "fq6",
                "effort": "1x",
                "unit": float(np.float32(0.04)),
                "rot_in": 128,
                "rot_out": 128,
                "sign_in": "L0.in.attn.wo_a",
                "tile_order": "input_major",
                "layer": 0,
                "role": "attn",
                "shape": [1024, 256],
            },
            {
                "streams": ("layers.0.attn.wo_a.weight.streams", "U32", [16, 64, spec.W], streams.tobytes()),
                "s_row": ("layers.0.attn.wo_a.weight.s_row", "F32", [1024], woa_srow.tobytes()),
                "out_signs": ("layers.0.attn.wo_a.weight.out_signs", "U32", [32], woa_os.tobytes()),
            },
        )
    else:
        q = rng.integers(0, 256, size=(1024, 256), dtype=np.uint8)
        _add(
            "layers.0.attn.wo_a.weight",
            {
                "kind": "plain8",
                "rot_in": 128,
                "rot_out": 128,
                "sign_in": "L0.in.attn.wo_a",
                "layer": 0,
                "role": "attn",
                "shape": [1024, 256],
            },
            {
                "u8": ("layers.0.attn.wo_a.weight.q", "U8", [1024, 256], q.tobytes()),
                "s_row": ("layers.0.attn.wo_a.weight.s_row", "F32", [1024], woa_srow.tobytes()),
                "out_signs": ("layers.0.attn.wo_a.weight.out_signs", "U32", [32], woa_os.tobytes()),
            },
        )

    # head.weight: [V=512, K=256] fq6 rot_in=128 rot_out=1
    spec_h = fl.fitq2_code_spec("fq6")
    h_streams = rng.integers(
        0, 1 << 32, size=(256 // 16, 512 // 16, spec_h.W), dtype=np.uint64
    ).astype("<u4")
    h_srow = rng.uniform(0.01, 0.1, size=(512,)).astype("<f4")
    _add(
        "head.weight",
        {
            "kind": "packed",
            "code": "fq6",
            "effort": "1x",
            "unit": float(np.float32(0.04)),
            "rot_in": 128,
            "rot_out": 1,
            "sign_in": "L0.in.attn.wo_a",
            "tile_order": "input_major",
            "layer": -1,
            "role": "head",
            "shape": [512, 256],
        },
        {
            "streams": ("head.weight.streams", "U32", [16, 32, spec_h.W], h_streams.tobytes()),
            "s_row": ("head.weight.s_row", "F32", [512], h_srow.tobytes()),
        },
    )

    # embed.weight: [V=512, K=256] int8row
    emb_u8 = rng.integers(0, 256, size=(512, 256), dtype=np.uint8)
    emb_sc = rng.uniform(0.005, 0.05, size=(512,)).astype("<f2")
    _add(
        "embed.weight",
        {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [512, 256]},
        {
            "u8": ("embed.weight.q", "U8", [512, 256], emb_u8.tobytes()),
            "scale": ("embed.weight.scales", "F16", [512], emb_sc.tobytes()),
        },
    )

    if exact_mxfp_mtp:
        ew = rng.integers(-128, 128, size=(64, 128), dtype=np.int8)
        es = rng.integers(100, 140, size=(64, 8), dtype=np.uint8)
        _add(
            "mtp.0.ffn.experts.0.w1.weight",
            {"kind": "exact", "dtype": "I8", "layer": -1, "role": "mtp", "shape": [64, 128]},
            {"data": ("mtp.0.ffn.experts.0.w1.weight", "I8", [64, 128], ew.tobytes())},
        )
        _add(
            "mtp.0.ffn.experts.0.w1.scale",
            {"kind": "exact", "dtype": "F8_E8M0", "layer": -1, "role": "mtp", "shape": [64, 8]},
            {"data": ("mtp.0.ffn.experts.0.w1.scale", "F8_E8M0", [64, 8], es.tobytes())},
        )
        lw = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
        ls = rng.integers(100, 140, size=(8, 8), dtype=np.uint8)
        _add(
            "mtp.0.attn.wq_b.weight",
            {"kind": "exact", "dtype": "F8_E4M3", "layer": -1, "role": "mtp", "shape": [256, 256]},
            {"data": ("mtp.0.attn.wq_b.weight", "F8_E4M3", [256, 256], lw.tobytes())},
        )
        _add(
            "mtp.0.attn.wq_b.scale",
            {"kind": "exact", "dtype": "F8_E8M0", "layer": -1, "role": "mtp", "shape": [8, 8]},
            {"data": ("mtp.0.attn.wq_b.scale", "F8_E8M0", [8, 8], ls.tobytes())},
        )

    shard_meta = _write_fitq2_shard(root / shard_name, shard_entries, snapshot="2.0")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )
    meta: dict[str, Any] = {
        "a8_block_size": 128,
        "model": {"config_sha256": "aa" * 32, "model_type": "deepseek_v41"},
        "names": {
            "embedding": "embed.weight",
            "experts": "ffn.experts",
            "head": "head.weight",
            "layers": "layers.",
        },
        "partial": None,
        "shards": [shard_meta],
        "signature": "0" * 64,
        "snapshot": "2.0",
        "tensor_sha256": tensor_sha256,
        "weights_sha256": fl.logical_weights_sha256_v2(tensor_sha256, tensors),
    }
    doc = {
        "format": "FITQ",
        "meta": meta,
        "tensors": tensors,
        "tile_order": "input_major",
        "version": 2,
    }
    (root / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(doc))
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "num_hidden_layers": 1,
                "quantization_config": {
                    "quant_method": "fitq",
                    "version": "2.0",
                    "tile_order": "input_major",
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def _load_moe_mod_with_stubs(
    ckpt_dir: Path,
    *,
    tp_rank: int = 0,
    tp_size: int = 2,
    mod_name: str = "test_phase1_moe",
):
    import torch  # real PyTorch

    class _RoutedExperts:
        def __init__(self, num_experts: int = 2):
            self.moe_config = types.SimpleNamespace(num_experts=num_experts)

    class _LinearBase:
        def __init__(self, bmm_batch_size: int | None = None):
            self.bmm_batch_size = bmm_batch_size
            self._buffers: dict[str, Any] = {}
            self.weight = None

        def parameters(self, recurse: bool = True):
            return iter(())

        def register_buffer(self, k: str, v: Any, persistent: bool = False):
            setattr(self, k, v)
            self._buffers[k] = v

    class _VocabParallelEmbedding:
        def __init__(self, num_emb: int, dim: int, tp_rank: int, tp_size: int):
            self.num_embeddings = num_emb
            self.num_embeddings_padded = num_emb
            self.num_embeddings_per_partition = num_emb // tp_size
            self.embedding_dim = dim
            self.tp_rank = tp_rank
            self.tp_size = tp_size
            r0 = tp_rank * (num_emb // tp_size)
            r1 = r0 + (num_emb // tp_size)
            self.shard_indices = types.SimpleNamespace(
                org_vocab_start_index=r0, org_vocab_end_index=r1
            )

        def parameters(self, recurse: bool = True):
            return iter(())

        def register_buffer(self, k: str, v: Any, persistent: bool = False):
            setattr(self, k, v)

    class _ParallelLMHead(_VocabParallelEmbedding):
        pass

    class _QuantConfigBase:
        def __init__(self) -> None:
            self.packed_modules_mapping: dict[str, list[str]] = {}

    class _QuantizeMethodBase:
        pass

    class _UnquantMoE:
        def __init__(self, moe_cfg):
            self.moe_cfg = moe_cfg

    class _UnquantLin:
        pass

    stub_names = [
        "vllm",
        "vllm.config",
        "vllm.distributed",
        "vllm.logger",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.base_config",
        "vllm.model_executor.layers.vocab_parallel_embedding",
    ]
    saved = {n: sys.modules.get(n) for n in stub_names + [mod_name]}
    for n in stub_names:
        m = types.ModuleType(n)
        m.__path__ = []  # type: ignore[attr-defined]
        sys.modules[n] = m

    vllm_cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            model=str(ckpt_dir),
            hf_config=types.SimpleNamespace(num_hidden_layers=1),
        ),
        load_config=types.SimpleNamespace(
            load_format="safetensors", enable_multithread_load=False
        ),
    )
    sys.modules["vllm.config"].get_current_vllm_config = lambda: vllm_cfg
    sys.modules["vllm.config"].get_current_vllm_config_or_none = lambda: vllm_cfg
    sys.modules["vllm.distributed"].get_tensor_model_parallel_rank = lambda: tp_rank
    sys.modules["vllm.distributed"].get_tensor_model_parallel_world_size = lambda: tp_size
    sys.modules["vllm.logger"].init_logger = lambda _name: types.SimpleNamespace(
        info=lambda *a, **k: None,
        info_once=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
    )
    sys.modules["vllm.model_executor.layers.linear"].LinearBase = _LinearBase
    sys.modules["vllm.model_executor.layers.linear"].LinearMethodBase = object
    sys.modules["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = _UnquantLin
    sys.modules["vllm.model_executor.layers.fused_moe"].RoutedExperts = _RoutedExperts
    sys.modules["vllm.model_executor.layers.fused_moe"].UnquantizedFusedMoEMethod = _UnquantMoE
    sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEConfig = object
    sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEQuantConfig = object
    sys.modules["vllm.model_executor.layers.fused_moe.fused_moe_method_base"].FusedMoEMethodBase = object
    sys.modules["vllm.model_executor.layers.quantization.base_config"].QuantizationConfig = _QuantConfigBase
    sys.modules["vllm.model_executor.layers.quantization.base_config"].QuantizeMethodBase = _QuantizeMethodBase
    sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"].VocabParallelEmbedding = _VocabParallelEmbedding
    sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"].ParallelLMHead = _ParallelLMHead

    spec = importlib.util.spec_from_file_location(mod_name, str(SERVE_DIR / "dsv41_fitq2_moe.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    classes = types.SimpleNamespace(
        RoutedExperts=_RoutedExperts,
        LinearBase=_LinearBase,
        VocabParallelEmbedding=_VocabParallelEmbedding,
        ParallelLMHead=_ParallelLMHead,
        UnquantMoE=_UnquantMoE,
        UnquantLin=_UnquantLin,
    )
    return mod, classes, saved


def _restore(saved: dict[str, Any]) -> None:
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


@pytest.mark.parametrize("wo_a_kind", ["packed", "plain8"])
def test_grouped_wo_a_a8_matches_bf16_bmm_exact_slicing(tmp_path: Path, monkeypatch, wo_a_kind: str):
    import torch

    ckpt_dir = _build_phase1_checkpoint(tmp_path / f"woa_{wo_a_kind}", wo_a_kind=wo_a_kind)
    monkeypatch.setenv("VLLM_FITQ2_WO_A_A8", "1")
    mod, cls, saved = _load_moe_mod_with_stubs(ckpt_dir, tp_rank=1, tp_size=2, mod_name=f"m_woa_{wo_a_kind}")
    try:
        ckpt = mod._get_checkpoint(ckpt_dir)
        lp_full = ckpt.load_linear("layers.0.attn.wo_a.weight", tp_rank=1, tp_size=2, sharding="col")
        w_ref_f32 = fl.dequantize_linear_to_fp32(lp_full)
        w_ref_bf16 = torch.from_numpy(w_ref_f32).to(torch.bfloat16)

        def _mock_linear_a8(x_bf, streams, srow, sign_in, out_signs, cid, ri, ro, a8_bs, unit, centre, out):
            is_plain8 = cid == 15
            kind = "plain8" if is_plain8 else "packed"
            N_g = int(srow.shape[0])
            K = int(x_bf.shape[1])
            code = "plain8" if is_plain8 else "fq6"
            ll = fl.LoadedLinear(
                name="wo_a_g",
                role="attn",
                layer=0,
                kind=kind,
                code=code,
                code_id=int(cid),
                shape_full=(N_g, K),
                shape_local=(N_g, K),
                sharding="none",
                tp_rank=0,
                tp_size=1,
                rot_in=int(ri),
                rot_out=int(ro),
                a8_block_size=int(a8_bs),
                unit=float(unit),
                centre=float(centre),
                streams_i32=np.empty((0,), dtype=np.int32) if is_plain8 else streams.numpy(),
                q_u8=streams.numpy() if is_plain8 else None,
                s_row_f32=srow.numpy(),
                sign_in_i32=sign_in.numpy(),
                out_signs_i32=out_signs.numpy(),
            )
            w_g = torch.from_numpy(fl.dequantize_linear_to_fp32(ll)).to(torch.bfloat16)
            out.copy_(torch.nn.functional.linear(x_bf, w_g))

        mod.set_fitq2_ops_for_testing(types.SimpleNamespace(fitq2_linear_a8=_mock_linear_a8))

        layer = cls.LinearBase(bmm_batch_size=4)
        cfg = mod.Fitq2Config()
        qm = cfg.get_quant_method(layer, "model.layers.0.attn.wo_a")
        assert isinstance(qm, mod.Fitq2LinearMethod)
        assert qm.linear_mode == "a8"
        assert qm._is_grouped_wo_a is True
        layer.quant_method = qm
        qm.create_weights(layer, 256, [512], 256, 1024, torch.bfloat16)
        qm.process_weights_after_loading(layer)
        assert getattr(layer, "fitq2_wo_a_grouped", False) is True
        assert layer.weight is None

        x = torch.randn((7, 4 * 256), dtype=torch.bfloat16)
        got = mod.apply_fitq2_grouped_wo_a(layer, x, groups=4, o_lora_rank=128)
        o = x.view(7, 4, 256).transpose(0, 1)
        z = torch.bmm(o, w_ref_bf16.view(4, 128, 256).transpose(1, 2))
        ref = z.transpose(0, 1).reshape(7, 512)
        assert torch.allclose(got.float(), ref.float(), atol=1e-2, rtol=1e-2)
    finally:
        _restore(saved)


def test_embed_int8row_and_lm_head_a8_dispatch_and_parity(tmp_path: Path, monkeypatch):
    import torch

    ckpt_dir = _build_phase1_checkpoint(tmp_path / "emb_head")
    monkeypatch.setenv("VLLM_FITQ2_EMBED_INT8", "1")
    monkeypatch.setenv("VLLM_FITQ2_LM_HEAD_A8", "1")
    mod, cls, saved = _load_moe_mod_with_stubs(ckpt_dir, tp_rank=1, tp_size=2, mod_name="m_emb_head")
    try:
        cfg = mod.Fitq2Config()

        emb_layer = cls.VocabParallelEmbedding(512, 256, tp_rank=1, tp_size=2)
        em = cfg.get_quant_method(emb_layer, "model.embed_tokens")
        assert isinstance(em, mod.Fitq2Int8EmbeddingMethod)
        em.create_weights(emb_layer, 256, [256], 256, 512, torch.bfloat16)
        em.process_weights_after_loading(emb_layer)
        assert emb_layer.fitq2_embed_u8.dtype == torch.uint8
        assert tuple(emb_layer.fitq2_embed_u8.shape) == (256, 256)

        ckpt = fl.Fitq2Checkpoint(ckpt_dir)
        ref_full = mod._dequantize_embedding_to_bf16_tensor(ckpt, "embed.weight")
        ids = torch.tensor([0, 7, 127, 255], dtype=torch.long)
        got = em.embedding(emb_layer, ids)
        expected = ref_full[256 + ids]
        assert torch.equal(got, expected)

        head_layer = cls.ParallelLMHead(512, 256, tp_rank=1, tp_size=2)
        hm = cfg.get_quant_method(head_layer, "lm_head")
        assert isinstance(hm, mod.Fitq2LinearMethod)
        assert hm.linear_mode == "a8"
        hm.create_weights(head_layer, 256, [256], 256, 512, torch.bfloat16)
        hm.process_weights_after_loading(head_layer)
        assert tuple(head_layer.fitq2_srow.shape) == (256,)

        yielded = dict(mod.iter_fitq2_safetensors_shard(ckpt_dir / "model.safetensors"))
        assert "head.weight" not in yielded
        assert "embed.weight" not in yielded
    finally:
        _restore(saved)


def test_track_a_exact_mxfp_mtp_delegation_and_e8m0_scales(tmp_path: Path, monkeypatch):
    ckpt_dir = _build_phase1_checkpoint(tmp_path / "mtp_exact", exact_mxfp_mtp=True)
    monkeypatch.delenv("VLLM_FITQ2_LM_HEAD_A8", raising=False)
    monkeypatch.delenv("VLLM_FITQ2_EMBED_INT8", raising=False)
    mod, cls, saved = _load_moe_mod_with_stubs(ckpt_dir, tp_rank=0, tp_size=2, mod_name="m_mtp_exact")
    try:
        cfg = mod.Fitq2Config()
        assert cfg.weight_block_size == [32, 32]

        delegated: list[str] = []

        class _FakeFallback:
            def get_quant_method(self, layer, prefix):
                delegated.append(prefix)
                return ("DELEGATED_MXFP", prefix)

        cfg._mxfp_mtp_fallback = _FakeFallback()

        moe_layer = cls.RoutedExperts(num_experts=1)
        res_moe = cfg.get_quant_method(moe_layer, "model.layers.1.ffn.experts")
        assert res_moe == ("DELEGATED_MXFP", "model.layers.1.ffn.experts")

        lin_layer = cls.LinearBase()
        res_lin = cfg.get_quant_method(lin_layer, "model.layers.1.attn.wq_b")
        assert res_lin == ("DELEGATED_MXFP", "model.layers.1.attn.wq_b")
        assert delegated == ["model.layers.1.ffn.experts", "model.layers.1.attn.wq_b"]

        yielded = dict(mod.iter_fitq2_safetensors_shard(ckpt_dir / "model.safetensors"))
        assert "mtp.0.ffn.experts.0.w1.weight" in yielded
        assert "mtp.0.ffn.experts.0.w1.scale" in yielded
        assert "mtp.0.attn.wq_b.weight" in yielded
        assert "mtp.0.attn.wq_b.scale" in yielded
        assert tuple(yielded["mtp.0.ffn.experts.0.w1.scale"].shape) == (64, 8)
    finally:
        _restore(saved)


def test_unquantized_vllm_indexer_and_compressor_dequantized_through_symlink_overlay(
    tmp_path: Path, monkeypatch
):
    """Regression test: quantized indexer.wk / weights_proj / compressor weights must be
    dequantized to BF16 by iter_fitq2_safetensors_shard even through symlinked MTP overlays."""
    import torch

    base_dir = _build_phase1_checkpoint(tmp_path / "base_idx")
    # Build a second shard containing a packed fq4 layers.2.attn.indexer.wk.weight
    # (mirrors real FITQ 2.0 checkpoints where layers.{2,8,14}.attn.indexer.wk is fq4).
    rng = np.random.default_rng(77)
    spec = fl.fitq2_code_spec("fq4")
    idx_streams = rng.integers(
        0, 1 << 32, size=(256 // 16, 128 // 16, spec.W), dtype=np.uint64
    ).astype("<u4")
    idx_srow = rng.uniform(0.05, 0.2, size=(128,)).astype("<f4")
    idx_shard_name = "model-00002-of-00002.safetensors"
    idx_shard_path = base_dir / idx_shard_name
    shard_meta = _write_fitq2_shard(
        idx_shard_path,
        [
            ("layers.2.attn.indexer.wk.weight.streams", "U32", [16, 8, spec.W], idx_streams.tobytes()),
            ("layers.2.attn.indexer.wk.weight.s_row", "F32", [128], idx_srow.tobytes()),
        ],
    )

    manifest = json.loads((base_dir / "fitq_manifest.json").read_text())
    manifest["meta"]["shards"].append(shard_meta)
    manifest["tensors"]["layers.2.attn.indexer.wk.weight"] = {
        "kind": "packed",
        "code": "fq4",
        "effort": "1x",
        "unit": float(np.float32(0.04)),
        "rot_in": 128,
        "rot_out": 1,
        "sign_in": "L0.in.attn.wo_a",
        "tile_order": "input_major",
        "layer": 2,
        "role": "attn",
        "shape": [128, 256],
        "shard": 1,
        "parts": {
            "streams": "layers.2.attn.indexer.wk.weight.streams",
            "s_row": "layers.2.attn.indexer.wk.weight.s_row",
        },
    }
    h = hashlib.sha256()
    h.update(idx_srow.tobytes())
    h.update(idx_streams.tobytes())
    manifest["meta"]["tensor_sha256"]["layers.2.attn.indexer.wk.weight"] = h.hexdigest()
    manifest["meta"]["weights_sha256"] = fl.logical_weights_sha256_v2(
        manifest["meta"]["tensor_sha256"], manifest["tensors"]
    )

    # Build a symlinked overlay directory mimicking trackA-mtpfq2 overlays.
    overlay_dir = tmp_path / "overlay_idx"
    overlay_dir.mkdir()
    (overlay_dir / idx_shard_name).symlink_to(idx_shard_path)
    (overlay_dir / "model.safetensors").symlink_to(base_dir / "model.safetensors")
    (overlay_dir / "config.json").symlink_to(base_dir / "config.json")
    idx_doc = json.loads((base_dir / "model.safetensors.index.json").read_text())
    idx_doc["weight_map"]["layers.2.attn.indexer.wk.weight.streams"] = idx_shard_name
    idx_doc["weight_map"]["layers.2.attn.indexer.wk.weight.s_row"] = idx_shard_name
    (overlay_dir / "model.safetensors.index.json").write_text(
        json.dumps(idx_doc, sort_keys=True), encoding="utf-8"
    )
    (overlay_dir / "fitq_manifest.json").write_bytes(_sign_manifest_bytes(manifest))

    monkeypatch.setenv("VLLM_FITQ2_LINEAR_MODE", "a8")
    mod, _cls, saved = _load_moe_mod_with_stubs(
        overlay_dir, tp_rank=0, tp_size=2, mod_name="m_idx_overlay"
    )
    try:
        assert mod._is_unquantized_vllm_linear_tensor(
            "layers.2.attn.indexer.wk.weight", {"role": "attn"}
        )
        assert mod._is_unquantized_vllm_linear_tensor(
            "layers.8.attn.indexer.weights_proj.weight", {"role": "attn"}
        )
        assert mod._is_unquantized_vllm_linear_tensor(
            "layers.14.attn.compressor.wkv.weight", {"role": "attn"}
        )
        assert mod._is_unquantized_vllm_linear_tensor(
            "layers.14.attn.compressor.wgate.weight", {"role": "attn"}
        )
        assert not mod._is_unquantized_vllm_linear_tensor(
            "layers.2.attn.wq_a.weight", {"role": "attn"}
        )

        # Must resolve overlay_dir (parent of symlink, NOT symlink target base_dir)
        # and emit BF16 layers.2.attn.indexer.wk.weight instead of skipping it!
        yielded = dict(mod.iter_fitq2_safetensors_shard(overlay_dir / idx_shard_name))
        assert "layers.2.attn.indexer.wk.weight" in yielded
        t = yielded["layers.2.attn.indexer.wk.weight"]
        assert t.dtype == torch.bfloat16
        assert tuple(t.shape) == (128, 256)
        assert torch.isfinite(t).all()
        assert float(t.abs().max()) > 0.01
    finally:
        _restore(saved)
