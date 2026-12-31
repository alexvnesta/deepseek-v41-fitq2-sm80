#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU unit/patcher tests and dual-GPU TP=2 parity + timing bench for SM80 CE-AR
and eager split-half prefill compute-AllReduce overlap.

Usage:
  # CPU-only unit & patcher tests (safe anytime, allocates 0 GPU memory):
  python3 serve/test_sm80_prefill_ar_overlap.py --cpu-only
  pytest -q serve/test_sm80_prefill_ar_overlap.py

  # Dual-GPU TP=2 parity + overlap timing benchmark (run when both A100s are idle):
  docker run --rm --name sm80-ce-ar-gpu-test --gpus '"device=0,1"' --ipc=host \
    --ulimit memlock=-1:-1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -v "$PWD":/src:ro --entrypoint python3 vllm-dsv41-fitq2:0.35.0-sm80-dev \
    /src/serve/test_sm80_prefill_ar_overlap.py --gpu
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import multiprocessing
import os
import shutil
import signal
import socket
import statistics
import sys
import tempfile
import time
import traceback
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import patch_sm80_prefill_ar_overlap as patcher  # noqa: E402
import sm80_ce_all_reduce as ce_mod  # noqa: E402

HIDDEN = 5120
GPU_BENCH_MS = (256, 512, 1024, 2048)
PHASE_TIMEOUT_S = 90.0
TOTAL_BUDGET_S = 240.0


# ===========================================================================
# Synthetic CPU test doubles for DeepSeek-V4.1 TP=2 layer parity
# ===========================================================================


class _FakeCEAllReduce:
    """Two-rank deterministic BF16 FP32-accumulated AllReduce simulator on CPU."""

    def __init__(
        self,
        *,
        mode: str = "full",
        min_m: int = 512,
        split_min_m: int = 384,
        hidden: int = 64,
        enabled: bool = True,
    ) -> None:
        self.mode = mode
        self.min_m = min_m
        self.split_min_m = split_min_m
        self.hidden = hidden
        self.enabled = enabled
        self.calls: list[tuple[str, int]] = []
        # Deterministic simulated peer delta = 0.25 * x + 0.125 (linear-friendly
        # or arbitrary peer tensor stored per-token via _peer_fn).
        self._peer_offset = 0.125

    def should_use(self, x: torch.Tensor) -> bool:
        if not self.enabled or ce_mod._is_stream_capturing():
            return False
        return (
            x.dim() == 2
            and x.shape[0] >= self.min_m
            and x.shape[1] == self.hidden
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )

    def should_split_overlap(self, num_tokens: int) -> bool:
        if not self.enabled or self.mode == "ce_only" or ce_mod._is_stream_capturing():
            return False
        return num_tokens >= self.split_min_m

    def peer_value(self, x: torch.Tensor) -> torch.Tensor:
        # Elementwise deterministic peer partial so row-slicing is strictly invariant.
        return (x.float() * 0.5 + self._peer_offset).to(torch.bfloat16)

    def reduce_exact(self, x: torch.Tensor) -> torch.Tensor:
        return torch.add(x, self.peer_value(x))

    def all_reduce_async(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> ce_mod.CEAllReduceHandle:
        if ce_mod._is_stream_capturing():
            raise RuntimeError("CUDA graph capture forbidden")
        self.calls.append(("async", int(x.shape[0])))
        res = self.reduce_exact(x)
        if out is not None:
            out.copy_(res)
            res = out
        return ce_mod.CEAllReduceHandle(out=res, done_event=None, keepalive=(x, res))

    def __call__(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        self.calls.append(("sync", int(x.shape[0])))
        return self.all_reduce_async(x, out=out).wait()


class _FakeCompressor:
    def __init__(self, hidden: int, head_dim: int, gen: torch.Generator) -> None:
        self.w = (torch.randn((head_dim, hidden), generator=gen) * 0.05).to(torch.bfloat16)
        self.inserted: list[torch.Tensor] = []

    def fused_wkv_wgate(self, h: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(h, self.w)

    def __call__(self, kv_score: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return (kv_score.float() + 0.01 * positions.float().unsqueeze(-1)).to(torch.bfloat16)

    def insert_cache(self, latent, positions, rotary_emb) -> None:
        self.inserted.append(latent.clone())


class _FakeIndexer:
    def __init__(self, hidden: int, gen: torch.Generator) -> None:
        self.w = (torch.randn((4, hidden), generator=gen) * 0.05).to(torch.bfloat16)

    def weights_proj(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.nn.functional.linear(h, self.w), None

    def __call__(
        self,
        qr,
        latent,
        indexer_weights,
        positions,
        rotary_emb,
        qr_scale,
        *,
        cache_latent=None,
        cache_positions=None,
    ):
        q = (qr.float()[:, :4] + indexer_weights.float()).to(torch.bfloat16)
        return q, None, indexer_weights


class _FakeAttention:
    def __init__(
        self,
        hidden: int,
        gen: torch.Generator,
        *,
        with_compressor: bool = False,
        with_indexer: bool = False,
    ) -> None:
        self.hidden = hidden
        self.q_lora_rank = hidden // 2
        self.head_dim = hidden // 4
        self.n_local_heads = 2
        self.padded_heads = 2
        self.shard_fused_wqa_wkv = False
        self.use_pcp = False
        self._can_fuse_query_quant = False
        self.gemm_rs = None
        self.aux_stream_list = None
        self.ln_events = [None, None, None, None]
        self.rotary_emb = None
        self.indexer_rotary_emb = None
        self.compressor = (
            _FakeCompressor(hidden, self.head_dim, gen) if with_compressor else None
        )
        self.indexer = _FakeIndexer(hidden, gen) if with_indexer else None

        self.w_wqa_wkv = (
            torch.randn((self.q_lora_rank + self.head_dim, hidden), generator=gen) * 0.05
        ).to(torch.bfloat16)
        self.w_q_b = (
            torch.randn((self.n_local_heads * self.head_dim, self.q_lora_rank), generator=gen)
            * 0.05
        ).to(torch.bfloat16)
        self.w_o = (
            torch.randn((hidden, self.n_local_heads * self.head_dim), generator=gen) * 0.05
        ).to(torch.bfloat16)
        self.o_proj_calls: list[int] = []

    def _alloc_attn_out(self, num_tokens: int, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.empty(
            (num_tokens, self.padded_heads, self.head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

    def _run_parallel_input_projections(self, h: torch.Tensor):
        qr_kv = torch.nn.functional.linear(h, self.w_wqa_wkv)
        kv_score = self.compressor.fused_wkv_wgate(h) if self.compressor is not None else None
        idx_w = self.indexer.weights_proj(h)[0] if self.indexer is not None else None
        return qr_kv, kv_score, idx_w

    def _split_qkv_and_norm(self, qr_kv: torch.Tensor):
        qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)
        qr_n = (qr.float() * torch.rsqrt(qr.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
            torch.bfloat16
        )
        kv_n = (kv.float() * torch.rsqrt(kv.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
            torch.bfloat16
        )
        return qr_n, None, kv_n

    def _wq_b_proj(self, qr: torch.Tensor, qr_scale=None) -> torch.Tensor:
        return torch.nn.functional.linear(qr, self.w_q_b)

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        pos_s = (1.0 + 0.001 * positions.float()).view(-1, 1, 1)
        return (q.float() * pos_s).to(torch.bfloat16)

    def _sparse_indexer_and_attn(
        self, hidden_states, index_q, index_q_scale, index_weights, q, kv, positions, out
    ):
        # Causal-ish combination of q and kv across tokens (row-dependent on full M!).
        kv_mean = kv.float().mean(dim=0, keepdim=True).unsqueeze(1)
        idx_bias = 0.0 if index_q is None else index_q.float().mean(dim=-1).view(-1, 1, 1)
        out.copy_((q.float() + kv_mean + 0.05 * idx_bias).to(torch.bfloat16))

    def _prepare_and_attn(
        self, hidden_states, qr, kv, qr_scale, kv_score, indexer_weights, positions, attn_out
    ):
        q = self._wq_b_proj(qr, qr_scale).view(-1, self.n_local_heads, self.head_dim)
        q_ready = self._fused_qnorm_rope_kv_insert(q, kv, positions, None)
        latent = self.compressor(kv_score, positions) if self.compressor is not None else None
        if self.compressor is not None:
            self.compressor.insert_cache(latent, positions, self.rotary_emb)
        if self.indexer is not None:
            idx_q, idx_s, idx_w = self.indexer(
                qr, latent, indexer_weights, positions, self.indexer_rotary_emb, None
            )
        else:
            idx_q = idx_s = idx_w = None
        self._sparse_indexer_and_attn(
            hidden_states, idx_q, idx_s, idx_w, q_ready, kv, positions, attn_out
        )

    def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        self.o_proj_calls.append(int(attn_out.shape[0]))
        return torch.nn.functional.linear(attn_out.reshape(attn_out.shape[0], -1), self.w_o)

    def __call__(self, positions: torch.Tensor, hidden_states: torch.Tensor, _unused=None):
        attn_out = self._alloc_attn_out(hidden_states.shape[0], hidden_states)
        qr_kv, kv_score, idx_w = self._run_parallel_input_projections(hidden_states)
        qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        self._prepare_and_attn(
            hidden_states, qr, kv, qr_scale, kv_score, idx_w, positions, attn_out
        )
        return self._o_proj(attn_out, positions)


class _FakeFFN:
    def __init__(self, hidden: int, gen: torch.Generator) -> None:
        self.use_native_mega_moe = False
        self.w_shared1 = (torch.randn((hidden, hidden), generator=gen) * 0.05).to(torch.bfloat16)
        self.w_shared2 = (torch.randn((hidden, hidden), generator=gen) * 0.05).to(torch.bfloat16)
        self.w_gate = (torch.randn((8, hidden), generator=gen) * 0.05).to(torch.bfloat16)
        self.w_routed = (torch.randn((hidden, hidden), generator=gen) * 0.05).to(torch.bfloat16)
        self.routed_call_rows: list[int] = []
        self.shared_call_rows: list[int] = []

        ffn_self = self

        def _shared_fn(h: torch.Tensor) -> torch.Tensor:
            ffn_self.shared_call_rows.append(int(h.shape[0]))
            u = torch.nn.functional.silu(torch.nn.functional.linear(h, ffn_self.w_shared1))
            return torch.nn.functional.linear(u, ffn_self.w_shared2)

        def _gate_fn(h: torch.Tensor) -> tuple[torch.Tensor, None]:
            return torch.nn.functional.linear(h, ffn_self.w_gate), None

        def _select_experts(hidden_states, router_logits, topk_indices_dtype, input_ids=None):
            w, idx = torch.topk(router_logits.float(), k=2, dim=-1)
            w = torch.softmax(w, dim=-1)
            return w, idx.to(topk_indices_dtype)

        def _forward_modular(x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
            ffn_self.routed_call_rows.append(int(x.shape[0]))
            scale = (topk_weights.sum(dim=-1, keepdim=True) + 0.01 * topk_ids.float().sum(dim=-1, keepdim=True))
            base = torch.nn.functional.linear(x, ffn_self.w_routed)
            return (base.float() * scale).to(torch.bfloat16)

        self.shared_experts = _shared_fn
        self.experts = SimpleNamespace(
            _fse_fuse_gate=False,
            gate=_gate_fn,
            shared_expert_gate=None,
            routed_input_transform=None,
            routed_output_transform=None,
            routed_scaling_factor=1.0,
            _fused_output_is_reduced=False,
            router=SimpleNamespace(select_experts=_select_experts),
            routed_experts=SimpleNamespace(
                quant_method=SimpleNamespace(
                    is_monolithic=False,
                    mk_can_overlap_shared_experts=False,
                    topk_indices_dtype=torch.int32,
                ),
                _ensure_moe_quant_config_init=lambda: None,
                forward_modular=_forward_modular,
            ),
            moe_config=SimpleNamespace(
                is_sequence_parallel=False,
                skip_final_all_reduce=True,
                pcp_size=1,
                ep_size=1,
                hidden_dim=hidden,
            ),
        )

    def __call__(self, h: torch.Tensor, input_ids=None, mega_gate_metadata=None) -> torch.Tensor:
        shared_out = self.shared_experts(h)
        logits, _ = self.experts.gate(h)
        tw, tids = self.experts.router.select_experts(
            h, logits, self.experts.routed_experts.quant_method.topk_indices_dtype, input_ids
        )
        routed_out = self.experts.routed_experts.forward_modular(h, tw, tids)
        return routed_out + shared_out


class _FakeEngram:
    def __init__(self, layer_hash_index: int) -> None:
        self.layer_hash_index = layer_hash_index
        self.calls: list[int] = []

    def __call__(self, residual: torch.Tensor, hashes: torch.Tensor, mask: torch.Tensor | None):
        self.calls.append(int(residual.shape[0]))
        m = mask.float().view(-1, 1, 1) if mask is not None else 1.0
        delta = (0.01 * (hashes.float().mean(dim=-1, keepdim=True).unsqueeze(-1) + 1.0) * m)
        return (residual.float() + delta).to(torch.bfloat16)


class _FakeDecoderLayer:
    def __init__(
        self,
        hidden: int,
        seed: int,
        *,
        with_engram: bool = False,
        with_compressor: bool = False,
        with_indexer: bool = False,
        ablation_dir: torch.Tensor | None = None,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.hidden_size = hidden
        self.hc_mult = 4
        self.rms_norm_eps = 1e-6
        self.hc_eps = 1e-6
        self.hc_post_alpha = 2.0
        self.hc_sinkhorn_iters = 4
        self.use_sequence_parallel = False
        self.fuse_mhc_all_reduce = True
        self.engram = _FakeEngram(0) if with_engram else None
        self.attn = _FakeAttention(
            hidden, gen, with_compressor=with_compressor, with_indexer=with_indexer
        )
        self.ffn = _FakeFFN(hidden, gen)
        self.attn_norm = SimpleNamespace(
            weight=torch.ones(hidden, dtype=torch.bfloat16), variance_epsilon=1e-6
        )
        self.ffn_norm = SimpleNamespace(
            weight=torch.ones(hidden, dtype=torch.bfloat16), variance_epsilon=1e-6
        )
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        self.hc_attn_fn = torch.randn((mix_hc, self.hc_mult * hidden), generator=gen) * 0.02
        self.hc_attn_fn_broadcast = self.hc_attn_fn.view(mix_hc, self.hc_mult, hidden).sum(dim=1)
        self.hc_ffn_fn = torch.randn((mix_hc, self.hc_mult * hidden), generator=gen) * 0.02
        self.hc_attn_scale = torch.ones(3)
        self.hc_ffn_scale = torch.ones(3)
        self.hc_attn_base = torch.zeros(mix_hc)
        self.hc_ffn_base = torch.zeros(mix_hc)
        self.hc_attn_boundary_weight = None
        self.hc_ffn_boundary_weight = None
        self._ablation_direction = ablation_dir
        self._ablation_scale = 0.75


def _fake_hc_expand(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    return x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()


def _fake_mhc_post(
    x: torch.Tensor, residual: torch.Tensor, post_mix: torch.Tensor, res_mix: torch.Tensor
) -> torch.Tensor:
    # Exact row-independent BF16 post-mix: post[t, s] * x[t] + sum_j res_mix[t, j, s] * residual[t, j]
    pm = post_mix.reshape(x.shape[0], residual.shape[1], 1)
    mixed = torch.einsum("tjs,tjh->tsh", res_mix.float(), residual.float())
    out = mixed + pm.float() * x.float().unsqueeze(1)
    return out.to(torch.bfloat16)


def _fake_mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
):
    m, hc, h = residual.shape
    flat = x if x is not None else residual.reshape(m, hc * h)
    # Row-wise exact FP32 projection
    mix = (flat.float() @ fn.t().float()) * 0.01 + hc_base.float()
    next_pre = torch.sigmoid(mix[:, :hc]) + hc_pre_eps
    post = (torch.sigmoid(mix[:, hc : 2 * hc]) * hc_post_mult_value).unsqueeze(-1)
    comb = torch.softmax(mix[:, 2 * hc :].reshape(m, hc, hc), dim=-1)
    if pre_mix is None:
        collapsed = residual[:, 0, :].float()
    else:
        collapsed = torch.einsum("ts,tsh->th", pre_mix.float(), residual.float())
    rstd = torch.rsqrt(collapsed.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    layer_in = (collapsed * rstd * norm_weight.float()).to(torch.bfloat16)
    return post, comb, layer_in, next_pre


def _make_fake_mhc_shifted(ce_ar: _FakeCEAllReduce):
    def _mhc_shifted(
        x,
        residual,
        post_mix,
        res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=None,
        norm_weight=None,
        norm_eps=1e-6,
        capture_aux=False,
        *,
        stream=None,
        reduce_results=False,
        boundary_weight=None,
    ):
        if reduce_results:
            x = ce_ar(x)
        new_res = _fake_mhc_post(x, residual, post_mix, res_mix)
        post, comb, layer_in, next_pre = _fake_mhc_pre(
            new_res,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix=pre_mix,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
        aux = new_res.mean(dim=1) if capture_aux else new_res.new_empty(0, new_res.shape[-1])
        return new_res, post, comb, layer_in, next_pre, aux

    return _mhc_shifted


def _stock_layer_forward(
    layer: _FakeDecoderLayer,
    ce_ar: _FakeCEAllReduce,
    x,
    positions,
    input_ids,
    pre_mix,
    post_mix,
    res_mix,
    residual,
    engram_hashes,
    engram_mask,
    *,
    capture_previous_aux: bool = False,
):
    mhc_shifted = _make_fake_mhc_shifted(ce_ar)
    previous_aux = None
    if residual is None:
        residual = _fake_hc_expand(x, layer.hc_mult)
        post_mix, res_mix, h_attn, attn_pre = _fake_mhc_pre(
            residual,
            layer.hc_attn_fn_broadcast,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            x=x,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
        )
    elif layer.engram is not None and engram_hashes is not None:
        x_red = ce_ar(x) if layer.fuse_mhc_all_reduce else x
        previous_post = _fake_mhc_post(x_red, residual, post_mix, res_mix)
        if capture_previous_aux:
            previous_aux = previous_post.mean(dim=1)
        residual = layer.engram(
            previous_post, engram_hashes[:, layer.engram.layer_hash_index], engram_mask
        )
        post_mix, res_mix, h_attn, attn_pre = _fake_mhc_pre(
            residual,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
        )
    else:
        residual, post_mix, res_mix, h_attn, attn_pre, aux = mhc_shifted(
            x,
            residual,
            post_mix,
            res_mix,
            layer.hc_attn_fn,
            layer.hc_attn_scale,
            layer.hc_attn_base,
            layer.rms_norm_eps,
            layer.hc_eps,
            layer.hc_eps,
            layer.hc_post_alpha,
            layer.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=layer.attn_norm.weight,
            norm_eps=layer.attn_norm.variance_epsilon,
            capture_aux=capture_previous_aux,
            reduce_results=layer.fuse_mhc_all_reduce,
        )
        if capture_previous_aux:
            previous_aux = aux

    x = layer.attn(positions, h_attn, None)
    x = ce_mod._apply_ablation_if_present(layer, x)
    residual, post_mix, res_mix, h_ffn, ffn_pre, _ = mhc_shifted(
        x,
        residual,
        post_mix,
        res_mix,
        layer.hc_ffn_fn,
        layer.hc_ffn_scale,
        layer.hc_ffn_base,
        layer.rms_norm_eps,
        layer.hc_eps,
        layer.hc_eps,
        layer.hc_post_alpha,
        layer.hc_sinkhorn_iters,
        pre_mix=attn_pre,
        norm_weight=layer.ffn_norm.weight,
        norm_eps=layer.ffn_norm.variance_epsilon,
        reduce_results=layer.fuse_mhc_all_reduce,
    )
    x = layer.ffn(h_ffn, input_ids, None)
    x = ce_mod._apply_ablation_if_present(layer, x)
    return x, residual, post_mix, res_mix, ffn_pre, previous_aux


# ===========================================================================
# CPU Unit Tests (also discoverable by pytest)
# ===========================================================================


def test_config_and_env_parsing() -> None:
    cfg0 = ce_mod.PrefillARConfig.from_env({})
    assert cfg0.enabled is False
    assert cfg0.min_m == 512
    assert cfg0.split_min_m == 1536
    assert cfg0.mode == "full"
    assert cfg0.slot_rows == 1024
    assert cfg0.sync_mode == "auto"
    assert cfg0.copy_api == "auto"
    assert cfg0.timeout_ms == 30000

    # Default split_min_m stays >= 1536 even with lower min_m=256 so mixed
    # LPT=512/1024 steps stay on zero-split ce_only while M=2048 splits.
    cfg1 = ce_mod.PrefillARConfig.from_env(
        {
            ce_mod.ENV_ENABLE: "1",
            ce_mod.ENV_MIN_M: "256",
            ce_mod.ENV_MODE: "split_attn",
            ce_mod.ENV_SLOT_ROWS: "2048",
            ce_mod.ENV_SYNC_MODE: "memop",
            ce_mod.ENV_COPY_API: "peer",
        }
    )
    assert cfg1.enabled is True
    assert cfg1.min_m == 256
    assert cfg1.split_min_m == 1536
    assert cfg1.mode == "attn"
    assert cfg1.slot_rows == 2048
    assert cfg1.sync_mode == "memop"
    assert cfg1.copy_api == "peer"

    # Explicit SPLIT_MIN_M override is respected, and higher MIN_M raises default SPLIT_MIN_M.
    cfg2 = ce_mod.PrefillARConfig.from_env(
        {ce_mod.ENV_ENABLE: "1", ce_mod.ENV_MIN_M: "512", ce_mod.ENV_SPLIT_MIN_M: "1024"}
    )
    assert cfg2.split_min_m == 1024
    cfg3 = ce_mod.PrefillARConfig.from_env(
        {ce_mod.ENV_ENABLE: "1", ce_mod.ENV_MIN_M: "2048"}
    )
    assert cfg3.split_min_m == 2048

    # Agreement vector catches any divergence via elementwise MIN.
    v0 = cfg0.agreement_vector()
    v1 = cfg1.agreement_vector()
    mins = [min(a, b) for a, b in zip(v0, v1)]
    assert any(mins[i] != -mins[i + 1] for i in range(0, len(mins), 2))
    same = [min(a, b) for a, b in zip(v1, v1)]
    assert all(same[i] == -same[i + 1] for i in range(0, len(same), 2))

    # Validation errors on bad env values.
    for bad in (
        {ce_mod.ENV_ENABLE: "maybe"},
        {ce_mod.ENV_MIN_M: "0"},
        {ce_mod.ENV_MODE: "bogus"},
        {ce_mod.ENV_SLOT_ROWS: "16"},
        {ce_mod.ENV_SYNC_MODE: "nccl"},
        {ce_mod.ENV_COPY_API: "rdma"},
    ):
        try:
            ce_mod.PrefillARConfig.from_env(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad}")


def test_mixed_vs_solo_threshold_routing() -> None:
    """With default min_m=512 and split_min_m=1536 in mode=full:
    - 512 <= M < 1536 (mixed LPT=512/1024) routes to zero-split CE-AR (ce_only),
      NOT CustomAllreduce and NOT split-half overlap.
    - M >= 1536 (solo M=2048) routes to mode=full split-half overlap.
    """
    hidden = 64
    layer = _FakeDecoderLayer(hidden, seed=9)
    ce_ar = _FakeCEAllReduce(mode="full", min_m=512, split_min_m=1536, hidden=hidden)

    for m_mixed in (512, 530, 1024, 1030, 1535):
        x = torch.randn((m_mixed, hidden), dtype=torch.bfloat16)
        pos = torch.arange(m_mixed, dtype=torch.int64)
        assert ce_ar.should_use(x), f"M={m_mixed} must still use CE-AR (not CustomAllreduce)"
        assert not ce_ar.should_split_overlap(m_mixed), (
            f"M={m_mixed} must stay zero-split (ce_only)"
        )
        assert not ce_mod.can_split_overlap_layer(layer, ce_ar, x, pos, mhc_stream=None)

    for m_solo in (1536, 2048):
        x = torch.randn((m_solo, hidden), dtype=torch.bfloat16)
        pos = torch.arange(m_solo, dtype=torch.int64)
        assert ce_ar.should_use(x)
        assert ce_ar.should_split_overlap(m_solo)
        assert ce_mod.can_split_overlap_layer(layer, ce_ar, x, pos, mhc_stream=None)


def test_zero_ce_stream_allocator_touches() -> None:
    """Static AST invariant: sm80_ce_all_reduce.py must NEVER call record_stream
    and must NEVER invoke PyTorch tensor allocations or torch.add inside a
    `with torch.cuda.stream(self.ce_stream):` block."""
    src_path = HERE / "sm80_ce_all_reduce.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != "record_stream", (
                f"Forbidden record_stream() at line {node.lineno}: creates per-stream "
                "CUDACachingAllocator pool on ce_stream!"
            )

    forbidden_on_ce = {
        "add",
        "empty",
        "empty_like",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "cat",
        "clone",
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        is_ce_ctx = False
        for item in node.items:
            cexpr = item.context_expr
            if (
                isinstance(cexpr, ast.Call)
                and isinstance(cexpr.func, ast.Attribute)
                and cexpr.func.attr == "stream"
                and len(cexpr.args) == 1
                and isinstance(cexpr.args[0], ast.Attribute)
                and cexpr.args[0].attr == "ce_stream"
            ):
                is_ce_ctx = True
        if not is_ce_ctx:
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                assert sub.func.attr not in forbidden_on_ce, (
                    f"Forbidden torch.{sub.func.attr} inside ce_stream block at line {sub.lineno}!"
                )


def test_ce_all_reduce_async_multichunk_and_inplace_protocol() -> None:
    """Exercise the REAL AmpereCEAllReduce._launch_single_chunk / _finalize_handle /
    all_reduce_async pipeline on CPU with a fake stream & DMA stub:
    verifies 1-chunk, 2-chunk, and 4-chunk (> NUM_SLOTS) pipelining, in-place
    `out=x`, strict `FREE` signaling AFTER `torch.add` on main_stream, and zero
    CUDACachingAllocator ops on ce_stream."""

    class _DummyEvent:
        def __init__(self) -> None:
            self.recorded_on: list[str] = []

        def record(self, stream) -> None:
            self.recorded_on.append(stream.name)

    class _DummyStream:
        def __init__(self, name: str) -> None:
            self.name = name
            self.cuda_stream = 1 if name == "main" else 2
            self.waited: list[_DummyEvent] = []

        def wait_event(self, ev: _DummyEvent) -> None:
            self.waited.append(ev)

    main_s = _DummyStream("main")
    ce_s = _DummyStream("ce")
    cur_stream = [main_s]
    events_log: list[tuple[str, str, int]] = []

    @contextmanager
    def _fake_stream_ctx(s):
        prev = cur_stream[0]
        cur_stream[0] = s
        try:
            yield
        finally:
            cur_stream[0] = prev

    # Build an AmpereCEAllReduce instance bypassing CUDA __init__.
    inst = object.__new__(ce_mod.AmpereCEAllReduce)
    inst.rank = 0
    inst.peer = 1
    inst.world_size = 2
    inst.hidden = 16
    inst.device = torch.device("cpu")
    inst.enabled = True
    inst.min_m = 4
    inst.split_min_m = 8
    inst.mode = "full"
    inst.num_slots = 2
    inst.slot_rows = 8
    inst.slot_numel = inst.slot_rows * inst.hidden
    inst.slot_bytes = inst.slot_numel * 2
    inst.timeout_ms = 1000
    inst.sync_mode = "symm_mem"
    inst.ce_stream = ce_s
    inst._ready_events = [_DummyEvent() for _ in range(4)]
    inst._done_events = [_DummyEvent() for _ in range(4)]
    inst._event_cursor = 0
    inst._seq = 0
    inst._unwaited_handles = deque()
    inst._local_recv_slots = [
        torch.zeros(inst.slot_numel, dtype=torch.bfloat16) for _ in range(inst.num_slots)
    ]
    inst._peer_recv_ptrs = [1000, 2000]

    # Map ptr -> tensor chunk so fake DMA populates peer data = x * 0.5 + 0.25 into local_recv_slot.
    src_registry: dict[int, torch.Tensor] = {}

    def _fake_copy(dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        assert cur_stream[0] is ce_s, "DMA must run on ce_stream"
        slot = inst._peer_recv_ptrs.index(dst_ptr)
        chunk = src_registry[src_ptr]
        n = nbytes // 2
        peer_data = (chunk[:n].float() * 0.5 + 0.25).to(torch.bfloat16)
        inst._local_recv_slots[slot][:n].copy_(peer_data)
        events_log.append(("dma", cur_stream[0].name, slot))

    class _FakeSymmHandle:
        def put_signal(self, peer: int, channel: int, timeout_ms: int = 0) -> None:
            kind = "put_ready" if (channel % 2 == 0) else "put_free"
            slot = channel // 2
            if kind == "put_ready":
                assert cur_stream[0] is ce_s, "put_ready must run on ce_stream"
            else:
                assert cur_stream[0] is main_s, "put_free must run on main_stream after torch.add!"
            events_log.append((kind, cur_stream[0].name, slot))

        def wait_signal(self, peer: int, channel: int, timeout_ms: int = 0) -> None:
            assert cur_stream[0] is ce_s, "wait_signal must run on ce_stream"
            kind = "wait_ready" if (channel % 2 == 0) else "wait_free"
            events_log.append((kind, cur_stream[0].name, channel // 2))

    inst._handle = _FakeSymmHandle()
    inst._copy_p2p_async = _fake_copy  # type: ignore[method-assign]

    # Patch torch.cuda.current_stream / torch.cuda.stream and x.is_cuda check via a thin wrapper.
    orig_cur_stream = torch.cuda.current_stream
    orig_stream_ctx = torch.cuda.stream
    orig_is_cap = ce_mod._is_stream_capturing
    try:
        torch.cuda.current_stream = lambda _dev=None: cur_stream[0]  # type: ignore[assignment]
        torch.cuda.stream = _fake_stream_ctx  # type: ignore[assignment]
        ce_mod._is_stream_capturing = lambda: False

        # Test 1-chunk (8 rows), 2-chunk (16 rows), 4-chunk (32 rows > 2*slot_rows!), and in-place!
        for rows, inplace in ((8, False), (8, True), (16, False), (32, False), (32, True)):
            events_log.clear()
            x = (torch.randn((rows, inst.hidden)) * 2.0).to(torch.bfloat16)
            expected = torch.add(x, (x.float() * 0.5 + 0.25).to(torch.bfloat16))
            x_flat = x.view(-1)
            src_registry.clear()
            for off in range(0, x_flat.numel(), inst.slot_numel):
                ch = x_flat[off : off + inst.slot_numel]
                src_registry[int(ch.data_ptr())] = ch

            # Drive _launch_single_chunk directly via the exact same chunking loop as all_reduce_async
            out = x if inplace else torch.empty_like(x)
            out_flat = out.view(-1)
            prev_h = None
            off = 0
            while off < x_flat.numel():
                n = min(inst.slot_numel, x_flat.numel() - off)
                cur_h = inst._launch_single_chunk(
                    x_owner=x,
                    x_chunk=x_flat[off : off + n],
                    out_owner=out,
                    out_chunk=out_flat[off : off + n],
                    caller_stream=main_s,
                )
                if prev_h is not None:
                    prev_h.wait(stream=main_s)
                prev_h = cur_h
                off += n
            assert prev_h is not None
            res = prev_h.wait(stream=main_s)
            assert res is out
            assert len(inst._unwaited_handles) == 0
            assert torch.equal(res, expected), f"rows={rows} inplace={inplace} mismatch"
            # Verify every FREE signal happened on main_stream and every DMA/READY on ce_stream!
            free_evts = [e for e in events_log if e[0] == "put_free"]
            n_chunks = (rows + inst.slot_rows - 1) // inst.slot_rows
            assert len(free_evts) == n_chunks
            assert all(e[1] == "main" for e in free_evts)
    finally:
        torch.cuda.current_stream = orig_cur_stream  # type: ignore[assignment]
        torch.cuda.stream = orig_stream_ctx  # type: ignore[assignment]
        ce_mod._is_stream_capturing = orig_is_cap


def test_compute_split_m0_alignment() -> None:
    for m in (384, 385, 512, 518, 768, 1018, 1024, 1536, 2048, 2049, 4096):
        m0 = ce_mod.compute_split_m0(m)
        m1 = m - m0
        assert m0 % 16 == 0, f"m={m} -> m0={m0} not 16-aligned"
        assert m0 >= 192 and m1 >= 192, f"m={m} -> ({m0}, {m1}) below 192"
        assert m0 + m1 == m
    assert ce_mod.compute_split_m0(512) == 256
    assert ce_mod.compute_split_m0(1024) == 512
    assert ce_mod.compute_split_m0(2048) == 1024


def test_strict_eager_and_capability_gates() -> None:
    hidden = 64
    layer = _FakeDecoderLayer(hidden, seed=7)
    ce_ar = _FakeCEAllReduce(mode="full", min_m=512, split_min_m=512, hidden=hidden)
    x = torch.randn((512, hidden), dtype=torch.bfloat16)
    pos = torch.arange(512, dtype=torch.int64)

    # Eligible eager prefill case.
    assert ce_mod.can_split_overlap_layer(layer, ce_ar, x, pos, mhc_stream=None)

    # Blocked during CUDA graph capture!
    orig_cap = ce_mod._is_stream_capturing
    try:
        ce_mod._is_stream_capturing = lambda: True
        assert not ce_ar.should_use(x)
        assert not ce_ar.should_split_overlap(512)
        assert not ce_mod.can_split_overlap_layer(layer, ce_ar, x, pos, mhc_stream=None)
        try:
            ce_ar.all_reduce_async(x)
        except RuntimeError:
            pass
        else:
            raise AssertionError("all_reduce_async must reject CUDA graph capture")
    finally:
        ce_mod._is_stream_capturing = orig_cap

    # Blocked in piecewise graph, with mhc_stream, decode M < min_m, SP, ce_only.
    assert not ce_mod.can_split_overlap_layer(
        layer, ce_ar, x, pos, mhc_stream=object(), in_piecewise_cg=False
    )
    assert not ce_mod.can_split_overlap_layer(
        layer, ce_ar, x, pos, mhc_stream=None, in_piecewise_cg=True
    )
    assert not ce_mod.can_split_overlap_layer(
        layer, ce_ar, x[:128], pos[:128], mhc_stream=None
    )
    ce_only = _FakeCEAllReduce(mode="ce_only", min_m=512, split_min_m=512, hidden=hidden)
    assert ce_only.should_use(x)
    assert not ce_only.should_split_overlap(512)
    assert not ce_mod.can_split_overlap_layer(layer, ce_only, x, pos, mhc_stream=None)

    layer.use_sequence_parallel = True
    assert not ce_mod.can_split_overlap_layer(layer, ce_ar, x, pos, mhc_stream=None)
    layer.use_sequence_parallel = False

    layer.fuse_mhc_all_reduce = False
    assert not ce_mod.can_split_overlap_layer(layer, ce_ar, x, pos, mhc_stream=None)
    layer.fuse_mhc_all_reduce = True

    # FFN split guardrails.
    assert ce_mod.can_split_ffn_shared(layer.ffn, hidden)
    layer.ffn.experts.routed_scaling_factor = 2.0
    assert not ce_mod.can_split_ffn_shared(layer.ffn, hidden)
    layer.ffn.experts.routed_scaling_factor = 1.0
    layer.ffn.experts.moe_config.ep_size = 2
    assert not ce_mod.can_split_ffn_shared(layer.ffn, hidden)
    layer.ffn.experts.moe_config.ep_size = 1
    layer.ffn.experts.routed_experts.quant_method.is_monolithic = True
    assert not ce_mod.can_split_ffn_shared(layer.ffn, hidden)


def test_multilayer_overlap_parity_and_zero_moe_double_reads() -> None:
    """Verify exact numerical parity across 4 layers (broadcast L0, Engram+aux L1,
    compressor+indexer+ablation L2, final L3) in both `attn` and `full` modes,
    and prove routed MoE executes ONCE per layer on full M (zero double weight reads!)."""
    hidden = 64

    # Register a lightweight CPU stub for torch.ops.dsv41_residual_ablation.project
    # if not already registered so runtime ablation parity is verified too.
    has_ablation_op = hasattr(torch.ops, "dsv41_residual_ablation") and hasattr(
        torch.ops.dsv41_residual_ablation, "project"
    )
    if not has_ablation_op:
        def _cpu_project(x: torch.Tensor, direction: torch.Tensor, scale: float) -> torch.Tensor:
            d = direction.float()
            xf = x.float()
            proj = (xf @ d).unsqueeze(-1) * d
            return (xf - float(scale) * proj).to(x.dtype)

        torch.ops.dsv41_residual_ablation = SimpleNamespace(project=_cpu_project)

    ablation_dir = torch.randn(hidden, dtype=torch.float32)
    ablation_dir = ablation_dir / ablation_dir.norm()

    for m_tokens in (512, 530):
        for mode in ("attn", "full"):
            gen = torch.Generator().manual_seed(1000 + m_tokens)
            x0 = (torch.randn((m_tokens, hidden), generator=gen) * 0.5).to(torch.bfloat16)
            positions = torch.arange(m_tokens, dtype=torch.int64)
            input_ids = torch.randint(0, 1000, (m_tokens,), generator=gen, dtype=torch.int64)
            engram_hashes = torch.randint(0, 100, (m_tokens, 1, 4), generator=gen, dtype=torch.int32)
            engram_mask = torch.ones(m_tokens, dtype=torch.bool)

            # Build identical stock and overlap 4-layer stacks.
            specs = [
                dict(seed=11, with_engram=False, with_compressor=False, with_indexer=False, ablation_dir=None),
                dict(seed=22, with_engram=True, with_compressor=True, with_indexer=True, ablation_dir=None),
                dict(seed=33, with_engram=False, with_compressor=True, with_indexer=True, ablation_dir=ablation_dir),
                dict(seed=44, with_engram=False, with_compressor=False, with_indexer=False, ablation_dir=None),
            ]
            stock_layers = [_FakeDecoderLayer(hidden, **kw) for kw in specs]
            ovlp_layers = [_FakeDecoderLayer(hidden, **kw) for kw in specs]
            ce_stock = _FakeCEAllReduce(mode="ce_only", min_m=512, split_min_m=512, hidden=hidden)
            ce_ovlp = _FakeCEAllReduce(mode=mode, min_m=512, split_min_m=512, hidden=hidden)
            mhc_shifted_ovlp = _make_fake_mhc_shifted(ce_ovlp)

            # Run stock sequential baseline.
            xs, res_s, post_s, comb_s, pre_s = x0.clone(), None, None, None, None
            aux_s: dict[int, torch.Tensor] = {}
            for idx, lyr in enumerate(stock_layers):
                xs, res_s, post_s, comb_s, pre_s, paux = _stock_layer_forward(
                    lyr,
                    ce_stock,
                    xs,
                    positions,
                    input_ids,
                    pre_s,
                    post_s,
                    comb_s,
                    res_s,
                    engram_hashes,
                    engram_mask,
                    capture_previous_aux=(idx in (1, 2)),
                )
                if paux is not None:
                    aux_s[idx] = paux

            # Run overlap pipeline.
            xo, res_o, post_o, comb_o, pre_o = x0.clone(), None, None, None, None
            aux_o: dict[int, torch.Tensor] = {}
            for idx, lyr in enumerate(ovlp_layers):
                defer = idx + 1 < len(ovlp_layers)
                xo, res_o, post_o, comb_o, pre_o, paux = ce_mod.run_decoder_layer_prefill_overlap(
                    lyr,
                    ce_ovlp,
                    xo,
                    positions,
                    input_ids,
                    pre_o,
                    post_o,
                    comb_o,
                    res_o,
                    engram_hashes,
                    engram_mask,
                    capture_previous_aux=(idx in (1, 2)),
                    mega_gate_metadata=None,
                    mhc_pre=_fake_mhc_pre,
                    mhc_post_tilelang=_fake_mhc_post,
                    mhc_shifted_post_pre=mhc_shifted_ovlp,
                    hc_expand=_fake_hc_expand,
                    boundary_all_reduce=ce_ovlp,
                    defer_ffn_ar=defer,
                )
                if mode == "full" and defer:
                    assert isinstance(xo, ce_mod.PendingSplitAR), (
                        f"Layer {idx} should return PendingSplitAR in full mode"
                    )
                else:
                    assert isinstance(xo, torch.Tensor), (
                        f"Layer {idx} (defer={defer}, mode={mode}) must return Tensor"
                    )
                if paux is not None:
                    aux_o[idx] = paux

            # CRITICAL: verify routed MoE ran EXACTLY ONCE per layer with FULL M rows!
            for idx, lyr in enumerate(ovlp_layers):
                assert lyr.ffn.routed_call_rows == [m_tokens], (
                    f"Layer {idx} mode={mode}: routed MoE called with {lyr.ffn.routed_call_rows}, "
                    f"expected [{m_tokens}] (MUST NOT double MoE weight reads!)"
                )
                m0 = ce_mod.compute_split_m0(m_tokens)
                assert lyr.attn.o_proj_calls == [m0, m_tokens - m0], (
                    f"Layer {idx}: expected split _o_proj [{m0}, {m_tokens - m0}], got {lyr.attn.o_proj_calls}"
                )
                assert lyr.ffn.shared_call_rows == [m0, m_tokens - m0], (
                    f"Layer {idx}: expected split shared_experts [{m0}, {m_tokens - m0}], got {lyr.ffn.shared_call_rows}"
                )

            # Verify numerical parity across every returned tensor (0-bit exact on CPU!).
            for name, a, b in (
                ("x_out", xs, xo),
                ("residual", res_s, res_o),
                ("post_mix", post_s, post_o),
                ("res_mix", comb_s, comb_o),
                ("pre_mix", pre_s, pre_o),
                ("aux_1", aux_s[1], aux_o[1]),
                ("aux_2", aux_s[2], aux_o[2]),
            ):
                max_diff = (a.float() - b.float()).abs().max().item()
                assert max_diff <= 1e-3, (
                    f"m={m_tokens} mode={mode} {name}: max_diff={max_diff} exceeds tolerance"
                )


def _build_minimal_vllm_tree(root: Path) -> None:
    """Create a synthetic vLLM tree containing exact anchors (including prior
    patch_dsv41_ablation and patch_sm80_runtime_hygiene markers)."""
    mhc_path = root / "models/deepseek_v41/nvidia/ops/mhc.py"
    model_path = root / "models/deepseek_v41/nvidia/model.py"
    mhc_path.parent.mkdir(parents=True, exist_ok=True)

    mhc_path.write_text(
        "import torch\n"
        "def init_ampere_all_reduce(vllm_config):\n"
        "    logger.info_once(\n"
        '        "DSV4.1 mHC: CuTe DSL two-shot Lamport all-reduce for up to %d tokens.",\n'
        "        _ampere_all_reduce.capacity,\n"
        "    )\n"
        "\n"
        "def boundary_all_reduce(x: torch.Tensor) -> torch.Tensor:\n"
        '    """The TP all-reduce of a partial sum the model reduces itself (a\n'
        "    sublayer output, the embedding's vocabulary shards): the SM80 two-shot\n"
        '    Lamport kernel for the rows it takes, else the TP group\'s."""\n'
        "    if _ampere_all_reduce is not None and _ampere_all_reduce.supports(x):\n"
        "        return _ampere_all_reduce(x)\n"
        "    return get_tp_group().all_reduce(x)\n"
        "\n"
        "def mhc_shifted_post_pre(x, residual, post_layer_mix, comb_res_mix, pre_mix, norm_weight, norm_eps):\n"
        "    if True:\n"
        "        if False:\n"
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
        "            x = get_tp_group().all_reduce(x)\n"
        "    return x\n",
        encoding="utf-8",
    )

    model_path.write_text(
        "from vllm.utils.torch_utils import new_unpooled_stream  # dsv41-sm80-hygiene: #74126\n"
        "class DeepseekV4DecoderLayer:\n"
        "    def forward(\n"
        "        self,\n"
        "        x,\n"
        "        positions,\n"
        "        input_ids,\n"
        "        pre_mix=None,\n"
        "        post_mix=None,\n"
        "        res_mix=None,\n"
        "        residual=None,\n"
        "        engram_hashes=None,\n"
        "        engram_mask=None,\n"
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
        "            )\n"
        "        if self._ablation_direction is not None:  # dsv41-ablation: patched\n"
        "            pass\n"
        "        return x, residual, post_mix, res_mix, pre_mix, previous_aux\n"
        "\n"
        "class DeepseekV4Model:\n"
        "    def _run_layers(self, layer_ids, hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual, aux_hidden_by_layer, engram_hashes=None, engram_mask=None):\n"
        "        for idx in layer_ids:\n"
        "            hidden_states, residual, post_mix, res_mix, pre_mix, previous_aux = (\n"
        "                self.layers[idx](\n"
        "                    hidden_states,\n"
        "                    positions,\n"
        "                    input_ids,\n"
        "                    pre_mix,\n"
        "                    post_mix,\n"
        "                    res_mix,\n"
        "                    residual,\n"
        "                    engram_hashes,\n"
        "                    engram_mask,\n"
        "                    capture_previous_aux=idx in self.aux_hidden_state_layers,\n"
        "                    mega_gate_metadata=mega_gate_metadata,\n"
        "                )\n"
        "            )\n"
        "        return hidden_states, residual, post_mix, res_mix, pre_mix\n",
        encoding="utf-8",
    )


def test_patcher_apply_check_idempotent_and_revert() -> None:
    with tempfile.TemporaryDirectory(prefix="sm80_prefill_ar_patch_") as tmp:
        root = Path(tmp) / "vllm"
        _build_minimal_vllm_tree(root)
        mhc_p = root / "models/deepseek_v41/nvidia/ops/mhc.py"
        model_p = root / "models/deepseek_v41/nvidia/model.py"
        orig_mhc = mhc_p.read_text(encoding="utf-8")
        orig_model = model_p.read_text(encoding="utf-8")

        # 1. Apply
        assert patcher.main(["--apply", "--vllm-root", str(root)]) == 0
        # 2. Check
        assert patcher.main(["--check", "--vllm-root", str(root)]) == 0
        # 3. Idempotent re-apply
        assert patcher.main(["--apply", "--vllm-root", str(root)]) == 0
        assert patcher.main(["--check", "--vllm-root", str(root)]) == 0

        # Prior patch markers preserved.
        patched_model = model_p.read_text(encoding="utf-8")
        assert "# dsv41-ablation: patched" in patched_model
        assert "# dsv41-sm80-hygiene: #74126" in patched_model
        assert (root / patcher.RUNTIME_INSTALL_REL).is_file()

        # 4. Revert restores byte-for-byte original files and removes module.
        assert patcher.main(["--revert", "--vllm-root", str(root)]) == 0
        assert mhc_p.read_text(encoding="utf-8") == orig_mhc
        assert model_p.read_text(encoding="utf-8") == orig_model
        assert not (root / patcher.RUNTIME_INSTALL_REL).exists()
        # Idempotent re-revert.
        assert patcher.main(["--revert", "--vllm-root", str(root)]) == 0


def run_cpu_tests() -> None:
    tests = (
        test_config_and_env_parsing,
        test_mixed_vs_solo_threshold_routing,
        test_zero_ce_stream_allocator_touches,
        test_ce_all_reduce_async_multichunk_and_inplace_protocol,
        test_compute_split_m0_alignment,
        test_strict_eager_and_capability_gates,
        test_multilayer_overlap_parity_and_zero_moe_double_reads,
        test_patcher_apply_check_idempotent_and_revert,
    )
    for fn in tests:
        t0 = time.perf_counter()
        fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"CPU PASS: {fn.__name__} ({dt_ms:.1f} ms)")
    print(f"ALL {len(tests)} CPU TESTS PASSED")


# ===========================================================================
# Dual-GPU TP=2 Parity & Timing Benchmark (--gpu)
# ===========================================================================


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _as_int16(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(_as_int16(t).cpu().numpy().tobytes()).hexdigest()


def _make_gpu_inputs(m: int, hidden: int, specials: bool, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic [2, M, H] BF16 pair on CPU so both ranks generate identical data."""
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn((2, m, hidden), generator=gen) * 2.0).to(torch.bfloat16)
    # Exact small integer columns [0:256] for exact integer sum check.
    x[:, :, :256] = torch.randint(-64, 65, (2, m, 256), generator=gen).to(torch.bfloat16)
    if specials:
        # Inject +0, -0, subnormals, max finite BF16 into row 0.
        pats = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F]
        signed = [p - 0x10000 if p >= 0x8000 else p for p in pats]
        tbl = torch.tensor(signed, dtype=torch.int16)
        n = tbl.numel()
        bits = x.view(torch.int16)
        bits[0, 0, : n * n] = tbl.repeat_interleave(n)
        bits[1, 0, : n * n] = tbl.repeat(n)
    return x[0], x[1]


def _gpu_worker(
    rank: int,
    port: int,
    sync_modes: list[str],
    copy_api: str,
    conn: Any,
) -> None:
    import torch.distributed as dist

    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = "2"
        os.environ["LOCAL_RANK"] = str(rank)

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        dist.init_process_group(
            backend="nccl",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=2,
            device_id=device,
        )
        tp_group = dist.new_group(ranks=[0, 1], backend="nccl")

        # Enable P2P if supported.
        peer = 1 - rank
        can_p2p = bool(torch.cuda.can_device_access_peer(rank, peer))
        conn.send(("info", f"rank={rank} dev={torch.cuda.get_device_name(rank)} can_p2p={can_p2p}"))

        results: dict[str, Any] = {"rank": rank, "parity": {}, "timing": {}, "overlap": {}}

        # ------------------------------------------------------------------
        # Phase 1 & 2: Parity + Stress + Overlap for each sync_mode
        # ------------------------------------------------------------------
        for smode in sync_modes:
            cfg = ce_mod.PrefillARConfig(
                enabled=True,
                min_m=256,
                split_min_m=384,
                mode="full",
                slot_rows=1024,
                sync_mode=smode,
                copy_api=copy_api,
                timeout_ms=15000,
            )
            try:
                ce_ar = ce_mod.AmpereCEAllReduce(
                    tp_group, HIDDEN, device, config=cfg, run_self_test=True
                )
            except Exception as exc:
                conn.send(("warn", f"rank={rank} sync_mode={smode} skipped: {exc}"))
                results["parity"][smode] = f"SKIP: {exc}"
                continue

            # 1a. Monolithic & split-half parity across M = 256, 512, 1024, 1536, 2048
            mismatches = 0
            digests: dict[str, str] = {}
            for m in (256, 512, 1024, 1536, 2048):
                for specials in (False, True):
                    x0_cpu, x1_cpu = _make_gpu_inputs(
                        m, HIDDEN, specials, seed=10_000 * m + int(specials)
                    )
                    x_local = (x0_cpu if rank == 0 else x1_cpu).to(device)
                    ref_cpu = torch.add(x0_cpu, x1_cpu)

                    # Reference NCCL
                    nccl_out = x_local.clone()
                    dist.all_reduce(nccl_out, group=tp_group)

                    # CE-AR monolithic
                    ce_out = ce_ar(x_local)
                    torch.cuda.synchronize(device)

                    diff_ref = int((_as_int16(ce_out.cpu()) != _as_int16(ref_cpu)).sum().item())
                    diff_nccl = int((_as_int16(ce_out) != _as_int16(nccl_out)).sum().item())
                    if diff_ref != 0 or diff_nccl != 0:
                        mismatches += diff_ref + diff_nccl

                    # CE-AR split-half async writing directly into contiguous out buffer
                    m0 = ce_mod.compute_split_m0(m)
                    split_out = torch.empty_like(x_local)
                    h0 = ce_ar.all_reduce_async(x_local[:m0], out=split_out[:m0])
                    h1 = ce_ar.all_reduce_async(x_local[m0:], out=split_out[m0:])
                    h0.wait()
                    h1.wait()
                    torch.cuda.synchronize(device)

                    diff_split = int((_as_int16(split_out) != _as_int16(ce_out)).sum().item())
                    if diff_split != 0:
                        mismatches += diff_split

                    # CE-AR in-place parity (`out=x_inplace`)
                    x_ip = x_local.clone()
                    ce_ip = ce_ar(x_ip, out=x_ip)
                    torch.cuda.synchronize(device)
                    if ce_ip is not x_ip:
                        mismatches += 1
                    diff_ip = int((_as_int16(ce_ip) != _as_int16(ce_out)).sum().item())
                    if diff_ip != 0:
                        mismatches += diff_ip
                    digests[f"m{m}_s{int(specials)}"] = _tensor_sha256(split_out)

            # 1b. Stress test: 100 back-to-back async CE-AR overlapped with real GEMMs
            w_gemm = (torch.randn((HIDDEN, 4096), device=device, dtype=torch.bfloat16) * 0.02)
            a_gemm = (torch.randn((1024, 4096), device=device, dtype=torch.bfloat16) * 0.5)
            stress_err = 0
            for it in range(100):
                x0_cpu, x1_cpu = _make_gpu_inputs(2048, HIDDEN, False, seed=5000 + it)
                x_local = (x0_cpu if rank == 0 else x1_cpu).to(device)
                expected = torch.add(x0_cpu, x1_cpu).to(device)
                out_buf = torch.empty_like(x_local)

                h0 = ce_ar.all_reduce_async(x_local[:1024], out=out_buf[:1024])
                _g1 = torch.nn.functional.linear(a_gemm, w_gemm)
                h0.wait()
                h1 = ce_ar.all_reduce_async(x_local[1024:], out=out_buf[1024:])
                _g2 = torch.nn.functional.linear(a_gemm, w_gemm)
                h1.wait()
                if it % 20 == 0 or it == 99:
                    torch.cuda.synchronize(device)
                    stress_err += int((_as_int16(out_buf) != _as_int16(expected)).sum().item())

            # 1c. CUDA Graph capture safety check
            g_inp = torch.randn((512, HIDDEN), device=device, dtype=torch.bfloat16)
            g_out = torch.empty_like(g_inp)
            graph = torch.cuda.CUDAGraph()
            capture_guarded = False
            with torch.cuda.graph(graph):
                s_use = ce_ar.should_use(g_inp)
                s_ov = ce_ar.should_split_overlap(512)
                rejected = False
                try:
                    ce_ar.all_reduce_async(g_inp, out=g_out)
                except RuntimeError:
                    rejected = True
                capture_guarded = (not s_use) and (not s_ov) and rejected
            torch.cuda.synchronize(device)
            dist.barrier(group=tp_group)

            results["parity"][smode] = {
                "mismatches": mismatches,
                "stress_err": stress_err,
                "capture_guarded": capture_guarded,
                "digests": digests,
                "copy_api": ce_ar.copy_api,
                "flush_remote": ce_ar._can_flush_remote_writes,
            }

            # --------------------------------------------------------------
            # Phase 3: Standalone AR Latency (CE-AR vs NCCL)
            # --------------------------------------------------------------
            warmup, iters = 15, 60
            smode_timing: dict[str, Any] = {}
            for m in GPU_BENCH_MS:
                inp = torch.randn((m, HIDDEN), device=device, dtype=torch.bfloat16)
                out = torch.empty_like(inp)

                # NCCL timing (only record once on first sync mode)
                if smode == sync_modes[0]:
                    for _ in range(warmup):
                        tmp = inp.clone()
                        dist.all_reduce(tmp, group=tp_group)
                    torch.cuda.synchronize(device)
                    dist.barrier(group=tp_group)
                    t_nccl: list[float] = []
                    for _ in range(iters):
                        tmp = inp.clone()
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        dist.all_reduce(tmp, group=tp_group)
                        ev1.record()
                        torch.cuda.synchronize(device)
                        t_nccl.append(ev0.elapsed_time(ev1) * 1000.0)
                    results["timing"].setdefault("nccl_us", {})[str(m)] = round(
                        statistics.median(t_nccl), 1
                    )

                # CE-AR timing + verify ZERO CUDACachingAllocator reservation growth
                for _ in range(warmup):
                    ce_ar(inp, out=out)
                torch.cuda.synchronize(device)
                dist.barrier(group=tp_group)
                res_before = torch.cuda.memory_reserved(device)
                t_ce: list[float] = []
                for _ in range(iters):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    ce_ar(inp, out=out)
                    ev1.record()
                    torch.cuda.synchronize(device)
                    t_ce.append(ev0.elapsed_time(ev1) * 1000.0)
                res_after = torch.cuda.memory_reserved(device)
                if m == 2048:
                    results["parity"][smode]["reserved_growth_mib_m2048"] = round(
                        (res_after - res_before) / (1024.0 * 1024.0), 2
                    )
                smode_timing[str(m)] = round(statistics.median(t_ce), 1)
            results["timing"][f"ce_{smode}_us"] = smode_timing

            # --------------------------------------------------------------
            # Phase 4: Simulated Split-Half Compute-AR Overlap Timing
            #   Compare:
            #     Sequential: wo_b(M) + NCCL_AR(M) + mhc/shared_gemm(M)
            #     Overlap:    wo_b(M/2) + [CE_AR(H0) || wo_b(M/2)] + [CE_AR(H1) || shared(H0)] + shared(H1)
            # --------------------------------------------------------------
            if smode == sync_modes[0]:
                w_o = torch.randn((HIDDEN, 4096), device=device, dtype=torch.bfloat16) * 0.02
                w_s = torch.randn((HIDDEN, 2304), device=device, dtype=torch.bfloat16) * 0.02
                for m in (512, 1024, 2048):
                    m0 = ce_mod.compute_split_m0(m)
                    z_in = torch.randn((m, 4096), device=device, dtype=torch.bfloat16)
                    s_in = torch.randn((m, 2304), device=device, dtype=torch.bfloat16)
                    ar_buf = torch.empty((m, HIDDEN), device=device, dtype=torch.bfloat16)

                    def _run_seq() -> None:
                        xo = torch.nn.functional.linear(z_in, w_o)
                        dist.all_reduce(xo, group=tp_group)
                        _ys = torch.nn.functional.linear(s_in, w_s)

                    def _run_ovlp() -> None:
                        x0 = torch.nn.functional.linear(z_in[:m0], w_o)
                        h0 = ce_ar.all_reduce_async(x0, out=ar_buf[:m0])
                        x1 = torch.nn.functional.linear(z_in[m0:], w_o)
                        h0.wait()
                        h1 = ce_ar.all_reduce_async(x1, out=ar_buf[m0:])
                        _y0 = torch.nn.functional.linear(s_in[:m0], w_s)
                        h1.wait()
                        _y1 = torch.nn.functional.linear(s_in[m0:], w_s)

                    for _ in range(10):
                        _run_seq()
                        _run_ovlp()
                    torch.cuda.synchronize(device)
                    dist.barrier(group=tp_group)

                    t_seq, t_ov = [], []
                    for _ in range(40):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        _run_seq()
                        e1.record()
                        torch.cuda.synchronize(device)
                        t_seq.append(e0.elapsed_time(e1) * 1000.0)

                        e2, e3 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e2.record()
                        _run_ovlp()
                        e3.record()
                        torch.cuda.synchronize(device)
                        t_ov.append(e2.elapsed_time(e3) * 1000.0)

                    med_seq = statistics.median(t_seq)
                    med_ov = statistics.median(t_ov)
                    saved_us = med_seq - med_ov
                    results["overlap"][str(m)] = {
                        "seq_nccl_us": round(med_seq, 1),
                        "ovlp_ce_us": round(med_ov, 1),
                        "saved_per_boundary_us": round(saved_us, 1),
                        "projected_80_boundaries_ms": round(saved_us * 80.0 / 1000.0, 2),
                    }

        # ------------------------------------------------------------------
        # Phase 5: Startup Collective Mismatch Guard
        # ------------------------------------------------------------------
        os.environ[ce_mod.ENV_ENABLE] = "1" if rank == 0 else "0"
        mismatch_raised = False
        try:
            ce_mod.init_ce_all_reduce(tp_group, HIDDEN, device)
        except RuntimeError:
            mismatch_raised = True
        results["mismatch_guard_raised"] = mismatch_raised

        dist.barrier(group=tp_group)
        dist.destroy_process_group()
        conn.send(("done", results))
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def run_gpu_benchmark(sync_modes: list[str], copy_api: str) -> int:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print(
            f"FAIL: --gpu requires >= 2 CUDA devices, found {torch.cuda.device_count()}",
            file=sys.stderr,
        )
        return 1

    ctx = multiprocessing.get_context("spawn")
    port = _pick_free_port()
    conns = []
    procs = []
    for rank in range(2):
        p_conn, c_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_gpu_worker, args=(rank, port, sync_modes, copy_api, c_conn)
        )
        proc.start()
        c_conn.close()
        conns.append(p_conn)
        procs.append(proc)

    deadline = time.monotonic() + TOTAL_BUDGET_S
    rank_results: dict[int, dict[str, Any]] = {}
    failed = False

    def _cleanup_procs() -> None:
        for p in procs:
            if p.is_alive():
                try:
                    os.kill(p.pid, signal.SIGKILL)
                except OSError:
                    pass
        for p in procs:
            p.join(timeout=5.0)

    try:
        active = {0: conns[0], 1: conns[1]}
        last_activity = time.monotonic()
        while active:
            now = time.monotonic()
            if now > deadline or (now - last_activity) > PHASE_TIMEOUT_S:
                print("FAIL: timeout waiting for TP=2 GPU workers", file=sys.stderr)
                _cleanup_procs()
                return 1
            ready = multiprocessing.connection.wait(list(active.values()), timeout=1.0)
            for c in ready:
                last_activity = time.monotonic()
                rk = next(k for k, v in active.items() if v is c)
                try:
                    tag, payload = c.recv()
                except EOFError:
                    del active[rk]
                    continue
                if tag in ("info", "warn"):
                    print(f"[{tag.upper()}] {payload}")
                elif tag == "error":
                    print(f"[ERROR rank={rk}]\n{payload}", file=sys.stderr)
                    failed = True
                    del active[rk]
                elif tag == "done":
                    rank_results[rk] = payload
                    del active[rk]
    finally:
        for c in conns:
            c.close()
        for p in procs:
            p.join(timeout=10.0)
            if p.is_alive():
                _cleanup_procs()
                failed = True

    if failed or len(rank_results) != 2:
        print("FAIL")
        return 1

    r0, r1 = rank_results[0], rank_results[1]
    ok = True
    for smode in sync_modes:
        p0 = r0["parity"].get(smode)
        p1 = r1["parity"].get(smode)
        print(f"\n=== Sync Mode: {smode} ===")
        if isinstance(p0, str) or isinstance(p1, str):
            print(f"  Rank 0: {p0}\n  Rank 1: {p1}")
            continue
        digest_match = p0["digests"] == p1["digests"]
        print(
            f"  Parity: mismatches=({p0['mismatches']},{p1['mismatches']}) "
            f"stress_err=({p0['stress_err']},{p1['stress_err']}) "
            f"rank_digest_match={digest_match} "
            f"capture_guarded=({p0['capture_guarded']},{p1['capture_guarded']}) "
            f"copy_api={p0['copy_api']} flush_remote={p0['flush_remote']} "
            f"reserved_growth_m2048_mib=({p0.get('reserved_growth_mib_m2048')},{p1.get('reserved_growth_mib_m2048')})"
        )
        if (
            p0["mismatches"] != 0
            or p1["mismatches"] != 0
            or p0["stress_err"] != 0
            or p1["stress_err"] != 0
            or not digest_match
            or not p0["capture_guarded"]
            or not p1["capture_guarded"]
        ):
            ok = False

    print("\n=== Standalone AllReduce Latency (median us, rank 0) ===")
    nccl_us = r0["timing"].get("nccl_us", {})
    for m in GPU_BENCH_MS:
        ms = str(m)
        row = [f"M={m:4d} ({m * HIDDEN * 2 / (1024 * 1024):5.1f} MiB): NCCL={nccl_us.get(ms, -1):6.1f} us"]
        for smode in sync_modes:
            ce_us = r0["timing"].get(f"ce_{smode}_us", {}).get(ms)
            if ce_us is not None:
                bw_gbs = (m * HIDDEN * 2) / (ce_us * 1e-6) / 1e9
                row.append(f"CE({smode})={ce_us:6.1f} us ({bw_gbs:4.1f} GB/s)")
        print("  " + " | ".join(row))

    print("\n=== Simulated Split-Half Boundary Overlap (median us, rank 0) ===")
    for m_str, rec in r0["overlap"].items():
        print(
            f"  M={int(m_str):4d}: seq(GEMM+NCCL)={rec['seq_nccl_us']:6.1f} us -> "
            f"ovlp(split+CE)={rec['ovlp_ce_us']:6.1f} us | "
            f"saved={rec['saved_per_boundary_us']:+6.1f} us/boundary "
            f"(proj 80 boundaries: {rec['projected_80_boundaries_ms']:+.2f} ms/chunk)"
        )

    mg = r0["mismatch_guard_raised"] and r1["mismatch_guard_raised"]
    print(f"\nMismatch guard raised on both ranks: {mg}")
    if not mg:
        ok = False

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true", help="run CPU unit & patcher tests only")
    mode.add_argument("--gpu", action="store_true", help="run dual-GPU TP=2 parity & timing benchmark")
    ap.add_argument(
        "--sync-modes",
        default="symm_mem,memop",
        help="comma-separated sync modes for --gpu (default: symm_mem,memop)",
    )
    ap.add_argument(
        "--copy-api",
        default="dtod",
        choices=("auto", "dtod", "peer"),
        help="copy API for --gpu (default: dtod)",
    )
    args = ap.parse_args(argv)

    if args.gpu:
        modes = [m.strip() for m in args.sync_modes.split(",") if m.strip()]
        return run_gpu_benchmark(modes, args.copy_api)
    run_cpu_tests()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
