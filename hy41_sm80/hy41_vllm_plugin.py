# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
#
# Portions adapted from circuitbreaker77/vllm-fitq-a100
# (https://github.com/circuitbreaker77/vllm-fitq-a100, Apache-2.0,
# Copyright 2026 circuitbreaker77).
"""Hy4.1-Flash + DFly 2.1 SM80 (2x A100 80GB) vLLM plugin wired to FITQ 2.0.

Bridges four subsystems cleanly for ``wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw``:
  1. **SM80 Sparse MLA & FP8 Indexer** (``hy41_sm80/sparse_mla.py`` + ``_hy41_sm80_C``):
     - ``SinkAttentionBackend`` / ``SinkAttention`` calling ``_hy41_sm80_C.sparse_attention``
       for both the 12 sparse DSA layers (32 heads) and 30 SWA-512 layers (64 heads).
     - ``AmpereIndexPool`` calling ``_hy41_sm80_C.fp8_rotated`` + vLLM's Ampere
       ``candidate_mqa_logits`` & ``decode_topk`` + null-page-0 guarded ``store_keys``.
     - Disables Hopper-only ``vllm_ops.ihc_boundary_supported`` so vLLM falls back to
       its Triton iHC kernels.
  2. **FITQ 2.0 Weight Dispatch** (``serve/dsv41_fitq2_moe.py`` + ``serve/fitq2_loader.py``):
     - MoE layers (layers 1..41): ``Fitq2TP2MoEMethod`` at ``d_latent=1536``, ``top-16``,
       ``512`` routed experts, ``TP=1`` under ``PP=2``.
     - ``kv_b_proj`` & ``.engram_layer.`` projections: load-time BF16 unpack
       (``UnquantizedLinearMethod``) so absorbed MLA and stacked Engram ops work natively.
     - ``embed_tokens`` (``int8row``): load-time BF16 unpack.
     - ``lm_head`` (``plain8``): ``Fitq2LinearMethod`` (or load-time BF16 unpack).
  3. **Host-Streaming Engram Offload** (``hy41_sm80/hy41_engram_offload.py``):
     - Replaces GPU-resident ``FlashEmbedding._load_shard`` so the 4x 29.5 GiB
       (118.02 GiB total) Engram tables are NEVER allocated in full on GPU.
     - Bounded 6 GiB total host RAM LRU slab (4.5 GiB Stage 0 / 1.5 GiB Stage 1
       under ``VLLM_PP_LAYER_PARTITION=25,17``), zero-mmap ``os.pread``, and
       ``#70039``-style async background prefetch overlapping decoder layers.
  4. **PP=2 (25,17) + DFly 2.1 Drafter** (``hy41_sm80/hy4dfly.py``):
     - Stage 0 owns layers ``0..24`` (Engram layers ``1, 11, 21``).
     - Stage 1 owns layers ``25..41`` (Engram layer ``31`` + all 5 DFly 2.1 target
       cache layers ``25, 29, 33, 37, 41``).
"""
from __future__ import annotations

import functools
import hashlib
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure serve/ (fitq2_loader.py, dsv41_fitq2_moe.py) is importable.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SERVE_DIR = _REPO_ROOT / "serve"
if _SERVE_DIR.is_dir() and str(_SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVE_DIR))

try:
    import torch
except ImportError:  # pragma: no cover - CPU unit-test environments without torch
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU unit-test environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

try:
    from dsv41_fitq2_moe import (  # type: ignore[import-not-found]
        Fitq2Config as _Fitq2ConfigBase,
        maybe_fitq2_linear_method,
        maybe_fitq2_moe_method,
    )
except ImportError:  # pragma: no cover - CPU without vllm/torch
    class _Fitq2ConfigBase:  # type: ignore[no-redef]
        def __init__(self, version: str = "2.0", tile_order: str = "input_major", manifest: str = "fitq_manifest.json") -> None:
            self.version = version
            self.tile_order = tile_order
            self.manifest = manifest

        def get_quant_method(self, layer: Any, prefix: str) -> Any:
            return None

    maybe_fitq2_linear_method = None  # type: ignore[assignment]
    maybe_fitq2_moe_method = None  # type: ignore[assignment]

from .hy41_engram_offload import Hy41EngramOffloadManager, PrefetchHandle
from .hy4dfly import (
    DFLY_TARGET_LAYERS,
    Fitq2Hy4DFlyConfig,
    validate_dfly_pp_stage_ownership,
)
from .sparse_mla import (
    AT_ONCE,
    AmpereMLASparseBackend,
    AmpereMLASparseImpl,
    attend_rows,
    load_hy41_sm80_ops,
    no_dense_workspace,
    workspace,
)

# ---------------------------------------------------------------------------
# Hy4.1-Flash architecture & PP=2 (25,17) constants
# ---------------------------------------------------------------------------

HY41_NUM_LAYERS: int = 42
HY41_ENGRAM_LAYERS: tuple[int, ...] = (1, 11, 21, 31)
HY41_DSA_LAYERS: tuple[int, ...] = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)
HY41_DFLY_TARGET_LAYERS: tuple[int, ...] = DFLY_TARGET_LAYERS  # (25, 29, 33, 37, 41)
HY41_DEFAULT_PP_PARTITION: tuple[int, ...] = (25, 17)
HY41_DEFAULT_ENGRAM_CACHE_MIB: float = 6144.0  # 6.0 GiB total (4.5 GiB S0 + 1.5 GiB S1)
HY41_DEFAULT_ENGRAM_PREFETCH_WORKERS: int = 3  # Stage 0 owns 3 Engram tables (1, 11, 21)
HY41_DEFAULT_MAX_STAGED_TOKENS: int = 2048
HY41_ENGRAM_HASH_COLS: int = 16
HY41_ENGRAM_DIM: int = 96


def is_engram_preload_enabled() -> bool:
    """Return True iff pre-forward FULL-CUDA-graph Engram preloading is enabled."""
    raw = os.environ.get("HY41_ENGRAM_PRELOAD", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def is_engram_verify_enabled() -> bool:
    """Return True iff eager-mode staged-vs-direct Engram verification is enabled."""
    raw = os.environ.get("HY41_ENGRAM_VERIFY", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def is_indexer_fused_enabled() -> bool:
    """Return True iff the fused SM80 Triton IndexPool kernels (``indexpool_sm80.py``) are enabled."""
    raw = os.environ.get("HY41_INDEXER_FUSED", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")

# Latent MoE geometry (layers 1..41, TP=1 under PP=2)
HY41_MOE_D_LATENT: int = 1536
HY41_MOE_INTERMEDIATE_SIZE: int = 1536
HY41_MOE_NUM_EXPERTS: int = 512
HY41_MOE_TOP_K: int = 16
HY41_MOE_SWIGLU_LIMIT: float = 10.0

# Indexer constants (matching hy4flash.py / indexpool_cache.py)
INDEX_DIM: int = 128
INDEX_POOL_PAGE_SIZE: int = 64
INDEX_FLOOR: float = 1e-4
INDEX_FEW: int = 16

_ENGRAM_TABLE_RE = re.compile(
    r"^(?:language_model\.)?(?:model\.)?layers\.(\d+)\.engram_layer\."
    r"multi_head_embedding\.embedding\.weight$"
)
_MOE_EXPERT_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.experts(?:\.|$)"
)


# ---------------------------------------------------------------------------
# PP=2 (25,17) layer, Engram, cache budget & DFly ownership helpers
# ---------------------------------------------------------------------------

def parse_pp_layer_partition(
    spec: str | Sequence[int] | None,
    *,
    total_layers: int = HY41_NUM_LAYERS,
) -> tuple[int, ...]:
    """Parse ``VLLM_PP_LAYER_PARTITION`` (e.g. ``'25,17'``) and validate sum."""
    if spec is None:
        return HY41_DEFAULT_PP_PARTITION
    if isinstance(spec, str):
        raw = [tok.strip() for tok in spec.split(",") if tok.strip()]
        if not raw:
            raise ValueError(f"Empty PP layer partition string: {spec!r}")
        try:
            part = tuple(int(tok) for tok in raw)
        except ValueError as exc:
            raise ValueError(f"Non-integer PP layer partition: {spec!r}") from exc
    else:
        part = tuple(int(x) for x in spec)

    if not part or any(x <= 0 for x in part):
        raise ValueError(f"PP layer partition counts must be positive, got {part!r}")
    if sum(part) != int(total_layers):
        raise ValueError(
            f"PP layer partition {part} sums to {sum(part)}, expected {total_layers}"
        )
    return part


def stage_layer_range(
    partition: Sequence[int],
    pp_rank: int,
) -> tuple[int, int]:
    """Return half-open decoder layer range ``[start, end)`` owned by ``pp_rank``."""
    part = tuple(int(x) for x in partition)
    rank = int(pp_rank)
    if not (0 <= rank < len(part)):
        raise ValueError(f"pp_rank={rank} out of range for {len(part)} PP stages")
    start = sum(part[:rank])
    return start, start + part[rank]


def stage_engram_layers(
    partition: Sequence[int],
    pp_rank: int,
    *,
    engram_layers: Sequence[int] = HY41_ENGRAM_LAYERS,
) -> tuple[int, ...]:
    """Return 0-indexed Hy4.1 Engram layers owned by ``pp_rank``.

    Under ``PP=2 (25,17)``:
      - Stage 0 (layers ``0..24``)  -> ``(1, 11, 21)``
      - Stage 1 (layers ``25..41``) -> ``(31,)``
    """
    start, end = stage_layer_range(partition, pp_rank)
    return tuple(int(lid) for lid in engram_layers if start <= int(lid) < end)


def engram_tp_head_range(
    tp_rank: int,
    tp_size: int,
    *,
    total_heads: int = HY41_ENGRAM_HASH_COLS,
) -> tuple[int, int]:
    """Return half-open Engram hash-head slice ``(head_start, head_end)`` for ``tp_rank``.

    Under ``TP=1``: rank 0 -> ``(0, 16)``.
    Under ``TP=2``: rank 0 -> ``(0, 8)``, rank 1 -> ``(8, 16)``.
    """
    size = int(tp_size)
    rank = int(tp_rank)
    total = int(total_heads)
    if size < 1:
        raise ValueError(f"tp_size must be >= 1, got {size}")
    if not (0 <= rank < size):
        raise ValueError(f"tp_rank={rank} out of range for tp_size={size}")
    if total % size != 0:
        raise ValueError(f"total_heads={total} is not divisible by tp_size={size}")
    per_rank = total // size
    return rank * per_rank, (rank + 1) * per_rank


def stage_cache_budget_mib(
    total_cache_mib: float,
    partition: Sequence[int],
    pp_rank: int,
    *,
    tp_size: int = 1,
    engram_layers: Sequence[int] = HY41_ENGRAM_LAYERS,
) -> float:
    """Proportional Engram LRU cache budget (MiB) for ``(pp_rank, tp_size)``.

    Under ``PP=2 (25,17), TP=1`` with ``total_cache_mib=6144.0``:
      - Stage 0 (3 tables) -> ``4608.0 MiB`` (4.5 GiB, 1.5 GiB/table)
      - Stage 1 (1 table)  -> ``1536.0 MiB`` (1.5 GiB, 1.5 GiB/table)

    Under ``PP=1 (42,), TP=2`` with ``total_cache_mib=6144.0``:
      - Each TP rank (4 tables, half the hash heads) -> ``3072.0 MiB`` (3.0 GiB/rank)
    """
    if total_cache_mib < 0:
        raise ValueError(f"total_cache_mib must be >= 0, got {total_cache_mib}")
    if int(tp_size) < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    total_tables = len(engram_layers)
    if total_tables == 0:
        return 0.0
    local_tables = len(stage_engram_layers(partition, pp_rank, engram_layers=engram_layers))
    return float(total_cache_mib) * (local_tables / total_tables) / int(tp_size)


def stage_dfly_target_layers(
    partition: Sequence[int],
    pp_rank: int,
    *,
    target_layers: Sequence[int] = HY41_DFLY_TARGET_LAYERS,
) -> tuple[int, ...]:
    """Return DFly 2.1 target cache layers owned by ``pp_rank``."""
    start, end = stage_layer_range(partition, pp_rank)
    return tuple(int(lid) for lid in target_layers if start <= int(lid) < end)


# ---------------------------------------------------------------------------
# FITQ 2.0 weight-role dispatch & BF16 unpack classification
# ---------------------------------------------------------------------------

def is_engram_table_weight(name: str, rec: dict[str, Any] | None = None) -> bool:
    """Return True iff ``name`` / ``rec`` is one of the 4 giant Engram embedding tables."""
    if _ENGRAM_TABLE_RE.match(name) is not None:
        return True
    if ".engram_layer.multi_head_embedding.embedding.weight" in name:
        return True
    if rec is not None and rec.get("role") == "table":
        return True
    return False


def classify_hy41_weight_role(
    tensor_name: str,
    rec: dict[str, Any] | None = None,
) -> str:
    """Classify a Hy4.1-Flash FITQ 2.0 tensor into its exact runtime loading role.

    Returns one of:
      - ``"engram_table_offload"``: 29.5 GiB Engram table -> host-streaming offload (0 GPU bytes)
      - ``"unpack_bf16_kv_b_proj"``: ``kv_b_proj`` -> load-time BF16 unpack (absorbed MLA)
      - ``"unpack_bf16_engram_proj"``: small ``.engram_layer.`` projections -> load-time BF16 unpack
      - ``"unpack_bf16_embed_int8row"``: ``embed_tokens`` (``int8row``/``packedrow``) -> load-time BF16 unpack
      - ``"fitq2_lm_head_plain8"``: ``lm_head`` (``plain8``/``packed``) -> FITQ 2.0 head path
      - ``"fitq2_moe_expert"``: routed MoE experts (``fq*``) -> ``Fitq2TP2MoEMethod``
      - ``"fitq2_linear"``: other ``packed`` / ``plain8`` linear projections -> ``Fitq2LinearMethod``
      - ``"exact_passthrough"``: ``exact`` BF16/FP32 tensors (norms, routers, indexer, DFly 2.1, vision)
    """
    kind = rec.get("kind") if isinstance(rec, dict) else None
    role = rec.get("role") if isinstance(rec, dict) else None
    clean = tensor_name.strip(".")

    # 1. Giant Engram tables MUST be offloaded (check before generic `.engram_layer.`).
    if is_engram_table_weight(clean, rec):
        return "engram_table_offload"

    # 2. kv_b_proj must unpack to BF16 for vLLM absorbed MLA weight splitting.
    if clean.endswith(".self_attn.kv_b_proj.weight") or clean.endswith(".self_attn.kv_b_proj"):
        return "unpack_bf16_kv_b_proj"

    # 3. Small .engram_layer. projections must unpack to BF16 for stacked Engram ops.
    if ".engram_layer." in clean:
        if kind in ("packed", "plain8", None) and not clean.endswith((".bias", "_norm.weight")):
            return "unpack_bf16_engram_proj"
        if kind == "exact":
            return "exact_passthrough"

    # 4. embed_tokens (int8row / packedrow) unpacks to BF16 at load time.
    if (
        role == "embedding"
        or clean.endswith("embed_tokens.weight")
        or clean.endswith("embed_tokens")
    ):
        if kind in ("int8row", "packedrow", None):
            return "unpack_bf16_embed_int8row"
        return "exact_passthrough"

    # 5. lm_head (plain8 / packed).
    if role == "head" or clean in ("lm_head", "lm_head.weight") or clean.endswith(".lm_head.weight"):
        if kind in ("plain8", "packed", None):
            return "fitq2_lm_head_plain8"
        return "exact_passthrough"

    # 6. Routed MoE experts (fq* codes, d_latent=1536, 512 experts, top-16).
    if role == "expert" or _MOE_EXPERT_RE.search(clean) is not None:
        return "fitq2_moe_expert"

    # 7. Other quantized linear layers.
    if kind in ("packed", "plain8"):
        return "fitq2_linear"

    return "exact_passthrough"


def should_unpack_hy41_to_bf16(
    tensor_name: str,
    rec: dict[str, Any] | None = None,
) -> bool:
    """Return True iff ``tensor_name`` should unpack to BF16 at load time."""
    return classify_hy41_weight_role(tensor_name, rec) in (
        "unpack_bf16_kv_b_proj",
        "unpack_bf16_engram_proj",
        "unpack_bf16_embed_int8row",
    )


# ---------------------------------------------------------------------------
# Fitq2Hy4FlashConfig: QuantizationConfig specialization for Hy4.1-Flash
# ---------------------------------------------------------------------------

class Fitq2Hy4FlashConfig(_Fitq2ConfigBase):  # type: ignore[misc]
    """FITQ 2.0 ``QuantizationConfig`` tailored for Hy4.1-Flash on SM80.

    - Unpacks ``kv_b_proj`` and ``.engram_layer.`` projections to BF16
      (``UnquantizedLinearMethod``) so vLLM's absorbed MLA and stacked Engram
      projections work without modification.
    - Routes ``RoutedExperts`` (layers 1..41, ``d_latent=1536``, ``512`` experts,
      ``top-16``, ``TP=1`` under ``PP=2``) to ``Fitq2TP2MoEMethod``.
    - Routes ``lm_head`` (``plain8``) and other ``packed``/``plain8`` linears
      to ``Fitq2LinearMethod`` (or ``UnquantizedLinearMethod`` if unpacked).
    """

    def may_unpack(self, name: str, rec: dict[str, Any] | None = None) -> bool:
        return should_unpack_hy41_to_bf16(name, rec)

    def get_quant_method(self, layer: Any, prefix: str) -> Any:
        role = classify_hy41_weight_role(prefix)
        if role in ("unpack_bf16_kv_b_proj", "unpack_bf16_engram_proj") or prefix.startswith(
            ("visual.", "vit.")
        ):
            try:
                from vllm.model_executor.layers.linear import UnquantizedLinearMethod

                return UnquantizedLinearMethod()
            except ImportError:
                return "unquantized_linear"
        return super().get_quant_method(layer, prefix)


# ---------------------------------------------------------------------------
# Attention: SinkAttentionBackend / SinkAttention (DSA 32H + SWA-512 64H)
# ---------------------------------------------------------------------------

def attend(q: Any, rows: Any, index: Any, scale: float, sinks: Any, values: int) -> Any:
    """Sparse/windowed MLA attention with per-head FP32 learnable sink."""
    return attend_rows(q, rows, index, scale, sinks=sinks.float(), values=values)


class SinkAttentionBackend(AmpereMLASparseBackend):
    """SM80 BF16-KV sparse & sliding-window sink attention backend for Hy4.1-Flash."""

    @staticmethod
    def get_name() -> str:
        return "HY41_SM80_MLA_SPARSE_SINK"

    @staticmethod
    def get_impl_cls():
        return SinkAttention

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False


class SinkAttention(AmpereMLASparseImpl):
    """SM80 absorbed MLA attention with rotary dims, learnable sinks, and SWA-512."""

    def __init__(self, *args, sliding_window=None, sinks=None, **kwargs):
        from vllm.v1.attention.backends.mla.flashattn_mla_sparse import FlashAttnMLASparseImpl

        # The sliding window is encoded in topk_indices; vLLM frees pages behind it.
        FlashAttnMLASparseImpl.__init__(self, *args, sliding_window=None, **kwargs)
        if sinks is None or sinks.dtype != torch.float32 or sinks.shape != (self.num_heads,):
            raise ValueError("Hy4.1-Flash on SM80: one FP32 sink per head expected")
        self.sinks = sinks
        self.windowed = sliding_window is not None

    def reserve_workspace(self):
        from vllm.v1.attention.backends.mla.flashattn_mla_sparse import FlashAttnMLASparseImpl
        from .sparse_mla import _get_split_workspace

        FlashAttnMLASparseImpl.reserve_workspace(self)
        width = self.topk_indices_buffer.shape[1]
        dim = self.kv_lora_rank + self.qk_rope_head_dim
        torch.empty(
            workspace(AT_ONCE, width, self.num_heads, dim, self.kv_lora_rank),
            dtype=torch.uint8,
            device=self.topk_indices_buffer.device,
        )
        _get_split_workspace(
            self.topk_indices_buffer.device, self.num_heads, self.kv_lora_rank
        )

    def _forward_mqa_kernel(
        self, q, kv_cache, topk_indices, valid_counts, *, layer, block_size, is_decode
    ):
        from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

        q = torch.cat(q, -1) if isinstance(q, tuple) else q
        rows, _ = flat_kv_row_view(kv_cache, block_size)
        if not self.windowed:  # DSA entries are left-packed; SWA entries are right-packed
            topk_indices = topk_indices[:, : self.longest]
        return attend(q, rows, topk_indices, self.scale, self.sinks, self.kv_lora_rank), None


# ---------------------------------------------------------------------------
# Indexer helpers (software E4M3 + AmpereIndexPool)
# ---------------------------------------------------------------------------

def logits_budget() -> int:
    """Maximum transient logits buffer budget in bytes."""
    try:
        import vllm.envs as envs

        mb = int(getattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 256))
    except Exception:
        mb = int(os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "256"))
    return mb * 1024 * 1024


def e4m3_values(device: Any = None) -> Any:
    """Lookup table of exact float32 values for all 256 E4M3 FP8 byte codes."""
    if torch is not None:
        code = torch.arange(256, device=device)
        exp = (code >> 3) & 15
        frac = (code & 7).float()
        value = torch.where(exp == 0, frac * 2.0**-9, (1.0 + frac / 8.0) * torch.exp2(exp.float() - 7.0))
        return torch.where(code >= 128, -value, value)
    # Pure-NumPy CPU fallback
    code = np.arange(256, dtype=np.int32)
    exp = (code >> 3) & 15
    frac = (code & 7).astype(np.float32)
    value = np.where(exp == 0, frac * (2.0**-9), (1.0 + frac / 8.0) * np.exp2(exp.astype(np.float32) - 7.0))
    return np.where(code >= 128, -value, value).astype(np.float32)


if triton is not None and tl is not None:

    @triton.jit
    def _prompt_scores_kernel(
        q,
        w,
        k,
        ks,
        out,
        tokens,
        keys,
        heads,
        stride,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        d = tl.arange(0, 128)
        kt = tl.load(
            k + n[None, :].to(tl.int64) * 128 + d[:, None],
            mask=(n < keys)[None, :],
            other=0.0,
        )
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for h in range(heads):
            qh = tl.load(
                q + (m[:, None].to(tl.int64) * heads + h) * 128 + d[None, :],
                mask=(m < tokens)[:, None],
                other=0.0,
            )
            dot = tl.dot(qh, kt, out_dtype=tl.float32)
            acc += tl.maximum(dot, 0.0) * tl.load(w + m * heads + h, mask=m < tokens, other=0.0)[:, None]
        acc *= tl.load(ks + n, mask=n < keys, other=0.0)[None, :]
        tl.store(
            out + m[:, None].to(tl.int64) * stride + n[None, :],
            acc,
            mask=(m < tokens)[:, None] & (n < keys)[None, :],
        )

else:  # pragma: no cover
    _prompt_scores_kernel = None


def prompt_scores(values: Any, weights: Any, k: Any, k_scale: Any) -> Any:
    """Compute ``scale[key] * sum_h weight[t, h] * relu(q[t, h] . k[key])`` in FP32."""
    if torch is None or triton is None or _prompt_scores_kernel is None:
        raise RuntimeError("PyTorch + Triton required for prompt_scores()")
    tokens, heads, _ = values.shape
    keys = k.shape[0]
    out = torch.empty(tokens, keys, device=k.device)
    _prompt_scores_kernel[(triton.cdiv(tokens, 64), triton.cdiv(keys, 128))](
        values.half().contiguous(),
        weights.float().contiguous(),
        k.half().contiguous(),
        k_scale.float().reshape(-1).contiguous(),
        out,
        tokens,
        keys,
        heads,
        out.stride(0),
        BM=64,
        BN=128,
    )
    return out


def frequencies(positions: Any, rope: dict[str, Any]) -> Any:
    """Compute ``[tokens, 32]`` rotary angles for the 128-dim compressed indexer."""
    if rope.get("rope_type", "default") != "default":
        raise NotImplementedError("Hy4.1-Flash indexer: default rotary positions only")
    j = torch.arange(32, device=positions.device)
    inverse = float(rope.get("rope_theta", 10000.0)) ** (-2 * j.float() / 64)
    if positions.ndim == 1:
        return positions.float()[:, None] * inverse
    first, second, third = rope["mrope_section"]
    if rope.get("mrope_interleaved", True):
        axis = torch.where(
            (j % 3 == 1) & (j < 3 * second),
            1,
            torch.where((j % 3 == 2) & (j < 3 * third), 2, 0),
        )
    else:
        axis = (j >= first).int() + (j >= first + second).int()
    return positions.float()[axis.long()].T * inverse


def rotary(x: Any, angle: Any) -> Any:
    """Rotate pairs ``(64, 65), (66, 67), ...`` of ``x [rows, 128]`` BF16."""
    cos, sin = angle.cos(), angle.sin()
    even, odd = x[:, 64::2].float(), x[:, 65::2].float()
    return torch.cat(
        (x[:, :64], (even * cos - odd * sin).to(x.dtype), (odd * cos + even * sin).to(x.dtype)),
        1,
    )


def pooled(projection: Any, bias: Any, gain: Any, eps: float) -> Any:
    """Gated intra-group key pooling: ``[groups, ratio, 256] -> [groups, 128]`` BF16."""
    value, gate = projection.split(INDEX_DIM, -1)
    key = (value * torch.softmax(gate + bias, 1)).sum(1)
    return (key * torch.rsqrt(key.square().mean(-1, keepdim=True) + eps) * gain).bfloat16()


def store_keys(cache: Any, code: Any, scale: Any, page: Any, row: Any, live: Any) -> None:
    """Write FP8 codes + FP32 scales into ``IndexPoolCache`` with null-page-0 guard.

    Unused slots or ``page == 0`` (which can alias other layers' memory) are
    masked out so they write back existing contents unchanged.
    """
    flat = cache.as_strided(
        (cache.shape[0], INDEX_POOL_PAGE_SIZE * (INDEX_DIM + 4)),
        (cache.stride(0), 1),
    )
    at = torch.arange(INDEX_DIM, device=cache.device)
    live = live & (page != 0)
    page_idx = torch.where(live, page, 0)[:, None]
    row_idx = torch.where(live, row, 0)[:, None]
    for column, new in (
        (row_idx * INDEX_DIM + at, code),
        (
            INDEX_POOL_PAGE_SIZE * INDEX_DIM + row_idx * 4 + at[:4],
            scale.contiguous().view(torch.uint8).view(-1, 4),
        ),
    ):
        flat[page_idx, column] = torch.where(live[:, None], new, flat[page_idx, column])


def read_keys(cache: Any, pages: Any, count: int) -> tuple[Any, Any]:
    """Read the first ``count`` FP8 key codes and FP32 scales from ``pages``."""
    flat = cache.as_strided(
        (cache.shape[0], INDEX_POOL_PAGE_SIZE * (INDEX_DIM + 4)),
        (cache.stride(0), 1),
    ).index_select(0, pages)
    codes = flat[:, : INDEX_POOL_PAGE_SIZE * INDEX_DIM].reshape(-1, INDEX_DIM)[:count]
    scales = flat[:, INDEX_POOL_PAGE_SIZE * INDEX_DIM :].contiguous().view(torch.float32).view(-1)[:count]
    return codes, scales


def runs(starts: Sequence[int] | None, tokens: int) -> list[tuple[int, int, int | None]]:
    """Partition a batch into ``(first, last, req_idx_or_None)`` scoring spans.

    Long prompt requests (``> INDEX_FEW`` tokens) get their own gathered-key span;
    short/decode requests are coalesced into ``request=None`` in-place spans.
    """
    if starts is None:
        return [(0, int(tokens), None)]
    found: list[tuple[int, int, int | None]] = []
    at = 0
    for request in range(len(starts) - 1):
        first, last = int(starts[request]), int(starts[request + 1])
        if last - first > INDEX_FEW:
            if at < first:
                found.append((at, first, None))
            found.append((first, last, request))
            at = last
    if at < tokens:
        found.append((at, int(tokens), None))
    return found


class PickGroups:
    """Top-k group selector for prompt spans (torch.topk)."""

    def forward(self, scores, upper, _, out, count, width):
        beyond = torch.arange(width, device=scores.device)[None] >= upper[:, None]
        value, index = torch.topk(scores.masked_fill(beyond, float("-inf")), count, dim=-1, sorted=False)
        out.copy_(torch.where(value == float("-inf"), -1, index))


class PickGroupsWriting(PickGroups):
    """Top-k group selector for decode spans using vLLM's Ampere ``decode_topk``."""

    def forward(self, scores, upper, _, out, count, width):
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import decode_topk

        wanted = -(-count // 4) * 4
        best = out.new_full((out.shape[0], wanted), -1)
        decode_topk(scores, upper, best)
        if wanted > count:
            value = scores.gather(1, best.clamp(min=0).long()).masked_fill(best < 0, float("-inf"))
            best = best.gather(1, torch.topk(value, count, dim=-1, sorted=False).indices)
        out.copy_(best)


class PickGroupsFused(PickGroupsWriting):
    """``PickGroupsWriting`` with every eager op after ``decode_topk`` fused into one Triton launch."""

    def forward(self, scores, upper, _, out, count, width):
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import decode_topk

        from .indexpool_sm80 import trim_groups_sm80

        wanted = -(-count // 4) * 4
        if wanted == count:  # nothing to trim
            return super().forward(scores, upper, _, out, count, width)
        best = out.new_full((out.shape[0], wanted), -1)
        decode_topk(scores, upper, best)
        trim_groups_sm80(scores, best, out)


def _make_ampere_index_pool_cls():
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context
    from vllm.models.hy_v4_flash.nvidia import compressed_indexer
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import select_expand_groups
    from vllm.models.hy_v4_flash.nvidia.indexpool_prepare import prepare_groups, write_tails

    class AmpereIndexPool(compressed_indexer.FlashCompressedIndexer):
        def __init__(self, *args, **kwargs):
            stock = compressed_indexer.has_deep_gemm
            compressed_indexer.has_deep_gemm = lambda: True
            try:
                super().__init__(*args, **kwargs)
            finally:
                compressed_indexer.has_deep_gemm = stock
            if self.num_heads != 16:
                raise NotImplementedError("Hy4.1-Flash on SM80: 16 scoring heads expected")
            self.picks = (PickGroups(), PickGroupsWriting())
            self.fused_pick = PickGroupsFused()  # replaces picks[1] under HY41_INDEXER_FUSED

        def forward(self, hidden_states, q_c, positions, rope=None):
            out = self.topk_indices_buffer[: hidden_states.shape[0]]
            metadata = get_forward_context().attn_metadata
            if not isinstance(metadata, dict):
                torch.empty(logits_budget() * 3 // 2, dtype=torch.uint8, device=out.device)
                return out.fill_(-1)
            km = metadata[self.k_cache.prefix]
            tm = metadata[self.tail_cache.prefix]
            tokens = km.num_actual_tokens
            if tokens == 0 or km.seq_lens.numel() == 0:
                return out.fill_(-1)
            if tokens < out.shape[0]:
                out[tokens:].fill_(-1)

            ops = load_hy41_sm80_ops()
            cache, tail = self.k_cache.kv_cache, self.tail_cache.kv_cache
            keys = self.token_key_norm(self.token_key_projection(hidden_states)[0]).bfloat16()
            raw, group_positions, owner, group, live, _, logical, upper, lengths, tables, alive = (
                prepare_groups(
                    keys,
                    positions,
                    tail,
                    tm.block_table,
                    km.block_table,
                    km.query_start_loc,
                    km.seq_lens,
                    tokens,
                    self.ratio,
                )
            )
            fused_idx = is_indexer_fused_enabled()
            if fused_idx:
                from .indexpool_sm80 import pool_quantize_write_sm80, quantize_query_sm80

            if raw.shape[0]:
                if fused_idx:
                    pool_quantize_write_sm80(
                        self.key_projection(raw).contiguous(),
                        self.intra_group_ape,
                        self.key_norm.weight,
                        self.eps,
                        group_positions,
                        self.rope_parameters,
                        cache,
                        km.block_table,
                        owner,
                        group,
                        live,
                        mx_scales=False,
                    )
                else:
                    key = pooled(self.key_projection(raw), self.intra_group_ape, self.key_norm.weight, self.eps)
                    code, scale = ops.fp8_rotated(
                        rotary(key, frequencies(group_positions, self.rope_parameters)).contiguous(),
                        INDEX_FLOOR,
                    )
                    column = (group // INDEX_POOL_PAGE_SIZE).clamp(0, km.block_table.shape[1] - 1)
                    page = km.block_table[owner.long(), column].long()
                    store_keys(cache, code, scale, page, group % INDEX_POOL_PAGE_SIZE, live)
            write_tails(keys, positions, tail, tm.block_table, km.query_start_loc, km.seq_lens)

            if fused_idx:
                q_in = self.query_projection(q_c)[0][:tokens].reshape(tokens, self.num_heads, INDEX_DIM)
                hw_in = self.head_weight_projection(hidden_states)[0][:tokens]
                code, weight = quantize_query_sm80(
                    q_in.contiguous(),
                    hw_in.contiguous(),
                    positions[..., :tokens],
                    self.rope_parameters,
                    padded_heads=self.num_heads,
                )
            else:
                query = self.query_projection(q_c)[0][:tokens].reshape(-1, INDEX_DIM)
                angle = frequencies(positions[..., :tokens], self.rope_parameters).repeat_interleave(
                    self.num_heads, 0
                )
                code, scale = ops.fp8_rotated(rotary(query, angle).contiguous(), INDEX_FLOOR)
                code = code.view(tokens, self.num_heads, INDEX_DIM)
                weight = (
                    self.head_weight_projection(hidden_states)[0][:tokens].float()
                    * (self.num_heads**-0.5 * INDEX_DIM**-0.5)
                    * scale.view(tokens, -1)
                )

            capturing = bool(torch.cuda.is_current_stream_capturing())
            recorded = (
                get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
                or capturing
            )
            longest = self.max_model_len if recorded else km.max_seq_len
            for first, last, request in runs(
                None if recorded else getattr(km, "starts_cpu", None),
                tokens,
            ):
                span = slice(first, last)
                if request is None:
                    self._in_place(
                        cache,
                        code[span],
                        weight[span],
                        lengths[span],
                        tables[span],
                        upper[span],
                        logical[span],
                        alive[span],
                        longest,
                        out[span],
                    )
                else:
                    count = int(km.lens_cpu[request]) // self.ratio
                    self._gathered(
                        cache,
                        km.block_table[request],
                        count,
                        code[span],
                        weight[span],
                        upper[span],
                        logical[span],
                        alive[span],
                        out[span],
                    )
            return out

        def _in_place(self, cache, code, weight, lengths, tables, upper, logical, alive, longest, out):
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mqa_logits import (
                candidate_mqa_logits,
            )

            pages = max(1, -(-longest // (self.ratio * INDEX_POOL_PAGE_SIZE)))
            every_buf = getattr(self, "_hy41_every_buf", None)
            if every_buf is None or every_buf.device != out.device or every_buf.shape[0] < code.shape[0] or every_buf.shape[1] < pages:
                every_buf = (
                    torch.arange(pages, dtype=torch.int32, device=out.device)
                    .expand(max(code.shape[0], 64), -1)
                    .contiguous()
                )
                self._hy41_every_buf = every_buf
            every = every_buf[: code.shape[0], :pages]
            pick = self.fused_pick if is_indexer_fused_enabled() else self.picks[1]
            step = max(1, logits_budget() // (4 * pages * INDEX_POOL_PAGE_SIZE))
            for at in range(0, code.shape[0], step):
                s = slice(at, at + step)
                scores, _ = candidate_mqa_logits(
                    code[s],
                    None,
                    cache,
                    weight[s].contiguous(),
                    lengths[s],
                    tables[s],
                    1,
                    every[s],
                    INDEX_POOL_PAGE_SIZE,
                )
                select_expand_groups(
                    scores,
                    upper[s],
                    self.group_budget,
                    logical[s],
                    alive[s],
                    self.ratio,
                    out[s],
                    pick,
                )

        def _gathered(self, cache, table, count, code, weight, upper, logical, alive, out):
            if count == 0:
                scores = weight.new_full((code.shape[0], 1), float("-inf"))
                return select_expand_groups(
                    scores, upper, self.group_budget, logical, alive, self.ratio, out, self.picks[0]
                )
            table_of = e4m3_values(cache.device)
            k, k_scale = read_keys(cache, table[: -(-count // INDEX_POOL_PAGE_SIZE)].long(), count)
            k = table_of[k.int()]
            step = max(1, logits_budget() // 2 // (4 * count + 1280 * self.num_heads))
            for at in range(0, code.shape[0], step):
                s = slice(at, at + step)
                scores = prompt_scores(table_of[code[s].int()], weight[s], k, k_scale)
                select_expand_groups(
                    scores,
                    upper[s],
                    self.group_budget,
                    logical[s],
                    alive[s],
                    self.ratio,
                    out[s],
                    self.picks[0],
                )

    return AmpereIndexPool


# ---------------------------------------------------------------------------
# Host-streaming Engram offload bridge (replaces GPU-resident FlashEmbedding)
# ---------------------------------------------------------------------------

@dataclass
class OffloadBinding:
    """Per-layer binding recorded when a FlashEmbedding is intercepted at load time."""

    layer_idx: int
    num_embeddings: int
    dim: int
    gpu_table_bytes: int = 0


class Hy41OffloadFlashEmbeddingBridge:
    """Replaces GPU-resident ``FlashEmbedding._load_shard`` with ``Hy41EngramOffloadManager``.

    Guarantees:
      - Zero full-table GPU allocation: the embedding parameter is shrunk to a
        0-row placeholder (``0`` bytes GPU VRAM) instead of holding 29.5 GiB.
      - Opens ONLY the PP stage's local Engram tables (``(1, 11, 21)`` on Stage 0,
        ``(31,)`` on Stage 1 under ``VLLM_PP_LAYER_PARTITION=25,17``).
      - Bounded host RAM LRU slab (default 6 GiB total = 4.5 GiB S0 + 1.5 GiB S1).
      - PR ``#70039``-style async background prefetch overlapping NVMe reads
        behind the preceding 10 decoder layers.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        pp_partition: Sequence[int] | None = None,
        pp_size: int | None = None,
        pp_rank: int = 0,
        tp_size: int = 1,
        tp_rank: int = 0,
        total_cache_mib: float = HY41_DEFAULT_ENGRAM_CACHE_MIB,
        prefetch_workers: int = HY41_DEFAULT_ENGRAM_PREFETCH_WORKERS,
        max_staged_tokens: int = HY41_DEFAULT_MAX_STAGED_TOKENS,
        n_hash_cols: int = HY41_ENGRAM_HASH_COLS,
        pin_memory: bool = True,
        allow_partial: bool = False,
        verify_hashes: str = "open",
    ) -> None:
        self.model_dir = Path(model_dir)
        if pp_partition is None:
            if pp_size == 1:
                resolved_partition: tuple[int, ...] = (HY41_NUM_LAYERS,)
            else:
                resolved_partition = HY41_DEFAULT_PP_PARTITION
        else:
            resolved_partition = parse_pp_layer_partition(pp_partition)
        if pp_size is not None and len(resolved_partition) != int(pp_size):
            raise ValueError(
                f"pp_partition {resolved_partition} has {len(resolved_partition)} stages, "
                f"expected pp_size={pp_size}"
            )
        self.pp_partition = resolved_partition
        self.pp_size = len(self.pp_partition)
        self.pp_rank = int(pp_rank)
        self.tp_size = int(tp_size)
        self.tp_rank = int(tp_rank)
        self.max_rows = int(max_staged_tokens)
        self.n_hash_cols = int(n_hash_cols)
        self.pin_memory = bool(pin_memory)
        self.prefetch_workers = int(prefetch_workers)
        self.head_start, self.head_end = engram_tp_head_range(
            self.tp_rank, self.tp_size, total_heads=n_hash_cols
        )
        self.local_heads = self.head_end - self.head_start
        self.local_layers = stage_engram_layers(self.pp_partition, self.pp_rank)
        self.local_cache_mib = stage_cache_budget_mib(
            total_cache_mib, self.pp_partition, self.pp_rank, tp_size=self.tp_size
        )
        self.manager = Hy41EngramOffloadManager(
            self.model_dir,
            total_cache_mib=self.local_cache_mib,
            local_layers=self.local_layers,
            prefetch_workers=prefetch_workers,
            max_staged_tokens=max_staged_tokens,
            n_hash_cols=n_hash_cols,
            pin_memory=pin_memory,
            allow_partial=allow_partial,
            verify_hashes=verify_hashes,
        )
        self.bindings: dict[int, OffloadBinding] = {}
        self.head_ranges: dict[int, tuple[int, int]] = {}
        self.gpu_rows: dict[int, Any] = {}
        self._hash_cpu: Any = None
        self._hash_event: Any = None
        self._staged_n_actual: int = 0
        self._staged_n_padded: int = 0
        self._staged_ready: bool = False
        self._verify_enabled: bool = is_engram_verify_enabled()
        self._verify_steps_checked: int = 0
        self._verify_mismatches: int = 0
        self._step_handles: dict[int, PrefetchHandle] = {}

    def _ensure_hash_staging(self, num_engram_layers: int = len(HY41_ENGRAM_LAYERS)) -> None:
        """Allocate fixed pinned CPU hash staging buffer and reusable CUDA event once."""
        need = int(num_engram_layers) * self.max_rows * self.n_hash_cols
        if (
            self._hash_cpu is not None
            and int(self._hash_cpu.size if isinstance(self._hash_cpu, np.ndarray) else self._hash_cpu.numel()) >= need
        ):
            return
        if torch is not None:
            want_pin = bool(self.pin_memory and torch.cuda.is_available())
            self._hash_cpu = torch.empty(
                (need,),
                dtype=torch.int32,
                device="cpu",
                pin_memory=want_pin,
            )
            if torch.cuda.is_available() and self._hash_event is None:
                self._hash_event = torch.cuda.Event()
        else:
            self._hash_cpu = np.empty((need,), dtype=np.int32)

    def bind_flash_embedding(
        self,
        embedding_module: Any,
        layer_idx: int,
        parameter: Any,
        *,
        empty_tensor_factory: Any = None,
    ) -> OffloadBinding:
        """Bind a ``FlashEmbedding`` module to host-streaming offload with 0 GPU table bytes.

        Also preallocates one fixed persistent GPU staging buffer per local Engram
        layer (``[max_rows, local_heads, dim]`` BF16) plus the pinned CPU hash
        buffer and reusable CUDA event so ``forward()`` never allocates or resizes.
        """
        lid = int(layer_idx)
        if lid not in self.manager.specs:
            raise KeyError(
                f"Engram layer {lid} is not owned by PP rank {self.pp_rank} "
                f"(local_layers={self.local_layers})"
            )
        spec = self.manager.specs[lid]
        if empty_tensor_factory is not None:
            zero_param = empty_tensor_factory((0, spec.dim))
        elif torch is not None and hasattr(parameter, "device"):
            zero_param = torch.empty((0, spec.dim), dtype=torch.bfloat16, device=parameter.device)
        else:
            zero_param = np.empty((0, spec.dim), dtype="<u2")

        if hasattr(parameter, "data"):
            parameter.data = zero_param
        embedding_module.fp8 = False
        embedding_module._uva_weight = None
        embedding_module._uva_scale = None
        embedding_module._hy41_offload_layer = lid
        embedding_module._hy41_offload_bridge = self

        if hasattr(embedding_module, "head_start") and hasattr(embedding_module, "head_end"):
            h_start = int(embedding_module.head_start)
            h_end = int(embedding_module.head_end)
        else:
            h_start, h_end = self.head_start, self.head_end
        local_heads = h_end - h_start
        self.head_ranges[lid] = (h_start, h_end)

        # Preallocate fixed persistent staging buffer (never resized inside forward()).
        # FlashEmbedding with cpu_offload=True allocates `parameter` on CPU, so always
        # place the staging buffer on the active CUDA device when CUDA is available.
        if torch is not None and hasattr(parameter, "device"):
            target_dev = parameter.device
            if target_dev.type == "cpu" and torch.cuda.is_available():
                target_dev = torch.device("cuda", torch.cuda.current_device())
            self.gpu_rows[lid] = torch.zeros(
                (self.max_rows, local_heads, spec.dim),
                dtype=torch.bfloat16,
                device=target_dev,
            )
        else:
            self.gpu_rows[lid] = np.zeros(
                (self.max_rows, local_heads, spec.dim),
                dtype="<u2",
            )
        self._ensure_hash_staging(len(HY41_ENGRAM_LAYERS))

        binding = OffloadBinding(
            layer_idx=lid,
            num_embeddings=spec.num_rows,
            dim=spec.dim,
            gpu_table_bytes=int(getattr(zero_param, "nbytes", 0)),
        )
        self.bindings[lid] = binding
        return binding

    def stage_zero(self, n_padded: int) -> None:
        """Zero ``[:n_padded]`` in every local fixed staging buffer (capture / warmup / empty step)."""
        n_pad = int(n_padded)
        if n_pad < 0:
            raise ValueError(f"n_padded must be >= 0, got {n_pad}")
        if n_pad > self.max_rows:
            raise RuntimeError(
                f"Engram staging buffer too small: n_padded={n_pad} > max_rows={self.max_rows} "
                f"(increase HY41_ENGRAM_MAX_STAGED_TOKENS)"
            )
        if n_pad > 0:
            for buf in self.gpu_rows.values():
                if torch is not None and isinstance(buf, torch.Tensor):
                    buf[:n_pad].zero_()
                else:
                    buf[:n_pad] = 0
        self._staged_n_actual = 0
        self._staged_n_padded = n_pad
        self._staged_ready = True

    def stage_step(
        self,
        hashes_all_layers: Any,
        n_actual: int,
        n_padded: int,
        *,
        engram_layer_ids: Sequence[int] | None = None,
    ) -> None:
        """Pre-stage all local Engram rows into fixed GPU buffers before FULL graph replay.

        Copies only ``[:n_actual]`` hashes GPU->pinned-CPU once (1 sync), fans out
        ``prefetch_async`` across all local Engram layers in parallel, copies each
        layer into ``self.gpu_rows[lid][:n_actual]`` on the current CUDA stream
        (``non_blocking=True``), records the per-slot H2D event, and zeroes
        ``[n_actual:n_padded]``.
        """
        n_act = int(n_actual)
        n_pad = int(n_padded)
        if n_act < 0 or n_pad < n_act:
            raise ValueError(
                f"Invalid Engram stage_step counts: n_actual={n_act}, n_padded={n_pad}"
            )
        if n_pad > self.max_rows:
            raise RuntimeError(
                f"Engram staging buffer too small: n_padded={n_pad} > max_rows={self.max_rows} "
                f"(increase HY41_ENGRAM_MAX_STAGED_TOKENS)"
            )
        if not self.local_layers:
            self._staged_n_actual = n_act
            self._staged_n_padded = n_pad
            self._staged_ready = True
            return
        missing = [lid for lid in self.local_layers if lid not in self.gpu_rows]
        if missing:
            raise RuntimeError(
                f"Engram fixed staging buffers not bound for local layers {missing}; "
                "call bind_flash_embedding() before stage_step()"
            )
        if n_act == 0:
            self.stage_zero(n_pad)
            return

        if engram_layer_ids is not None and len(engram_layer_ids) > 0:
            hash_indices = {
                int(lid_1idx) - 1: idx for idx, lid_1idx in enumerate(engram_layer_ids)
            }
            num_layers_expected = len(engram_layer_ids)
        else:
            hash_indices = {lid: idx for idx, lid in enumerate(HY41_ENGRAM_LAYERS)}
            num_layers_expected = len(HY41_ENGRAM_LAYERS)

        num_layers = int(hashes_all_layers.shape[0])
        if num_layers < num_layers_expected:
            raise ValueError(
                f"hashes_all_layers has {num_layers} layers, expected >= {num_layers_expected}"
            )
        n_cols = int(hashes_all_layers.shape[2])
        self._ensure_hash_staging(num_layers)

        if torch is not None and isinstance(hashes_all_layers, torch.Tensor):
            dst_cpu = self._hash_cpu[: num_layers * n_act * n_cols].view(
                num_layers, n_act, n_cols
            )
            src_slice = hashes_all_layers[:, :n_act, :n_cols].contiguous()
            if src_slice.dtype != torch.int32:
                src_slice = src_slice.to(dtype=torch.int32)
            if src_slice.is_cuda:
                dst_cpu.copy_(src_slice, non_blocking=True)
                if self._hash_event is None:
                    self._hash_event = torch.cuda.Event()
                self._hash_event.record()
                self._hash_event.synchronize()  # the ONLY host sync per step
            else:
                dst_cpu.copy_(src_slice)
            h_np = dst_cpu.numpy()
        else:
            src_np = np.asarray(hashes_all_layers, dtype=np.int32)[:, :n_act, :n_cols]
            if torch is not None and isinstance(self._hash_cpu, torch.Tensor):
                h_np = self._hash_cpu[: num_layers * n_act * n_cols].view(
                    num_layers, n_act, n_cols
                ).numpy()
            else:
                h_np = self._hash_cpu[: num_layers * n_act * n_cols].reshape(
                    num_layers, n_act, n_cols
                )
            np.copyto(h_np, src_np)

        # Fan out async NVMe/FastIO prefetch across all local Engram layers in parallel.
        handles: dict[int, PrefetchHandle] = {}
        for lid in self.local_layers:
            if lid not in hash_indices:
                raise KeyError(
                    f"Local Engram layer {lid} missing from hash_indices={hash_indices}"
                )
            h_idx = hash_indices[lid]
            a, b = self.head_ranges.get(lid, (self.head_start, self.head_end))
            layer_hashes = np.ascontiguousarray(h_np[h_idx, :, a:b], dtype=np.int64)
            handles[lid] = self.manager.prefetch_async(lid, layer_hashes, use_staging=True)

        # Wait for each layer and copy non-blocking into its fixed persistent buffer.
        for lid, hd in handles.items():
            rows_u16 = self.manager.wait(hd)
            buf = self.gpu_rows[lid]
            if torch is not None and isinstance(buf, torch.Tensor):
                if hd.staging is not None and hd.staging._torch_tensor is not None:
                    src = hd.staging.slice_torch(hd.num_tokens, hd.n_cols)
                else:
                    src = torch.from_numpy(rows_u16).view(torch.bfloat16)
                buf[:n_act].copy_(src, non_blocking=buf.is_cuda)
                hd.record_h2d()
                if n_pad > n_act:
                    buf[n_act:n_pad].zero_()
            else:
                buf[:n_act] = rows_u16
                if n_pad > n_act:
                    buf[n_act:n_pad] = 0

        self._staged_n_actual = n_act
        self._staged_n_padded = n_pad
        self._staged_ready = True

    def verify_staged_layer(
        self,
        layer_idx: int,
        hashes_slice: Any,
        rows_view: Any,
        *,
        vocab_start: int = 0,
        vocab_end: int | None = None,
    ) -> int:
        """Spot-check staged rows against direct lookup (for ``HY41_ENGRAM_VERIFY=1``)."""
        lid = int(layer_idx)
        if torch is not None and isinstance(hashes_slice, torch.Tensor):
            h_np = hashes_slice.detach().to("cpu", non_blocking=False).numpy().astype(np.int64, copy=False)
        else:
            h_np = np.asarray(hashes_slice, dtype=np.int64)
        valid_mask = h_np >= int(vocab_start)
        if vocab_end is not None:
            valid_mask = valid_mask & (h_np < int(vocab_end))
        n_valid = int(np.count_nonzero(valid_mask))
        if n_valid == 0:
            # Dummy/profile_run step where prepare_hashes filled -1 (lookup_norm ignores rows_view).
            return 0
        ref_u16 = self.manager.lookup_sync(lid, h_np, use_staging=False)
        if torch is not None and isinstance(rows_view, torch.Tensor):
            got_u16 = rows_view.detach().to("cpu", non_blocking=False).view(torch.uint16).numpy()
        else:
            got_u16 = np.asarray(rows_view, dtype="<u2")
        self._verify_steps_checked += 1
        mismatch_mask = valid_mask & np.any(got_u16 != ref_u16, axis=-1)
        mismatches = int(np.count_nonzero(mismatch_mask))
        if mismatches > 0:
            self._verify_mismatches += mismatches
            raise RuntimeError(
                f"HY41_ENGRAM_VERIFY mismatch on layer {lid}: "
                f"{mismatches} mismatched (token, head) rows out of {n_valid} valid"
            )
        if self._verify_steps_checked <= 4 or (self._verify_steps_checked % 50 == 0):
            print(
                f"[hy41_sm80] HY41_ENGRAM_VERIFY PASS pp_rank={self.pp_rank} "
                f"layer={lid} steps_checked={self._verify_steps_checked} valid_rows={n_valid} mismatches=0",
                flush=True,
            )
        return 0

    def prefetch_step(
        self,
        hashes_by_layer: dict[int, np.ndarray] | np.ndarray,
        *,
        layer_order: Sequence[int] | None = None,
    ) -> dict[int, PrefetchHandle]:
        """Submit async NVMe/LRU prefetch for all local Engram layers at step start."""
        if isinstance(hashes_by_layer, dict):
            handles: dict[int, PrefetchHandle] = {}
            for lid, arr in hashes_by_layer.items():
                if int(lid) in self.manager.streams:
                    handles[int(lid)] = self.manager.prefetch_async(
                        int(lid), arr, use_staging=True
                    )
            self._step_handles.update(handles)
            return handles
        handles = self.manager.prefetch_all_layers(
            hashes_by_layer,
            layer_order=layer_order,
            use_staging=True,
        )
        self._step_handles.update(handles)
        return handles

    def wait_and_fetch_u16(
        self,
        layer_idx: int,
        hashes: np.ndarray | Sequence[Any] | None = None,
    ) -> np.ndarray:
        """Retrieve BF16 ``uint16`` rows from in-flight prefetch or sync lookup."""
        lid = int(layer_idx)
        handle = self._step_handles.pop(lid, None)
        if handle is not None:
            return self.manager.wait(handle)
        if hashes is None:
            raise ValueError(f"No in-flight prefetch and no hashes provided for layer {lid}")
        return self.manager.lookup_sync(lid, hashes, use_staging=True)

    def wait_and_transfer_gpu(
        self,
        layer_idx: int,
        hashes: Any,
        device: Any,
    ) -> Any:
        """Wait for prefetched BF16 rows and copy non-blocking from pinned CPU -> GPU."""
        if torch is None:
            raise RuntimeError("PyTorch is required for GPU transfer")
        lid = int(layer_idx)
        handle = self._step_handles.pop(lid, None)
        if handle is not None:
            rows_u16 = self.manager.wait(handle)
            if handle.staging is not None and handle.staging._torch_tensor is not None:
                cpu_bf16 = handle.staging.slice_torch(handle.num_tokens, handle.n_cols)
                gpu_bf16 = cpu_bf16.to(device=device, non_blocking=True)
                handle.record_h2d()
                return gpu_bf16
            return torch.from_numpy(rows_u16).view(torch.bfloat16).to(device=device, non_blocking=True)

        hashes_np = (
            hashes.detach().to("cpu", non_blocking=False).numpy()
            if hasattr(hashes, "detach")
            else np.asarray(hashes, dtype=np.int64)
        )
        rows_u16 = self.manager.lookup_sync(lid, hashes_np, use_staging=True)
        staging = self.manager.staging_buffers.get(lid)
        if (
            staging is not None
            and staging._torch_tensor is not None
            and hashes_np.ndim == 2
            and hashes_np.shape[0] <= staging.max_tokens
        ):
            cpu_bf16 = staging.slice_torch(hashes_np.shape[0], hashes_np.shape[1])
            gpu_bf16 = cpu_bf16.to(device=device, non_blocking=True)
            staging.record_h2d(staging.active_slot)
            return gpu_bf16
        return torch.from_numpy(rows_u16).view(torch.bfloat16).to(device=device, non_blocking=True)

    def close(self) -> None:
        self._step_handles.clear()
        self.manager.close()


_ACTIVE_OFFLOAD_BRIDGE: Hy41OffloadFlashEmbeddingBridge | None = None


def get_or_create_offload_bridge(
    model_dir: str | Path,
    *,
    pp_partition: Sequence[int] | None = None,
    pp_size: int | None = None,
    pp_rank: int | None = None,
    tp_size: int | None = None,
    tp_rank: int | None = None,
    total_cache_mib: float | None = None,
) -> Hy41OffloadFlashEmbeddingBridge:
    """Return the process-local ``Hy41OffloadFlashEmbeddingBridge`` singleton."""
    global _ACTIVE_OFFLOAD_BRIDGE
    if _ACTIVE_OFFLOAD_BRIDGE is not None:
        return _ACTIVE_OFFLOAD_BRIDGE

    if pp_size is None or pp_rank is None:
        try:
            from vllm.distributed import get_pp_group

            pp_group = get_pp_group()
            if pp_size is None:
                pp_size = int(pp_group.world_size)
            if pp_rank is None:
                pp_rank = int(pp_group.rank_in_group)
        except Exception:
            if pp_rank is None:
                pp_rank = 0
    if tp_size is None or tp_rank is None:
        try:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
            if tp_size is None:
                tp_size = int(tp_group.world_size)
            if tp_rank is None:
                tp_rank = int(tp_group.rank_in_group)
        except Exception:
            if tp_size is None:
                tp_size = 1
            if tp_rank is None:
                tp_rank = 0
    if pp_partition is None:
        if pp_size == 1:
            pp_partition = (HY41_NUM_LAYERS,)
        else:
            env_part = os.environ.get("VLLM_PP_LAYER_PARTITION", "").strip()
            pp_partition = parse_pp_layer_partition(env_part or HY41_DEFAULT_PP_PARTITION)
    if total_cache_mib is None:
        total_cache_mib = float(
            os.environ.get("HY41_ENGRAM_CACHE_MIB", str(HY41_DEFAULT_ENGRAM_CACHE_MIB))
        )
    prefetch_workers = int(
        os.environ.get(
            "HY41_ENGRAM_PREFETCH_WORKERS",
            str(HY41_DEFAULT_ENGRAM_PREFETCH_WORKERS),
        )
    )
    max_staged = int(
        os.environ.get("HY41_ENGRAM_MAX_STAGED_TOKENS", str(HY41_DEFAULT_MAX_STAGED_TOKENS))
    )
    _ACTIVE_OFFLOAD_BRIDGE = Hy41OffloadFlashEmbeddingBridge(
        model_dir,
        pp_partition=pp_partition,
        pp_size=pp_size,
        pp_rank=pp_rank,
        tp_size=tp_size,
        tp_rank=tp_rank,
        total_cache_mib=total_cache_mib,
        prefetch_workers=prefetch_workers,
        max_staged_tokens=max_staged,
        pin_memory=True,
    )
    return _ACTIVE_OFFLOAD_BRIDGE


# ---------------------------------------------------------------------------
# vLLM runtime patching & plugin registration
# ---------------------------------------------------------------------------

class _NewerCardProxy:
    """Proxy reporting compute capability 9.0 to bypass Hopper-only guards in vLLM."""

    def __init__(self, platform: Any) -> None:
        self._platform = platform

    def __getattr__(self, name: str) -> Any:
        return getattr(self._platform, name)

    def get_device_capability(self, *args: Any, **kwargs: Any) -> Any:
        from vllm.platforms.interface import DeviceCapability

        return DeviceCapability(9, 0)


def disable_latent_up_proj_commutative_reduce(model: Any) -> int:
    """Force ``reduce_commutative = False`` on ``LatentUpProjection`` modules.

    Under ``TP > 1``, vLLM's Latent MoE skips the early all-reduce of routed
    latent outputs when ``LatentUpProjection.reduce_commutative`` is True.
    Because FITQ 2.0 applies per-block dynamic INT8 activation quantization
    (non-linear), ``up_proj(x_0) + up_proj(x_1) != up_proj(x_0 + x_1)``.
    Forcing ``reduce_commutative = False`` ensures the routed latent sum is
    all-reduced before dynamic quantization; under ``TP=1`` it is a no-op.
    """
    patched = 0
    for mod in model.modules():
        if type(mod).__name__ != "LatentUpProjection" and not hasattr(mod, "fc2_latent_proj"):
            continue
        if getattr(mod, "reduce_commutative", False) is not True:
            continue
        try:
            mod.reduce_commutative = False
        except AttributeError:
            setattr(type(mod), "reduce_commutative", property(lambda self: False))
        patched += 1
    return patched


def check_hy41_vllm_config(vllm_config: Any) -> None:
    """Validate speculative config & PP partition for Hy4.1-Flash on 2x A100 80GB."""
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is not None and getattr(spec, "method", None) != "dfly":
        raise NotImplementedError(
            "Hy4.1-Flash on SM80 supports only its built-in DFly 2.1 drafter: "
            '--speculative-config \'{"method": "dfly", "num_speculative_tokens": 4}\''
        )
    env_part = os.environ.get("VLLM_PP_LAYER_PARTITION", "").strip()
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    pp_size = int(getattr(parallel_cfg, "pipeline_parallel_size", 0) or 0)
    if env_part and spec is not None and pp_size != 1:
        part = parse_pp_layer_partition(env_part)
        validate_dfly_pp_stage_ownership(part)


def prepare_hy41_vllm_config(vllm_config: Any) -> None:
    """Normalize Hy4.1-Flash HF config for FITQ 2.0 on SM80."""
    check_hy41_vllm_config(vllm_config)
    config = vllm_config.model_config.hf_config
    parts = [config]
    if hasattr(config, "get_text_config"):
        parts.append(config.get_text_config())
    for part in parts:
        # "float32" is only valid for unquantized output heads; FITQ 2.0 accumulates FP32 -> BF16.
        part.head_dtype = "model"


def install_hy41_sm80_runtime() -> None:
    """Idempotently install SM80 attention, indexer, iHC, and Engram offload hooks."""
    from vllm import _custom_ops as vllm_ops
    from vllm.config import get_current_vllm_config_or_none
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import is_ampere
    from vllm.models.hy_v4_flash.common import engram, indexpool_cache
    from vllm.models.hy_v4_flash.nvidia import attention
    from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM

    if getattr(engram.FlashEmbedding, "_hy41_sm80_installed", False):
        return

    stock_load = engram.FlashEmbedding._load_shard

    def _offload_load_shard(self, parameter, value):
        spec = getattr(value, "_fitq2_engram_table_spec", None)
        if spec is not None or (
            parameter is self.embedding.weight and value.shape[0] == 0
        ):
            vllm_cfg = get_current_vllm_config_or_none()
            if vllm_cfg is None:
                return stock_load(self, parameter, value)
            model_dir = vllm_cfg.model_config.model
            layer_idx = getattr(self, "layer_idx", None)
            if layer_idx is None and spec is not None:
                m = _ENGRAM_TABLE_RE.match(spec.tensor_name)
                layer_idx = int(m.group(1)) if m is not None else int(spec.rec.get("layer", -1))
            if layer_idx is not None and int(layer_idx) >= 0:
                bridge = get_or_create_offload_bridge(model_dir)
                bridge.bind_flash_embedding(self, int(layer_idx), parameter)
                return
        return stock_load(self, parameter, value)

    engram.FlashEmbedding._load_shard = _offload_load_shard
    engram.FlashEmbedding._hy41_sm80_installed = True

    # Hook FlashEngram.prepare_lookup & FlashEngram.forward to read rows from
    # Hy41OffloadFlashEmbeddingBridge (0-byte GPU table) and feed vLLM's exact lookup_norm.
    _stock_prepare_lookup = engram.FlashEngram.prepare_lookup
    _stock_engram_forward = engram.FlashEngram.forward

    # H2: Import eager_break_during_capture directly (fail loudly if missing in vLLM).
    from vllm.models.hy_v4_flash.common.engram import eager_break_during_capture as _eager_break

    _preload_on = is_engram_preload_enabled()

    if _preload_on:
        def _offload_prepare_lookup(self, hashes, dtype):
            local = self.multi_head_embedding
            bridge = getattr(local, "_hy41_offload_bridge", None)
            if bridge is not None:
                # Preloaded before FULL CUDA graph replay by Hy41EngramPreloadModelState.
                return
            return _stock_prepare_lookup(self, hashes, dtype)
    else:
        @_eager_break
        def _offload_prepare_lookup(self, hashes, dtype):
            local = self.multi_head_embedding
            bridge = getattr(local, "_hy41_offload_bridge", None)
            if bridge is not None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Hy4.1 Engram offload cannot run inside FULL CUDA graph capture when "
                        "HY41_ENGRAM_PRELOAD=0; use -cc.cudagraph_mode=PIECEWISE or set HY41_ENGRAM_PRELOAD=1."
                    )
                lid = int(local._hy41_offload_layer)
                h_slice = hashes[:, local.head_start : local.head_end]
                h_np = h_slice.detach().to("cpu", non_blocking=False).numpy()
                bridge.prefetch_step({lid: h_np})
                self._prefetched_tokens = -1
                return
            return _stock_prepare_lookup(self, hashes, dtype)

    @_eager_break
    def _offload_fetch_into_persistent_buf(mod, h_slice, out_buf):
        """PIECEWISE fallback: write fetched Engram rows into fixed buffer inside eager break."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Hy4.1 Engram offload cannot run inside FULL CUDA graph capture when "
                "HY41_ENGRAM_PRELOAD=0; use -cc.cudagraph_mode=PIECEWISE or set HY41_ENGRAM_PRELOAD=1."
            )
        local = mod.multi_head_embedding
        bridge = local._hy41_offload_bridge
        lid = int(local._hy41_offload_layer)
        rows = bridge.wait_and_transfer_gpu(lid, h_slice, out_buf.device)
        out_buf.copy_(rows, non_blocking=True)

    def _offload_engram_forward(self, hidden, hashes):
        local = self.multi_head_embedding
        bridge = getattr(local, "_hy41_offload_bridge", None)
        if bridge is not None:
            lid = int(local._hy41_offload_layer)
            h_slice = hashes[:, local.head_start : local.head_end]
            t_len, h_len = int(h_slice.shape[0]), int(h_slice.shape[1])
            buf = bridge.gpu_rows.get(lid)
            if buf is None:
                raise RuntimeError(
                    f"Engram fixed staging buffer missing for layer {lid}; "
                    "bind_flash_embedding() must run before forward()"
                )
            if t_len > buf.shape[0] or h_len != buf.shape[1]:
                raise RuntimeError(
                    f"Engram staging buffer shape mismatch for layer {lid}: "
                    f"got ({t_len}, {h_len}), buffer capacity ({buf.shape[0]}, {buf.shape[1]})"
                )
            rows_view = buf[:t_len]
            if _preload_on:
                # 100% GPU-only, FULL-CUDA-graph capturable: rows were staged before replay.
                if bridge._verify_enabled and not torch.cuda.is_current_stream_capturing():
                    bridge.verify_staged_layer(
                        lid,
                        h_slice,
                        rows_view,
                        vocab_start=int(local.vocab_start),
                        vocab_end=int(local.vocab_end),
                    )
            else:
                _offload_fetch_into_persistent_buf(self, h_slice, rows_view)
            valid = (h_slice >= local.vocab_start) & (h_slice < local.vocab_end)
            flat_idx = torch.arange(
                t_len * h_len, device=hidden.device, dtype=torch.int64
            ).view(t_len, h_len)
            flat_idx = torch.where(valid, flat_idx, -1)
            x = engram.lookup_norm(
                rows_view.reshape(t_len * h_len, local.dim),
                None,
                flat_idx,
                0,
                t_len * h_len,
                self.lookup_norm_weight,
                hidden.dtype,
            )
            bias = self.proj_bias.flatten() if self.proj_bias is not None else None
            if local.tp_size > 1:
                proj = torch.nn.functional.linear(x, self.proj_weight.flatten(0, 1))
                proj = engram.tensor_model_parallel_all_reduce(proj)
                if bias is not None:
                    proj = proj + bias
            else:
                proj = torch.nn.functional.linear(x, self.proj_weight.flatten(0, 1), bias)
            return engram.gated_update(
                hidden,
                proj,
                hashes,
                self.key_norm_weight,
                self.query_norm_weight,
                self.unified_pre_gamma,
                self.hc_scale_weight,
            )
        return _stock_engram_forward(self, hidden, hashes)

    engram.FlashEngram.prepare_lookup = _offload_prepare_lookup
    engram.FlashEngram.forward = _offload_engram_forward

    # Route FITQ 2.0 safetensors shards through iter_fitq2_safetensors_shard so vLLM never
    # sees raw packed storage keys (L0, L1, ...) and offloads exact/int8row Engram tables.
    from vllm.model_executor.model_loader import default_loader, weight_utils

    if not getattr(weight_utils, "_hy41_fitq2_st_installed", False):
        _stock_st_iter = weight_utils.safetensors_weights_iterator
        _stock_mt_st_iter = weight_utils.multi_thread_safetensors_weights_iterator

        def _make_pp_should_skip():
            try:
                from vllm.distributed import get_pp_group

                pp_group = get_pp_group()
                pp_size = int(pp_group.world_size)
                pp_rank = int(pp_group.rank_in_group)
            except Exception:
                return None
            if pp_size <= 1:
                return None
            part = parse_pp_layer_partition(os.environ.get("VLLM_PP_LAYER_PARTITION", "25,17"))
            if len(part) != pp_size:
                return None
            start_l, end_l = stage_layer_range(part, pp_rank)
            is_first = pp_rank == 0
            is_last = pp_rank == pp_size - 1
            layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")

            def _should_skip(name: str) -> bool:
                m = layer_re.search(name)
                if m is not None and not name.startswith(("vit.", "visual.", "dfly.")):
                    lid = int(m.group(1))
                    return not (start_l <= lid < end_l)
                if name.startswith(("vit.", "visual.")):
                    return not is_first
                if name.startswith(("lm_head", "language_model.lm_head", "model.norm", "language_model.model.norm", "dfly.")):
                    return not is_last
                return False

            return _should_skip

        def _fitq2_aware_st_iter(hf_weights_files, *args, **kwargs):
            from dsv41_fitq2_moe import (
                is_fitq2_safetensors_shard,
                iter_fitq2_safetensors_shard,
            )

            files = list(hf_weights_files)
            if files and is_fitq2_safetensors_shard(files[0]):
                pp_skip = _make_pp_should_skip()
                for st_file in files:
                    for name, tensor in iter_fitq2_safetensors_shard(
                        st_file,
                        should_skip=pp_skip,
                        disk_engram_offload=True,
                        dequant_head=True,
                        dequant_vision=True,
                        should_dequant=should_unpack_hy41_to_bf16,
                    ):
                        # Hy4.1 FlashEmbedding is BF16 and has no companion `.scale` weight.
                        if name.endswith("multi_head_embedding.embedding.scale"):
                            continue
                        yield name, tensor
                return
            yield from _stock_st_iter(files, *args, **kwargs)

        def _fitq2_aware_mt_st_iter(hf_weights_files, *args, **kwargs):
            from dsv41_fitq2_moe import is_fitq2_safetensors_shard

            files = list(hf_weights_files)
            if files and is_fitq2_safetensors_shard(files[0]):
                yield from _fitq2_aware_st_iter(files)
                return
            yield from _stock_mt_st_iter(files, *args, **kwargs)

        weight_utils.safetensors_weights_iterator = _fitq2_aware_st_iter
        default_loader.safetensors_weights_iterator = _fitq2_aware_st_iter
        weight_utils.multi_thread_safetensors_weights_iterator = _fitq2_aware_mt_st_iter
        default_loader.multi_thread_safetensors_weights_iterator = _fitq2_aware_mt_st_iter
        weight_utils._hy41_fitq2_st_installed = True

    stock_session = HYV4FlashForCausalLM.weight_loading_session

    @contextmanager
    def _fitq2_session(self):
        with stock_session(self):
            yield
            self._loaded_weights.update(
                n for n, _ in self.named_parameters() if re.search(r"\.fitq2?[._]", n)
            )

    HYV4FlashForCausalLM.weight_loading_session = _fitq2_session

    if not is_ampere():
        return

    # Hopper-only fused iHC boundary kernel (launch_pdl) -> fall back to vLLM's Triton iHC kernels.
    vllm_ops.ihc_boundary_supported = lambda *_: False
    vllm_ops.hy_v4_ihc_boundary_supported = lambda *_: False
    attention.current_platform = _NewerCardProxy(attention.current_platform)
    attention.FlashSparseBackend = SinkAttentionBackend
    attention.FlashSWABackend = SinkAttentionBackend
    attention.FlashCompressedIndexer = _make_ampere_index_pool_cls()

    stock_build = indexpool_cache.IndexPoolMetadataBuilder.build

    def _build_with_cpu_lengths(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = stock_build(self, common_prefix_len, common_attn_metadata, fast_build)
        m = common_attn_metadata
        metadata.starts_cpu = m.query_start_loc_cpu[: m.num_reqs + 1]
        metadata.lens_cpu = m.seq_lens_cpu_upper_bound
        if metadata.lens_cpu is None:
            metadata.starts_cpu = None
        return metadata

    indexpool_cache.IndexPoolMetadataBuilder.build = _build_with_cpu_lengths


def _make_model_state_cls():
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.models.hy_v4_flash.common.engram_ops import ngram_hashes

    class Hy41EngramPreloadModelState(DeepseekV41ModelState):
        """Pre-stages offloaded Engram rows into fixed GPU buffers before FULL graph replay."""

        def __init__(self, vllm_config, model, encoder_cache, device):
            super().__init__(vllm_config, model, encoder_cache, device)
            inner = getattr(model, "language_model", model)
            backbone = getattr(inner, "model", inner)
            self._engram_hash = getattr(backbone, "engram_hash", None)
            cfg = getattr(backbone, "config", None)
            self._engram_layer_ids = tuple(getattr(cfg, "engram_layer_ids", None) or ())
            self._engram_preload_enabled = is_engram_preload_enabled()
            self._preload_hashes_gpu = None
            self._logged_first_stage = False

        def _get_offload_bridge(self) -> Hy41OffloadFlashEmbeddingBridge | None:
            bridge = _ACTIVE_OFFLOAD_BRIDGE
            if bridge is None or not bridge.gpu_rows:
                return None
            return bridge

        def _ensure_preload_hashes_gpu(self, num_layers: int, max_rows: int, n_cols: int):
            need = int(num_layers) * int(max_rows) * int(n_cols)
            if self._preload_hashes_gpu is None or self._preload_hashes_gpu.numel() < need:
                self._preload_hashes_gpu = torch.empty(
                    (need,), dtype=torch.int32, device=self.device
                )
            return self._preload_hashes_gpu

        def prepare_inputs(self, input_batch, req_states):
            model_inputs = super().prepare_inputs(input_batch, req_states)
            if _ACTIVE_STEER_PER_REQUEST:
                set_hy41_steer_token_mask(
                    getattr(input_batch, "req_ids", ()),
                    getattr(input_batch, "query_start_loc_np", None),
                    int(input_batch.num_tokens),
                    int(input_batch.num_tokens_after_padding),
                )
            if not self._engram_preload_enabled:
                return model_inputs
            bridge = self._get_offload_bridge()
            if bridge is None or not bridge.local_layers:
                return model_inputs

            n_actual = int(input_batch.num_tokens)
            n_padded = int(input_batch.num_tokens_after_padding)
            num_reqs = int(input_batch.num_reqs)
            if n_padded > bridge.max_rows:
                raise RuntimeError(
                    f"Engram staging buffer too small: n_padded={n_padded} > max_rows={bridge.max_rows} "
                    f"(increase HY41_ENGRAM_MAX_STAGED_TOKENS)"
                )
            if n_actual <= 0 or num_reqs <= 0:
                bridge.stage_zero(n_padded)
                return model_inputs
            if self._engram_hash is None:
                raise RuntimeError(
                    f"Hy41EngramPreloadModelState: engram_hash is None on PP rank {bridge.pp_rank} "
                    f"with local Engram layers {bridge.local_layers} and n_actual={n_actual}"
                )
            if self._engram_hash.layout.lookup_table is None:
                raise RuntimeError(
                    f"Hy41EngramPreloadModelState: engram lookup_table is None on PP rank {bridge.pp_rank} "
                    f"with local Engram layers {bridge.local_layers} and n_actual={n_actual}"
                )

            if self.lookback_token_ids is None:
                raise RuntimeError("Hy41EngramPreloadModelState requires lookback_token_ids")

            engram_hash = self._engram_hash
            num_layers = int(engram_hash.multipliers.shape[0])
            n_cols = int(engram_hash.offsets.shape[1])
            flat_buf = self._ensure_preload_hashes_gpu(num_layers, bridge.max_rows, n_cols)
            hashes_out = flat_buf[: num_layers * n_actual * n_cols].view(
                num_layers, n_actual, n_cols
            )
            ngram_hashes(
                input_batch.input_ids[:n_actual].contiguous(),
                self.lookback_token_ids,
                input_batch.query_start_loc[: num_reqs + 1],
                input_batch.seq_lens[:num_reqs],
                n_actual,
                engram_hash.token_map,
                engram_hash.multipliers,
                engram_hash.primes,
                engram_hash.offsets,
                engram_hash.pad_id,
                (engram_hash.layout.pad_token_id, *engram_hash.visual_token_ids),
                hashes_out,
            )
            bridge.stage_step(
                hashes_out,
                n_actual,
                n_padded,
                engram_layer_ids=self._engram_layer_ids,
            )
            if not self._logged_first_stage:
                self._logged_first_stage = True
                first_lid = bridge.local_layers[0]
                nz = int((bridge.gpu_rows[first_lid][:n_actual] != 0).any(dim=-1).sum().item())
                print(
                    f"[hy41_sm80] Engram preload active on PP rank {bridge.pp_rank}: "
                    f"layers={bridge.local_layers}, n_actual={n_actual}, n_padded={n_padded}, "
                    f"layer{first_lid}_nonzero_heads={nz}",
                    flush=True,
                )
            return model_inputs

        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int):
            model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
            if self._engram_preload_enabled:
                bridge = self._get_offload_bridge()
                if bridge is not None:
                    bridge.stage_zero(int(num_tokens))
            return model_inputs

    return Hy41EngramPreloadModelState


def _parse_layer_filter(spec: str) -> set[int] | None:
    """Parse optional layer filter like '12-30' or '14,16,20-24'."""
    s = (spec or "").strip()
    if not s:
        return None
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            out.update(range(min(lo, hi), max(lo, hi) + 1))
        else:
            out.add(int(part))
    return out


_ACTIVE_STEER_MASK_GPU: Any = None
_ACTIVE_STEER_MASK_CPU: Any = None
_ACTIVE_STEER_DEFAULT_ALPHA: float = 0.0
_ACTIVE_STEER_PER_REQUEST: bool = False


def _is_steered_request(req_id: Any) -> bool:
    """Single test for a steered request, shared by the token mask and the KV-cache isolation."""
    return "steer-" in str(req_id)


def set_hy41_steer_token_mask(
    req_ids: Sequence[str],
    query_start_loc_np: Any,
    n_actual: int,
    n_padded: int,
) -> None:
    """Update the fixed GPU per-token steering strength buffer before CUDA-graph replay.

    Requests whose ``req_id`` contains ``"steer-"`` receive ``_ACTIVE_STEER_DEFAULT_ALPHA``;
    all other requests receive ``0.0``, allowing steered and unsteered chats to share a batch.
    """
    global _ACTIVE_STEER_MASK_GPU, _ACTIVE_STEER_MASK_CPU
    if not _ACTIVE_STEER_PER_REQUEST or _ACTIVE_STEER_MASK_GPU is None or torch is None:
        return
    n_pad = int(n_padded)
    n_act = int(n_actual)
    if n_pad <= 0:
        return
    if n_pad > _ACTIVE_STEER_MASK_GPU.shape[0]:
        raise RuntimeError(
            f"HY41 steer mask buffer too small: n_padded={n_pad} > {_ACTIVE_STEER_MASK_GPU.shape[0]}"
        )
    cpu_buf = _ACTIVE_STEER_MASK_CPU[:n_pad]
    cpu_buf.zero_()
    alpha = float(_ACTIVE_STEER_DEFAULT_ALPHA)
    if alpha != 0.0 and n_act > 0 and req_ids:
        for i, rid in enumerate(req_ids):
            if _is_steered_request(rid):
                q0 = int(query_start_loc_np[i])
                q1 = int(query_start_loc_np[i + 1])
                if q1 > q0:
                    cpu_buf[q0 : min(q1, n_act)] = alpha
    _ACTIVE_STEER_MASK_GPU[:n_pad].copy_(cpu_buf, non_blocking=_ACTIVE_STEER_MASK_GPU.is_cuda)


def _load_gguf_steering_vectors(path: str) -> dict[int, Any]:
    """Read per-layer rank-1 or rank-k steering tensors from a GGUF control-vector / GLP file.

    Supports FP32 (ggml_type=0), FP16 (ggml_type=1), and BF16 (ggml_type=30) tensors named
    ``direction.<layer_idx>`` (or ``<prefix>.<layer_idx>``). In GGUF, ``dims=[D, R]`` stores
    ``D`` innermost (``ne[0]``) and ``R`` outermost (``ne[1]``), so C-order reshape is ``(R, D)``.
    """
    import struct

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path!r} is not a valid GGUF file (magic={magic!r})")
        _ver = struct.unpack("<I", f.read(4))[0]
        ntensors = struct.unpack("<Q", f.read(8))[0]
        nkv = struct.unpack("<Q", f.read(8))[0]

        def _read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def _read_val(t: int):
            if t == 0:
                return struct.unpack("<B", f.read(1))[0]
            if t == 1:
                return struct.unpack("<b", f.read(1))[0]
            if t == 2:
                return struct.unpack("<H", f.read(2))[0]
            if t == 3:
                return struct.unpack("<h", f.read(2))[0]
            if t == 4:
                return struct.unpack("<I", f.read(4))[0]
            if t == 5:
                return struct.unpack("<i", f.read(4))[0]
            if t == 6:
                return struct.unpack("<f", f.read(4))[0]
            if t == 7:
                return bool(struct.unpack("<B", f.read(1))[0])
            if t == 8:
                return _read_str()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                return [_read_val(et) for _ in range(cnt)]
            if t == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if t == 11:
                return struct.unpack("<q", f.read(8))[0]
            if t == 12:
                return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unsupported GGUF metadata value type {t}")

        alignment = 32
        for _ in range(nkv):
            k = _read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            v = _read_val(vt)
            if k == "general.alignment" and isinstance(v, int) and v > 0:
                alignment = v

        infos: list[tuple[str, list[int], int, int]] = []
        for _ in range(ntensors):
            name = _read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [int(struct.unpack("<Q", f.read(8))[0]) for _ in range(nd)]
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            infos.append((name, dims, tt, off))

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

        out: dict[int, Any] = {}
        for name, dims, tt, off in infos:
            parts = name.rsplit(".", 1)
            if len(parts) != 2 or not parts[1].isdigit():
                continue
            lid = int(parts[1])
            if len(dims) == 1:
                shape = (1, dims[0])
            elif len(dims) == 2:
                shape = (dims[1], dims[0])
            else:
                continue
            numel = shape[0] * shape[1]
            if tt == 0:
                tdtype, itemsize = torch.float32, 4
            elif tt == 1:
                tdtype, itemsize = torch.float16, 2
            elif tt == 30:
                tdtype, itemsize = torch.bfloat16, 2
            else:
                raise ValueError(f"Unsupported GGUF tensor type {tt} for {name!r}")
            f.seek(data_start + off)
            raw_bytes = f.read(numel * itemsize)
            t = torch.frombuffer(bytearray(raw_bytes), dtype=tdtype).reshape(shape).to(torch.float32)
            out[lid] = t
        return out


def _orthonormalize_basis(v: Any) -> Any | None:
    """Convert a 1D ``[D]`` or 2D ``[R, D]`` tensor into a column-orthonormal ``[D, R_eff]`` basis."""
    vf = v.detach().to(dtype=torch.float32)
    if vf.ndim == 1:
        norm = float(vf.norm().item())
        if norm <= 1e-8:
            return None
        return (vf / norm).unsqueeze(1).contiguous()
    if vf.ndim == 2:
        row_norms = vf.norm(dim=1)
        keep = row_norms > 1e-8
        if not bool(keep.any().item()):
            return None
        vf = vf[keep]
        if vf.shape[0] == 1:
            return (vf[0] / vf[0].norm()).unsqueeze(1).contiguous()
        # QR on [D, R] yields [D, R] with exact orthonormal columns even if input rows weren't orthogonal
        q, r = torch.linalg.qr(vf.transpose(0, 1), mode="reduced")
        diag = torch.diagonal(r).abs()
        rank_keep = diag > 1e-6 * float(diag.max().item())
        if not bool(rank_keep.any().item()):
            return None
        return q[:, rank_keep].contiguous()
    raise ValueError(f"Steering tensor must be 1D [D] or 2D [R, D], got shape {tuple(vf.shape)}")


STEER_KERNEL_MAX_RANK: int = 8

if triton is not None and tl is not None:

    @triton.jit
    def _steer_project_kernel(
        X,
        BasisT,
        Mask,
        STREAMS,
        D,
        RANK: tl.constexpr,
        BD: tl.constexpr,
    ):
        # One program per residual row; a [T, S, D] residual has S rows per token
        row = tl.program_id(0)
        alpha = tl.load(Mask + row // STREAMS).to(tl.float32)
        if alpha == 0.0:
            return
        d = tl.arange(0, BD)
        live = d < D
        here = X + row.to(tl.int64) * D + d
        x = tl.load(here, live, 0.0).to(tl.float32)
        removed = tl.zeros((BD,), dtype=tl.float32)  # (x @ B) @ B.T
        for r in tl.static_range(RANK):
            b = tl.load(BasisT + r * D + d, live, 0.0).to(tl.float32)
            removed += tl.sum(x * b, 0) * b
        tl.store(here, (x - alpha * removed).to(tl.bfloat16), live)

else:  # pragma: no cover
    _steer_project_kernel = None


def steer_project_inplace(x: Any, basis_t: Any, mask: Any) -> bool:
    """Apply ``x[t] -= mask[t] * (x[t] @ B) @ B.T`` in place with one Triton launch.

    ``x`` is a BF16 ``[T, D]`` or ``[T, S, D]`` residual and ``basis_t`` the contiguous ``B.T [R, D]``. The
    projection runs in FP32, and tokens whose ``mask`` entry is 0 are never written. Returns False with
    ``x`` untouched when the caller must use the PyTorch path (CPU, rank > 8, other dtypes or layouts).
    """
    rank, dim = basis_t.shape
    if (
        _steer_project_kernel is None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim not in (2, 3)
        or not x.is_contiguous()
        or rank > STEER_KERNEL_MAX_RANK
    ):
        return False
    if x.shape[0] > mask.shape[0]:  # the kernel would read alpha past the end of the buffer
        raise RuntimeError(f"HY41 steer mask buffer too small: {x.shape[0]} tokens > {mask.shape[0]}")
    rows = x.numel() // dim
    if rows:
        block = triton.next_power_of_2(dim)
        _steer_project_kernel[(rows,)](
            x,
            basis_t,
            mask,
            rows // x.shape[0],
            dim,
            RANK=rank,
            BD=block,
            num_warps=4 if block <= 4096 else 8,
        )
    return True


def install_hy41_residual_steering(
    model: Any,
    *,
    vectors_path: str | None = None,
    strength: float | None = None,
    mode: str | None = None,
    layers_spec: str | None = None,
    per_request: bool | None = None,
    max_tokens: int | None = None,
) -> list[int]:
    """Install CUDA-graph-safe weightless residual steering / orthogonal projection hooks.

    Controlled via env vars when arguments are omitted:
      - ``HY41_STEER_VECTORS``: path to ``.gguf`` (control-vector / GLP, rank-1 or rank-k)
        or ``.pt`` dict mapping ``layer_idx -> Tensor[D]`` or ``Tensor[R, D]``
      - ``HY41_STEER_STRENGTH``: float scalar ``alpha`` (default ``0.0`` = disabled)
      - ``HY41_STEER_MODE``: ``abliterate`` (rank-k orthogonal projection
        ``h - alpha * (h @ B) @ B.T``) or ``add`` (``h + alpha * sum(B)``); default ``abliterate``
      - ``HY41_STEER_LAYERS``: optional subset filter, e.g. ``12-30`` or ``14,16,18``
      - ``HY41_STEER_PER_REQUEST``: ``1`` (default) enables per-token GPU mask keyed by
        ``"steer-"`` in ``req_id`` (so normal and steered requests run concurrently in the
        same CUDA-graph batch); ``0`` applies ``alpha`` globally to every token.

    Handles both 2D ``[T, D]`` and Hy4.1 iHC multi-stream ``[T, S, D]`` residual tensors
    with pure GPU tensor ops (zero CPU sync, 100% FULL_AND_PIECEWISE CUDA-graph capturable).
    ``abliterate`` up to rank 8 on CUDA updates the layer output in place with one Triton
    launch (``steer_project_inplace``); every other case uses the PyTorch expressions above.
    Returns sorted list of hooked local layer indices.
    """
    global _ACTIVE_STEER_MASK_GPU, _ACTIVE_STEER_MASK_CPU
    global _ACTIVE_STEER_DEFAULT_ALPHA, _ACTIVE_STEER_PER_REQUEST
    if torch is None:
        return []
    vpath = (vectors_path if vectors_path is not None else os.environ.get("HY41_STEER_VECTORS", "")).strip()
    alpha = float(strength if strength is not None else os.environ.get("HY41_STEER_STRENGTH", "0.0"))
    if not vpath or alpha == 0.0:
        _ACTIVE_STEER_PER_REQUEST = False
        _ACTIVE_STEER_DEFAULT_ALPHA = 0.0
        return []
    steer_mode = (mode if mode is not None else os.environ.get("HY41_STEER_MODE", "abliterate")).strip().lower()
    if steer_mode not in ("abliterate", "add"):
        raise ValueError(f"HY41_STEER_MODE must be 'abliterate' or 'add', got {steer_mode!r}")
    layer_filter = _parse_layer_filter(
        layers_spec if layers_spec is not None else os.environ.get("HY41_STEER_LAYERS", "")
    )
    per_req = (
        bool(per_request)
        if per_request is not None
        else os.environ.get("HY41_STEER_PER_REQUEST", "1").strip().lower() not in ("", "0", "false", "off")
    )
    max_tok = int(max_tokens if max_tokens is not None else os.environ.get("HY41_ENGRAM_MAX_STAGED_TOKENS", "2048"))

    if vpath.lower().endswith(".gguf"):
        raw = _load_gguf_steering_vectors(vpath)
    else:
        raw = torch.load(vpath, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict):
            raise ValueError(f"Steering vectors file {vpath!r} must be a dict[layer_idx, Tensor]")

    bases_by_layer: dict[int, Any] = {}
    ranks_seen: set[int] = set()
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        lid = int(k)
        if layer_filter is not None and lid not in layer_filter:
            continue
        basis = _orthonormalize_basis(v)
        if basis is None:
            continue
        bases_by_layer[lid] = basis
        ranks_seen.add(int(basis.shape[1]))

    if not bases_by_layer:
        return []

    if steer_mode == "add" and any(r > 1 for r in ranks_seen):
        raise ValueError(
            f"HY41_STEER_MODE='add' requires rank-1 vectors (got ranks {sorted(ranks_seen)}; "
            "QR basis signs are arbitrary for additive steering)"
        )

    inner = getattr(model, "language_model", model)
    backbone = getattr(inner, "model", inner)
    uses_fused_ihc = getattr(backbone, "uses_fused_ihc", None)
    if callable(uses_fused_ihc) and uses_fused_ihc():
        raise RuntimeError(
            "Weightless residual steering hooks cannot run with fused iHC (forward_ihc_fused skips layer hooks)"
        )
    layers = getattr(backbone, "layers", None)
    if layers is None:
        return []

    hooked: list[int] = []
    mask_gpu = None
    for idx, layer in enumerate(layers):
        lid = int(getattr(layer, "layer_idx", idx))
        if lid not in bases_by_layer or hasattr(layer, "_hy41_steer_basis"):
            continue
        try:
            first_p = next(layer.parameters())
        except StopIteration:
            continue
        dev = first_p.device
        # FITQ2 layers may expose FP32 scales/norms as first_p while activations are BF16
        dtype = torch.bfloat16 if first_p.dtype in (torch.bfloat16, torch.float32) else first_p.dtype
        if not dtype.is_floating_point:
            dtype = torch.bfloat16
        if mask_gpu is None:
            if per_req:
                mask_gpu = torch.zeros((max_tok,), device=dev, dtype=dtype)
                _ACTIVE_STEER_MASK_GPU = mask_gpu
                _ACTIVE_STEER_MASK_CPU = torch.zeros((max_tok,), dtype=dtype)
                _ACTIVE_STEER_DEFAULT_ALPHA = alpha
                _ACTIVE_STEER_PER_REQUEST = True
            else:
                mask_gpu = torch.full((max_tok,), alpha, device=dev, dtype=dtype)
                _ACTIVE_STEER_MASK_GPU = mask_gpu
                _ACTIVE_STEER_MASK_CPU = None
                _ACTIVE_STEER_DEFAULT_ALPHA = alpha
                _ACTIVE_STEER_PER_REQUEST = False
        basis_gpu = bases_by_layer[lid].to(device=dev, dtype=dtype).contiguous()
        basis_t_gpu = basis_gpu.transpose(0, 1).contiguous()
        layer.register_buffer("_hy41_steer_basis", basis_gpu, persistent=False)
        layer.register_buffer("_hy41_steer_basis_t", basis_t_gpu, persistent=False)
        layer.register_buffer("_hy41_steer_mask", mask_gpu, persistent=False)

        def _make_hook(m: str):
            def _apply_tensor(x: Any, basis: Any, basis_t: Any, mask: Any):
                if not isinstance(x, torch.Tensor) or x.shape[-1] != basis.shape[0]:
                    return x
                if m == "abliterate" and steer_project_inplace(x, basis_t, mask):
                    return x
                if basis.dtype != x.dtype:
                    basis = basis.to(x.dtype)
                    basis_t = basis_t.to(x.dtype)
                a = mask[: x.shape[0]]
                if a.dtype != x.dtype:
                    a = a.to(x.dtype)
                if x.ndim == 3:
                    a = a.view(-1, 1, 1)
                else:
                    a = a.view(-1, 1)
                if m == "abliterate":
                    proj = torch.matmul(x, basis)
                    return x - torch.matmul(proj * a, basis_t)
                return x + a * basis_t.sum(dim=0)

            def _hook(mod, _inp, out):
                basis = mod._hy41_steer_basis
                basis_t = mod._hy41_steer_basis_t
                mask = mod._hy41_steer_mask
                if isinstance(out, tuple):
                    h_new = _apply_tensor(out[0], basis, basis_t, mask)
                    if (
                        m == "abliterate"
                        and len(out) >= 2
                        and isinstance(out[1], torch.Tensor)
                        and out[1].shape[-1] == basis.shape[0]
                    ):
                        # The same tensor returned twice must not be projected twice in place
                        r_new = h_new if out[1] is out[0] else _apply_tensor(out[1], basis, basis_t, mask)
                        return (h_new, r_new, *out[2:])
                    return (h_new, *out[1:])
                return _apply_tensor(out, basis, basis_t, mask)

            return _hook

        layer.register_forward_hook(_make_hook(steer_mode))
        hooked.append(lid)

    if hooked:
        rank_desc = ",".join(str(r) for r in sorted(ranks_seen))
        print(
            f"[hy41_sm80] Weightless residual steering active: mode={steer_mode} rank={rank_desc} "
            f"per_request={per_req} strength={alpha:g} layers={hooked[0]}..{hooked[-1]} "
            f"({len(hooked)} local layers) from {vpath}",
            flush=True,
        )
    return sorted(hooked)


def _make_model_wrappers():
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import is_ampere
    from vllm.models.hy_v4_flash.common.vl_model import HYV4FlashVLForConditionalGeneration
    from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM

    model_state_cls = _make_model_state_cls()

    class Fitq2HYV4FlashForCausalLM(HYV4FlashForCausalLM):
        @staticmethod
        def get_model_state_cls():
            return model_state_cls

        def __init__(self, *, vllm_config, prefix=""):
            prepare_hy41_vllm_config(vllm_config)
            install_hy41_sm80_runtime()
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            disable_latent_up_proj_commutative_reduce(self)
            if is_ampere():
                no_dense_workspace(self)
            install_hy41_residual_steering(self)

    class Fitq2HYV4FlashVLForConditionalGeneration(HYV4FlashVLForConditionalGeneration):
        @staticmethod
        def get_model_state_cls():
            return model_state_cls

        def __init__(self, *, vllm_config, prefix=""):
            prepare_hy41_vllm_config(vllm_config)
            install_hy41_sm80_runtime()
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            disable_latent_up_proj_commutative_reduce(self)
            if is_ampere():
                no_dense_workspace(self)
            install_hy41_residual_steering(self)

    return Fitq2HYV4FlashForCausalLM, Fitq2HYV4FlashVLForConditionalGeneration


def _steer_kv_tag() -> str | None:
    """Digest of every setting that changes steered KV contents, or None when steering is off."""
    vpath = os.environ.get("HY41_STEER_VECTORS", "").strip()
    alpha = float(os.environ.get("HY41_STEER_STRENGTH", "0.0"))
    if not vpath or alpha == 0.0:
        return None
    mode = os.environ.get("HY41_STEER_MODE", "abliterate").strip().lower()
    layers = _parse_layer_filter(os.environ.get("HY41_STEER_LAYERS", ""))
    digest = hashlib.sha256(Path(vpath).read_bytes())
    digest.update(repr((mode, alpha, None if layers is None else sorted(layers))).encode())
    return digest.hexdigest()[:16]


def _isolate_steered_kv(tag: str) -> None:
    """Keep KV written by ``steer-`` requests out of every other request's prefix cache.

    Steering changes the hidden states and so the KV, but nothing in vLLM's block hashes knows about it: a
    normal chat with the same prompt would reuse steered KV, and the reverse. ``cache_salt`` enters the
    first block hash and every later block chains from it, so salting the request before EngineCore builds
    its ``Request`` separates the two. ``block_hashes`` precomputed by the frontend lack the salt; clearing
    them makes EngineCore hash the prompt itself.
    """
    from vllm.v1.engine.core import EngineCore

    stock = EngineCore.preprocess_add_request
    if getattr(stock, "_hy41_steer_isolated", False):
        return

    @functools.wraps(stock)
    def preprocess_add_request(self, request, *args, **kwargs):
        if _is_steered_request(request.request_id):
            salt = f"hy41-steer:{tag}"
            request.cache_salt = f"{request.cache_salt}|{salt}" if request.cache_salt else salt
            if getattr(request, "block_hashes", None) is not None:
                request.block_hashes = None
        return stock(self, request, *args, **kwargs)

    preprocess_add_request._hy41_steer_isolated = True
    EngineCore.preprocess_add_request = preprocess_add_request


_PLUGIN_REGISTERED = False


def register() -> None:
    """vLLM general plugin entry point for Hy4.1-Flash FITQ 2.0 on SM80 (idempotent)."""
    global _PLUGIN_REGISTERED
    if _PLUGIN_REGISTERED:
        return
    _PLUGIN_REGISTERED = True

    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.models import ModelRegistry
    from vllm.v1.worker.gpu.spec_decode import speculator_config

    register_quantization_config("fitq")(Fitq2Hy4FlashConfig)
    for name in ("HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration"):
        ModelRegistry.register_model(name, f"hy41_sm80.hy41_vllm_plugin:Fitq2{name}")
    speculator_config._CONFIG_BY_TARGET_MODEL_TYPE["dfly"]["hy_v4_flash"] = (
        f"{Fitq2Hy4DFlyConfig.__module__}.{Fitq2Hy4DFlyConfig.__name__}"
    )
    steer_tag = _steer_kv_tag()
    if steer_tag is not None:
        _isolate_steered_kv(steer_tag)


def __getattr__(name: str) -> Any:
    if name in ("Fitq2HYV4FlashForCausalLM", "Fitq2HYV4FlashVLForConditionalGeneration"):
        causal_cls, vl_cls = _make_model_wrappers()
        globals()["Fitq2HYV4FlashForCausalLM"] = causal_cls
        globals()["Fitq2HYV4FlashVLForConditionalGeneration"] = vl_cls
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
