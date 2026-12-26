# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""FITQ 2.0 vLLM 0.35.0 MoE & Linear quantization methods (SM80 / A100).

Designed to coexist cleanly alongside ``dsv41_fitq_moe.py`` (FITQ 1.0) inside
``vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4``:
  - Auto-detects FITQ 2.0 checkpoints via ``fitq_manifest.json``
    (``format == "FITQ"``, ``version == 2``, ``tile_order == "input_major"``).
  - Leaves FITQ 1.0 and native MXFP4/MXFP8 checkpoints completely untouched.
  - Supports pure FITQ 2.0 MoE layers (e.g. all 384 routed experts, heterogeneous
    1..3 ``fq*`` codes per layer) through ``Fitq2TP2MoEMethod``.
  - Supports ``packed`` (``fq0p5..fq6``) and ``plain8`` non-MoE linear layers
    (``attn``, ``shared``, ``lm_head``, ``mtp``) through ``Fitq2LinearMethod``.
  - CUDA-Graph safe, zero host-sync forward path, one shared GPU workspace
    reused across all FITQ 2.0 MoE layers on each device.

Frozen ``torch.ops._fitq2_C`` ABI:
  - ``fitq2_code_id(str code) -> int`` (``0=fq0p5 .. 14=fq6, 15=plain8``)
  - ``fitq2_code_words(int code_id) -> int``
  - ``fitq2_linear_a8(x, streams, s_row, sign_in, out_signs, code_id,
                      rot_in, rot_out, a8_block_size, unit, centre, out)``
  - ``fitq2_moe_workspace_size(max_rows, hidden, inter, topk, local_experts,
                               a8_block_size) -> int``
  - ``fitq2_moe_fused(x, topk_ids, topk_w, gu_streams, dn_streams, gu_srow,
                      dn_srow, gu_out_signs, dn_out_signs, gu_sign_in, dn_sign_in,
                      expert_meta, expert_map, gu_rot_in, gu_rot_out, dn_rot_in,
                      dn_rot_out, a8_block_size, inter, swiglu_limit, out, ws)``
    where ``expert_meta`` is ``[Kl, 6]`` int64:
    ``[gu_code_id, dn_code_id, gu_stream_word_off, dn_stream_word_off,
       gu_srow_off, dn_srow_off]``.

Environment variables:
  - ``VLLM_FITQ2_EXT`` / ``VLLM_DSV41_FITQ2_EXT``: explicit path to ``_fitq2_C.so``
  - ``VLLM_FITQ2_PACK_THREADS``: parallel ``os.preadv`` threads per rank (default 8)
  - ``VLLM_FITQ2_PREPACK_CACHE_DIR``: optional fast TP=2 prepack cache directory
  - ``VLLM_FITQ2_VERIFY_HASHES``: ``open`` (default), ``lazy``, or ``full``
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import re
import struct
import sys
import time
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.linear import LinearMethodBase

try:
    from vllm.model_executor.layers.fused_moe import (
        RoutedExperts as _RoutedExpertsCls,
        UnquantizedFusedMoEMethod as _UnquantizedFusedMoEMethod,
    )
    from vllm.model_executor.layers.linear import (
        LinearBase as _LinearBaseCls,
        UnquantizedLinearMethod as _UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig as _QuantizationConfigBase,
    )
except ImportError:  # unit-test stub environments without full vllm
    _RoutedExpertsCls = None  # type: ignore[assignment]
    _UnquantizedFusedMoEMethod = None  # type: ignore[assignment]
    _LinearBaseCls = None  # type: ignore[assignment]
    _UnquantizedLinearMethod = None  # type: ignore[assignment]

    class _QuantizationConfigBase:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.packed_modules_mapping: dict[str, list[str]] = {}

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Sibling loader import (works both in vllm/models/deepseek_v41/nvidia/ and serve/)
# ---------------------------------------------------------------------------

_LOADER_MOD: Any = None


def _get_loader_mod():
    global _LOADER_MOD
    if _LOADER_MOD is not None:
        return _LOADER_MOD
    try:
        from . import fitq2_loader as mod  # type: ignore[no-redef]

        _LOADER_MOD = mod
        return mod
    except ImportError:
        pass
    path = Path(__file__).resolve().with_name("fitq2_loader.py")
    if not path.is_file():
        raise FileNotFoundError(f"fitq2_loader.py not found alongside {__file__}")
    spec = importlib.util.spec_from_file_location("vllm_dsv41_fitq2_loader", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _LOADER_MOD = mod
    return mod


# ---------------------------------------------------------------------------
# Module-level caches (isolated from dsv41_fitq_moe.py)
# ---------------------------------------------------------------------------

_FITQ2_OPS: Any = None
_FITQ2_CKPT_CACHE: dict[str, Any] = {}
_FITQ2_DETECT_CACHE: dict[str, bool] = {}
_FITQ2_SHARED_WS: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}

_MOE_PREFIX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.experts$")


def set_fitq2_ops_for_testing(ops: Any) -> None:
    """Inject a custom or mock ``_fitq2_C`` ops namespace for unit testing."""
    global _FITQ2_OPS
    _FITQ2_OPS = ops


def reset_fitq2_runtime_caches() -> None:
    """Clear cached checkpoints, detection flags, and workspaces (for tests)."""
    global _FITQ2_OPS
    for ckpt in _FITQ2_CKPT_CACHE.values():
        try:
            ckpt.close()
        except Exception:
            pass
    _FITQ2_CKPT_CACHE.clear()
    _FITQ2_DETECT_CACHE.clear()
    _FITQ2_SHARED_WS.clear()
    _FITQ2_OPS = None


def _load_fitq2_ops():
    global _FITQ2_OPS
    if _FITQ2_OPS is not None:
        return _FITQ2_OPS

    # Already registered in torch.ops._fitq2_C (e.g. imported by caller or test)?
    existing = getattr(torch.ops, "_fitq2_C", None)
    if existing is not None and hasattr(existing, "fitq2_moe_fused"):
        _FITQ2_OPS = existing
        return _FITQ2_OPS

    candidates: list[Path] = []
    for env_key in ("VLLM_DSV41_FITQ2_EXT", "VLLM_FITQ2_EXT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val))
    candidates.append(Path(__file__).resolve().with_name("_fitq2_C.so"))
    candidates.append(Path("/opt/fitq2/_fitq2_C.so"))

    so_path = next((p for p in candidates if p.is_file()), None)
    if so_path is None:
        raise FileNotFoundError(
            "FITQ 2.0 CUDA extension _fitq2_C.so not found; checked: "
            + ", ".join(str(p) for p in candidates)
        )
    spec = importlib.util.spec_from_file_location("_fitq2_C", str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _FITQ2_OPS = torch.ops._fitq2_C
    logger.info_once("Loaded FITQ 2.0 CUDA extension _fitq2_C from %s", so_path)
    return _FITQ2_OPS


def is_fitq2_model_dir(model_dir: str | Path) -> bool:
    """Cached FITQ 2.0 checkpoint detector (checks ``fitq_manifest.json`` version 2)."""
    key = str(Path(model_dir).resolve())
    cached = _FITQ2_DETECT_CACHE.get(key)
    if cached is not None:
        return cached
    ok = bool(_get_loader_mod().is_fitq2_checkpoint(model_dir))
    _FITQ2_DETECT_CACHE[key] = ok
    return ok


def _get_checkpoint(model_dir: str | Path):
    key = str(Path(model_dir).resolve())
    ckpt = _FITQ2_CKPT_CACHE.get(key)
    if ckpt is None:
        verify_mode = os.environ.get("VLLM_FITQ2_VERIFY_HASHES", "open").strip().lower()
        allow_partial = os.environ.get("VLLM_FITQ2_ALLOW_PARTIAL", "0").strip() == "1"
        allow_trim = os.environ.get("VLLM_FITQ2_ALLOW_TRIM", "0").strip() == "1"
        ckpt = _get_loader_mod().Fitq2Checkpoint(
            key,
            allow_partial=allow_partial,
            allow_trim=allow_trim,
            verify_hashes=verify_mode,
        )
        _FITQ2_CKPT_CACHE[key] = ckpt
        logger.info_once(
            "Opened FITQ 2.0 checkpoint %s (snapshot=%s, a8_block_size=%s, weights_sha256=%s)",
            key,
            ckpt.snapshot,
            ckpt.a8_block_size,
            ckpt.weights_sha256[:16],
        )
    return ckpt


def _get_shared_workspace(
    device: torch.device,
    max_rows: int,
    hidden_size: int,
    intermediate_size: int,
    topk: int,
    local_experts: int,
    a8_block_size: int,
) -> tuple[torch.Tensor, int]:
    """Allocate or reuse one shared ``int32`` GPU workspace across all FITQ 2.0 layers."""
    fitq2_ops = _load_fitq2_ops()
    req_words = int(
        fitq2_ops.fitq2_moe_workspace_size(
            int(max_rows),
            int(hidden_size),
            int(intermediate_size),
            int(topk),
            int(local_experts),
            int(a8_block_size),
        )
    )
    key = (device.type, device.index if device.index is not None else 0)
    prev = _FITQ2_SHARED_WS.get(key)
    if prev is not None and prev[0].numel() >= req_words and prev[1] >= max_rows:
        return prev[0], prev[1]
    alloc_words = max(req_words, prev[0].numel() if prev is not None else 0)
    alloc_rows = max(int(max_rows), prev[1] if prev is not None else 0)
    ws = torch.empty((alloc_words,), dtype=torch.int32, device=device)
    _FITQ2_SHARED_WS[key] = (ws, alloc_rows)
    return ws, alloc_rows


_FUSED_LINEAR_SPLITS: dict[str, tuple[tuple[str, ...], ...]] = {
    ".gate_up_proj": (("w1", "w3"), ("gate_proj", "up_proj"), ("gate", "up")),
    ".fused_wqa_wkv": (("wq_a", "wkv"),),
    ".fused_wkv_wgate": (("wkv", "wgate"),),
    ".qkv_proj": (("q_proj", "k_proj", "v_proj"),),
}

_SINGLE_LINEAR_ALIASES: tuple[tuple[str, str], ...] = (
    (".shared_experts.down_proj", ".shared_experts.w2"),
    (".shared_expert.down_proj", ".shared_expert.w2"),
    (".mlp.down_proj", ".mlp.w2"),
    (".mlp.gate_proj", ".mlp.w1"),
    (".mlp.up_proj", ".mlp.w3"),
)


def _is_wo_a_layer(layer: Any, prefix: str) -> bool:
    clean = prefix.strip(".")
    return (
        clean == "wo_a"
        or clean.endswith(".wo_a")
        or (layer is not None and type(layer).__name__ == "DeepseekV4GroupedWoA")
        or (layer is not None and getattr(layer, "bmm_batch_size", None) is not None)
    )


def _layer_normalized_candidates(ckpt: Any, clean: str) -> list[str]:
    out = [clean]
    m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", clean)
    if m is not None:
        layers_root = ckpt.names["layers"].rstrip(".") + "."
        norm = f"{layers_root}{m.group(1)}.{m.group(2)}"
        if norm != clean:
            out.append(norm)
    return out


def resolve_manifest_tensor_names(ckpt: Any, prefix: str) -> tuple[str, ...] | None:
    """Resolve a vLLM linear module prefix to 1 (or fused tuple of >=2) FITQ 2.0 manifest names.

    Handles both fused manifest tensors (e.g. ``gate_up``) and unfused pairs used in
    real published checkpoints such as ``DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw``:
      * ``*.shared_experts.gate_up_proj`` -> ``(*.shared_experts.w1.weight, *.shared_experts.w3.weight)``
      * ``*.shared_experts.down_proj``    -> ``(*.shared_experts.w2.weight,)``
      * ``*.attn.fused_wqa_wkv``          -> ``(*.attn.wq_a.weight, *.attn.wkv.weight)``
      * ``*.attn.compressor.fused_wkv_wgate`` -> ``(*.compressor.wkv.weight, *.compressor.wgate.weight)``
    """
    tensors = ckpt.tensors
    clean = prefix.strip(".")

    # 1. Direct single-tensor matches (including lm_head -> meta.names["head"])
    bases = _layer_normalized_candidates(ckpt, clean)
    direct: list[str] = []
    for b in bases:
        direct.extend([b, f"{b}.weight"])
    head_name = ckpt.names.get("head", "")
    if clean in ("lm_head", "language_model.lm_head") and head_name:
        direct.append(head_name)
    for cand in direct:
        if cand in tensors:
            return (cand,)

    # 2. Single-tensor alias rewrites (e.g. .shared_experts.down_proj -> .shared_experts.w2)
    for old_sub, new_sub in _SINGLE_LINEAR_ALIASES:
        for b in bases:
            if old_sub in b:
                rewritten = b.replace(old_sub, new_sub)
                for cand in (rewritten, f"{rewritten}.weight"):
                    if cand in tensors:
                        return (cand,)

    # 3. Fused-linear unfused-pair / triple resolution
    for sfx, split_options in _FUSED_LINEAR_SPLITS.items():
        if not clean.endswith(sfx):
            continue
        for b in bases:
            if not b.endswith(sfx):
                continue
            stem = b[: -len(sfx)]
            for parts in split_options:
                resolved: list[str] = []
                for sub in parts:
                    hit = None
                    for cand in (f"{stem}.{sub}", f"{stem}.{sub}.weight"):
                        if cand in tensors:
                            hit = cand
                            break
                    if hit is None:
                        break
                    resolved.append(hit)
                if len(resolved) == len(parts):
                    return tuple(resolved)

    return None


def resolve_manifest_tensor_name(ckpt: Any, prefix: str) -> str | None:
    """Resolve a vLLM module prefix to a single FITQ 2.0 tensor name (or None if unfused/absent)."""
    res = resolve_manifest_tensor_names(ckpt, prefix)
    if res is not None and len(res) == 1:
        return res[0]
    return None


def _concat_sign_words_i32(sign_parts: Sequence[np.ndarray], n_bits_list: Sequence[int]) -> np.ndarray:
    """Bit-exact concatenation of packed LSB-first int32 sign vectors."""
    if all((nb & 31) == 0 for nb in n_bits_list):
        return np.ascontiguousarray(np.concatenate(sign_parts, axis=0), dtype=np.int32)
    total_bits = sum(int(nb) for nb in n_bits_list)
    out_words = (total_bits + 31) // 32
    out = np.zeros((out_words,), dtype="<u4")
    bit_cursor = 0
    for arr, nb in zip(sign_parts, n_bits_list):
        u32 = np.ascontiguousarray(arr).view("<u4").reshape(-1)
        for i in range(int(nb)):
            if (int(u32[i >> 5]) >> (i & 31)) & 1:
                pos = bit_cursor + i
                out[pos >> 5] |= np.uint32(1 << (pos & 31))
        bit_cursor += int(nb)
    return np.ascontiguousarray(out).view(np.int32)


# ---------------------------------------------------------------------------
# Dummy layer builder for vLLM dummy-weight startup / memory profiling
# ---------------------------------------------------------------------------

def _build_dummy_moe_buffers(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    gu_rot_in: int,
    gu_rot_out: int,
    dn_rot_in: int,
    dn_rot_out: int,
    a8_block_size: int,
    device: torch.device,
    code: str = "fq3",
) -> dict[str, Any]:
    loader = _get_loader_mod()
    spec = loader.fitq2_code_spec(code)
    cid = spec.code_id
    W = spec.W
    Kl = int(num_experts)
    D = int(hidden_size)
    I_loc = int(intermediate_size_per_partition)
    gu_words_e = (D // 16) * ((2 * I_loc) // 16) * W
    dn_words_e = (I_loc // 16) * (D // 16) * W
    gu_stride = loader._align_up(gu_words_e, loader.FITQ2_STREAM_WORD_ALIGN)
    dn_stride = loader._align_up(dn_words_e, loader.FITQ2_STREAM_WORD_ALIGN)

    meta_np = np.zeros((Kl, 6), dtype=np.int64)
    for e in range(Kl):
        meta_np[e] = [cid, cid, e * gu_stride, e * dn_stride, e * (2 * I_loc), e * D]

    return {
        "gu_streams": torch.zeros((Kl * gu_stride,), dtype=torch.int32, device=device),
        "dn_streams": torch.zeros((Kl * dn_stride,), dtype=torch.int32, device=device),
        "gu_srow": torch.ones((Kl * 2 * I_loc,), dtype=torch.float32, device=device),
        "dn_srow": torch.ones((Kl * D,), dtype=torch.float32, device=device),
        "gu_out_signs": (
            torch.zeros((Kl, (2 * I_loc + 31) // 32), dtype=torch.int32, device=device)
            if gu_rot_out > 1
            else torch.empty((0,), dtype=torch.int32, device=device)
        ),
        "dn_out_signs": (
            torch.zeros((Kl, (D + 31) // 32), dtype=torch.int32, device=device)
            if dn_rot_out > 1
            else torch.empty((0,), dtype=torch.int32, device=device)
        ),
        "gu_sign_in": (
            torch.zeros(((D + 31) // 32,), dtype=torch.int32, device=device)
            if gu_rot_in > 1
            else torch.empty((0,), dtype=torch.int32, device=device)
        ),
        "dn_sign_in": (
            torch.zeros((Kl, (I_loc + 31) // 32), dtype=torch.int32, device=device)
            if dn_rot_in > 1
            else torch.empty((0,), dtype=torch.int32, device=device)
        ),
        "expert_meta": torch.from_numpy(meta_np).to(device),
        "expert_map": torch.arange(Kl, dtype=torch.int32, device=device),
        "gu_rot_in": int(gu_rot_in),
        "gu_rot_out": int(gu_rot_out),
        "dn_rot_in": int(dn_rot_in),
        "dn_rot_out": int(dn_rot_out),
        "a8_block_size": int(a8_block_size),
        "inter_local": I_loc,
        "num_local_experts": Kl,
        "num_global_experts": Kl,
        "gu_codes_present": (cid,),
        "dn_codes_present": (cid,),
    }


# ---------------------------------------------------------------------------
# Fitq2TP2MoEMethod: pure FITQ 2.0 MoE (all 384 experts, heterogeneous codes)
# ---------------------------------------------------------------------------

class Fitq2TP2MoEMethod(FusedMoEMethodBase):
    """CUDA-Graph-safe FITQ 2.0 TP-sharded FusedMoE method for vLLM 0.35.0.

    Supports pure FITQ 2.0 MoE layers (e.g. all 384 routed experts) with
    heterogeneous per-expert ``code_id`` (1..3 ``fq*`` codes per layer),
    block-128 dynamic INT8 activations, raw FP32 ``s_row``, and shared
    per-device GPU workspace.
    """

    def __init__(
        self,
        moe: FusedMoEConfig,
        layer_idx: int,
        model_dir: str | Path,
        *,
        num_global_experts: int | None = None,
    ) -> None:
        super().__init__(moe)
        self.layer_idx = int(layer_idx)
        self.model_dir = Path(model_dir)
        self._num_global_experts_hint = num_global_experts

        vllm_cfg = get_current_vllm_config()
        self._max_num_batched_tokens = max(
            int(vllm_cfg.scheduler_config.max_num_batched_tokens), 512
        )
        self._is_dummy = vllm_cfg.load_config.load_format == "dummy"

        self.hidden_size = 0
        self.intermediate_size = 0
        self.num_global_experts = 0
        self.num_local_experts = 0
        self.swiglu_limit = 0.0

        self.gu_rot_in = 128
        self.gu_rot_out = 128
        self.dn_rot_in = 128
        self.dn_rot_out = 128
        self.a8_block_size = 128

        self._ws_max_rows = 0
        self._ws: torch.Tensor | None = None

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return None

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ 2.0 MoE requires bfloat16, got {params_dtype}")
        self.num_global_experts = int(
            self._num_global_experts_hint if self._num_global_experts_hint is not None else num_experts
        )
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size_per_partition)
        self.swiglu_limit = float(getattr(layer, "swiglu_limit", 10.0) or 0.0)
        layer.params_dtype = params_dtype

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        t0 = time.perf_counter()
        device = (
            layer.w13_weight.device
            if hasattr(layer, "w13_weight") and layer.w13_weight is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        if self._is_dummy:
            # Respect checkpoint rotation / a8_block_size if manifest is readable
            gu_ri = gu_ro = dn_ri = dn_ro = 128
            a8_bs = 128
            if is_fitq2_model_dir(self.model_dir):
                ckpt = _get_checkpoint(self.model_dir)
                a8_bs = 0 if ckpt.a8_block_size is None else int(ckpt.a8_block_size)
                pairs = ckpt.discover_layer_experts(self.layer_idx)
                if pairs:
                    gu0, dn0 = pairs[min(pairs)]
                    gu_ri = int(ckpt.tensors[gu0]["rot_in"])
                    gu_ro = int(ckpt.tensors[gu0]["rot_out"])
                    dn_ri = int(ckpt.tensors[dn0]["rot_in"])
                    dn_ro = int(ckpt.tensors[dn0]["rot_out"])
            packed_t = _build_dummy_moe_buffers(
                num_experts=self.num_global_experts,
                hidden_size=self.hidden_size,
                intermediate_size_per_partition=self.intermediate_size,
                gu_rot_in=gu_ri,
                gu_rot_out=gu_ro,
                dn_rot_in=dn_ri,
                dn_rot_out=dn_ro,
                a8_block_size=a8_bs,
                device=device,
            )
            pool_mib = (
                packed_t["gu_streams"].nbytes + packed_t["dn_streams"].nbytes
            ) / (1024.0 * 1024.0)
        else:
            ckpt = _get_checkpoint(self.model_dir)
            threads = int(os.environ.get("VLLM_FITQ2_PACK_THREADS", "8"))
            cache_dir = os.environ.get("VLLM_FITQ2_PREPACK_CACHE_DIR", "").strip() or None
            packed = ckpt.pack_moe_layer(
                self.layer_idx,
                tp_rank=tp_rank,
                tp_size=tp_size,
                num_global_experts=self.num_global_experts,
                threads=threads,
                prepack_cache_dir=cache_dir,
            )
            if packed.hidden_size != self.hidden_size:
                raise ValueError(
                    f"layer {self.layer_idx}: FITQ 2.0 hidden_size={packed.hidden_size} "
                    f"!= model hidden_size={self.hidden_size}"
                )
            if packed.inter_local != self.intermediate_size:
                raise ValueError(
                    f"layer {self.layer_idx}: FITQ 2.0 inter_local={packed.inter_local} "
                    f"!= model intermediate_size_per_partition={self.intermediate_size}"
                )
            pool_mib = packed.total_bytes / (1024.0 * 1024.0)
            packed_t = packed.to_torch(device)

        layer.register_buffer("fitq2_gu_streams", packed_t["gu_streams"], persistent=False)
        layer.register_buffer("fitq2_dn_streams", packed_t["dn_streams"], persistent=False)
        layer.register_buffer("fitq2_gu_srow", packed_t["gu_srow"], persistent=False)
        layer.register_buffer("fitq2_dn_srow", packed_t["dn_srow"], persistent=False)
        layer.register_buffer("fitq2_gu_out_signs", packed_t["gu_out_signs"], persistent=False)
        layer.register_buffer("fitq2_dn_out_signs", packed_t["dn_out_signs"], persistent=False)
        layer.register_buffer("fitq2_gu_sign_in", packed_t["gu_sign_in"], persistent=False)
        layer.register_buffer("fitq2_dn_sign_in", packed_t["dn_sign_in"], persistent=False)
        layer.register_buffer("fitq2_expert_meta", packed_t["expert_meta"], persistent=False)
        layer.register_buffer("fitq2_expert_map", packed_t["expert_map"], persistent=False)

        self.gu_rot_in = int(packed_t["gu_rot_in"])
        self.gu_rot_out = int(packed_t["gu_rot_out"])
        self.dn_rot_in = int(packed_t["dn_rot_in"])
        self.dn_rot_out = int(packed_t["dn_rot_out"])
        self.a8_block_size = int(packed_t["a8_block_size"])
        self.num_local_experts = int(packed_t["num_local_experts"])

        ws, ws_rows = _get_shared_workspace(
            device=device,
            max_rows=self._max_num_batched_tokens,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            topk=int(layer.top_k),
            local_experts=self.num_local_experts,
            a8_block_size=self.a8_block_size,
        )
        self._ws = ws
        self._ws_max_rows = ws_rows

        logger.debug(
            "FITQ 2.0 MoE layer %d rank %d/%d: %d/%d experts, gu_codes=%s, dn_codes=%s, "
            "a8_bs=%d, %.1f MiB packed in %.2fs",
            self.layer_idx,
            tp_rank,
            tp_size,
            self.num_local_experts,
            self.num_global_experts,
            packed_t["gu_codes_present"],
            packed_t["dn_codes_present"],
            self.a8_block_size,
            pool_mib,
            time.perf_counter() - t0,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        M = x.shape[0]
        if M == 0:
            return torch.empty_like(x)
        fitq2_ops = _load_fitq2_ops()
        x_bf = (
            x
            if (x.dtype == torch.bfloat16 and x.is_contiguous())
            else x.to(torch.bfloat16).contiguous()
        )
        ids_i32 = (
            topk_ids
            if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
            else topk_ids.to(torch.int32).contiguous()
        )
        w_f = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )

        out = torch.empty_like(x_bf)
        ws = self._ws
        assert ws is not None

        if M <= self._ws_max_rows:
            fitq2_ops.fitq2_moe_fused(
                x_bf,
                ids_i32,
                w_f,
                layer.fitq2_gu_streams,
                layer.fitq2_dn_streams,
                layer.fitq2_gu_srow,
                layer.fitq2_dn_srow,
                layer.fitq2_gu_out_signs,
                layer.fitq2_dn_out_signs,
                layer.fitq2_gu_sign_in,
                layer.fitq2_dn_sign_in,
                layer.fitq2_expert_meta,
                layer.fitq2_expert_map,
                self.gu_rot_in,
                self.gu_rot_out,
                self.dn_rot_in,
                self.dn_rot_out,
                self.a8_block_size,
                self.intermediate_size,
                self.swiglu_limit,
                out,
                ws,
            )
            return out

        step = self._ws_max_rows
        for s0 in range(0, M, step):
            s1 = min(M, s0 + step)
            fitq2_ops.fitq2_moe_fused(
                x_bf[s0:s1],
                ids_i32[s0:s1],
                w_f[s0:s1],
                layer.fitq2_gu_streams,
                layer.fitq2_dn_streams,
                layer.fitq2_gu_srow,
                layer.fitq2_dn_srow,
                layer.fitq2_gu_out_signs,
                layer.fitq2_dn_out_signs,
                layer.fitq2_gu_sign_in,
                layer.fitq2_dn_sign_in,
                layer.fitq2_expert_meta,
                layer.fitq2_expert_map,
                self.gu_rot_in,
                self.gu_rot_out,
                self.dn_rot_in,
                self.dn_rot_out,
                self.a8_block_size,
                self.intermediate_size,
                self.swiglu_limit,
                out[s0:s1],
                ws,
            )
        return out


# ---------------------------------------------------------------------------
# Fitq2LinearMethod: packed (fq0p5..fq6) & plain8 non-MoE linear projections
# ---------------------------------------------------------------------------

class Fitq2LinearMethod(LinearMethodBase):
    """CUDA-Graph-safe FITQ 2.0 LinearMethodBase for single & unfused-pair linear layers.

    Supports two execution modes (``linear_mode``):
      * ``"a8"``: runs ``torch.ops._fitq2_C.fitq2_linear_a8`` directly on quantized weights.
        For unfused pairs with identical ``(code_id, rot_in, rot_out, sign_in, unit, centre)``
        (e.g. DeepSeek-V4.1 ``shared_experts.{w1,w3}``), coalesces streams into ONE launch;
        for unfused pairs with distinct ``sign_in`` (e.g. ``attn.{wq_a,wkv}``), launches each
        sub-projection cleanly and concatenates along output dim ``-1``.
      * ``"bf16"``: dequantizes and unrotates once at load time into ``layer.weight`` (BF16)
        and runs cuBLAS ``F.linear`` — required on SM80 for grouped ``wo_a`` (which reads
        ``layer.weight`` directly) and 2–3x faster on A100 for small ``shared_experts``.
    """

    def __init__(
        self,
        model_dir: str | Path,
        tensor_name: str | Sequence[str],
        *,
        sharding: str = "auto",
        linear_mode: str = "a8",
    ) -> None:
        self.model_dir = Path(model_dir)
        if isinstance(tensor_name, str):
            self.tensor_names: tuple[str, ...] = (str(tensor_name),)
        else:
            names = tuple(str(x) for x in tensor_name)
            if not names:
                raise ValueError("Fitq2LinearMethod requires at least one tensor name")
            self.tensor_names = names
        self.tensor_name: str = self.tensor_names[0]
        self._sharding_spec = str(sharding)
        if linear_mode not in ("a8", "bf16"):
            raise ValueError(f"linear_mode must be 'a8' or 'bf16', got {linear_mode!r}")
        self.linear_mode = str(linear_mode)

        vllm_cfg = get_current_vllm_config()
        self._is_dummy = vllm_cfg.load_config.load_format == "dummy"

        self.input_size = 0
        self.output_size = 0
        self.input_size_per_partition = 0
        self.output_size_per_partition = 0
        self.output_partition_sizes: list[int] = []
        self.resolved_sharding = "none"

        self.code_id = 0
        self.rot_in = 1
        self.rot_out = 1
        self.a8_block_size = 128
        self.unit = 1.0
        self.centre = 0.0
        # Multi-part A8 state (empty when single-part or coalesced into one launch)
        self._part_specs: list[tuple[int, int, int, int, int, int, float, float]] = []
        self._coalesced_parts: bool = False

    def _infer_sharding(self, tp_size: int) -> str:
        if self._sharding_spec != "auto":
            return self._sharding_spec
        if tp_size <= 1:
            return "none"
        in_sharded = self.input_size_per_partition < self.input_size
        out_sharded = self.output_size_per_partition < self.output_size
        if in_sharded and out_sharded:
            raise ValueError(
                f"FITQ 2.0 linear {self.tensor_names!r} cannot be both row- and column-sharded"
            )
        if in_sharded:
            return "row"
        if out_sharded:
            if (
                len(self.tensor_names) == 1
                and len(self.output_partition_sizes) == 2
                and self.output_partition_sizes[0] == self.output_partition_sizes[1]
            ):
                return "col_fused2"
            return "col"
        return "none"

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if params_dtype != torch.bfloat16:
            raise ValueError(f"FITQ 2.0 linear requires bfloat16, got {params_dtype}")
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.input_size_per_partition = int(input_size_per_partition)
        self.output_partition_sizes = [int(x) for x in output_partition_sizes]
        self.output_size_per_partition = sum(self.output_partition_sizes)
        layer.params_dtype = params_dtype

    @staticmethod
    def _bind_bf16_weight(layer: torch.nn.Module, weight_bf16: torch.Tensor) -> None:
        param_cls = getattr(torch.nn, "Parameter", None)
        if param_cls is not None:
            layer.weight = param_cls(weight_bf16, requires_grad=False)
        else:
            layer.register_buffer("weight", weight_bf16, persistent=False)

    def _load_bf16_weight(
        self,
        device: torch.device,
        tp_rank: int,
        tp_size: int,
    ) -> torch.Tensor:
        if self._is_dummy:
            return torch.zeros(
                (self.output_size_per_partition, self.input_size_per_partition),
                dtype=torch.bfloat16,
                device=device,
            )
        loader = _get_loader_mod()
        ckpt = _get_checkpoint(self.model_dir)
        parts_f32: list[np.ndarray] = []
        for tname in self.tensor_names:
            rec = ckpt.tensors[tname]
            if rec["kind"] == "exact":
                arr = ckpt.load_exact(tname)
                w_f32 = loader._decode_exact_raw_to_f32(arr, rec["dtype"], tuple(rec["shape"]))
                if self.resolved_sharding == "col" and tp_size > 1:
                    n_loc = w_f32.shape[0] // tp_size
                    w_f32 = np.ascontiguousarray(w_f32[tp_rank * n_loc : (tp_rank + 1) * n_loc])
                elif self.resolved_sharding == "row" and tp_size > 1:
                    k_loc = w_f32.shape[1] // tp_size
                    w_f32 = np.ascontiguousarray(w_f32[:, tp_rank * k_loc : (tp_rank + 1) * k_loc])
            else:
                loaded = ckpt.load_linear(
                    tname,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    sharding=self.resolved_sharding,
                    tile_plain8=False,
                )
                w_f32 = loader.dequantize_linear_to_fp32(loaded)
            parts_f32.append(w_f32)
        w_full = (
            parts_f32[0]
            if len(parts_f32) == 1
            else np.ascontiguousarray(np.concatenate(parts_f32, axis=0))
        )
        if tuple(w_full.shape) != (self.output_size_per_partition, self.input_size_per_partition):
            raise ValueError(
                f"FITQ 2.0 BF16 linear {self.tensor_names!r}: shape {tuple(w_full.shape)} != "
                f"expected ({self.output_size_per_partition}, {self.input_size_per_partition})"
            )
        return torch.from_numpy(w_full).to(torch.bfloat16).to(device)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        device = torch.device("cuda", torch.cuda.current_device())
        for p in layer.parameters(recurse=False):
            device = p.device
            break
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        self.resolved_sharding = self._infer_sharding(tp_size)
        self._part_specs = []
        self._coalesced_parts = False

        if self.linear_mode == "bf16":
            w_bf16 = self._load_bf16_weight(device, tp_rank, tp_size)
            self._bind_bf16_weight(layer, w_bf16)
            return

        if self._is_dummy:
            loader = _get_loader_mod()
            spec = loader.fitq2_code_spec("plain8")
            K_loc = self.input_size_per_partition
            N_loc = self.output_size_per_partition
            loaded_t = {
                "streams": torch.full(
                    (N_loc, K_loc), 128, dtype=torch.uint8, device=device
                ),
                "s_row": torch.ones((N_loc,), dtype=torch.float32, device=device),
                "sign_in": torch.empty((0,), dtype=torch.int32, device=device),
                "out_signs": torch.empty((0,), dtype=torch.int32, device=device),
                "code_id": spec.code_id,
                "rot_in": 1,
                "rot_out": 1,
                "a8_block_size": 128,
                "unit": 1.0,
                "centre": 128.0,
            }
            self._register_single_a8_buffers(layer, loaded_t)
            return

        ckpt = _get_checkpoint(self.model_dir)
        loaded_parts = [
            ckpt.load_linear(
                tname,
                tp_rank=tp_rank,
                tp_size=tp_size,
                sharding=self.resolved_sharding,
                tile_plain8=False,
            )
            for tname in self.tensor_names
        ]
        tot_n = sum(p.shape_local[0] for p in loaded_parts)
        if tot_n != self.output_size_per_partition or any(
            p.shape_local[1] != self.input_size_per_partition for p in loaded_parts
        ):
            raise ValueError(
                f"FITQ 2.0 linear {self.tensor_names!r}: local shapes "
                f"{[p.shape_local for p in loaded_parts]} != "
                f"expected ({self.output_size_per_partition}, {self.input_size_per_partition})"
            )

        if len(loaded_parts) == 1:
            self._register_single_a8_buffers(layer, loaded_parts[0].to_torch(device))
            return

        # Coalesce multi-part unfused pairs into ONE single fitq2_linear_a8 launch whenever
        # every part shares the same codec, rotations, unit, centre, and input sign_in
        # (e.g. DeepSeek-V4.1 shared_experts.{w1, w3}, both fq4 sharing L{l}.in.ffn.experts.gate_up).
        p0 = loaded_parts[0]
        can_coalesce = all(
            (
                p.kind == p0.kind
                and p.code_id == p0.code_id
                and p.rot_in == p0.rot_in
                and p.rot_out == p0.rot_out
                and p.a8_block_size == p0.a8_block_size
                and float(p.unit) == float(p0.unit)
                and float(p.centre) == float(p0.centre)
                and np.array_equal(p.sign_in_i32, p0.sign_in_i32)
            )
            for p in loaded_parts[1:]
        )
        if can_coalesce:
            if p0.kind == "packed":
                streams_np = np.ascontiguousarray(
                    np.concatenate([p.streams_i32 for p in loaded_parts], axis=1)
                )
            else:
                streams_np = np.ascontiguousarray(
                    np.concatenate([p.q_u8 for p in loaded_parts if p.q_u8 is not None], axis=0)
                )
            srow_np = np.ascontiguousarray(
                np.concatenate([p.s_row_f32 for p in loaded_parts], axis=0)
            )
            if p0.rot_out > 1:
                out_signs_np = _concat_sign_words_i32(
                    [p.out_signs_i32 for p in loaded_parts],
                    [p.shape_local[0] for p in loaded_parts],
                )
            else:
                out_signs_np = np.empty((0,), dtype=np.int32)
            loaded_t = {
                "streams": torch.from_numpy(streams_np).to(device),
                "s_row": torch.from_numpy(srow_np).to(device),
                "sign_in": torch.from_numpy(np.ascontiguousarray(p0.sign_in_i32)).to(device),
                "out_signs": torch.from_numpy(out_signs_np).to(device),
                "code_id": int(p0.code_id),
                "rot_in": int(p0.rot_in),
                "rot_out": int(p0.rot_out),
                "a8_block_size": int(p0.a8_block_size),
                "unit": float(p0.unit),
                "centre": float(p0.centre),
            }
            self._coalesced_parts = True
            self._register_single_a8_buffers(layer, loaded_t)
            return

        # General multi-part path (e.g. attn.{wq_a, wkv} with distinct sign_in vectors)
        self.code_id = int(p0.code_id)
        self.rot_in = int(p0.rot_in)
        self.rot_out = int(p0.rot_out)
        self.a8_block_size = int(p0.a8_block_size)
        self.unit = float(p0.unit)
        self.centre = float(p0.centre)
        for idx, lp in enumerate(loaded_parts):
            pt = lp.to_torch(device)
            layer.register_buffer(f"fitq2_p{idx}_streams", pt["streams"], persistent=False)
            layer.register_buffer(f"fitq2_p{idx}_srow", pt["s_row"], persistent=False)
            layer.register_buffer(f"fitq2_p{idx}_sign_in", pt["sign_in"], persistent=False)
            layer.register_buffer(f"fitq2_p{idx}_out_signs", pt["out_signs"], persistent=False)
            self._part_specs.append(
                (
                    idx,
                    int(lp.shape_local[0]),
                    int(pt["code_id"]),
                    int(pt["rot_in"]),
                    int(pt["rot_out"]),
                    int(pt["a8_block_size"]),
                    float(pt["unit"]),
                    float(pt["centre"]),
                )
            )

    def _register_single_a8_buffers(self, layer: torch.nn.Module, loaded_t: dict[str, Any]) -> None:
        layer.register_buffer("fitq2_streams", loaded_t["streams"], persistent=False)
        layer.register_buffer("fitq2_srow", loaded_t["s_row"], persistent=False)
        layer.register_buffer("fitq2_sign_in", loaded_t["sign_in"], persistent=False)
        layer.register_buffer("fitq2_out_signs", loaded_t["out_signs"], persistent=False)

        self.code_id = int(loaded_t["code_id"])
        self.rot_in = int(loaded_t["rot_in"])
        self.rot_out = int(loaded_t["rot_out"])
        self.a8_block_size = int(loaded_t["a8_block_size"])
        self.unit = float(loaded_t["unit"])
        self.centre = float(loaded_t["centre"])

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        M = x_2d.shape[0]
        out_shape = (*orig_shape[:-1], self.output_size_per_partition)
        if M == 0:
            return torch.empty(out_shape, dtype=torch.bfloat16, device=x.device)

        x_bf = (
            x_2d
            if (x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous())
            else x_2d.to(torch.bfloat16).contiguous()
        )
        if self.linear_mode == "bf16":
            nn_func = getattr(torch.nn, "functional", None)
            if nn_func is not None and hasattr(nn_func, "linear"):
                out_2d = nn_func.linear(x_bf, layer.weight, bias)
            else:
                out_2d = torch.from_numpy(x_bf.numpy() @ layer.weight.numpy().T).to(torch.bfloat16)
                if bias is not None:
                    out_2d.add_(bias)
            return out_2d.reshape(out_shape)

        fitq2_ops = _load_fitq2_ops()
        if not self._part_specs:
            out_2d = torch.empty(
                (M, self.output_size_per_partition), dtype=torch.bfloat16, device=x_bf.device
            )
            fitq2_ops.fitq2_linear_a8(
                x_bf,
                layer.fitq2_streams,
                layer.fitq2_srow,
                layer.fitq2_sign_in,
                layer.fitq2_out_signs,
                self.code_id,
                self.rot_in,
                self.rot_out,
                self.a8_block_size,
                self.unit,
                self.centre,
                out_2d,
            )
        else:
            part_outs: list[torch.Tensor] = []
            for idx, n_i, cid, ri, ro, a8_bs, unit, centre in self._part_specs:
                out_i = torch.empty((M, n_i), dtype=torch.bfloat16, device=x_bf.device)
                fitq2_ops.fitq2_linear_a8(
                    x_bf,
                    getattr(layer, f"fitq2_p{idx}_streams"),
                    getattr(layer, f"fitq2_p{idx}_srow"),
                    getattr(layer, f"fitq2_p{idx}_sign_in"),
                    getattr(layer, f"fitq2_p{idx}_out_signs"),
                    cid,
                    ri,
                    ro,
                    a8_bs,
                    unit,
                    centre,
                    out_i,
                )
                part_outs.append(out_i)
            out_2d = torch.cat(part_outs, dim=-1)

        if bias is not None:
            out_2d.add_(bias)
        return out_2d.reshape(out_shape)


# ---------------------------------------------------------------------------
# Auto-dispatch hooks for vLLM quant_config (coexists with dsv41_fitq_moe.py)
# ---------------------------------------------------------------------------

def maybe_fitq2_moe_method(
    moe: FusedMoEConfig,
    prefix: str,
    model_dir: str | Path | None = None,
) -> FusedMoEMethodBase | None:
    """Return ``Fitq2TP2MoEMethod`` if ``model_dir`` is a FITQ 2.0 checkpoint and
    ``prefix`` names a routed-expert layer present in ``fitq_manifest.json``."""
    m = _MOE_PREFIX_RE.search(prefix)
    if m is None:
        return None
    if model_dir is None:
        vllm_cfg = get_current_vllm_config_or_none()
        if vllm_cfg is None:
            return None
        model_dir = Path(vllm_cfg.model_config.model)
    else:
        model_dir = Path(model_dir)
    if not is_fitq2_model_dir(model_dir):
        return None

    layer_idx = int(m.group(1))
    ckpt = _get_checkpoint(model_dir)
    if not ckpt.discover_layer_experts(layer_idx):
        return None

    return Fitq2TP2MoEMethod(
        moe=moe,
        layer_idx=layer_idx,
        model_dir=model_dir,
        num_global_experts=int(getattr(moe, "num_experts", 0)) or None,
    )


def _resolve_linear_mode(
    prefix: str,
    layer: Any,
    names: tuple[str, ...],
    ckpt: Any,
    explicit_mode: str | None = None,
) -> str:
    mode = (
        explicit_mode
        if explicit_mode is not None
        else os.environ.get("VLLM_FITQ2_LINEAR_MODE", "auto")
    ).strip().lower()
    if mode not in ("auto", "a8", "bf16"):
        raise ValueError(
            f"Invalid VLLM_FITQ2_LINEAR_MODE={mode!r}; expected one of auto, a8, bf16"
        )
    # SM80 grouped wo_a reads layer.weight (BF16) directly rather than calling apply().
    if _is_wo_a_layer(layer, prefix):
        return "bf16"
    # Mixed exact + quantized fused pairs decode cleanly to BF16.
    if any(ckpt.tensors[n].get("kind") == "exact" for n in names):
        return "bf16"
    if mode == "auto":
        if ".shared_experts." in prefix or ".shared_expert." in prefix:
            return "bf16"
        return "a8"
    return mode


def maybe_fitq2_linear_method(
    prefix: str,
    *,
    layer: Any = None,
    sharding: str = "auto",
    linear_mode: str | None = None,
    model_dir: str | Path | None = None,
) -> Fitq2LinearMethod | None:
    """Return ``Fitq2LinearMethod`` if ``model_dir`` is a FITQ 2.0 checkpoint and
    ``prefix`` resolves to 1+ ``packed`` or ``plain8`` linear tensor(s) in the manifest."""
    if model_dir is None:
        vllm_cfg = get_current_vllm_config_or_none()
        if vllm_cfg is None:
            return None
        model_dir = Path(vllm_cfg.model_config.model)
    else:
        model_dir = Path(model_dir)
    if not is_fitq2_model_dir(model_dir):
        return None

    ckpt = _get_checkpoint(model_dir)
    names = resolve_manifest_tensor_names(ckpt, prefix)
    if names is None:
        return None
    kinds = [ckpt.tensors[n].get("kind") for n in names]
    if not any(k in ("packed", "plain8") for k in kinds):
        return None
    eff_mode = _resolve_linear_mode(prefix, layer, names, ckpt, explicit_mode=linear_mode)
    return Fitq2LinearMethod(
        model_dir=model_dir,
        tensor_name=names if len(names) > 1 else names[0],
        sharding=sharding,
        linear_mode=eff_mode,
    )


# ---------------------------------------------------------------------------
# Fitq2Config: vLLM QuantizationConfig registered as "fitq" (container v2)
# ---------------------------------------------------------------------------

class Fitq2Config(_QuantizationConfigBase):
    """vLLM ``QuantizationConfig`` for native FITQ 2.0 checkpoints.

    Activates ONLY when ``config.json`` declares ``quant_method == "fitq"``
    (with ``version`` ``"2.0"`` / ``"2.0-dev"`` and ``tile_order == "input_major"``).
    Legacy FITQ 1.0 checkpoints (``quant_method == "fp8"`` + ``fitq_hybrid_experts``)
    never match this config and remain 100% untouched.
    """

    def __init__(
        self,
        version: str = "2.0",
        tile_order: str = "input_major",
        manifest: str = "fitq_manifest.json",
    ) -> None:
        super().__init__()
        if not str(version).startswith("2"):
            raise ValueError(
                f"Fitq2Config requires FITQ 2.0 ('2.0' or '2.0-dev'), got version={version!r}"
            )
        if tile_order != "input_major":
            raise ValueError(
                f"Fitq2Config requires tile_order='input_major', got {tile_order!r}"
            )
        self.version = str(version)
        self.tile_order = str(tile_order)
        self.manifest = str(manifest)

    def __repr__(self) -> str:
        return (
            f"Fitq2Config(version={self.version!r}, "
            f"tile_order={self.tile_order!r}, manifest={self.manifest!r})"
        )

    @classmethod
    def get_name(cls) -> Any:
        return "fitq"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["fitq_manifest.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Fitq2Config":
        return cls(
            version=str(config.get("version", "2.0")),
            tile_order=str(config.get("tile_order", "input_major")),
            manifest=str(config.get("manifest", "fitq_manifest.json")),
        )

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> Any:
        # Return None (not "fitq") so vLLM's ModelConfig._verify_quantization
        # falls through to quant_cfg["quant_method"] == "fitq" without requiring
        # "fitq" in model.py's hardcoded overrides list. Still reject legacy
        # FITQ 1.0 configs loudly if quant_method == "fitq" with version != 2*.
        if (
            isinstance(hf_quant_cfg, dict)
            and hf_quant_cfg.get("quant_method") == "fitq"
        ):
            ver = str(hf_quant_cfg.get("version", "2.0"))
            if not ver.startswith("2"):
                raise ValueError(
                    f"Legacy FITQ {ver!r} in quantization_config is unsupported by FITQ 2.0"
                )
        return None

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Any:
        if _RoutedExpertsCls is not None and isinstance(layer, _RoutedExpertsCls):
            method = maybe_fitq2_moe_method(layer.moe_config, prefix)
            if method is not None:
                return method
            assert _UnquantizedFusedMoEMethod is not None
            return _UnquantizedFusedMoEMethod(layer.moe_config)
        if _LinearBaseCls is not None and isinstance(layer, _LinearBaseCls):
            method = maybe_fitq2_linear_method(prefix, layer=layer)
            if method is not None:
                return method
            assert _UnquantizedLinearMethod is not None
            return _UnquantizedLinearMethod()
        return None


# ---------------------------------------------------------------------------
# FITQ 2.0 zero-mmap safetensors shard iterator & disk-offloaded Engram bridge
# ---------------------------------------------------------------------------

_FITQ2_ST_TORCH_DTYPES: dict[str, Any] = {}


def _st_torch_dtypes() -> dict[str, Any]:
    if not _FITQ2_ST_TORCH_DTYPES:
        m: dict[str, Any] = {
            "BOOL": getattr(torch, "bool", None),
            "U8": getattr(torch, "uint8", None),
            "I8": getattr(torch, "int8", None),
            "U16": getattr(torch, "uint16", getattr(torch, "int16", None)),
            "I16": getattr(torch, "int16", None),
            "U32": getattr(torch, "uint32", getattr(torch, "int32", None)),
            "I32": getattr(torch, "int32", None),
            "U64": getattr(torch, "uint64", getattr(torch, "int64", None)),
            "I64": getattr(torch, "int64", None),
            "F16": getattr(torch, "float16", None),
            "BF16": getattr(torch, "bfloat16", None),
            "F32": getattr(torch, "float32", None),
            "F64": getattr(torch, "float64", None),
            "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
            "F8_E5M2": getattr(torch, "float8_e5m2", None),
        }
        _FITQ2_ST_TORCH_DTYPES.update({k: v for k, v in m.items() if v is not None})
    return _FITQ2_ST_TORCH_DTYPES


@dataclasses.dataclass(frozen=True)
class Fitq2DiskEngramSpec:
    """Binding descriptor for a FITQ 2.0 ``int8row``, ``packedrow``, or ``exact`` Engram table."""

    tensor_name: str
    kind: str  # "int8row", "packedrow", or "exact"
    rec: dict[str, Any]
    shard_path: str
    scale_loc: tuple[int, int] | None  # (file_offset, nbytes) or None for unscaled exact
    data_loc: tuple[int, int]  # (file_offset, nbytes)
    scale_shard_path: str | None = None
    scale_dtype: str | None = None
    scale_shape: tuple[int, ...] | None = None


def _read_st_header_no_mmap(path: str | Path) -> tuple[dict[str, Any], int]:
    with open(path, "rb") as f:
        hlen_b = f.read(8)
        if len(hlen_b) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (hlen,) = struct.unpack("<Q", hlen_b)
        raw = f.read(hlen)
        if len(raw) != hlen:
            raise ValueError(f"Truncated safetensors metadata in {path}")
    return json.loads(raw.decode("utf-8")), 8 + hlen


def is_fitq2_safetensors_shard(path: str | Path) -> bool:
    """Return True iff ``path`` is a FITQ 2.0 safetensors shard (zero mmap)."""
    try:
        hdr, _ = _read_st_header_no_mmap(path)
    except Exception:
        return False
    meta = hdr.get("__metadata__")
    return (
        isinstance(meta, dict)
        and meta.get("format") == "fitq"
        and meta.get("tile_order") == "input_major"
    )


def _is_engram_table_name(name: str) -> bool:
    return (
        name == "engram.embed.weight"
        or name.endswith(".engram.embed.weight")
        or ".engram.embed." in name
        or ".engram_layer.multi_head_embedding.embedding.weight" in name
    )


def _is_host_offload_table(logical_name: str, rec: dict[str, Any]) -> bool:
    shape = rec.get("shape", ())
    if len(shape) != 2:
        return False
    return _is_engram_table_name(logical_name) or rec.get("role") == "table"


def _dequantize_embedding_to_bf16_tensor(ckpt: Any, logical_name: str) -> torch.Tensor:
    """Stream-dequantize an ``int8row``/``packedrow`` vocab embedding -> BF16 CPU tensor."""
    rec = ckpt.tensors[logical_name]
    num_rows, dim = int(rec["shape"][0]), int(rec["shape"][1])
    out = torch.empty((num_rows, dim), dtype=torch.bfloat16, device="cpu")
    chunk = 4096
    with ckpt.open_table(logical_name) as reader:
        for r0 in range(0, num_rows, chunk):
            r1 = min(num_rows, r0 + chunk)
            vals_f32 = reader.lookup_rows(np.arange(r0, r1, dtype=np.int64), out_dtype=np.float32)
            out[r0:r1].copy_(torch.from_numpy(vals_f32).to(torch.bfloat16))
    return out


def _dequantize_head_to_bf16_tensor(ckpt: Any, logical_name: str) -> torch.Tensor:
    """Dequantize and unrotate a quantized ``head`` (``lm_head``) -> BF16 CPU tensor."""
    loader = _get_loader_mod()
    rec = ckpt.tensors[logical_name]
    if rec["kind"] == "plain8" and int(rec["rot_out"]) == 1:
        num_rows, dim = int(rec["shape"][0]), int(rec["shape"][1])
        rot_in = int(rec["rot_in"])
        s_row = ckpt.read_part_array(logical_name, "s_row", "<f4")
        sign_in = ckpt.load_signs(rec["sign_in"]) if rec["sign_in"] is not None else None
        sp, data_off, _ = ckpt.part_location(logical_name, "u8")
        out = torch.empty((num_rows, dim), dtype=torch.bfloat16, device="cpu")
        chunk = 4096
        buf = np.empty((min(chunk, num_rows), dim), dtype=np.uint8)
        fd = os.open(sp, os.O_RDONLY)
        try:
            for r0 in range(0, num_rows, chunk):
                r1 = min(num_rows, r0 + chunk)
                rc = r1 - r0
                view = buf[:rc]
                loader._pread_full(fd, memoryview(view.reshape(-1)), data_off + r0 * dim)
                vals_f32 = loader.dequantize_plain8_rows_to_fp32(
                    view, s_row[r0:r1], sign_in, rot_in=rot_in
                )
                out[r0:r1].copy_(torch.from_numpy(vals_f32).to(torch.bfloat16))
        finally:
            os.close(fd)
        return out
    loaded = ckpt.load_linear(logical_name, tp_rank=0, tp_size=1, sharding="none")
    w_f32 = loader.dequantize_linear_to_fp32(loaded)
    return torch.from_numpy(w_f32).to(torch.bfloat16)


def iter_fitq2_safetensors_shard(
    path: str | Path,
    *,
    should_skip: Any = None,
    disk_engram_offload: bool = False,
    dequant_head: bool = True,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Zero-mmap iterator over a FITQ 2.0 safetensors shard for vLLM's weight loader.

    * Skips ``__fitq_pad_*``, ``__fitq_shard_pad``, and all FITQ 2.0 quantized
      parts (``packed``, ``plain8``, ``signs``) — except ``role == "head"``
      when ``dequant_head=True`` (unquantized ``ParallelLMHead``) and
      ``role == "embedding"`` (``int8row``/``packedrow`` ``VocabParallelEmbedding``).
    * Yields ``exact`` tensors read via ``os.preadv`` (never mmaps giant shards).
    * For FITQ 2.0 ``int8row``, ``packedrow``, AND ``exact`` (e.g. ``196.6 GB``
      ``F8_E4M3`` or ``126.7 GB`` ``BF16``) Engram tables when
      ``disk_engram_offload=True``, yields 0-row sentinels carrying
      ``_fitq2_engram_table_spec: Fitq2DiskEngramSpec`` (and skips any companion
      ``.scale`` tensor) so ``DiskOffloadEngramTable`` binds ``Fitq2TableReader``
      with near-zero host RAM.
    """
    loader = _get_loader_mod()
    st_path = Path(path).resolve()
    hdr, data_base = _read_st_header_no_mmap(st_path)
    folder = st_path.parent
    ckpt = _get_checkpoint(folder) if is_fitq2_model_dir(folder) else None

    # Map safetensors part key -> (logical_name, record, part_name)
    st_to_logical: dict[str, tuple[str, dict[str, Any], str]] = {}
    companion_scale_skip: set[str] = set()
    if ckpt is not None:
        for tname, rec in ckpt.tensors.items():
            for pn, st_key in rec["parts"].items():
                st_to_logical[st_key] = (tname, rec, pn)
        if disk_engram_offload:
            for tname, rec in ckpt.tensors.items():
                if rec["kind"] == "exact" and _is_host_offload_table(tname, rec):
                    comp = ckpt.find_companion_scale(tname)
                    if comp is not None:
                        companion_scale_skip.add(comp)

    dtypes = _st_torch_dtypes()
    emitted_engram: set[str] = set()
    emitted_decoded: set[str] = set()
    fd = os.open(st_path, os.O_RDONLY)
    try:
        for st_key, meta in hdr.items():
            if st_key == "__metadata__":
                continue
            if st_key == loader.FITQ2_SHARD_PAD or st_key.startswith(loader.FITQ2_PAD_PREFIX):
                continue

            mapped = st_to_logical.get(st_key)
            if mapped is not None:
                logical_name, rec, part_name = mapped
                kind = rec["kind"]
                if logical_name in companion_scale_skip:
                    continue
                if kind == "signs":
                    continue
                if kind in ("packed", "plain8"):
                    if dequant_head and rec.get("role") == "head":
                        if logical_name in emitted_decoded:
                            continue
                        emitted_decoded.add(logical_name)
                        if should_skip is not None and should_skip(logical_name):
                            continue
                        assert ckpt is not None
                        yield logical_name, _dequantize_head_to_bf16_tensor(ckpt, logical_name)
                    continue
                if kind in ("int8row", "packedrow"):
                    if disk_engram_offload and _is_host_offload_table(logical_name, rec):
                        if logical_name in emitted_engram:
                            continue
                        emitted_engram.add(logical_name)
                        assert ckpt is not None
                        data_key = "u8" if kind == "int8row" else "streams"
                        scale_sp, scale_off, scale_nb = ckpt.part_location(logical_name, "scale")
                        data_sp, data_off, data_nb = ckpt.part_location(logical_name, data_key)
                        if scale_sp != data_sp:
                            raise ValueError(
                                f"FITQ 2.0 Engram table {logical_name!r} scale and data shards differ"
                            )
                        spec = Fitq2DiskEngramSpec(
                            tensor_name=logical_name,
                            kind=kind,
                            rec=dict(rec),
                            shard_path=str(data_sp),
                            scale_loc=(scale_off, scale_nb),
                            data_loc=(data_off, data_nb),
                        )
                        dim = int(rec["shape"][1])
                        w_sent = torch.empty((0, dim), dtype=torch.uint8, device="cpu")
                        w_sent._fitq2_engram_table_spec = spec  # type: ignore[attr-defined]
                        yield logical_name, w_sent
                        if logical_name.endswith(".weight"):
                            scale_name = logical_name[: -len(".weight")] + ".scale"
                            s_sent = torch.empty((0, 1), dtype=torch.uint8, device="cpu")
                            s_sent._fitq2_engram_table_spec = spec  # type: ignore[attr-defined]
                            yield scale_name, s_sent
                    elif rec.get("role") == "embedding":
                        if logical_name in emitted_decoded:
                            continue
                        emitted_decoded.add(logical_name)
                        if should_skip is not None and should_skip(logical_name):
                            continue
                        assert ckpt is not None
                        yield logical_name, _dequantize_embedding_to_bf16_tensor(ckpt, logical_name)
                    continue

                # kind == "exact": intercept multi-GB host tables when disk_engram_offload=True
                if disk_engram_offload and _is_host_offload_table(logical_name, rec):
                    if logical_name in emitted_engram:
                        continue
                    emitted_engram.add(logical_name)
                    assert ckpt is not None
                    data_sp, data_off, data_nb = ckpt.part_location(logical_name, "data")
                    comp = ckpt.find_companion_scale(logical_name)
                    scale_loc: tuple[int, int] | None = None
                    scale_sp_str: str | None = None
                    scale_dtype: str | None = None
                    scale_shape: tuple[int, ...] | None = None
                    if comp is not None:
                        srec = ckpt.tensors[comp]
                        scale_sp, s_off, s_nb = ckpt.part_location(comp, "data")
                        scale_loc = (s_off, s_nb)
                        scale_sp_str = str(scale_sp)
                        scale_dtype = str(srec["dtype"])
                        scale_shape = tuple(int(x) for x in srec["shape"])
                    spec = Fitq2DiskEngramSpec(
                        tensor_name=logical_name,
                        kind="exact",
                        rec=dict(rec),
                        shard_path=str(data_sp),
                        scale_loc=scale_loc,
                        data_loc=(data_off, data_nb),
                        scale_shard_path=scale_sp_str,
                        scale_dtype=scale_dtype,
                        scale_shape=scale_shape,
                    )
                    dim = int(rec["shape"][1])
                    w_sent = torch.empty((0, dim), dtype=torch.uint8, device="cpu")
                    w_sent._fitq2_engram_table_spec = spec  # type: ignore[attr-defined]
                    yield logical_name, w_sent
                    if logical_name.endswith(".weight"):
                        scale_name = logical_name[: -len(".weight")] + ".scale"
                        s_sent = torch.empty((0, 1), dtype=torch.uint8, device="cpu")
                        s_sent._fitq2_engram_table_spec = spec  # type: ignore[attr-defined]
                        yield scale_name, s_sent
                    continue

                yield_name = logical_name
            else:
                # Fallback when manifest is absent: skip known FITQ 2.0 part suffixes
                if st_key.endswith((".streams", ".s_row", ".out_signs", ".signs", ".q", ".scales")):
                    continue
                yield_name = st_key

            if should_skip is not None and should_skip(yield_name):
                continue

            dtype_str = meta["dtype"]
            if dtype_str not in dtypes:
                raise ValueError(
                    f"Unsupported FITQ 2.0 exact safetensors dtype {dtype_str!r} for {yield_name}"
                )
            tdtype = dtypes[dtype_str]
            shape = tuple(int(d) for d in meta["shape"])
            s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nbytes = s1 - s0
            raw = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
            if nbytes > 0:
                loader._pread_full(fd, memoryview(raw.numpy()), data_base + s0)
            yield yield_name, raw.view(tdtype).reshape(shape)
    finally:
        os.close(fd)


def create_fitq2_engram_reader(spec: Fitq2DiskEngramSpec) -> Any:
    """Instantiate a ``Fitq2TableReader`` from a ``Fitq2DiskEngramSpec``."""
    loader = _get_loader_mod()
    return loader.Fitq2TableReader(
        name=spec.tensor_name,
        rec=spec.rec,
        shard_path=Path(spec.shard_path),
        scale_loc=spec.scale_loc,
        data_loc=spec.data_loc,
        scale_shard_path=(
            Path(spec.scale_shard_path) if spec.scale_shard_path is not None else None
        ),
        scale_dtype=spec.scale_dtype,
        scale_shape=spec.scale_shape,
    )


def stage_fitq2_engram_layer(
    table: Any,
    engram: Any,
    unique_ids_np: np.ndarray,
    row_map: torch.Tensor,
    num_tokens: int,
    num_tokens_after_padding: int,
    part_n_hash_cols: int,
) -> None:
    """Read and dequantize unique FITQ 2.0 ``int8row``/``packedrow`` rows into ``engram.staged_rows``."""
    out = engram.staged_rows[:num_tokens]
    num_unique = int(unique_ids_np.size)
    if num_unique == 0:
        out.zero_()
    else:
        reader = table._fitq2_reader
        assert reader is not None
        vals_f32 = reader.lookup_rows(unique_ids_np, out_dtype=np.float32)
        dim = vals_f32.shape[1]
        num_rows = num_tokens * part_n_hash_cols
        rm = row_map[:num_rows].to(torch.int64)
        valid = rm >= 0
        gathered = np.zeros((num_rows, dim), dtype=np.float32)
        if bool(valid.any()):
            rm_np = rm.numpy()
            v_np = valid.numpy()
            gathered[v_np] = vals_f32[rm_np[v_np]]
        staged_cpu = torch.from_numpy(gathered).to(out.dtype).view(
            num_tokens, part_n_hash_cols, dim
        )
        out.copy_(staged_cpu, non_blocking=(out.device.type == "cuda"))
    if num_tokens_after_padding > num_tokens:
        engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()
