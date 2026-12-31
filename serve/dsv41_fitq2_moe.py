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
  - ``VLLM_FITQ2_MOE_STAGE_MAJOR``: ``1`` (default) repacks MoE weights in-place at load time
    into CTA-stage-contiguous ``(kt0, kt1)``-interleaved ``stage_major`` layout (0-ULP bit-exact,
    ~8 MiB temp scratch, ~0.2s total across 43L); ``0`` keeps ``input_major`` for A/B comparison
  - ``VLLM_FITQ2_MOE_DSV41_ICACHE``: ``1`` (default) uses specialized 5-code DSv4.1 L1-Icache
    MoE kernels (``fq1p5..fq3``) when all layer experts fall within codes ``4..8``
  - ``VLLM_FITQ2_LINEAR_STAGE_MAJOR``: ``1`` (default) repacks packed dense linears (``wo_b``,
    ``wq_b``) and packed grouped ``wo_a`` in-place at load time into CTA-stage-contiguous
    ``(kt0, kt1)``-interleaved ``stage_major`` layout (0-ULP bit-exact, 0 B permanent extra VRAM);
    ``0`` keeps ``input_major`` for A/B comparison
"""
from __future__ import annotations

import dataclasses
import gc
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

try:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase as _QuantizeMethodBaseCls,
    )
except ImportError:
    class _QuantizeMethodBaseCls:  # type: ignore[no-redef]
        pass

try:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead as _ParallelLMHeadCls,
        VocabParallelEmbedding as _VocabParallelEmbeddingCls,
    )
except ImportError:
    _ParallelLMHeadCls = None  # type: ignore[assignment]
    _VocabParallelEmbeddingCls = None  # type: ignore[assignment]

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
_FITQ2_OPS_SUPPORTS_MAX_W: dict[int, bool] = {}
_FITQ2_CKPT_CACHE: dict[str, Any] = {}
_FITQ2_DETECT_CACHE: dict[str, bool] = {}
_FITQ2_SHARED_WS: dict[tuple[str, int], tuple[torch.Tensor, int]] = {}
_PENDING_LOAD_METHODS: dict[str, set[int]] = {}

_MOE_PREFIX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.experts$")
_FITQ2_ALLOWED_LOAD_FORMATS: frozenset[str] = frozenset({"auto", "safetensors", "dummy"})
_PLAIN8_CODE_ID = 15
_KNOB_FORCE_GENERAL = 0


def set_fitq2_ops_for_testing(ops: Any) -> None:
    """Inject a custom or mock ``_fitq2_C`` ops namespace for unit testing."""
    global _FITQ2_OPS
    _FITQ2_OPS = ops
    _FITQ2_OPS_SUPPORTS_MAX_W.clear()


def _linear_stage_major_enabled() -> bool:
    return (
        os.environ.get("VLLM_FITQ2_LINEAR_STAGE_MAJOR", "1").strip().lower()
        not in ("", "0", "false", "off")
    )


def _is_canonical_code_centre(code_id: int, centre: float) -> bool:
    try:
        spec = _get_loader_mod().fitq2_code_spec(int(code_id))
        return float(np.float32(centre)) == float(np.float32(spec.centre))
    except Exception:
        return False


def _can_repack_linear_stage_major(
    streams: torch.Tensor,
    *,
    code_id: int,
    n_loc: int,
    k_loc: int,
    rot_in: int,
    rot_out: int,
    a8_block_size: int,
    centre: float,
    grouped_wo_a: bool = False,
) -> Any | None:
    """Return ``fitq2_ops`` iff this packed linear/wo_a tensor is eligible for Wave E1 stage_major repack."""
    if not _linear_stage_major_enabled():
        return None
    if int(code_id) < 0 or int(code_id) >= _PLAIN8_CODE_ID:
        return None
    if not bool(getattr(streams, "is_cuda", False)) or (int(streams.data_ptr()) & 15) != 0:
        return None
    if int(a8_block_size) != 128:
        return None
    if int(n_loc) < 128 or (int(n_loc) % 128) != 0 or int(k_loc) < 128 or (int(k_loc) % 128) != 0:
        return None
    if (
        int(rot_in) <= 0
        or (int(rot_in) & (int(rot_in) - 1)) != 0
        or int(rot_in) > 4096
        or (int(k_loc) % int(rot_in)) != 0
    ):
        return None
    if (
        int(rot_out) <= 0
        or (int(rot_out) & (int(rot_out) - 1)) != 0
        or int(rot_out) > 128
        or (int(n_loc) % int(rot_out)) != 0
    ):
        return None
    if not _is_canonical_code_centre(int(code_id), float(centre)):
        return None
    try:
        fitq2_ops = _load_fitq2_ops()
    except Exception:
        return None
    if not (
        hasattr(fitq2_ops, "fitq2_repack_linear_stage_major")
        and hasattr(fitq2_ops, "fitq2_linear_a8_ex")
        and hasattr(fitq2_ops, "fitq2_linear_prefill_a8_ex")
    ):
        return None
    if grouped_wo_a and not hasattr(fitq2_ops, "fitq2_grouped_woa_a8_ex"):
        return None
    if hasattr(fitq2_ops, "fitq2_moe_debug_knob"):
        try:
            if int(fitq2_ops.fitq2_moe_debug_knob(_KNOB_FORCE_GENERAL, -1)) != 0:
                return None
        except Exception:
            pass
    return fitq2_ops


def _compute_layer_max_w(
    gu_codes: Sequence[int],
    dn_codes: Sequence[int],
) -> int:
    """Compute widest FITQ 2.0 tile word count ``W`` across a layer's experts (48 for plain8/fallback)."""
    all_codes = tuple(gu_codes) + tuple(dn_codes)
    if not all_codes:
        return 48
    loader = _get_loader_mod()
    max_w = 0
    for cid in all_codes:
        c = int(cid)
        if c == _PLAIN8_CODE_ID:
            return 48
        w = int(loader.fitq2_code_words(c))
        if w <= 0:
            return 48
        if w > max_w:
            max_w = w
    return max_w if max_w > 0 else 48


def _fitq2_moe_supports_max_w(fitq2_ops: Any) -> bool:
    """Check (cached) whether ``fitq2_ops.fitq2_moe_fused`` accepts the optional 23rd ``max_w`` arg."""
    key = id(fitq2_ops)
    cached = _FITQ2_OPS_SUPPORTS_MAX_W.get(key)
    if cached is not None:
        return cached
    fn = getattr(fitq2_ops, "fitq2_moe_fused", None)
    supported = False
    if fn is not None:
        for obj in (fn, getattr(fn, "default", None)):
            schema = getattr(obj, "_schema", None)
            if schema is not None:
                args = getattr(schema, "arguments", None)
                if args is not None:
                    supported = any(getattr(a, "name", "") == "max_w" for a in args) or len(args) >= 23
                    break
    _FITQ2_OPS_SUPPORTS_MAX_W[key] = supported
    return supported


def release_fitq2_checkpoint_cache(
    model_dir: str | Path | None = None,
    *,
    detach_open_tables: bool = True,
    run_gc: bool = False,
) -> int:
    """Release heavy FITQ 2.0 manifest/header dicts from host RAM after model load.

    When ``detach_open_tables=True`` (default), any ``Fitq2TableReader`` already bound to
    ``DiskOffloadEngramTable._fitq2_reader`` is detached before clearing so live Engram
    disk readers remain open and intact.
    """
    if model_dir is not None:
        key = str(Path(model_dir).resolve())
        keys = [key] if key in _FITQ2_CKPT_CACHE else []
    else:
        keys = list(_FITQ2_CKPT_CACHE.keys())
    released = 0
    for key in keys:
        ckpt = _FITQ2_CKPT_CACHE.pop(key, None)
        _PENDING_LOAD_METHODS.pop(key, None)
        if ckpt is None:
            continue
        try:
            if hasattr(ckpt, "release_manifest_cache"):
                ckpt.release_manifest_cache(detach_tables=detach_open_tables)
            elif not detach_open_tables:
                ckpt.close()
        except Exception:
            pass
        released += 1
    if released and run_gc:
        gc.collect()
    return released


def _register_pending_load_method(model_dir: str | Path, method: Any) -> None:
    key = str(Path(model_dir).resolve())
    _PENDING_LOAD_METHODS.setdefault(key, set()).add(id(method))


def _mark_load_method_done(model_dir: str | Path, method: Any) -> None:
    key = str(Path(model_dir).resolve())
    pending = _PENDING_LOAD_METHODS.get(key)
    if pending is None:
        return
    pending.discard(id(method))
    if not pending:
        _PENDING_LOAD_METHODS.pop(key, None)
        if os.environ.get("VLLM_FITQ2_RELEASE_CACHE_AFTER_LOAD", "1").strip() != "0":
            release_fitq2_checkpoint_cache(key, detach_open_tables=True, run_gc=False)


def validate_fitq2_load_config(vllm_cfg: Any = None) -> None:
    """Fail fast if incompatible ``--load-format`` or ``enable_multithread_load`` is active.

    FITQ 2.0 zero-mmap safetensors handling patches ``safetensors_weights_iterator``;
    alternative loaders (``fastsafetensors``, ``runai_streamer``, ``instanttensor``,
    ``pt``, ``npcache``) or ``enable_multithread_load=True`` bypass it and would try to
    mmap giant Engram shards or load raw ``.streams`` keys directly.
    """
    if vllm_cfg is None:
        vllm_cfg = get_current_vllm_config_or_none()
    if vllm_cfg is None:
        return
    load_cfg = getattr(vllm_cfg, "load_config", None)
    if load_cfg is None:
        return
    raw_fmt = getattr(load_cfg, "load_format", "auto")
    load_fmt = str(raw_fmt if raw_fmt is not None else "auto").strip().lower()
    if load_fmt not in _FITQ2_ALLOWED_LOAD_FORMATS:
        raise ValueError(
            f"FITQ 2.0 checkpoints require --load-format in "
            f"{sorted(_FITQ2_ALLOWED_LOAD_FORMATS)}, got load_format={raw_fmt!r}; "
            "fastsafetensors / runai_streamer / pt / npcache bypass FITQ 2.0 zero-mmap "
            "shard handling and are unsupported."
        )
    extra_cfg = getattr(load_cfg, "model_loader_extra_config", None)
    if isinstance(extra_cfg, dict) and bool(extra_cfg.get("enable_multithread_load", False)):
        raise ValueError(
            "FITQ 2.0 checkpoints do not support "
            "model_loader_extra_config.enable_multithread_load=True (bypasses FITQ 2.0 "
            "safetensors shard handling); use VLLM_FITQ2_PACK_THREADS for parallel MoE packing."
        )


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
    _PENDING_LOAD_METHODS.clear()
    _FITQ2_OPS_SUPPORTS_MAX_W.clear()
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


def _try_get_vllm_workspace_manager(device: torch.device) -> Any | None:
    """Return vLLM's active ``WorkspaceManager`` for ``device`` when aliasing is enabled."""
    if os.environ.get("VLLM_FITQ2_SHARE_WORKSPACE", "1").strip() == "0":
        return None
    if device.type != "cuda":
        return None
    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )
    except Exception:
        return None
    if not is_workspace_manager_initialized():
        return None
    try:
        wm = current_workspace_manager()
    except Exception:
        return None
    wm_dev = getattr(wm, "_device", None)
    if wm_dev is not None:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        wm_idx = wm_dev.index if wm_dev.index is not None else dev_idx
        if wm_dev.type != device.type or wm_idx != dev_idx:
            return None
    return wm


def _workspace_manager_can_fit(wm: Any, req_bytes: int) -> bool:
    """Return True if ``wm`` is unlocked (can grow) or already holds at least ``req_bytes``."""
    try:
        if not wm.is_locked():
            return True
        ws_id = wm._get_workspace_id()
        cur_ws = wm._current_workspaces[ws_id]
        return int(wm._workspace_size_bytes(cur_ws)) >= int(req_bytes)
    except Exception:
        return False


def _get_shared_workspace(
    device: torch.device,
    max_rows: int,
    hidden_size: int,
    intermediate_size: int,
    topk: int,
    local_experts: int,
    a8_block_size: int,
    *,
    req_words: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Allocate or reuse one shared ``int32`` GPU workspace across all FITQ 2.0 layers."""
    if req_words is None:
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


def _get_num_hidden_layers(ckpt: Any, num_hidden_layers: int | None = None) -> int:
    """Resolve main backbone decoder layer count (e.g. 40 for DeepSeek-V4.1)."""
    if num_hidden_layers is not None and int(num_hidden_layers) > 0:
        return int(num_hidden_layers)
    vllm_cfg = get_current_vllm_config_or_none()
    if vllm_cfg is not None:
        mc = getattr(vllm_cfg, "model_config", None)
        hf_cfg = getattr(mc, "hf_config", None) if mc is not None else None
        if hf_cfg is not None:
            for obj in (hf_cfg, getattr(hf_cfg, "text_config", None)):
                nhl = getattr(obj, "num_hidden_layers", None) if obj is not None else None
                if isinstance(nhl, int) and nhl > 0:
                    return nhl
    if hasattr(ckpt, "num_main_layers"):
        n = int(ckpt.num_main_layers())
        if n > 0:
            return n
    return 0


def _layer_normalized_candidates(
    ckpt: Any,
    clean: str,
    *,
    num_hidden_layers: int | None = None,
) -> list[str]:
    out = [clean]
    m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", clean)
    if m is not None:
        layer_idx = int(m.group(1))
        rest = m.group(2)
        layers_root = ckpt.names["layers"].rstrip(".") + "."
        norm = f"{layers_root}{layer_idx}.{rest}"
        if norm not in out:
            out.append(norm)
        nhl = _get_num_hidden_layers(ckpt, num_hidden_layers)
        if nhl > 0 and layer_idx >= nhl:
            stage = layer_idx - nhl
            for mtp_cand in (f"mtp.{stage}.{rest}", f"mtp.layers.{stage}.{rest}"):
                if mtp_cand not in out:
                    out.append(mtp_cand)
    return out


def resolve_manifest_tensor_names(
    ckpt: Any,
    prefix: str,
    *,
    num_hidden_layers: int | None = None,
) -> tuple[str, ...] | None:
    """Resolve a vLLM linear module prefix to 1 (or fused tuple of >=2) FITQ 2.0 manifest names.

    Handles backbone layers, unfused pairs, AND DSpark/MTP prefixes:
      * ``*.shared_experts.gate_up_proj`` -> ``(*.shared_experts.w1.weight, *.shared_experts.w3.weight)``
      * ``*.shared_experts.down_proj``    -> ``(*.shared_experts.w2.weight,)``
      * ``*.attn.fused_wqa_wkv``          -> ``(*.attn.wq_a.weight, *.attn.wkv.weight)``
      * ``*.attn.compressor.fused_wkv_wgate`` -> ``(*.compressor.wkv.weight, *.compressor.wgate.weight)``
      * ``model.layers.{40+s}.*``         -> ``mtp.{s}.*`` (and ``mtp.layers.{s}.*``)
      * ``model.main_proj``               -> ``mtp.0.main_proj.weight``
      * ``model.context_wkv_proj``        -> ``(mtp.0.attn.wkv.weight, mtp.1.attn.wkv.weight, ...)``
    """
    tensors = ckpt.tensors
    clean = prefix.strip(".")

    # 0. DSpark / MTP top-level projections (main_proj, context_wkv_proj, markov/confidence heads)
    if clean in ("main_proj", "model.main_proj"):
        for cand in (
            "mtp.0.main_proj.weight",
            "mtp.0.main_proj",
            "mtp.layers.0.main_proj.weight",
            "mtp.layers.0.main_proj",
        ):
            if cand in tensors:
                return (cand,)
    if clean in ("context_wkv_proj", "model.context_wkv_proj"):
        stages = ckpt.list_mtp_stages() if hasattr(ckpt, "list_mtp_stages") else []
        if stages:
            wkv_parts: list[str] = []
            for st in stages:
                hit = None
                for cand in (
                    f"mtp.{st}.attn.wkv.weight",
                    f"mtp.{st}.attn.wkv",
                    f"mtp.layers.{st}.attn.wkv.weight",
                    f"mtp.layers.{st}.attn.wkv",
                ):
                    if cand in tensors:
                        hit = cand
                        break
                if hit is None:
                    wkv_parts = []
                    break
                wkv_parts.append(hit)
            if wkv_parts:
                return tuple(wkv_parts)
    if clean in (
        "markov_head.markov_w1",
        "model.markov_head.markov_w1",
        "markov_head.markov_w2",
        "model.markov_head.markov_w2",
        "confidence_head.proj",
        "model.confidence_head.proj",
    ):
        stages = ckpt.list_mtp_stages() if hasattr(ckpt, "list_mtp_stages") else []
        if stages:
            last_st = stages[-1]
            if clean.endswith("markov_w1"):
                tails = ("markov_head.embed.weight", "markov_head.markov_w1.weight")
            elif clean.endswith("markov_w2"):
                tails = ("markov_head.head.weight", "markov_head.markov_w2.weight")
            else:
                tails = ("confidence_head.proj.weight",)
            for tail in tails:
                for cand in (f"mtp.{last_st}.{tail}", f"mtp.layers.{last_st}.{tail}"):
                    if cand in tensors:
                        return (cand,)

    # 1. Direct single-tensor matches (including lm_head -> meta.names["head"])
    bases = _layer_normalized_candidates(ckpt, clean, num_hidden_layers=num_hidden_layers)
    direct: list[str] = []
    for b in bases:
        direct.extend([b, f"{b}.weight"])
    head_name = ckpt.names.get("head", "")
    if (clean in ("lm_head", "language_model.lm_head") or clean.endswith(".lm_head")) and head_name:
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


def resolve_manifest_tensor_name(
    ckpt: Any,
    prefix: str,
    *,
    num_hidden_layers: int | None = None,
) -> str | None:
    """Resolve a vLLM module prefix to a single FITQ 2.0 tensor name (or None if unfused/absent)."""
    res = resolve_manifest_tensor_names(ckpt, prefix, num_hidden_layers=num_hidden_layers)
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
        mtp_stage: int | None = None,
    ) -> None:
        super().__init__(moe)
        self.layer_idx = int(layer_idx)
        self.mtp_stage: int | None = None if mtp_stage is None else int(mtp_stage)
        self.model_dir = Path(model_dir)
        self._num_global_experts_hint = num_global_experts

        vllm_cfg = get_current_vllm_config()
        validate_fitq2_load_config(vllm_cfg)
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
        self._has_plain8_experts = False
        self._max_w = 48
        self._stage_major = False
        self._dsv41_5code = False
        self._can_use_waved_ex = False

        self._ws_max_rows = 0
        self._ws_topk = 0
        self._ws_req_words = 0
        self._ws_words_by_m: dict[int, int] = {}
        self._use_vllm_workspace = False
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
        _register_pending_load_method(self.model_dir, self)

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        t0 = time.perf_counter()
        try:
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
                    pairs = (
                        ckpt.discover_mtp_experts(self.mtp_stage)
                        if self.mtp_stage is not None
                        else ckpt.discover_layer_experts(self.layer_idx)
                    )
                    if pairs:
                        spec0 = pairs[min(pairs)]
                        gu0, dn0 = spec0[0], spec0[-1]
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
                if self.mtp_stage is not None:
                    packed = ckpt.pack_mtp_moe_layer(
                        self.mtp_stage,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        num_global_experts=self.num_global_experts,
                        threads=threads,
                        prepack_cache_dir=cache_dir,
                        virtual_layer_idx=self.layer_idx,
                    )
                else:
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
            self._max_w = _compute_layer_max_w(
                packed_t["gu_codes_present"], packed_t["dn_codes_present"]
            )
            self._has_plain8_experts = (
                _PLAIN8_CODE_ID in packed_t["gu_codes_present"]
                or _PLAIN8_CODE_ID in packed_t["dn_codes_present"]
            )
            self._force_plain8_general = (
                self._has_plain8_experts
                and os.environ.get("FITQ2_FORCE_PLAIN8_GENERAL", "0").strip() not in ("", "0", "false", "off")
            )
            if self._force_plain8_general:
                logger.warning_once(
                    "FITQ 2.0 MoE layer %d contains plain8 (code_id=15) experts; "
                    "FITQ2_FORCE_PLAIN8_GENERAL=1 routing through _fitq2_C general path",
                    self.layer_idx,
                )

            fitq2_ops = _load_fitq2_ops()
            self._ws_topk = int(layer.top_k)

            # Wave D: 5-code DSv4.1 L1-Icache dispatch (codes 4..8: fq1p5..fq3) and in-place
            # load-time stage_major repack (zero checkpoint change, <=8.4 MiB temp scratch).
            all_codes = tuple(packed_t["gu_codes_present"]) + tuple(packed_t["dn_codes_present"])
            want_dsv41_icache = (
                os.environ.get("VLLM_FITQ2_MOE_DSV41_ICACHE", "1").strip().lower()
                not in ("", "0", "false", "off")
            )
            self._dsv41_5code = (
                bool(all_codes)
                and all(4 <= int(c) <= 8 for c in all_codes)
                and want_dsv41_icache
            )
            def _is_pow2(v: int) -> bool:
                return v > 0 and (v & (v - 1)) == 0

            force_gen_active = False
            if (
                hasattr(fitq2_ops, "fitq2_moe_fused_ex")
                and bool(getattr(layer.fitq2_gu_streams, "is_cuda", False))
                and hasattr(fitq2_ops, "fitq2_moe_debug_knob")
            ):
                try:
                    force_gen_active = int(fitq2_ops.fitq2_moe_debug_knob(_KNOB_FORCE_GENERAL, -1)) != 0
                except Exception:
                    force_gen_active = False

            fast2_ok = (
                not self._force_plain8_general
                and not force_gen_active
                and bool(getattr(layer.fitq2_gu_streams, "is_cuda", False))
                and bool(getattr(layer.fitq2_dn_streams, "is_cuda", False))
                and (layer.fitq2_gu_streams.data_ptr() & 15) == 0
                and (layer.fitq2_dn_streams.data_ptr() & 15) == 0
                and self.hidden_size >= 256
                and (self.hidden_size % 256) == 0
                and self.intermediate_size >= 128
                and (self.intermediate_size % 128) == 0
                and self.a8_block_size == 128
                and 1 <= self._ws_topk <= 64
                and 1 <= self.num_local_experts <= 4096
                and self.num_global_experts >= 1
                and _is_pow2(self.gu_rot_in)
                and self.gu_rot_in <= 4096
                and (self.hidden_size % self.gu_rot_in) == 0
                and _is_pow2(self.gu_rot_out)
                and self.gu_rot_out <= 128
                and (self.intermediate_size % self.gu_rot_out) == 0
                and _is_pow2(self.dn_rot_in)
                and self.dn_rot_in <= 4096
                and (self.intermediate_size % self.dn_rot_in) == 0
                and _is_pow2(self.dn_rot_out)
                and self.dn_rot_out <= 128
                and (self.hidden_size % self.dn_rot_out) == 0
                and (self.gu_rot_in <= 128 or self.hidden_size * 4 <= 48 * 1024)
                and (self.dn_rot_in <= 128 or self.intermediate_size * 4 <= 48 * 1024)
                and (self.gu_rot_in <= 1 or layer.fitq2_gu_sign_in.numel() > 0)
                and (self.gu_rot_out <= 1 or layer.fitq2_gu_out_signs.numel() > 0)
                and (self.dn_rot_in <= 1 or layer.fitq2_dn_sign_in.numel() > 0)
                and (self.dn_rot_out <= 1 or layer.fitq2_dn_out_signs.numel() > 0)
            )
            self._can_use_waved_ex = fast2_ok and hasattr(fitq2_ops, "fitq2_moe_fused_ex")
            want_stage_major = (
                os.environ.get("VLLM_FITQ2_MOE_STAGE_MAJOR", "1").strip().lower()
                not in ("", "0", "false", "off")
            )
            if (
                want_stage_major
                and self._can_use_waved_ex
                and hasattr(fitq2_ops, "fitq2_repack_moe_stage_major")
            ):
                fitq2_ops.fitq2_repack_moe_stage_major(
                    layer.fitq2_gu_streams,
                    layer.fitq2_dn_streams,
                    layer.fitq2_expert_meta,
                    int(self.hidden_size),
                    int(self.intermediate_size),
                )
                self._stage_major = True
                logger.info_once(
                    "FITQ 2.0 MoE Wave D stage_major repack enabled (VLLM_FITQ2_MOE_STAGE_MAJOR=1, "
                    "dsv41_5code=%s, 0-ULP bit-exact)",
                    self._dsv41_5code,
                )
            else:
                self._stage_major = False

            req_words = int(
                fitq2_ops.fitq2_moe_workspace_size(
                    int(self._max_num_batched_tokens),
                    int(self.hidden_size),
                    int(self.intermediate_size),
                    int(self._ws_topk),
                    int(self.num_local_experts),
                    int(self.a8_block_size),
                )
            )
            self._ws_req_words = req_words
            self._ws_words_by_m.clear()
            wm = _try_get_vllm_workspace_manager(device)
            if wm is not None and _workspace_manager_can_fit(wm, req_words * 4):
                # Reserve peak prefill capacity before lock_workspace() without retaining
                # a persistent tensor reference (so later WorkspaceManager growth frees
                # the old buffer cleanly and reclaims the entire standalone workspace).
                if not wm.is_locked():
                    wm.get_simultaneous(((req_words,), torch.int32))
                self._ws = None
                self._ws_max_rows = int(self._max_num_batched_tokens)
                self._use_vllm_workspace = True
                logger.info_once(
                    "FITQ 2.0 MoE workspace aliased into vLLM WorkspaceManager "
                    "(%.2f MiB peak; VLLM_FITQ2_SHARE_WORKSPACE=1)",
                    (req_words * 4) / (1024.0 * 1024.0),
                )
            else:
                ws, ws_rows = _get_shared_workspace(
                    device=device,
                    max_rows=self._max_num_batched_tokens,
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size,
                    topk=int(layer.top_k),
                    local_experts=self.num_local_experts,
                    a8_block_size=self.a8_block_size,
                    req_words=req_words,
                )
                self._ws = ws
                self._ws_max_rows = ws_rows
                self._use_vllm_workspace = False

            logger.debug(
                "FITQ 2.0 MoE layer %d%s rank %d/%d: %d/%d experts, gu_codes=%s, dn_codes=%s, "
                "max_w=%d, a8_bs=%d, %.1f MiB packed in %.2fs",
                self.layer_idx,
                f" (mtp.{self.mtp_stage})" if self.mtp_stage is not None else "",
                tp_rank,
                tp_size,
                self.num_local_experts,
                self.num_global_experts,
                packed_t["gu_codes_present"],
                packed_t["dn_codes_present"],
                self._max_w,
                self.a8_block_size,
                pool_mib,
                time.perf_counter() - t0,
            )
        finally:
            _mark_load_method_done(self.model_dir, self)

    def _launch_moe_fused(
        self,
        fitq2_ops: Any,
        layer: RoutedExperts,
        x_slice: torch.Tensor,
        ids_slice: torch.Tensor,
        w_slice: torch.Tensor,
        out_slice: torch.Tensor,
        ws: torch.Tensor,
    ) -> None:
        base_args = (
            x_slice,
            ids_slice,
            w_slice,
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
            out_slice,
            ws,
        )
        call_args = (
            (*base_args, self._max_w)
            if _fitq2_moe_supports_max_w(fitq2_ops)
            else base_args
        )
        if getattr(self, "_force_plain8_general", False) and hasattr(fitq2_ops, "fitq2_moe_debug_knob"):
            prev = int(fitq2_ops.fitq2_moe_debug_knob(_KNOB_FORCE_GENERAL, 1))
            try:
                fitq2_ops.fitq2_moe_fused(*call_args)
            finally:
                fitq2_ops.fitq2_moe_debug_knob(_KNOB_FORCE_GENERAL, prev)
            return

        # Wave D: stage_major layout (0-ULP bit-exact, beats TR=64 input_major even at M=2048).
        if getattr(self, "_stage_major", False):
            fitq2_ops.fitq2_moe_fused_ex(
                *base_args,
                self._max_w,
                1,
                1 if getattr(self, "_dsv41_5code", False) else 0,
            )
            return

        # Track 3 Kernel C2: dispatch very large MoE prefill batches (M >= 2048) to TR=64
        # (measured +2-5% at M=2048 on A100; TR=32 stays faster for M <= 1024).
        m_cur = int(x_slice.shape[0])
        if (
            m_cur >= 2048
            and os.environ.get("VLLM_FITQ2_MOE_PREFILL_TR64", "1").strip() != "0"
            and hasattr(fitq2_ops, "fitq2_moe_prefill_a8")
            and self.a8_block_size == 128
            and x_slice.is_cuda
        ):
            fitq2_ops.fitq2_moe_prefill_a8(*call_args)
            return

        # Wave D fallback when VLLM_FITQ2_MOE_STAGE_MAJOR=0: still use 5-code L1-Icache kernel.
        if getattr(self, "_dsv41_5code", False) and getattr(self, "_can_use_waved_ex", False):
            fitq2_ops.fitq2_moe_fused_ex(*base_args, self._max_w, 0, 1)
            return

        fitq2_ops.fitq2_moe_fused(*call_args)

    def _acquire_moe_workspace(
        self,
        fitq2_ops: Any,
        m_rows: int,
        device: torch.device,
    ) -> torch.Tensor:
        if self._use_vllm_workspace:
            wm = _try_get_vllm_workspace_manager(device)
            if wm is not None:
                m_key = int(m_rows)
                req_words = self._ws_words_by_m.get(m_key)
                if req_words is None:
                    req_words = int(
                        fitq2_ops.fitq2_moe_workspace_size(
                            m_key,
                            int(self.hidden_size),
                            int(self.intermediate_size),
                            int(self._ws_topk),
                            int(self.num_local_experts),
                            int(self.a8_block_size),
                        )
                    )
                    self._ws_words_by_m[m_key] = req_words
                if _workspace_manager_can_fit(wm, req_words * 4):
                    (ws_view,) = wm.get_simultaneous(((req_words,), torch.int32))
                    return ws_view
            # Clean fallback if WorkspaceManager was reset or locked below required size.
            if self._ws is None:
                ws, ws_rows = _get_shared_workspace(
                    device=device,
                    max_rows=max(self._ws_max_rows, int(m_rows)),
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size,
                    topk=int(self._ws_topk),
                    local_experts=self.num_local_experts,
                    a8_block_size=self.a8_block_size,
                )
                self._ws = ws
                self._ws_max_rows = ws_rows
        assert self._ws is not None
        return self._ws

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

        if M <= self._ws_max_rows:
            ws = self._acquire_moe_workspace(fitq2_ops, M, x_bf.device)
            self._launch_moe_fused(fitq2_ops, layer, x_bf, ids_i32, w_f, out, ws)
            return out

        step = self._ws_max_rows
        for s0 in range(0, M, step):
            s1 = min(M, s0 + step)
            ws = self._acquire_moe_workspace(fitq2_ops, s1 - s0, x_bf.device)
            self._launch_moe_fused(
                fitq2_ops, layer, x_bf[s0:s1], ids_i32[s0:s1], w_f[s0:s1], out[s0:s1], ws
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
        is_grouped_wo_a: bool = False,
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
        self._is_grouped_wo_a = bool(is_grouped_wo_a)
        self._wo_a_groups: int = 0
        self._wo_a_n_group: int = 0

        vllm_cfg = get_current_vllm_config()
        validate_fitq2_load_config(vllm_cfg)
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
        self._stage_major: bool = False
        # Multi-part A8 state (empty when single-part or coalesced into one launch)
        self._part_specs: list[tuple[int, int, int, int, int, int, float, float]] = []
        self._part_stage_major: list[bool] = []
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
        _register_pending_load_method(self.model_dir, self)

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
        try:
            self._process_weights_after_loading_impl(layer)
        finally:
            _mark_load_method_done(self.model_dir, self)

    def _process_weights_after_loading_impl(self, layer: torch.nn.Module) -> None:
        _cuda = getattr(torch, "cuda", None)
        _has_cuda = bool(getattr(_cuda, "is_available", lambda: True)()) if _cuda is not None else False
        device = (
            torch.device("cuda", _cuda.current_device())
            if _has_cuda
            else torch.device("cpu")
        )
        for p in layer.parameters(recurse=False):
            device = p.device
            break
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        self.resolved_sharding = self._infer_sharding(tp_size)
        self._stage_major = False
        self._part_specs = []
        self._part_stage_major = []
        self._coalesced_parts = False

        if self.linear_mode == "bf16":
            w_bf16 = self._load_bf16_weight(device, tp_rank, tp_size)
            self._bind_bf16_weight(layer, w_bf16)
            return

        if self._is_grouped_wo_a:
            self._load_grouped_wo_a_a8(layer, device, tp_rank, tp_size)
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
            n_part = int(lp.shape_local[0])
            k_part = int(lp.shape_local[1])
            p_cid = int(pt["code_id"])
            p_ri = int(pt["rot_in"])
            p_ro = int(pt["rot_out"])
            p_a8 = int(pt["a8_block_size"])
            p_unit = float(pt["unit"])
            p_centre = float(pt["centre"])
            sm_ops = _can_repack_linear_stage_major(
                pt["streams"],
                code_id=p_cid,
                n_loc=n_part,
                k_loc=k_part,
                rot_in=p_ri,
                rot_out=p_ro,
                a8_block_size=p_a8,
                centre=p_centre,
                grouped_wo_a=False,
            )
            part_sm = False
            if sm_ops is not None:
                sm_ops.fitq2_repack_linear_stage_major(pt["streams"], p_cid, n_part, k_part, 1)
                part_sm = True
            layer.register_buffer(f"fitq2_p{idx}_streams", pt["streams"], persistent=False)
            layer.register_buffer(f"fitq2_p{idx}_srow", pt["s_row"], persistent=False)
            layer.register_buffer(f"fitq2_p{idx}_sign_in", pt["sign_in"], persistent=False)
            layer.register_buffer(f"fitq2_p{idx}_out_signs", pt["out_signs"], persistent=False)
            self._part_specs.append((idx, n_part, p_cid, p_ri, p_ro, p_a8, p_unit, p_centre))
            self._part_stage_major.append(part_sm)

    def _load_grouped_wo_a_a8(
        self,
        layer: torch.nn.Module,
        device: torch.device,
        tp_rank: int,
        tp_size: int,
    ) -> None:
        """Load SM80 grouped ``attn.wo_a`` as ``groups`` disjoint FITQ 2.0 ``a8`` slabs.

        Because ``wo_a`` is ``[groups * o_lora_rank, K]`` per TP rank (e.g. ``4 x [1024, 4096]``)
        and ``rot_out <= 128`` divides ``o_lora_rank = 1024``, each group is a completely
        independent row slab of ``streams`` / ``s_row`` / ``out_signs`` sharing ``sign_in``.
        Eliminates the ``1.25 GiB/GPU`` BF16 weight copy (saving ``+0.78 GiB/GPU`` at ``fq6``)
        with zero lossy FP8 requantization.
        """
        groups = int(getattr(layer, "bmm_batch_size", 0) or 0)
        if groups <= 0 and self.output_size_per_partition > 0 and (self.output_size_per_partition % 1024) == 0:
            groups = self.output_size_per_partition // 1024
        if groups <= 0 or (self.output_size_per_partition % groups) != 0:
            logger.warning(
                "FITQ 2.0 grouped wo_a %r: invalid groups=%d for N_loc=%d; falling back to BF16",
                self.tensor_names,
                groups,
                self.output_size_per_partition,
            )
            self.linear_mode = "bf16"
            self._is_grouped_wo_a = False
            self._bind_bf16_weight(layer, self._load_bf16_weight(device, tp_rank, tp_size))
            return

        N_g = self.output_size_per_partition // groups
        K_loc = self.input_size_per_partition

        if self._is_dummy:
            loader = _get_loader_mod()
            spec = loader.fitq2_code_spec("plain8")
            self.code_id = int(spec.code_id)
            self.rot_in = 1
            self.rot_out = 1
            self.a8_block_size = 128
            self.unit = 1.0
            self.centre = 128.0
            self._wo_a_groups = groups
            self._wo_a_n_group = N_g
            layer.register_buffer(
                "fitq2_wo_a_sign_in",
                torch.empty((0,), dtype=torch.int32, device=device),
                persistent=False,
            )
            layer.register_buffer(
                "fitq2_wo_a_streams",
                torch.full((groups, N_g, K_loc), 128, dtype=torch.uint8, device=device),
                persistent=False,
            )
            layer.register_buffer(
                "fitq2_wo_a_srow",
                torch.ones((groups, N_g), dtype=torch.float32, device=device),
                persistent=False,
            )
            layer.register_buffer(
                "fitq2_wo_a_out_signs",
                torch.empty((0,), dtype=torch.int32, device=device),
                persistent=False,
            )
            layer.fitq2_wo_a_grouped = True
            return

        loader = _get_loader_mod()
        ckpt = _get_checkpoint(self.model_dir)
        lp = ckpt.load_linear(
            self.tensor_names[0],
            tp_rank=tp_rank,
            tp_size=tp_size,
            sharding=self.resolved_sharding,
            tile_plain8=False,
        )
        if tuple(lp.shape_local) != (self.output_size_per_partition, K_loc):
            raise ValueError(
                f"FITQ 2.0 grouped wo_a {self.tensor_names[0]!r}: local shape {lp.shape_local} != "
                f"expected ({self.output_size_per_partition}, {K_loc})"
            )
        align_out = max(16 if lp.kind == "packed" else 1, int(lp.rot_out))
        can_slice = (
            int(lp.rot_out) <= 128
            and (N_g % align_out) == 0
            and (int(lp.rot_out) <= 1 or (N_g % 32) == 0)
        )
        if not can_slice:
            logger.warning(
                "FITQ 2.0 grouped wo_a %r: N_g=%d incompatible with rot_out=%d; falling back to BF16",
                self.tensor_names[0],
                N_g,
                int(lp.rot_out),
            )
            self.linear_mode = "bf16"
            self._is_grouped_wo_a = False
            w_f32 = loader.dequantize_linear_to_fp32(lp)
            self._bind_bf16_weight(layer, torch.from_numpy(w_f32).to(torch.bfloat16).to(device))
            return

        self.code_id = int(lp.code_id)
        self.rot_in = int(lp.rot_in)
        self.rot_out = int(lp.rot_out)
        self.a8_block_size = int(lp.a8_block_size)
        self.unit = float(lp.unit)
        self.centre = float(lp.centre)
        self._wo_a_groups = groups
        self._wo_a_n_group = N_g

        layer.register_buffer(
            "fitq2_wo_a_sign_in",
            torch.from_numpy(np.ascontiguousarray(lp.sign_in_i32)).to(device),
            persistent=False,
        )
        nt_g = N_g // 16
        os_words_g = N_g // 32
        st_list: list[np.ndarray] = []
        sr_list: list[np.ndarray] = []
        os_list: list[np.ndarray] = []
        for g in range(groups):
            if lp.kind == "packed":
                st_np = np.ascontiguousarray(lp.streams_i32[:, g * nt_g : (g + 1) * nt_g, :])
            else:
                assert lp.q_u8 is not None
                st_np = np.ascontiguousarray(lp.q_u8[g * N_g : (g + 1) * N_g, :])
            st_list.append(st_np)
            sr_list.append(lp.s_row_f32[g * N_g : (g + 1) * N_g])
            if int(lp.rot_out) > 1:
                os_list.append(lp.out_signs_i32[g * os_words_g : (g + 1) * os_words_g])
        wo_a_streams_t = torch.from_numpy(np.ascontiguousarray(np.stack(st_list, axis=0))).to(device)
        sm_ops = _can_repack_linear_stage_major(
            wo_a_streams_t,
            code_id=self.code_id,
            n_loc=N_g,
            k_loc=K_loc,
            rot_in=self.rot_in,
            rot_out=self.rot_out,
            a8_block_size=self.a8_block_size,
            centre=self.centre,
            grouped_wo_a=True,
        )
        if sm_ops is not None:
            sm_ops.fitq2_repack_linear_stage_major(wo_a_streams_t, self.code_id, N_g, K_loc, groups)
            self._stage_major = True
        else:
            self._stage_major = False
        layer.register_buffer(
            "fitq2_wo_a_streams",
            wo_a_streams_t,
            persistent=False,
        )
        layer.register_buffer(
            "fitq2_wo_a_srow",
            torch.from_numpy(np.ascontiguousarray(np.stack(sr_list, axis=0))).to(device),
            persistent=False,
        )
        layer.register_buffer(
            "fitq2_wo_a_out_signs",
            torch.from_numpy(np.ascontiguousarray(np.stack(os_list, axis=0))).to(device)
            if os_list
            else torch.empty((0,), dtype=torch.int32, device=device),
            persistent=False,
        )
        layer.fitq2_wo_a_grouped = True
        logger.info_once(
            "FITQ 2.0 SM80 grouped wo_a active (VLLM_FITQ2_WO_A_A8=1): %d groups x [%d, %d], "
            "code_id=%d, rot=(%d,%d), stage_major=%s",
            groups,
            N_g,
            K_loc,
            self.code_id,
            self.rot_in,
            self.rot_out,
            self._stage_major,
        )

    def _register_single_a8_buffers(self, layer: torch.nn.Module, loaded_t: dict[str, Any]) -> None:
        self.code_id = int(loaded_t["code_id"])
        self.rot_in = int(loaded_t["rot_in"])
        self.rot_out = int(loaded_t["rot_out"])
        self.a8_block_size = int(loaded_t["a8_block_size"])
        self.unit = float(loaded_t["unit"])
        self.centre = float(loaded_t["centre"])

        streams_t = loaded_t["streams"]
        sm_ops = _can_repack_linear_stage_major(
            streams_t,
            code_id=self.code_id,
            n_loc=self.output_size_per_partition,
            k_loc=self.input_size_per_partition,
            rot_in=self.rot_in,
            rot_out=self.rot_out,
            a8_block_size=self.a8_block_size,
            centre=self.centre,
            grouped_wo_a=False,
        )
        if sm_ops is not None:
            sm_ops.fitq2_repack_linear_stage_major(
                streams_t,
                self.code_id,
                int(self.output_size_per_partition),
                int(self.input_size_per_partition),
                1,
            )
            self._stage_major = True
            logger.info_once(
                "FITQ 2.0 Wave E1 linear stage_major repack enabled (VLLM_FITQ2_LINEAR_STAGE_MAJOR=1, 0-ULP bit-exact)"
            )
        else:
            self._stage_major = False

        layer.register_buffer("fitq2_streams", streams_t, persistent=False)
        layer.register_buffer("fitq2_srow", loaded_t["s_row"], persistent=False)
        layer.register_buffer("fitq2_sign_in", loaded_t["sign_in"], persistent=False)
        layer.register_buffer("fitq2_out_signs", loaded_t["out_signs"], persistent=False)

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
        # Track 3 Kernel C1: TR=64 / 128x96 high-occupancy prefill GEMM (measured 1.3-1.95x
        # faster on A100 for M >= 192; keep fitq2_linear_a8 for smaller M).
        is_cuda = bool(getattr(x_bf, "is_cuda", False))
        prefill_ok = (
            M >= 192
            and is_cuda
            and os.environ.get("VLLM_FITQ2_LINEAR_PREFILL_FAST", "1").strip() != "0"
            and hasattr(fitq2_ops, "fitq2_linear_prefill_a8")
            and (x_bf.shape[1] % 128) == 0
        )
        if not self._part_specs:
            out_2d = torch.empty(
                (M, self.output_size_per_partition), dtype=torch.bfloat16, device=x_bf.device
            )
            use_prefill = (
                prefill_ok
                and self.a8_block_size == 128
                and (self.output_size_per_partition % 128) == 0
                and self.rot_out <= 128
            )
            if getattr(self, "_stage_major", False):
                lin_ex = (
                    fitq2_ops.fitq2_linear_prefill_a8_ex
                    if use_prefill
                    else fitq2_ops.fitq2_linear_a8_ex
                )
                lin_ex(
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
                    1,
                )
            else:
                lin_fn = fitq2_ops.fitq2_linear_prefill_a8 if use_prefill else fitq2_ops.fitq2_linear_a8
                lin_fn(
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
            # Wave A: 1-launch dual-sign_in fused plain8 (e.g. L*.attn.wq_a + L*.attn.wkv),
            # collapsing 7 launches (2x (prep+gemm+split_epi) + torch.cat) into 1 launch!
            used_fused_dual = False
            if (
                len(self._part_specs) == 2
                and M <= 24
                and is_cuda
                and (x_bf.shape[1] % 128) == 0
                and os.environ.get("VLLM_FITQ2_FUSED_WQA_WKV", "1").strip() != "0"
                and hasattr(fitq2_ops, "fitq2_fused_dual_plain8_a8")
            ):
                p0_spec, p1_spec = self._part_specs
                idx0, n0, cid0, ri0, ro0, a8_0, u0, c0 = p0_spec
                idx1, n1, cid1, ri1, ro1, a8_1, u1, c1 = p1_spec
                if (
                    cid0 == _PLAIN8_CODE_ID
                    and cid1 == _PLAIN8_CODE_ID
                    and a8_0 == 128
                    and a8_1 == 128
                    and ri0 <= 128
                    and ri1 <= 128
                    and ro0 <= 128
                    and ro1 <= 128
                    and (n0 % 128) == 0
                    and (n1 % 128) == 0
                    and float(c0) == 128.0
                    and float(c1) == 128.0
                ):
                    out_2d = torch.empty(
                        (M, self.output_size_per_partition),
                        dtype=torch.bfloat16,
                        device=x_bf.device,
                    )
                    fitq2_ops.fitq2_fused_dual_plain8_a8(
                        x_bf,
                        getattr(layer, f"fitq2_p{idx0}_streams"),
                        getattr(layer, f"fitq2_p{idx0}_srow"),
                        getattr(layer, f"fitq2_p{idx0}_sign_in"),
                        getattr(layer, f"fitq2_p{idx0}_out_signs"),
                        ri0,
                        ro0,
                        u0,
                        c0,
                        getattr(layer, f"fitq2_p{idx1}_streams"),
                        getattr(layer, f"fitq2_p{idx1}_srow"),
                        getattr(layer, f"fitq2_p{idx1}_sign_in"),
                        getattr(layer, f"fitq2_p{idx1}_out_signs"),
                        ri1,
                        ro1,
                        u1,
                        c1,
                        128,
                        out_2d,
                    )
                    used_fused_dual = True
            if not used_fused_dual:
                part_outs: list[torch.Tensor] = []
                part_sm_flags = getattr(self, "_part_stage_major", ())
                for p_i, (idx, n_i, cid, ri, ro, a8_bs, unit, centre) in enumerate(self._part_specs):
                    out_i = torch.empty((M, n_i), dtype=torch.bfloat16, device=x_bf.device)
                    use_prefill_i = prefill_ok and a8_bs == 128 and (n_i % 128) == 0 and ro <= 128
                    if p_i < len(part_sm_flags) and part_sm_flags[p_i]:
                        lin_ex = (
                            fitq2_ops.fitq2_linear_prefill_a8_ex
                            if use_prefill_i
                            else fitq2_ops.fitq2_linear_a8_ex
                        )
                        lin_ex(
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
                            1,
                        )
                    else:
                        lin_fn = fitq2_ops.fitq2_linear_prefill_a8 if use_prefill_i else fitq2_ops.fitq2_linear_a8
                        lin_fn(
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


_WOA_WS_BY_DEV: dict[tuple[int, int, int, int], torch.Tensor] = {}


def _get_woa_workspace(
    fitq2_ops: Any, device: torch.device, groups: int, n_group: int, k: int
) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, groups, n_group, k)
    ws = _WOA_WS_BY_DEV.get(key)
    if ws is None:
        # Wave A: decode Split-K extended to M <= 32 (M-invariant kcnt/parts layout).
        words = int(fitq2_ops.fitq2_grouped_woa_workspace_size(32, groups, n_group, k))
        ws = torch.zeros((words,), dtype=torch.int32, device=device)
        _WOA_WS_BY_DEV[key] = ws
    return ws


def apply_fitq2_grouped_wo_a(
    wo_a_layer: torch.nn.Module,
    attn_out: torch.Tensor,
    groups: int,
    o_lora_rank: int,
) -> torch.Tensor:
    """CUDA-Graph-safe grouped ``wo_a`` projection using Track 3 batched ``fitq2_grouped_woa_a8``
    (2.6-3.1x faster on A100, 1 launch/layer, zero transposes) with automatic fallback to
    per-group ``fitq2_linear_a8`` on CPU or legacy ``_fitq2_C.so``.
    """
    num_tokens = int(attn_out.shape[0])
    if num_tokens == 0:
        return torch.empty(
            (0, groups * o_lora_rank), dtype=torch.bfloat16, device=attn_out.device
        )
    qm = wo_a_layer.quant_method
    fitq2_ops = _load_fitq2_ops()
    x_bf = (
        attn_out
        if (attn_out.dtype == torch.bfloat16 and attn_out.is_contiguous())
        else attn_out.to(torch.bfloat16).contiguous()
    )
    sign_in = wo_a_layer.fitq2_wo_a_sign_in
    code_id = int(qm.code_id)
    rot_in = int(qm.rot_in)
    rot_out = int(qm.rot_out)
    a8_bs = int(qm.a8_block_size)
    unit = float(qm.unit)
    centre = float(qm.centre)

    is_stage_major = bool(getattr(qm, "_stage_major", False))
    if (
        x_bf.is_cuda
        and os.environ.get("VLLM_FITQ2_WO_A_BATCHED", "1").strip() != "0"
        and hasattr(fitq2_ops, "fitq2_grouped_woa_a8")
        and hasattr(fitq2_ops, "fitq2_grouped_woa_workspace_size")
        and a8_bs == 128
    ):
        k_group = x_bf.numel() // (num_tokens * groups)
        out = torch.empty(
            (num_tokens, groups * o_lora_rank), dtype=torch.bfloat16, device=x_bf.device
        )
        ws = _get_woa_workspace(fitq2_ops, x_bf.device, groups, o_lora_rank, k_group)
        if is_stage_major:
            fitq2_ops.fitq2_grouped_woa_a8_ex(
                x_bf.view(num_tokens, groups, k_group),
                wo_a_layer.fitq2_wo_a_streams,
                wo_a_layer.fitq2_wo_a_srow,
                sign_in,
                wo_a_layer.fitq2_wo_a_out_signs,
                code_id,
                rot_in,
                rot_out,
                a8_bs,
                unit,
                centre,
                out,
                ws,
                1,
            )
        else:
            fitq2_ops.fitq2_grouped_woa_a8(
                x_bf.view(num_tokens, groups, k_group),
                wo_a_layer.fitq2_wo_a_streams,
                wo_a_layer.fitq2_wo_a_srow,
                sign_in,
                wo_a_layer.fitq2_wo_a_out_signs,
                code_id,
                rot_in,
                rot_out,
                a8_bs,
                unit,
                centre,
                out,
                ws,
            )
        return out

    x_grp = x_bf.view(num_tokens, groups, -1).transpose(0, 1).contiguous()
    out_grp = torch.empty(
        (groups, num_tokens, o_lora_rank), dtype=torch.bfloat16, device=x_bf.device
    )
    has_os = wo_a_layer.fitq2_wo_a_out_signs.numel() > 0
    empty_os = wo_a_layer.fitq2_wo_a_out_signs
    for g in range(groups):
        if is_stage_major:
            fitq2_ops.fitq2_linear_a8_ex(
                x_grp[g],
                wo_a_layer.fitq2_wo_a_streams[g],
                wo_a_layer.fitq2_wo_a_srow[g],
                sign_in,
                wo_a_layer.fitq2_wo_a_out_signs[g] if has_os else empty_os,
                code_id,
                rot_in,
                rot_out,
                a8_bs,
                unit,
                centre,
                out_grp[g],
                1,
            )
        else:
            fitq2_ops.fitq2_linear_a8(
                x_grp[g],
                wo_a_layer.fitq2_wo_a_streams[g],
                wo_a_layer.fitq2_wo_a_srow[g],
                sign_in,
                wo_a_layer.fitq2_wo_a_out_signs[g] if has_os else empty_os,
                code_id,
                rot_in,
                rot_out,
                a8_bs,
                unit,
                centre,
                out_grp[g],
            )
    return out_grp.transpose(0, 1).reshape(num_tokens, groups * o_lora_rank)


_SHARED_MLP_WS_BY_DEV: dict[tuple[int, int, int], torch.Tensor] = {}


def apply_fitq2_shared_mlp(mlp: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Single-launch cooperative-grid SwiGLU MLP for decode ``M <= 32``.

    Automatically dispatches dedicated ``plain8``-only ``shared_mlp_coop_plain8_kernel``
    inside ``fitq2_shared_mlp_a8`` when ``gate_up_proj`` and ``down_proj`` are both
    ``plain8`` (opt-out via ``VLLM_FITQ2_SHARED_MLP_PLAIN8=0``).

    Returns ``None`` if not eligible (e.g. ``M > max_m``, CPU, or non-a8 weights) so the
    caller falls through to standard ``gate_up_proj + act_fn + down_proj``.
    """
    if (
        not x.is_cuda
        or os.environ.get("VLLM_FITQ2_SHARED_MLP_FUSED", "1").strip() == "0"
    ):
        return None
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    M, D = int(x_2d.shape[0]), int(x_2d.shape[1])
    max_m = min(max(int(os.environ.get("VLLM_FITQ2_SHARED_MLP_MAX_M", "32")), 0), 32)
    if M == 0 or M > max_m or (D % 128) != 0:
        return None
    gu = getattr(mlp, "gate_up_proj", None)
    dn = getattr(mlp, "down_proj", None)
    gu_qm = getattr(gu, "quant_method", None)
    dn_qm = getattr(dn, "quant_method", None)
    if (
        not isinstance(gu_qm, Fitq2LinearMethod)
        or not isinstance(dn_qm, Fitq2LinearMethod)
        or gu_qm.linear_mode != "a8"
        or dn_qm.linear_mode != "a8"
        or gu_qm._part_specs
        or dn_qm._part_specs
        or gu_qm.a8_block_size != 128
        or dn_qm.a8_block_size != 128
        or gu_qm.rot_in > 128
        or dn_qm.rot_in > 128
        or getattr(gu_qm, "_stage_major", False)
        or getattr(dn_qm, "_stage_major", False)
    ):
        return None
    H = int(gu_qm.output_size_per_partition) // 2
    if H <= 0 or (H % 128) != 0:
        return None
    act_fn = getattr(mlp, "act_fn", None)
    if act_fn is not None and (
        getattr(act_fn, "alpha", 1.0) != 1.0 or getattr(act_fn, "beta", 0.0) != 0.0
    ):
        return None
    swiglu_limit = float(getattr(act_fn, "swiglu_limit", 0.0) or 0.0)
    fitq2_ops = _load_fitq2_ops()
    if not hasattr(fitq2_ops, "fitq2_shared_mlp_a8"):
        return None
    x_bf = (
        x_2d
        if (x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous())
        else x_2d.to(torch.bfloat16).contiguous()
    )
    dev_idx = x_bf.device.index if x_bf.device.index is not None else torch.cuda.current_device()
    ws_key = (dev_idx, D, H)
    ws = _SHARED_MLP_WS_BY_DEV.get(ws_key)
    if ws is None:
        words = int(fitq2_ops.fitq2_shared_mlp_workspace_size(32, D, H))
        ws = torch.empty((words,), dtype=torch.int32, device=x_bf.device)
        _SHARED_MLP_WS_BY_DEV[ws_key] = ws
    out = torch.empty((M, D), dtype=torch.bfloat16, device=x_bf.device)
    fitq2_ops.fitq2_shared_mlp_a8(
        x_bf,
        gu.fitq2_streams,
        gu.fitq2_srow,
        gu.fitq2_sign_in,
        gu.fitq2_out_signs,
        dn.fitq2_streams,
        dn.fitq2_srow,
        dn.fitq2_sign_in,
        dn.fitq2_out_signs,
        int(gu_qm.code_id),
        int(dn_qm.code_id),
        int(gu_qm.rot_in),
        int(gu_qm.rot_out),
        int(dn_qm.rot_in),
        int(dn_qm.rot_out),
        128,
        float(gu_qm.unit),
        float(gu_qm.centre),
        float(dn_qm.unit),
        float(dn_qm.centre),
        swiglu_limit,
        out,
        ws,
    )
    if getattr(dn, "reduce_results", False) and getattr(dn, "tp_size", 1) > 1:
        from vllm.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    if getattr(dn, "bias", None) is not None and not getattr(dn, "skip_bias_add", False):
        out.add_(dn.bias)
    return out.reshape(orig_shape)


class Fitq2Int8EmbeddingMethod(_QuantizeMethodBaseCls):
    """CUDA-Graph-safe FITQ 2.0 ``int8row`` embedding method for ``VocabParallelEmbedding``.

    Keeps ``embed.weight`` in its native ``uint8`` + ``float16`` per-row scale format
    on GPU (``0.31 GiB/GPU`` vs ``0.62 GiB/GPU`` BF16 at TP=2) and decodes gathered rows
    on the fly via ``(u8.float() - 128.0) * scale.float()`` -> ``params_dtype``.
    """

    def __init__(self, model_dir: str | Path, tensor_name: str) -> None:
        self.model_dir = Path(model_dir)
        self.tensor_name = str(tensor_name)
        vllm_cfg = get_current_vllm_config()
        validate_fitq2_load_config(vllm_cfg)
        self._is_dummy = vllm_cfg.load_config.load_format == "dummy"
        self.input_size = 0
        self.output_size = 0
        self.input_size_per_partition = 0
        self.output_size_per_partition = 0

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
        self.input_size = int(input_size)
        self.output_size = int(output_size)
        self.input_size_per_partition = int(input_size_per_partition)
        self.output_size_per_partition = sum(int(x) for x in output_partition_sizes)
        layer.params_dtype = params_dtype
        _register_pending_load_method(self.model_dir, self)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        try:
            self._process_weights_after_loading_impl(layer)
        finally:
            _mark_load_method_done(self.model_dir, self)

    def _process_weights_after_loading_impl(self, layer: torch.nn.Module) -> None:
        _cuda = getattr(torch, "cuda", None)
        _has_cuda = bool(getattr(_cuda, "is_available", lambda: True)()) if _cuda is not None else False
        device = (
            torch.device("cuda", _cuda.current_device())
            if _has_cuda
            else torch.device("cpu")
        )
        for p in layer.parameters(recurse=False):
            device = p.device
            break
        n_loc = int(self.output_size_per_partition)
        dim = int(self.input_size_per_partition)

        if self._is_dummy:
            layer.register_buffer(
                "fitq2_embed_u8",
                torch.full((n_loc, dim), 128, dtype=torch.uint8, device=device),
                persistent=False,
            )
            layer.register_buffer(
                "fitq2_embed_scale",
                torch.zeros((n_loc,), dtype=torch.float16, device=device),
                persistent=False,
            )
            return

        ckpt = _get_checkpoint(self.model_dir)
        si = getattr(layer, "shard_indices", None)
        if si is not None:
            r0 = int(si.org_vocab_start_index)
            r1 = int(si.org_vocab_end_index)
        else:
            tp_rank = int(getattr(layer, "tp_rank", get_tensor_model_parallel_rank()))
            r0 = tp_rank * n_loc
            r1 = r0 + n_loc

        with ckpt.open_table(self.tensor_name) as reader:
            if reader.kind != "int8row":
                raise ValueError(
                    f"Fitq2Int8EmbeddingMethod requires kind='int8row' for {self.tensor_name!r}, "
                    f"got {reader.kind!r}"
                )
            if int(reader.dim) != dim:
                raise ValueError(
                    f"FITQ 2.0 embedding {self.tensor_name!r}: dim={reader.dim} != expected {dim}"
                )
            r1_clamped = min(r1, int(reader.num_rows))
            count = max(0, r1_clamped - r0)
            u8_np = np.full((n_loc, dim), 128, dtype=np.uint8)
            sc_np = np.zeros((n_loc,), dtype="<f2")
            if count > 0:
                row_ids = np.arange(r0, r1_clamped, dtype=np.int64)
                raw_u8, raw_sc, _valid = reader.lookup_raw_rows(row_ids)
                u8_np[:count] = raw_u8
                sc_np[:count] = raw_sc

        layer.register_buffer(
            "fitq2_embed_u8",
            torch.from_numpy(u8_np).to(device),
            persistent=False,
        )
        layer.register_buffer(
            "fitq2_embed_scale",
            torch.from_numpy(sc_np.astype(np.float16, copy=False)).to(device),
            persistent=False,
        )
        logger.info_once(
            "FITQ 2.0 int8row embedding active (VLLM_FITQ2_EMBED_INT8=1): %s local=[%d, %d] "
            "(%.2f MiB/GPU)",
            self.tensor_name,
            n_loc,
            dim,
            (n_loc * dim + n_loc * 2) / (1024.0 * 1024.0),
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        orig_shape = input_.shape
        flat = input_.reshape(-1)
        u8 = torch.index_select(layer.fitq2_embed_u8, 0, flat)
        sc = torch.index_select(layer.fitq2_embed_scale, 0, flat)
        out = ((u8.to(torch.float32) - 128.0) * sc.to(torch.float32).unsqueeze(-1)).to(
            layer.params_dtype
        )
        return out.view(*orig_shape, -1)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("Fitq2Int8EmbeddingMethod supports embedding() only")


# ---------------------------------------------------------------------------
# Auto-dispatch hooks for vLLM quant_config (coexists with dsv41_fitq_moe.py)
# ---------------------------------------------------------------------------

def maybe_fitq2_moe_method(
    moe: FusedMoEConfig,
    prefix: str,
    model_dir: str | Path | None = None,
    *,
    num_hidden_layers: int | None = None,
) -> FusedMoEMethodBase | None:
    """Return ``Fitq2TP2MoEMethod`` if ``model_dir`` is a FITQ 2.0 checkpoint and
    ``prefix`` names a backbone or DSpark/MTP routed-expert layer in ``fitq_manifest.json``."""
    m = _MOE_PREFIX_RE.search(prefix)
    if m is None:
        return None
    vllm_cfg = get_current_vllm_config_or_none()
    if model_dir is None:
        if vllm_cfg is None:
            return None
        model_dir = Path(vllm_cfg.model_config.model)
    else:
        model_dir = Path(model_dir)
    if not is_fitq2_model_dir(model_dir):
        return None
    validate_fitq2_load_config(vllm_cfg)

    layer_idx = int(m.group(1))
    ckpt = _get_checkpoint(model_dir)
    nhl = _get_num_hidden_layers(ckpt, num_hidden_layers)
    mtp_stage: int | None = None
    if nhl > 0 and layer_idx >= nhl:
        stage = layer_idx - nhl
        if not ckpt.discover_mtp_experts(stage):
            return None
        mtp_stage = stage
    else:
        if not ckpt.discover_layer_experts(layer_idx):
            return None

    return Fitq2TP2MoEMethod(
        moe=moe,
        layer_idx=layer_idx,
        model_dir=model_dir,
        num_global_experts=int(getattr(moe, "num_experts", 0)) or None,
        mtp_stage=mtp_stage,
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
    # SM80 grouped wo_a defaults to BF16 unless VLLM_FITQ2_WO_A_A8=1 enables native
    # grouped a8 execution directly on FITQ 2.0 streams (saving +0.78 GiB/GPU at fq6).
    if _is_wo_a_layer(layer, prefix):
        if (
            os.environ.get("VLLM_FITQ2_WO_A_A8", "0").strip() == "1"
            and len(names) == 1
            and ckpt.tensors[names[0]].get("kind") in ("packed", "plain8")
            and int(ckpt.tensors[names[0]].get("rot_out", 1)) <= 128
            and (explicit_mode is None or explicit_mode == "a8")
        ):
            return "a8"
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
    num_hidden_layers: int | None = None,
) -> Fitq2LinearMethod | None:
    """Return ``Fitq2LinearMethod`` if ``model_dir`` is a FITQ 2.0 checkpoint and
    ``prefix`` resolves to 1+ ``packed`` or ``plain8`` linear tensor(s) in the manifest."""
    vllm_cfg = get_current_vllm_config_or_none()
    if model_dir is None:
        if vllm_cfg is None:
            return None
        model_dir = Path(vllm_cfg.model_config.model)
    else:
        model_dir = Path(model_dir)
    if not is_fitq2_model_dir(model_dir):
        return None
    validate_fitq2_load_config(vllm_cfg)

    ckpt = _get_checkpoint(model_dir)
    names = resolve_manifest_tensor_names(
        ckpt, prefix, num_hidden_layers=num_hidden_layers
    )
    if names is None:
        return None
    kinds = [ckpt.tensors[n].get("kind") for n in names]
    if not any(k in ("packed", "plain8") for k in kinds):
        return None
    eff_mode = _resolve_linear_mode(prefix, layer, names, ckpt, explicit_mode=linear_mode)
    is_wo_a_grouped = eff_mode == "a8" and _is_wo_a_layer(layer, prefix)
    return Fitq2LinearMethod(
        model_dir=model_dir,
        tensor_name=names if len(names) > 1 else names[0],
        sharding=sharding,
        linear_mode=eff_mode,
        is_grouped_wo_a=is_wo_a_grouped,
    )


def maybe_fitq2_embedding_method(
    prefix: str,
    *,
    layer: Any = None,
    model_dir: str | Path | None = None,
) -> Fitq2Int8EmbeddingMethod | None:
    """Return ``Fitq2Int8EmbeddingMethod`` when ``VLLM_FITQ2_EMBED_INT8=1`` and ``embed.weight``
    is stored as ``int8row`` in ``fitq_manifest.json``."""
    if os.environ.get("VLLM_FITQ2_EMBED_INT8", "0").strip() != "1":
        return None
    vllm_cfg = get_current_vllm_config_or_none()
    if model_dir is None:
        if vllm_cfg is None:
            return None
        model_dir = Path(vllm_cfg.model_config.model)
    else:
        model_dir = Path(model_dir)
    if not is_fitq2_model_dir(model_dir):
        return None
    validate_fitq2_load_config(vllm_cfg)
    ckpt = _get_checkpoint(model_dir)
    clean = prefix.strip(".")
    embed_name = ckpt.names.get("embedding") or ckpt.names.get("embed") or "embed.weight"
    if not (clean in ("embed_tokens", "model.embed_tokens") or clean.endswith(".embed_tokens")):
        return None
    rec = ckpt.tensors.get(embed_name)
    if rec is None or rec.get("kind") != "int8row":
        return None
    return Fitq2Int8EmbeddingMethod(model_dir=model_dir, tensor_name=embed_name)


def _checkpoint_has_exact_mxfp_mtp(ckpt: Any) -> bool:
    """True when ``fitq_manifest.json`` stores DSpark/MTP weights as verbatim MXFP4/MXFP8."""
    for name, rec in ckpt.tensors.items():
        if not (rec.get("role") == "mtp" or name.startswith("mtp.")):
            continue
        if rec.get("kind") == "exact" and rec.get("dtype") in ("I8", "F8_E4M3", "F8_E8M0"):
            return True
    return False


def _is_exact_mxfp_mtp_moe(
    ckpt: Any,
    prefix: str,
    *,
    num_hidden_layers: int | None = None,
) -> bool:
    m = _MOE_PREFIX_RE.search(prefix)
    if m is None:
        return False
    layer_idx = int(m.group(1))
    nhl = _get_num_hidden_layers(ckpt, num_hidden_layers)
    if nhl <= 0 or layer_idx < nhl:
        return False
    stage = layer_idx - nhl
    for cand in (
        f"mtp.{stage}.ffn.experts.0.w1.weight",
        f"mtp.{stage}.ffn.experts.0.w1",
        f"mtp.layers.{stage}.ffn.experts.0.w1.weight",
    ):
        rec = ckpt.tensors.get(cand)
        if rec is not None and rec.get("kind") == "exact" and rec.get("dtype") in ("I8", "U8", "F8_E4M3"):
            return True
    return False


def _is_exact_mxfp_mtp_linear(
    ckpt: Any,
    prefix: str,
    *,
    num_hidden_layers: int | None = None,
) -> bool:
    names = resolve_manifest_tensor_names(ckpt, prefix, num_hidden_layers=num_hidden_layers)
    if not names:
        return False
    if not all(n.startswith("mtp.") or ckpt.tensors[n].get("role") == "mtp" for n in names):
        return False
    return all(
        ckpt.tensors[n].get("kind") == "exact" and ckpt.tensors[n].get("dtype") == "F8_E4M3"
        for n in names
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
        self._mxfp_mtp_fallback: Any = None
        self._has_exact_mxfp_mtp_cache: bool | None = None
        validate_fitq2_load_config()

    def _active_checkpoint(self) -> Any | None:
        vllm_cfg = get_current_vllm_config_or_none()
        if vllm_cfg is None:
            return None
        model_dir = Path(vllm_cfg.model_config.model)
        if not is_fitq2_model_dir(model_dir):
            return None
        return _get_checkpoint(model_dir)

    @property
    def weight_block_size(self) -> list[int] | None:
        """Expose ``[32, 32]`` when exact MXFP4/MXFP8 DSpark MTP layers are bundled so
        ``DSparkDeepseekV4ForCausalLM`` maps ``.scale`` -> ``.weight_scale`` cleanly."""
        if self._has_exact_mxfp_mtp_cache is None:
            ckpt = self._active_checkpoint()
            if ckpt is None:
                return None
            self._has_exact_mxfp_mtp_cache = _checkpoint_has_exact_mxfp_mtp(ckpt)
        return [32, 32] if self._has_exact_mxfp_mtp_cache else None

    def _get_mxfp_mtp_fallback(self) -> Any:
        if self._mxfp_mtp_fallback is None:
            from ..quant_config import DeepseekV4FP8Config

            self._mxfp_mtp_fallback = DeepseekV4FP8Config.from_config(
                {
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                    "fmt": "e4m3",
                    "scale_fmt": "ue8m0",
                    "weight_block_size": [32, 32],
                }
            )
        return self._mxfp_mtp_fallback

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
            ckpt = self._active_checkpoint()
            if ckpt is not None and _is_exact_mxfp_mtp_moe(ckpt, prefix):
                logger.info_once(
                    "FITQ 2.0: delegating exact MXFP4 MTP experts (%s) to DeepseekV4FP8Config",
                    prefix,
                )
                return self._get_mxfp_mtp_fallback().get_quant_method(layer, prefix)
            assert _UnquantizedFusedMoEMethod is not None
            return _UnquantizedFusedMoEMethod(layer.moe_config)
        if _ParallelLMHeadCls is not None and isinstance(layer, _ParallelLMHeadCls):
            if os.environ.get("VLLM_FITQ2_LM_HEAD_A8", "0").strip() == "1":
                ckpt = self._active_checkpoint()
                head_name = ckpt.names.get("head", "") if ckpt is not None else ""
                head_rec = ckpt.tensors.get(head_name) if (ckpt is not None and head_name) else None
                num_emb_pad = int(getattr(layer, "num_embeddings_padded", 0) or 0)
                n_loc = int(getattr(layer, "num_embeddings_per_partition", 0) or 0)
                if (
                    head_rec is not None
                    and head_rec.get("kind") in ("packed", "plain8")
                    and int(head_rec["shape"][0]) == num_emb_pad
                    and (n_loc % 16) == 0
                ):
                    method = maybe_fitq2_linear_method(
                        prefix, layer=layer, sharding="col", linear_mode="a8"
                    )
                    if method is not None:
                        logger.info_once(
                            "FITQ 2.0: quantized lm_head active (VLLM_FITQ2_LM_HEAD_A8=1, %s)",
                            head_rec.get("code") or head_rec.get("kind"),
                        )
                        return method
            return None
        if _VocabParallelEmbeddingCls is not None and isinstance(layer, _VocabParallelEmbeddingCls):
            return maybe_fitq2_embedding_method(prefix, layer=layer)
        if _LinearBaseCls is not None and isinstance(layer, _LinearBaseCls):
            method = maybe_fitq2_linear_method(prefix, layer=layer)
            if method is not None:
                return method
            ckpt = self._active_checkpoint()
            if ckpt is not None and _is_exact_mxfp_mtp_linear(ckpt, prefix):
                logger.info_once(
                    "FITQ 2.0: delegating exact MXFP8 MTP linear (%s) to DeepseekV4FP8Config",
                    prefix,
                )
                return self._get_mxfp_mtp_fallback().get_quant_method(layer, prefix)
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
            "F8_E8M0": getattr(torch, "float8_e8m0fnu", getattr(torch, "uint8", None)),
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


def _try_get_tp_rank_size() -> tuple[int, int]:
    try:
        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())
        if tp_size > 1 and 0 <= tp_rank < tp_size:
            return tp_rank, tp_size
    except Exception:
        pass
    return 0, 1


def _dequantize_linear_to_bf16_tensor(
    ckpt: Any,
    logical_name: str,
    *,
    chunk_rows: int = 4096,
    row_start: int = 0,
    row_end: int | None = None,
    return_full_with_slice: bool = False,
) -> torch.Tensor:
    """Stream-dequantize a ``packed`` or ``plain8`` linear tensor in row chunks -> BF16 CPU.

    Used for ``head.weight`` (P1-2), ``role == "vision"`` (P0-3), and unquantized MTP heads.
    Peak FP64 working scratch stays < 0.35 GiB even for ``[129280, 5120]`` ``fq6`` tensors.
    """
    rec = ckpt.tensors[logical_name]
    num_rows, dim = int(rec["shape"][0]), int(rec["shape"][1])
    r0 = int(row_start)
    r1 = num_rows if row_end is None else int(row_end)

    # Fast GPU dequantization via _fitq2_C.fitq2_linear_a8(eye(K), a8_block_size=0):
    # decodes plain8/packed tensors (e.g. lm_head, kv_b_proj, engram_layer) in milliseconds
    # instead of multi-minute CPU FP64 FWHT loops.
    if (
        getattr(getattr(torch, "cuda", None), "is_available", lambda: False)()
        and r0 == 0
        and r1 == num_rows
        and not return_full_with_slice
        and num_rows >= 16
        and dim >= 16
        and num_rows % 16 == 0
        and dim % 16 == 0
        and rec["kind"] in ("plain8", "packed")
    ):
        try:
            fitq2_ops = _load_fitq2_ops()
            dev = torch.device("cuda", torch.cuda.current_device())
            lp = ckpt.load_linear(logical_name, tile_plain8=False)
            pt = lp.to_torch(dev)
            eye = torch.eye(dim, dtype=torch.bfloat16, device=dev)
            out_t = torch.empty((dim, num_rows), dtype=torch.bfloat16, device=dev)
            fitq2_ops.fitq2_linear_a8(
                eye,
                pt["streams"],
                pt["s_row"],
                pt["sign_in"],
                pt["out_signs"],
                int(pt["code_id"]),
                int(pt["rot_in"]),
                int(pt["rot_out"]),
                0,
                float(pt["unit"]),
                float(pt["centre"]),
                out_t,
            )
            res = out_t.t().contiguous().cpu()
            del eye, out_t, pt, lp
            return res
        except Exception:
            pass

    if return_full_with_slice:
        out = torch.empty((num_rows, dim), dtype=torch.bfloat16, device="cpu")
        if r0 > 0:
            out[:r0].zero_()
        if r1 < num_rows:
            out[r1:].zero_()
        for c0, c1, chunk_f32 in ckpt.iter_dequantized_linear_chunks(
            logical_name, row_start=r0, row_end=r1, chunk_rows=chunk_rows
        ):
            out[c0:c1].copy_(torch.from_numpy(chunk_f32).to(torch.bfloat16))
        return out

    out = torch.empty((r1 - r0, dim), dtype=torch.bfloat16, device="cpu")
    for c0, c1, chunk_f32 in ckpt.iter_dequantized_linear_chunks(
        logical_name, row_start=r0, row_end=r1, chunk_rows=chunk_rows
    ):
        out[c0 - r0 : c1 - r0].copy_(torch.from_numpy(chunk_f32).to(torch.bfloat16))
    return out


def _dequantize_head_to_bf16_tensor(
    ckpt: Any,
    logical_name: str,
    *,
    tp_rank: int | None = None,
    tp_size: int | None = None,
    chunk_rows: int = 4096,
    return_local_slice: bool = False,
) -> torch.Tensor:
    """Stream-dequantize a quantized ``head`` (``lm_head``) in 4,096-row chunks -> BF16 CPU.

    Supports BOTH ``packed`` (``fq0p5..fq6``) and ``plain8`` with bounded scratch RAM
    (< 0.35 GiB/rank instead of ~20 GiB/rank). When ``tp_size > 1`` and vocab size is
    cleanly TP-divisible (``num_rows % (64 * tp_size) == 0``), decodes ONLY the local
    TP rank's row range ``[tp_rank * rows_per_rank : (tp_rank + 1) * rows_per_rank]``.
    """
    rec = ckpt.tensors[logical_name]
    num_rows = int(rec["shape"][0])
    rot_out = int(rec["rot_out"])
    align = max(16 if rec["kind"] == "packed" else 1, rot_out)

    if tp_rank is None or tp_size is None:
        if os.environ.get("VLLM_FITQ2_HEAD_TP_SLICE", "1").strip() != "0":
            det_rank, det_size = _try_get_tp_rank_size()
            if tp_size is None:
                tp_size = det_size
            if tp_rank is None:
                tp_rank = det_rank
        else:
            tp_rank = 0
            tp_size = 1

    eff_tp_size = int(tp_size)
    eff_tp_rank = int(tp_rank)
    if (
        eff_tp_size > 1
        and 0 <= eff_tp_rank < eff_tp_size
        and (num_rows % (64 * eff_tp_size)) == 0
        and ((num_rows // eff_tp_size) % align) == 0
    ):
        part = num_rows // eff_tp_size
        r0 = eff_tp_rank * part
        r1 = r0 + part
        return _dequantize_linear_to_bf16_tensor(
            ckpt,
            logical_name,
            chunk_rows=chunk_rows,
            row_start=r0,
            row_end=r1,
            return_full_with_slice=not return_local_slice,
        )

    return _dequantize_linear_to_bf16_tensor(
        ckpt,
        logical_name,
        chunk_rows=chunk_rows,
        row_start=0,
        row_end=num_rows,
        return_full_with_slice=False,
    )


def _is_unquantized_mtp_head_tensor(logical_name: str, rec: dict[str, Any]) -> bool:
    return rec.get("role") == "mtp" and (
        ".markov_head." in logical_name or ".confidence_head." in logical_name
    )


_UNQUANTIZED_VLLM_LINEAR_SUFFIXES: tuple[str, ...] = (
    ".attn.indexer.wk",
    ".attn.indexer.wk.weight",
    ".attn.indexer.weights_proj",
    ".attn.indexer.weights_proj.weight",
    ".attn.compressor.wkv",
    ".attn.compressor.wkv.weight",
    ".attn.compressor.wgate",
    ".attn.compressor.wgate.weight",
)


def _is_unquantized_vllm_linear_tensor(logical_name: str, rec: dict[str, Any]) -> bool:
    """Return True for FITQ 2.0 quantized weights whose vLLM module hardcodes ``quant_config=None``.

    In vLLM's ``deepseek_v41`` model, ``DeepseekV4Indexer.wk``,
    ``DeepseekV4Indexer.weights_proj``, and ``DeepseekCompressor.fused_wkv_wgate``
    instantiate with ``quant_config=None`` so ``Fitq2Config.get_quant_method`` is
    never called for them. When FITQ 2.0 stores any of those tensors as ``packed``
    or ``plain8`` (e.g. ``layers.{2,8,14}.attn.indexer.wk.weight`` in ``fq4``),
    they must be dequantized to BF16 during shard iteration rather than skipped.
    """
    if _is_unquantized_mtp_head_tensor(logical_name, rec):
        return True
    return logical_name.endswith(_UNQUANTIZED_VLLM_LINEAR_SUFFIXES)


def iter_fitq2_safetensors_shard(
    path: str | Path,
    *,
    should_skip: Any = None,
    disk_engram_offload: bool = False,
    dequant_head: bool | None = None,
    dequant_vision: bool = True,
    dequant_embedding: bool | None = None,
    should_dequant: Any = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Zero-mmap iterator over a FITQ 2.0 safetensors shard for vLLM's weight loader.

    * Skips ``__fitq_pad_*``, ``__fitq_shard_pad``, and all FITQ 2.0 quantized
      parts (``packed``, ``plain8``, ``signs``) — except:
        - ``role == "head"`` when ``dequant_head=True`` (unquantized ``ParallelLMHead``),
        - ``role == "vision"`` when ``dequant_vision=True`` (``DeepseekV4ViT`` /
          ``DeepseekV4Aligner`` instantiate with ``quant_config=None``),
        - ``role == "embedding"`` (``int8row``/``packedrow`` ``VocabParallelEmbedding``),
        - unquantized MTP head factors (``markov_head.*``, ``confidence_head.*``).
    * Yields ``exact`` tensors read via ``os.preadv`` (never mmaps giant shards;
      ``VISION_MODE="exact"`` passes straight through with zero decode overhead).
    * For FITQ 2.0 ``int8row``, ``packedrow``, AND ``exact`` (e.g. ``196.6 GB``
      ``F8_E4M3`` or ``126.7 GB`` ``BF16``) Engram tables when
      ``disk_engram_offload=True``, yields 0-row sentinels carrying
      ``_fitq2_engram_table_spec: Fitq2DiskEngramSpec`` (and skips any companion
      ``.scale`` tensor) so ``DiskOffloadEngramTable`` binds ``Fitq2TableReader``
      with near-zero host RAM.
    """
    loader = _get_loader_mod()
    raw_path = Path(path)
    folder = raw_path.parent
    st_path = raw_path.resolve()
    hdr, data_base = _read_st_header_no_mmap(st_path)
    if not is_fitq2_model_dir(folder):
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

    eff_dequant_head = (
        (os.environ.get("VLLM_FITQ2_LM_HEAD_A8", "0").strip() != "1")
        if dequant_head is None
        else bool(dequant_head)
    )
    eff_dequant_embedding = (
        (os.environ.get("VLLM_FITQ2_EMBED_INT8", "0").strip() != "1")
        if dequant_embedding is None
        else bool(dequant_embedding)
    )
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
                role = rec.get("role")
                if logical_name in companion_scale_skip:
                    continue
                if kind == "signs":
                    continue
                if kind in ("packed", "plain8"):
                    if eff_dequant_head and role == "head":
                        if logical_name in emitted_decoded:
                            continue
                        emitted_decoded.add(logical_name)
                        if should_skip is not None and should_skip(logical_name):
                            continue
                        assert ckpt is not None
                        yield logical_name, _dequantize_head_to_bf16_tensor(ckpt, logical_name)
                    elif (
                        (dequant_vision and role == "vision")
                        or _is_unquantized_vllm_linear_tensor(logical_name, rec)
                        or (should_dequant is not None and should_dequant(logical_name))
                    ):
                        if logical_name in emitted_decoded:
                            continue
                        emitted_decoded.add(logical_name)
                        if should_skip is not None and should_skip(logical_name):
                            continue
                        assert ckpt is not None
                        yield logical_name, _dequantize_linear_to_bf16_tensor(ckpt, logical_name)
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
                    elif (
                        (eff_dequant_embedding and role == "embedding")
                        or (dequant_vision and role == "vision")
                        or _is_unquantized_mtp_head_tensor(logical_name, rec)
                    ):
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


def _get_or_grow_fitq2_engram_buffers(
    table: Any,
    num_unique: int,
    num_rows: int,
    dim: int,
    out_dtype: torch.dtype,
    pin: bool,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Return reusable ``(uniq_f32, gather_f32, host_stage_tensor)`` buffers on ``table``.

    ``host_stage_tensor`` is allocated with ``pin_memory=True`` when targeting CUDA so
    ``out.copy_(..., non_blocking=True)`` performs a true async H2D DMA transfer.
    """
    uniq_buf: np.ndarray | None = getattr(table, "_fitq2_uniq_f32", None)
    if uniq_buf is None or uniq_buf.shape[0] < num_unique or uniq_buf.shape[1] != dim:
        cap = max(num_unique, 256 if uniq_buf is None else uniq_buf.shape[0] * 2)
        uniq_buf = np.empty((cap, dim), dtype=np.float32)
        table._fitq2_uniq_f32 = uniq_buf

    gather_buf: np.ndarray | None = getattr(table, "_fitq2_gather_f32", None)
    if gather_buf is None or gather_buf.shape[0] < num_rows or gather_buf.shape[1] != dim:
        cap = max(num_rows, 256 if gather_buf is None else gather_buf.shape[0] * 2)
        gather_buf = np.empty((cap, dim), dtype=np.float32)
        table._fitq2_gather_f32 = gather_buf

    host_stage: torch.Tensor | None = getattr(table, "_fitq2_pinned_stage", None)
    need_new = (
        host_stage is None
        or host_stage.shape[0] < num_rows
        or host_stage.shape[1] != dim
        or host_stage.dtype != out_dtype
        or (pin and hasattr(host_stage, "is_pinned") and not host_stage.is_pinned())
    )
    if need_new:
        cap = max(num_rows, 256 if host_stage is None else host_stage.shape[0] * 2)
        if pin:
            try:
                host_stage = torch.empty(
                    (cap, dim), dtype=out_dtype, device="cpu", pin_memory=True
                )
            except Exception:
                host_stage = torch.empty((cap, dim), dtype=out_dtype, device="cpu")
        else:
            host_stage = torch.empty((cap, dim), dtype=out_dtype, device="cpu")
        table._fitq2_pinned_stage = host_stage

    return uniq_buf[:num_unique], gather_buf[:num_rows], host_stage[:num_rows]


def stage_fitq2_engram_layer(
    table: Any,
    engram: Any,
    unique_ids_np: np.ndarray,
    row_map: torch.Tensor,
    num_tokens: int,
    num_tokens_after_padding: int,
    part_n_hash_cols: int,
) -> None:
    """Read and dequantize unique FITQ 2.0 Engram rows into ``engram.staged_rows``.

    Uses cached RAM scales + multi-threaded ``pread`` in ``Fitq2TableReader.read_rows``
    into preallocated buffers and a pinned host staging tensor for async H2D copy.
    """
    out = engram.staged_rows[:num_tokens]
    num_unique = int(unique_ids_np.size)
    if num_unique == 0:
        out.zero_()
    else:
        reader = table._fitq2_reader
        assert reader is not None
        dim = int(reader.dim)
        num_rows = num_tokens * part_n_hash_cols
        is_cuda = out.device.type == "cuda"
        uniq_f32, gathered, host_stage = _get_or_grow_fitq2_engram_buffers(
            table, num_unique, num_rows, dim, out.dtype, pin=is_cuda
        )
        reader.read_rows(unique_ids_np, out=uniq_f32, out_dtype=np.float32)
        rm = row_map[:num_rows].to(torch.int64)
        valid = rm >= 0
        gathered.fill(0.0)
        if bool(valid.any()):
            rm_np = rm.numpy()
            v_np = valid.numpy()
            gathered[v_np] = uniq_f32[rm_np[v_np]]
        host_stage.copy_(torch.from_numpy(gathered))
        out.copy_(
            host_stage.view(num_tokens, part_n_hash_cols, dim),
            non_blocking=is_cuda,
        )
    if num_tokens_after_padding > num_tokens:
        engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()
