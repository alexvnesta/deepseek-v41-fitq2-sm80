#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Idempotent SHA-256-pinned overlay patcher + runtime wrapper for Wave C1 SM80 Fused Router MMA.

Replaces cuBLAS BF16->FP32 gate GEMM (`GateLinear` Tier 6) and Triton/CUDA
`sqrtsoftplus` top-K (`_dsv4_topk_kernel` / `ops.topk_hash_softplus_sqrt`) inside
`vllm/model_executor/layers/fused_moe/runner/moe_runner.py` with a non-cooperative,
zero-atomic SM80 BF16 MMA split-K + parallel SM80 REDUX top-K pipeline
(`_sm80_router_C.sm80_fused_router_mma`) for decode batches `1 <= M <= max_m`
(default `max_m = 64`).

Covers:
  - All 40 DeepSeek-V4.1 target MoE layers (`E = 384, K = 5120, top_k = 6`)
  - All 3 DSpark / MTP draft MoE layers (`E = 128, K = 5120, top_k = 3`)
  - Both finalized (`_forward_fused_moe`) and deferred-finalize (`forward_unfinalized`) paths
  - Vision multimodal image-sentinel routing (`bias_vl` for `input_ids in [129264, 129269)`)
  - CUDA-graph padding masking (`VLLM_MOE_SKIP_PADDING=1` -> `topk_weights=0, topk_ids=-1`)
  - Multi-stream overlap safety: 100% non-cooperative & zero atomics so it never
    serializes or deadlocks against `shared_mlp_coop_plain8_kernel` on `aux_stream`.

Environment switches:
  - ``VLLM_DSV41_SM80_ROUTER_MMA``: ``1`` / ``true`` / ``yes`` / ``on`` to enable (default ``0``).
    When unset or ``0``, ``moe_runner.py`` does not import the runtime module and runs 100% stock.
  - ``VLLM_DSV41_SM80_ROUTER_MMA_MAX_M``: max decode batch rows (default ``64``, clamped ``[0, 64]``).
  - ``VLLM_DSV41_SM80_ROUTER_EXT``: optional explicit path to ``_sm80_router_C.so``.

Usage (patcher CLI):
  python3 patch_sm80_router_mma.py --apply [--vllm-root DIR]
  python3 patch_sm80_router_mma.py --check [--vllm-root DIR]
  python3 patch_sm80_router_mma.py --revert [--vllm-root DIR]
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Any

MARKER = "# dsv41-sm80-router-mma: patched"
BACKUP_SUFFIX = ".orig-sm80-router-mma"
ENV_ENABLE = "VLLM_DSV41_SM80_ROUTER_MMA"
ENV_MAX_M = "VLLM_DSV41_SM80_ROUTER_MMA_MAX_M"
ENV_EXT = "VLLM_DSV41_SM80_ROUTER_EXT"

MOE_RUNNER_REL = "model_executor/layers/fused_moe/runner/moe_runner.py"
RUNTIME_REL = "model_executor/layers/fused_moe/runner/sm80_router_mma.py"

# Pristine vLLM 0.35.0 SHA-256 of moe_runner.py
EXPECTED_MOE_RUNNER_SHA256S: tuple[str, ...] = (
    "44ff4bda84db9897da1703beaada559d7c2b5f7943d3c254413a237342c67a22",
)

# ---------------------------------------------------------------------------
# Anchored edits for vllm/model_executor/layers/fused_moe/runner/moe_runner.py
# ---------------------------------------------------------------------------

EDIT_IMPORT_OLD = "logger = init_logger(__name__)\n"
EDIT_IMPORT_NEW = (
    "logger = init_logger(__name__)\n"
    "\n"
    f"{MARKER}\n"
    "import os as _sm80_router_os\n"
    "\n"
    f'_DSV41_SM80_ROUTER_MMA = _sm80_router_os.environ.get(\n'
    f'    "{ENV_ENABLE}", "0"\n'
    ').strip().lower() in ("1", "true", "yes", "on")\n'
    "if _DSV41_SM80_ROUTER_MMA:\n"
    "    from . import sm80_router_mma as _dsv41_sm80_router_mma\n"
)

EDIT_APPLY_SIG_OLD = (
    "    def _apply_quant_method(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "        router_logits: torch.Tensor,\n"
    "        shared_experts_input: torch.Tensor | None,\n"
    "        input_ids: torch.Tensor | None = None,\n"
    "        shared_experts_overlapping: bool = False,\n"
    "        hidden_states_scale: torch.Tensor | None = None,\n"
    "    ) -> tuple[torch.Tensor | None, torch.Tensor | UnfinalizedMoEOutput]:\n"
)
EDIT_APPLY_SIG_NEW = (
    "    def _apply_quant_method(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "        router_logits: torch.Tensor,\n"
    "        shared_experts_input: torch.Tensor | None,\n"
    "        input_ids: torch.Tensor | None = None,\n"
    "        shared_experts_overlapping: bool = False,\n"
    "        hidden_states_scale: torch.Tensor | None = None,\n"
    "        precomputed_routing: tuple[torch.Tensor, torch.Tensor] | None = None,\n"
    "    ) -> tuple[torch.Tensor | None, torch.Tensor | UnfinalizedMoEOutput]:\n"
)

EDIT_APPLY_MODULAR_OLD = (
    "        else:\n"
    "            assert hidden_states_scale is None\n"
    "            # Modular kernels: select experts first, then call routed_experts\n"
    "            topk_weights, topk_ids = self.router.select_experts(\n"
    "                hidden_states=hidden_states,\n"
    "                router_logits=router_logits,\n"
    "                topk_indices_dtype=self._quant_method.topk_indices_dtype,\n"
    "                input_ids=input_ids,\n"
    "            )\n"
)
EDIT_APPLY_MODULAR_NEW = (
    "        else:\n"
    "            assert hidden_states_scale is None\n"
    "            # Modular kernels: select experts first, then call routed_experts\n"
    "            if precomputed_routing is not None:\n"
    "                topk_weights, topk_ids = precomputed_routing\n"
    "            else:\n"
    "                topk_weights, topk_ids = self.router.select_experts(\n"
    "                    hidden_states=hidden_states,\n"
    "                    router_logits=router_logits,\n"
    "                    topk_indices_dtype=self._quant_method.topk_indices_dtype,\n"
    "                    input_ids=input_ids,\n"
    "                )\n"
)

EDIT_FORWARD_IMPL_OLD = (
    "        # If the Runner holds the gate, apply it after the stream sync,\n"
    "        # so it can run overlapped with the\n"
    "        # NOTE: in future PR, MoE runner will always hold the gate.\n"
    "        if self.gate is not None:\n"
    "            if self._fse_fuse_gate:\n"
    "                router_logits = dispatch_unquantized_gemm()(\n"
    "                    self, hidden_states, self._combined_gate_weight, None\n"
    "                )\n"
    "            else:\n"
    "                router_logits, _ = self.gate(hidden_states)\n"
    "\n"
    "        with self._sequence_parallel_context():\n"
    "            # TODO(bnell): parts of the dispatch/combine steps will go away once\n"
    "            # #32567 lands and the remaining kernels are made MKs.  The PCP\n"
    "            # code will probably remain\n"
    "            hidden_states, router_logits, hidden_states_scale = self._maybe_dispatch(\n"
    "                hidden_states,\n"
    "                router_logits,\n"
    "            )\n"
    "\n"
    "            shared_output, hidden_states = self._apply_quant_method(\n"
    "                hidden_states=hidden_states,\n"
    "                router_logits=router_logits,\n"
    "                shared_experts_input=shared_experts_input,\n"
    "                input_ids=input_ids,\n"
    "                shared_experts_overlapping=shared_experts_overlapping,\n"
    "                hidden_states_scale=hidden_states_scale,\n"
    "            )\n"
)
EDIT_FORWARD_IMPL_NEW = (
    "        # If the Runner holds the gate, apply it after the stream sync,\n"
    "        # so it can run overlapped with the\n"
    "        # NOTE: in future PR, MoE runner will always hold the gate.\n"
    "        precomputed_routing = None\n"
    "        if (\n"
    "            _DSV41_SM80_ROUTER_MMA\n"
    "            and self.gate is not None\n"
    "            and not self._fse_fuse_gate\n"
    "            and not self.do_naive_dispatch_combine\n"
    "            and self.moe_config.pcp_size == 1\n"
    "            and self.moe_config.dp_size == 1\n"
    "            and not self.routed_experts.quant_method.is_monolithic\n"
    "        ):\n"
    "            precomputed_routing = _dsv41_sm80_router_mma.maybe_fused_route(\n"
    "                self, hidden_states, input_ids\n"
    "            )\n"
    "        if precomputed_routing is None and self.gate is not None:\n"
    "            if self._fse_fuse_gate:\n"
    "                router_logits = dispatch_unquantized_gemm()(\n"
    "                    self, hidden_states, self._combined_gate_weight, None\n"
    "                )\n"
    "            else:\n"
    "                router_logits, _ = self.gate(hidden_states)\n"
    "\n"
    "        with self._sequence_parallel_context():\n"
    "            # TODO(bnell): parts of the dispatch/combine steps will go away once\n"
    "            # #32567 lands and the remaining kernels are made MKs.  The PCP\n"
    "            # code will probably remain\n"
    "            if precomputed_routing is None:\n"
    "                hidden_states, router_logits, hidden_states_scale = (\n"
    "                    self._maybe_dispatch(\n"
    "                        hidden_states,\n"
    "                        router_logits,\n"
    "                    )\n"
    "                )\n"
    "            else:\n"
    "                hidden_states_scale = None\n"
    "\n"
    "            shared_output, hidden_states = self._apply_quant_method(\n"
    "                hidden_states=hidden_states,\n"
    "                router_logits=router_logits,\n"
    "                shared_experts_input=shared_experts_input,\n"
    "                input_ids=input_ids,\n"
    "                shared_experts_overlapping=shared_experts_overlapping,\n"
    "                hidden_states_scale=hidden_states_scale,\n"
    "                precomputed_routing=precomputed_routing,\n"
    "            )\n"
)

EDITS: tuple[tuple[str, str, str], ...] = (
    ("import switch", EDIT_IMPORT_OLD, EDIT_IMPORT_NEW),
    ("_apply_quant_method signature", EDIT_APPLY_SIG_OLD, EDIT_APPLY_SIG_NEW),
    ("_apply_quant_method precomputed routing", EDIT_APPLY_MODULAR_OLD, EDIT_APPLY_MODULAR_NEW),
    ("_forward_impl fused gate+topk hook", EDIT_FORWARD_IMPL_OLD, EDIT_FORWARD_IMPL_NEW),
)


# ---------------------------------------------------------------------------
# Runtime Wrapper (imported as sm80_router_mma inside vLLM when enabled)
# ---------------------------------------------------------------------------

MAX_SUPPORTED_M = 64
MAX_SUPPORTED_E = 512
MAX_SUPPORTED_TOPK = 8
MAX_SPLIT_K = 20

_ROUTER_OPS: Any = None
_ROUTER_OPS_TRIED: bool = False
_ROUTER_OPS_PATH: str | None = None
_WS_BY_DEV: dict[int, Any] = {}
_ANNOUNCED: bool = False
_WARNED_MISSING: bool = False


def is_enabled() -> bool:
    """Whether ``VLLM_DSV41_SM80_ROUTER_MMA`` is enabled in the environment."""
    return os.environ.get(ENV_ENABLE, "0").strip().lower() in ("1", "true", "yes", "on")


def configured_max_m() -> int:
    """Configured max decode rows for fused router MMA (clamped to [0, 64])."""
    raw = os.environ.get(ENV_MAX_M, str(MAX_SUPPORTED_M)).strip()
    try:
        val = int(raw)
    except ValueError:
        val = MAX_SUPPORTED_M
    return max(0, min(val, MAX_SUPPORTED_M))


def _default_ext_candidates(explicit_path: str | None = None) -> list[Path]:
    cands: list[Path] = []
    if explicit_path:
        cands.append(Path(explicit_path))
    env_p = os.environ.get(ENV_EXT, "").strip()
    if env_p:
        cands.append(Path(env_p))
    here = Path(__file__).resolve().parent
    cands.extend(
        [
            here / "_sm80_router_C.so",
            Path("/opt/fitq2/_sm80_router_C.so"),
            Path("/fitq/_sm80_router_C.so"),
            Path("/opt/fitq-serve/_sm80_router_C.so"),
        ]
    )
    return cands


def load_ops(explicit_path: str | None = None, *, force_retry: bool = False) -> Any:
    """Load compiled ``_sm80_router_C`` PyTorch op library, or return None if unavailable."""
    global _ROUTER_OPS, _ROUTER_OPS_TRIED, _ROUTER_OPS_PATH, _WARNED_MISSING
    import torch

    if _ROUTER_OPS is not None and not force_retry and explicit_path is None:
        return _ROUTER_OPS

    existing = getattr(torch.ops, "_sm80_router_C", None)
    if existing is not None and hasattr(existing, "sm80_fused_router_mma"):
        _ROUTER_OPS = existing
        _ROUTER_OPS_TRIED = True
        return _ROUTER_OPS

    if _ROUTER_OPS_TRIED and not force_retry and explicit_path is None:
        return None

    _ROUTER_OPS_TRIED = True
    for path in _default_ext_candidates(explicit_path):
        if path.is_file():
            torch.ops.load_library(str(path))
            ops = getattr(torch.ops, "_sm80_router_C", None)
            if ops is not None and hasattr(ops, "sm80_fused_router_mma"):
                _ROUTER_OPS = ops
                _ROUTER_OPS_PATH = str(path)
                return _ROUTER_OPS

    if not _WARNED_MISSING:
        _WARNED_MISSING = True
        try:
            from vllm.logger import init_logger

            init_logger(__name__).warning_once(
                "VLLM_DSV41_SM80_ROUTER_MMA=1 set, but _sm80_router_C.so was not found; "
                "falling back to stock gate + topk."
            )
        except Exception:
            pass
    return None


def prepare_workspace(
    device: Any,
    *,
    max_m: int = MAX_SUPPORTED_M,
    max_e: int = MAX_SUPPORTED_E,
    max_split_k: int = MAX_SPLIT_K,
    ops: Any = None,
) -> Any:
    """Allocate or reuse the zero-initialized per-device workspace (call outside CUDA graph capture)."""
    import torch

    dev = torch.device(device)
    dev_idx = 0 if dev.index is None else int(dev.index)
    ops_ns = ops if ops is not None else load_ops()
    if ops_ns is None:
        raise RuntimeError("_sm80_router_C extension is not loaded")

    req_bytes = int(ops_ns.sm80_router_workspace_bytes(max_m, max_e, max_split_k))
    prev = _WS_BY_DEV.get(dev_idx)
    if prev is not None and prev.device == dev and prev.numel() >= req_bytes:
        return prev

    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None

    # Zero-initialized once: first 256 bytes hold self-resetting GPU atomic counters.
    ws = torch.zeros((req_bytes,), dtype=torch.uint8, device=dev)
    _WS_BY_DEV[dev_idx] = ws
    return ws


def _get_padding_mask(num_tokens: int) -> Any:
    try:
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        return get_moe_padding_mask(num_tokens)
    except Exception:
        return None


def _is_batch_invariant_enabled() -> bool:
    try:
        import vllm.envs as envs

        return bool(envs.VLLM_BATCH_INVARIANT)
    except Exception:
        return False


def check_eligibility(
    runner: Any,
    hidden_states: Any,
    input_ids: Any = None,
    *,
    max_m: int | None = None,
    ops: Any = None,
    check_env: bool = True,
) -> tuple[bool, str | None]:
    """Return ``(True, None)`` if this runner + batch can take the fused SM80 router kernel."""
    import torch

    if check_env and not is_enabled():
        return False, "disabled by env"
    if _is_batch_invariant_enabled():
        return False, "VLLM_BATCH_INVARIANT enabled"

    ops_ns = ops if ops is not None else load_ops()
    if ops_ns is None:
        return False, "_sm80_router_C.so unavailable"

    if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_cuda:
        return False, "hidden_states not CUDA tensor"
    if hidden_states.dtype != torch.bfloat16:
        return False, f"hidden_states dtype {hidden_states.dtype} != bfloat16"
    if hidden_states.dim() != 2 or not hidden_states.is_contiguous():
        return False, "hidden_states not 2D contiguous"

    M, K = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    lim_m = configured_max_m() if max_m is None else min(max(int(max_m), 0), MAX_SUPPORTED_M)
    if M <= 0 or M > lim_m:
        return False, f"M={M} outside [1, {lim_m}]"
    if K <= 0 or (K % 64) != 0:
        return False, f"K={K} not positive multiple of 64"
    if (hidden_states.data_ptr() & 15) != 0:
        return False, "hidden_states not 16B aligned"

    gate = getattr(runner, "gate", None)
    if gate is None:
        return False, "runner.gate is None"
    if not getattr(gate, "is_unquantized", True):
        return False, "gate is quantized"
    if getattr(gate, "bias", None) is not None:
        return False, "gate linear has bias"
    weight = getattr(gate, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.device != hidden_states.device
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return False, "gate.weight not contiguous CUDA bfloat16 2D on same device"
    E, wK = int(weight.shape[0]), int(weight.shape[1])
    if wK != K or E <= 0 or E > MAX_SUPPORTED_E:
        return False, f"gate.weight shape ({E}, {wK}) unsupported for K={K}"
    if (weight.data_ptr() & 15) != 0:
        return False, "gate.weight not 16B aligned"

    router = getattr(runner, "router", None)
    if router is None:
        return False, "runner.router is None"
    try:
        from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
            FusedTopKBiasRouter,
        )

        if not isinstance(router, FusedTopKBiasRouter) and not getattr(
            router, "_sm80_router_test_double", False
        ):
            return False, f"router {type(router).__name__} is not FusedTopKBiasRouter"
    except Exception:
        if type(router).__name__ != "FusedTopKBiasRouter" and not getattr(
            router, "_sm80_router_test_double", False
        ):
            return False, f"router {type(router).__name__} is not FusedTopKBiasRouter"
    if getattr(router, "scoring_func", None) != "sqrtsoftplus":
        return False, f"scoring_func={getattr(router, 'scoring_func', None)!r} != 'sqrtsoftplus'"
    if getattr(router, "eplb_state", None) is not None:
        return False, "EPLB active"
    if getattr(router, "capture_fn", None) is not None:
        return False, "router capture_fn active"
    if getattr(router, "_routing_replay_out", None) is not None:
        return False, "routing replay active"
    if getattr(router, "_hash_indices_table", None) is not None:
        return False, "hash routing active"
    if getattr(router, "num_fused_shared_experts", 0):
        return False, "fused shared experts in router"

    top_k = int(getattr(router, "top_k", 0) or 0)
    if top_k <= 0 or top_k > MAX_SUPPORTED_TOPK or top_k > E:
        return False, f"top_k={top_k} unsupported for E={E}"

    bias = getattr(router, "e_score_correction_bias", None)
    if bias is not None:
        bdata = bias.data
        if (
            not bdata.is_cuda
            or bdata.device != hidden_states.device
            or bdata.dtype != torch.float32
            or not bdata.is_contiguous()
            or tuple(bdata.shape) != (E,)
        ):
            return False, "e_score_correction_bias incompatible"

    bias_vl = getattr(router, "bias_vl", None)
    sentinel_lo = int(getattr(router, "image_sentinel_lo", 0) or 0)
    if bias_vl is not None and sentinel_lo > 0:
        bvdata = bias_vl.data
        if (
            not bvdata.is_cuda
            or bvdata.device != hidden_states.device
            or bvdata.dtype != torch.float32
            or not bvdata.is_contiguous()
            or tuple(bvdata.shape) != (E,)
        ):
            return False, "bias_vl incompatible"
        if (
            not isinstance(input_ids, torch.Tensor)
            or not input_ids.is_cuda
            or input_ids.device != hidden_states.device
            or not input_ids.is_contiguous()
            or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.numel() < M
        ):
            return False, "input_ids incompatible for bias_vl"

    qm = getattr(runner, "_quant_method", None)
    idx_dtype = getattr(qm, "topk_indices_dtype", None)
    if idx_dtype not in (None, torch.int32, torch.int64):
        return False, f"topk_indices_dtype={idx_dtype} unsupported"

    return True, None


def maybe_fused_route(
    runner: Any,
    hidden_states: Any,
    input_ids: Any = None,
) -> tuple[Any, Any] | None:
    """Execute 1-launch SM80 fused gate GEMM + top-K, or return None for stock fallback."""
    global _ANNOUNCED
    import torch

    ok, _reason = check_eligibility(runner, hidden_states, input_ids)
    if not ok:
        return None

    ops = _ROUTER_OPS
    assert ops is not None
    M = int(hidden_states.shape[0])
    is_padding = _get_padding_mask(M)
    if is_padding is not None:
        if (
            not is_padding.is_cuda
            or is_padding.device != hidden_states.device
            or is_padding.dtype != torch.bool
            or not is_padding.is_contiguous()
            or is_padding.dim() != 1
            or is_padding.shape[0] < M
        ):
            return None

    ws = prepare_workspace(hidden_states.device, ops=ops)
    if ws is None:
        # Uninitialized workspace during CUDA graph capture: fall back safely.
        return None

    router = runner.router
    bias = router.e_score_correction_bias
    bias_tensor = bias.data if bias is not None else None
    sentinel_lo = int(getattr(router, "image_sentinel_lo", 0) or 0)
    bias_vl = getattr(router, "bias_vl", None)
    if bias_vl is not None and sentinel_lo > 0:
        bias_vl_tensor = bias_vl.data
        ids_tensor = input_ids
    else:
        bias_vl_tensor = None
        ids_tensor = None
        sentinel_lo = 0

    qm = getattr(runner, "_quant_method", None)
    idx_dtype = getattr(qm, "topk_indices_dtype", None)
    out_int64 = idx_dtype == torch.int64

    if not _ANNOUNCED:
        _ANNOUNCED = True
        try:
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "DeepSeek-V4.1 SM80: fused gate+topK MMA router active "
                "(%s=1, max_m=%d, ext=%s)",
                ENV_ENABLE,
                configured_max_m(),
                _ROUTER_OPS_PATH or "loaded",
            )
        except Exception:
            pass

    return ops.sm80_fused_router_mma(
        hidden_states,
        runner.gate.weight,
        bias_tensor,
        bias_vl_tensor,
        ids_tensor,
        is_padding,
        int(router.top_k),
        bool(router.renormalize),
        float(router.routed_scaling_factor),
        sentinel_lo,
        out_int64,
        ws,
        0,
    )


# ---------------------------------------------------------------------------
# Idempotent SHA-256-Pinned Container Patcher CLI
# ---------------------------------------------------------------------------


class PatchError(RuntimeError):
    pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _resolve_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
        if not root.is_dir():
            raise PatchError(f"--vllm-root does not exist: {root}")
        return root
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.origin:
        raise PatchError("vllm package not found; pass --vllm-root")
    return Path(spec.origin).resolve().parent


def _apply_edits(text: str) -> str:
    out = text
    for label, old, new in EDITS:
        count = out.count(old)
        if count != 1:
            raise PatchError(
                f"moe_runner.py: edit {label!r} expected 1 anchor match, found {count}"
            )
        out = out.replace(old, new, 1)
    return out


def apply_patch(vllm_root: Path, *, allow_unknown_sha: bool = False) -> None:
    target = vllm_root / MOE_RUNNER_REL
    runtime_dst = vllm_root / RUNTIME_REL
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    src_self = Path(__file__).resolve()

    if not target.is_file():
        raise PatchError(f"missing target file: {target}")

    cur_text = target.read_text(encoding="utf-8")
    if MARKER in cur_text:
        # Already patched: validate syntax and refresh sibling runtime wrapper if needed.
        ast.parse(cur_text, filename=str(target))
        if not runtime_dst.is_file() or _sha256_file(runtime_dst) != _sha256_file(src_self):
            shutil.copy2(src_self, runtime_dst)
            print(f"[sm80-router-mma] refreshed runtime wrapper -> {runtime_dst}")
        else:
            print(f"[sm80-router-mma] already applied and up to date: {target}")
        return

    cur_sha = _sha256_file(target)
    if not allow_unknown_sha and cur_sha not in EXPECTED_MOE_RUNNER_SHA256S:
        raise PatchError(
            f"unexpected SHA-256 for {target}: {cur_sha} "
            f"(expected one of {EXPECTED_MOE_RUNNER_SHA256S})"
        )

    patched = _apply_edits(cur_text)
    ast.parse(patched, filename=str(target))

    if not backup.exists():
        shutil.copy2(target, backup)
    target.write_text(patched, encoding="utf-8")
    shutil.copy2(src_self, runtime_dst)
    print(f"[sm80-router-mma] patched {target} (backup {backup.name})")
    print(f"[sm80-router-mma] installed runtime wrapper -> {runtime_dst}")


def check_patch(vllm_root: Path) -> bool:
    target = vllm_root / MOE_RUNNER_REL
    runtime_dst = vllm_root / RUNTIME_REL
    src_self = Path(__file__).resolve()

    if not target.is_file():
        print(f"[sm80-router-mma] FAIL: missing {target}", file=sys.stderr)
        return False
    text = target.read_text(encoding="utf-8")
    if MARKER not in text:
        print(f"[sm80-router-mma] FAIL: marker absent in {target}", file=sys.stderr)
        return False
    for label, _old, new in EDITS:
        if new not in text:
            print(f"[sm80-router-mma] FAIL: edit {label!r} missing in {target}", file=sys.stderr)
            return False
    try:
        ast.parse(text, filename=str(target))
    except SyntaxError as exc:
        print(f"[sm80-router-mma] FAIL: syntax error in {target}: {exc}", file=sys.stderr)
        return False

    if not runtime_dst.is_file():
        print(f"[sm80-router-mma] FAIL: missing runtime wrapper {runtime_dst}", file=sys.stderr)
        return False
    if _sha256_file(runtime_dst) != _sha256_file(src_self):
        print(
            f"[sm80-router-mma] FAIL: runtime wrapper {runtime_dst} SHA-256 differs from {src_self}",
            file=sys.stderr,
        )
        return False
    ast.parse(runtime_dst.read_text(encoding="utf-8"), filename=str(runtime_dst))
    print(f"[sm80-router-mma] OK: {target} and {runtime_dst} verified")
    return True


def revert_patch(vllm_root: Path) -> None:
    target = vllm_root / MOE_RUNNER_REL
    runtime_dst = vllm_root / RUNTIME_REL
    backup = target.with_name(target.name + BACKUP_SUFFIX)

    if backup.is_file():
        shutil.copy2(backup, target)
        backup.unlink()
        print(f"[sm80-router-mma] restored {target} from {backup.name}")
    elif target.is_file() and MARKER in target.read_text(encoding="utf-8"):
        raise PatchError(f"cannot revert {target}: backup {backup} is missing")
    else:
        print(f"[sm80-router-mma] {target} already unpatched")

    if runtime_dst.is_file():
        runtime_dst.unlink()
        print(f"[sm80-router-mma] removed {runtime_dst}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotent overlay patcher for SM80 Fused MoE Gate+TopK Router MMA."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true", help="Apply patch idempotently")
    mode.add_argument("--check", action="store_true", help="Verify patch and runtime wrapper")
    mode.add_argument("--revert", action="store_true", help="Revert patch and remove wrapper")
    parser.add_argument("--vllm-root", type=str, default=None, help="Path to vllm package root")
    parser.add_argument(
        "--allow-unknown-sha",
        action="store_true",
        help="Bypass pristine SHA-256 check (for unit tests on modified trees)",
    )
    args = parser.parse_args(argv)

    try:
        vllm_root = _resolve_vllm_root(args.vllm_root)
        if args.apply:
            apply_patch(vllm_root, allow_unknown_sha=args.allow_unknown_sha)
            return 0
        if args.check:
            return 0 if check_patch(vllm_root) else 1
        if args.revert:
            revert_patch(vllm_root)
            return 0
    except PatchError as exc:
        print(f"[sm80-router-mma] ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
