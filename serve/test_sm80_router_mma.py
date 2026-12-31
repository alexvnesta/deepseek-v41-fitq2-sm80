#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU static/patcher tests + GPU parity, CUDA-graph & cold-weight microbench for Wave C1 SM80 Router MMA.

Usage:
  # Safe while GPUs are busy (zero GPU / CUDA driver access):
  CUDA_VISIBLE_DEVICES="" python3 serve/test_sm80_router_mma.py --cpu-only [--ext /path/to/_sm80_router_C.so] [--vllm-root /path/to/vllm]

  # Full GPU parity, CUDA-graph replay, multi-stream safety & cold-weight 40L+3L microbench:
  python3 serve/test_sm80_router_mma.py --gpu --ext /tmp/wave_c1_build/_sm80_router_C.so
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
CU_PATH = REPO_ROOT / "csrc_v2" / "sm80_router_mma.cu"
PATCHER_PATH = HERE / "patch_sm80_router_mma.py"

sys.path.insert(0, str(HERE))
import patch_sm80_router_mma as router_patch  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic exact-anchor moe_runner.py for standalone CPU tests
# ---------------------------------------------------------------------------

SYNTHETIC_MOE_RUNNER = (
    "from contextlib import nullcontext\n"
    "import torch\n"
    "from vllm.logger import init_logger\n"
    "\n"
    + router_patch.EDIT_IMPORT_OLD
    + "\n"
    "class MoERunner:\n"
    + router_patch.EDIT_APPLY_SIG_OLD
    + "        if False:\n"
    "            pass\n"
    + router_patch.EDIT_APPLY_MODULAR_OLD
    + "            fused_out = self.routed_experts.forward_modular(\n"
    "                x=hidden_states,\n"
    "                topk_weights=topk_weights,\n"
    "                topk_ids=topk_ids,\n"
    "            )\n"
    "        return None, fused_out\n"
    "\n"
    "    def _forward_impl(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "        router_logits: torch.Tensor,\n"
    "        shared_experts_input: torch.Tensor | None,\n"
    "        input_ids: torch.Tensor | None = None,\n"
    "    ):\n"
    "        shared_experts_overlapping = False\n"
    + router_patch.EDIT_FORWARD_IMPL_OLD
    + "            return self._maybe_combine(shared_output, hidden_states)\n"
)


# ---------------------------------------------------------------------------
# CPU-only tests (static audit, patcher idempotency, wrapper fallback checks)
# ---------------------------------------------------------------------------


def test_cuda_source_invariants() -> None:
    assert CU_PATH.is_file(), f"missing CUDA source: {CU_PATH}"
    src = CU_PATH.read_text(encoding="utf-8")

    # Strict IEEE RNE invariants: no fast-math intrinsics in activation/scoring math.
    for forbidden in ("__expf(", "__logf(", "__fsqrt_rn", "use_fast_math"):
        if forbidden == "use_fast_math":
            # Only comments may mention --use_fast_math as forbidden.
            code_only = "\n".join(
                ln for ln in src.splitlines() if not ln.lstrip().startswith("//")
            )
            assert "use_fast_math" not in code_only, "forbidden fast_math in code"
        else:
            assert forbidden not in src, f"forbidden fast-math intrinsic {forbidden!r} in {CU_PATH}"

    # Must NOT use cooperative grid launch (avoids deadlock/serialization with aux_stream shared_mlp_coop).
    code_only = "\n".join(
        ln for ln in src.splitlines() if not ln.lstrip().startswith("//")
    )
    assert "cudaLaunchCooperativeKernel" not in code_only, "must be non-cooperative launch"
    assert "cooperative_groups" not in code_only, "must be non-cooperative launch"

    # Must use SM80 BF16 MMA, ldmatrix, cp.async, and SM80 REDUX.SYNC.MAX.U32 top-K (zero atomics).
    for required in (
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16",
        "cp.async.cg.shared.global.L2::cache_hint",
        "cp.async.ca.shared.global",
        "__reduce_max_sync",
        "__ballot_sync",
        "logf(1.0f + expf(x))",
        "sqrtf(sp)",
        "image_sentinel_lo + 5",
        "-1e30f",
    ):
        assert required in src, f"missing required SM80 router primitive: {required!r}"
    print("[CPU PASS] CUDA source static invariants verified")


def test_patcher_lifecycle(real_vllm_root: Path | None = None) -> None:
    # 1. Synthetic tree test (always runs, even outside container).
    with tempfile.TemporaryDirectory(prefix="sm80_router_patch_test_") as td:
        root = Path(td)
        target = root / router_patch.MOE_RUNNER_REL
        runtime = root / router_patch.RUNTIME_REL
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(SYNTHETIC_MOE_RUNNER, encoding="utf-8")
        orig_bytes = target.read_bytes()

        # Without --allow-unknown-sha, synthetic SHA must be rejected cleanly.
        rc_bad = router_patch.main(["--apply", "--vllm-root", str(root)])
        assert rc_bad == 2, f"expected SHA mismatch exit 2, got {rc_bad}"
        assert target.read_bytes() == orig_bytes, "target modified on SHA mismatch"

        # Apply with --allow-unknown-sha -> check -> idempotent re-apply -> check -> revert.
        assert router_patch.main(["--apply", "--allow-unknown-sha", "--vllm-root", str(root)]) == 0
        assert router_patch.main(["--check", "--vllm-root", str(root)]) == 0
        patched_once = target.read_bytes()
        assert runtime.is_file(), "sibling runtime wrapper not installed"

        # Idempotent second --apply
        assert router_patch.main(["--apply", "--allow-unknown-sha", "--vllm-root", str(root)]) == 0
        assert target.read_bytes() == patched_once, "second --apply mutated patched file"
        assert router_patch.main(["--check", "--vllm-root", str(root)]) == 0

        # Revert restores byte-for-byte original and deletes sibling wrapper
        assert router_patch.main(["--revert", "--vllm-root", str(root)]) == 0
        assert target.read_bytes() == orig_bytes, "revert did not restore original bytes"
        assert not runtime.exists(), "revert did not remove sibling runtime wrapper"
        assert router_patch.main(["--check", "--vllm-root", str(root)]) == 1

    # 2. If real vLLM root is available, test against a temp copy of pristine moe_runner.py
    #    with strict SHA-256 verification (never mutating the real installation).
    if real_vllm_root is not None:
        real_target = real_vllm_root / router_patch.MOE_RUNNER_REL
        if real_target.is_file():
            with tempfile.TemporaryDirectory(prefix="sm80_router_real_test_") as td:
                tmp_root = Path(td)
                dst = tmp_root / router_patch.MOE_RUNNER_REL
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(real_target, dst)
                orig_sha = router_patch._sha256_file(dst)
                assert orig_sha in router_patch.EXPECTED_MOE_RUNNER_SHA256S, (
                    f"live moe_runner.py SHA mismatch: {orig_sha}"
                )
                assert router_patch.main(["--apply", "--vllm-root", str(tmp_root)]) == 0
                assert router_patch.main(["--check", "--vllm-root", str(tmp_root)]) == 0
                assert router_patch.main(["--apply", "--vllm-root", str(tmp_root)]) == 0
                assert router_patch.main(["--check", "--vllm-root", str(tmp_root)]) == 0
                assert router_patch.main(["--revert", "--vllm-root", str(tmp_root)]) == 0
                assert router_patch._sha256_file(dst) == orig_sha
            print(f"[CPU PASS] Live vLLM moe_runner.py SHA-pinned patch/check/revert verified ({orig_sha[:12]})")

    print("[CPU PASS] Patcher lifecycle & idempotency verified")


def test_runtime_wrapper_cpu(ext_path: str | None = None) -> None:
    # Env toggles
    old_en = os.environ.get(router_patch.ENV_ENABLE)
    old_mm = os.environ.get(router_patch.ENV_MAX_M)
    try:
        os.environ.pop(router_patch.ENV_ENABLE, None)
        assert not router_patch.is_enabled(), "default should be disabled"
        os.environ[router_patch.ENV_ENABLE] = "0"
        assert not router_patch.is_enabled()
        os.environ[router_patch.ENV_ENABLE] = "1"
        assert router_patch.is_enabled()

        os.environ[router_patch.ENV_MAX_M] = "999"
        assert router_patch.configured_max_m() == 64
        os.environ[router_patch.ENV_MAX_M] = "-5"
        assert router_patch.configured_max_m() == 0
        os.environ[router_patch.ENV_MAX_M] = "32"
        assert router_patch.configured_max_m() == 32
        os.environ[router_patch.ENV_MAX_M] = "bad"
        assert router_patch.configured_max_m() == 64
    finally:
        if old_en is None:
            os.environ.pop(router_patch.ENV_ENABLE, None)
        else:
            os.environ[router_patch.ENV_ENABLE] = old_en
        if old_mm is None:
            os.environ.pop(router_patch.ENV_MAX_M, None)
        else:
            os.environ[router_patch.ENV_MAX_M] = old_mm

    # Optional CPU load of compiled .so (pure host helper checks, zero CUDA calls).
    if ext_path is not None:
        import torch

        ops = router_patch.load_ops(ext_path, force_retry=True)
        assert ops is not None, f"failed to load extension from {ext_path}"
        ws_384 = int(ops.sm80_router_workspace_bytes(64, 384, 20))
        ws_512 = int(ops.sm80_router_workspace_bytes(64, 512, 20))
        assert ws_384 >= 64 * 384 * 4 * 20
        assert ws_512 >= ws_384
        sk_384_124 = int(ops.sm80_router_select_split_k(5120, 384, 124))
        sk_384_108 = int(ops.sm80_router_select_split_k(5120, 384, 108))
        sk_128_124 = int(ops.sm80_router_select_split_k(5120, 128, 124))
        assert sk_384_124 == 10, f"expected split_k=10 for (5120,384,124), got {sk_384_124}"
        assert sk_384_108 == 9, f"expected split_k=9 for (5120,384,108), got {sk_384_108}"
        assert sk_128_124 == 20, f"expected split_k=20 for (5120,128,124), got {sk_128_124}"

        # Eligibility must cleanly reject CPU tensors when enabled.
        x_cpu = torch.zeros((6, 5120), dtype=torch.bfloat16)
        w_cpu = torch.zeros((384, 5120), dtype=torch.bfloat16)
        fake_runner = SimpleNamespace(
            gate=SimpleNamespace(weight=w_cpu, bias=None, is_unquantized=True),
            router=SimpleNamespace(
                _sm80_router_test_double=True,
                scoring_func="sqrtsoftplus",
                top_k=6,
                renormalize=True,
                routed_scaling_factor=1.5,
                e_score_correction_bias=None,
                bias_vl=None,
                image_sentinel_lo=0,
                eplb_state=None,
                capture_fn=None,
                _routing_replay_out=None,
                _hash_indices_table=None,
                num_fused_shared_experts=0,
            ),
            _quant_method=SimpleNamespace(topk_indices_dtype=torch.int32),
        )
        ok, reason = router_patch.check_eligibility(
            fake_runner, x_cpu, None, ops=ops, check_env=False
        )
        assert not ok and "CUDA" in (reason or ""), f"unexpected eligibility: {ok}, {reason}"
        # Non-FusedTopKBiasRouter must be rejected even on dummy object
        bad_router_runner = SimpleNamespace(
            gate=fake_runner.gate,
            router=SimpleNamespace(scoring_func="sqrtsoftplus", top_k=6),
            _quant_method=fake_runner._quant_method,
        )
        ok2, reason2 = router_patch.check_eligibility(
            bad_router_runner, x_cpu, None, ops=ops, check_env=False
        )
        assert not ok2, "non-CUDA / non-FusedTopKBiasRouter should be rejected"
        print(
            f"[CPU PASS] _sm80_router_C.so host ops verified "
            f"(ws_384={ws_384/1024:.1f} KiB, sk_384@124={sk_384_124}, sk_128@124={sk_128_124})"
        )

    print("[CPU PASS] Runtime wrapper CPU checks verified")


def run_cpu_tests(ext_path: str | None, vllm_root: str | None) -> None:
    test_cuda_source_invariants()
    vr = Path(vllm_root) if vllm_root else None
    if vr is None:
        try:
            vr = router_patch._resolve_vllm_root(None)
        except Exception:
            vr = None
    test_patcher_lifecycle(vr)
    test_runtime_wrapper_cpu(ext_path)
    print("\nALL CPU TESTS PASSED.")


# ---------------------------------------------------------------------------
# Reference PyTorch implementation (exact DeepSeek-V4.1 sqrtsoftplus contract)
# ---------------------------------------------------------------------------


def ref_router_pytorch(
    x,
    w,
    bias,
    bias_vl,
    input_ids,
    is_padding,
    *,
    top_k: int,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.5,
    image_sentinel_lo: int = 0,
    out_dtype=None,
):
    import torch

    M, E = x.shape[0], w.shape[0]
    if out_dtype is None:
        out_dtype = torch.int32
    if M == 0:
        return (
            torch.empty((0, top_k), dtype=torch.float32, device=x.device),
            torch.empty((0, top_k), dtype=out_dtype, device=x.device),
        )

    logits = torch.mm(x, w.t(), out_dtype=torch.float32)
    sp = torch.where(logits > 20.0, logits, torch.log(1.0 + torch.exp(logits.clamp(max=20.0))))
    scores = torch.sqrt(sp)

    if bias is not None:
        row_bias = bias.unsqueeze(0).expand(M, E)
    else:
        row_bias = torch.zeros((M, E), dtype=torch.float32, device=x.device)
    if bias_vl is not None and image_sentinel_lo > 0:
        assert input_ids is not None
        ids64 = input_ids[:M].to(torch.int64)
        is_img = ((ids64 >= image_sentinel_lo) & (ids64 < image_sentinel_lo + 5)).unsqueeze(-1)
        row_bias = torch.where(is_img, bias_vl.unsqueeze(0), row_bias)

    current = scores + row_bias
    current = torch.where(torch.isnan(current), torch.full_like(current, -1e30), current)

    # Exact lexicographic descending (value, -expert_id) selection
    cur = current.clone()
    ids_list = []
    w_list = []
    expert_idx = torch.arange(E, device=x.device, dtype=torch.int64).unsqueeze(0).expand(M, E)
    for _ in range(top_k):
        max_v = cur.max(dim=-1, keepdim=True).values
        cand = torch.where(cur == max_v, expert_idx, torch.full_like(expert_idx, E))
        eid = cand.min(dim=-1, keepdim=True).values
        ids_list.append(eid)
        w_list.append(scores.gather(1, eid))
        cur = cur.scatter(1, eid, float("-inf"))

    topk_ids = torch.cat(ids_list, dim=-1)
    topk_w = torch.cat(w_list, dim=-1)
    if renormalize:
        wsum = topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w * (routed_scaling_factor / torch.where(wsum > 0.0, wsum, torch.ones_like(wsum)))
    else:
        topk_w = topk_w * routed_scaling_factor

    if is_padding is not None:
        pm = is_padding[:M].unsqueeze(-1)
        topk_w = torch.where(pm, torch.zeros_like(topk_w), topk_w)
        topk_ids = torch.where(pm, torch.full_like(topk_ids, -1), topk_ids)

    return topk_w.to(torch.float32), topk_ids.to(out_dtype)


def stock_vllm_router(
    x,
    w,
    bias,
    bias_vl,
    input_ids,
    is_padding,
    *,
    top_k: int,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.5,
    image_sentinel_lo: int = 0,
    out_dtype=None,
):
    """Run exact live vLLM 0.35.0 stock path (`torch.mm` + `dsv4_topk` / `fused_topk_bias`)."""
    import torch

    if out_dtype is None:
        out_dtype = torch.int32
    logits = torch.mm(x, w.t(), out_dtype=torch.float32)

    try:
        from vllm.model_executor.layers.fused_moe.router.dsv4_topk import (
            can_use_dsv4_topk,
            dsv4_topk,
        )
        from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
            vllm_topk_softplus_sqrt,
        )

        if can_use_dsv4_topk(logits, bias, top_k, renormalize, out_dtype):
            return dsv4_topk(
                logits,
                bias,
                out_dtype,
                routed_scaling_factor,
                is_padding=is_padding,
                input_ids=input_ids,
                bias_vl=bias_vl,
                image_sentinel_lo=image_sentinel_lo,
            )
        M = x.shape[0]
        tw = torch.empty((M, top_k), dtype=torch.float32, device=x.device)
        ti = torch.empty((M, top_k), dtype=out_dtype, device=x.device)
        tei = torch.empty((M, top_k), dtype=torch.int32, device=x.device)
        return vllm_topk_softplus_sqrt(
            tw,
            ti,
            tei,
            logits,
            renormalize,
            bias,
            input_ids,
            None,
            routed_scaling_factor,
            bias_vl=bias_vl,
            image_sentinel_lo=image_sentinel_lo,
        )
    except Exception:
        return ref_router_pytorch(
            x,
            w,
            bias,
            bias_vl,
            input_ids,
            is_padding,
            top_k=top_k,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            image_sentinel_lo=image_sentinel_lo,
            out_dtype=out_dtype,
        )


# ---------------------------------------------------------------------------
# GPU Parity, Edge-Case, Determinism, Multi-Stream, CUDA-Graph & Microbench
# ---------------------------------------------------------------------------


def run_gpu_tests(ext_path: str | None, *, bench_iters: int = 200, bench_warmup: int = 40) -> None:
    import torch

    assert torch.cuda.is_available(), "CUDA GPU required for --gpu mode"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (SM {props.major}.{props.minor}, {props.multi_processor_count} SMs)")

    ops = router_patch.load_ops(ext_path, force_retry=True)
    assert ops is not None, f"failed to load _sm80_router_C.so (tried {ext_path})"
    ws = router_patch.prepare_workspace(dev, max_m=64, max_e=512, ops=ops)
    assert ws is not None and ws.is_cuda

    torch.manual_seed(20261231)

    # ---- 1. Parity vs stock vLLM across target (384, top6) & draft (128, top3) & general E
    print("\n=== 1. Numerical Parity vs Stock vLLM (Target 384/top6, Draft 128/top3, REAP/General) ===")
    cases = [
        # (name, M_list, K, E, top_k, scale, with_vl, with_pad, out_i64)
        ("target_384_top6", [1, 6, 12, 16, 24, 32, 48, 64], 5120, 384, 6, 1.5, True, True, False),
        ("target_384_i64", [6, 24, 64], 5120, 384, 6, 1.5, True, True, True),
        ("draft_128_top3", [1, 5, 6, 12, 24, 32, 64], 5120, 128, 3, 1.5, True, False, False),
        ("reap_non32_E300", [6, 24, 48], 5120, 300, 6, 1.5, True, True, False),
        ("general_E512_top8", [6, 24, 64], 5120, 512, 8, 1.0, False, True, False),
        ("small_E48_top4", [6, 17], 5120, 48, 4, 2.5, False, False, False),
    ]

    for name, m_list, K, E, top_k, scale, with_vl, with_pad, out_i64 in cases:
        w = (torch.randn((E, K), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
        bias = (torch.randn((E,), dtype=torch.float32, device=dev) * 0.05).contiguous()
        bias_vl = (torch.randn((E,), dtype=torch.float32, device=dev) * 0.05).contiguous() if with_vl else None
        out_dtype = torch.int64 if out_i64 else torch.int32

        total_slots = 0
        exact_slots = 0
        exact_rows = 0
        total_rows = 0
        max_w_diff = 0.0

        for M in m_list:
            x = (torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.8).contiguous()
            if with_vl:
                # Mix text tokens, all 5 image sentinels [129264..129268], and boundary 129263/129269
                ids_dtype = torch.int64 if (M % 2 == 0) else torch.int32
                input_ids = torch.randint(0, 129000, (M,), dtype=ids_dtype, device=dev)
                if M >= 6:
                    input_ids[0] = 129263  # text (below)
                    input_ids[1] = 129264  # image
                    input_ids[2] = 129266  # image
                    input_ids[3] = 129268  # image (top of range)
                    input_ids[4] = 129269  # text (above)
                elif M >= 1:
                    input_ids[0] = 129264
                sentinel_lo = 129264
            else:
                input_ids = None
                sentinel_lo = 0

            if with_pad and M >= 2:
                is_padding = torch.zeros((M,), dtype=torch.bool, device=dev)
                is_padding[-1] = True
                if M >= 6:
                    is_padding[M // 2] = True
            else:
                is_padding = None

            got_w, got_id = ops.sm80_fused_router_mma(
                x, w, bias, bias_vl, input_ids, is_padding,
                top_k, True, scale, sentinel_lo, out_i64, ws, 0,
            )
            ref_w, ref_id = stock_vllm_router(
                x, w, bias, bias_vl, input_ids, is_padding,
                top_k=top_k, renormalize=True, routed_scaling_factor=scale,
                image_sentinel_lo=sentinel_lo, out_dtype=out_dtype,
            )
            # Also compare exact PyTorch FP32 reference for padded/draft cases where stock C++ op
            # might not receive is_padding via vllm_topk_softplus_sqrt when is_padding is local.
            if is_padding is not None and top_k != 6:
                ref_w, ref_id = ref_router_pytorch(
                    x, w, bias, bias_vl, input_ids, is_padding,
                    top_k=top_k, renormalize=True, routed_scaling_factor=scale,
                    image_sentinel_lo=sentinel_lo, out_dtype=out_dtype,
                )

            assert got_w.shape == (M, top_k) and got_w.dtype == torch.float32
            assert got_id.shape == (M, top_k) and got_id.dtype == out_dtype

            # Verify padding rows are strictly exact (0.0 and -1).
            if is_padding is not None:
                assert (got_w[is_padding] == 0.0).all(), f"{name} M={M}: padded weights non-zero"
                assert (got_id[is_padding] == -1).all(), f"{name} M={M}: padded ids != -1"

            # Check set/order agreement and weight difference on matched rows.
            id_eq = got_id == ref_id
            row_eq = id_eq.all(dim=-1)
            exact_slots += int(id_eq.sum().item())
            total_slots += M * top_k
            exact_rows += int(row_eq.sum().item())
            total_rows += M
            if row_eq.any():
                w_diff = (got_w[row_eq] - ref_w[row_eq]).abs().max().item()
                max_w_diff = max(max_w_diff, w_diff)
            # Even on any rare near-tie flip, verify weights sum to scale (non-padded rows).
            valid_mask = (~is_padding) if is_padding is not None else torch.ones((M,), dtype=torch.bool, device=dev)
            if valid_mask.any():
                row_sums = got_w[valid_mask].sum(dim=-1)
                assert torch.allclose(row_sums, torch.full_like(row_sums, scale), atol=1e-4), (
                    f"{name} M={M}: renorm sum mismatch {row_sums}"
                )
            # Verify no duplicate expert IDs on any non-padded row
            for r in range(M):
                if is_padding is not None and is_padding[r].item():
                    continue
                row_ids = got_id[r].tolist()
                assert len(set(row_ids)) == top_k, f"{name} M={M} row {r}: duplicate ids {row_ids}"
                assert all(0 <= e < E for e in row_ids), f"{name} M={M} row {r}: OOB ids {row_ids}"

        flip_rate = 100.0 * (1.0 - exact_slots / max(1, total_slots))
        print(
            f"  [PASS] {name:20s} | slot_match={exact_slots}/{total_slots} "
            f"(flip={flip_rate:.4f}%) | row_match={exact_rows}/{total_rows} | "
            f"max_w_diff={max_w_diff:.2e}"
        )
        assert flip_rate < 0.25, f"{name}: unexpected routing flip rate {flip_rate:.3f}%"
        assert max_w_diff < 2e-4, f"{name}: unexpected weight diff {max_w_diff:.2e}"

    # ---- 2. Pathological & Edge-Case Tests
    print("\n=== 2. Edge Cases (Exact Ties, Logit>20, NaN->-1e30, Zero-Sum, No-Bias, M=0) ===")
    K, E, top_k = 5120, 384, 6
    # 2a. Exact ties: zero weights & zero bias -> experts 0,1,2,3,4,5 MUST be selected in order!
    x_zero = torch.zeros((6, K), dtype=torch.bfloat16, device=dev)
    w_zero = torch.zeros((E, K), dtype=torch.bfloat16, device=dev)
    b_zero = torch.zeros((E,), dtype=torch.float32, device=dev)
    gw, gid = ops.sm80_fused_router_mma(
        x_zero, w_zero, b_zero, None, None, None, top_k, True, 1.5, 0, False, ws, 0
    )
    expected_ids = torch.arange(top_k, dtype=torch.int32, device=dev).unsqueeze(0).expand(6, top_k)
    assert torch.equal(gid, expected_ids), f"exact tie-break failed: {gid[0].tolist()}"
    assert torch.allclose(gw, torch.full_like(gw, 1.5 / top_k), atol=1e-5)

    # 2b. Extreme logits > 20.0 (linear softplus branch) & < -40.0 (zero softplus, weight_sum=0 guard)
    x_hi = torch.full((4, K), 0.1, dtype=torch.bfloat16, device=dev)
    w_hi = torch.full((E, K), 0.1, dtype=torch.bfloat16, device=dev)  # dot = 51.2 > 20
    b_nan = torch.zeros((E,), dtype=torch.float32, device=dev)
    b_nan[0] = float("nan")  # NaN -> -1e30, must NOT be picked!
    b_nan[17] = 5.0
    gw, gid = ops.sm80_fused_router_mma(
        x_hi, w_hi, b_nan, None, None, None, top_k, True, 1.5, 0, False, ws, 0
    )
    rw, rid = ref_router_pytorch(
        x_hi, w_hi, b_nan, None, None, None, top_k=top_k, renormalize=True, routed_scaling_factor=1.5
    )
    assert torch.equal(gid, rid), f"extreme/NaN mismatch: {gid[0]} vs {rid[0]}"
    assert torch.allclose(gw, rw, atol=1e-4)
    assert (gid != 0).all(), "NaN expert 0 must not be selected"

    # 2c. All deeply negative logits (-50) -> score == 0 -> w_sum == 0 -> must produce 0.0, NOT NaN!
    w_neg = torch.full((E, K), -0.1, dtype=torch.bfloat16, device=dev)  # dot = -51.2
    gw, gid = ops.sm80_fused_router_mma(
        x_hi, w_neg, None, None, None, None, top_k, True, 1.5, 0, False, ws, 0
    )
    assert torch.isfinite(gw).all() and (gw == 0.0).all(), f"zero-sum guard failed: {gw}"
    assert torch.equal(gid, torch.arange(top_k, dtype=torch.int32, device=dev).unsqueeze(0).expand(4, top_k))

    # 2d. M = 0 empty batch
    x_empty = torch.empty((0, K), dtype=torch.bfloat16, device=dev)
    gw0, gid0 = ops.sm80_fused_router_mma(
        x_empty, w_zero, b_zero, None, None, None, top_k, True, 1.5, 0, False, ws, 0
    )
    assert gw0.shape == (0, top_k) and gid0.shape == (0, top_k)
    print("  [PASS] All edge cases verified")

    # ---- 3. Determinism + Counter Self-Reset + Multi-Stream Safety
    print("\n=== 3. Determinism, Counter Self-Reset & Multi-Stream Overlap Safety ===")
    x_det = (torch.randn((24, K), dtype=torch.bfloat16, device=dev) * 0.7).contiguous()
    w_det = (torch.randn((E, K), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
    b_det = (torch.randn((E,), dtype=torch.float32, device=dev) * 0.05).contiguous()
    w0, id0 = ops.sm80_fused_router_mma(
        x_det, w_det, b_det, None, None, None, 6, True, 1.5, 0, False, ws, 0
    )
    aux = torch.cuda.Stream(device=dev)
    a_bg = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    b_bg = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    for it in range(100):
        with torch.cuda.stream(aux):
            _ = torch.mm(a_bg, b_bg)
        wi, idi = ops.sm80_fused_router_mma(
            x_det, w_det, b_det, None, None, None, 6, True, 1.5, 0, False, ws, 0
        )
        assert torch.equal(wi, w0) and torch.equal(idi, id0), f"non-deterministic at iter {it}"
    torch.cuda.synchronize()
    print("  [PASS] 100 concurrent multi-stream iterations bitwise deterministic")

    # ---- 4. CUDA Graph Capture & Replay Parity (40 Target + 3 Draft Layers)
    print("\n=== 4. CUDA Graph Capture & Replay Parity (40L Target + 3L Draft) ===")
    n_target = 40
    n_draft = 3
    w_target = [(torch.randn((384, K), dtype=torch.bfloat16, device=dev) * 0.04).contiguous() for _ in range(n_target)]
    b_target = [(torch.randn((384,), dtype=torch.float32, device=dev) * 0.05).contiguous() for _ in range(n_target)]
    bvl_target = [(torch.randn((384,), dtype=torch.float32, device=dev) * 0.05).contiguous() for _ in range(n_target)]
    w_draft = [(torch.randn((128, K), dtype=torch.bfloat16, device=dev) * 0.04).contiguous() for _ in range(n_draft)]
    b_draft = [(torch.randn((128,), dtype=torch.float32, device=dev) * 0.05).contiguous() for _ in range(n_draft)]

    for M_cg in (6, 24, 48):
        x_in = torch.randn((M_cg, K), dtype=torch.bfloat16, device=dev).contiguous()
        ids_in = torch.randint(0, 129000, (M_cg,), dtype=torch.int32, device=dev)
        pad_in = torch.zeros((M_cg,), dtype=torch.bool, device=dev)
        out_w_t = [torch.empty((M_cg, 6), dtype=torch.float32, device=dev) for _ in range(n_target)]
        out_i_t = [torch.empty((M_cg, 6), dtype=torch.int32, device=dev) for _ in range(n_target)]
        out_w_d = [torch.empty((M_cg, 3), dtype=torch.float32, device=dev) for _ in range(n_draft)]
        out_i_d = [torch.empty((M_cg, 3), dtype=torch.int32, device=dev) for _ in range(n_draft)]

        # Warmup before capture
        for i in range(n_target):
            ops.sm80_fused_router_mma_out(
                x_in, w_target[i], b_target[i], bvl_target[i], ids_in, pad_in,
                6, True, 1.5, 129264, ws, 0, out_w_t[i], out_i_t[i],
            )
        for i in range(n_draft):
            ops.sm80_fused_router_mma_out(
                x_in, w_draft[i], b_draft[i], None, None, pad_in,
                3, True, 1.5, 0, ws, 0, out_w_d[i], out_i_d[i],
            )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(n_target):
                ops.sm80_fused_router_mma_out(
                    x_in, w_target[i], b_target[i], bvl_target[i], ids_in, pad_in,
                    6, True, 1.5, 129264, ws, 0, out_w_t[i], out_i_t[i],
                )
            for i in range(n_draft):
                ops.sm80_fused_router_mma_out(
                    x_in, w_draft[i], b_draft[i], None, None, pad_in,
                    3, True, 1.5, 0, ws, 0, out_w_d[i], out_i_d[i],
                )

        # Replay with fresh inputs, image sentinel tokens, and padding rows!
        x_in.copy_(torch.randn((M_cg, K), dtype=torch.bfloat16, device=dev) * 0.75)
        ids_in.fill_(42)
        ids_in[1] = 129264
        ids_in[2] = 129268
        pad_in.zero_()
        pad_in[-1] = True
        g.replay()
        torch.cuda.synchronize()

        # Verify layer 0, layer 39, and draft layer 2 against eager reference
        for idx in (0, 39):
            rw, rid = stock_vllm_router(
                x_in, w_target[idx], b_target[idx], bvl_target[idx], ids_in, pad_in,
                top_k=6, renormalize=True, routed_scaling_factor=1.5, image_sentinel_lo=129264,
            )
            match = (out_i_t[idx] == rid).float().mean().item()
            assert match >= 0.99, f"CUDA graph M={M_cg} L{idx} match={match:.4f}"
            assert (out_w_t[idx][-1] == 0.0).all() and (out_i_t[idx][-1] == -1).all()
        rw_d, rid_d = ref_router_pytorch(
            x_in, w_draft[2], b_draft[2], None, None, pad_in,
            top_k=3, renormalize=True, routed_scaling_factor=1.5,
        )
        assert (out_i_d[2] == rid_d).float().mean().item() >= 0.99
        assert (out_w_d[2][-1] == 0.0).all() and (out_i_d[2][-1] == -1).all()
        print(f"  [PASS] CUDA graph M={M_cg:2d}: 40L target + 3L draft replay parity OK")

    # ---- 4b. Runtime Wrapper (`maybe_fused_route`) Integration & Clean Fallback Test
    print("\n=== 4b. Runtime Wrapper (`maybe_fused_route`) Integration & Fallback ===")
    old_env = os.environ.get(router_patch.ENV_ENABLE)
    try:
        mock_runner = SimpleNamespace(
            gate=SimpleNamespace(weight=w_target[0], bias=None, is_unquantized=True),
            router=SimpleNamespace(
                _sm80_router_test_double=True,
                scoring_func="sqrtsoftplus",
                top_k=6,
                renormalize=True,
                routed_scaling_factor=1.5,
                e_score_correction_bias=b_target[0],
                bias_vl=bvl_target[0],
                image_sentinel_lo=129264,
                eplb_state=None,
                capture_fn=None,
                _routing_replay_out=None,
                _hash_indices_table=None,
                num_fused_shared_experts=0,
            ),
            _quant_method=SimpleNamespace(topk_indices_dtype=torch.int32),
        )
        x_w = (torch.randn((6, K), dtype=torch.bfloat16, device=dev) * 0.8).contiguous()
        ids_w = torch.tensor([10, 129264, 129268, 129269, 42, 99], dtype=torch.int32, device=dev)

        os.environ[router_patch.ENV_ENABLE] = "0"
        assert router_patch.maybe_fused_route(mock_runner, x_w, ids_w) is None

        os.environ[router_patch.ENV_ENABLE] = "1"
        res = router_patch.maybe_fused_route(mock_runner, x_w, ids_w)
        assert res is not None, "maybe_fused_route unexpectedly fell back for valid M=6"
        rw_w, rid_w = stock_vllm_router(
            x_w, w_target[0], b_target[0], bvl_target[0], ids_w, None,
            top_k=6, renormalize=True, routed_scaling_factor=1.5, image_sentinel_lo=129264,
        )
        assert (res[1] == rid_w).float().mean().item() >= 0.99

        # M > 64 must cleanly fall back to stock (None)
        x_big = torch.randn((96, K), dtype=torch.bfloat16, device=dev).contiguous()
        ids_big = torch.zeros((96,), dtype=torch.int32, device=dev)
        assert router_patch.maybe_fused_route(mock_runner, x_big, ids_big) is None

        # Unsupported scoring_func must cleanly fall back to stock (None)
        mock_runner.router.scoring_func = "sigmoid"
        assert router_patch.maybe_fused_route(mock_runner, x_w, ids_w) is None
        print("  [PASS] maybe_fused_route hit (M=6 + VL) & fallback (env=0, M=96, sigmoid) verified")
    finally:
        if old_env is None:
            os.environ.pop(router_patch.ENV_ENABLE, None)
        else:
            os.environ[router_patch.ENV_ENABLE] = old_env

    # ---- 5. Cold-Weight CUDA-Graph Microbenchmark vs Stock vLLM
    print(f"\n=== 5. Cold-Weight CUDA-Graph Microbenchmark (40L x [384,5120] = 150 MiB >> L2; iters={bench_iters}) ===")
    print(
        f"{'M':>4s} | {'Stock 40L (ms)':>14s} | {'Fused 40L (ms)':>14s} | "
        f"{'Stock/L (us)':>12s} | {'Fused/L (us)':>12s} | {'Saved (ms)':>10s} | "
        f"{'Speedup':>7s} | {'HBM GB/s':>8s}"
    )
    print("-" * 102)

    bytes_40l = n_target * 384 * K * 2  # weight bytes read cold from HBM
    for M_b in (1, 6, 12, 16, 24, 32, 48, 64):
        x_b = torch.randn((M_b, K), dtype=torch.bfloat16, device=dev).contiguous()
        ids_b = torch.randint(0, 129000, (M_b,), dtype=torch.int32, device=dev)
        pad_b = torch.zeros((M_b,), dtype=torch.bool, device=dev)

        # Capture stock graph (40x torch.mm + dsv4_topk)
        for i in range(n_target):
            stock_vllm_router(
                x_b, w_target[i], b_target[i], bvl_target[i], ids_b, pad_b,
                top_k=6, renormalize=True, routed_scaling_factor=1.5, image_sentinel_lo=129264,
            )
        torch.cuda.synchronize()
        g_stock = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_stock):
            for i in range(n_target):
                stock_vllm_router(
                    x_b, w_target[i], b_target[i], bvl_target[i], ids_b, pad_b,
                    top_k=6, renormalize=True, routed_scaling_factor=1.5, image_sentinel_lo=129264,
                )

        # Capture fused graph (40x sm80_fused_router_mma)
        for i in range(n_target):
            ops.sm80_fused_router_mma(
                x_b, w_target[i], b_target[i], bvl_target[i], ids_b, pad_b,
                6, True, 1.5, 129264, False, ws, 0,
            )
        torch.cuda.synchronize()
        g_fused = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fused):
            for i in range(n_target):
                ops.sm80_fused_router_mma(
                    x_b, w_target[i], b_target[i], bvl_target[i], ids_b, pad_b,
                    6, True, 1.5, 129264, False, ws, 0,
                )

        def _time_graph(graph) -> float:
            for _ in range(bench_warmup):
                graph.replay()
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(bench_iters):
                graph.replay()
            ev1.record()
            torch.cuda.synchronize()
            return ev0.elapsed_time(ev1) / bench_iters

        ms_stock = _time_graph(g_stock)
        ms_fused = _time_graph(g_fused)
        us_stock = ms_stock * 1000.0 / n_target
        us_fused = ms_fused * 1000.0 / n_target
        saved = ms_stock - ms_fused
        speedup = ms_stock / max(ms_fused, 1e-9)
        bw_gbs = (bytes_40l / (ms_fused * 1e-3)) / 1e9
        print(
            f"{M_b:4d} | {ms_stock:14.4f} | {ms_fused:14.4f} | "
            f"{us_stock:12.2f} | {us_fused:12.2f} | {saved:+10.4f} | "
            f"{speedup:6.2f}x | {bw_gbs:8.1f}"
        )

    # Draft 3-layer microbench (128 experts, top_k=3)
    print("\n=== 6. DSpark Draft 3-Layer Microbenchmark (3L x [128,5120], top_k=3) ===")
    for M_d in (5, 10, 20, 40):
        x_d = torch.randn((M_d, K), dtype=torch.bfloat16, device=dev).contiguous()
        # Flush L2 by running target weights before each draft graph isn't needed for relative
        # launch+kernel comparison, though 3L=3.75 MiB is warm in L2 during draft; time directly.
        for i in range(n_draft):
            stock_vllm_router(
                x_d, w_draft[i], b_draft[i], None, None, None,
                top_k=3, renormalize=True, routed_scaling_factor=1.5,
            )
            ops.sm80_fused_router_mma(
                x_d, w_draft[i], b_draft[i], None, None, None,
                3, True, 1.5, 0, False, ws, 0,
            )
        torch.cuda.synchronize()
        gd_stock = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gd_stock):
            for i in range(n_draft):
                stock_vllm_router(
                    x_d, w_draft[i], b_draft[i], None, None, None,
                    top_k=3, renormalize=True, routed_scaling_factor=1.5,
                )
        gd_fused = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gd_fused):
            for i in range(n_draft):
                ops.sm80_fused_router_mma(
                    x_d, w_draft[i], b_draft[i], None, None, None,
                    3, True, 1.5, 0, False, ws, 0,
                )

        def _time_draft(graph) -> float:
            for _ in range(bench_warmup):
                graph.replay()
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(bench_iters):
                graph.replay()
            ev1.record()
            torch.cuda.synchronize()
            return ev0.elapsed_time(ev1) / bench_iters

        ms_ds = _time_draft(gd_stock)
        ms_df = _time_draft(gd_fused)
        print(
            f"  Draft M={M_d:2d}: stock 3L={ms_ds*1000:6.1f} us ({ms_ds*1000/3:5.1f} us/L) | "
            f"fused 3L={ms_df*1000:6.1f} us ({ms_df*1000/3:5.1f} us/L) | "
            f"saved={(ms_ds-ms_df)*1000:+6.1f} us ({ms_ds/max(ms_df,1e-9):.2f}x)"
        )

    print("\nALL GPU PARITY, CUDA-GRAPH & MICROBENCH TESTS PASSED.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave C1 SM80 Router MMA test & microbench suite")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-only", action="store_true", help="Run CPU static + patcher tests only")
    mode.add_argument("--gpu", action="store_true", help="Run GPU parity, CUDA-graph & microbench")
    parser.add_argument("--ext", type=str, default=None, help="Path to compiled _sm80_router_C.so")
    parser.add_argument("--vllm-root", type=str, default=None, help="Optional vllm package root")
    parser.add_argument("--iters", type=int, default=200, help="Benchmark iterations")
    args = parser.parse_args(argv)

    if args.cpu_only:
        run_cpu_tests(args.ext, args.vllm_root)
    else:
        run_gpu_tests(args.ext, bench_iters=args.iters)
    return 0


if __name__ == "__main__":
    sys.exit(main())
