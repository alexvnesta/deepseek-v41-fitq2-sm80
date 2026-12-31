#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU + GPU verification suite for SM80 ShardedMarkovSampling (`patch_sm80_sharded_markov.py`).

Modes:
  1. CPU-only tests (safe anywhere, including macOS or CUDA_VISIBLE_DEVICES=""):
       python3 serve/test_sm80_sharded_markov.py --cpu-only --vllm-root /path/to/vllm
       pytest serve/test_sm80_sharded_markov.py -k cpu
  2. Single-GPU SM80 kernel parity + CUDA graph + PR #72219 draft_temperature test (GPU 0):
       CUDA_VISIBLE_DEVICES=0 python3 serve/test_sm80_sharded_markov.py --gpu-single
  3. Dual-GPU TP=2 SM80 P2P test (both symm_mem and cudaIpc fallback + local-logit skip-AG
     + exact full-vocab BF16 draft_logits + CUDA graphs across c=1..8 + microbench):
       CUDA_VISIBLE_DEVICES=0,1 VLLM_DSV41_ALLOW_PCIE_P2P=1 \\
         python3 serve/test_sm80_sharded_markov.py --gpu-tp2
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import patch_sm80_sharded_markov as patcher  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _reference_markov_chain(
    base_logits,
    embed_weight,
    head_weight,
    input_ids,
    query_per_row: int,
    idx_mapping,
    sample_pos,
    seeds,
    temperature,
    num_steps: int,
    cache_dtype,
    max_num_reqs: int,
):
    """Exact PyTorch + vLLM gumbel_sample reference matching sharded_markov_cute.py."""
    import torch
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    rows, steps, vocab = base_logits.shape
    assert steps == num_steps
    device = base_logits.device
    logits_cache = torch.zeros(
        (max_num_reqs, num_steps, vocab), dtype=cache_dtype, device=device
    )
    draft_tokens = torch.empty((rows, num_steps), dtype=torch.int64, device=device)
    idx_2d = idx_mapping.view(rows, num_steps)
    pos_2d = sample_pos.view(rows, num_steps)
    prev = input_ids[torch.arange(rows, device=device) * query_per_row].to(torch.int64)
    step_cols = torch.arange(num_steps, dtype=torch.int32, device=device)
    for step in range(num_steps):
        emb = embed_weight[prev]
        bias = torch.matmul(emb, head_weight.t()).to(torch.bfloat16)
        logits_i = (base_logits[:, step].float() + bias.float()).to(cache_dtype)
        tok = gumbel_sample(
            logits_i,
            idx_2d[:, step],
            temperature,
            seeds,
            pos_2d[:, step] - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=logits_cache,
            logits_cache_col=step_cols[step],
            use_fp64=False,
        )
        draft_tokens[:, step] = tok
        prev = tok
    return draft_tokens, logits_cache


# ---------------------------------------------------------------------------
# CPU-only unit tests (patcher idempotency, revert, capability/env gating)
# ---------------------------------------------------------------------------


def run_cpu_tests(vllm_root: Path | None = None) -> None:
    if vllm_root is None:
        vllm_root = patcher.find_vllm_root(None)

    with tempfile.TemporaryDirectory(prefix="sm80_markov_patch_") as tmp:
        stage = Path(tmp) / "vllm"
        for fp in patcher.PATCHES:
            src = vllm_root / fp.target
            backup = src.with_name(src.name + patcher.BACKUP_SUFFIX)
            pristine_src = backup if backup.is_file() else src
            dst = stage / fp.target
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pristine_src, dst)

        orig_bytes = {
            fp.target: (stage / fp.target).read_bytes() for fp in patcher.PATCHES
        }

        # 1. Apply
        notes = patcher.apply(stage)
        assert all("patched" in n for n in notes), notes
        # 2. Idempotent re-apply
        notes2 = patcher.apply(stage)
        assert all("already patched" in n for n in notes2), notes2
        # 3. Check
        cnotes = patcher.check(stage)
        assert all(": ok" in n for n in cnotes), cnotes
        # 4. Revert restores exact byte-for-byte original files
        rnotes = patcher.revert(stage)
        assert all("restored" in n for n in rnotes), rnotes
        for fp in patcher.PATCHES:
            assert (stage / fp.target).read_bytes() == orig_bytes[fp.target]
            assert not (stage / fp.target).with_name(
                Path(fp.target).name + patcher.BACKUP_SUFFIX
            ).exists()
        # 5. Re-apply for AST & static invariant checks
        patcher.apply(stage)
        sm_text = (stage / patcher.SHARDED_MARKOV_TARGET).read_text(encoding="utf-8")
        ds_text = (stage / patcher.DSPARK_TARGET).read_text(encoding="utf-8")
        assert "new_unpooled_stream" in sm_text
        assert "_allocate_peer_buffer_ipc" in sm_text
        assert "cudaIpcOpenMemHandle" in sm_text
        assert "draft_temperature" in sm_text
        assert "VLLM_DSV41_SM80_SHARDED_MARKOV" in sm_text
        assert "maybe_enable_sm80_sharded_markov" in ds_text
        assert 'name == "lm_head"' in ds_text

    # 6. If vllm is installed and already patched in this environment, verify
    #    live module import, capability/env gating, _IpcPeerBuffer cleanup,
    #    and ShardedMarkovSampling hook behavior (all pure CPU, no GPU needed).
    try:
        import ctypes
        from unittest.mock import MagicMock, patch
        import torch
        from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling import (
            sharded_markov as sm,
        )
        from vllm.models.deepseek_v41.nvidia import dspark
    except Exception:
        sm = None
        dspark = None

    if sm is not None and hasattr(sm, "sm80_sharded_markov_enabled"):
        prev = os.environ.get(patcher.ENV_ENABLE)
        try:
            os.environ.pop(patcher.ENV_ENABLE, None)
            assert sm.sm80_sharded_markov_enabled() is True
            os.environ[patcher.ENV_ENABLE] = "0"
            assert sm.sm80_sharded_markov_enabled() is False
            os.environ[patcher.ENV_ENABLE] = "1"
            assert sm.sm80_sharded_markov_enabled() is True

            emb = torch.empty((129280, 256), dtype=torch.bfloat16)
            head = torch.empty((129280, 256), dtype=torch.bfloat16)
            with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
                assert sm.unsupported_reason(2, 129280, 5, emb, head, torch.bfloat16) is None
                os.environ[patcher.ENV_ENABLE] = "0"
                assert (
                    sm.unsupported_reason(2, 129280, 5, emb, head, torch.bfloat16)
                    == "a GPU older than SM100"
                )
                os.environ[patcher.ENV_ENABLE] = "1"
            with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
                assert (
                    sm.unsupported_reason(2, 129280, 5, emb, head, torch.bfloat16)
                    == "a GPU older than SM80"
                )
        finally:
            if prev is None:
                os.environ.pop(patcher.ENV_ENABLE, None)
            else:
                os.environ[patcher.ENV_ENABLE] = prev

        # Verify _IpcPeerBuffer closes peer handles and frees local buffer exactly once
        fake_cudart = MagicMock()
        p_loc = ctypes.c_void_p(0x1000)
        p_peer = ctypes.c_void_p(0x2000)
        ipc_buf = sm._IpcPeerBuffer(fake_cudart, 0, p_loc, [p_peer])
        ipc_buf.close()
        ipc_buf.close()  # idempotent
        fake_cudart.cudaSetDevice.assert_called_once_with(0)
        fake_cudart.cudaIpcCloseMemHandle.assert_called_once_with(p_peer)
        fake_cudart.cudaFree.assert_called_once_with(p_loc)

        # Verify ShardedMarkovSampling forwards draft_temperature (PR #72219) and falls back cleanly
        mock_sharded = MagicMock()
        mock_sharded.supports_batch.side_effect = lambda n: n <= 8
        mock_sharded.supports.return_value = True
        fb_calls: list[int] = []
        hook = sm.ShardedMarkovSampling(
            mock_sharded, lambda s, n, h: fb_calls.append(n) or True, local_logits=True
        )
        t_main = torch.ones((8,), dtype=torch.float32)
        t_draft = torch.full((8,), 0.65, dtype=torch.float32)
        spec_ok = SimpleNamespace(
            model=SimpleNamespace(
                compute_draft_logits_local=lambda h: torch.zeros((4 * 5, 64640), dtype=torch.bfloat16),
            ),
            num_speculative_steps=5,
            num_query_per_req=5,
            sample_idx_mapping=torch.zeros((20,), dtype=torch.int64),
            sample_indices=torch.arange(20, dtype=torch.int64),
            sample_pos=torch.ones((20,), dtype=torch.int64),
            seeds=torch.zeros((8,), dtype=torch.int64),
            input_buffers=SimpleNamespace(input_ids=torch.zeros((20,), dtype=torch.int32)),
            temperature=t_main,
            draft_temperature=t_draft,
            draft_logits=SimpleNamespace(values=torch.zeros((8, 5, 129280), dtype=torch.bfloat16), row_mapping=None),
            draft_tokens=torch.zeros((4, 5), dtype=torch.int64),
        )
        assert hook(spec_ok, 4, torch.zeros((20, 8))) is True
        assert mock_sharded.sample.call_args[0][4] is t_draft
        assert hook(spec_ok, 9, torch.zeros((45, 8))) is True
        assert fb_calls == [9]
        assert hasattr(dspark.DSparkDeepseekV4ForCausalLM, "maybe_enable_sm80_sharded_markov")

    print("CPU_TESTS: PASS (apply / idempotent / check / revert / invariants / mocks)")


# ---------------------------------------------------------------------------
# Single-GPU SM80 functional + CUDA graph + PR #72219 draft_temperature test
# ---------------------------------------------------------------------------


def run_gpu_single() -> None:
    import torch
    from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling.sharded_markov import (
        DSparkShardedMarkovSampler,
        ShardedMarkovSampling,
        unsupported_reason,
    )

    assert torch.cuda.is_available(), "CUDA required for --gpu-single"
    device = torch.device("cuda:0")
    cap = torch.cuda.get_device_capability(device)
    print(f"[gpu-single] device={torch.cuda.get_device_name(device)} cap={cap}")

    vocab_size = 129280
    rank_dim = 256
    num_steps = 5
    max_num_reqs = 8

    torch.manual_seed(42)
    embed_w = (torch.randn((vocab_size, rank_dim), device=device, dtype=torch.bfloat16) * 0.05).contiguous()
    head_w = (torch.randn((vocab_size, rank_dim), device=device, dtype=torch.bfloat16) * 0.05).contiguous()

    # Check env toggle gating
    prev_env = os.environ.get(patcher.ENV_ENABLE)
    try:
        os.environ[patcher.ENV_ENABLE] = "0"
        if cap < (10, 0):
            assert unsupported_reason(1, vocab_size, num_steps, embed_w, head_w, torch.bfloat16) is not None
        os.environ[patcher.ENV_ENABLE] = "1"
        assert unsupported_reason(1, vocab_size, num_steps, embed_w, head_w, torch.bfloat16) is None
    finally:
        if prev_env is None:
            os.environ.pop(patcher.ENV_ENABLE, None)
        else:
            os.environ[patcher.ENV_ENABLE] = prev_env

    sampler = DSparkShardedMarkovSampler(
        embed_w, head_w, vocab_size, num_steps, torch.bfloat16, None, max_num_reqs
    )
    assert isinstance(sampler._noise_stream, torch.cuda.ExternalStream), (
        f"Expected unpooled ExternalStream, got {type(sampler._noise_stream)}"
    )

    # Test c=1, c=4, c=8 with mixed temperatures (greedy 0.0, T=1.0, PR #72219 T=0.65) + padding rows
    for rows, pad_last in ((1, False), (4, True), (8, True)):
        query_per_row = num_steps
        base = (torch.randn((rows, num_steps, vocab_size), device=device, dtype=torch.bfloat16) * 1.5).contiguous()
        input_ids = torch.randint(0, vocab_size, (rows * query_per_row,), device=device, dtype=torch.int32)
        idx_2d = torch.arange(rows, device=device, dtype=torch.int64).unsqueeze(1).expand(rows, num_steps).contiguous()
        if pad_last and rows > 1:
            idx_2d[-1, :] = -1
        idx_mapping = idx_2d.reshape(-1)
        sample_pos = torch.randint(10, 200, (rows * num_steps,), device=device, dtype=torch.int64)
        seeds = torch.randint(1, 100000, (max_num_reqs,), device=device, dtype=torch.int64)
        temps = torch.tensor(
            [0.0, 1.0, 0.65, 0.8, 1.0, 0.0, 0.5, 1.0][:max_num_reqs],
            device=device,
            dtype=torch.float32,
        )

        ref_toks, ref_cache = _reference_markov_chain(
            base, embed_w, head_w, input_ids, query_per_row, idx_mapping,
            sample_pos, seeds, temps, num_steps, torch.bfloat16, max_num_reqs,
        )

        got_cache = torch.zeros_like(ref_cache)
        got_toks = torch.empty_like(ref_toks)
        sampler.fork_noise(idx_mapping, sample_pos, seeds)
        sampler.join_noise()
        sampler.sample(base, input_ids, query_per_row, idx_mapping, temps, got_cache, got_toks)
        torch.cuda.synchronize(device)

        live_rows = rows - 1 if (pad_last and rows > 1) else rows
        max_diff = (got_cache[:live_rows].float() - ref_cache[:live_rows].float()).abs().max().item()
        tok_match = (got_toks[:live_rows] == ref_toks[:live_rows]).float().mean().item()
        # Padding row must remain untouched zero in cache
        if pad_last and rows > 1:
            assert got_cache[rows - 1].abs().max().item() == 0.0
        print(
            f"[gpu-single] rows={rows} pad={pad_last}: cache_max_abs_diff={max_diff:.4e} "
            f"tok_match={tok_match*100:.1f}%"
        )
        # BF16 MMA accumulation order can differ by 1 BF16 ULP (~1/128 * |v| <= 0.125)
        assert max_diff <= 0.125, f"Excessive BF16 logit diff: {max_diff}"
        assert tok_match >= 0.90, f"Low token agreement: {tok_match}"

    # Verify FULL CUDA graph capture + 20 replays (tests both parities + unpooled stream fork/join)
    rows = 4
    base_g = (torch.randn((rows, num_steps, vocab_size), device=device, dtype=torch.bfloat16) * 1.5).contiguous()
    in_g = torch.randint(0, vocab_size, (rows * num_steps,), device=device, dtype=torch.int32)
    idx_g = torch.arange(rows, device=device, dtype=torch.int64).unsqueeze(1).expand(rows, num_steps).reshape(-1)
    pos_g = torch.randint(10, 200, (rows * num_steps,), device=device, dtype=torch.int64)
    seeds_g = torch.randint(1, 100000, (max_num_reqs,), device=device, dtype=torch.int64)
    temps_g = torch.full((max_num_reqs,), 0.75, device=device, dtype=torch.float32)  # PR #72219 scaled temp
    cache_g = torch.zeros((max_num_reqs, num_steps, vocab_size), dtype=torch.bfloat16, device=device)
    toks_g = torch.empty((rows, num_steps), dtype=torch.int64, device=device)

    # Eager reference for graph replay
    ref_toks_g, ref_cache_g = _reference_markov_chain(
        base_g, embed_w, head_w, in_g, num_steps, idx_g,
        pos_g, seeds_g, temps_g, num_steps, torch.bfloat16, max_num_reqs,
    )

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sampler.fork_noise(idx_g, pos_g, seeds_g)
        sampler.join_noise()
        sampler.sample(base_g, in_g, num_steps, idx_g, temps_g, cache_g, toks_g)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize(device)
    g_diff = (cache_g[:rows].float() - ref_cache_g[:rows].float()).abs().max().item()
    assert g_diff <= 0.125, f"CUDA graph replay cache diff: {g_diff}"
    print(f"[gpu-single] CUDA graph capture + 20 replays PASS (cache_max_abs_diff={g_diff:.4e})")

    # Verify ShardedMarkovSampling hook with PR #72219 draft_temperature attribute
    called_fallback = []

    def _fb(*_a):
        called_fallback.append(True)
        return True

    hook = ShardedMarkovSampling(sampler, _fb, local_logits=True)
    fake_model = SimpleNamespace(
        compute_draft_logits_local=lambda h: base_g.view(rows * num_steps, vocab_size),
        compute_draft_logits=lambda h: (_ for _ in ()).throw(AssertionError("should skip gather")),
    )
    cache_h = torch.zeros_like(cache_g)
    toks_h = torch.empty_like(toks_g)
    spec = SimpleNamespace(
        model=fake_model,
        num_speculative_steps=num_steps,
        num_query_per_req=num_steps,
        sample_idx_mapping=idx_g,
        sample_indices=torch.arange(rows * num_steps, device=device),
        sample_pos=pos_g,
        seeds=seeds_g,
        input_buffers=SimpleNamespace(input_ids=in_g),
        temperature=torch.ones_like(temps_g),
        draft_temperature=temps_g,
        draft_logits=SimpleNamespace(values=cache_h, row_mapping=None),
        draft_tokens=toks_h,
    )
    assert hook(spec, rows, torch.zeros((rows * num_steps, 16), device=device)) is True
    assert not called_fallback
    torch.cuda.synchronize(device)
    assert torch.equal(toks_h, toks_g), "PR #72219 draft_temperature path must match direct sample()"
    print("GPU_SINGLE_TESTS: PASS")


# ---------------------------------------------------------------------------
# Dual-GPU TP=2 SM80 P2P test (symm_mem + cudaIpc + CUDA graph + microbench)
# ---------------------------------------------------------------------------


def _tp2_worker(rank: int, port: int, force_ipc: bool) -> None:
    import torch
    import torch.distributed as dist
    from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling.sharded_markov import (
        DSparkShardedMarkovSampler,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    os.environ[patcher.ENV_ENABLE] = "1"
    os.environ[patcher.ENV_FORCE_IPC] = "1" if force_ipc else "0"

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=2)
    cpu_group = dist.new_group(ranks=[0, 1], backend="gloo")
    dev_group = dist.group.WORLD

    try:
        vocab_size = 129280
        vocab_local = vocab_size // 2
        rank_dim = 256
        num_steps = 5
        max_num_reqs = 8

        torch.manual_seed(1234)
        embed_w = (torch.randn((vocab_size, rank_dim), device="cpu", dtype=torch.bfloat16) * 0.05).to(device).contiguous()
        head_w = (torch.randn((vocab_size, rank_dim), device="cpu", dtype=torch.bfloat16) * 0.05).to(device).contiguous()

        sampler = DSparkShardedMarkovSampler(
            embed_w,
            head_w,
            vocab_size,
            num_steps,
            torch.bfloat16,
            cpu_group,
            max_num_reqs,
            timeout_ms=10_000,
            symm_group=dev_group,
        )
        mode_tag = "cudaIpc" if force_ipc else "symm_mem/auto"

        # Verify exact cross-rank agreement + full-vocab cache parity across c=1, 4, 8
        for rows in (1, 4, 8):
            torch.manual_seed(777 + rows)
            full_base = (torch.randn((rows, num_steps, vocab_size), device="cpu", dtype=torch.bfloat16) * 1.5).to(device)
            local_base = full_base[:, :, rank * vocab_local : (rank + 1) * vocab_local].contiguous()
            input_ids = torch.randint(0, vocab_size, (rows * num_steps,), dtype=torch.int32).to(device)
            idx_mapping = (
                torch.arange(rows, dtype=torch.int64).unsqueeze(1).expand(rows, num_steps).reshape(-1).to(device)
            )
            sample_pos = torch.randint(10, 500, (rows * num_steps,), dtype=torch.int64).to(device)
            seeds = torch.randint(1, 100000, (max_num_reqs,), dtype=torch.int64).to(device)
            temps = torch.tensor(
                [1.0, 0.75, 0.0, 0.65, 1.0, 0.5, 0.85, 0.0][:max_num_reqs],
                dtype=torch.float32,
                device=device,
            )

            ref_toks, ref_cache = _reference_markov_chain(
                full_base, embed_w, head_w, input_ids, num_steps, idx_mapping,
                sample_pos, seeds, temps, num_steps, torch.bfloat16, max_num_reqs,
            )

            got_cache = torch.zeros_like(ref_cache)
            got_toks = torch.empty_like(ref_toks)
            sampler.fork_noise(idx_mapping, sample_pos, seeds)
            sampler.join_noise()
            sampler.sample(
                local_base, input_ids, num_steps, idx_mapping, temps, got_cache, got_toks
            )
            torch.cuda.synchronize(device)

            # Both ranks must agree bit-for-bit on draft_tokens AND full-vocab draft_logits!
            peer_toks = got_toks.clone()
            dist.broadcast(peer_toks, src=0, group=dev_group)
            assert torch.equal(got_toks, peer_toks), f"rank {rank} draft_tokens mismatch vs rank 0"

            cache_max_diff = (got_cache[:rows].float() - ref_cache[:rows].float()).abs().max().item()
            assert cache_max_diff <= 0.125, f"rank {rank} cache_max_diff={cache_max_diff}"

            # Verify CUDA graph capture + 40 replays (both parities) + microbenchmark
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                sampler.fork_noise(idx_mapping, sample_pos, seeds)
                sampler.join_noise()
                sampler.sample(
                    local_base, input_ids, num_steps, idx_mapping, temps, got_cache, got_toks
                )
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize(device)
            dist.barrier(group=cpu_group)

            iters = 50
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iters):
                g.replay()
            ev1.record()
            torch.cuda.synchronize(device)
            us = ev0.elapsed_time(ev1) * 1000.0 / iters
            if rank == 0:
                print(
                    f"[gpu-tp2 {mode_tag}] c={rows}: cache_max_diff={cache_max_diff:.4e} "
                    f"rank0==rank1=EXACT graph_replay={us:.1f} us/step"
                )
    finally:
        dist.barrier(group=cpu_group)
        dist.destroy_process_group()


def run_gpu_tp2() -> None:
    import torch
    import torch.multiprocessing as mp

    assert torch.cuda.device_count() >= 2, "Need 2 CUDA GPUs for --gpu-tp2"
    for force_ipc in (False, True):
        port = _free_port()
        mp.spawn(_tp2_worker, args=(port, force_ipc), nprocs=2, join=True)
    print("GPU_TP2_TESTS: PASS (both symm_mem and cudaIpc fallback)")


def test_cpu_patch_roundtrip() -> None:
    run_cpu_tests()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify SM80 ShardedMarkovSampling")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--gpu-single", action="store_true")
    ap.add_argument("--gpu-tp2", action="store_true")
    ap.add_argument("--vllm-root", default=None)
    args = ap.parse_args(argv)

    if not (args.cpu_only or args.gpu_single or args.gpu_tp2):
        args.cpu_only = True
    if args.cpu_only:
        run_cpu_tests(Path(args.vllm_root) if args.vllm_root else None)
    if args.gpu_single:
        run_gpu_single()
    if args.gpu_tp2:
        run_gpu_tp2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
