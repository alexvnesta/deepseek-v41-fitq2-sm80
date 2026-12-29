"""GPU parity & CUDA-graph test for SM80 fused Triton IndexPool kernels vs eager reference."""
from __future__ import annotations

import pytest
import torch

from hy41_sm80.hy41_vllm_plugin import (
    INDEX_DIM,
    INDEX_FLOOR,
    INDEX_POOL_PAGE_SIZE,
    PickGroupsFused,
    PickGroupsWriting,
    frequencies,
    load_hy41_sm80_ops,
    pooled,
    rotary,
    store_keys,
)
from hy41_sm80.indexpool_sm80 import pool_quantize_write_sm80, quantize_query_sm80


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quantize_query_sm80_parity():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    ops = load_hy41_sm80_ops()
    tokens, heads = 24, 32
    q = torch.randn(tokens, heads, INDEX_DIM, device=dev, dtype=torch.bfloat16)
    hw = torch.randn(tokens, heads, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(tokens, device=dev, dtype=torch.int64) * 3 + 7
    params = {"rope_type": "default", "rope_theta": 10000.0}

    # Reference eager path
    angle = frequencies(pos, params).repeat_interleave(heads, 0)
    ref_code, ref_scale = ops.fp8_rotated(rotary(q.reshape(-1, INDEX_DIM), angle).contiguous(), INDEX_FLOOR)
    ref_code = ref_code.view(tokens, heads, INDEX_DIM)
    ref_w = hw.float() * (heads**-0.5 * INDEX_DIM**-0.5) * ref_scale.view(tokens, heads)

    # Fused SM80 Triton path
    got_code, got_w = quantize_query_sm80(q, hw, pos, params, padded_heads=heads)
    match_frac = (got_code == ref_code).float().mean().item()
    assert match_frac >= 0.9999, f"query code match_frac={match_frac:.6f}"
    assert (got_w - ref_w).abs().max().item() < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pool_quantize_write_sm80_parity_and_null_page():
    torch.manual_seed(1)
    dev = torch.device("cuda")
    ops = load_hy41_sm80_ops()
    slots, ratio = 20, 4
    proj = torch.randn(slots, ratio, 2 * INDEX_DIM, device=dev, dtype=torch.float32)
    ape = torch.randn(ratio, INDEX_DIM, device=dev, dtype=torch.float32)
    norm_w = torch.randn(INDEX_DIM, device=dev, dtype=torch.bfloat16)
    eps = 1e-6
    pos = torch.arange(slots, device=dev, dtype=torch.int64) * 4
    params = {"rope_type": "default", "rope_theta": 10000.0}

    num_blocks = 8
    ref_cache = torch.randint(0, 255, (num_blocks, INDEX_POOL_PAGE_SIZE, INDEX_DIM + 4), device=dev, dtype=torch.uint8)
    got_cache = ref_cache.clone()
    table = torch.tensor([[0, 2, 3, 4], [5, 0, 6, 7]], device=dev, dtype=torch.int32)
    owner = torch.randint(0, 2, (slots,), device=dev, dtype=torch.int32)
    # Unique (page, row) per slot, spanning both page 0 (guarded) and non-zero pages
    group = torch.arange(slots, device=dev, dtype=torch.int32) * 10
    live = torch.ones(slots, device=dev, dtype=torch.bool)
    live[3] = False
    live[11] = False

    # Reference eager path
    key = pooled(proj, ape, norm_w, eps)
    ref_code, ref_scale = ops.fp8_rotated(rotary(key, frequencies(pos, params)).contiguous(), INDEX_FLOOR)
    col = (group // INDEX_POOL_PAGE_SIZE).clamp(0, table.shape[1] - 1)
    page = table[owner.long(), col].long()
    store_keys(ref_cache, ref_code, ref_scale, page, group % INDEX_POOL_PAGE_SIZE, live)

    # Fused SM80 Triton path
    pool_quantize_write_sm80(proj, ape, norm_w, eps, pos, params, got_cache, table, owner, group, live, mx_scales=False)

    # Page 0 must be 100% untouched byte-for-byte
    assert torch.equal(got_cache[0], ref_cache[0])
    # Planar layout: [blocks, PAGE*128] codes + [blocks, PAGE*4] scales
    ref_flat = ref_cache.reshape(num_blocks, -1)
    got_flat = got_cache.reshape(num_blocks, -1)
    code_bytes = INDEX_POOL_PAGE_SIZE * INDEX_DIM
    code_match = (got_flat[:, :code_bytes] == ref_flat[:, :code_bytes]).float().mean().item()
    assert code_match >= 0.9999, f"key code match={code_match:.6f}"
    assert torch.equal(got_flat[:, code_bytes:], ref_flat[:, code_bytes:])


def _pick(picker, scores, upper, count):
    """Run ``picker`` into a slice of a wider buffer and check that it stays inside the slice."""
    buffer = torch.full((scores.shape[0], count + 3), -7, dtype=torch.int32, device=scores.device)
    out = buffer[:, :count]
    picker.forward(scores, upper, None, out, count, scores.shape[1])
    assert (buffer[:, count:] == -7).all()
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("count", [509, 510, 511, 512])  # Hy4.1 uses 511; 512 needs no trim
def test_pick_groups_fused_matches_eager(count):
    torch.manual_seed(2)
    dev = torch.device("cuda")
    rows, width = 64, 4096
    scores = torch.randn(rows, width, device=dev)
    upper = torch.randint(count, width + 1, (rows,), device=dev, dtype=torch.int32)
    upper[:4] = torch.tensor([0, 1, count - 1, count], device=dev, dtype=torch.int32)

    eager = _pick(PickGroupsWriting(), scores, upper, count)
    fused = _pick(PickGroupsFused(), scores, upper, count)
    assert torch.equal(fused, eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("count", [509, 510, 511])
def test_pick_groups_fused_tie_breaking(monkeypatch, count):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import topk

    torch.manual_seed(3)
    dev = torch.device("cuda")
    rows, width, wanted = 8, 1024, 512
    scores = torch.randn(rows, width, device=dev)
    # Candidates in random order, so the position in the row and the group index disagree
    best = torch.stack([torch.randperm(width)[:wanted] for _ in range(rows)]).to(dev, torch.int32)
    scores[1] = 0.0  # every candidate ties
    scores[2] = scores[2].round()  # few distinct values
    scores[3, best[3, [7, 90, 400]].long()] = -9.0  # three-way tie for the lowest score
    best[4, ::5] = -1  # many unused slots
    best[5] = -1  # no group at all
    best[6, 17] = -1  # one unused slot
    scores[7, best[7, :2].long()] = float("-inf")  # real groups that tie with unused slots
    best[7, 2:4] = -1
    # Both pickers trim the same candidates, whatever decode_topk itself does with ties
    monkeypatch.setattr(topk, "decode_topk", lambda _scores, _upper, out: out.copy_(best))

    eager = _pick(PickGroupsWriting(), scores, None, count)
    fused = _pick(PickGroupsFused(), scores, None, count)

    # The rule itself: drop the lowest scores, and among ties the highest position
    value = scores.gather(1, best.clamp(min=0).long()).masked_fill(best < 0, float("-inf"))
    for row, row_values in enumerate(value.tolist()):
        kept = sorted(range(wanted), key=lambda p: (-row_values[p], p))[:count]
        assert sorted(fused[row].tolist()) == sorted(best[row, kept].tolist()), f"row {row}"
    assert torch.equal(fused, eager), "same groups, but not in torch.topk(sorted=False) order"
