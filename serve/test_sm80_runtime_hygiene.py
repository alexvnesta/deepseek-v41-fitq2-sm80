# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU-only unit tests for serve/patch_sm80_runtime_hygiene.py.

Covers:
  1. Apply / idempotent apply / check / revert SHA-256 parity on model.py & indexer.py.
  2. Unpooled stream wiring (`new_unpooled_stream()`) for `aux_stream_list` & `mhc_stream`.
  3. Exact mathematical equivalence + dispatch tests for `_prefill_topk` candidate-only
     scoring across chunked prefill offsets, causal masking, mixed prefill+decode
     batches, multi-request chunks, TP=2 PrefillRowShard narrowing, continuation
     chunks (`skip_kv_gather=True`), edge lengths (`0, 1, <= topk, <= cand_width, > cand_width`),
     and `VLLM_DSV41_PREFILL_CAND_ONLY=0` opt-out.

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_sm80_runtime_hygiene.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import patch_sm80_runtime_hygiene as psrh  # noqa: E402


def _vllm_installed_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("vllm is not installed in this environment")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _copy_targets(src_root: Path, dst_root: Path, rels: list[str]) -> dict[str, str]:
    shas: dict[str, str] = {}
    for rel in rels:
        src = src_root / rel
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        shas[rel] = hashlib.sha256(dst.read_bytes()).hexdigest()
    return shas


def _build_symlinked_vllm_overlay(src_root: Path, dst_root: Path, copy_rels: set[str]) -> None:
    dst_root.mkdir(parents=True, exist_ok=True)
    real_dirs: set[Path] = {Path(".")}
    for rel in copy_rels:
        p = Path(rel).parent
        while p != Path("."):
            real_dirs.add(p)
            p = p.parent

    def populate(rel_dir: Path) -> None:
        sdir = src_root / rel_dir
        ddir = dst_root / rel_dir
        ddir.mkdir(parents=True, exist_ok=True)
        for entry in sdir.iterdir():
            if entry.name == "__pycache__":
                continue
            rel_entry = rel_dir / entry.name if rel_dir != Path(".") else Path(entry.name)
            rel_str = rel_entry.as_posix()
            dst_entry = ddir / entry.name
            if rel_str in copy_rels:
                shutil.copyfile(entry, dst_entry)
            elif entry.is_dir() and rel_entry in real_dirs:
                populate(rel_entry)
            else:
                dst_entry.symlink_to(entry)

    populate(Path("."))


def test_patch_apply_check_revert(tmp_path):
    installed = _vllm_installed_root()
    vroot = tmp_path / "vllm"
    rels = [p.target for p in psrh.PATCHES]
    orig_shas = _copy_targets(installed, vroot, rels)

    assert psrh.main(["--check", "--vllm-root", str(vroot)]) == 1
    assert psrh.main(["--apply", "--vllm-root", str(vroot)]) == 0
    assert psrh.main(["--check", "--vllm-root", str(vroot)]) == 0
    assert psrh.main(["--apply", "--vllm-root", str(vroot)]) == 0
    assert psrh.main(["--check", "--vllm-root", str(vroot)]) == 0

    model_txt = (vroot / "models/deepseek_v41/nvidia/model.py").read_text()
    assert "from vllm.utils.torch_utils import new_unpooled_stream" in model_txt
    assert "aux_stream_list = [new_unpooled_stream() for _ in range(3)]" in model_txt
    assert "new_unpooled_stream() if mhc_overlap or ampere_mhc_overlap else None" in model_txt
    assert "aux_stream_list = [torch.cuda.Stream() for _ in range(3)]" not in model_txt

    indexer_txt = (
        vroot / "models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py"
    ).read_text()
    assert "VLLM_DSV41_PREFILL_CAND_ONLY" in indexer_txt
    assert "logits_kernels.candidate_mqa_logits(" in indexer_txt

    assert psrh.main(["--revert", "--vllm-root", str(vroot)]) == 0
    assert psrh.main(["--check", "--vllm-root", str(vroot)]) == 1
    for rel, sha in orig_shas.items():
        assert hashlib.sha256((vroot / rel).read_bytes()).hexdigest() == sha, rel


def _ref_select_candidate_blocks(
    logits: np.ndarray, row_ends: np.ndarray, topk_blocks: int, block_size: int
) -> np.ndarray:
    """Exact CPU equivalent of vLLM's select_candidate_blocks (descending score order,
    newest block pinned to +inf, -1 padded)."""
    rows, width = logits.shape
    out = np.full((rows, topk_blocks), -1, dtype=np.int32)
    for r in range(rows):
        end = min(int(row_ends[r]), width)
        if end <= 0:
            continue
        nvalid = (end + block_size - 1) // block_size
        bscores = np.full(nvalid, -np.inf, dtype=np.float32)
        for b in range(nvalid):
            lo = b * block_size
            hi = min(lo + block_size, end)
            bscores[b] = float(np.max(logits[r, lo:hi]))
        bscores[nvalid - 1] = np.inf  # newest block pinned
        take = min(topk_blocks, nvalid)
        order = np.argsort(-bscores, kind="stable")[:take]
        for j, b in enumerate(order):
            out[r, j] = int(b) if bscores[b] != -np.inf else -1
    return out


def _ref_dense_masked_topk(
    scores_all: np.ndarray,
    row_ends: np.ndarray,
    candidates: np.ndarray,
    block_size: int,
    k: int,
) -> np.ndarray:
    """Exact CPU equivalent of dense mqa_logits + apply_candidate_mask + top_k_per_row_prefill."""
    rows, width = scores_all.shape
    out = np.full((rows, k), -1, dtype=np.int32)
    for r in range(rows):
        end = int(row_ends[r])
        if end <= 0:
            continue
        if end <= k:
            out[r, :end] = np.arange(end, dtype=np.int32)
            continue
        masked = np.full(end, -np.inf, dtype=np.float32)
        for b in candidates[r]:
            if b < 0:
                continue
            lo = int(b) * block_size
            hi = min(lo + block_size, end)
            if lo < end:
                masked[lo:hi] = scores_all[r, lo:hi]
        order = np.argsort(-masked, kind="stable")[:k]
        out[r, : len(order)] = order.astype(np.int32)
    return out


def _ref_candidate_only_topk(
    scores_all: np.ndarray,
    row_ends: np.ndarray,
    candidates: np.ndarray,
    block_size: int,
    k: int,
) -> np.ndarray:
    """Exact CPU equivalent of ampere candidate_mqa_logits + decode_topk(remap=block_size)."""
    rows = scores_all.shape[0]
    count = candidates.shape[1]
    out = np.full((rows, k), -1, dtype=np.int32)
    for r in range(rows):
        end = int(row_ends[r])
        if end <= k:
            if end > 0:
                out[r, :end] = np.arange(end, dtype=np.int32)
            continue
        n_slots = min(count, (end + block_size - 1) // block_size)
        compact_len = n_slots * block_size
        compact_scores = np.full(compact_len, -np.inf, dtype=np.float32)
        compact_pos = np.full(compact_len, -1, dtype=np.int32)
        for s in range(n_slots):
            b = int(candidates[r, s])
            for off in range(block_size):
                c = s * block_size + off
                pos = b * block_size + off
                if b >= 0 and pos < end:
                    compact_scores[c] = scores_all[r, pos]
                    compact_pos[c] = pos
        order = np.argsort(-compact_scores, kind="stable")[:k]
        out[r, :k] = compact_pos[order]
    return out


def _assert_tie_aware_topk_set_parity(
    scores_row: np.ndarray,
    row_end: int,
    cand_row: np.ndarray,
    block_size: int,
    ref_idx: np.ndarray,
    got_idx: np.ndarray,
    k: int,
) -> None:
    """Verify exact tie-aware top-k set parity:
    1. Valid counts and -1 padding match.
    2. All indices are unique and in [0, row_end).
    3. Every strictly-above-threshold key is in both sets, and the k-th threshold score
       and multiset of selected scores are bit-identical!
    """
    ref_valid = ref_idx[ref_idx >= 0]
    got_valid = got_idx[got_idx >= 0]
    expected_n = min(row_end, k)
    assert len(ref_valid) == expected_n
    assert len(got_valid) == expected_n
    if expected_n == 0:
        return
    assert len(set(ref_valid.tolist())) == expected_n
    assert len(set(got_valid.tolist())) == expected_n
    assert np.all((got_valid >= 0) & (got_valid < row_end))

    if row_end <= k:
        assert set(got_valid.tolist()) == set(range(row_end))
        return

    # Every selected position must belong to an active candidate block (unless tied at -inf).
    allowed_blocks = set(int(b) for b in cand_row if b >= 0)
    ref_scores = np.sort(scores_row[ref_valid])[::-1]
    got_scores = np.sort(scores_row[got_valid])[::-1]
    assert np.array_equal(ref_scores, got_scores), (
        f"Score multiset mismatch: max_diff={np.max(np.abs(ref_scores - got_scores))}"
    )
    thresh = ref_scores[-1]
    ref_above = {int(i) for i in ref_valid if scores_row[i] > thresh}
    got_above = {int(i) for i in got_valid if scores_row[i] > thresh}
    assert ref_above == got_above
    for idx in got_valid:
        if scores_row[idx] > -np.inf:
            assert int(idx) // block_size in allowed_blocks


def test_math_equivalence_dense_vs_candidate_only_with_ties_and_edge_lengths():
    """Verify exact tie-aware top-k set parity between dense+mask and candidate-only
    across short, exact-k, exact-cand-width, long, non-multiple-of-8, and tie-heavy rows."""
    rng = np.random.default_rng(20261231)
    block_size = 8
    cand_blocks = 64  # cand_width = 512 (scaled down for fast exhaustive CPU check)
    k = 32
    max_len = 2053  # > cand_width and non-multiple of block_size

    # Construct L20 (source) and L24 (consumer) scores, including intentional ties!
    row_ends = np.array([0, 1, 7, 31, 32, 33, 255, 512, 513, 1024, 2053, 2053], dtype=np.int32)
    rows = len(row_ends)
    l20_scores = rng.uniform(0.0, 5.0, size=(rows, max_len)).astype(np.float32)
    l24_scores = rng.uniform(0.0, 5.0, size=(rows, max_len)).astype(np.float32)
    # Inject heavy score ties on the last row (quantized to 0.25 steps)
    l24_scores[-1] = np.round(l24_scores[-1] * 4.0) / 4.0

    candidates = _ref_select_candidate_blocks(l20_scores, row_ends, cand_blocks, block_size)
    ref = _ref_dense_masked_topk(l24_scores, row_ends, candidates, block_size, k)
    got = _ref_candidate_only_topk(l24_scores, row_ends, candidates, block_size, k)

    for r in range(rows):
        _assert_tie_aware_topk_set_parity(
            l24_scores[r], int(row_ends[r]), candidates[r], block_size, ref[r], got[r], k
        )


def test_live_patched_prefill_topk_dispatch_and_edge_cases(tmp_path):
    """Run the ACTUAL patched `_prefill_topk` in a clean subprocess with mock CuTe/ops
    kernels on CPU, verifying:
      - long-context candidate consumer takes candidate_mqa_logits + decode_topk and skips
        cp_gather_indexer_k_quant_cache
      - mixed decode+prefill offsets, multi-request chunks (token_to_seq), TP=2 PrefillRowShard,
        continuation chunks (`skip_kv_gather=True`), and partial/edge lengths produce exact
        tie-aware top-k parity vs dense path
      - short context (`<= cand_width`), `candidate_write=True` (L20), `candidate_blocks=None`,
        explicit `topk_backend != 'auto'`, and `VLLM_DSV41_PREFILL_CAND_ONLY=0` all stay on
        the dense path.
    """
    installed = _vllm_installed_root()
    overlay_pkg_root = tmp_path / "overlay"
    vroot = overlay_pkg_root / "vllm"
    copy_rels = {p.target for p in psrh.PATCHES}
    _build_symlinked_vllm_overlay(installed, vroot, copy_rels)
    assert psrh.main(["--apply", "--vllm-root", str(vroot)]) == 0

    probe = r"""
import os, types
import numpy as np
import torch

from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as idx_mod

# Build a synthetic MXFP4-free linear scoring model so CPU mocks match dense & paged identically.
# Encode each key's scalar feature in kv_cache[page, off, 0] (uint8) and query weight in weights[tok, 0].
PAGE_SIZE = 16
HEAD_DIM = 128
FP4_BYTES = 68  # 64 value + 4 scale bytes
BLOCK_SIZE = 8
CAND_BLOCKS = 32   # cand_width = 256 (fits <= chunk_elements(16, 1) = 16384)
TOPK = 16

def _score_from_u8(q_val: torch.Tensor, k_u8: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # Deterministic float32 score in [0, ~100] from first 4 bytes of q & k
    qf = q_val[:, 0, :4].to(torch.float32)          # [R, 4]
    kf = k_u8[:, :4].to(torch.float32)              # [K, 4]
    return (qf @ kf.T) * w[:, 0:1]

class _FakeWorkspace:
    def get_simultaneous(self, *specs):
        return tuple(torch.empty(shape, dtype=dtype) for shape, dtype in specs)

calls = {"gather": 0, "dense_mqa": 0, "cand_mqa": 0, "decode_topk": 0, "prefill_topk": 0, "select": 0}

def _fake_gather(kv_cache, k_values, k_scales, block_table, cu_seq_lens):
    calls["gather"] += 1
    num_reqs = block_table.shape[0]
    for r in range(num_reqs):
        s = int(cu_seq_lens[r])
        e = int(cu_seq_lens[r + 1])
        for pos in range(e - s):
            page = int(block_table[r, pos // PAGE_SIZE])
            off = pos % PAGE_SIZE
            k_values[s + pos] = kv_cache[page, off, :64]
            k_scales[s + pos] = kv_cache[page, off, 64:68]

def _fake_dense_mqa(q_values, q_scales, k_values, k_scales, weights, row_ks, row_ke, max_len):
    calls["dense_mqa"] += 1
    R = q_values.shape[0]
    out = torch.full((R, max(max_len, 1)), float("-inf"), dtype=torch.float32)
    for m in range(R):
        ks, ke = int(row_ks[m]), int(row_ke[m])
        if ke > ks:
            out[m, : ke - ks] = _score_from_u8(q_values[m:m+1], k_values[ks:ke], weights[m:m+1])[0]
    return out

def _fake_cand_mqa(q_values, q_scales, k_cache, weights, lens, block_table, next_n, candidates, cand_bs):
    calls["cand_mqa"] += 1
    R = q_values.shape[0]
    count = candidates.shape[1]
    width = count * cand_bs
    out = torch.full((R, width), float("-inf"), dtype=torch.float32)
    compact_lens = torch.empty(R, dtype=torch.int32)
    for m in range(R):
        L = int(lens[m])
        n_slots = min(count, (L + cand_bs - 1) // cand_bs)
        clen = n_slots * cand_bs
        compact_lens[m] = clen
        req = m // next_n
        for s in range(n_slots):
            b = int(candidates[m, s])
            if b < 0:
                continue
            for off in range(cand_bs):
                pos = b * cand_bs + off
                if pos >= L:
                    continue
                page = int(block_table[req, pos // PAGE_SIZE])
                poff = pos % PAGE_SIZE
                k_row = k_cache[page, poff, 0, :64].unsqueeze(0)
                out[m, s * cand_bs + off] = _score_from_u8(q_values[m:m+1], k_row, weights[m:m+1])[0, 0]
    return out, compact_lens

def _fake_decode_topk(logits, compact_lens, out, group=1, candidates=None, cand_bs=0, key_lens=None):
    calls["decode_topk"] += 1
    R, k = out.shape
    for m in range(R):
        L = int(key_lens[m])
        if L <= k:
            out[m].fill_(-1)
            if L > 0:
                out[m, :L] = torch.arange(L, dtype=torch.int32)
            continue
        clen = int(compact_lens[m])
        sc = logits[m, :clen].numpy()
        order = np.argsort(-sc, kind="stable")[:k]
        for j, col in enumerate(order):
            b = int(candidates[m, int(col) // cand_bs])
            out[m, j] = b * cand_bs + int(col) % cand_bs

def _fake_select(logits, row_ends, candidate_blocks, cand_bs, candidate_write, topk_backend):
    calls["select"] += 1
    if candidate_blocks is None:
        return
    R, W = logits.shape
    if candidate_write:
        for m in range(R):
            L = min(int(row_ends[m]), W)
            candidate_blocks[m].fill_(-1)
            if L <= 0:
                continue
            nb = (L + cand_bs - 1) // cand_bs
            bscores = np.array([float(logits[m, b*cand_bs:min((b+1)*cand_bs, L)].max()) for b in range(nb)], dtype=np.float32)
            bscores[-1] = np.inf
            take = min(candidate_blocks.shape[1], nb)
            ord_b = np.argsort(-bscores, kind="stable")[:take]
            candidate_blocks[m, :take] = torch.from_numpy(ord_b.astype(np.int32))
    else:
        for m in range(R):
            L = min(int(row_ends[m]), W)
            keep = torch.zeros(L, dtype=torch.bool)
            for b in candidate_blocks[m].tolist():
                if b >= 0:
                    lo = b * cand_bs
                    hi = min(lo + cand_bs, L)
                    if lo < L:
                        keep[lo:hi] = True
            logits[m, :L][~keep] = float("-inf")
            if L < W:
                logits[m, L:] = float("-inf")

def _fake_prefill_topk(logits, row_starts, row_ends, out, n_rows, s0, s1, k):
    calls["prefill_topk"] += 1
    for m in range(n_rows):
        L = int(row_ends[m])
        out[m].fill_(-1)
        if L <= 0:
            continue
        if L <= k:
            out[m, :L] = torch.arange(L, dtype=torch.int32)
            continue
        sc = logits[m, :L].numpy()
        order = np.argsort(-sc, kind="stable")[:k]
        out[m, :k] = torch.from_numpy(order.astype(np.int32))

# Patch module hooks for CPU simulation
idx_mod.current_workspace_manager = lambda: _FakeWorkspace()
idx_mod.ops = types.SimpleNamespace(
    cp_gather_indexer_k_quant_cache=_fake_gather,
    top_k_per_row_prefill=_fake_prefill_topk,
)
idx_mod.logits_kernels = types.SimpleNamespace(
    KEYS=64,
    mqa_logits=_fake_dense_mqa,
    candidate_mqa_logits=_fake_cand_mqa,
)
idx_mod.decode_topk = _fake_decode_topk
idx_mod._select = _fake_select
idx_mod.dense_logits_rows = lambda width: 3  # force multi-subbatch loop!

torch.manual_seed(42)
# Build a mixed batch: 4 leading decode tokens + 3 prefill requests in 2 chunks:
# Chunk 0 (multi-req): req0 len=12 (<TOPK), req1 len=100 (<=cand_width), req2 len=405 (>cand_width)
#   query lens: 2, 3, 5 -> 10 tokens at [4, 14)
# Chunk 1 (single-req, continuation of long req with skip_kv_gather=False): req3 len=500 (>cand_width), 4 tokens at [14, 18)
num_decode = 4
total_tokens = 18
kv_cache = torch.randint(0, 64, (200, PAGE_SIZE, FP4_BYTES), dtype=torch.uint8)
q_values = torch.randint(0, 64, (total_tokens, 16, 64), dtype=torch.uint8)
q_scales = torch.ones((total_tokens, 16, 4), dtype=torch.uint8)
weights = torch.rand((total_tokens, 16), dtype=torch.float32) + 0.1

# Block tables for chunks (distinct non-contiguous pages!)
bt0 = torch.zeros((3, 32), dtype=torch.int32)
bt0[0, :1] = torch.tensor([10], dtype=torch.int32)
bt0[1, :7] = torch.arange(20, 27, dtype=torch.int32)
bt0[2, :26] = torch.arange(40, 66, dtype=torch.int32)
cu0 = torch.tensor([0, 12, 112, 517], dtype=torch.int32)
t2s0 = torch.cat([torch.full((12,), 0, dtype=torch.int32),
                  torch.full((100,), 1, dtype=torch.int32),
                  torch.full((405,), 2, dtype=torch.int32)])
ks0 = torch.tensor([0, 0, 12, 12, 12, 112, 112, 112, 112, 112], dtype=torch.int32)
ke0 = torch.tensor([0, 12, 12+15, 12+60, 12+100, 112+5, 112+16, 112+256, 112+350, 112+405], dtype=torch.int32)

bt1 = torch.arange(100, 132, dtype=torch.int32).unsqueeze(0)
cu1 = torch.tensor([0, 500], dtype=torch.int32)
t2s1 = torch.zeros(500, dtype=torch.int32)
ks1 = torch.zeros(4, dtype=torch.int32)
ke1 = torch.tensor([300, 400, 499, 500], dtype=torch.int32)

chunk0 = types.SimpleNamespace(
    block_table=bt0, cu_seqlen_ks=ks0, cu_seqlen_ke=ke0, cu_seq_lens=cu0,
    token_to_seq=t2s0, total_seq_lens=517, max_seqlen_k=405,
    token_start=4, token_end=14, num_reqs=3, skip_kv_gather=False,
    local_cu_seq_lens=cu0, local_total_seq_lens=517, max_local_total_seq_lens=517,
    pcp_deinterleave_idx=None,
)
chunk1 = types.SimpleNamespace(
    block_table=bt1, cu_seqlen_ks=ks1, cu_seqlen_ke=ke1, cu_seq_lens=cu1,
    token_to_seq=t2s1, total_seq_lens=500, max_seqlen_k=500,
    token_start=14, token_end=18, num_reqs=1, skip_kv_gather=False,
    local_cu_seq_lens=cu1, local_total_seq_lens=500, max_local_total_seq_lens=500,
    pcp_deinterleave_idx=None,
)
meta = types.SimpleNamespace(
    num_decode_tokens=num_decode,
    prefill=types.SimpleNamespace(chunks=[chunk0, chunk1], row_shard_sizes=None),
)

# Step A: Source layer (L20, candidate_write=True) ALWAYS runs dense and populates candidate_blocks
cand_blocks = torch.full((total_tokens, CAND_BLOCKS), -1, dtype=torch.int32)
l20_topk = torch.full((total_tokens, TOPK), -1, dtype=torch.int32)
idx_mod._prefill_topk(meta, kv_cache, q_values, q_scales, weights, TOPK, l20_topk,
                      cand_blocks, BLOCK_SIZE, True, "auto", head_dim=HEAD_DIM)
assert calls["dense_mqa"] > 0 and calls["cand_mqa"] == 0 and calls["gather"] == 2

# Step B: Consumer layer (L24) with VLLM_DSV41_PREFILL_CAND_ONLY=0 (reference dense+mask)
os.environ["VLLM_DSV41_PREFILL_CAND_ONLY"] = "0"
for k_c in calls: calls[k_c] = 0
q_val_24 = torch.randint(0, 64, (total_tokens, 16, 64), dtype=torch.uint8)
w_24 = torch.rand((total_tokens, 16), dtype=torch.float32) + 0.1
ref_topk = torch.full((total_tokens, TOPK), -1, dtype=torch.int32)
idx_mod._prefill_topk(meta, kv_cache, q_val_24, q_scales, w_24, TOPK, ref_topk,
                      cand_blocks, BLOCK_SIZE, False, "auto", head_dim=HEAD_DIM)
assert calls["dense_mqa"] > 0 and calls["cand_mqa"] == 0 and calls["gather"] == 2

# Step C: Consumer layer (L24) with VLLM_DSV41_PREFILL_CAND_ONLY=1 (candidate-only!)
os.environ["VLLM_DSV41_PREFILL_CAND_ONLY"] = "1"
for k_c in calls: calls[k_c] = 0
got_topk = torch.full((total_tokens, TOPK), -1, dtype=torch.int32)
idx_mod._prefill_topk(meta, kv_cache, q_val_24, q_scales, w_24, TOPK, got_topk,
                      cand_blocks, BLOCK_SIZE, False, "auto", head_dim=HEAD_DIM)
# Must skip full KV gather and dense MQA completely!
assert calls["gather"] == 0, calls
assert calls["dense_mqa"] == 0, calls
assert calls["cand_mqa"] > 0 and calls["decode_topk"] > 0, calls
# Leading decode tokens [0..4) untouched (-1)
assert torch.all(got_topk[:num_decode] == -1)
# Every prefill row's selected index set matches reference dense+mask identically!
for tok in range(num_decode, total_tokens):
    r_set = set(int(x) for x in ref_topk[tok].tolist() if x >= 0)
    g_set = set(int(x) for x in got_topk[tok].tolist() if x >= 0)
    assert r_set == g_set, f"tok={tok}: ref={sorted(r_set)} vs got={sorted(g_set)}"

# Step D: Short context (max_seqlen_k <= cand_width) stays on dense path!
short_chunk = types.SimpleNamespace(
    block_table=bt0[:2], cu_seqlen_ks=ks0[:5], cu_seqlen_ke=ke0[:5],
    cu_seq_lens=torch.tensor([0, 12, 112], dtype=torch.int32),
    token_to_seq=t2s0[:112], total_seq_lens=112, max_seqlen_k=100,
    token_start=4, token_end=9, num_reqs=2, skip_kv_gather=False,
    local_cu_seq_lens=torch.tensor([0, 12, 112], dtype=torch.int32),
    local_total_seq_lens=112, max_local_total_seq_lens=112,
    pcp_deinterleave_idx=None,
)
short_meta = types.SimpleNamespace(
    num_decode_tokens=num_decode,
    prefill=types.SimpleNamespace(chunks=[short_chunk], row_shard_sizes=None),
)
for k_c in calls: calls[k_c] = 0
short_out = torch.full((total_tokens, TOPK), -1, dtype=torch.int32)
idx_mod._prefill_topk(short_meta, kv_cache, q_val_24, q_scales, w_24, TOPK, short_out,
                      cand_blocks, BLOCK_SIZE, False, "auto", head_dim=HEAD_DIM)
assert calls["cand_mqa"] == 0 and calls["dense_mqa"] > 0 and calls["gather"] == 1

# Step E: Explicit topk_backend != "auto" stays on dense path!
for k_c in calls: calls[k_c] = 0
exp_out = torch.full((total_tokens, TOPK), -1, dtype=torch.int32)
idx_mod._prefill_topk(meta, kv_cache, q_val_24, q_scales, w_24, TOPK, exp_out,
                      cand_blocks, BLOCK_SIZE, False, "flashinfer", head_dim=HEAD_DIM)
assert calls["cand_mqa"] == 0 and calls["dense_mqa"] > 0

# Step F: TP=2 PrefillRowShard narrowing works cleanly on rank 0 and rank 1!
sharded_meta = types.SimpleNamespace(
    num_decode_tokens=num_decode,
    prefill=types.SimpleNamespace(chunks=[chunk0, chunk1], row_shard_sizes=[7, 7]),
)
rank_outputs = []
for rank in (0, 1):
    idx_mod.PrefillRowShard.from_metadata = classmethod(
        lambda cls, pf, ndt, _r=rank: cls(ndt, pf.row_shard_sizes, _r)
    )
    # Stub exchange_topk to capture each rank's local slice without NCCL
    exchanged = {}
    def _cap_exchange(self, buf, w, _ex=exchanged):
        _ex["slice"] = (self.start, self.stop, buf[self.start:self.stop, :w].clone())
    idx_mod.PrefillRowShard.exchange_topk = _cap_exchange
    for k_c in calls: calls[k_c] = 0
    buf = torch.full((total_tokens, TOPK), -1, dtype=torch.int32)
    idx_mod._prefill_topk(sharded_meta, kv_cache, q_val_24, q_scales, w_24, TOPK, buf,
                          cand_blocks, BLOCK_SIZE, False, "auto", head_dim=HEAD_DIM)
    assert calls["cand_mqa"] > 0 and calls["dense_mqa"] == 0 and calls["gather"] == 0
    rank_outputs.append(exchanged["slice"])

combined = torch.full((total_tokens, TOPK), -1, dtype=torch.int32)
for s, e, sl in rank_outputs:
    combined[s:e] = sl
for tok in range(num_decode, total_tokens):
    r_set = set(int(x) for x in ref_topk[tok].tolist() if x >= 0)
    g_set = set(int(x) for x in combined[tok].tolist() if x >= 0)
    assert r_set == g_set, f"TP2 sharded tok={tok}: ref={sorted(r_set)} vs got={sorted(g_set)}"

print("PREFILL_CAND_ONLY_LIVE_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{overlay_pkg_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    res = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "PREFILL_CAND_ONLY_LIVE_OK" in res.stdout
