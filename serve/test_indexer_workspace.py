# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU tests for patch_indexer_workspace.py. Run inside the patched image:

  python3 -m pytest -q test_indexer_workspace.py

They cover the size the switch produces and the prefill chunk planner under a smaller
key limit: every request planned once and in order, no chunk over the limit, and the
same plan as vLLM 0.35.0's limit whenever a step's keys fit the smaller one.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends.mla import indexer as ix

ENV = "VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT"
MAX_MODEL_LEN = 327_680
STOCK_FACTOR = 2  # what 0.35.0 resolves above 262,144 tokens
plan = ix.DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks


def _config(max_model_len: int = MAX_MODEL_LEN, factor: int = STOCK_FACTOR):
    return SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=max_model_len),
        attention_config=SimpleNamespace(sparse_mla_prefill_workspace_factor=factor),
    )


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_unset_keeps_stock_size(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, raw)
    assert ix.get_max_prefill_buffer_size(_config()) == MAX_MODEL_LEN * 8 * STOCK_FACTOR
    assert ix.get_max_prefill_buffer_size(_config(163_840, 5)) == 163_840 * 8 * 5


@pytest.mark.parametrize("mult", [1, 2, 5, 16])
def test_rows_multiplier(monkeypatch, mult):
    monkeypatch.setenv(ENV, str(mult))
    assert ix.get_max_prefill_buffer_size(_config()) == MAX_MODEL_LEN * mult
    # Sixteen rows of max_model_len is the stock size at this context length.
    if mult == 16:
        monkeypatch.delenv(ENV)
        assert ix.get_max_prefill_buffer_size(_config()) == MAX_MODEL_LEN * mult


@pytest.mark.parametrize("raw", ["0", "-3", "1.5", "two"])
def test_bad_values_refuse_to_start(monkeypatch, raw):
    monkeypatch.setenv(ENV, raw)
    with pytest.raises(ValueError):
        ix.get_max_prefill_buffer_size(_config())


def _plan(seq_lens, query_lens, workspace, logits_mb=256, fused=False, offset=0):
    return plan(
        torch.tensor(seq_lens, dtype=torch.int32),
        torch.tensor(query_lens, dtype=torch.int32),
        workspace,
        logits_mb * 1024 * 1024,
        request_offset=offset,
        fused_mqa_topk_eligible=fused,
    )


def _check_plan(chunks, seq_lens, query_lens, workspace, logits_bytes, fused, offset=0):
    """The invariants a plan must hold for any key limit."""
    groups: list[tuple[slice, list[slice]]] = []
    for req_slice, query_slice in chunks:
        if groups and groups[-1][0] == req_slice:
            groups[-1][1].append(query_slice)
        else:
            groups.append((req_slice, [query_slice]))
    # Every request exactly once, in order, with nothing skipped.
    position = offset
    for req_slice, query_slices in groups:
        assert req_slice.start == position and req_slice.stop > req_slice.start
        position = req_slice.stop
        lo, hi = req_slice.start - offset, req_slice.stop - offset
        keys = sum(seq_lens[lo:hi])
        rows = sum(query_lens[lo:hi])
        # Only a request alone in its chunk may exceed the key limit, and the
        # tests keep single requests within it.
        assert keys <= workspace
        # The query slices tile the chunk's rows.
        covered = 0
        for query_slice in query_slices:
            assert query_slice.start == covered and query_slice.stop > covered
            covered = query_slice.stop
        assert covered == rows or rows == 0
        if not fused and keys > 0:
            for query_slice in query_slices:
                sub_rows = query_slice.stop - query_slice.start
                assert sub_rows == 1 or sub_rows * keys * 4 <= logits_bytes
    assert position == offset + len(seq_lens)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("mult", [1, 2, 5, 16])
def test_planner_invariants_random_steps(fused, mult):
    rng = random.Random(20261220 + mult + (100 if fused else 0))
    workspace = MAX_MODEL_LEN * mult
    for _ in range(400):
        n = rng.randint(1, 8)
        seq_lens = [
            rng.choice([0, 1, 96, 1024, 40_000, 290_000, MAX_MODEL_LEN, rng.randint(1, MAX_MODEL_LEN)])
            for _ in range(n)
        ]
        query_lens = [rng.choice([1, 64, 512, 1024, rng.randint(1, 1024)]) for _ in range(n)]
        logits_mb = rng.choice([64, 256, 512])
        offset = rng.choice([0, 3])
        chunks = _plan(seq_lens, query_lens, workspace, logits_mb, fused, offset)
        _check_plan(
            chunks, seq_lens, query_lens, workspace, logits_mb * 1024 * 1024, fused, offset
        )


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("mult", [1, 2, 5])
def test_same_plan_as_stock_when_keys_fit(fused, mult):
    """A step whose keys fit the smaller limit is planned exactly as with 0.35.0's."""
    rng = random.Random(77 + mult + (100 if fused else 0))
    small = MAX_MODEL_LEN * mult
    stock = MAX_MODEL_LEN * 8 * STOCK_FACTOR
    compared = 0
    for _ in range(600):
        n = rng.randint(1, 8)
        seq_lens = [rng.randint(0, MAX_MODEL_LEN) for _ in range(n)]
        if sum(seq_lens) > small:
            continue
        query_lens = [rng.choice([1, 512, 1024]) for _ in range(n)]
        logits_mb = rng.choice([256, 512])
        assert _plan(seq_lens, query_lens, small, logits_mb, fused) == _plan(
            seq_lens, query_lens, stock, logits_mb, fused
        )
        compared += 1
    assert compared > 50


def test_over_limit_step_splits_by_request():
    """Keys over the limit cost more chunks, never a chunk over the limit."""
    workspace = MAX_MODEL_LEN * 2
    seq_lens = [290_000, 290_000, 290_000]
    query_lens = [1, 1, 1]
    chunks = _plan(seq_lens, query_lens, workspace, fused=True)
    assert [c[0] for c in chunks] == [slice(0, 2), slice(2, 3)]
    stock = _plan(seq_lens, query_lens, MAX_MODEL_LEN * 16, fused=True)
    assert [c[0] for c in stock] == [slice(0, 3)]


def test_one_maximum_length_request_fits_multiplier_one():
    chunks = _plan([MAX_MODEL_LEN], [1024], MAX_MODEL_LEN)
    _check_plan(chunks, [MAX_MODEL_LEN], [1024], MAX_MODEL_LEN, 256 * 1024 * 1024, False)
    assert {c[0] for c in chunks} == {slice(0, 1)}
