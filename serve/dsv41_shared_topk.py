# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""One global top-k index table per index-source group (DeepSeek-V4.1 on SM80, `-sw4` item S3).

`DeepseekV41AmpereAttention.forward_mqa` converts the indexer's local top-k indices to
global compressed-cache slots with one Triton launch per compressed layer and segment
(`compute_global_topk_indices_and_lens`). The inputs of that launch are

  - the shared `topk_indices_buffer`, written only by the indexer of an index-source layer,
  - the step's `token_to_req_indices` and `is_valid_token`,
  - the block table of the layer's compressed-KV source and `block_size // compress_ratio`,

so every layer between two index sources that reads the same compressed cache computes
the same table (layers 3 to 7 repeat layer 2's, and so on: 38 launches per decode step
for 8 distinct tables). With `VLLM_DSV41_SHARE_GLOBAL_TOPK=1` the first layer of such a
group computes the table and the others reuse the two tensors.

Scope of the cache: the `ForwardContext` object of the running forward and, inside it, the
attention-metadata dict it was built for. A decoder-replay forward runs under its own
`ForwardContext` (`dataclasses.replace`), so it never sees the main forward's tables, and
nothing outlives a forward. Within a forward the cache holds the tables of one index
source at a time: the first table of the next index source drops the earlier ones. Inside a CUDA-graph capture the reuse is recorded as "the later
layers read the first layer's output", which is what the replay then does.

The key: the index-source layer id (which contents the shared buffer holds), the buffer and
the block table by `data_ptr` and stride, the divided block size, and the row range.
`token_to_req_indices` and `is_valid_token` are NOT part of the key by address: every
layer has its own sliding-window cache group, whose metadata builder fills its own two
buffers (v1/attention/backends/mla/sparse_swa.py), so their addresses differ on every
layer (a key with them never hits: the first `-sw4` verification boot traced 3,095
computations and no reuse). Their contents are the same in every group of a step: the
token-to-request map is a function of the step's `query_start_loc`, and a token is valid
(`slot_mapping >= 0`) in every group exactly when it is a real token of the step and not
padding. Sharing is therefore exact as long as that holds, and it is what the
verification mode below checks on every reuse.

`VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY=1` (diagnostic boots only) recomputes the table on
every reuse and adds the number of differing elements to a device counter. The compare is
a few device operations without a host sync, so it is also recorded into CUDA graphs and
runs on every replay. Eager forwards (any prefill step) read the counters at most every
`VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY_LOG_S` seconds (default 10) and log
`shared global top-k verify: ... mismatches=<n>`; the first non-zero count is logged as an
error.
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_DSV41_SHARE_GLOBAL_TOPK", "0").strip() == "1"
VERIFY = os.environ.get("VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY", "0").strip() not in ("", "0")
VERIFY_LOG_S = float(os.environ.get("VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY_LOG_S", "10") or 10)
_CTX_ATTR = "_dsv41_shared_topk"

# Host-side counts of traced calls (a CUDA-graph replay runs no Python, so these count
# eager forwards and captures only).
stats = {"computed": 0, "reused": 0}

# Device counters of the verification: [compared tables, differing elements], int64, one
# tensor per device, allocated outside any graph capture (`prepare`).
_counters: dict[torch.device, torch.Tensor] = {}
_last_report = 0.0
_reported_bad = False
_announced = False


def prepare(device: torch.device) -> None:
    """Called from the memory-profiling forward (eager, before any capture)."""
    global _announced
    if not _announced:
        _announced = True
        logger.info(
            "DeepSeek-V4.1 SM80: one global top-k table per index-source group "
            "(VLLM_DSV41_SHARE_GLOBAL_TOPK=1%s)", ", verification on" if VERIFY else "",
        )
    if VERIFY and device not in _counters:
        _counters[device] = torch.zeros(2, dtype=torch.int64, device=device)


def _capturing(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _cache(attn_metadata: Any) -> dict:
    ctx = get_forward_context()
    state = ctx.__dict__.get(_CTX_ATTR)
    if state is None or state[0] is not attn_metadata:
        state = (attn_metadata, {})
        ctx.__dict__[_CTX_ATTR] = state
    return state[1]


def global_topk(attn: Any, attn_metadata: Any, swa_metadata: Any, compressed_metadata: Any,
                start: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`compute_global_topk_indices_and_lens` for rows `start : start + count` of the
    step, computed once per key (module docstring) within the running forward."""
    rows = slice(start, start + count)
    buffer = attn.topk_indices_buffer
    token_to_req = swa_metadata.token_to_req_indices
    is_valid = swa_metadata.is_valid_token
    block_table = compressed_metadata.block_table
    block_size = compressed_metadata.block_size // attn.compress_ratio
    # No address of token_to_req / is_valid: per-layer buffers of equal contents (docstring).
    key = (
        attn.index_source_layer_id, start, count, block_size,
        buffer.data_ptr(), buffer.stride(0), buffer.shape[-1],
        token_to_req.dtype, is_valid.dtype,
        block_table.data_ptr(), block_table.stride(0), block_table.dtype,
    )
    cache = _cache(attn_metadata)
    hit = cache.get(key)
    if hit is not None and not VERIFY:
        stats["reused"] += 1
        return hit
    fresh = compute_global_topk_indices_and_lens(
        buffer[rows], token_to_req[rows], block_table, block_size, is_valid[rows]
    )
    if hit is None:
        stats["computed"] += 1
        # Layers run in order, so the tables of an earlier index source are never asked
        # for again: drop them, and only one group's tables are alive at a time. (Holding
        # every table of a step to the end of its forward grew torch's reservation in the
        # startup profile run, which the KV sizing subtracts from the GPU KV cache.)
        source = key[0]
        for stale in [k for k in cache if k[0] != source]:
            del cache[stale]
        cache[key] = fresh
        if VERIFY:
            _maybe_report(buffer.device)
        return fresh
    stats["reused"] += 1
    _compare(hit, fresh)
    return hit


def _compare(hit: tuple[torch.Tensor, torch.Tensor], fresh: tuple[torch.Tensor, torch.Tensor]) -> None:
    device = hit[0].device
    counters = _counters.get(device)
    if counters is None:
        if _capturing(device):
            return                      # no counter to record into; `prepare` never ran
        prepare(device)
        counters = _counters[device]
    bad = (hit[0] != fresh[0]).sum() + (hit[1] != fresh[1]).sum()
    counters[1] += bad
    counters[0] += 1


def _maybe_report(device: torch.device) -> None:
    """Read the device counters (a host sync): eager forwards only, rate limited."""
    global _last_report, _reported_bad
    counters = _counters.get(device)
    if counters is None or _capturing(device):
        return
    now = time.monotonic()
    if now - _last_report < VERIFY_LOG_S:
        return
    _last_report = now
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    with gpu_sync_allowed():
        compared, bad = counters.tolist()
    logger.info(
        "shared global top-k verify: compared tables=%d (graph replays included) "
        "traced computed/reused=%d/%d mismatches=%d",
        compared, stats["computed"], stats["reused"], bad,
    )
    if bad and not _reported_bad:
        _reported_bad = True
        logger.error(
            "shared global top-k verify: %d elements of a reused table differ from the "
            "recomputed one; unset VLLM_DSV41_SHARE_GLOBAL_TOPK", bad,
        )
