# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU tests for dsv41_shared_topk.py and patch_shared_topk.py (`-sw4` item S3).

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_shared_topk.py

The Triton conversion kernel cannot run on the CPU, so the module's
`compute_global_topk_indices_and_lens` is replaced by a torch reference of the same
function; what is tested here is the cache: which calls compute, which reuse, and that a
reuse returns exactly what a fresh computation would. The kernel itself is unchanged, and
the live check is VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY=1 on a GPU boot.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

pytest.importorskip("vllm.models.deepseek_v41.common.ops")

TOPK, BLOCK = 16, 8


def reference(topk_indices, token_to_req, block_table, block_size, is_valid_token):
    """`compute_global_topk_indices_and_lens` in torch (cache_utils.py)."""
    valid = topk_indices >= 0
    local = topk_indices.clamp(min=0).to(torch.int64)
    blocks = block_table[token_to_req.to(torch.int64)].gather(1, local // block_size)
    slots = torch.where(valid, blocks.to(torch.int64) * block_size + local % block_size,
                        torch.full_like(local, -1)).to(topk_indices.dtype)
    lens = torch.where(is_valid_token.bool(), valid.sum(1), torch.zeros(1, dtype=torch.int64))
    return slots, lens.to(torch.int32)


def load(monkeypatch, enable="1", verify="0"):
    monkeypatch.setenv("VLLM_DSV41_SHARE_GLOBAL_TOPK", enable)
    monkeypatch.setenv("VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY", verify)
    monkeypatch.setenv("VLLM_DSV41_SHARE_GLOBAL_TOPK_VERIFY_LOG_S", "0")
    sys.modules.pop("dsv41_shared_topk", None)
    mod = importlib.import_module("dsv41_shared_topk")
    calls = []

    def counted(*args):
        calls.append(args)
        return reference(*args)

    monkeypatch.setattr(mod, "compute_global_topk_indices_and_lens", counted)
    return mod, calls


class World:
    """One step: a shared top-k buffer, SWA metadata, and compressed metadata per KV source."""

    def __init__(self, tokens=24, reqs=4, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.tokens = tokens
        self.buffer = torch.randint(-1, 64, (tokens + 8, TOPK), generator=g, dtype=torch.int32)
        self.swa = SimpleNamespace(
            token_to_req_indices=torch.randint(0, reqs, (tokens,), generator=g, dtype=torch.int32),
            is_valid_token=torch.rand(tokens, generator=g) > 0.2,
        )
        self.compressed = {
            src: SimpleNamespace(block_table=torch.randint(0, 500, (reqs, 16), generator=g, dtype=torch.int32),
                                 block_size=BLOCK * 2)
            for src in (2, 20)
        }
        self.attn_metadata = {"step": object()}
        self.ctx = SimpleNamespace()

    def layer(self, index_source, ratio=2):
        return SimpleNamespace(topk_indices_buffer=self.buffer, compress_ratio=ratio,
                               index_source_layer_id=index_source)

    def run_indexer(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.buffer.copy_(torch.randint(-1, 64, self.buffer.shape, generator=g, dtype=torch.int32))


def call(mod, world, layer, kv_source, start, count):
    # Every layer has its own sliding-window metadata: other buffers, the same contents.
    swa = SimpleNamespace(token_to_req_indices=world.swa.token_to_req_indices.clone(),
                          is_valid_token=world.swa.is_valid_token.clone())
    return mod.global_topk(layer, world.attn_metadata, swa, world.compressed[kv_source], start, count)


def fresh(world, layer, kv_source, start, count):
    rows = slice(start, start + count)
    c = world.compressed[kv_source]
    return reference(world.buffer[rows], world.swa.token_to_req_indices[rows], c.block_table,
                     c.block_size // layer.compress_ratio, world.swa.is_valid_token[rows])


def same(a, b):
    return torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_group_shares_one_table_and_every_reuse_equals_a_fresh_table(monkeypatch):
    mod, calls = load(monkeypatch)
    world = World()
    monkeypatch.setattr(mod, "get_forward_context", lambda: world.ctx)
    plan = [  # (index source, KV source, ratio): the 38 compressed layers of the target
        *[(2, 2, 2)] * 6, *[(8, 2, 2)] * 6, *[(14, 2, 2)] * 6,
        *[(20, 20, 1)] * 4, *[(24, 20, 1)] * 4, *[(28, 20, 1)] * 4, *[(32, 20, 1)] * 4, *[(36, 20, 1)] * 4,
    ]
    previous = None
    for index_source, kv_source, ratio in plan:
        if index_source != previous:
            world.run_indexer(index_source)       # the source layer's indexer rewrites the buffer
            previous = index_source
        layer = world.layer(index_source, ratio)
        for start, count in ((0, 6), (6, 18)):    # a decode and a prefill segment
            got = call(mod, world, layer, kv_source, start, count)
            assert same(got, fresh(world, layer, kv_source, start, count)), (index_source, start)
    assert len(calls) == 8 * 2 and mod.stats == {"computed": 16, "reused": 60}


def test_key_separates_what_the_kernel_reads(monkeypatch):
    mod, calls = load(monkeypatch)
    world = World()
    monkeypatch.setattr(mod, "get_forward_context", lambda: world.ctx)
    base = call(mod, world, world.layer(2), 2, 0, 6)
    assert call(mod, world, world.layer(2), 2, 0, 6) is base and len(calls) == 1
    for layer, kv_source, start, count in (
        (world.layer(8), 2, 0, 6),          # another index source
        (world.layer(2), 20, 0, 6),         # another compressed cache (block table)
        (world.layer(2, ratio=1), 2, 0, 6), # another compress ratio
        (world.layer(2), 2, 0, 5),          # another row count
        (world.layer(2), 2, 1, 6),          # another first row
    ):
        before = len(calls)
        got = call(mod, world, layer, kv_source, start, count)
        assert len(calls) == before + 1 and got is not base
        assert same(got, fresh(world, layer, kv_source, start, count))
    other = SimpleNamespace(topk_indices_buffer=world.buffer.clone(), compress_ratio=2, index_source_layer_id=2)
    before = len(calls)
    call(mod, world, other, 2, 0, 6)        # another buffer (the draft model's)
    assert len(calls) == before + 1


def test_scope_is_one_forward_context_and_one_metadata_dict(monkeypatch):
    mod, calls = load(monkeypatch)
    world = World()
    monkeypatch.setattr(mod, "get_forward_context", lambda: world.ctx)
    layer = world.layer(2)
    first = call(mod, world, layer, 2, 0, 6)
    world.ctx = SimpleNamespace()                       # the next forward (or a decoder replay)
    world.run_indexer(99)
    second = call(mod, world, layer, 2, 0, 6)
    assert len(calls) == 2 and second is not first and same(second, fresh(world, layer, 2, 0, 6))
    world.attn_metadata = {"step": object()}            # same context object, new metadata
    world.run_indexer(100)
    third = call(mod, world, layer, 2, 0, 6)
    assert len(calls) == 3 and same(third, fresh(world, layer, 2, 0, 6))


def test_verify_counts_and_detects_a_changed_table(monkeypatch):
    mod, calls = load(monkeypatch, verify="1")
    world = World()
    monkeypatch.setattr(mod, "get_forward_context", lambda: world.ctx)
    device = world.buffer.device
    mod.prepare(device)
    layer = world.layer(2)
    first = call(mod, world, layer, 2, 0, 6)
    for _ in range(5):
        assert call(mod, world, layer, 2, 0, 6) is first
    assert len(calls) == 6                               # every reuse recomputes
    assert mod._counters[device].tolist() == [5, 0]
    first[0][2, 3] += 1                                  # a consumer wrote into the shared table
    first[1][4] += 1
    call(mod, world, layer, 2, 0, 6)
    assert mod._counters[device].tolist() == [6, 2]


def test_verify_detects_a_group_whose_validity_differs(monkeypatch):
    """The one thing sharing assumes (module docstring): if a layer's own validity mask
    ever differed from the first layer's, the verification mode counts it."""
    mod, calls = load(monkeypatch, verify="1")
    world = World()
    monkeypatch.setattr(mod, "get_forward_context", lambda: world.ctx)
    device = world.buffer.device
    mod.prepare(device)
    layer = world.layer(2)
    call(mod, world, layer, 2, 0, 6)
    call(mod, world, layer, 2, 0, 6)
    assert mod._counters[device].tolist() == [1, 0]
    odd = SimpleNamespace(token_to_req_indices=world.swa.token_to_req_indices.clone(),
                          is_valid_token=~world.swa.is_valid_token)
    mod.global_topk(layer, world.attn_metadata, odd, world.compressed[2], 0, 6)
    compared, differing = mod._counters[device].tolist()
    assert compared == 2 and differing > 0


def test_only_one_index_source_is_held_at_a_time(monkeypatch):
    """The next index source's first table drops the earlier tables; asking for an earlier
    one again is a recomputation with the same values, never a stale table."""
    mod, calls = load(monkeypatch)
    world = World()
    monkeypatch.setattr(mod, "get_forward_context", lambda: world.ctx)
    first, later = world.layer(2), world.layer(20)
    a = call(mod, world, first, 2, 0, 6)
    b = call(mod, world, first, 2, 6, 18)
    assert len(calls) == 2 and len(mod._cache(world.attn_metadata)) == 2
    assert call(mod, world, first, 2, 0, 6) is a and len(calls) == 2
    c = call(mod, world, later, 20, 0, 6)
    held = mod._cache(world.attn_metadata)
    assert len(calls) == 3 and len(held) == 1 and next(iter(held))[0] == 20
    assert call(mod, world, later, 20, 0, 6) is c and len(calls) == 3
    again = call(mod, world, first, 2, 0, 6)
    assert len(calls) == 4 and again is not a and same(again, a) and same(again, fresh(world, first, 2, 0, 6))
    assert same(b, fresh(world, first, 2, 6, 18))


def test_patch_apply_check_revert(tmp_path, monkeypatch):
    import overlay_patch
    import patch_shared_topk as pst

    installed = Path(next(iter(importlib.util.find_spec("vllm").submodule_search_locations)))
    root = tmp_path / "vllm"
    for patch in pst.PATCHES:
        src = installed / patch.target
        backup = src.with_name(src.name + patch.backup_suffix)
        dst = root / patch.target
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup if backup.is_file() else src, dst)
        assert hashlib.sha256(dst.read_bytes()).hexdigest() == patch.pristine_sha256
    assert pst.main(pst.OVERLAY, ["--check", "--vllm-root", str(root)]) == 1
    assert pst.main(pst.OVERLAY, ["--apply", "--vllm-root", str(root)]) == 0
    assert pst.main(pst.OVERLAY, ["--check", "--vllm-root", str(root)]) == 0
    assert pst.main(pst.OVERLAY, ["--apply", "--vllm-root", str(root)]) == 0
    patched = (root / pst.PATCHES[0].target).read_text()
    assert patched.count(pst.MARKER) == 1
    # With the switch unset the shipped call is the one that runs, and the module is not imported.
    assert 'if _DSV41_SHARE_TOPK:\n    from . import dsv41_shared_topk' in patched
    assert patched.count("compute_global_topk_indices_and_lens(") == 1
    assert pst.main(pst.OVERLAY, ["--revert", "--vllm-root", str(root)]) == 0
    for patch in pst.PATCHES:
        assert overlay_patch.sha256((root / patch.target).read_bytes()) == patch.pristine_sha256
    assert not (root / pst.AMPERE / "dsv41_shared_topk.py").exists()
