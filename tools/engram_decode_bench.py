#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU microbenchmark of the decode-path Engram host staging (`-sw4` item E1).

Times, on a real Engram shard with warm rows, what one decode step does per rank after
its stream sync, for a step of `tokens` tokens (12 hash heads, two tables):

  shipped-plan   prepare_unique_plan x2 (torch CPU ops)             [E1c replaces this]
  serial         plan + RAM scale gather + serial probe, per table  [the -sw3 fast path]
  pooled         plan + RAM scale gather + pooled probe, per table  [E1a alone]
  one-call       eio_stage_tables for both tables                   [E1a + E1b + E1c]

No GPU, read-only, no page-cache eviction. Run inside the serving image:

  python3 engram_decode_bench.py --shard /mnt/ple/dsv41-engram/model-00047-of-00048.safetensors \
      --lib ./libengram_fastio.so --threads 32 --out bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serve"))

import dsv41_engram_fastio as fio  # noqa: E402
from vllm.models.deepseek_v41.common import disk_engram as de  # noqa: E402

HEADS, LAYERS = 12, 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--tokens", default="1,6,12,24,48")
    ap.add_argument("--par-min", default="64")
    ap.add_argument("--out")
    args = ap.parse_args()

    lib = fio.load_library(args.lib)
    header, data_base = de.read_safetensors_header(args.shard)
    w_key = next(k for k in header if k.endswith("engram.embed.weight"))
    s_key = next(k for k in header if k.endswith("engram.embed.scale"))
    rows, dim = header[w_key]["shape"]
    scale_dim = header[s_key]["shape"][1]
    w_off = data_base + header[w_key]["data_offsets"][0]
    s_off = data_base + header[s_key]["data_offsets"][0]
    # A 2M-row slice of the table as the "owned" range keeps the RAM scale plane small.
    own = (rows // 4, rows // 4 + 2_000_000)
    tables = []
    for _ in range(LAYERS):
        t = de.DiskOffloadEngramTable(
            num_embeddings=rows, dim=dim, block_size=32, packed_fp4=False, head_start=0,
            part_n_hash_cols=HEADS, n_hash_cols=2 * HEADS, vocab_start_idx=own[0], vocab_end_idx=own[1],
        )
        w = torch.empty((0, dim), dtype=torch.float8_e4m3fn)
        w._disk_engram_source = de.DiskEngramSource(args.shard, w_off, (rows, dim), torch.float8_e4m3fn)
        s = torch.empty((0, scale_dim), dtype=torch.uint8)
        s._disk_engram_source = de.DiskEngramSource(args.shard, s_off, (rows, scale_dim), torch.uint8)
        t.bind_from_tensor("weight", w)
        t.bind_from_tensor("scale", s)
        tables.append(t)
    reader = fio.RowReader(lib, args.threads)
    max_tokens = 64
    layers = [fio._Layer(t, fio.MODES["buffered"], True, max_tokens * HEADS) for t in tables]
    rng = np.random.default_rng(1)
    # A fixed pool of ids, read once so that every timed row is in the page cache.
    pool = rng.integers(own[0], own[1], 200_000).astype(np.int64)
    warm = np.unique(pool)
    buf = np.empty((warm.size, dim), dtype=np.uint8)
    t0 = time.perf_counter()
    reader.read(layers[0].w_fd, -1, 0, w_off + warm * dim, dim, buf, probe_max=0)
    print(f"warmed {warm.size} rows in {time.perf_counter() - t0:.2f} s", flush=True)

    host_ids = torch.empty((max_tokens, LAYERS, HEADS), dtype=torch.int32)
    host_w = [np.empty((max_tokens * HEADS, dim), dtype=np.uint8) for _ in range(LAYERS)]
    host_s = [np.empty((max_tokens * HEADS, scale_dim), dtype=np.uint8) for _ in range(LAYERS)]
    host_map = [np.empty(max_tokens * HEADS, dtype=np.int32) for _ in range(LAYERS)]
    uniq = [np.empty(max_tokens * HEADS, dtype=np.int64) for _ in range(LAYERS)]
    tabs = (fio._EioTable * LAYERS)()
    for idx, layer in enumerate(layers):
        tab = tabs[idx]
        tab.ids = host_ids.data_ptr() + idx * HEADS * 4
        tab.ids_row_stride = LAYERS * HEADS * 4
        tab.scale, tab.scale_bytes = layer.scale.ctypes.data, layer.s_bytes
        tab.row0, tab.row_end = layer.row0, own[1]
        tab.w_base, tab.w_bytes = layer.w_base, layer.w_bytes
        tab.dst_w, tab.dst_w_stride = host_w[idx].ctypes.data, host_w[idx].strides[0]
        tab.dst_s, tab.dst_s_stride = host_s[idx].ctypes.data, host_s[idx].strides[0]
        tab.row_map, tab.unique = host_map[idx].ctypes.data, uniq[idx].ctypes.data
        tab.fd, tab.dfd = layer.w_fd, -1

    def fill_ids(tokens: int) -> None:
        host_ids[:tokens] = torch.from_numpy(
            rng.choice(pool, (tokens, LAYERS, HEADS)).astype(np.int32))

    def per_table(tokens: int, par_min: int) -> None:
        for idx, layer in enumerate(layers):
            ids, row_map = layer.table.prepare_unique_plan(host_ids[:tokens, idx, :])
            n = int(ids.size)
            np.take(layer.scale, ids - layer.row0, axis=0, out=host_s[idx][:n])
            reader.read(layer.w_fd, -1, 0, layer.w_base + ids * layer.w_bytes, layer.w_bytes,
                        host_w[idx], par_min=par_min)
            host_map[idx][: tokens * HEADS] = row_map.numpy()

    def plan_only(tokens: int) -> None:
        for idx, layer in enumerate(layers):
            layer.table.prepare_unique_plan(host_ids[:tokens, idx, :])

    def one_call(tokens: int, par_min: int) -> None:
        err = lib.eio_stage_tables(reader.pool, tabs, LAYERS, tokens, HEADS, HEADS, 0, 8, par_min)
        assert err == 0

    result = {"shard": args.shard, "threads": reader.threads, "steps": args.steps, "rows": []}
    par_mins = [int(x) for x in args.par_min.split(",")]
    for tokens in [int(x) for x in args.tokens.split(",")]:
        arms = {"shipped-plan": lambda t=tokens: plan_only(t),
                "serial": lambda t=tokens: per_table(t, 0)}
        for pm in par_mins:
            arms[f"pooled(par_min={pm})"] = lambda t=tokens, pm=pm: per_table(t, pm)
            arms[f"one-call(par_min={pm})"] = lambda t=tokens, pm=pm: one_call(t, pm)
        arms["one-call(serial)"] = lambda t=tokens: one_call(t, 0)
        times: dict[str, list[float]] = {name: [] for name in arms}
        for step in range(args.steps):
            fill_ids(tokens)
            time.sleep(0.004)          # as in serving: the pool is idle between two steps
            for name, fn in arms.items():
                t0 = time.perf_counter()
                fn()
                times[name].append((time.perf_counter() - t0) * 1e3)
        row = {"tokens": tokens, "slots_per_table": tokens * HEADS}
        for name, vals in times.items():
            vals = vals[20:]
            row[name] = {"median_ms": round(statistics.median(vals), 4),
                         "mean_ms": round(statistics.fmean(vals), 4),
                         "p95_ms": round(sorted(vals)[int(len(vals) * 0.95)], 4)}
        result["rows"].append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    for layer in layers:
        layer.close()
    reader.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
