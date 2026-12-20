"""Engram row-read microbenchmark: shipped Python loop against the native reader.

CPU-only. Runs inside the serving image against a real Engram shard (read-only):

    python3 engram_io_bench.py --shard /mnt/ple/dsv41-engram/model-00047-of-00048.safetensors \
        --lib /src/libengram_fastio.so --fastio /src --out /out/io-bench.json

One "job" is what one TP rank reads for one Engram layer of a 1,024-token prefill chunk:
12,288 distinct rows of 256 bytes at random offsets of a 101 GB file. Each configuration
reads `--jobs` fresh random jobs (cold: almost none of the rows are in the page cache) and
then the same jobs again (hot for buffered reads; O_DIRECT never uses the page cache).
Run two copies at once (different --seed) to load the NVMe the way two ranks do.

The shipped arm calls the image's own `DiskOffloadEngramTable.advise_rows` and
`read_unique_rows`, which also read the 8-byte scale row of every row; the native arms
read weight rows only, because the fast path keeps the scale plane in RAM.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--fastio", required=True, help="directory holding dsv41_engram_fastio.py")
    ap.add_argument("--out", default="")
    ap.add_argument("--rows", type=int, default=12288)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--threads", default="8,16,32,64")
    ap.add_argument("--modes", default="buffered,direct,hybrid")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--half", type=int, default=0, help="0 or 1: which rank's rows")
    ap.add_argument("--skip-shipped", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, a.fastio)
    import dsv41_engram_fastio as fio
    from vllm.models.deepseek_v41.common import disk_engram as de

    header, base = de.read_safetensors_header(a.shard)
    w_key = next(k for k in header if k.endswith("engram.embed.weight"))
    s_key = next(k for k in header if k.endswith("engram.embed.scale"))
    rows, dim = header[w_key]["shape"]
    sdim = header[s_key]["shape"][1]
    w_off = base + header[w_key]["data_offsets"][0]
    s_off = base + header[s_key]["data_offsets"][0]
    own = (0, rows // 2) if a.half == 0 else (rows // 2, rows)
    rng = np.random.default_rng(a.seed)
    lib = fio.load_library(a.lib)
    fd = os.open(a.shard, os.O_RDONLY)
    dfd = os.open(a.shard, os.O_RDONLY | os.O_DIRECT)
    dst = np.empty((a.rows, dim), dtype=np.uint8)
    res = {"shard": a.shard, "rows_per_job": a.rows, "jobs": a.jobs, "seed": a.seed, "half": a.half,
           "arms": []}

    def fresh():
        return [np.unique(rng.integers(own[0], own[1], a.rows)) for _ in range(a.jobs)]

    def report(name, cold, hot, n_rows, extra=None):
        arm = {"arm": name, "cold_ms_per_job": round(1000 * float(np.median(cold)), 2),
               "hot_ms_per_job": round(1000 * float(np.median(hot)), 2),
               "cold_rows_per_s": int(n_rows / float(np.median(cold))),
               "hot_rows_per_s": int(n_rows / float(np.median(hot))),
               "cold_ms_all": [round(1000 * x, 1) for x in cold]}
        arm.update(extra or {})
        res["arms"].append(arm)
        print(json.dumps(arm), flush=True)

    if not a.skip_shipped:
        table = de.DiskOffloadEngramTable(
            num_embeddings=rows, dim=dim, block_size=32, packed_fp4=False, head_start=0,
            part_n_hash_cols=12, n_hash_cols=24, vocab_start_idx=own[0], vocab_end_idx=own[1])
        w = torch.empty((0, dim), dtype=torch.float8_e4m3fn)
        w._disk_engram_source = de.DiskEngramSource(a.shard, w_off, (rows, dim), torch.float8_e4m3fn)
        s = torch.empty((0, sdim), dtype=torch.uint8)
        s._disk_engram_source = de.DiskEngramSource(a.shard, s_off, (rows, sdim), torch.uint8)
        table.bind_from_tensor("weight", w)
        table.bind_from_tensor("scale", s)
        tw = torch.empty((a.rows, dim), dtype=torch.uint8)
        ts = torch.empty((a.rows, sdim), dtype=torch.uint8)
        jobs = fresh()
        cold, hot = [], []
        for phase in (cold, hot):
            for ids in jobs:
                t0 = time.perf_counter()
                table.advise_rows(ids)
                table.read_unique_rows(ids, tw, ts)
                phase.append(time.perf_counter() - t0)
        report("shipped: fadvise + preadv loop (weight and scale)", cold, hot, a.rows)

    for mode in a.modes.split(","):
        for threads in [int(x) for x in a.threads.split(",")]:
            reader = fio.RowReader(lib, threads)
            jobs = fresh()
            cold, hot = [], []
            for phase in (cold, hot):
                for ids in jobs:
                    offsets = w_off + ids * dim
                    t0 = time.perf_counter()
                    reader.read(fd, dfd, fio.MODES[mode], offsets, dim, dst, batch=a.batch, probe_max=0)
                    phase.append(time.perf_counter() - t0)
            report(f"native {mode}, {threads} threads", cold, hot, a.rows, {"mode": mode, "threads": threads})
            reader.close()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
