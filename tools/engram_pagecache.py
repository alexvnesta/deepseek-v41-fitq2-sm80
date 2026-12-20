"""Report or drop the Linux page cache held by the disk-offloaded Engram shards.

Runs on the serving host (stdlib only; needs `fincore` from util-linux for the report):

    python3 engram_pagecache.py --report [--out file.json]
    python3 engram_pagecache.py --evict  [--out file.json]

Cold-prefill speed on real text depends on whether the Engram rows of the prompt are already in
the page cache (BALANCE_RESULTS.md, Mystery A). `--evict` asks the kernel to drop the clean cached
pages of both shards (`posix_fadvise(DONTNEED)`, no root needed), so the next prefill reads every
row from NVMe: the same prompt can then be measured genuinely cold before and after a change.
It only costs speed (rows are read again on demand); it cannot change any result.
"""
import argparse
import json
import os
import subprocess
import sys
import time

SHARDS = [
    "/mnt/ple/dsv41-engram/model-00047-of-00048.safetensors",
    "/mnt/ple/dsv41-engram/model-00048-of-00048.safetensors",
]


def cached_bytes(path):
    out = subprocess.run(["fincore", "--bytes", "--noheadings", "-o", "RES", path],
                         capture_output=True, text=True)
    try:
        return int(out.stdout.split()[0])
    except (IndexError, ValueError):
        return None


def report():
    rows = []
    for p in SHARDS:
        rows.append({"path": p, "size": os.path.getsize(p), "cached_bytes": cached_bytes(p)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--evict", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not (a.report or a.evict):
        ap.error("pass --report or --evict")
    res = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "before": report()}
    if a.evict:
        for p in SHARDS:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        res["after_evict"] = report()
    gib = lambda rows: round(sum((r["cached_bytes"] or 0) for r in rows) / 2**30, 2)
    res["cached_gib_before"] = gib(res["before"])
    if a.evict:
        res["cached_gib_after_evict"] = gib(res["after_evict"])
    print(json.dumps({k: v for k, v in res.items() if k.startswith("cached") or k == "time_utc"}))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
