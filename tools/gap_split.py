#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
r"""Split the GPU-idle gap between two decode steps by what the worker's CPU thread is doing (stdlib only).

    python3 gap_split.py c1b_rank0.pt.trace.json.gz --steps 'execute_context_0\(0\)_generation_1\(6\)' --out c1.json

Input is the same torch-profiler (Kineto) Chrome trace that profile_breakdown.py reads. For every
selected decode step the tool takes the window from the last GPU event before the Engram stager's
stream sync returns (the end of the attention-metadata graph) to the first kernel of the
target-graph replay, and cuts it at the CUDA runtime calls of the worker's main thread. The only
GPU work inside that window is the stager's own uploads and row-decode kernels (microseconds).

  cpu late        the worker had not reached the Engram stager's stream sync when the GPU went
                  idle (engine core, IPC and prepare_inputs are on the critical path only here)
  sync return     GPU idle until `cudaStreamSynchronize` returns to Python
  engram table i  host staging of one Engram table: `plan` (unique-row plan, torch CPU ops),
                  `read` (scale and weight rows into the pinned buffers: numpy and the native
                  reader, no torch event), `upload` (three host-to-device copies and the decode
                  kernel launch)
  before launch   Python between the last table and `cudaGraphLaunch`
  graph launch    CPU time inside `cudaGraphLaunch` of the target graph
  after launch    launch return to the first kernel

It also reports how long the worker sat in the sync before the GPU went idle (slack: time the
engine core, the IPC and prepare_inputs could grow before they would delay a step).
All figures are on the profiled clock; the profiler inflates `cudaGraphLaunch` most.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_breakdown as pb  # noqa: E402

SEGMENTS = ["cpu late", "sync return", "engram plan", "engram read", "engram upload", "before launch",
            "graph launch", "after launch"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--steps", default="", help="regex on the step annotation; default: all steps")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    trace = pb.load(a.trace)
    ev = trace["traceEvents"]
    _phase, launch_ts = pb.launch_phases(trace)
    runtime = {e["args"]["correlation"]: e for e in ev
               if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    gpu = sorted((e["ts"], e["ts"] + e["dur"], e["args"].get("correlation")) for e in ev
                 if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
    first_kernel = {}
    for g in gpu:
        if g[2] in launch_ts and g[2] not in first_kernel:
            first_kernel[g[2]] = g[0]
    targets = sorted((ts, c) for c, ts in launch_ts.items() if c in first_kernel)
    main_tid = runtime[targets[0][1]]["tid"]
    cpu = sorted(((e["ts"], e["ts"] + e.get("dur", 0), e.get("cat"), e["name"]) for e in ev
                  if e.get("ph") == "X" and e.get("tid") == main_tid
                  and e.get("cat") in ("cuda_runtime", "cuda_driver", "cpu_op", "user_annotation")),
                 key=lambda r: r[0])
    cpu_ts = [r[0] for r in cpu]
    annots = sorted((r[0], r[1], r[3]) for r in cpu if r[2] == "user_annotation")
    gpu_ends = sorted(g[1] for g in gpu)
    want = re.compile(a.steps) if a.steps else None

    rows, skipped = [], defaultdict(int)
    for k in range(1, len(targets)):
        l_ts, c = targets[k]
        l_end = l_ts + runtime[c]["dur"]
        g1 = first_kernel[c]
        ann = next((x for x in annots if x[0] <= l_ts <= x[1]), None)
        name = ann[2] if ann else None
        if want and not (name and want.search(name)):
            skipped["other step"] += 1
            continue
        lo = bisect.bisect_left(cpu_ts, targets[k - 1][0])
        hi = bisect.bisect_right(cpu_ts, l_ts)
        win = cpu[lo:hi]
        syncs = [r for r in win if r[3] == "cudaStreamSynchronize"]
        if not syncs:
            skipped["no sync"] += 1
            continue
        s0, s1 = syncs[-1][0], syncs[-1][1]
        # the GPU went idle at the last event that ended before the sync returned
        g0 = gpu_ends[bisect.bisect_right(gpu_ends, s1) - 1]
        after = [r for r in win if r[0] >= s1]
        memcpy = [r for r in after if r[3] == "cudaMemcpyAsync"]
        launches = [r for r in after if r[3] in ("cuLaunchKernelEx", "cudaLaunchKernel")]
        puts = [r for r in after if r[3] == "aten::index_put_"]
        if not launches or not memcpy:
            skipped["no engram upload"] += 1
            continue
        seg = dict.fromkeys(SEGMENTS, 0.0)
        tables, t = [], s1
        for ln in launches:                       # one decode-kernel launch closes one table
            mc = [r for r in memcpy if t <= r[0] < ln[0]]
            pu = [r for r in puts if t <= r[0] < ln[0]]
            if not mc:
                continue
            plan_end = pu[-1][1] if pu else t
            tables.append({"plan": plan_end - t, "read": mc[0][0] - plan_end, "upload": ln[1] - mc[0][0]})
            t = ln[1]
        for tb in tables:
            seg["engram plan"] += tb["plan"]; seg["engram read"] += tb["read"]; seg["engram upload"] += tb["upload"]
        seg["cpu late"] = max(s0 - g0, 0.0)
        seg["sync return"] = max(s1 - max(g0, s0), 0.0)
        seg["before launch"] = l_ts - t
        seg["graph launch"] = l_end - l_ts
        seg["after launch"] = g1 - l_end
        rows.append({"gap": g1 - g0, **seg,
                     "tables": len(tables),
                     "sync wait before gpu idle": max(g0 - s0, 0.0),
                     "sync duration": s1 - s0,
                     "step start to sync": (s0 - ann[0]) if ann else None,
                     "step": name})
    if not rows:
        raise SystemExit(f"no step matched; skipped {dict(skipped)}")

    def med(key):
        v = [r[key] for r in rows if r[key] is not None]
        return round(statistics.median(v) / 1000, 3), round(statistics.fmean(v) / 1000, 3)

    out = {"trace": Path(a.trace).name, "steps": len(rows), "skipped": dict(skipped), "main_tid": main_tid,
           "tables_per_step": statistics.median(r["tables"] for r in rows),
           "steps_cpu_late": sum(1 for r in rows if r["cpu late"] > 0),
           "ms": {}}
    for key in ["gap"] + SEGMENTS + ["sync wait before gpu idle", "sync duration", "step start to sync"]:
        m, mean = med(key)
        out["ms"][key] = {"median": m, "mean": mean}
    out["ms"]["segments mean sum"] = round(sum(out["ms"][s]["mean"] for s in SEGMENTS), 3)
    print(f"{out['trace']}: {len(rows)} steps, {out['tables_per_step']} Engram tables per step, "
          f"cpu late in {out['steps_cpu_late']} steps; skipped {dict(skipped)}")
    for key, v in out["ms"].items():
        print(f"  {key:28s} " + (f"median {v['median']:7.3f}  mean {v['mean']:7.3f} ms" if isinstance(v, dict) else f"{v} ms"))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
