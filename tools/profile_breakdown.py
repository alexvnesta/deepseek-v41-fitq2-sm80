#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
r"""Turn a torch-profiler (Kineto) Chrome trace of the engine into a per-step time table (stdlib only).

    python3 profile_breakdown.py c1_rank0.pt.trace.json.gz --steps 'execute_context_0\(0\)_generation_1\(6\)' --out c1.json
    python3 profile_breakdown.py trace.json.gz --names 60          # kernel names by GPU time
    python3 profile_breakdown.py trace.json.gz --list-steps        # the worker steps in the trace
    python3 profile_breakdown.py trace.json.gz --window            # whole trace as one span

How the time is split
  vLLM annotates every worker iteration (`execute_context_<reqs>(<tokens>)_generation_...`).
  A decode step here runs from the first kernel of its target-graph replay to the first kernel
  of the next one, so it includes sampling, the drafter and the engine's own bookkeeping; the
  annotation open at the launch names it. --steps selects steps by that name, which is how
  foreign prefill chunks or a second decoder in the capture are left out. GPU events (kernels, memcpy, memset) are charged the wall time they
  run; when streams overlap the time is shared equally, so the rows add up to the GPU-busy
  time and "gpu idle" is the rest of the step. Each event is also given a phase from the CUDA
  call that launched it: the target graph (the replay that contains FITQ kernels), the drafter
  graph, the attention-metadata graph, or eager (launched one by one outside a graph).

Categories are name rules in CATEGORIES, first match wins; unmatched names go to "other" and
are listed in the detail, so a new kernel name is visible instead of silently miscounted.
The profiler slows the step (compare the step wall here with the unprofiled ms per draft step
that decode_profile.py records); `scaled_ms` rescales every row to --scale-to.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

# (category, regex on the kernel name). Order matters.
CATEGORIES: list[tuple[str, str]] = [
    ("FITQ cold MoE", r"fitq::"),
    ("hot MoE (Marlin MXFP4)", r"marlin_moe_wna16|vllm::moe::|_swiglu_limit_pad_aware"),
    ("dense linears (Marlin MXFP8)", r"marlin::Marlin"),
    ("all-reduce, PCIe Lamport (Ampere two-shot)", r"all_reduceTwoShot|all_gatherAllGather|mhcPostCollapse"),
    ("all-reduce, vLLM custom (cross_device_reduce)", r"cross_device_reduce"),
    ("all-reduce / all-gather, NCCL", r"ncclDevKernel"),
    ("mHC", r"mhc"),
    ("attention: sparse MLA + q-norm/RoPE/KV quant insert", r"sparse_mla|QNormRopeKVRope"),
    ("sparse indexer, top-k, compressor", r"mqa_logits|DecodeTopK|_dsv4_topk|topk_indices|swa_indices|IndexerQuery|"
                                          r"CompressedRecord|compress_norm|topKPerRow|token_request_mapping"),
    ("BF16 GEMM (cuBLAS/CUTLASS: wo_a, heads, router)", r"gemm|splitKreduce|gemv|cutlass::Kernel"),
    ("Engram (GPU part)", r"engram"),
    ("sampling", r"topp|topk_topp|sample|gumbel|multinomial|penalt|Markov|markov"),
    ("activation, RMSNorm", r"act_and_mul|rms_norm|silu|gelu"),
    ("memcpy / memset", r"^Memcpy|^Memset"),
    ("PyTorch elementwise, index, reduce", r"at::native|at::cuda"),
]


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return json.load(f)


def categorize(name):
    for cat, pat in CATEGORIES:
        if re.search(pat, name):
            return cat
    return "other"


def exclusive(events, t0, t1):
    """Wall time per event index within [t0, t1], overlaps shared equally. Returns (share, busy)."""
    points = []
    for i, ev in enumerate(events):
        s, e = max(ev[0], t0), min(ev[1], t1)
        if e > s:
            points.append((s, 1, i)); points.append((e, 0, i))
    points.sort()
    share, active, last, busy = defaultdict(float), set(), None, 0.0
    for t, kind, i in points:
        if active and t > last:
            w = (t - last) / len(active)
            for j in active:
                share[j] += w
            busy += t - last
        last = t
        if kind:
            active.add(i)
        else:
            active.discard(i)
    return share, busy


def short(name, n=110):
    name = re.sub(r"\s+", " ", name)
    return name if len(name) <= n else name[:n - 3] + "..."


def launch_phases(trace):
    """correlation id -> phase of the CUDA call that launched the GPU event."""
    runtime = {e["args"]["correlation"]: e["name"] for e in trace["traceEvents"]
               if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    graphs = defaultdict(lambda: [0, False, False])   # correlation -> [kernels, has fitq, has metadata kernel]
    for e in trace["traceEvents"]:
        if e.get("cat") == "kernel":
            c = e["args"].get("correlation")
            if runtime.get(c) == "cudaGraphLaunch":
                g = graphs[c]; g[0] += 1
                g[1] = g[1] or "fitq::" in e["name"]
                g[2] = g[2] or "token_request_mapping" in e["name"]
    phase = {}
    for c, (n, fitq, meta) in graphs.items():
        phase[c] = "target graph" if fitq else ("metadata graph" if meta and n < 100 else "drafter graph")
    launch_ts = {e["args"]["correlation"]: e["ts"] for e in trace["traceEvents"]
                 if e.get("name") == "cudaGraphLaunch" and phase.get(e.get("args", {}).get("correlation")) == "target graph"}
    return phase, launch_ts


def gpu_events(trace, device, phase):
    out = []
    for e in trace["traceEvents"]:
        if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        a = e.get("args", {})
        if device is not None and a.get("device") != device:
            continue
        out.append((e["ts"], e["ts"] + e["dur"], e["name"], a.get("stream"), a.get("grid"), a.get("block"),
                    phase.get(a.get("correlation"), "eager"), a.get("correlation")))
    out.sort()
    return out


def quantiles(v):
    v = sorted(v)
    pick = lambda q: round(v[min(int(q * len(v)), len(v) - 1)], 1)  # noqa: E731
    return {"n": len(v), "min": round(v[0], 1), "p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9),
            "max": round(v[-1], 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--device", type=int, default=None, help="CUDA device index in the trace (default: all)")
    ap.add_argument("--names", type=int, default=0, help="print this many kernel names by GPU time and stop")
    ap.add_argument("--list-steps", action="store_true", help="print the worker steps and stop")
    ap.add_argument("--steps", default=r"execute_context_0\(0\)_generation_1\(6\)",
                    help="regex (full match) of the step annotations to keep")
    ap.add_argument("--max-step-ms", type=float, default=0.0, help="drop selected steps longer than this")
    ap.add_argument("--skip-after-other", action="store_true",
                    help="drop a selected step that follows a step of another kind (its GPU work spills over)")
    ap.add_argument("--window", action="store_true", help="no steps: report the whole trace as one span")
    ap.add_argument("--scale-to", type=float, default=0.0, help="unprofiled ms per step to rescale the rows to")
    ap.add_argument("--rules", default="", help="JSON file with [[category, regex], ...] replacing CATEGORIES")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.rules:
        CATEGORIES[:] = [tuple(x) for x in json.loads(Path(a.rules).read_text())]
    trace = load(a.trace)
    phase, launch_ts = launch_phases(trace)
    ev = gpu_events(trace, a.device, phase)
    res = {"trace": Path(a.trace).name, "gpu_events": len(ev)}
    if not ev:
        raise SystemExit("no GPU events in the trace")
    t0, t1 = ev[0][0], max(e[1] for e in ev)
    by_name = defaultdict(lambda: {"n": 0, "dur": 0.0, "grids": defaultdict(int), "streams": set()})
    for s, e, name, stream, grid, block, *_ in ev:
        b = by_name[name]
        b["n"] += 1; b["dur"] += e - s; b["streams"].add(stream); b["grids"][f"{grid}x{block}"] += 1
    if a.names:
        print(f"window {(t1 - t0) / 1000:.1f} ms, {len(ev)} GPU events")
        for name, b in sorted(by_name.items(), key=lambda kv: -kv[1]["dur"])[:a.names]:
            grids = sorted(b["grids"].items(), key=lambda kv: -kv[1])[:3]
            print(f"{b['dur'] / 1000:9.2f} ms  n={b['n']:<7d} mean={b['dur'] / b['n']:8.1f} us  "
                  f"[{categorize(name)}]  {short(name)}  grids={grids}")
        return

    ann = sorted((e for e in trace["traceEvents"] if e.get("cat") == "user_annotation"
                  and e["name"].startswith("execute_")), key=lambda e: e["ts"])
    # GPU work is not aligned with the CPU annotations (the replay is asynchronous), so a decode
    # step runs from the first kernel of its target-graph replay to the first kernel of the next
    # one. The annotation that was open when the replay was launched names the step. A worker
    # iteration without a target replay (an eager prefill chunk) keeps its annotation window.
    first_kernel = {}
    for e in ev:
        if e[6] == "target graph" and e[7] not in first_kernel:
            first_kernel[e[7]] = e[0]
    starts = [x["ts"] for x in ann]
    anchor = {}
    for c, ts in launch_ts.items():
        i = bisect.bisect_right(starts, ts) - 1
        if i >= 0 and c in first_kernel:
            anchor[i] = min(anchor.get(i, float("inf")), first_kernel[c])
    steps = []
    for i, (e, n) in enumerate(zip(ann, ann[1:])):
        graph = i in anchor and (i + 1) in anchor
        steps.append({"name": e["name"], "t0": anchor[i] if graph else e["ts"], "t1": anchor[i + 1] if graph else n["ts"],
                      "execute_ms": e["dur"] / 1000, "gpu_anchored": graph,
                      # a decode step followed by an eager step has no closing anchor: leave it out
                      "clean": graph or i not in anchor})
    res["steps_in_trace"] = dict(sorted(defaultdict(int, {k: sum(s["name"] == k for s in steps)
                                                          for k in {s["name"] for s in steps}}).items()))
    if a.list_steps:
        for s in steps:
            print(f"{s['name']:48s} period {(s['t1'] - s['t0']) / 1000:8.2f} ms  execute {s['execute_ms']:8.2f} ms"
                  f"{'' if s['gpu_anchored'] else '  (annotation window)'}")
        print(res["steps_in_trace"])
        return
    if a.window:
        steps = [{"name": "window", "t0": t0, "t1": t1, "execute_ms": (t1 - t0) / 1000, "gpu_anchored": False}]
    else:
        keep = [bool(re.fullmatch(a.steps, s["name"])) for s in steps]
        steps = [s for i, s in enumerate(steps) if keep[i] and s["clean"]
                 and not (a.skip_after_other and (i == 0 or not keep[i - 1]))]
        if a.max_step_ms:
            steps = [s for s in steps if (s["t1"] - s["t0"]) / 1000 <= a.max_step_ms]
    if not steps:
        raise SystemExit(f"no step matches {a.steps!r}; steps in the trace: {res['steps_in_trace']}")

    rows, launches, kern = [], defaultdict(int), defaultdict(lambda: [0, 0.0, []])
    timeline = defaultdict(list)
    for st in steps:
        share, busy = exclusive(ev, st["t0"], st["t1"])
        # Where the step's wall time sits: offsets (ms from the step start) of each graph replay.
        span = {}
        for i in share:
            if st["t0"] <= ev[i][0] < st["t1"] and ev[i][6] != "eager":
                lo, hi = span.get(ev[i][6], (float("inf"), 0.0))
                span[ev[i][6]] = (min(lo, ev[i][0]), max(hi, ev[i][1]))
        if st.get("gpu_anchored") and "target graph" in span and "drafter graph" in span:
            tg, dg = span["target graph"], span["drafter graph"]
            meta = span.get("metadata graph", (st["t1"], st["t1"]))
            seg = {"1 target graph replay (first to last kernel)": tg[1] - st["t0"],
                   "2 target end to drafter start (LM head, verify, sampling; eager)": dg[0] - tg[1],
                   "3 drafter graph replay": dg[1] - dg[0],
                   "4 drafter end to next metadata replay (output copy, engine core, scheduler, IPC, prepare_inputs)":
                       meta[0] - dg[1],
                   "5 metadata replay to next target replay": st["t1"] - meta[0],
                   "execute_model annotation length": st["execute_ms"] * 1000}
            for name, (lo, hi) in (("1", (st["t0"], tg[1])), ("2", (tg[1], dg[0])), ("3", dg), ("4", (dg[1], meta[0])),
                                   ("5", (meta[0], st["t1"]))):
                _, b = exclusive(ev, lo, hi)
                seg[f"gpu idle inside segment {name}"] = (hi - lo) - b
            for k, v in seg.items():
                timeline[k].append(v / 1000)
        row = defaultdict(float)
        for i, w in share.items():
            key = (ev[i][6], categorize(ev[i][2]))
            row[key] += w
            k = kern[(key, ev[i][2])]; k[1] += w
            if st["t0"] <= ev[i][0] < st["t1"]:
                k[0] += 1; k[2].append(ev[i][1] - ev[i][0]); launches[key] += 1
        wall = st["t1"] - st["t0"]
        row[("-", "gpu idle (CPU work, launch gaps, waits)")] = wall - busy
        row["_wall"] = wall
        rows.append(row)
    n = len(steps)
    walls = [r["_wall"] / 1000 for r in rows]
    mean_wall = statistics.mean(walls)
    scale = a.scale_to / mean_wall if a.scale_to else 1.0
    keys = sorted({k for r in rows for k in r if k != "_wall"}, key=lambda k: -statistics.mean(r.get(k, 0.0) for r in rows))
    table = []
    for k in keys:
        vals = [r.get(k, 0.0) / 1000 for r in rows]
        table.append({"phase": k[0], "category": k[1], "mean_ms": round(statistics.mean(vals), 3),
                      "median_ms": round(statistics.median(vals), 3), "share": round(statistics.mean(vals) / mean_wall, 4),
                      "scaled_ms": round(statistics.mean(vals) * scale, 3),
                      "gpu_launches_per_step": round(launches.get(k, 0) / n, 1)})
    for group, idx in (("by_phase", 0), ("by_category", 1)):
        agg = defaultdict(float)
        for r in table:
            agg[r[group[3:]]] += r["mean_ms"]
        res[group] = [{group[3:]: k, "mean_ms": round(v, 3), "share": round(v / mean_wall, 4),
                       "scaled_ms": round(v * scale, 3)} for k, v in sorted(agg.items(), key=lambda kv: -kv[1])]
        del idx
    detail = defaultdict(list)
    for (key, name), (cnt, w, durs) in sorted(kern.items(), key=lambda kv: -kv[1][1]):
        if len(detail[f"{key[0]} | {key[1]}"]) < 12 and durs:
            detail[f"{key[0]} | {key[1]}"].append({
                "kernel": short(name, 150), "launches_per_step": round(cnt / n, 2),
                "exclusive_ms_per_step": round(w / 1000 / n, 4), "duration_us": quantiles(durs),
                "grids": dict(sorted(by_name[name]["grids"].items(), key=lambda kv: -kv[1])[:4])})
    res.update({
        "steps_selected": n, "step_pattern": a.steps, "step_wall_ms_mean": round(mean_wall, 3),
        "step_wall_ms_median": round(statistics.median(walls), 3), "step_wall_ms_min_max": [round(min(walls), 3), round(max(walls), 3)],
        "execute_model_ms_mean": round(statistics.mean(s["execute_ms"] for s in steps), 3),
        "scale_to_ms": a.scale_to or None, "gpu_events_per_step": round(sum(launches.values()) / n, 1),
        "timeline_ms_median": {k: round(statistics.median(v), 3) for k, v in sorted(timeline.items())},
        "table": table, "detail": detail})
    print(f"{n} steps matching {a.steps}: wall {res['step_wall_ms_mean']} ms mean / {res['step_wall_ms_median']} median "
          f"(min {min(walls):.2f}, max {max(walls):.2f}); execute_model {res['execute_model_ms_mean']} ms; "
          f"{res['gpu_events_per_step']} GPU events per step; scale x{scale:.3f}")
    print(f"{'phase':15s} {'category':52s} {'mean ms':>8s} {'median':>8s} {'share':>7s} {'scaled':>8s} {'launches':>9s}")
    for r in table:
        print(f"{r['phase']:15s} {r['category']:52s} {r['mean_ms']:8.3f} {r['median_ms']:8.3f} {100 * r['share']:6.1f}% "
              f"{r['scaled_ms']:8.3f} {r['gpu_launches_per_step']:9.1f}")
    print(f"{'sum':68s} {sum(r['mean_ms'] for r in table):8.3f}")
    for group in ("by_phase", "by_category"):
        print(group, [(r[group[3:]], r["mean_ms"], r["scaled_ms"]) for r in res[group]])
    for k, v in res["timeline_ms_median"].items():
        print(f"  timeline  {k:82s} {v:7.3f} ms")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
