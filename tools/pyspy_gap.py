#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Unprofiled wall-time split of a decode step on the worker and the engine core, with py-spy (stdlib only).

    python3 pyspy_gap.py --label t --out c1.json --conc 1 --pyspy /path/to/py-spy
    python3 pyspy_gap.py --label t --out c4.json --conc 4 --pyspy /path/to/py-spy

Starts --conc streaming replies, waits until every one is decoding, then samples the main
threads of `VLLM::Worker_TP0` and `VLLM::EngineCore` for --duration seconds with
`py-spy record --nonblocking --idle` (run through `sudo -n`, from the host: nothing is
installed in the container and the processes are never paused). The engine step time over the
same window comes from the speculative-decoding counters, so

    ms per step of a bucket = share of main-thread samples x engine step time.

Buckets are name rules on the Python stack (first match wins, leaf side first); every stack
that matches none is kept under "other" with its leaf, so nothing is silently dropped.
Unlike the torch profiler this adds no per-kernel cost: it is the figure to trust for
`cudaGraphLaunch` and for the Engram stager, which the profiler inflates unevenly.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_profile as dp  # noqa: E402
import vision_bench as vb  # noqa: E402

# (bucket, regex on the ';'-joined stack). Order matters.
WORKER = [
    ("engram: stream sync (worker waits for the GPU)", r"FastStaging\.stage_step \([^)]*:383\)$|stage_step[^;]*;[^;]*synchronize"),
    ("engram: unique-row plan", r"prepare_unique_plan"),
    ("engram: scale rows (RAM plane)", r"_fill_scale"),
    ("engram: weight rows (native reader, read-ahead)", r"_fill_weight|_read_weight|RowReader"),
    ("engram: uploads + row-decode launch", r"_decode_to_staged_rows"),
    ("engram: read-ahead submit, next-chunk hash", r"_submit_readahead|_hash_next_chunk"),
    ("engram: hash, id copy, rest of stage_step", r"stage_step|engram_hash"),
    ("target graph replay (cudaGraphLaunch)", r"execute_model[^;]*(;[^;]*){0,12};[^;]*replay|CUDAGraph"),
    ("drafter: propose + its graph replay", r"\.propose|Speculator"),
    ("sampling: logits, rejection sampler", r"sample_tokens[^;]*;.*(compute_sample_logits|RejectionSampler|\.sample )"),
    ("sample_tokens: rest (async output, postprocess)", r"sample_tokens"),
    ("attention metadata (prepare_attn)", r"prepare_attn"),
    ("prepare_inputs, batch state, embeds", r"prepare_inputs|gather_batch_req_state|prepare_inputs_embeds|update_states"),
    ("KV connector hooks", r"KVConnector"),
    ("execute_model: rest", r"execute_model"),
    ("waiting for the next RPC (shm queue)", r"dequeue|_wait_until_readable|acquire_read"),
    ("RPC reply / loop", r"worker_busy_loop"),
]
ENGINE = [
    ("waiting for worker replies (execute_model / sample_tokens futures)", r"collective_rpc|FutureWrapper|wait_for_response|\.result |get_response"),
    ("scheduler.schedule", r"\.schedule "),
    ("scheduler.update_from_output", r"update_from_output"),
    ("output: serialize + ZMQ send", r"process_output|send_multipart|encode|put_nowait|output_queue"),
    ("input: ZMQ poll, new requests", r"_process_input_queue|input_queue|recv|add_request|preprocess"),
    ("KV connector / offload bookkeeping", r"connector|offload"),
    ("step: rest", r"step_with_batch_queue|\.step |_process_engine_step"),
    ("run loop: rest", r"run_busy_loop|run_engine_core"),
]


def host_pids(container):
    out = subprocess.run(["docker", "top", container, "-eo", "pid,args"], capture_output=True, text=True, check=True).stdout
    pids = {}
    for line in out.splitlines()[1:]:
        pid, _, args = line.strip().partition(" ")
        for key in ("VLLM::Worker_TP0", "VLLM::Worker_TP1", "VLLM::EngineCore"):
            if key in args:
                pids[key] = int(pid)
    return pids


def record(pyspy, pid, duration, rate, path):
    return subprocess.Popen(["sudo", "-n", pyspy, "record", "--pid", str(pid), "--duration", str(duration),
                             "--rate", str(rate), "--nonblocking", "--idle", "--threads", "--format", "raw",
                             "--output", str(path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def short(frame):
    return re.sub(r"\((?:[^()]*/)?([^/()]+:\d+)\)", r"(\1)", frame)


def split(path, rules, step_ms):
    """Main-thread samples of a py-spy raw file, by bucket."""
    buckets, other, total = collections.Counter(), collections.Counter(), 0
    lines = collections.Counter()
    for line in Path(path).read_text().splitlines():
        stack, _, n = line.rpartition(" ")
        if not stack.startswith("thread (") or "MainThread" not in stack.split(";", 1)[0]:
            continue
        n = int(n)
        total += n
        frames = stack.split(";")[1:]
        s = ";".join(frames)
        name = next((b for b, pat in rules if re.search(pat, s)), None)
        leaf = " < ".join(short(f) for f in reversed(frames[-3:])) if frames else "(no Python frame)"
        if name is None:
            name = "other"
            other[leaf] += n
        buckets[name] += n
        lines[(name, short(frames[-1]) if frames else "(no Python frame)")] += n
    rows = [{"bucket": b, "samples": c, "share": round(c / total, 4), "ms_per_step": round(step_ms * c / total, 3)}
            for b, c in buckets.most_common()]
    top = [{"bucket": b, "leaf": lf, "samples": c, "ms_per_step": round(step_ms * c / total, 3)}
           for (b, lf), c in lines.most_common(40)]
    return {"main_thread_samples": total, "buckets": rows, "top_leaves": top,
            "other_leaves": [{"leaf": k, "samples": v} for k, v in other.most_common(15)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--container", default="deepseek-hosted")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pyspy", required=True, help="path of the py-spy binary on this host")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--duration", type=int, default=12)
    ap.add_argument("--rate", type=int, default=500)
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--raw-dir", default="/tmp/overnight-triage")
    ap.add_argument("--targets", default="worker,engine", help="which main threads to sample; sampling both at a "
                    "high rate slows the engine, so check while_sampling against before_sampling")
    a = ap.parse_args()
    res = {"label": a.label, "conc": a.conc, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "pyspy": subprocess.run([a.pyspy, "--version"], capture_output=True, text=True).stdout.strip(),
           "rate_hz": a.rate, "duration_s": a.duration}
    pids = host_pids(a.container)
    res["host_pids"] = pids

    started = [threading.Event() for _ in range(a.conc)]
    box: dict = {}

    def one(i):
        box[i] = vb.chat(a.url, a.model, [{"role": "user", "content": dp.PROMPTS[i % len(dp.PROMPTS)]}], a.max_tokens,
                         temperature=0.7, on_first=started[i].set)
        started[i].set()

    threads = [threading.Thread(target=one, args=(i,)) for i in range(a.conc)]
    for t in threads:
        t.start()
    for e in started:
        e.wait(timeout=300)
    time.sleep(a.settle_s)
    s0, t0 = dp.spec(a.url), time.time()
    time.sleep(4.0)
    s1, t1 = dp.spec(a.url), time.time()
    res["before_sampling"] = dp.window(s0, s1, t1 - t0)
    want = [k for k, t in (("VLLM::Worker_TP0", "worker"), ("VLLM::EngineCore", "engine")) if t in a.targets.split(",")]
    raw = {k: Path(a.raw_dir) / f"{a.label}-c{a.conc}-{k.split('::')[1]}.raw" for k in want}
    procs = {k: record(a.pyspy, pids[k], a.duration, a.rate, raw[k]) for k in raw}
    time.sleep(0.5)
    s2, t2 = dp.spec(a.url), time.time()
    time.sleep(a.duration - 1.5)
    s3, t3 = dp.spec(a.url), time.time()
    res["while_sampling"] = dp.window(s2, s3, t3 - t2)
    res["pyspy_log"] = {k: p.communicate()[0].strip().splitlines()[-2:] for k, p in procs.items()}
    for t in threads:
        t.join()
    res["streams"] = [vb.slim(box[i]) for i in range(a.conc)]
    step_ms = res["while_sampling"].get("ms_per_draft_step", 0.0) * a.conc
    res["engine_step_ms"] = round(step_ms, 3)
    if "VLLM::Worker_TP0" in raw:
        res["worker_tp0"] = split(raw["VLLM::Worker_TP0"], WORKER, step_ms)
    if "VLLM::EngineCore" in raw:
        res["engine_core"] = split(raw["VLLM::EngineCore"], ENGINE, step_ms)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"[{a.label}] c={a.conc}: {res['before_sampling'].get('ms_per_draft_step')} ms/draft before, "
          f"{res['while_sampling'].get('ms_per_draft_step')} while sampling; engine step {step_ms:.2f} ms; "
          f"streams decode {[s['decode_tok_s'] for s in res['streams']]}", flush=True)
    for who in [w for w in ("worker_tp0", "engine_core") if w in res]:
        print(f"  {who}: {res[who]['main_thread_samples']} main-thread samples")
        for r in res[who]["buckets"]:
            print(f"    {r['ms_per_step']:7.3f} ms  {100 * r['share']:5.1f}%  {r['bucket']}")
        for o in res[who]["other_leaves"][:6]:
            print(f"      other: {o['samples']:5d}  {o['leaf'][:200]}")
    print(f"[{a.label}] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
