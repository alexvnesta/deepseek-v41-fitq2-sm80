#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Drive one torch-profiler session on a diagnostic boot of the engine (stdlib only).

The engine must have been started with `--profiler-config.profiler torch` (see
serve/sweep-envs/overnight-p0-diag.env); production does not expose /start_profile.

    python3 decode_profile.py --label p0 --out p0-c1.json --prefix c1 --conc 1 --iters 40
    python3 decode_profile.py --label p0 --out p0-c4.json --prefix c4 --conc 4 --iters 40
    python3 decode_profile.py --label p0 --out p0-vis.json --prefix vis4 --vision 4

Decode sessions: starts --conc streaming replies, waits until every one is decoding, measures
ms per draft step from the engine's speculative-decoding counters over --ref-s seconds with the
profiler off, then profiles --iters worker steps. The unprofiled figure is the one to trust for
the step time; the trace gives the split. Vision session: profiles one request with N images.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_bench as vb  # noqa: E402

PROMPTS = [
    "Write a complete Python module that implements an LRU cache with TTL, a thread-safe variant, and unit tests.",
    "Write a complete Python module that parses and evaluates arithmetic expressions with a Pratt parser, with tests.",
    "Write a complete Python implementation of a B-tree with insert, delete and range scan, with unit tests.",
    "Write a complete Python asyncio rate limiter library (token bucket and sliding window), with unit tests.",
]


def spec(base):
    m = vb.scrape(base)
    return {k: v for k, v in m.items() if "spec_decode" in k or k in ("generation_tokens_total", "prompt_tokens_total")}


def post(base, path, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.status


def window(before, after, seconds):
    d = vb.delta(before, after)
    drafts = d.get("spec_decode_num_drafts_total", 0.0)
    out = {"seconds": round(seconds, 3), "counters": d}
    if drafts:
        out["draft_steps"] = drafts
        out["ms_per_draft_step"] = round(1000 * seconds / drafts, 3)
        out["tokens_per_s"] = round(d.get("generation_tokens_total", 0.0) / seconds, 1)
        out["tokens_per_step"] = round(d.get("generation_tokens_total", 0.0) / drafts, 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", required=True, help="trace file prefix for this session")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--iters", type=int, default=40, help="worker steps to profile")
    ap.add_argument("--ref-s", type=float, default=4.0, help="unprofiled reference window")
    ap.add_argument("--settle-s", type=float, default=2.0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--vision", type=int, default=0, help="profile one request with this many images instead")
    a = ap.parse_args()
    res = {"label": a.label, "prefix": a.prefix, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    if a.vision:
        imgs = vb.latency_images(f"{a.label}-{a.prefix}-{int(time.time())}", a.vision)
        post(a.url, "/start_profile", {"profile_prefix": a.prefix})
        r = vb.chat(a.url, a.model, [vb.user_msg(vb.DESCRIBE, imgs)], 24)
        post(a.url, "/stop_profile")
        res["vision"] = vb.slim(r)
        print(f"[{a.label}] vision {a.vision} image(s) profiled: ttft={r['ttft_s']}s prompt={r['prompt_tokens']} "
              f"error={r['error']}", flush=True)
    else:
        started = [threading.Event() for _ in range(a.conc)]
        box: dict = {}

        def one(i):
            box[i] = vb.chat(a.url, a.model, [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}], a.max_tokens,
                             temperature=0.7, on_first=started[i].set)
            started[i].set()

        threads = [threading.Thread(target=one, args=(i,)) for i in range(a.conc)]
        for t in threads:
            t.start()
        for e in started:
            e.wait(timeout=300)
        time.sleep(a.settle_s)
        s0, t0 = spec(a.url), time.time()
        time.sleep(a.ref_s)
        s1, t1 = spec(a.url), time.time()
        res["unprofiled"] = window(s0, s1, t1 - t0)
        running = vb.scrape(a.url)
        post(a.url, "/start_profile", {"profile_prefix": a.prefix, "max_iterations": a.iters})
        t2 = time.time()
        time.sleep(max(3.0, a.iters * 0.06))
        s2, t3 = spec(a.url), time.time()
        post(a.url, "/stop_profile")
        res["profiled_window_including_trace_dump"] = window(s1, s2, t3 - t2)
        s3, t4 = spec(a.url), time.time()
        time.sleep(a.ref_s)
        s4, t5 = spec(a.url), time.time()
        res["unprofiled_after"] = window(s3, s4, t5 - t4)
        for t in threads:
            t.join()
        res["streams"] = [vb.slim(box[i]) for i in range(a.conc)]
        res["note"] = ("counters are engine-wide: a foreign request during a window lowers ms_per_draft_step; "
                       "compare tokens_per_s with the streams' own decode_tok_s")
        del running
        print(f"[{a.label}] {a.prefix}: unprofiled {res['unprofiled'].get('ms_per_draft_step')} ms/step "
              f"({res['unprofiled'].get('tokens_per_s')} tok/s, {res['unprofiled'].get('tokens_per_step')} tok/step); "
              f"after {res['unprofiled_after'].get('ms_per_draft_step')} ms/step; "
              f"streams decode {[s['decode_tok_s'] for s in res['streams']]} errors "
              f"{[s['error'] for s in res['streams'] if s['error']]}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"[{a.label}] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
