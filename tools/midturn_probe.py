#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""How long does a mid-size NEW prompt wait while a cold long prefill and a decoder are running?

    python3 midturn_probe.py --label lp768 --out lp768-midturn.json --corpus vllm035-vo1-py.tgz

The jitter workload of concurrency_matrix.py only sends small follow-ups (under 256 uncached
tokens), which fit into what any long-prefill cap leaves over. This probe covers the other
case the cap exists for: one stream decodes, one cold prompt of --cold-k thousand tokens
prefills, and --turns cold prompts of each --mid-k size (thousand tokens, real code, never
seen) arrive one after another. Reported per mid-size prompt: time to first token. The cold
long prompt's own time to first token is reported too. Stdlib only; runs on the serving host.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_common as bc  # noqa: E402


def prompt(corpus, counter, k, salt):
    # the salt comes first, so the engine has no cached prefix for it
    paths, _tokens = bc.pack(corpus, f"midturn-{salt}", k * 1000, counter, fixed=60)
    body = "".join(bc.render(p, corpus[p]) for p in paths)
    return [{"role": "user", "content": f"Snapshot {salt}.\n{body}\nName one function defined above. Answer in one line."}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--token-cache", default="")
    ap.add_argument("--cold-k", type=int, default=150)
    ap.add_argument("--mid-k", default="2,4,8")
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--lead-s", type=float, default=5.0)
    a = ap.parse_args()
    corpus = bc.load_corpus(a.corpus)
    counter = bc.Counter(a.url, a.model, a.token_cache or None)
    salt = f"{a.label}-{int(time.time())}"
    res = {"label": a.label, "started_utc": bc.utc(), "salt": salt, "cold_k": a.cold_k, "mid": []}
    cold_msgs = prompt(corpus, counter, a.cold_k, salt + "-cold")
    mids = [(k, i, prompt(corpus, counter, k, f"{salt}-mid{k}-{i}"))
            for i in range(a.turns) for k in [int(x) for x in a.mid_k.split(",") if x]]
    box = {}
    before = bc.scrape(a.url)

    def decoder():
        box["decoder"] = bc.chat(a.url, a.model, [{"role": "user", "content":
                                 "Write a very long, detailed Python tutorial on asyncio with many examples."}], 20000)

    def cold():
        box["cold"] = bc.chat(a.url, a.model, cold_msgs, 24)

    td = threading.Thread(target=decoder); td.start()
    time.sleep(3.0)
    tc = threading.Thread(target=cold); tc.start()
    time.sleep(a.lead_s)
    for k, i, msgs in mids:
        if not tc.is_alive():
            res["mid"].append({"mid_k": k, "turn": i, "skipped": "cold prefill already finished"})
            continue
        r = bc.chat(a.url, a.model, msgs, 24)
        res["mid"].append({"mid_k": k, "turn": i, "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"],
                           "ttft_s": r["ttft_s"], "error": r["error"], "cold_still_prefilling": tc.is_alive() and "cold" not in box,
                           "decoder_still_running": td.is_alive()})
        print(f"[{a.label}] mid {k}K turn {i}: prompt={r['prompt_tokens']} cached={r['cached_tokens']} ttft={r['ttft_s']}s "
              f"cold_still_prefilling={res['mid'][-1]['cold_still_prefilling']} error={r['error']}", flush=True)
    tc.join(); td.join()
    c, d = box["cold"], box["decoder"]
    res["cold"] = {k: c[k] for k in ("prompt_tokens", "cached_tokens", "ttft_s", "prefill_tok_s", "error")}
    res["decoder"] = {k: d[k] for k in ("completion_tokens", "decode_tok_s", "total_s", "finish_reason", "error")}
    res["decoder"]["gaps"] = bc.itl([d["events"]])
    delta = bc.delta(before, bc.scrape(a.url))
    own = c["completion_tokens"] + d["completion_tokens"] + 24 * len(mids)
    res["foreign_generation_tokens"] = int(max(delta.get("generation_tokens_total", 0) - own, 0))
    res["finished_utc"] = bc.utc()
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"[{a.label}] cold {c['prompt_tokens']} tokens: ttft={c['ttft_s']}s ({c['prefill_tok_s']} tok/s); decoder "
          f"{d['decode_tok_s']} tok/s over {d['total_s']}s; foreign gen {res['foreign_generation_tokens']}; saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
