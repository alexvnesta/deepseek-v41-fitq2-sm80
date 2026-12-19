"""A/B bench for one sweep window of the FITQ DeepSeek production stack.

Runs on the serving host against the engine port (stdlib only, Python 3.8+):

    python3 sweep_bench.py --label baseline --out baseline.json

Sections (each can be skipped):
  1. warm-up request (discarded; absorbs first-request JIT and clock ramp)
  2. solo decode, c=1: prose / coding / math, `--reps` seeded runs each at T=0.7,
     then two greedy runs each (T=0: the same text every boot, so tok/s is comparable
     run to run without sampling noise). `foreign_token_share` above ~0.05 means
     another client was generating during the section; re-run the bench
  3. cold prefill of a fresh ~20.9K-token prompt (unique salt), then a warm hit
  4. concurrent decode at c=4
  5. one image request (vision tower smoke test)

Speculative-decoding counters are read from /metrics before and after the solo
section, so tokens/step and per-position acceptance cover decode-only traffic.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_tier3 import make_niah_prompt, make_test_png  # noqa: E402

SOLO_TASKS = [
    ("prose", "Write a detailed ~600-word technical essay explaining how modern NVMe SSDs use "
              "wear leveling, over-provisioning, and SLC caching.", 700, "none"),
    ("coding_lru", "Implement a complete thread-safe Python LRU cache with TTL expiration, "
                   "statistics tracking, and comprehensive pytest unit tests. Output clean "
                   "well-documented code.", 900, "none"),
    ("math", "Prove that the sum of the first n cubes equals (n(n+1)/2)^2 by induction, then "
             "compute the sum of cubes from 1 to 25 and verify using the formula step by step.",
     700, "low"),
]
CONC_PROMPT = ("Write a clean, thorough technical guide (~500 words) on implementing a lock-free "
               "ring buffer in C++20 with atomic acquire/release memory ordering and code examples.")


def call(base, model, messages, *, max_tokens=512, temperature=0.7, top_p=0.95,
         reasoning_effort="none", seed=None):
    body = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "top_p": top_p, "stream": True,
        "stream_options": {"include_usage": True}, "reasoning_effort": reasoning_effort,
    }
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    content = []
    usage = {}
    finish = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                finish = ch.get("finish_reason") or finish
                de = ch.get("delta", {})
                if first is None and (de.get("content") or de.get("reasoning_content")
                                      or de.get("reasoning") or de.get("tool_calls")):
                    first = time.perf_counter()
                if de.get("content"):
                    content.append(de["content"])
    t1 = time.perf_counter()
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    ttft = (first - t0) if first else (t1 - t0)
    dec_s = (t1 - first) if (first and t1 > first) else 1e-6
    return {
        "decode_s": round(dec_s, 3),
        "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct,
        "ttft_s": round(ttft, 3), "total_s": round(t1 - t0, 3),
        "prefill_tok_s": round((pt - cached) / max(ttft, 1e-6), 1),
        "decode_tok_s": round(max(ct - 1, 1) / dec_s, 1),
        "finish_reason": finish, "content": "".join(content),
    }


def spec_counters(base):
    """All vllm:spec_decode* samples from /metrics as {name{labels}: value}."""
    out = {}
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("#") or "spec_decode" not in line:
                continue
            m = re.match(r"^(\S+?)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
            if m and not m.group(1).endswith("_created"):
                out[m.group(1) + (m.group(2) or "")] = float(m.group(3))
    return out


def spec_summary(before, after):
    delta = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}

    def total(fragment):
        return sum(v for k, v in delta.items() if fragment in k and "per_pos" not in k)

    drafts = total("num_drafts")
    draft_tokens = total("num_draft_tokens")
    accepted = total("num_accepted_tokens")
    acc_pos, ver_pos = {}, {}
    for k, v in delta.items():
        m = re.search(r'num_(accepted|verified)_tokens_per_pos.*position="(\d+)"', k)
        if m:
            d = acc_pos if m.group(1) == "accepted" else ver_pos
            d[int(m.group(2))] = d.get(int(m.group(2)), 0.0) + v
    s: dict = {"num_drafts": drafts, "num_draft_tokens": draft_tokens,
               "num_accepted_tokens": accepted}
    if drafts > 0:
        s["tokens_per_step"] = round(1.0 + accepted / drafts, 3)
        s["acceptance_rate"] = round(accepted / max(draft_tokens, 1.0), 4)
        # Share of draft steps in which position p was accepted.
        s["per_position_acceptance"] = [
            round(acc_pos[p] / max(ver_pos.get(p, drafts), 1.0), 4) for p in sorted(acc_pos)]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--prefill-tokens", type=int, default=20900)
    ap.add_argument("--skip", default="", help="comma list of: prefill,concurrent,vision")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))
    res = {"label": a.label, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def ask(prompt, **kw):
        return call(a.url, a.model, [{"role": "user", "content": prompt}], **kw)

    w = ask("Reply with the single word: ready", max_tokens=16, temperature=0.0)
    res["warmup"] = {k: w[k] for k in ("ttft_s", "total_s", "completion_tokens")}
    print(f"[{a.label}] warm-up ttft={w['ttft_s']}s", flush=True)

    def solo_section(key, temperature, reps):
        before = spec_counters(a.url)
        res[key] = {}
        tokens = seconds = 0.0
        for name, prompt, max_tokens, effort in SOLO_TASKS:
            runs = []
            for rep in range(reps):
                r = ask(prompt, max_tokens=max_tokens, reasoning_effort=effort,
                        temperature=temperature, seed=1000 + rep)
                runs.append({k: r[k] for k in ("completion_tokens", "ttft_s", "decode_s",
                                               "decode_tok_s", "finish_reason")})
                tokens += max(r["completion_tokens"] - 1, 1)
                seconds += r["decode_s"]
            med = statistics.median(x["decode_tok_s"] for x in runs)
            res[key][name] = {"median_decode_tok_s": med, "runs": runs}
            print(f"[{a.label}] {key} {name:11s} median={med:6.1f} tok/s  "
                  f"runs={[x['decode_tok_s'] for x in runs]}", flush=True)
        spec = spec_summary(before, spec_counters(a.url))
        # Pooled over the section: less noisy than per-prompt medians, and ms/step
        # separates the cost of a draft step from how many tokens it yields.
        spec["pooled_decode_tok_s"] = round(tokens / max(seconds, 1e-6), 1)
        # The counters are engine-wide. Tokens they saw beyond this section's own
        # output mean another client was generating at the same time, which slows
        # these runs and makes the acceptance figures a mix of both workloads.
        seen = spec.get("num_drafts", 0.0) + spec.get("num_accepted_tokens", 0.0)
        spec["foreign_token_share"] = round(max(seen - tokens, 0.0) / max(seen, 1.0), 3)
        if spec.get("num_drafts"):
            spec["ms_per_step"] = round(1000.0 * seconds / spec["num_drafts"], 2)
        res["spec_decode_" + key] = spec
        print(f"[{a.label}] spec {key}: {json.dumps(spec)}", flush=True)

    solo_section("solo", 0.7, a.reps)
    solo_section("greedy", 0.0, 2)

    if "prefill" not in skip:
        salt = f"SW{int(time.time()) % 100000}"
        p = make_niah_prompt(a.prefill_tokens, salt=salt)
        cold = ask(p, max_tokens=256)
        warm = ask(p.replace("explain in ~400 words how telemetry archiving works",
                             "list 5 short bullet points summarizing the passcode and cluster status"),
                   max_tokens=128)
        keys = ("prompt_tokens", "cached_tokens", "ttft_s", "prefill_tok_s", "decode_tok_s")
        res["prefill_cold"] = {k: cold[k] for k in keys}
        res["prefill_cold"]["needle_ok"] = "AMBER-QUARTZ-74921" in cold["content"]
        res["prefill_warm"] = {k: warm[k] for k in keys}
        print(f"[{a.label}] prefill cold: {cold['prompt_tokens']} tok ttft={cold['ttft_s']}s "
              f"= {cold['prefill_tok_s']} tok/s needle={res['prefill_cold']['needle_ok']}; "
              f"warm: cached={warm['cached_tokens']} ttft={warm['ttft_s']}s", flush=True)

    if "concurrent" not in skip:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(ask, f"[stream {i}] {CONC_PROMPT}", max_tokens=512, seed=2000 + i)
                    for i in range(4)]
            rs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        res["concurrent_c4"] = {
            "agg_tok_s": round(sum(r["completion_tokens"] for r in rs) / wall, 1),
            "mean_per_req_tok_s": round(sum(r["decode_tok_s"] for r in rs) / 4, 1),
            "wall_s": round(wall, 2),
        }
        print(f"[{a.label}] c=4: {json.dumps(res['concurrent_c4'])}", flush=True)

    if "vision" not in skip:
        v = call(a.url, a.model, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": make_test_png()}},
            {"type": "text", "text": "Describe the colors and geometric shapes in this image concisely."},
        ]}], max_tokens=128, temperature=0.0)
        text = v["content"].lower()
        res["vision"] = {"ttft_s": v["ttft_s"], "decode_tok_s": v["decode_tok_s"],
                         "mentions_colors": all(c in text for c in ("red", "blue", "yellow")),
                         "reply": v["content"].strip()[:200]}
        print(f"[{a.label}] vision ttft={v['ttft_s']}s colors_ok={res['vision']['mentions_colors']}",
              flush=True)

    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"[{a.label}] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
