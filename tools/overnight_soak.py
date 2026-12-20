#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Realistic mixed-load stability soak against the live stack (stdlib only; runs on the serving host).

    python3 tools/overnight_soak.py --minutes 25 --out results/overnight-final-soak.json \
        --corpus vllm035-vo1-py.tgz --token-cache results/balance-tokcache.json

Workload, interleaved for the whole run (every prompt carries a run-unique salt, so first turns are cold):

  long     2 coding sessions of about 240K and 290K prompt tokens on the engine port: one cold first turn, then
           warm multi-turn follow-ups ("which file defines X") with a short pause between turns.
  agent    2 sessions of about 15K and 40K tokens through the router: code questions alternating with a turn
           that must make two parallel tool calls; a session is replaced by a fresh one every few turns.
  cold     a cold --cold-k (150K) prefill every --cold-every seconds, arriving while the sessions above decode.
  vision   1-image and 4-image requests every --vision-every seconds: a fresh salted turn, then a second turn
           on the same conversation (prefix and multimodal cache).
  burst    once, at --burst-at seconds: 6 sessions of --burst-k thousand tokens at the same time, each one
           cold turn and one warm turn, so that GPU KV demand exceeds the pool and the host-RAM tier is used.

A sampler reads nvidia-smi every 10 s (memory used and free, temperature, power, volatile ECC) and the
engine's running / waiting / KV usage gauges. The report has 5-minute buckets (requests, errors, output
tokens per second, first-token times per class), per-class totals, the KV offload counters over the run and
every error line the container logged since it started. Exit code 1 when anything failed.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_common as bc  # noqa: E402
import vision_bench as vb  # noqa: E402

DEF_RE = re.compile(r"^(?:class|def) (\w{12,})\b", re.M)
TOOLS = [
    {"type": "function", "function": {
        "name": "set_point", "description": "Set the integer set point x.",
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}},
    {"type": "function", "function": {
        "name": "submit_job", "description": "Submit a job. `arguments` is the job's argument object.",
        "parameters": {"type": "object", "properties": {"arguments": {"type": "object"}},
                       "required": ["arguments"]}}},
]
LOG_BAD = ("out of memory", "OutOfMemory", "Traceback", "CUDA error", "EngineDeadError", " ERROR ", "NaN", "nan ")


class Recorder:
    def __init__(self, t0):
        self.t0, self.rows, self.lock = t0, [], threading.Lock()

    def add(self, kind, r, **extra):
        row = {"kind": kind, "t": round(r["t_start"] - self.t0, 1), "ttft_s": r.get("ttft_s"),
               "total_s": r.get("total_s"), "prompt_tokens": r.get("prompt_tokens"),
               "cached_tokens": r.get("cached_tokens"), "completion_tokens": r.get("completion_tokens"),
               "decode_tok_s": r.get("decode_tok_s"), "finish_reason": r.get("finish_reason"),
               "http_error": (r.get("error") or None), "content_error": None}
        row.update(extra)
        with self.lock:
            self.rows.append(row)
        flag = "ERR " + str(row["http_error"])[:120] if row["http_error"] else (
            "CONTENT " + str(row["content_error"]) if row["content_error"] else "ok")
        print(f"  t={row['t']:7.1f}s {kind:14s} prompt {str(row['prompt_tokens']):>7} cached "
              f"{str(row['cached_tokens']):>7} ttft {row['ttft_s']} s total {row['total_s']} s out "
              f"{row['completion_tokens']} {flag}", flush=True)
        return row


class CodeSession:
    """One growing conversation over a pack of repository files."""

    def __init__(self, name, k, corpus, counter, salt):
        head = (f"Repository snapshot {salt}-{name}.\nBelow are source files from one Python repository. "
                "Read them; questions follow after the last file.\n\n")
        paths, self.tokens = bc.pack(corpus, f"soak-{name}", k * 1000, counter, fixed=counter.text(head) + 300)
        seen = {}
        for p in paths:
            for m in DEF_RE.finditer(corpus[p]):
                seen.setdefault(m.group(1), []).append(p)
        self.questions = sorted((nm, v[0]) for nm, v in seen.items() if len(v) == 1)
        random.Random(f"soak-q:{salt}:{name}").shuffle(self.questions)
        self.base = head + "".join(bc.render(p, corpus[p]) for p in paths)
        self.name, self.k, self.qi, self.first_user, self.history = name, k, 0, None, []

    def messages(self, question):
        if self.first_user is None:
            self.first_user = self.base + "\n\n" + question
            return [{"role": "user", "content": self.first_user}]
        return [{"role": "user", "content": self.first_user}] + self.history + [{"role": "user", "content": question}]

    def ask(self, a, url, rec, kind, max_tokens, words=60):
        name, gold = self.questions[self.qi % len(self.questions)]
        self.qi += 1
        q = (f"Which file above defines `{name}`? Put its repository path alone on the first line of your reply. "
             f"Then explain in about {words} words what it is responsible for.")
        msgs = self.messages(q)
        r = bc.chat(url, a.model, msgs, max_tokens, "none", seed=self.qi, timeout=a.timeout)
        text = r.get("content") or ""
        lines = [ln.strip().strip("`") for ln in text.strip().splitlines() if ln.strip()]
        correct = bool(lines) and lines[0].lstrip("./") == gold
        bad = None
        if not r["error"] and not text.strip():
            bad = "empty reply"
        row = rec.add(kind, r, session=self.name, correct=correct, gold_anywhere=gold in text)
        row["content_error"] = bad
        if not r["error"]:
            if len(msgs) > 1:
                self.history.append({"role": "user", "content": q})
            self.history.append({"role": "assistant", "content": text})
        return r

    def tool_turn(self, a, url, rec, kind):
        """A turn that must answer with two parallel tool calls (not added to the history)."""
        q = ("In one turn, make two tool calls in parallel and write nothing else: set_point with x = 1, and "
             "submit_job whose `arguments` parameter is the object {\"x\": 1}.")
        body = {"model": a.model, "messages": self.messages(q) if self.first_user else
                [{"role": "user", "content": self.base + "\n\n" + q}], "tools": TOOLS, "tool_choice": "auto",
                "max_tokens": 400, "seed": self.qi, "temperature": 0.7, "top_p": 0.95, "reasoning_effort": "none",
                "stream": False}
        t0, r = time.time(), {"error": None}
        calls = []
        try:
            req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=a.timeout) as resp:
                d = json.loads(resp.read())
            usage = d.get("usage") or {}
            choice = d["choices"][0]
            for c in choice["message"].get("tool_calls") or []:
                try:
                    calls.append([c["function"]["name"], json.loads(c["function"]["arguments"])])
                except ValueError:
                    calls.append([c["function"]["name"], {"_unparsed": c["function"]["arguments"]}])
            r.update({"finish_reason": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
                      "completion_tokens": usage.get("completion_tokens"),
                      "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)})
        except urllib.error.HTTPError as e:
            r["error"] = f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:300]
        except Exception as e:  # noqa: BLE001 - a failed request is a result to record
            r["error"] = f"{type(e).__name__}: {e}"[:300]
        t1 = time.time()
        r.update({"t_start": t0, "total_s": round(t1 - t0, 3), "ttft_s": None})
        want = {"set_point": {"x": 1}, "submit_job": {"arguments": {"x": 1}}}
        ok = len(calls) == 2 and {n for n, _ in calls} == set(want) and all(want.get(n) == v for n, v in calls)
        row = rec.add(kind, r, session=self.name, correct=ok)
        if not r["error"] and not ok:
            row["content_error"] = f"tool calls {json.dumps(calls)[:200]}"
        return r


def long_worker(a, rec, sess, stop, deadline):
    sess.ask(a, a.url, rec, "long-cold", 300)
    rng = random.Random(sess.name)
    while not stop.is_set() and time.time() < deadline - 20:
        stop.wait(rng.uniform(6, 14))
        if stop.is_set() or time.time() > deadline - 20:
            break
        sess.ask(a, a.url, rec, "long-warm", rng.choice((200, 350, 600)), words=rng.choice((60, 120, 250)))


def agent_worker(a, rec, corpus, counter, salt, idx, k, stop, deadline):
    gen, rng = 0, random.Random(f"agent{idx}")
    while not stop.is_set() and time.time() < deadline - 15:
        sess = CodeSession(f"agent{idx}-{gen}", k, corpus, counter, salt)
        gen += 1
        sess.ask(a, a.router, rec, "agent-first", 250)
        for turn in range(a.agent_turns):
            stop.wait(rng.uniform(2, 6))
            if stop.is_set() or time.time() > deadline - 15:
                return
            if turn % 2 == 0:
                sess.tool_turn(a, a.router, rec, "agent-tools")
            else:
                sess.ask(a, a.router, rec, "agent-warm", rng.choice((150, 300)))


def cold_worker(a, rec, corpus, counter, salt, stop, deadline, t0):
    n = 0
    while not stop.is_set():
        due = t0 + a.cold_first + n * a.cold_every
        if due > deadline - 90:
            return
        stop.wait(max(0.0, due - time.time()))
        if stop.is_set():
            return
        CodeSession(f"cold{n}", a.cold_k, corpus, counter, salt).ask(a, a.url, rec, f"cold-{a.cold_k}k", 200)
        n += 1


def vision_worker(a, rec, salt, stop, deadline, t0):
    n = 0
    while not stop.is_set():
        due = t0 + 45 + n * a.vision_every
        if due > deadline - 30:
            return
        stop.wait(max(0.0, due - time.time()))
        if stop.is_set():
            return
        count = 1 if n % 2 == 0 else 4
        images = vb.latency_images(f"{salt}-v{n}", count)
        msgs = [vb.user_msg(vb.DESCRIBE, images)]
        r = vb.chat(a.url, a.model, msgs, 160)
        r["t_start"] = r["t0"]
        row = rec.add(f"vision-{count}-fresh", r)
        if not r["error"] and not r["content"].strip():
            row["content_error"] = "empty reply"
        if not r["error"]:
            msgs += [{"role": "assistant", "content": r["content"]}, vb.user_msg(vb.FOLLOW_UP)]
            r2 = vb.chat(a.url, a.model, msgs, 120)
            r2["t_start"] = r2["t0"]
            row2 = rec.add(f"vision-{count}-repeat", r2)
            if not r2["error"] and not r2["content"].strip():
                row2["content_error"] = "empty reply"
            elif not r2["error"] and not r2["cached_tokens"]:
                row2["content_error"] = "second turn had no cached prompt tokens"
        n += 1


def burst_worker(a, rec, corpus, counter, salt, stop, t0):
    stop.wait(max(0.0, t0 + a.burst_at - time.time()))
    if stop.is_set():
        return
    sessions = [CodeSession(f"burst{i}", a.burst_k, corpus, counter, salt) for i in range(6)]
    print(f"  t={time.time() - t0:7.1f}s burst: 6 sessions of {[s.tokens for s in sessions]} tokens", flush=True)

    def one(s):
        s.ask(a, a.url, rec, "burst-cold", 150)
        s.ask(a, a.url, rec, "burst-warm", 150)
    ts = [threading.Thread(target=one, args=(s,), daemon=True) for s in sessions]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def gpu_sample():
    q = "memory.used,memory.free,temperature.gpu,power.draw,ecc.errors.uncorrected.volatile.total," \
        "ecc.errors.corrected.volatile.total"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        rows = []
        for ln in out.strip().splitlines():
            v = [x.strip() for x in ln.split(",")]
            rows.append({"used_mib": int(v[0]), "free_mib": int(v[1]), "temp_c": float(v[2]), "power_w": float(v[3]),
                         "ecc_uncorrected_volatile": int(v[4]), "ecc_corrected_volatile": int(v[5])})
        return rows
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return []


def sampler(a, series, stop, t0):
    while not stop.is_set():
        m = bc.scrape(a.url)
        series.append({"t": round(time.time() - t0, 1), "gpus": gpu_sample(),
                       "running": m.get("vllm:num_requests_running"), "waiting": m.get("vllm:num_requests_waiting"),
                       "kv_usage": m.get("vllm:kv_cache_usage_perc"),
                       "cpu_kv_usage": m.get("vllm:kv_offload_cpu_cache_usage_perc"),
                       "engine_health": health(a.url), "router_health": health(a.router)})
        stop.wait(10.0)


def health(base):
    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except OSError:
        return None


def container_state(name):
    p = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}} {{.RestartCount}} {{.Id}}", name],
                       capture_output=True, text=True)
    v = p.stdout.split()
    return {"started_at": v[0], "restart_count": int(v[1]), "id": v[2][:12]} if len(v) == 3 else {"error": p.stderr[:200]}


def log_scan(name):
    p = subprocess.run(["docker", "logs", name], capture_output=True, text=True, errors="replace")
    lines = (p.stdout + p.stderr).splitlines()
    bad = [ln[:300] for ln in lines if any(b in ln for b in LOG_BAD)]
    return {"lines_since_boot": len(lines), "bad_lines": len(bad), "first_bad": bad[:20]}


def summarize(rows, minutes, bucket_s=300):
    def stats(rs):
        tt = sorted(r["ttft_s"] for r in rs if r["ttft_s"] is not None)
        return {"requests": len(rs), "http_errors": sum(bool(r["http_error"]) for r in rs),
                "content_errors": sum(bool(r["content_error"]) for r in rs),
                "completion_tokens": sum(r["completion_tokens"] or 0 for r in rs),
                "ttft_p50_s": bc.pct(tt, 0.50), "ttft_p95_s": bc.pct(tt, 0.95), "ttft_max_s": tt[-1] if tt else None}
    kinds = sorted({r["kind"] for r in rows})
    buckets = []
    for b in range(int(minutes * 60 // bucket_s) + 1):
        rs = [r for r in rows if b * bucket_s <= r["t"] < (b + 1) * bucket_s]
        if not rs:
            continue
        s = stats(rs)
        # Output tokens are credited to the bucket a request started in.
        s.update({"bucket": f"{b * bucket_s // 60}-{(b + 1) * bucket_s // 60} min",
                  "output_tok_s": round(s["completion_tokens"] / bucket_s, 1),
                  "by_kind": {k: stats([r for r in rs if r["kind"] == k]) for k in kinds
                              if any(r["kind"] == k for r in rs)}})
        buckets.append(s)
    return {"total": stats(rows), "by_kind": {k: stats([r for r in rows if r["kind"] == k]) for k in kinds},
            "buckets": buckets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--router", default="http://127.0.0.1:8012")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--container", default="deepseek-hosted")
    ap.add_argument("--minutes", type=float, default=25.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--token-cache", default=None)
    ap.add_argument("--long-k", default="240,290")
    ap.add_argument("--agent-k", default="15,40")
    ap.add_argument("--agent-turns", type=int, default=6)
    ap.add_argument("--cold-k", type=int, default=150)
    ap.add_argument("--cold-first", type=float, default=240.0)
    ap.add_argument("--cold-every", type=float, default=330.0)
    ap.add_argument("--vision-every", type=float, default=80.0)
    ap.add_argument("--burst-at", type=float, default=780.0)
    ap.add_argument("--burst-k", type=int, default=190)
    ap.add_argument("--timeout", type=float, default=1500.0)
    a = ap.parse_args()

    salt = time.strftime("soak-%Y%m%dT%H%M%S", time.gmtime())
    corpus = bc.load_corpus(a.corpus)
    counter = bc.Counter(a.url, a.model, a.token_cache)
    print(f"[soak] {bc.utc()} building sessions (salt {salt})", flush=True)
    longs = [CodeSession(f"long{i}", int(k), corpus, counter, salt) for i, k in enumerate(a.long_k.split(","))]
    counter.save()
    before, boot = bc.scrape(a.url), container_state(a.container)
    kv_tokens = bc.kv_capacity_tokens(a.url)
    t0 = time.time()
    deadline = t0 + a.minutes * 60
    rec, series, stop = Recorder(t0), [], threading.Event()
    print(f"[soak] {bc.utc()} start: {a.minutes} min, long sessions {[s.tokens for s in longs]} tokens, GPU KV "
          f"{kv_tokens} tokens, container {boot}", flush=True)
    samp = threading.Thread(target=sampler, args=(a, series, stop, t0), daemon=True)
    samp.start()
    workers = [threading.Thread(target=long_worker, args=(a, rec, s, stop, deadline), daemon=True) for s in longs]
    workers += [threading.Thread(target=agent_worker, args=(a, rec, corpus, counter, salt, i, int(k), stop, deadline),
                                 daemon=True) for i, k in enumerate(a.agent_k.split(","))]
    workers += [threading.Thread(target=cold_worker, args=(a, rec, corpus, counter, salt, stop, deadline, t0), daemon=True),
                threading.Thread(target=vision_worker, args=(a, rec, salt, stop, deadline, t0), daemon=True),
                threading.Thread(target=burst_worker, args=(a, rec, corpus, counter, salt, stop, t0), daemon=True)]
    for w in workers:
        w.start()
    while time.time() < deadline:
        time.sleep(1.0)
    stop.set()
    grace = time.time() + 240
    for w in workers:
        w.join(max(0.0, grace - time.time()))
    unfinished = sum(w.is_alive() for w in workers)
    t1 = time.time()
    samp.join(15)
    counter.save()
    after, boot_after = bc.scrape(a.url), container_state(a.container)

    gpus = [s["gpus"] for s in series if s["gpus"]]
    n_gpu = len(gpus[0]) if gpus else 0
    gpu_summary = [{"gpu": i,
                    "used_mib_min_max": [min(g[i]["used_mib"] for g in gpus), max(g[i]["used_mib"] for g in gpus)],
                    "used_mib_first_last": [gpus[0][i]["used_mib"], gpus[-1][i]["used_mib"]],
                    "free_mib_min": min(g[i]["free_mib"] for g in gpus),
                    "temp_c_max": max(g[i]["temp_c"] for g in gpus),
                    "power_w_max": max(g[i]["power_w"] for g in gpus),
                    "power_w_mean": round(sum(g[i]["power_w"] for g in gpus) / len(gpus), 1),
                    "ecc_uncorrected_volatile_max": max(g[i]["ecc_uncorrected_volatile"] for g in gpus),
                    "ecc_corrected_volatile_max": max(g[i]["ecc_corrected_volatile"] for g in gpus)}
                   for i in range(n_gpu)]
    summ = summarize(rec.rows, (t1 - t0) / 60)
    logs = log_scan(a.container)
    d = bc.delta(before, after)
    own = summ["total"]["completion_tokens"]
    res = {"label": "overnight-final-soak", "salt": salt, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
           "wall_s": round(t1 - t0, 1), "minutes": a.minutes, "config": vars(a), "gpu_kv_tokens": kv_tokens,
           "long_session_tokens": [s.tokens for s in longs], "container_before": boot, "container_after": boot_after,
           "container_restarted": boot != boot_after, "unfinished_workers": unfinished,
           "summary": summ, "gpu": gpu_summary,
           "health_samples": {"n": len(series),
                              "engine_not_200": sum(s["engine_health"] != 200 for s in series),
                              "router_not_200": sum(s["router_health"] != 200 for s in series)},
           "peaks": {"running": max((s["running"] or 0) for s in series) if series else None,
                     "waiting": max((s["waiting"] or 0) for s in series) if series else None,
                     "kv_usage": max((s["kv_usage"] or 0) for s in series) if series else None,
                     "cpu_kv_usage": max((s["cpu_kv_usage"] or 0) for s in series) if series else None},
           "engine_counters_delta": d,
           "foreign_generation_tokens": int(max(d.get("generation_tokens_total", 0) - own, 0)),
           "log_scan": logs, "requests": rec.rows, "samples": series}
    failed = (summ["total"]["http_errors"] or summ["total"]["content_errors"] or logs["bad_lines"] or unfinished
              or res["container_restarted"] or res["health_samples"]["engine_not_200"]
              or any(g["ecc_uncorrected_volatile_max"] for g in gpu_summary))
    res["verdict"] = "FAIL" if failed else "PASS"
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"[soak] {bc.utc()} done in {res['wall_s']} s: {summ['total']}")
    for b in summ["buckets"]:
        print(f"  bucket {b['bucket']}: {b['requests']} requests, {b['http_errors']} HTTP errors, "
              f"{b['content_errors']} content errors, {b['output_tok_s']} output tok/s, first token p50 "
              f"{b['ttft_p50_s']} s p95 {b['ttft_p95_s']} s")
    for g in gpu_summary:
        print(f"  GPU {g['gpu']}: used {g['used_mib_min_max']} MiB (first/last {g['used_mib_first_last']}), least free "
              f"{g['free_mib_min']} MiB, max {g['temp_c_max']} C, max {g['power_w_max']} W, volatile ECC "
              f"{g['ecc_uncorrected_volatile_max']}/{g['ecc_corrected_volatile_max']}")
    print(f"  peaks {res['peaks']}; KV offload counters: "
          f"{ {k: v for k, v in d.items() if 'kv_offload' in k or 'preempt' in k} }")
    print(f"  container restarted: {res['container_restarted']}; log lines flagged since boot: {logs['bad_lines']}; "
          f"unfinished workers: {unfinished}")
    print(f"[soak] SOAK-VERDICT: {res['verdict']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
