"""Concurrency, inter-token latency and KV saturation suite for the FITQ DeepSeek production engine.

Runs on the serving host against the engine port (stdlib only):

    python3 concurrency_matrix.py --label a --corpus vllm035-vo1-py.tgz --out a-jitter.json \
        --workload jitter --warm-k 150 --cold-k 280
    python3 concurrency_matrix.py --label a --corpus vllm035-vo1-py.tgz --out a-peak.json \
        --workload peak --sizes 290,290,40,40 --extra 290,290,80,80

A session is a pack of real source files (own seeded order and salt, so nothing is shared in the
KV cache) followed by questions. Every question asks which file defines one class or function
that is defined exactly once in that session's files, with the path alone on the first line and
then an explanation of a requested length. The path is checked exactly; the explanation is what
keeps the stream decoding. All requests stream, and the arrival time and running token count of
every chunk are kept: inter-token latency here is the gap between chunks (DSpark emits several
tokens per chunk), reported as p50, p95, p99 and max in milliseconds.

jitter  Two warm sessions decode while a cold prompt arrives.
        1. each warm session is prefilled alone (cold prefill rate on real code)
        2. one warm session decodes alone, then both together: the baseline
        3. both keep decoding in a loop; after a few seconds a cold prompt of --cold-k is sent.
           Chunk gaps and tok/s of the two streams are reported for the time the cold prompt
           was prefilling, next to the baseline, with the cold prompt's own prefill rate.

peak    --sizes sessions are prefilled one after another, then all of them send follow-up
        questions at the same time for --rounds rounds (each round adds a turn to every session).
        With --extra, more sessions are then prefilled so that the tokens held by all sessions
        exceed the GPU KV pool, and every session sends follow-ups at the same time for
        --sat-rounds rounds. Per request: TTFT, cached tokens, decode tok/s, chunk gaps, exact
        answer. Per phase: preemptions, KV loads and stores between GPU, host RAM and NVMe (bytes
        and seconds), prompt tokens by source (computed, GPU cache hit, loaded from RAM or disk),
        peak KV usage, peak GPU memory, requests waiting.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_common as bc  # noqa: E402

DEF_RE = re.compile(r"^(?:class|def) (\w{12,})\b", re.M)
SAMPLING = {"temperature": 0.7, "top_p": 0.95}


class Session:
    def __init__(self, name, k, corpus, counter, salt):
        self.name, self.k = name, k
        head = (f"Repository snapshot {salt}-{name}.\nBelow are source files from one Python repository. "
                "Read them; questions follow after the last file.\n\n")
        paths, _ = bc.pack(corpus, f"conc-{name}", k * 1000, counter, fixed=counter.text(head) + 300)
        seen = {}
        for p in paths:
            for m in DEF_RE.finditer(corpus[p]):
                seen.setdefault(m.group(1), []).append(p)
        uniq = sorted((nm, v[0]) for nm, v in seen.items() if len(v) == 1)
        random.Random(f"{bc.SEED}:conc-q:{name}").shuffle(uniq)
        self.questions, self.qi = uniq, 0
        self.base = head + "".join(bc.render(p, corpus[p]) for p in paths)
        self.history = []          # alternating user / assistant after the first user message
        self.first_user = None
        self.files = len(paths)

    def _question(self, words):
        name, gold = self.questions[self.qi % len(self.questions)]
        self.qi += 1
        q = (f"Which file above defines `{name}`? Put its repository path alone on the first line of your "
             f"reply. Then explain in about {words} words what it is responsible for and how the code around "
             "it uses it.")
        return q, gold

    def ask(self, a, words, max_tokens, grow=True, seed=1):
        """One request on this session. grow=False leaves the history alone (decode loops)."""
        q, gold = self._question(words)
        if self.first_user is None:
            self.first_user = self.base + "\n\n" + q
            msgs = [{"role": "user", "content": self.first_user}]
        else:
            msgs = ([{"role": "user", "content": self.first_user}] + self.history
                    + [{"role": "user", "content": q}])
        r = bc.chat(a.url, a.model, msgs, max_tokens, "none", seed=seed, timeout=a.timeout, **SAMPLING)
        text = r.pop("content")
        r.pop("reasoning")
        lines = [ln.strip().strip("`") for ln in text.strip().splitlines() if ln.strip()]
        r.update({"session": self.name, "size_k": self.k, "gold": gold,
                  "correct": bool(lines) and lines[0].lstrip("./") == gold and not r["error"],
                  "gold_anywhere": gold in text, "first_line": lines[0][:160] if lines else "",
                  "itl": bc.itl([r["events"]])})
        if grow and not r["error"]:
            if len(msgs) > 1:
                self.history.append({"role": "user", "content": q})
            self.history.append({"role": "assistant", "content": text})
        return r


RAW = {}  # phase name -> full request records (with chunk events), for pooled statistics


def brief(r):
    keys = ("session", "size_k", "prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s", "total_s",
            "prefill_tok_s", "decode_tok_s", "finish_reason", "correct", "gold_anywhere", "first_line", "gold",
            "itl", "error", "t_start", "t_first", "t_end", "http_status")
    return {k: r.get(k) for k in keys}


def phase(a, sampler, name, fn, res):
    """Run fn() -> list of request records; attach metric deltas and the host window."""
    before, t0 = bc.scrape(a.url), time.time()
    rows = fn()
    t1, after = time.time(), bc.scrape(a.url)
    d = bc.delta(before, after)
    own_gen = sum(r["completion_tokens"] for r in rows)
    own_prompt = sum(r["prompt_tokens"] for r in rows)
    out = {
        "phase": name, "wall_s": round(t1 - t0, 1), "requests": [brief(r) for r in rows],
        "correct": sum(r["correct"] for r in rows), "of": len(rows), "errors": sum(bool(r["error"]) for r in rows),
        "aggregate_decode_tok_s": round(own_gen / (t1 - t0), 1),
        "foreign_generation_tokens": int(max(d.get("generation_tokens_total", 0) - own_gen, 0)),
        "foreign_prompt_tokens": int(max(d.get("prompt_tokens_total", 0) - own_prompt, 0)),
        "preemptions": d.get("num_preemptions_total", 0),
        "metrics_delta": {k: v for k, v in d.items() if not k.startswith(("spec_decode", "request_", "prefix_cache"))},
        "host": sampler.window(t0, t1),
    }
    res["phases"].append(out)
    RAW[name] = rows
    Path(a.out).write_text(json.dumps(res, indent=2))
    m = out["metrics_delta"]
    print(f"[{a.label}] {name}: {out['correct']}/{out['of']} correct, {out['errors']} errors, wall {out['wall_s']}s, "
          f"aggregate {out['aggregate_decode_tok_s']} tok/s, preemptions {out['preemptions']}, "
          f"kv peak {out['host'].get('kv_usage_peak')}, waiting peak {out['host'].get('waiting_peak')}, "
          f"gpu mem peak {out['host'].get('gpu_mem_peak_mib')}, "
          f"load {m.get('kv_offload_load_bytes_total', 0) / 1e6:.0f} MB in {m.get('kv_offload_load_time_total', 0):.3f}s, "
          f"store {m.get('kv_offload_store_bytes_total', 0) / 1e6:.0f} MB in {m.get('kv_offload_store_time_total', 0):.3f}s, "
          f"fs read {m.get('kv_offload_tiering_read_bytes_total{tier=\"1:fs\"}', 0) / 1e6:.0f} MB, "
          f"by source {json.dumps({k.split('source=')[1].strip(chr(34) + '}'): int(v) for k, v in m.items() if k.startswith('prompt_tokens_by_source') or k.startswith('prompt_tokens_cached_by_source')})}, "
          f"foreign gen {out['foreign_generation_tokens']}", flush=True)
    for r in rows:
        i = r["itl"]
        print(f"[{a.label}]   {r['session']:8s} {r['size_k']:3d}K prompt={r['prompt_tokens']} cached={r['cached_tokens']} "
              f"ttft={r['ttft_s']}s prefill={r['prefill_tok_s']} decode={r['decode_tok_s']} tok/s out={r['completion_tokens']} "
              f"gap p50/p95/max={i.get('gap_p50_ms')}/{i.get('gap_p95_ms')}/{i.get('gap_max_ms')} ms "
              f"{'ok' if r['correct'] else 'WRONG'}" + (f" error={r['error'][:160]}" if r["error"] else "")
              + ("" if r["correct"] or r["error"] else f" first_line={r['first_line']!r} gold={r['gold']}"), flush=True)
    return out


def together(a, sessions, words, max_tokens, seed):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions)) as ex:
        return list(ex.map(lambda s: s.ask(a, words, max_tokens, seed=seed), sessions))


def run_jitter(a, corpus, counter, sampler, res):
    s1 = Session("warm1", a.warm_k, corpus, counter, a.salt)
    s2 = Session("warm2", a.warm_k, corpus, counter, a.salt)
    cold = Session("cold", a.cold_k, corpus, counter, a.salt)
    counter.save()
    phase(a, sampler, "prefill_warm1_alone", lambda: [s1.ask(a, 30, 96)], res)
    phase(a, sampler, "prefill_warm2_alone", lambda: [s2.ask(a, 30, 96)], res)
    solo = phase(a, sampler, "decode_one_stream", lambda: [s1.ask(a, a.words, a.decode_tokens, grow=False)], res)
    pair = phase(a, sampler, "decode_two_streams",
                 lambda: together_nogrow(a, [s1, s2], a.words, a.decode_tokens, 2), res)
    stop, loops, lock = threading.Event(), [], threading.Lock()

    def loop(s):
        n = 0
        while not stop.is_set():
            n += 1
            r = s.ask(a, a.words, a.decode_tokens, grow=False, seed=10 + n)
            with lock:
                loops.append(r)
            if r["error"]:
                break

    def mixed():
        threads = [threading.Thread(target=loop, args=(s,)) for s in (s1, s2)]
        for t in threads:
            t.start()
        time.sleep(a.lead_s)
        c = cold.ask(a, 30, 96)
        stop.set()
        for t in threads:
            t.join()
        return [c] + loops

    mix = phase(a, sampler, "decode_two_streams_during_cold_prefill", mixed, res)
    c = next(r for r in mix["requests"] if r["session"] == "cold")
    lo, hi = c["t_start"], c["t_first"] or c["t_end"]
    summary = {"cold_window_s": round(hi - lo, 1), "cold_prompt_tokens": c["prompt_tokens"],
               "cold_prefill_tok_s_under_load": c["prefill_tok_s"],
               "warm_prefill_tok_s_alone": [p["requests"][0]["prefill_tok_s"] for p in res["phases"][:2]],
               "one_stream": solo["requests"][0]["itl"],
               "two_streams": {r["session"]: r["itl"] for r in pair["requests"]},
               "two_streams_pooled": bc.itl([r["events"] for r in RAW[pair["phase"]]])}
    during, before = {}, {}
    for s in (s1, s2):
        ev = [r["events"] for r in loops if r["session"] == s.name]
        during[s.name] = bc.itl(ev, lo, hi)
        before[s.name] = bc.itl(ev, None, lo)
    ev_all = [r["events"] for r in loops]
    summary.update({
        "before_cold_arrives": before, "during_cold_prefill": during,
        "before_pooled": bc.itl(ev_all, None, lo), "during_pooled": bc.itl(ev_all, lo, hi),
        "after_pooled": bc.itl(ev_all, hi, None),
        # Follow-ups that were sent while the cold prompt was prefilling: time to their first token.
        "warm_followup_ttft_s_during": [r["ttft_s"] for r in loops if lo <= r["t_start"] <= hi],
        "warm_followup_ttft_s_before": [r["ttft_s"] for r in loops if r["t_start"] < lo],
        "host_during": sampler.window(lo, hi)})
    res["jitter"] = summary
    b, d = summary["before_pooled"], summary["during_pooled"]
    print(f"[{a.label}] jitter: cold {c['prompt_tokens']} tokens prefilled in {summary['cold_window_s']}s "
          f"({c['prefill_tok_s']} tok/s under load; warm sessions alone {summary['warm_prefill_tok_s_alone']}). "
          f"Two decoding streams before: {b.get('tok_s')} tok/s pooled, gap p50/p95/max "
          f"{b.get('gap_p50_ms')}/{b.get('gap_p95_ms')}/{b.get('gap_max_ms')} ms; during: {d.get('tok_s')} tok/s pooled, "
          f"gap p50/p95/max {d.get('gap_p50_ms')}/{d.get('gap_p95_ms')}/{d.get('gap_max_ms')} ms, "
          f"tokens per chunk {b.get('tokens_per_chunk')} -> {d.get('tokens_per_chunk')}; follow-up TTFT during "
          f"{summary['warm_followup_ttft_s_during']}", flush=True)


def together_nogrow(a, sessions, words, max_tokens, seed):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(sessions)) as ex:
        return list(ex.map(lambda s: s.ask(a, words, max_tokens, grow=False, seed=seed), sessions))


def run_peak(a, corpus, counter, sampler, res):
    sizes = [int(x) for x in a.sizes.split(",") if x]
    extra = [int(x) for x in a.extra.split(",") if x]
    cap = res["kv_capacity_tokens"] or 0

    def make(tag, ks):
        out = []
        for i, k in enumerate(ks):
            out.append(Session(f"{tag}{i + 1}-{k}k", k, corpus, counter, a.salt))
        counter.save()
        return out

    def held(group):
        return sum(r for r in group)

    sessions = make("s", sizes)
    tokens = {}
    for s in sessions:
        p = phase(a, sampler, f"prefill_{s.name}", lambda s=s: [s.ask(a, 30, 96)], res)
        tokens[s.name] = p["requests"][0]["prompt_tokens"]
    res["fit"] = {"sessions": dict(tokens), "tokens_held": held(tokens.values()),
                  "share_of_gpu_kv": round(held(tokens.values()) / cap, 3) if cap else None}
    for rnd in range(1, a.rounds + 1):
        phase(a, sampler, f"fit_round{rnd}_all_{len(sessions)}_together",
              lambda rnd=rnd: together(a, sessions, a.words, a.decode_tokens, rnd), res)
    if extra:
        more = make("x", extra)
        for s in more:
            p = phase(a, sampler, f"prefill_{s.name}", lambda s=s: [s.ask(a, 30, 96)], res)
            tokens[s.name] = p["requests"][0]["prompt_tokens"]
        sessions += more
        res["saturated"] = {"sessions": dict(tokens), "tokens_held": held(tokens.values()),
                            "share_of_gpu_kv": round(held(tokens.values()) / cap, 3) if cap else None}
        print(f"[{a.label}] saturation: {len(sessions)} sessions hold {held(tokens.values())} tokens, "
              f"{res['saturated']['share_of_gpu_kv']} of the GPU KV pool ({cap})", flush=True)
        for rnd in range(1, a.sat_rounds + 1):
            phase(a, sampler, f"saturated_round{rnd}_all_{len(sessions)}_together",
                  lambda rnd=rnd: together(a, sessions, a.words, a.decode_tokens, 100 + rnd), res)
        # The two oldest large sessions, one at a time, after everything else has run.
        for s in sessions[:2]:
            phase(a, sampler, f"after_saturation_{s.name}_alone", lambda s=s: [s.ask(a, a.words, a.decode_tokens, seed=200)], res)


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--container", default="deepseek-hosted")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True, help="source tree: a directory or a .tgz")
    ap.add_argument("--workload", required=True, choices=["jitter", "peak"])
    ap.add_argument("--warm-k", type=int, default=150)
    ap.add_argument("--cold-k", type=int, default=280)
    ap.add_argument("--lead-s", type=float, default=8.0, help="jitter: decode this long before the cold prompt")
    ap.add_argument("--sizes", default="290,290,40,40")
    ap.add_argument("--extra", default="", help="peak: sessions added to push past the GPU KV pool")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--sat-rounds", type=int, default=2)
    ap.add_argument("--words", type=int, default=300, help="length asked of each explanation")
    ap.add_argument("--decode-tokens", type=int, default=520, help="max_tokens of each follow-up")
    ap.add_argument("--salt", default="")
    ap.add_argument("--token-cache", default="")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    a.salt = a.salt or f"{a.label}-{int(time.time())}"
    since = bc.utc()
    corpus = bc.load_corpus(a.corpus)
    counter = bc.Counter(a.url, a.model, a.token_cache or None)
    res = {"label": a.label, "workload": a.workload, "started_utc": since, "url": a.url, "salt": a.salt,
           "max_model_len": bc.max_model_len(a.url, a.model), "kv_capacity_tokens": bc.kv_capacity_tokens(a.url),
           "args": {k: v for k, v in vars(a).items()}, "phases": []}
    sampler = bc.Sampler(a.url, a.container).start()
    try:
        (run_jitter if a.workload == "jitter" else run_peak)(a, corpus, counter, sampler, res)
    finally:
        sampler.stop()
        res["log_errors"] = bc.log_errors(a.container, since)
        res["finished_utc"] = bc.utc()
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(f"[{a.label}] log errors: {res['log_errors']}; saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
