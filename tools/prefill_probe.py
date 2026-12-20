"""Cold-prefill probe: does prefill speed depend on what the tokens are?

Runs on the serving host against the engine port (stdlib only):

    python3 prefill_probe.py --label a --corpus vllm035-vo1-py.tgz --out a-prefill.json \
        --arms repeat:30,prose:30,lowdiv:30,coderep:30,code:30,code:150,code:300

Each arm is one cold request (unique salt on the first line, 8 output tokens, reasoning off),
sent alone. Around it the probe records NVMe reads on the Engram partition and on the KV L3
disk, CPU time of the engine container, GPU utilization, and the engine's own prefill and queue
time for the request.

  repeat    one telemetry sentence repeated with a running counter (tools/bench_tier3.py)
  prose     seeded station-log sentences that never repeat (tools/longctx_eval.py)
  lowdiv    random order of a 200-word vocabulary: no repeated n-grams, few distinct tokens
  coderep   one real source file of about 2K tokens repeated: normal token diversity, n-grams repeat
  code      real source files, packed to the size
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_common as bc  # noqa: E402
from bench_tier3 import make_niah_prompt  # noqa: E402
from longctx_eval import ADJ, DONE, GEAR, PLACE, ROLE, STUFF, paragraph  # noqa: E402

Q = "\n\nQuestion: reply with the single word READY."
TAG = ""  # --stream-tag: a different tag packs different files, so their Engram rows are not yet in the page cache


def build(kind, k, salt, corpus, counter):
    target = k * 1000
    head = f"Probe {salt}.\n"
    if kind == "repeat":
        return head + make_niah_prompt(target, salt=salt)
    if kind == "prose":
        parts, total, i = [], 0, 0
        while total < target:
            p = paragraph(f"probe-{k}", i)
            parts.append(p)
            total += len(p) / 4.4  # trimmed to the token target below
            i += 1
        return _fit(head, parts, "\n\n", target, counter)
    if kind == "lowdiv":
        rng = random.Random(f"{bc.SEED}:lowdiv:{k}")
        vocab = sorted({w for group in (ADJ, GEAR, PLACE, ROLE, DONE, STUFF) for x in group
                        for w in x.split() if w.isalpha() and len(w) > 3})[:200]
        parts = [" ".join(rng.choice(vocab) for _ in range(60)) for _ in range(int(target / 55))]
        return _fit(head, parts, "\n", target, counter)
    if kind == "coderep":
        rng = random.Random(f"{bc.SEED}:coderep")
        path = rng.choice(sorted(p for p, t in corpus.items() if 7000 <= len(t) <= 9000))
        block = bc.render(path, corpus[path])
        return _fit(head, [block] * (2 + target // max(counter.text(block), 1)), "", target, counter)
    if kind == "code":
        paths, _ = bc.pack(corpus, f"probe-code-{k}{TAG}", target, counter, fixed=counter.text(head + Q) + 12)
        return head + "".join(bc.render(p, corpus[p]) for p in paths) + Q
    raise SystemExit(f"unknown arm kind {kind}")


def _fit(head, parts, sep, target, counter):
    """Drop parts from the end until the prompt is at most `target` tokens."""
    per = max(counter.text(sep.join(parts[:20])) / 20, 1.0)
    n = min(len(parts), int((target - counter.text(head + Q) - 12) / per))
    while n > 1 and counter.text(head + sep.join(parts[:n]) + Q) + 12 > target:
        n -= max(1, n // 200)
    return head + sep.join(parts[:n]) + Q


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--arms", default="repeat:30,prose:30,lowdiv:30,coderep:30,code:30,code:150,code:300")
    ap.add_argument("--token-cache", default="")
    ap.add_argument("--stream-tag", default="", help="vary the files of the code arms")
    a = ap.parse_args()
    global TAG
    TAG = a.stream_tag
    corpus = bc.load_corpus(a.corpus)
    counter = bc.Counter(a.url, a.model, a.token_cache or None)
    max_len = bc.max_model_len(a.url, a.model)
    res = {"label": a.label, "started_utc": bc.utc(), "max_model_len": max_len,
           "kv_capacity_tokens": bc.kv_capacity_tokens(a.url), "arms": []}
    sampler = bc.Sampler(a.url).start()
    res["devices"] = sampler.devs
    for n, arm in enumerate(a.arms.split(",")):
        kind, k = arm.split(":")
        k = int(k)
        if k * 1000 + 64 > max_len:
            print(f"[{a.label}] {arm}: skipped, does not fit {max_len}", flush=True)
            continue
        salt = f"{a.label}-{kind}{k}-{int(time.time())}-{n}"
        prompt = build(kind, k, salt, corpus, counter)
        counter.save()
        chars = len(prompt)
        time.sleep(3)
        before = bc.scrape(a.url)
        r = bc.chat(a.url, a.model, [{"role": "user", "content": prompt}], 8, temperature=0.0, top_p=1.0)
        after = bc.scrape(a.url)
        d = bc.delta(before, after)
        w = sampler.window(r["t_start"], r["t_first"] or r["t_end"])
        own = r["prompt_tokens"]
        row = {
            "arm": arm, "kind": kind, "prompt_tokens": own, "cached_tokens": r["cached_tokens"],
            "chars_per_token": round(chars / own, 2) if own else None,
            "ttft_s": r["ttft_s"], "prefill_tok_s": r["prefill_tok_s"],
            "engine_prefill_s": d.get("request_prefill_time_seconds_sum"),
            "engine_queue_s": d.get("request_queue_time_seconds_sum"),
            "engine_prefill_tok_s": round((own - r["cached_tokens"]) / d["request_prefill_time_seconds_sum"], 1)
            if d.get("request_prefill_time_seconds_sum") else None,
            "foreign_prompt_tokens": int(max(d.get("prompt_tokens_total", 0) - own, 0)),
            "foreign_generation_tokens": int(max(d.get("generation_tokens_total", 0) - r["completion_tokens"], 0)),
            "host": w, "error": r["error"],
            "kv_offload": {k2: v for k2, v in d.items() if k2.startswith("kv_offload") and "size" not in k2},
        }
        res["arms"].append(row)
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(f"[{a.label}] {arm:11s} prompt={own} cached={r['cached_tokens']} chars/tok={row['chars_per_token']} "
              f"ttft={r['ttft_s']}s prefill={r['prefill_tok_s']} tok/s engine_prefill={row['engine_prefill_tok_s']} tok/s "
              f"queue={row['engine_queue_s']} engram_rd={w.get('engram_read_iops')} iops/{w.get('engram_read_mb_s')} MB/s "
              f"l3_wr={w.get('kv_l3_write_mb_s')} MB/s cpu={w.get('container_cpu_cores')} cores "
              f"gpu={w.get('gpu_util_mean')} foreign_gen={row['foreign_generation_tokens']}"
              + (f" error={r['error'][:200]}" if r["error"] else ""), flush=True)
    sampler.stop()
    res["finished_utc"] = bc.utc()
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
