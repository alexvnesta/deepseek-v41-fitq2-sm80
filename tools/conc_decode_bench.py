"""Repeated concurrent decode bench (runs on the serving host, stdlib only).

    python3 conc_decode_bench.py --label sw4-w1 --out results/sw4-w1-c4.json

`sweep_bench.py` measures c=4 once, over 512 tokens per stream; that figure moves by 10%
from run to run. This runs the same four prompts `--reps` times, greedy (T=0, so every
run generates the same text), `--max-tokens` per stream, and reports per repetition the
aggregate tok/s over the wall clock, the aggregate over the decode window only (first
token of the last stream to start, to the first stream to finish, when all streams are
decoding), the engine's ms per draft row, and `foreign_token_share` from the engine-wide
speculative-decoding counters.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_bench import CONC_PROMPT, call, spec_counters, spec_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=800)
    a = ap.parse_args()
    res = {"label": a.label, "conc": a.conc, "max_tokens": a.max_tokens,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reps": []}

    def one(i):
        return call(a.url, a.model, [{"role": "user", "content": f"[stream {i}] {CONC_PROMPT}"}],
                    max_tokens=a.max_tokens, temperature=0.0, top_p=1.0, seed=2000 + i)

    for rep in range(a.reps + 1):  # the first repetition is a warm-up and is not reported
        before = spec_counters(a.url)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.conc) as ex:
            rs = list(ex.map(one, range(a.conc)))
        wall = time.perf_counter() - t0
        spec = spec_summary(before, spec_counters(a.url))
        tokens = sum(r["completion_tokens"] for r in rs)
        decode_tokens = sum(max(r["completion_tokens"] - 1, 1) for r in rs)
        seen = spec.get("num_drafts", 0.0) + spec.get("num_accepted_tokens", 0.0)
        row = {
            "agg_tok_s": round(tokens / wall, 1),
            "sum_stream_decode_tok_s": round(sum(r["decode_tok_s"] for r in rs), 1),
            "wall_s": round(wall, 2),
            "completion_tokens": tokens,
            "tokens_per_step": spec.get("tokens_per_step"),
            "ms_per_draft_row": round(1000.0 * sum(r["decode_s"] for r in rs) / spec["num_drafts"], 2)
            if spec.get("num_drafts") else None,
            "foreign_token_share": round(max(seen - decode_tokens, 0.0) / max(seen, 1.0), 3),
        }
        if rep == 0:
            res["warmup"] = row
            continue
        res["reps"].append(row)
        print(f"[{a.label}] c={a.conc} rep {rep}: {json.dumps(row)}", flush=True)
    clean = [r for r in res["reps"] if r["foreign_token_share"] < 0.05] or res["reps"]
    res["clean_reps"] = len([r for r in res["reps"] if r["foreign_token_share"] < 0.05])
    for key in ("agg_tok_s", "sum_stream_decode_tok_s", "ms_per_draft_row"):
        vals = [r[key] for r in clean if r[key] is not None]
        res["median_" + key] = round(statistics.median(vals), 2) if vals else None
    print(f"[{a.label}] c={a.conc} median over {len(clean)} reps ({res['clean_reps']} clean): "
          f"agg={res['median_agg_tok_s']} tok/s, sum of stream decode rates="
          f"{res['median_sum_stream_decode_tok_s']} tok/s, {res['median_ms_per_draft_row']} ms per draft row",
          flush=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
