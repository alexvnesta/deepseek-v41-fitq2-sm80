"""Summary of the controlled 300K parity runs (same prompt, same seeds, one cold prefill per arm)."""
import glob, json
R = "results/"
out = {}
for f in sorted(glob.glob(R + "overnight-triage-parity-sw*.json") + glob.glob(R + "overnight-triage-verify-synth300.json")):
    d = json.load(open(f)); rows = []
    for arm in d["arms"]:
        for r in arm["requests"]:
            c = r.get("checks", {})
            rows.append({"seed": r["seed"], "correct": r["correct"],
                         "structured": f"{c.get('structured_score')}/{c.get('structured_max')}",
                         "review_ok": c.get("review_ok"), "review_words": c.get("review_words"),
                         "finish": r["finish_reason"], "out": r["completion_tokens"], "think": r["reasoning_tokens"],
                         "prompt": r["prompt_tokens"], "cached": r["cached_tokens"], "ttft_s": r["ttft_s"],
                         "prefill_tok_s": r["prefill_tok_s"], "decode_tok_s": r["decode_tok_s"],
                         "failed_checks": sorted(k for k, v in c.items() if v is False)[:12],
                         "looped_to_cap": r["finish_reason"] == "length",
                         "think_distinct4_last_quarter": r.get("reasoning_distinct_4gram_last_quarter"),
                         "error": r.get("error")})
    name = f.split("overnight-triage-")[1][:-5]
    out[name] = {"started_utc": d["started_utc"], "salt": d["salt"], "extra_body": d.get("extra_body"),
                 "kv_capacity_tokens": d.get("kv_capacity_tokens"),
                 "fully_correct": sum(r["correct"] for r in rows), "requests_n": len(rows),
                 "structured_fields": sum(int(r["structured"].split("/")[0]) for r in rows if r["structured"][0].isdigit()),
                 "review_ok": sum(bool(r["review_ok"]) for r in rows),
                 "loops": sum(r["looped_to_cap"] for r in rows), "requests": rows}
json.dump(out, open(R + "overnight-triage-parity-summary.json", "w"), indent=1)
for k, v in out.items():
    print(f"{k}: {v['fully_correct']}/{v['requests_n']} fully correct, structured {v['structured_fields']}/{19 * v['requests_n']}, "
          f"review ok {v['review_ok']}/{v['requests_n']}, loops {v['loops']}  extra={v['extra_body']}")
    for r in v["requests"]:
        print(f"   seed {r['seed']}: {'PASS' if r['correct'] else 'FAIL'} structured {r['structured']} review_ok={r['review_ok']} "
              f"words={r['review_words']} finish={r['finish']} out={r['out']} think={r['think']} cached={r['cached']} "
              f"ttft={r['ttft_s']}s failed={r['failed_checks']}")
