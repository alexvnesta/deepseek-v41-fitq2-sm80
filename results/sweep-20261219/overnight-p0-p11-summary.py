import json, glob, sys
R = "results/"
out = {"synth300": {}, "greedy16": {}}
for f in sorted(glob.glob(R + "overnight-p0-p11-synth300-*.json")):
    d = json.load(open(f)); rows = []
    for arm in d["arms"]:
        for r in arm["requests"]:
            c = r.get("checks", {})
            bad = {k: v for k, v in c.items() if v is False}
            rows.append({"seed": r["seed"], "correct": r["correct"], "structured": f"{c.get('structured_score')}/{c.get('structured_max')}",
                         "review_ok": c.get("review_ok"), "review_words": c.get("review_words"), "finish": r["finish_reason"],
                         "out": r["completion_tokens"], "think": r["reasoning_tokens"], "cached": r["cached_tokens"], "ttft_s": r["ttft_s"],
                         "decode_tok_s": r["decode_tok_s"], "failed_checks": sorted(bad)[:12],
                         "think_distinct4_last_quarter": r.get("reasoning_distinct_4gram_last_quarter")})
    out["synth300"][f.split("synth300-")[1][:-5]] = {"extra_body": d.get("extra_body"), "requests": rows}
for f in sorted(glob.glob(R + "overnight-p0-greedy16-*.json")):
    d = json.load(open(f)); rows = []
    for arm in d["arms"]:
        for r in arm["requests"]:
            if r["reasoning_effort"] == "none": continue
            rows.append({"name": r["name"], "correct": r["correct"], "finish": r["finish_reason"], "out": r["completion_tokens"],
                         "looped_to_cap": r["finish_reason"] == "length"})
    out["greedy16"][f.split("greedy16-")[1][:-5]] = rows
json.dump(out, open(R + "overnight-p0-p11-summary.json", "w"), indent=1)
for k, v in out["synth300"].items():
    print(k, v["extra_body"])
    for r in v["requests"]: print("   ", r)
for k, v in out["greedy16"].items():
    print(k, [(r["correct"], r["finish"], r["out"]) for r in v])
