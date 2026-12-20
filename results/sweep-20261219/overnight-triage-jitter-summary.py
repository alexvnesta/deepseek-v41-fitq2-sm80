"""Jitter A/B: long-prefill cap 512 (production, two runs) against 768, both with prefill interval 4."""
import json, statistics, sys
R = "results/"
ARMS = [("lp512 sprint 03:48", "opt-sw3-jitter.json"), ("lp512 tonight", "overnight-triage-jitter-base.json"),
        ("lp768 run 1", "overnight-triage-jitter-lp768.json"), ("lp768 run 2", "overnight-triage-jitter-lp768-b.json")]
out = {}
for name, f in ARMS:
    try:
        d = json.load(open(R + f))
    except FileNotFoundError:
        continue
    j = d["jitter"]; t = sorted(j["warm_followup_ttft_s_during"]); dp, bp = j["during_pooled"], j["before_pooled"]
    foreign = sum(p.get("foreign_generation_tokens", 0) for p in d["phases"])
    out[name] = {"file": f, "started_utc": d["started_utc"], "kv_capacity_tokens": d.get("kv_capacity_tokens"),
                 "cold_prefill_s": j["cold_window_s"], "cold_tok_s_under_load": j["cold_prefill_tok_s_under_load"],
                 "warm_prefill_tok_s_alone": j["warm_prefill_tok_s_alone"],
                 "one_stream_tok_s": j["one_stream"]["tok_s"], "one_stream_gap_p50_ms": j["one_stream"]["gap_p50_ms"],
                 "before_tok_s": bp["tok_s"], "before_gap_p50_ms": bp["gap_p50_ms"],
                 "during_tok_s": dp["tok_s"], "during_gap_p50_ms": dp["gap_p50_ms"], "during_gap_p95_ms": dp["gap_p95_ms"],
                 "during_gap_p99_ms": dp["gap_p99_ms"], "during_gap_max_ms": dp["gap_max_ms"],
                 "followup_ttft_during_n": len(t), "followup_ttft_during_median_s": round(statistics.median(t), 3) if t else None,
                 "followup_ttft_during_max_s": t[-1] if t else None,
                 "foreign_generation_tokens_all_phases": foreign,
                 "errors": sum(p.get("errors", 0) for p in d["phases"]),
                 "correct": f"{sum(p.get('correct', 0) for p in d['phases'])}/{sum(p.get('of', 0) for p in d['phases'])}"}
json.dump(out, open(R + "overnight-triage-jitter-summary.json", "w"), indent=1)
keys = [k for k in next(iter(out.values())) if k not in ("file",)]
for k in keys:
    print(f"{k:38s} " + " | ".join(f"{str(v[k]):>22s}" for v in out.values()))
print(" " * 39 + " | ".join(f"{n:>22s}" for n in out))
