"""Which sampling defaults does the server apply when a request omits temperature and top_p?

Runs on the serving host against the engine or the router (stdlib only):

    python3 sampling_default_check.py --url http://127.0.0.1:18141 --out defaults.json

Seeded sampling is reproducible on this engine, so the defaults can be read off by comparing
texts. For each prompt, with the same seed:

    omitted    no temperature, no top_p
    rec        temperature 0.7, top_p 0.95   (Modcall's README recommendation)
    rec_again  the same again                (shows that seeded runs repeat at all)
    stock      temperature 1.0, top_p 1.0    (vLLM's fallback without a generation config)
    greedy     temperature 0, twice          (an explicit value must still win)

Verdict per prompt: "0.7/0.95" if omitted == rec and omitted != stock; "1.0/1.0" if
omitted == stock and omitted != rec; otherwise "unclear" (also when rec != rec_again, which
means another client disturbed the run and the comparison cannot be trusted).
"""
import argparse
import json
import sys
import urllib.request

PROMPTS = [
    "Write six sentences about how a lighthouse keeper spends a winter storm.",
    "Describe, in a short paragraph, an imaginary fruit and what it tastes like.",
    "Tell a very short story about a robot that learns to bake bread.",
    "List eight unusual names for a cat and give a one-line reason for each.",
]


def ask(base, model, prompt, seed, max_tokens, **sampling):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "seed": seed, "reasoning_effort": "none", "stream": False}
    body.update(sampling)
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--attempts", type=int, default=4)
    a = ap.parse_args()
    rows, verdicts = [], []
    for i, prompt in enumerate(PROMPTS):
        seed = a.seed + i
        # Another client's request in the same engine step changes the sampled text, so a
        # set is repeated (up to --attempts) until its control pairs agree.
        for attempt in range(1, a.attempts + 1):
            t = {
                "omitted": ask(a.url, a.model, prompt, seed, a.max_tokens),
                "rec": ask(a.url, a.model, prompt, seed, a.max_tokens, temperature=0.7, top_p=0.95),
                "rec_again": ask(a.url, a.model, prompt, seed, a.max_tokens, temperature=0.7, top_p=0.95),
                "stock": ask(a.url, a.model, prompt, seed, a.max_tokens, temperature=1.0, top_p=1.0),
                "greedy": ask(a.url, a.model, prompt, seed, a.max_tokens, temperature=0.0),
                "greedy_again": ask(a.url, a.model, prompt, seed + 99, a.max_tokens, temperature=0.0),
            }
            # `omitted` is a single sample: when another client's request shared its step it
            # matches neither control, so that set is repeated as well.
            if (t["rec"] == t["rec_again"] and t["greedy"] == t["greedy_again"]
                    and t["omitted"] in (t["rec"], t["stock"])):
                break
        repeatable = t["rec"] == t["rec_again"]
        if repeatable and t["omitted"] == t["rec"] and t["omitted"] != t["stock"]:
            verdict = "0.7/0.95"
        elif repeatable and t["omitted"] == t["stock"] and t["omitted"] != t["rec"]:
            verdict = "1.0/1.0"
        else:
            verdict = "unclear"
        row = {"prompt": prompt, "seed": seed, "verdict": verdict, "seeded_runs_repeat": repeatable,
               "attempts": attempt,
               "omitted_eq_rec": t["omitted"] == t["rec"], "omitted_eq_stock": t["omitted"] == t["stock"],
               "greedy_repeats": t["greedy"] == t["greedy_again"],
               "greedy_differs_from_omitted": t["greedy"] != t["omitted"], "texts": t}
        rows.append(row)
        verdicts.append(verdict)
        print(f"[{i}] default={verdict} repeat={repeatable} omitted==rec:{row['omitted_eq_rec']} "
              f"omitted==stock:{row['omitted_eq_stock']} greedy repeats:{row['greedy_repeats']} "
              f"greedy!=omitted:{row['greedy_differs_from_omitted']}", flush=True)
    clear = sorted({v for v in verdicts if v != "unclear"})
    if len(clear) == 1:
        overall = f"{clear[0]} ({verdicts.count(clear[0])} of {len(verdicts)} prompts; the rest were disturbed)"
        if verdicts.count(clear[0]) == len(verdicts):
            overall = clear[0]
    else:
        overall = "unclear" if not clear else "mixed: " + ",".join(verdicts)
    settled = [r for r in rows if r["greedy_repeats"]]
    res = {"url": a.url, "defaults_applied": overall,
           "explicit_values_respected": bool(settled) and all(r["greedy_differs_from_omitted"] for r in settled),
           "prompts": rows}
    print(json.dumps({k: res[k] for k in ("url", "defaults_applied", "explicit_values_respected")}))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
