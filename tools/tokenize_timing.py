#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Time the engine's CPU tokenization of a real-code prompt through /tokenize (stdlib only).

    python3 tokenize_timing.py --corpus vllm035-vo1-py.tgz --sizes 30,150,300 --out tok.json

Builds the same prompt as `realctx_eval.py --task synth` and posts it to /tokenize as chat
messages (chat template + tokenizer, the path a chat request takes) and as plain text. The
wall time includes the JSON upload and the token-id list coming back, so `ids_json_bytes` is
recorded; `count_only_s` repeats the chat-message call once more for a steadier figure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import balance_common as bc  # noqa: E402
import realctx_eval as rc  # noqa: E402


def post(url, body):
    data = json.dumps(body).encode()
    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        raw = r.read()
    dt = time.perf_counter() - t0
    return dt, json.loads(raw)["count"], len(data), len(raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--token-cache", default="")
    ap.add_argument("--sizes", default="30,150,300")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--salt", default="tokenize-timing")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corpus = bc.load_corpus(a.corpus)
    counter = bc.Counter(a.url, a.model, a.token_cache or None)
    res = {"started_utc": bc.utc(), "url": a.url, "arms": []}
    for k in [int(x) for x in a.sizes.split(",") if x]:
        messages = rc.build_synth(corpus, k, a.salt, counter)[0]
        text = "\n\n".join(m["content"] for m in messages)
        chat_runs = [post(a.url + "/tokenize", {"model": a.model, "messages": messages}) for _ in range(a.reps)]
        text_runs = [post(a.url + "/tokenize", {"model": a.model, "prompt": text}) for _ in range(a.reps)]
        tokens = chat_runs[0][1]
        arm = {"target_k": k, "prompt_tokens": tokens, "prompt_chars": len(text), "request_bytes": chat_runs[0][2],
               "ids_json_bytes": chat_runs[0][3],
               "chat_messages_s": [round(r[0], 3) for r in chat_runs],
               "plain_text_s": [round(r[0], 3) for r in text_runs],
               "chat_messages_best_s": round(min(r[0] for r in chat_runs), 3),
               "tokens_per_s_best": round(tokens / min(r[0] for r in chat_runs))}
        res["arms"].append(arm)
        print(f"tokenize {k}K: {tokens} tokens, chat {arm['chat_messages_s']} s, text {arm['plain_text_s']} s, "
              f"{arm['tokens_per_s_best']} tok/s", flush=True)
    counter.save()
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
