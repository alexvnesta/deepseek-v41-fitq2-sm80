"""Memory-pressure check for a KV-reclaim window of the FITQ DeepSeek production stack.

Runs on the serving host against the engine port (stdlib only, Python 3.8+):

    python3 sweep_stress.py --label w3-stress --out w3-stress.json

A KV-reclaim candidate hands transient-activation headroom to the KV pool, so the
question is whether the largest real batches still fit. This drives the worst case
the launcher allows: one very long cold prefill (about 170K real tokens, full
--max-num-batched-tokens chunks against a deep context) while seven other streams
prefill ~11K tokens each and then decode, i.e. --max-num-seqs 8 in flight, followed
by one image request. GPU memory is sampled once a second throughout.

Pass criteria (reported, not enforced): every request finishes with text, the needle
is quoted from the long prompt, the container log shows no CUDA OOM or traceback, and
both GPUs keep free memory.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_tier3 import make_niah_prompt, make_test_png  # noqa: E402
from sweep_bench import call  # noqa: E402


def gpu_mem():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().splitlines()
    return [tuple(int(x) for x in ln.split(",")) for ln in out if ln.strip()]


def log_errors(container, since):
    p = subprocess.run(["docker", "logs", "--since", since, container],
                       capture_output=True, text=True, errors="replace")
    bad = ("CUDA out of memory", "OutOfMemory", "Traceback", "EngineDeadError", "CUDA error")
    return [ln[:300] for ln in (p.stdout + p.stderr).splitlines() if any(b in ln for b in bad)][:20]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18141")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--container", default="deepseek-hosted")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-tokens", type=int, default=120000)
    ap.add_argument("--side-tokens", type=int, default=8000)
    ap.add_argument("--side-streams", type=int, default=7)
    a = ap.parse_args()

    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    salt = f"ST{int(time.time()) % 100000}"
    samples, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            samples.append(gpu_mem())
            stop.wait(1.0)

    def ask(prompt, **kw):
        try:
            r = call(a.url, a.model, [{"role": "user", "content": prompt}], **kw)
            r["ok"] = bool(r["content"].strip())
        except Exception as exc:  # report the failure; the caller judges the window
            r = {"ok": False, "error": repr(exc)[:300], "content": ""}
        return r

    idle = gpu_mem()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.side_streams + 1) as ex:
        long_f = ex.submit(ask, make_niah_prompt(a.long_tokens, salt=salt + "L"), max_tokens=400)
        side_f = [ex.submit(ask, make_niah_prompt(a.side_tokens, salt=f"{salt}S{i}"),
                            max_tokens=600, seed=3000 + i) for i in range(a.side_streams)]
        long_r = long_f.result()
        side_r = [f.result() for f in side_f]
    wall = time.perf_counter() - t0
    try:
        v = call(a.url, a.model, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": make_test_png()}},
            {"type": "text", "text": "Describe the colors and geometric shapes in this image concisely."},
        ]}], max_tokens=96, temperature=0.0)
        vision_ok = bool(v["content"].strip())
    except Exception as exc:
        vision_ok = False
        print(f"[{a.label}] vision failed: {exc!r}", flush=True)
    stop.set()
    th.join(timeout=5)

    n_gpu = len(idle)
    peak = [max(s[i][0] for s in samples if len(s) == n_gpu) for i in range(n_gpu)]
    keys = ("ok", "prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s",
            "prefill_tok_s", "decode_tok_s", "finish_reason", "error")
    res = {
        "label": a.label, "started_utc": since, "wall_s": round(wall, 1),
        "long": {k: long_r[k] for k in keys if k in long_r},
        "long_needle_ok": "AMBER-QUARTZ-74921" in long_r["content"],
        "side": [{k: r[k] for k in keys if k in r} for r in side_r],
        "all_ok": bool(long_r["ok"] and all(r["ok"] for r in side_r) and vision_ok),
        "vision_ok": vision_ok,
        "gpu_mem_mib_idle_used": [u for u, _ in idle],
        "gpu_mem_mib_peak_used": peak,
        "gpu_mem_mib_min_free": [idle[i][1] - peak[i] for i in range(n_gpu)],
        "log_errors": log_errors(a.container, since),
    }
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("label", "wall_s", "long", "long_needle_ok", "all_ok",
                                           "vision_ok", "gpu_mem_mib_idle_used",
                                           "gpu_mem_mib_peak_used", "gpu_mem_mib_min_free",
                                           "log_errors")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
