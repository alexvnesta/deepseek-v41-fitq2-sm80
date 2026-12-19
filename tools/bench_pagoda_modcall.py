"""Run the exact Modcall pagoda prompt on live modcall-fitq-18142:
- Run 1 solo (exact c=1 tok/s comparable to Modcall card's 169.0 tok/s claim) at T=0.7
- Runs 2-5 in parallel (c=4) at T=0.7 (same 5 replicates as our A4NX 2.2bpw test)
- Also measures matched 16K & 20.9K cold prefill + scrapes /metrics for DSpark & KV offload stats.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:18142/v1/chat/completions"
METRICS_URL = "http://127.0.0.1:18142/metrics"
MODEL = "deepseek-v41-f2-fitq"

PROMPT = (
    "Create a single-file HTML using Three.js (loaded via CDN with OrbitControls) that renders a detailed "
    "voxel art scene of a traditional 5-story Japanese wooden pagoda surrounded by a few voxel cherry blossom "
    "trees and a stone path, set against a soft pastel blue daytime sky. Build all structures strictly out of "
    "unit cubes/voxels. Pay attention to symmetry, tiered curved roofs, wooden pillars, and warm natural "
    "daylight with soft shadows. Output only the complete HTML code."
)


def run_pagoda(out_dir: Path, idx: int, seed: int, temp: float = 0.7):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": temp,
        "top_p": 0.95,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "reasoning_effort": "high",
        "max_tokens": 65536,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    content, reasoning = [], []
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                de = ch.get("delta", {})
                rc = de.get("reasoning_content") or de.get("reasoning") or ""
                cc = de.get("content") or ""
                if (rc or cc) and first is None:
                    first = time.perf_counter()
                if cc:
                    content.append(cc)
                if rc:
                    reasoning.append(rc)
    t1 = time.perf_counter()
    text = "".join(content)
    m = re.search(r"```(?:html)?\s*(.*?)```", text, re.S)
    html = (m.group(1) if m else text).strip()
    (out_dir / f"pagoda_modcall_r{idx}.html").write_text(html)
    usage = usage or {}
    ct = int(usage.get("completion_tokens", 0))
    rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
    dec_s = (t1 - first) if (first and t1 > first) else 1e-6
    rec = {
        "run": idx,
        "seed": seed,
        "temp": temp,
        "finish_reason": finish,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "content_tokens": ct - rt,
        "html_chars": len(html),
        "ttft_s": round((first - t0) if first else (t1 - t0), 3),
        "total_s": round(t1 - t0, 2),
        "decode_tok_s": round(max(ct - 1, 1) / dec_s, 1),
    }
    print(f"  pagoda r{idx} (T={temp}, seed={seed}): finish={finish} ct={ct} (reason={rt}, html={len(html)}c) "
          f"total={rec['total_s']}s dec={rec['decode_tok_s']} tok/s", flush=True)
    return rec


def prefill_probe(target_tokens: int, salt: str):
    filler = (
        f"[{salt}] Routine telemetry log: pressure nominal, thermal margins within specification across "
        "all storage arrays and optical interconnects; scheduled maintenance completed with zero faults. "
    )
    n = max(100, target_tokens // 26)
    prompt = "".join(f"{i:04d} {filler}" for i in range(n)) + "\nSummarize status in 5 words."
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 32,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                de = ch.get("delta", {})
                if (de.get("content") or de.get("reasoning_content")) and first is None:
                    first = time.perf_counter()
    t1 = time.perf_counter()
    pt = int((usage or {}).get("prompt_tokens", 0))
    cached = int(((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft = (first - t0) if first else (t1 - t0)
    rec = {"target": target_tokens, "prompt_tokens": pt, "cached": cached, "ttft_s": round(ttft, 3),
           "prefill_tok_s": round(pt / max(ttft, 1e-6), 1)}
    print(f"  prefill {pt:6d} tok (cached={cached}): ttft={ttft:.2f}s -> {rec['prefill_tok_s']:.1f} tok/s", flush=True)
    return rec


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time()) % 100000

    print("=== [A] Matched cold prefill probes (16K, 20.9K) ===", flush=True)
    pf = [prefill_probe(10700, f"PF16_{ts}"), prefill_probe(14000, f"PF21_{ts}")]

    print("\n=== [B] Pagoda r1 solo (c=1, T=0.7, reasoning_effort=high) ===", flush=True)
    recs = [run_pagoda(out_dir, 1, seed=101, temp=0.7)]

    print("\n=== [C] Pagoda r2-r5 parallel (c=4, T=0.7, reasoning_effort=high) ===", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_pagoda, out_dir, i, seed=100 + i, temp=0.7) for i in (2, 3, 4, 5)]
        recs.extend(f.result() for f in futs)
    c4_wall = round(time.perf_counter() - t0, 2)
    c4_tok = sum(r["completion_tokens"] for r in recs[1:])
    print(f"  c=4 pagoda wall={c4_wall}s total_tok={c4_tok} agg={c4_tok / max(c4_wall, 1e-6):.1f} tok/s", flush=True)

    # Scrape key vLLM /metrics lines
    metrics = {}
    try:
        raw = urllib.request.urlopen(METRICS_URL, timeout=10).read().decode()
        for line in raw.splitlines():
            if line.startswith("#"):
                continue
            if any(k in line for k in ("spec_decode", "prefix_cache", "offload", "kv_cache_usage")):
                k, _, v = line.rpartition(" ")
                metrics[k] = v
    except Exception as e:
        metrics["error"] = str(e)

    summary = {"prefill": pf, "pagoda": recs, "c4_pagoda_wall_s": c4_wall,
               "c4_pagoda_agg_tok_s": round(c4_tok / max(c4_wall, 1e-6), 1), "metrics": metrics}
    (out_dir / "pagoda_modcall_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nDone ->", out_dir / "pagoda_modcall_summary.json", flush=True)


if __name__ == "__main__":
    main()
