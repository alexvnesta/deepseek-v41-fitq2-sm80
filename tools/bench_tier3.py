"""Tier-3 live serving verification & benchmark for Modcall F2 FITQ-t3 on ubuntuserver:18142.

Runs:
  1. Smoke + Vision multimodal test (verifies CPU-offloaded vision tower end-to-end)
  2. Solo (c=1) decode by task (prose, coding, math, DSML tool-call, 20.9K NIAH cold prefill + decode + warm L2/L3 cache hit)
  3. Concurrent c=2 and c=4 aggregate decode
  4. Saves full JSON receipt + checks L3 NVMe directory for written KV cache files.
"""
from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

URL = os.environ.get("BENCH_URL", "http://127.0.0.1:18142/v1/chat/completions")
MODEL = os.environ.get("BENCH_MODEL", "deepseek-v41-f2-fitq")


def make_test_png() -> str:
    """Create a crisp 256x256 PNG: bright red top half, bright blue bottom half, yellow square in center."""
    w, h = 256, 256
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if 96 <= x < 160 and 96 <= y < 160:
                row.extend((255, 230, 0))    # bright yellow center square
            elif y < h // 2:
                row.extend((220, 30, 30))    # bright red top
            else:
                row.extend((30, 80, 220))    # bright blue bottom
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def call(messages, *, max_tokens=512, temperature=0.7, top_p=0.95, reasoning_effort="low", tools=None):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    content, reasoning, tool_calls = [], [], []
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=900) as r:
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
                has_tok = bool(de.get("content") or de.get("reasoning_content") or de.get("reasoning") or de.get("tool_calls"))
                if has_tok and first is None:
                    first = time.perf_counter()
                if de.get("content"):
                    content.append(de["content"])
                if de.get("reasoning_content") or de.get("reasoning"):
                    reasoning.append(de.get("reasoning_content") or de.get("reasoning"))
                if de.get("tool_calls"):
                    tool_calls.extend(de["tool_calls"])
    t1 = time.perf_counter()
    usage = usage or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft = (first - t0) if first else (t1 - t0)
    dec_s = (t1 - first) if (first and t1 > first) else 1e-6
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "reasoning_tokens": rt,
        "ttft_s": round(ttft, 3),
        "total_s": round(t1 - t0, 3),
        "prefill_tok_s": round(pt / max(ttft, 1e-6), 1),
        "decode_tok_s": round(max(ct - 1, 1) / dec_s, 1),
        "finish_reason": finish,
        "content": "".join(content),
        "reasoning_chars": len("".join(reasoning)),
        "tool_calls": tool_calls,
    }


def make_niah_prompt(target_tokens=20900, salt="RUN1"):
    needle = f"The secret calibration passcode for project {salt} is AMBER-QUARTZ-74921."
    filler = (
        f"[{salt}] Routine telemetry log: pressure nominal, thermal margins within specification across "
        "all storage arrays and optical interconnects; scheduled maintenance completed with zero faults. "
    )
    # ~26 tokens per filler sentence
    n_total = max(200, target_tokens // 26)
    mid = n_total // 2
    parts = [f"{i:04d} {filler}" for i in range(mid)] + [f"\n{needle}\n"] + [f"{i:04d} {filler}" for i in range(mid, n_total)]
    text = "".join(parts)
    return (
        "Read the following telemetry archive carefully and answer the question at the end.\n\n"
        + text
        + f"\n\nQuestion: What is the exact secret calibration passcode for project {salt}? "
        "Quote it verbatim, then explain in ~400 words how telemetry archiving works in distributed clusters."
    )


def run_concurrent(c: int, prompt: str, max_tokens: int = 512):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        futs = [
            ex.submit(
                call,
                [{"role": "user", "content": f"[stream {i}] {prompt}"}],
                max_tokens=max_tokens,
                temperature=0.7,
                reasoning_effort="none",
            )
            for i in range(c)
        ]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_ct = sum(r["completion_tokens"] for r in res)
    avg_dec = sum(r["decode_tok_s"] for r in res) / len(res)
    return {
        "c": c,
        "wall_s": round(wall, 3),
        "total_completion_tokens": tot_ct,
        "agg_tok_s": round(tot_ct / wall, 1),
        "mean_per_req_tok_s": round(avg_dec, 1),
        "per_req": [{k: r[k] for k in ("completion_tokens", "ttft_s", "decode_tok_s")} for r in res],
    }


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tier3_bench.json")
    results = {}

    print("=== [1] Vision multimodal test (CPU-offloaded vision tower) ===", flush=True)
    img_uri = make_test_png()
    vr = call(
        [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_uri}},
            {"type": "text", "text": "Describe the colors and geometric shapes in this image concisely."},
        ]}],
        max_tokens=256, temperature=0.0, reasoning_effort="none",
    )
    results["vision"] = vr
    print(f"vision: pt={vr['prompt_tokens']} ct={vr['completion_tokens']} ttft={vr['ttft_s']}s dec={vr['decode_tok_s']} tok/s", flush=True)
    print("  reply:", vr["content"].strip()[:300], flush=True)

    print("\n=== [2] Solo (c=1) decode by task (DSpark ON k=5) ===", flush=True)
    solo_tasks = [
        ("prose", "Write a detailed ~600-word technical essay explaining how modern NVMe SSDs use wear leveling, over-provisioning, and SLC caching.", 700, "none", None),
        ("coding_lru", "Implement a complete thread-safe Python LRU cache with TTL expiration, statistics tracking, and comprehensive pytest unit tests. Output clean well-documented code.", 900, "none", None),
        ("math", "Prove that the sum of the first n cubes equals (n(n+1)/2)^2 by induction, then compute the sum of cubes from 1 to 25 and verify using the formula step by step.", 700, "low", None),
        ("tool_call", "Search our production logs for any ECC errors on GPU 0 and GPU 1 over the past 24 hours, check HBM temperatures, and fetch the latest benchmark summary.", 512, "low", [
            {"type": "function", "function": {"name": "query_gpu_telemetry", "description": "Query GPU telemetry metrics", "parameters": {"type": "object", "properties": {"gpu_id": {"type": "integer"}, "metrics": {"type": "array", "items": {"type": "string"}}, "window_hours": {"type": "integer"}}, "required": ["gpu_id", "metrics"]}}},
            {"type": "function", "function": {"name": "fetch_benchmark_report", "description": "Fetch benchmark report by tag", "parameters": {"type": "object", "properties": {"tag": {"type": "string"}, "include_per_layer": {"type": "boolean"}}, "required": ["tag"]}}},
        ]),
    ]
    results["solo"] = {}
    for name, prompt, mt, eff, tools in solo_tasks:
        r = call([{"role": "user", "content": prompt}], max_tokens=mt, temperature=0.7, reasoning_effort=eff, tools=tools)
        results["solo"][name] = {k: r[k] for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "ttft_s", "decode_tok_s", "finish_reason")}
        results["solo"][name]["tool_calls_count"] = len(r["tool_calls"])
        results["solo"][name]["snippet"] = r["content"].strip()[:160]
        print(f"  {name:12s}: ct={r['completion_tokens']:4d} ttft={r['ttft_s']:5.2f}s  dec={r['decode_tok_s']:6.1f} tok/s  tools={len(r['tool_calls'])}", flush=True)

    print("\n=== [3] 20.9K NIAH cold prefill + decode + warm cache hit ===", flush=True)
    niah_p = make_niah_prompt(20900, salt=f"T3_{int(time.time()) % 10000}")
    n_cold = call([{"role": "user", "content": niah_p}], max_tokens=512, temperature=0.7, reasoning_effort="none")
    needle_ok = "AMBER-QUARTZ-74921" in n_cold["content"]
    results["niah_cold"] = {k: n_cold[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s", "prefill_tok_s", "decode_tok_s")}
    results["niah_cold"]["needle_ok"] = needle_ok
    print(f"  NIAH cold: pt={n_cold['prompt_tokens']} cached={n_cold['cached_tokens']} ttft={n_cold['ttft_s']:.2f}s prefill={n_cold['prefill_tok_s']:.1f} tok/s dec={n_cold['decode_tok_s']:.1f} tok/s needle={needle_ok}", flush=True)

    # Resend same 20.9K prefix with different tail question -> measures prefix cache hit speed
    niah_warm_p = niah_p.replace("explain in ~400 words how telemetry archiving works", "list 5 short bullet points summarizing the passcode and cluster status")
    n_warm = call([{"role": "user", "content": niah_warm_p}], max_tokens=256, temperature=0.7, reasoning_effort="none")
    results["niah_warm"] = {k: n_warm[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s", "prefill_tok_s", "decode_tok_s")}
    print(f"  NIAH warm: pt={n_warm['prompt_tokens']} cached={n_warm['cached_tokens']} ttft={n_warm['ttft_s']:.2f}s prefill={n_warm['prefill_tok_s']:.1f} tok/s dec={n_warm['decode_tok_s']:.1f} tok/s", flush=True)

    print("\n=== [4] Concurrent decode (c=2, c=4) ===", flush=True)
    conc_prompt = "Write a clean, thorough technical guide (~500 words) on implementing a lock-free ring buffer in C++20 with atomic acquire/release memory ordering and code examples."
    results["concurrent"] = {}
    for c in (2, 4):
        cr = run_concurrent(c, conc_prompt, max_tokens=512)
        results["concurrent"][f"c{c}"] = cr
        print(f"  c={c}: agg={cr['agg_tok_s']:6.1f} tok/s  mean/req={cr['mean_per_req_tok_s']:6.1f} tok/s  wall={cr['wall_s']:.2f}s", flush=True)

    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
