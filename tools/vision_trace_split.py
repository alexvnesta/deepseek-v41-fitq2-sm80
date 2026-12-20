#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Split one profiled image request into its stages from a worker's Kineto trace (stdlib only).

    python3 vision_trace_split.py vis4_rank0.pt.trace.json.gz --out vis4-split.json

The session must hold one image request started right after /start_profile (decode_profile.py
--vision N). The vision tower runs once per image, inside the worker step that first prefills that image's
placeholder tokens. For each such step this reports:
  encoder window       first stage upload (a host-to-device copy of at least --min-upload-bytes)
                       to the last GPU event before the language model's first kernel
  uploads              bytes and GPU copy time of the stage uploads, and the CPU time of the
                       `aten::copy_` calls that issue them
  language model part  the rest of the step
The API server's image preprocessing is not in a worker trace; read it from the engine's
`request_render_duration_seconds` counter (vision_bench.py records it).
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_breakdown as pb  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--min-upload-bytes", type=int, default=1 << 20, help="a stage upload is a copy at least this big")
    ap.add_argument("--min-burst-bytes", type=int, default=64 << 20, help="uploads of one tower run add up to at least this")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    with gzip.open(a.trace, "rt") as f:
        ev = json.load(f)["traceEvents"]
    xs = [e for e in ev if e.get("ph") == "X"]
    t0 = min(e["ts"] for e in xs)
    gpu = sorted((e for e in xs if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
    ann = sorted((e for e in xs if e.get("cat") == "user_annotation" and e["name"].startswith("execute_")),
                 key=lambda e: e["ts"])
    # The tower runs once per image, inside the worker step that first prefills that image's
    # placeholder tokens: a burst of stage uploads, the tower's kernels, then the language model.
    starts = [x["ts"] for x in ann]
    bursts = []
    for i, st in enumerate(ann):
        lo, hi = st["ts"], starts[i + 1] if i + 1 < len(ann) else st["ts"] + st["dur"]
        inside = [e for e in gpu if lo <= e["ts"] < hi]
        up = [e for e in inside if e["name"].startswith("Memcpy HtoD") and (e["args"].get("bytes") or 0) >= a.min_upload_bytes]
        if sum(e["args"].get("bytes") or 0 for e in up) < a.min_burst_bytes:
            continue
        enc0 = up[0]["ts"]
        lm0 = next((e["ts"] for e in inside if e["ts"] > up[-1]["ts"] and ("fitq::" in e["name"] or "marlin" in e["name"])), hi)
        enc = [(e["ts"], e["ts"] + e["dur"], e["name"]) for e in inside if enc0 <= e["ts"] < lm0]
        enc1 = max(e[1] for e in enc)
        share, busy = pb.exclusive(enc, enc0, enc1)
        by, names = defaultdict(float), defaultdict(lambda: [0, 0.0])
        for j, w in share.items():
            n = enc[j][2]
            by["stage upload (Memcpy HtoD)" if n.startswith("Memcpy HtoD") else pb.categorize(n)] += w
            names[n][0] += 1; names[n][1] += w
        cpu_copy = [e["dur"] for e in xs if e.get("cat") == "cpu_op" and e["name"] == "aten::copy_"
                    and enc0 - 2e5 <= e["ts"] < lm0 and e["dur"] > 500]
        bursts.append({
            "step": st["name"], "step_ms": round((hi - lo) / 1000, 1),
            "step_start_to_first_upload_ms": round((enc0 - lo) / 1000, 1),
            "encoder_window_ms": round((enc1 - enc0) / 1000, 1), "encoder_gpu_busy_ms": round(busy / 1000, 1),
            "encoder_gpu_idle_ms": round((enc1 - enc0 - busy) / 1000, 1),
            "language_model_part_of_step_ms": round((hi - lm0) / 1000, 1),
            "upload_copies": len(up), "upload_mib": round(sum(e["args"].get("bytes") or 0 for e in up) / 2**20, 1),
            "upload_gpu_copy_ms": round(sum(e["dur"] for e in up) / 1000, 1),
            "cpu_copy_calls_over_0p5ms": len(cpu_copy), "cpu_copy_ms": round(sum(cpu_copy) / 1000, 1),
            "gpu_ms_by_category": {k: round(v / 1000, 2) for k, v in sorted(by.items(), key=lambda kv: -kv[1])[:8]},
            "top_kernels": [{"kernel": pb.short(n, 110), "launches": c, "ms": round(w / 1000, 2)}
                            for n, (c, w) in sorted(names.items(), key=lambda kv: -kv[1][1])[:6]]})
    other = [round(x["dur"] / 1000, 1) for x in ann if "context_0(0)" not in x["name"]
             and x["name"] not in {b["step"] for b in bursts}]
    med = lambda k: round(statistics.median(b[k] for b in bursts), 1) if bursts else None  # noqa: E731
    res = {"trace": Path(a.trace).name, "trace_span_ms": round((max(e["ts"] + e["dur"] for e in xs) - t0) / 1000, 1),
           "first_upload_ms_after_trace_start": round((bursts[0]["step_start_to_first_upload_ms"] * 1000 + next(
               x["ts"] for x in ann if x["name"] == bursts[0]["step"]) - t0) / 1000, 1) if bursts else None,
           "images_encoded": len(bursts),
           "per_image_median": {k: med(k) for k in ("step_ms", "encoder_window_ms", "encoder_gpu_busy_ms", "encoder_gpu_idle_ms",
                                                    "upload_mib", "upload_gpu_copy_ms", "cpu_copy_ms",
                                                    "language_model_part_of_step_ms")},
           "prefill_steps_without_an_image_ms": other, "bursts": bursts}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
