"""Summarize one boot of the deepseek-hosted container from its docker log.

Runs on the serving host (stdlib only, Python 3.8+):

    python3 boot_report.py [--container deepseek-hosted] [--out boot.json]

Reports wall-clock phases (weights, FITQ packing, engine init, total to ready),
GPU KV tokens, the post-warmup memory line of each TP rank, kernels that were
JIT-compiled during inference, and volatile ECC counters from nvidia-smi.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess

# `docker logs -t` prefixes every line with an RFC 3339 timestamp (UTC).
TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?Z ")


def ts(line):
    m = TS.match(line)
    return dt.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S") if m else None


def first(lines, needle):
    for line in lines:
        if needle in line:
            return line
    return None


def last(lines, needle):
    hit = None
    for line in lines:
        if needle in line:
            hit = line
    return hit


def secs(a, b):
    ta, tb = (ts(a) if a else None), (ts(b) if b else None)
    return (tb - ta).total_seconds() if ta and tb else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", default="deepseek-hosted")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    p = subprocess.run(["docker", "logs", "-t", a.container], capture_output=True, text=True,
                       errors="replace")
    lines = sorted(ln for ln in (p.stdout + p.stderr).splitlines()
                   if TS.match(ln) and "POST /v1" not in ln and "GET /" not in ln)

    start = lines[0] if lines else None
    fitq_loaded = first(lines, "Loaded DeepSeek-V4.1 FITQ CUDA extension")
    backends = first(lines, "Backends selected for DeepseekV41ForCausalLM")
    loaded = first(lines, "Model loading took")
    init = first(lines, "init engine (profile, create kv cache, warmup model) took")
    ready = first(lines, "Application startup complete")
    kv = first(lines, "GPU KV cache size")
    rep = {
        "container_image": subprocess.run(
            ["docker", "inspect", "-f", "{{.Config.Image}}", a.container],
            capture_output=True, text=True).stdout.strip(),
        "start": str(ts(start)) if start else None,
        "ready": str(ts(ready)) if ready else None,
        "boot_total_s": secs(start, ready),
        "to_fitq_ext_loaded_s": secs(start, fitq_loaded),
        "fitq_pack_and_weight_processing_s": secs(fitq_loaded, backends),
        "model_loading_line": loaded.split("] ", 1)[-1] if loaded else None,
        "init_engine_line": init.split("] ", 1)[-1] if init else None,
        "gpu_kv_line": kv.split("] ", 1)[-1] if kv else None,
        "memory_after_warmup": [ln.split("] ", 1)[-1] for ln in lines
                                if "Memory after warmup" in ln],
        "fastpack": [ln.split("] ", 1)[-1] for ln in lines if "FITQ fastpack:" in ln],
        "jit_warmup_finished": [ln.split("] ", 1)[-1] for ln in lines
                                if "JIT kernel warmup finished" in ln],
        "graph_capture": [ln.split("] ", 1)[-1] for ln in lines
                          if "Graph capturing finished" in ln],
        "tilelang_compiles": sum("TileLang begins to compile" in ln for ln in lines),
        "jit_during_inference": sorted({
            m.group(1) for ln in lines
            for m in [re.search(r"JIT compilation during inference: (\S+?)\.", ln)] if m}),
        "errors": [ln[:300] for ln in lines
                   if re.search(r"\bERROR\b|Traceback|CUDA out of memory|OutOfMemory", ln)][:20],
    }
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens", kv or "")
    rep["gpu_kv_tokens"] = int(m.group(1).replace(",", "")) if m else None
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,"
         "ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total",
         "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    rep["nvidia_smi_idx_memused_eccunc_ecccorr"] = smi
    out = json.dumps(rep, indent=2)
    print(out)
    if a.out:
        with open(a.out, "w") as f:
            f.write(out + "\n")


if __name__ == "__main__":
    main()
