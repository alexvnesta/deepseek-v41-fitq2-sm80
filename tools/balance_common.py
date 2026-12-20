"""Shared pieces of the balance evals: realctx_eval.py, concurrency_matrix.py, prefill_probe.py.

Stdlib only (Python 3.8+); runs on the serving host against the engine port.

- load_corpus / pack: real source files (a directory or a .tgz of one) packed to a token target
  in a seeded order, so a named stream always yields the same prompt.
- Counter: token counts from the engine's /tokenize, cached on disk by content hash.
- chat: one streaming chat completion with the arrival time and running token count of every
  SSE chunk, which is what inter-token latency is computed from.
- scrape / delta: the engine's Prometheus counters (preemptions, KV offload, prefix cache).
- Sampler: once a second, GPU memory and utilization, block-device reads and writes, CPU time
  of the engine container, and the engine's KV gauges.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SEED = "balance-v1"
# Names planted by realctx_eval.py; real files that already use them are left out of every pack.
RESERVED = ("SPILL_QUOTA", "spill_window_bounds", "spill_batches", "spill_tier_for",
            "spill_checksum_ok", "effective_spill_quota")


# ------------------------------------------------------------------ corpus

def load_corpus(path, min_bytes=2500, max_bytes=48000):
    """{repository path: text} for the Python files of a source tree (directory or .tgz)."""
    raw = {}
    p = Path(path)
    if p.is_dir():
        for f in sorted(p.rglob("*.py")):
            if min_bytes <= f.stat().st_size <= max_bytes:
                raw[f.relative_to(p).as_posix()] = f.read_bytes()
    else:
        with tarfile.open(p) as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".py") and min_bytes <= m.size <= max_bytes:
                    fh = tf.extractfile(m)
                    if fh is not None:
                        raw[m.name.lstrip("./")] = fh.read()
    files = {}
    for name, data in raw.items():
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if "_pb2" in name or any(r in text for r in RESERVED):
            continue
        if max((len(ln) for ln in text.splitlines()), default=0) > 400:
            continue  # data tables and generated files
        files[name] = text
    if len(files) < 50:
        raise SystemExit(f"corpus {path}: only {len(files)} usable files")
    return files


def render(path, text):
    return f"### FILE: {path}\n{text.rstrip()}\n### END FILE\n\n"


def module_of(path):
    return path[:-3].replace("/", ".").removesuffix(".__init__")


def pack(corpus, stream, target, counter, fixed=0, skip=()):
    """Files in the seeded order of `stream`, added while they fit. Returns (paths, tokens)."""
    rng = random.Random(f"{SEED}:{stream}")
    paths = sorted(corpus)
    rng.shuffle(paths)
    out, total, misses = [], fixed, 0
    for p in paths:
        if p in skip:
            continue
        c = counter.text(render(p, corpus[p]))
        if total + c > target:
            misses += 1
            if target - total < 500 or misses > 60:
                break
            continue
        out.append(p)
        total += c
    return out, total


# ------------------------------------------------------------------ engine access

def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def max_model_len(base, model):
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        return int(next(m for m in json.load(r)["data"] if m["id"] == model)["max_model_len"])


class Counter:
    """Token counts from /tokenize, in chunks, cached on disk by content hash."""

    def __init__(self, base, model, cache_path=None):
        self.base, self.model = base, model
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache, self._overhead, self._lock = {}, {}, threading.Lock()
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text())

    def save(self):
        if self.cache_path:
            with self._lock:
                self.cache_path.write_text(json.dumps(self.cache))

    def text(self, s):
        if not s:
            return 0
        key = hashlib.sha1(s.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        total, pos = 0, 0
        while pos < len(s):
            end = min(len(s), pos + 120_000)
            if end < len(s):
                cut = s.rfind("\n", pos, end)
                end = cut + 1 if cut > pos else end
            with _post(self.base + "/tokenize", {"model": self.model, "prompt": s[pos:end],
                                                 "add_special_tokens": False}, 300) as r:
                total += int(json.load(r)["count"])
            pos = end
        with self._lock:
            self.cache[key] = total
        return total

    def messages(self, msgs):
        roles = tuple(m["role"] for m in msgs)
        if roles not in self._overhead:
            probe = [{"role": r, "content": "x"} for r in roles]
            with _post(self.base + "/tokenize", {"model": self.model, "messages": probe}, 60) as r:
                self._overhead[roles] = int(json.load(r)["count"]) - len(roles) * self.text("x")
        return self._overhead[roles] + sum(self.text(m["content"]) for m in msgs)


def chat(base, model, messages, max_tokens, reasoning_effort="none", temperature=0.7, top_p=0.95,
         seed=0, timeout=3600, extra=None):
    """One streaming request. `events` holds (unix time, completion tokens so far) per chunk.

    `extra` is merged into the request body (for example repetition_penalty and repeat_last_n)."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "reasoning_effort": reasoning_effort}
    body.update(extra or {})
    out = {"error": None, "http_status": 200}
    content, reasoning, usage, finish, events = [], [], {}, None, []
    t0 = time.time()
    try:
        with _post(base + "/v1/chat/completions", body, timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("error"):
                    out["error"] = json.dumps(d["error"])[:600]
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices", []):
                    finish = ch.get("finish_reason") or finish
                    de = ch.get("delta", {})
                    think = de.get("reasoning_content") or de.get("reasoning")
                    if de.get("content") or think:
                        events.append((time.time(), int(usage.get("completion_tokens", 0) or 0)))
                    if de.get("content"):
                        content.append(de["content"])
                    if think:
                        reasoning.append(think)
    except urllib.error.HTTPError as e:
        out["http_status"] = e.code
        out["error"] = e.read().decode("utf-8", "replace")[:600]
    except Exception as e:  # noqa: BLE001 - a dropped stream or a timeout is a result to record
        out["http_status"] = None
        out["error"] = f"{type(e).__name__}: {e}"[:600]
    t1 = time.time()
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    first = events[0][0] if events else None
    ttft = (first - t0) if first else None
    dec_s = (t1 - first) if first else None
    out.update({
        "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct,
        "t_start": round(t0, 3), "t_first": round(first, 3) if first else None, "t_end": round(t1, 3),
        "ttft_s": round(ttft, 3) if ttft else None, "total_s": round(t1 - t0, 3),
        # Uncached prompt tokens over time to first token: queueing is included.
        "prefill_tok_s": round((pt - cached) / ttft, 1) if ttft and pt else None,
        "decode_tok_s": round((ct - 1) / dec_s, 1) if dec_s and dec_s > 0.05 and ct > 8 else None,
        "finish_reason": finish, "content": "".join(content), "reasoning": "".join(reasoning),
        "events": events,
    })
    return out


def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def itl(event_lists, lo=None, hi=None):
    """Inter-chunk latency over several requests' events, limited to the window [lo, hi].

    DSpark emits several tokens per step, so a chunk usually carries more than one token; the gap
    between chunks is what a reader of the stream sees as stutter."""
    gaps, tokens, span = [], 0, 0.0
    for ev in event_lists:
        ev = [e for e in ev if (lo is None or e[0] >= lo) and (hi is None or e[0] <= hi)]
        if len(ev) < 2:
            continue
        gaps += [b[0] - a[0] for a, b in zip(ev, ev[1:])]
        tokens += ev[-1][1] - ev[0][1]
        span += ev[-1][0] - ev[0][0]
    if not gaps:
        return {"chunks": 0}
    return {"chunks": len(gaps), "tokens": tokens, "stream_s": round(span, 2),
            "tok_s": round(tokens / span, 1) if span > 0 else None,
            "tokens_per_chunk": round(tokens / len(gaps), 2),
            "gap_p50_ms": round(1000 * pct(gaps, 0.50), 1),
            "gap_p95_ms": round(1000 * pct(gaps, 0.95), 1),
            "gap_p99_ms": round(1000 * pct(gaps, 0.99), 1),
            "gap_max_ms": round(1000 * max(gaps), 1),
            "gaps_over_1s": sum(g > 1.0 for g in gaps)}


# ------------------------------------------------------------------ metrics

_SKIP_LABELS = ("engine=", "model_name=")
_COUNTERS = ("vllm:num_preemptions", "vllm:kv_offload", "vllm:prompt_tokens", "vllm:generation_tokens",
             "vllm:external_prefix_cache", "vllm:prefix_cache", "vllm:request_prefill_time_seconds",
             "vllm:request_queue_time_seconds", "vllm:request_decode_time_seconds",
             "vllm:request_prefill_kv_computed_tokens", "vllm:request_success",
             "vllm:admission_rejections", "vllm:request_num_preemptions",
             "vllm:spec_decode_num_drafts", "vllm:spec_decode_num_accepted_tokens_total",
             "vllm:spec_decode_num_draft_tokens")
_GAUGES = ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting",
           "vllm:kv_offload_cpu_cache_usage_perc", "vllm:num_requests_kv_fetch_by_stage",
           "vllm:num_requests_waiting_by_reason")


def scrape(base):
    """{metric{labels}: value} for the counters and gauges above (no histogram buckets)."""
    out = {}
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").rstrip()
                if not line.startswith("vllm:") or "_bucket{" in line or "_created" in line:
                    continue
                if not line.startswith(_COUNTERS + _GAUGES):
                    continue
                name, _, value = line.rpartition(" ")
                m = re.match(r"([^{]+)\{(.*)\}$", name)
                if m:
                    labels = [x for x in m.group(2).split(",") if not x.startswith(_SKIP_LABELS)]
                    name = m.group(1) + ("{" + ",".join(labels) + "}" if labels else "")
                out[name] = float(value)
    except (OSError, ValueError):
        pass
    return out


def delta(before, after):
    """Counter movement between two scrapes (only what changed)."""
    d = {}
    for k, v in after.items():
        if k.startswith(_COUNTERS) and abs(v - before.get(k, 0.0)) > 1e-9:
            d[k.replace("vllm:", "")] = round(v - before.get(k, 0.0), 4)
    return d


# ------------------------------------------------------------------ host sampler

def _dev_of(path):
    try:
        src = subprocess.run(["findmnt", "-no", "SOURCE", "-T", path], capture_output=True,
                             text=True, timeout=10).stdout.strip()
        return os.path.basename(os.path.realpath(src)) if src else None
    except (OSError, subprocess.SubprocessError):
        return None


def _diskstats(devs):
    out = {}
    try:
        for ln in Path("/proc/diskstats").read_text().splitlines():
            f = ln.split()
            if len(f) > 9 and f[2] in devs:
                out[f[2]] = (int(f[3]), int(f[5]), int(f[7]), int(f[9]))  # rd ios, rd sect, wr ios, wr sect
    except OSError:
        pass
    return out


def _container_cpu_path(container):
    try:
        cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", container], capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    for cand in (f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/cpu.stat",
                 f"/sys/fs/cgroup/docker/{cid}/cpu.stat"):
        if cid and os.path.exists(cand):
            return cand
    return None


def _gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10).stdout
        return [tuple(int(x) for x in ln.split(",")) for ln in out.strip().splitlines()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


class Sampler:
    """Background 1 Hz sampler. window(t0, t1) summarizes the samples between two unix times."""

    def __init__(self, engine_url, container="deepseek-hosted",
                 paths=(("engram", "/mnt/ple/dsv41-engram"),
                        ("kv_l3", "/home/alex/dsv41-a100-qual-20261125/kv-l3-prod")), period=1.0):
        self.engine_url, self.period = engine_url, period
        self.devs = {label: _dev_of(p) for label, p in paths}
        self.cpu_path = _container_cpu_path(container)
        self.rows, self._stop = [], threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join(timeout=5)

    def _cpu_usec(self):
        try:
            for ln in Path(self.cpu_path).read_text().splitlines():
                if ln.startswith("usage_usec"):
                    return int(ln.split()[1])
        except (OSError, TypeError, ValueError):
            pass
        return None

    def _run(self):
        names = {d for d in self.devs.values() if d}
        while not self._stop.is_set():
            m = scrape(self.engine_url)
            self.rows.append({
                "t": time.time(), "gpu": _gpu(), "disk": _diskstats(names), "cpu_usec": self._cpu_usec(),
                "kv_usage": m.get("vllm:kv_cache_usage_perc"),
                "cpu_tier_usage": m.get("vllm:kv_offload_cpu_cache_usage_perc"),
                "running": m.get("vllm:num_requests_running"),
                "waiting": m.get("vllm:num_requests_waiting"),
                "preemptions": m.get("vllm:num_preemptions_total"),
            })
            self._stop.wait(self.period)

    def window(self, t0, t1):
        rows = [r for r in self.rows if t0 - 1.5 <= r["t"] <= t1 + 1.5]
        if len(rows) < 2:
            return {"samples": len(rows)}
        a, b = rows[0], rows[-1]
        dt = b["t"] - a["t"]
        out = {"samples": len(rows), "seconds": round(dt, 1)}
        for label, dev in self.devs.items():
            if dev and dev in a["disk"] and dev in b["disk"]:
                x, y = a["disk"][dev], b["disk"][dev]
                out[f"{label}_dev"] = dev
                out[f"{label}_read_iops"] = round((y[0] - x[0]) / dt, 1)
                out[f"{label}_read_mb_s"] = round((y[1] - x[1]) * 512 / 1e6 / dt, 2)
                out[f"{label}_write_iops"] = round((y[2] - x[2]) / dt, 1)
                out[f"{label}_write_mb_s"] = round((y[3] - x[3]) * 512 / 1e6 / dt, 2)
        if a["cpu_usec"] is not None and b["cpu_usec"] is not None:
            out["container_cpu_cores"] = round((b["cpu_usec"] - a["cpu_usec"]) / 1e6 / dt, 2)
        n_gpu = len(a["gpu"])
        full = [r for r in rows if len(r["gpu"]) == n_gpu]
        if n_gpu and full:
            out["gpu_util_mean"] = [round(sum(r["gpu"][i][1] for r in full) / len(full), 1) for i in range(n_gpu)]
            out["gpu_mem_peak_mib"] = [max(r["gpu"][i][0] for r in full) for i in range(n_gpu)]
        for key in ("kv_usage", "cpu_tier_usage", "running", "waiting"):
            vals = [r[key] for r in rows if r[key] is not None]
            if vals:
                out[f"{key}_peak"] = round(max(vals), 4)
        pre = [r["preemptions"] for r in rows if r["preemptions"] is not None]
        if pre:
            out["preemptions"] = pre[-1] - pre[0]
        return out


def kv_capacity_tokens(base):
    """GPU KV tokens as the engine sized them at boot (cache_config_info label)."""
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace")
                if line.startswith("vllm:cache_config_info"):
                    m = re.search(r'kv_cache_size_tokens="(\d+)"', line)
                    return int(m.group(1)) if m else None
    except OSError:
        pass
    return None


def log_errors(container, since):
    p = subprocess.run(["docker", "logs", "--since", since, container], capture_output=True,
                       text=True, errors="replace")
    bad = ("CUDA out of memory", "OutOfMemory", "Traceback", "EngineDeadError", "CUDA error", " ERROR ")
    return [ln[:300] for ln in (p.stdout + p.stderr).splitlines() if any(b in ln for b in bad)][:20]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
