#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Vision baseline for the FITQ DeepSeek production engine (stdlib only, runs on the serving host).

    python3 vision_bench.py --label v1 --out v1-vision.json --sections latency,cache,accuracy
    python3 vision_bench.py --label v1c --out v1c.json --sections concurrent --text-k 250

Every image is a 1024x1024 PNG drawn here from a seeded generator with a built-in 5x7 font, so a
run needs no image library and no files. Nothing is graded by a model: each accuracy task asks
for a JSON object and the fields are compared with the values that were drawn.

Sections
  latency     1, 4 and 8 images in one request, each image new to the engine (the salt is drawn
              into the picture). Records time to first token, prompt tokens, image tokens (prompt
              tokens minus the same request without images), decode speed, the engine's own
              per-request time counters, and GPU memory sampled every 250 ms.
  cache       a second question on the 1-image and the 4-image conversation: cached prompt tokens
              and the engine's multimodal-cache counters.
  accuracy    four tasks through --accuracy-url (the router): read a table, read a bar chart,
              count colored shapes, compare a number across two images.
  concurrent  warms a --text-k thousand-token text session, starts a long reply on it, and sends a
              4-image request while that reply streams. Records GPU memory, the text stream's
              inter-chunk gaps before and during the image request, and engine log errors.

The salt makes a run cold on purpose. Pass the same --salt twice to measure the cached path.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import re
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

W = H = 1024
FONT = {
    "0": "01110/10001/10011/10101/11001/10001/01110", "1": "00100/01100/00100/00100/00100/00100/01110",
    "2": "01110/10001/00001/00010/00100/01000/11111", "3": "11110/00001/00001/01110/00001/00001/11110",
    "4": "00010/00110/01010/10010/11111/00010/00010", "5": "11111/10000/11110/00001/00001/10001/01110",
    "6": "00110/01000/10000/11110/10001/10001/01110", "7": "11111/00001/00010/00100/01000/01000/01000",
    "8": "01110/10001/10001/01110/10001/10001/01110", "9": "01110/10001/10001/01111/00001/00010/01100",
    "A": "01110/10001/10001/11111/10001/10001/10001", "B": "11110/10001/10001/11110/10001/10001/11110",
    "C": "01110/10001/10000/10000/10000/10001/01110", "D": "11110/10001/10001/10001/10001/10001/11110",
    "E": "11111/10000/10000/11110/10000/10000/11111", "F": "11111/10000/10000/11110/10000/10000/10000",
    "G": "01110/10001/10000/10111/10001/10001/01111", "H": "10001/10001/10001/11111/10001/10001/10001",
    "I": "01110/00100/00100/00100/00100/00100/01110", "J": "00111/00010/00010/00010/00010/10010/01100",
    "K": "10001/10010/10100/11000/10100/10010/10001", "L": "10000/10000/10000/10000/10000/10000/11111",
    "M": "10001/11011/10101/10101/10001/10001/10001", "N": "10001/11001/10101/10011/10001/10001/10001",
    "O": "01110/10001/10001/10001/10001/10001/01110", "P": "11110/10001/10001/11110/10000/10000/10000",
    "Q": "01110/10001/10001/10001/10101/10010/01101", "R": "11110/10001/10001/11110/10100/10010/10001",
    "S": "01111/10000/10000/01110/00001/00001/11110", "T": "11111/00100/00100/00100/00100/00100/00100",
    "U": "10001/10001/10001/10001/10001/10001/01110", "V": "10001/10001/10001/10001/10001/01010/00100",
    "W": "10001/10001/10001/10101/10101/11011/10001", "X": "10001/10001/01010/00100/01010/10001/10001",
    "Y": "10001/10001/01010/00100/00100/00100/00100", "Z": "11111/00001/00010/00100/01000/10000/11111",
    " ": "00000/00000/00000/00000/00000/00000/00000", ".": "00000/00000/00000/00000/00000/01100/01100",
    ":": "00000/01100/01100/00000/01100/01100/00000", "-": "00000/00000/00000/11111/00000/00000/00000",
    "%": "11000/11001/00010/00100/01000/10011/00011", "/": "00001/00001/00010/00100/01000/10000/10000",
}
BLACK, WHITE, GRAY, LIGHT = (20, 20, 20), (255, 255, 255), (120, 120, 120), (232, 236, 240)
RED, BLUE, GREEN, YELLOW, ORANGE, PURPLE = (214, 40, 40), (40, 90, 214), (30, 160, 70), (240, 200, 20), \
    (240, 130, 30), (130, 60, 180)
NAMES = ["KESTREL", "ORCHID", "BASALT", "LANTERN", "MERIDIAN", "COBALT", "JUNIPER", "HARBOR", "QUARTZ",
         "TUNDRA", "VECTOR", "WILLOW"]
CODES = ["ALD", "BRX", "CMV", "DNT", "EPS", "FQL", "GZR", "HOK", "JUP", "KWE"]


class Canvas:
    """An RGB picture as one bytearray per row; every primitive is a horizontal span fill."""

    def __init__(self, bg=WHITE):
        self.rows = [bytearray(bytes(bg) * W) for _ in range(H)]

    def span(self, y, x0, x1, color):
        if 0 <= y < H:
            x0, x1 = max(int(x0), 0), min(int(x1), W)
            if x1 > x0:
                self.rows[y][3 * x0:3 * x1] = bytes(color) * (x1 - x0)

    def rect(self, x, y, w, h, color):
        for yy in range(int(y), int(y + h)):
            self.span(yy, x, x + w, color)

    def frame(self, x, y, w, h, color, t=3):
        self.rect(x, y, w, t, color); self.rect(x, y + h - t, w, t, color)
        self.rect(x, y, t, h, color); self.rect(x + w - t, y, t, h, color)

    def circle(self, cx, cy, r, color):
        for dy in range(-r, r + 1):
            dx = int((r * r - dy * dy) ** 0.5)
            self.span(cy + dy, cx - dx, cx + dx + 1, color)

    def triangle(self, cx, cy, r, color):  # apex up, base 2r wide, 2r tall
        for i in range(2 * r):
            half = (i + 1) / 2
            self.span(cy - r + i, cx - half, cx + half + 1, color)

    def text(self, x, y, s, scale=4, color=BLACK):
        for ch in s.upper():
            glyph = FONT.get(ch, FONT[" "]).split("/")
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        self.rect(x + gx * scale, y + gy * scale, scale, scale, color)
            x += 6 * scale
        return x

    def png(self) -> bytes:
        raw = b"".join(b"\x00" + bytes(r) for r in self.rows)

        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _rng(salt, name):
    return random.Random(f"vision-bench:{salt}:{name}")


def _code(r):
    a = "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") for _ in range(4))
    return f"{a}-{r.randrange(1000, 9999)}"


def table_image(salt, name="table"):
    r = _rng(salt, name)
    names = r.sample(NAMES, 6)
    units = r.sample(range(1100, 9900), 6)
    share = [round(r.uniform(2, 40), 1) for _ in names]
    batch = _code(r)
    c = Canvas()
    c.rect(0, 0, W, 110, LIGHT)
    c.text(40, 34, f"BATCH {batch}", 6)
    c.text(60, 150, "NAME", 5, GRAY); c.text(470, 150, "UNITS", 5, GRAY); c.text(740, 150, "SHARE", 5, GRAY)
    c.rect(40, 205, W - 80, 4, BLACK)
    for i, (n, u, s) in enumerate(zip(names, units, share)):
        y = 240 + i * 120
        if i % 2:
            c.rect(40, y - 22, W - 80, 104, LIGHT)
        c.text(60, y, n, 6); c.text(470, y, str(u), 6); c.text(740, y, f"{s:.1f}%", 6)
    c.frame(40, 130, W - 80, 840, BLACK)
    ask = names[r.randrange(6)]
    gold = {"batch": batch, "units": units[names.index(ask)], "largest": names[units.index(max(units))]}
    q = (f"The image is a table. Reply with one JSON object and nothing else, with exactly these keys: "
         f'"batch" (the batch code in the title, as written), "units" (the UNITS value in the row named '
         f'{ask}, an integer), "largest" (the NAME of the row with the largest UNITS value).')
    return c.png(), q, gold


def chart_image(salt, name="chart"):
    r = _rng(salt, name)
    codes = r.sample(CODES, 5)
    vals = r.sample(range(12, 96), 5)
    c = Canvas()
    c.text(40, 30, f"WEEKLY LOAD {_code(r)}", 5)
    base, left = 900, 90
    c.rect(left - 10, 130, 5, base - 130, BLACK); c.rect(left - 10, base, W - 150, 5, BLACK)
    for i, (code, v, col) in enumerate(zip(codes, vals, [RED, BLUE, GREEN, ORANGE, PURPLE])):
        x, h = left + 40 + i * 175, v * 7
        c.rect(x, base - h, 110, h, col)
        c.text(x + 10, base - h - 50, str(v), 6)
        c.text(x + 2, base + 30, code, 6)
    gold = {"tallest": codes[vals.index(max(vals))], "tallest_value": max(vals),
            "shortest": codes[vals.index(min(vals))]}
    q = ('The image is a bar chart; each bar has a three-letter label under it and its value printed above '
         'it. Reply with one JSON object and nothing else, with exactly these keys: "tallest" (the label of '
         'the tallest bar), "tallest_value" (its value, an integer), "shortest" (the label of the shortest bar).')
    return c.png(), q, gold


def layout_image(salt, name="layout"):
    r = _rng(salt, name)
    counts = {"red_squares": r.randrange(2, 7), "blue_circles": r.randrange(2, 7),
              "green_triangles": r.randrange(2, 7), "yellow_squares": r.randrange(1, 5)}
    cells = [(gx, gy) for gx in range(6) for gy in range(5)]
    r.shuffle(cells)
    c = Canvas()
    c.text(40, 30, f"LAYOUT {_code(r)}", 5)
    c.frame(30, 110, W - 60, 880, GRAY)
    kinds = [("sq", RED)] * counts["red_squares"] + [("ci", BLUE)] * counts["blue_circles"] + \
            [("tr", GREEN)] * counts["green_triangles"] + [("sq", YELLOW)] * counts["yellow_squares"]
    for (kind, col), (gx, gy) in zip(kinds, cells):
        cx, cy = 115 + gx * 160, 200 + gy * 170
        if kind == "sq":
            c.rect(cx - 50, cy - 50, 100, 100, col)
        elif kind == "ci":
            c.circle(cx, cy, 52, col)
        else:
            c.triangle(cx, cy, 55, col)
    q = ('The image shows colored shapes. Count them. Reply with one JSON object and nothing else, with '
         'exactly these integer keys: "red_squares", "blue_circles", "green_triangles", "yellow_squares".')
    return c.png(), q, counts


def card_image(salt, name, site, total):
    r = _rng(salt, name)
    c = Canvas()
    c.rect(0, 0, W, 150, LIGHT)
    c.text(50, 45, f"SITE {site}", 8)
    c.frame(40, 200, W - 80, 760, BLACK, 5)
    for i, label in enumerate(["FREIGHT", "LABOR", "PARTS"]):
        c.text(80, 260 + i * 130, label, 6, GRAY)
        c.text(600, 260 + i * 130, str(r.randrange(100, 999)), 6, GRAY)
    c.rect(80, 680, W - 160, 5, BLACK)
    c.text(80, 740, "TOTAL", 9); c.text(520, 740, str(total), 9, RED)
    return c.png()


def compare_images(salt):
    r = _rng(salt, "compare")
    sites = r.sample(["ALPHA", "BRAVO", "DELTA", "SIERRA", "TANGO"], 2)
    totals = r.sample(range(2100, 9800), 2)
    imgs = [card_image(salt, f"card{i}", s, t) for i, (s, t) in enumerate(zip(sites, totals))]
    gold = {"larger_site": sites[totals.index(max(totals))], "difference": abs(totals[0] - totals[1])}
    q = ('Each of the two images is a cost card for one site, with a TOTAL. Reply with one JSON object and '
         'nothing else, with exactly these keys: "larger_site" (the site name with the larger TOTAL), '
         '"difference" (the larger TOTAL minus the smaller TOTAL, an integer).')
    return imgs, q, gold


def latency_images(salt, n):
    makers = [table_image, chart_image, layout_image]
    return [makers[i % 3](salt, f"lat{n}-{i}")[0] for i in range(n)]


# ------------------------------------------------------------------ engine access

def user_msg(text, images=()):
    parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(p).decode()}}
             for p in images]
    return {"role": "user", "content": parts + [{"type": "text", "text": text}]}


def chat(base, model, messages, max_tokens, effort="none", temperature=0.0, timeout=1800, on_first=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "top_p": 0.95 if temperature else 1.0, "seed": 1, "stream": True, "reasoning_effort": effort,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    payload = json.dumps(body).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    out = {"error": None, "request_bytes": len(payload)}
    content, usage, finish, stamps = [], {}, None, []
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("error"):
                    out["error"] = json.dumps(d["error"])[:600]
                usage = d.get("usage") or usage
                for ch in d.get("choices", []):
                    finish = ch.get("finish_reason") or finish
                    de = ch.get("delta", {})
                    if de.get("content") or de.get("reasoning_content") or de.get("reasoning"):
                        if not stamps and on_first:
                            on_first()
                        stamps.append(time.time())
                    if de.get("content"):
                        content.append(de["content"])
    except urllib.error.HTTPError as e:
        out["error"] = f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:600]
    except Exception as e:  # noqa: BLE001 - a dropped stream is a result to record
        out["error"] = f"{type(e).__name__}: {e}"[:600]
    t1 = time.time()
    ct = int(usage.get("completion_tokens", 0) or 0)
    ttft = stamps[0] - t0 if stamps else None
    dec = t1 - stamps[0] if stamps else None
    out.update({
        "t0": t0, "t1": t1, "stamps": stamps, "content": "".join(content), "finish_reason": finish,
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0), "completion_tokens": ct,
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0),
        "ttft_s": round(ttft, 3) if ttft else None, "total_s": round(t1 - t0, 3),
        "decode_tok_s": round((ct - 1) / dec, 1) if dec and dec > 0.2 and ct > 8 else None})
    return out


def scrape(base):
    """Every counter and histogram sum/count of the engine, summed over label sets."""
    m: dict = {}
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=20) as r:
            for line in r.read().decode().splitlines():
                if not line.startswith("vllm:") or "_bucket{" in line or "_created" in line:
                    continue
                name, _, value = line.rpartition(" ")
                key = name.split("{")[0][5:]
                if key.endswith(("_sum", "_count", "_total")):
                    m[key] = m.get(key, 0.0) + float(value)
    except Exception:  # noqa: BLE001 - the router has no /metrics; the caller records an empty delta
        pass
    return m


def in_flight(base):
    """Requests running or waiting on the engine right now (other clients show up here)."""
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=20) as r:
            return int(sum(float(ln.rpartition(" ")[2]) for ln in r.read().decode().splitlines()
                           if ln.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{"))))
    except Exception:  # noqa: BLE001
        return None


def delta(before, after):
    return {k: round(after[k] - before.get(k, 0.0), 4) for k in sorted(after) if after[k] != before.get(k, 0.0)}


class GpuSampler:
    """`nvidia-smi -lms 250` in the background; stopped by its own process handle."""

    def __init__(self):
        self.rows, self.proc, self.thread = [], None, None

    def __enter__(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits",
                 "-lms", "250"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return self
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        assert self.proc is not None
        for line in self.proc.stdout or ():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 3 and p[1].isdigit():
                self.rows.append((time.time(), int(p[0]), int(p[1]), int(p[2])))

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=10)

    def summary(self, t0=0.0, t1=float("inf")):
        out = {}
        for gpu in sorted({r[1] for r in self.rows}):
            rows = [r for r in self.rows if r[1] == gpu and t0 <= r[0] <= t1]
            if rows:
                out[str(gpu)] = {"samples": len(rows), "used_mib_min": min(r[2] for r in rows),
                                 "used_mib_peak": max(r[2] for r in rows),
                                 "free_mib_min": min(r[3] - r[2] for r in rows)}
        return out


def first_json(text):
    for m in re.finditer(r"\{", text):
        depth = 0
        for i in range(m.start(), len(text)):
            depth += text[i] == "{"
            depth -= text[i] == "}"
            if depth == 0:
                try:
                    return json.loads(text[m.start():i + 1])
                except ValueError:
                    break
    return None


def grade(text, gold):
    got = first_json(text) or {}
    # The cost cards print "SITE BRAVO"; a reply that keeps the word SITE names the same site.
    norm = lambda x: re.sub(r"^SITE\s+", "", str(x).strip().upper())  # noqa: E731
    fields = {k: norm(got.get(k)) == norm(v) for k, v in gold.items()}
    return all(fields.values()), fields, got


def slim(r):
    return {k: v for k, v in r.items() if k not in ("stamps", "content", "t0", "t1")}


def gaps(stamps, lo, hi):
    g = sorted(b - a for a, b in zip(stamps, stamps[1:]) if lo <= b <= hi)
    if not g:
        return None
    pick = lambda q: round(1000 * g[min(int(q * len(g)), len(g) - 1)], 1)  # noqa: E731
    return {"chunks": len(g), "p50_ms": pick(0.5), "p95_ms": pick(0.95), "max_ms": round(1000 * g[-1], 1)}


# ------------------------------------------------------------------ sections

DESCRIBE = ("Describe each image in two sentences: what kind of figure it is and the most prominent text or "
            "number in it. Number your descriptions.")
FOLLOW_UP = "Now list every color you can see across the image(s), one per line."


def run_latency(a, res, sampler):
    arms = res.setdefault("latency", [])
    convs = {}
    for n in [int(x) for x in a.counts.split(",") if x]:
        t = time.time()
        imgs = latency_images(a.salt, n)
        gen_s = time.time() - t
        text_only = chat(a.url, a.model, [user_msg(DESCRIBE)], 1)
        foreign = in_flight(a.url)
        before = scrape(a.url)
        msgs = [user_msg(DESCRIBE, imgs)]
        r = chat(a.url, a.model, msgs, a.max_tokens)
        d = delta(before, scrape(a.url))
        arm = {"images": n, "other_requests_in_flight_at_start": foreign,
               "png_bytes": [len(p) for p in imgs], "client_png_build_s": round(gen_s, 2),
               "text_only_prompt_tokens": text_only["prompt_tokens"],
               "image_tokens": r["prompt_tokens"] - text_only["prompt_tokens"],
               "image_tokens_each": round((r["prompt_tokens"] - text_only["prompt_tokens"]) / n, 1),
               "gpu": sampler.summary(r["t0"], r["t1"]), "engine_delta": d, **slim(r),
               "reply_head": r["content"][:400]}
        arms.append(arm)
        convs[n] = msgs + [{"role": "assistant", "content": r["content"]}]
        print(f"[{a.label}] latency {n} image(s): ttft={r['ttft_s']}s prompt={r['prompt_tokens']} "
              f"image_tokens={arm['image_tokens']} cached={r['cached_tokens']} decode={r['decode_tok_s']} tok/s "
              f"out={r['completion_tokens']} total={r['total_s']}s other_in_flight={foreign} gpu={arm['gpu']} "
              f"error={r['error']}", flush=True)
    return convs


def run_cache(a, res, sampler, convs):
    arms = res.setdefault("cache", [])
    for n in (1, 4):
        if n not in convs:
            convs[n] = [user_msg(DESCRIBE, latency_images(a.salt, n))]
            first = chat(a.url, a.model, convs[n], a.max_tokens)
            convs[n].append({"role": "assistant", "content": first["content"]})
        before = scrape(a.url)
        r = chat(a.url, a.model, convs[n] + [user_msg(FOLLOW_UP)], a.max_tokens)
        d = delta(before, scrape(a.url))
        mm = {k: v for k, v in d.items() if "mm_" in k or "cache" in k}
        arm = {"images": n, "cached_share": round(r["cached_tokens"] / max(r["prompt_tokens"], 1), 4),
               "mm_and_cache_counters": mm, "engine_delta": d, **slim(r), "reply_head": r["content"][:300]}
        arms.append(arm)
        print(f"[{a.label}] cache {n} image(s) follow-up: ttft={r['ttft_s']}s prompt={r['prompt_tokens']} "
              f"cached={r['cached_tokens']} ({arm['cached_share']:.1%}) counters={mm} error={r['error']}", flush=True)


def run_accuracy(a, res):
    arms = res.setdefault("accuracy", [])
    tasks = []
    for name, maker in (("table_read", table_image), ("chart_read", chart_image), ("shape_count", layout_image)):
        png, q, gold = maker(a.salt, "acc-" + name)
        tasks.append((name, [png], q, gold))
    imgs, q, gold = compare_images(a.salt)
    tasks.append(("two_image_compare", imgs, q, gold))
    for effort, temp in [tuple(x.split(":")) for x in a.accuracy_modes.split(",") if x]:
        for name, imgs, q, gold in tasks:
            r = chat(a.accuracy_url, a.model, [user_msg(q, imgs)], 6000 if effort != "none" else 300,
                     effort=effort, temperature=float(temp))
            ok, fields, got = (False, {}, None) if r["error"] else grade(r["content"], gold)
            arms.append({"task": name, "effort": effort, "temperature": float(temp), "url": a.accuracy_url,
                         "correct": ok, "fields": fields, "gold": gold, "got": got, **slim(r),
                         "reply": r["content"][:400]})
            print(f"[{a.label}] accuracy {name} effort={effort} T={temp}: {'PASS' if ok else 'FAIL'} "
                  f"fields={fields} gold={gold} got={got} ttft={r['ttft_s']}s error={r['error']}", flush=True)
    good = sum(x["correct"] for x in arms)
    res["accuracy_summary"] = {"tasks_correct": good, "tasks": len(arms),
                               "fields_correct": sum(sum(x["fields"].values()) for x in arms),
                               "fields": sum(len(x["gold"]) for x in arms)}
    print(f"[{a.label}] accuracy: {res['accuracy_summary']}", flush=True)


def text_session(a, k):
    """A deterministic log-like prompt of about k thousand tokens, sized with /tokenize."""
    r = random.Random(f"vision-bench:{a.salt}:text")
    words = NAMES + CODES + ["retry", "queue", "evict", "flush", "commit", "shard", "lease", "quorum", "replica",
                             "timeout", "ok", "warn", "drain", "rebalance", "checkpoint", "snapshot"]

    def lines(n):
        return "\n".join(
            f"{i:07d} t={r.randrange(10**6)} node={r.choice(words).lower()}-{r.randrange(99)} "
            f"op={r.choice(words).lower()} bytes={r.randrange(10**7)} status={r.choice(words).lower()}"
            for i in range(n))

    probe = lines(400)
    req = urllib.request.Request(a.url + "/tokenize", data=json.dumps({"model": a.model, "prompt": probe}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        per_line = json.load(resp)["count"] / 400
    body = lines(int(k * 1000 / per_line))
    return [{"role": "user", "content": f"Service log {a.salt}:\n{body}\n\nWrite a detailed incident analysis of "
                                        "this log of at least 2500 words, with numbered sections."}]


def run_concurrent(a, res, sampler):
    out = res.setdefault("concurrent", {"text_k": a.text_k})
    t_start = time.time()
    msgs = text_session(a, a.text_k)
    warm = chat(a.url, a.model, msgs, 8)
    out["warm"] = slim(warm)
    print(f"[{a.label}] concurrent: warm text session prompt={warm['prompt_tokens']} ttft={warm['ttft_s']}s "
          f"error={warm['error']}", flush=True)
    started, box = threading.Event(), {}

    def long_reply():
        box["text"] = chat(a.url, a.model, msgs, a.text_max_tokens, temperature=0.7, on_first=started.set)
        started.set()

    th = threading.Thread(target=long_reply)
    th.start()
    started.wait(timeout=900)
    time.sleep(a.solo_s)  # the text stream alone, for the "before" gaps
    imgs = latency_images(a.salt + "-conc", 4)
    before = scrape(a.url)
    v = chat(a.url, a.model, [user_msg(DESCRIBE, imgs)], a.max_tokens)
    d = delta(before, scrape(a.url))
    th.join()
    t = box["text"]
    out.update({
        "text": {**slim(t), "still_streaming_when_vision_ended": bool(t["stamps"]) and t["stamps"][-1] > v["t1"],
                 "gaps_before_vision": gaps(t["stamps"], t["stamps"][0] if t["stamps"] else 0, v["t0"]),
                 "gaps_during_vision": gaps(t["stamps"], v["t0"], v["t1"]),
                 "gaps_after_vision": gaps(t["stamps"], v["t1"], float("inf"))},
        "vision": {**slim(v), "engine_delta": d, "reply_head": v["content"][:300]},
        "gpu_whole_test": sampler.summary(t_start), "gpu_during_vision": sampler.summary(v["t0"], v["t1"]),
        "engine_log_errors": log_errors(a.container, t_start)})
    print(f"[{a.label}] concurrent: text prompt={t['prompt_tokens']} cached={t['cached_tokens']} out="
          f"{t['completion_tokens']} decode={t['decode_tok_s']} tok/s; vision ttft={v['ttft_s']}s total={v['total_s']}s "
          f"error={v['error']}; gaps before={out['text']['gaps_before_vision']} during="
          f"{out['text']['gaps_during_vision']}; gpu={out['gpu_whole_test']}; log_errors="
          f"{len(out['engine_log_errors'])}", flush=True)


def log_errors(container, since):
    try:
        p = subprocess.run(["docker", "logs", "--since", str(int(since)), container], capture_output=True,
                           text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ["could not read the container log"]
    pat = re.compile(r"out of memory|OutOfMemory|CUDA error|Traceback|EngineDeadError|\bERROR\b")
    return [ln[:300] for ln in (p.stdout + p.stderr).splitlines() if pat.search(ln)][:40]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:18141", help="engine (latency, cache, concurrent)")
    ap.add_argument("--accuracy-url", default="http://127.0.0.1:8012", help="router (accuracy)")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default="latency,cache,accuracy")
    ap.add_argument("--counts", default="1,4,8", help="latency: images per request")
    ap.add_argument("--salt", default="", help="drawn into every image; default is unique per run")
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--accuracy-modes", default="none:0", help="comma list of reasoning_effort:temperature")
    ap.add_argument("--text-k", type=int, default=250, help="concurrent: text session size in K tokens")
    ap.add_argument("--text-max-tokens", type=int, default=6000)
    ap.add_argument("--solo-s", type=float, default=6.0, help="concurrent: seconds of text-only streaming first")
    ap.add_argument("--container", default="deepseek-hosted")
    ap.add_argument("--dump-images", default="", help="write the accuracy PNGs into this directory and exit")
    a = ap.parse_args()
    a.salt = a.salt or f"{a.label}-{int(time.time())}"
    if a.dump_images:
        d = Path(a.dump_images); d.mkdir(parents=True, exist_ok=True)
        for name, maker in (("table_read", table_image), ("chart_read", chart_image), ("shape_count", layout_image)):
            png, _, gold = maker(a.salt, "acc-" + name)
            (d / f"{name}.png").write_bytes(png)
            print(name, gold)
        for i, png in enumerate(compare_images(a.salt)[0]):
            (d / f"card{i}.png").write_bytes(png)
        return
    res = {"label": a.label, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "url": a.url,
           "accuracy_url": a.accuracy_url, "model": a.model, "salt": a.salt, "image_px": [W, H]}
    sections = [s for s in a.sections.split(",") if s]
    with GpuSampler() as sampler:
        time.sleep(1.0)
        res["gpu_idle_before"] = sampler.summary()
        convs = run_latency(a, res, sampler) if "latency" in sections else {}
        if "cache" in sections:
            run_cache(a, res, sampler, convs)
        if "accuracy" in sections:
            run_accuracy(a, res)
        if "concurrent" in sections:
            run_concurrent(a, res, sampler)
        res["gpu_whole_run"] = sampler.summary()
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"[{a.label}] saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
