#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Small, privacy-safe computer-use regression eval for OpenAI-compatible endpoints.

Purpose: gate FITQ 2.0 (personalized) conversions of DeepSeek-V4.1-Flash on computer-use ability
(screenshots in -> click coordinates / tool calls out) against the live production baseline.

Uses ONLY public data (OS-Copilot/ScreenSpot-v2, Apache-2.0) plus synthetic text prompts written in
this file. Never reads private screenshots. Standard library only (no PIL / requests / datasets).

Suites
  grounding   : screenshot + instruction -> JSON {"x","y"}; hit if the point is inside the target bbox.
  tool_text   : 30 text-only computer-use prompts with a click/type/scroll/screenshot/key tool schema;
                scores valid tool-call JSON, correct tool, and correct key arguments.
  tool_vision : screenshot + "click the <element>" with the same tool schema; hit if the click tool is
                called and its (x, y) lies inside the bbox (vision + tool calling end to end).

Usage
  # 1. fetch ~100 stratified ScreenSpot-v2 samples via HTTP range reads (~100 images, not the 1.3 GB zip)
  python3 tests/eval_computer_use.py fetch --data-dir /data/fitq2_real_test/computer_use_eval/screenspot_v2_subset
  # 2. run against an endpoint (concurrency is always 1)
  python3 tests/eval_computer_use.py run --base-url http://127.0.0.1:8012/v1 --model deepseek-v4.1-flash \
      --data-dir /data/fitq2_real_test/computer_use_eval/screenspot_v2_subset \
      --out /data/fitq2_real_test/computer_use_eval/baseline_modcall_v2.json
  # 3. ship gate: compare candidate vs baseline
  python3 tests/eval_computer_use.py gate --baseline baseline.json --candidate candidate.json
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

HF_BASE = "https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main"
SPLIT_FILES = {
    "desktop": "screenspot_desktop_v2.json",
    "mobile": "screenspot_mobile_v2.json",
    "web": "screenspot_web_v2.json",
}
ZIP_NAME = "screenspotv2_image.zip"

# Default ship gate (absolute percentage points vs baseline). See docs/audits/COMPUTER_USE_PRESERVATION.md.
GATE_DEFAULTS = {
    "grounding_acc_max_drop_pts": 3.0,
    "tool_vision_acc_max_drop_pts": 5.0,
    "tool_text_valid_min_pct": 100.0,   # absolute: every text tool prompt must yield a parseable tool call
    "tool_text_correct_max_drop_pts": 3.4,  # = 1 of 30 prompts
    "parse_fail_max_increase_pts": 2.0,
}

# --------------------------------------------------------------------------------------- HTTP helpers


def _http_get(url: str, rng: tuple[int, int] | None = None, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fitq-cu-eval/1"})
    if rng is not None:
        req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _http_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "fitq-cu-eval/1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


class RangeZip:
    """Minimal read-only ZIP reader over HTTP range requests (stored/deflate, zip64 aware)."""

    def __init__(self, url: str):
        self.url = url
        self.size = _http_size(url)
        tail_len = min(self.size, 1 << 16)
        tail = _http_get(url, (self.size - tail_len, self.size - 1))
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError("zip: EOCD not found")
        _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[eocd:eocd + 22])
        if cd_off == 0xFFFFFFFF or n_total == 0xFFFF:
            loc = tail.rfind(b"PK\x06\x07")
            z64_off = struct.unpack("<IIQI", tail[loc:loc + 20])[2]
            z64 = _http_get(url, (z64_off, z64_off + 55))
            n_total, cd_size, cd_off = struct.unpack("<QQQ", z64[32:56])
        cd = _http_get(url, (cd_off, cd_off + cd_size - 1))
        self.entries: dict[str, tuple[int, int, int, int]] = {}
        p = 0
        while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
            (method, csize, usize, nlen, xlen, clen, off) = (
                struct.unpack("<H", cd[p + 10:p + 12])[0], *struct.unpack("<II", cd[p + 20:p + 28]),
                *struct.unpack("<HHH", cd[p + 28:p + 34]), struct.unpack("<I", cd[p + 42:p + 46])[0])
            name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
            if 0xFFFFFFFF in (csize, usize, off):
                q = 0
                while q + 4 <= len(extra):
                    hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                    if hid == 1:
                        vals = list(struct.unpack("<" + "Q" * (hlen // 8), extra[q + 4:q + 4 + (hlen // 8) * 8]))
                        if usize == 0xFFFFFFFF:
                            usize = vals.pop(0)
                        if csize == 0xFFFFFFFF:
                            csize = vals.pop(0)
                        if off == 0xFFFFFFFF:
                            off = vals.pop(0)
                    q += 4 + hlen
            self.entries[name] = (method, csize, usize, off)
            p += 46 + nlen + xlen + clen

    def find(self, basename: str) -> str | None:
        for n in self.entries:
            if n.rsplit("/", 1)[-1] == basename:
                return n
        return None

    def read(self, name: str) -> bytes:
        method, csize, _usize, off = self.entries[name]
        hdr = _http_get(self.url, (off, off + 29))
        nlen, xlen = struct.unpack("<HH", hdr[26:30])
        start = off + 30 + nlen + xlen
        data = _http_get(self.url, (start, start + csize - 1)) if csize else b""
        if method == 0:
            return data
        if method == 8:
            return zlib.decompress(data, -15)
        raise RuntimeError(f"zip: unsupported method {method} for {name}")


def image_size(b: bytes) -> tuple[int, int]:
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", b[16:24])
    if b[:2] == b"\xff\xd8":
        i = 2
        while i < len(b):
            if b[i] != 0xFF:
                i += 1
                continue
            marker = b[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return w, h
            seg = struct.unpack(">H", b[i + 2:i + 4])[0]
            i += 2 + seg
    raise ValueError("unknown image format")


# --------------------------------------------------------------------------------------- fetch


def cmd_fetch(a: argparse.Namespace) -> int:
    out = Path(a.data_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    pool = []
    for split, fname in SPLIT_FILES.items():
        recs = json.loads(_http_get(f"{HF_BASE}/{fname}"))
        for r in recs:
            r["split"] = split
        pool.extend(recs)
    strata: dict[tuple[str, str], list[dict]] = {}
    for r in pool:
        strata.setdefault((r["split"], r.get("data_type", "?")), []).append(r)
    keys = sorted(strata)
    per = max(1, a.n // len(keys))
    chosen = []
    for k in keys:
        lst = sorted(strata[k], key=lambda r: (r["img_filename"], r["instruction"]))
        rng.shuffle(lst)
        chosen.extend(lst[:per])
    rest = [r for r in pool if r not in chosen]
    rng.shuffle(rest)
    chosen.extend(rest[: max(0, a.n - len(chosen))])
    print(f"[fetch] {len(pool)} pool records, strata={ {f'{s}/{t}': len(v) for (s, t), v in strata.items()} }")
    rz = RangeZip(f"{HF_BASE}/{ZIP_NAME}")
    print(f"[fetch] zip has {len(rz.entries)} entries; downloading {len(chosen)} images by range")
    samples = []
    for i, r in enumerate(chosen):
        name = rz.find(r["img_filename"])
        if name is None:
            print(f"[fetch] WARN missing {r['img_filename']}")
            continue
        dst = out / "images" / r["img_filename"]
        if not dst.exists():
            dst.write_bytes(rz.read(name))
        w, h = image_size(dst.read_bytes())
        x, y, bw, bh = [float(v) for v in r["bbox"]]   # ScreenSpot-v2: [x, y, w, h] in pixels
        bbox = [x, y, x + bw, y + bh]
        if not (0 <= bbox[0] < bbox[2] <= w + 1 and 0 <= bbox[1] < bbox[3] <= h + 1):
            print(f"[fetch] WARN bbox outside image {r['img_filename']} {r['bbox']} {w}x{h}")
        samples.append({
            "id": f"ssv2-{i:03d}", "split": r["split"], "data_type": r.get("data_type"),
            "data_source": r.get("data_source"), "instruction": r["instruction"],
            "image": f"images/{r['img_filename']}", "width": w, "height": h, "bbox_xyxy": bbox,
        })
    with open(out / "samples.jsonl", "w") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    (out / "SOURCE.txt").write_text(
        "OS-Copilot/ScreenSpot-v2 (Apache-2.0), https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2\n"
        f"stratified subset n={len(samples)} seed={a.seed}; bbox converted from [x,y,w,h] to [x1,y1,x2,y2]\n")
    print(f"[fetch] wrote {len(samples)} samples -> {out / 'samples.jsonl'}")
    return 0


# --------------------------------------------------------------------------------------- tools + prompts

TOOLS = [
    {"type": "function", "function": {
        "name": "click", "description": "Click at a pixel coordinate on the current screen.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "integer", "description": "x pixel coordinate"},
            "y": {"type": "integer", "description": "y pixel coordinate"},
            "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
            "double": {"type": "boolean", "default": False}},
            "required": ["x", "y"]}}},
    {"type": "function", "function": {
        "name": "type_text", "description": "Type text into the currently focused input.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string"}, "submit": {"type": "boolean", "description": "press Enter after typing"}},
            "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "scroll", "description": "Scroll the screen.",
        "parameters": {"type": "object", "properties": {
            "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
            "amount": {"type": "integer", "description": "number of scroll steps"}},
            "required": ["direction"]}}},
    {"type": "function", "function": {
        "name": "key", "description": "Press a key or key combination, e.g. 'Enter', 'ctrl+c', 'cmd+shift+t'.",
        "parameters": {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}}},
    {"type": "function", "function": {
        "name": "screenshot", "description": "Capture the current screen to observe its state.",
        "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM_TOOLS = ("You are a computer-use agent operating a desktop. Act only through the provided tools. "
                "Call exactly one tool per turn. Coordinates are integer screen pixels.")

# (prompt, expected tool, argument checks). Checks: exact value, ("near", v, tol), ("contains", s), ("in", [...]).
TOOL_TEXT_CASES: list[tuple[str, str, dict]] = [
    ("The screen shows a blue 'Submit' button centered at pixel (812, 604). Press it.", "click", {"x": ("near", 812, 3), "y": ("near", 604, 3)}),
    ("The search field is already focused. Enter the query: weather in Boston", "type_text", {"text": ("contains", "weather in Boston")}),
    ("The article continues below the fold. Scroll down to read more.", "scroll", {"direction": "down"}),
    ("You have no idea what is currently on the screen. Look at it first.", "screenshot", {}),
    ("Copy the selected text to the clipboard using the keyboard.", "key", {"keys": ("in", ["ctrl+c", "cmd+c", "control+c", "command+c"])}),
    ("Right-click the file icon located at (140, 388) to open its context menu.", "click", {"x": ("near", 140, 3), "y": ("near", 388, 3), "button": "right"}),
    ("Double-click the folder 'Projects' whose icon is at (96, 220).", "click", {"x": ("near", 96, 3), "y": ("near", 220, 3), "double": True}),
    ("The email address input is focused. Fill in alex.example@example.com", "type_text", {"text": ("contains", "alex.example@example.com")}),
    ("Scroll back up to the top of the page.", "scroll", {"direction": "up"}),
    ("Press Enter to confirm the dialog.", "key", {"keys": ("in", ["enter", "return"])}),
    ("Close the current browser tab with a keyboard shortcut on Linux.", "key", {"keys": ("in", ["ctrl+w", "control+w"])}),
    ("The checkbox 'I agree to the terms' is at x=402, y=733. Check it.", "click", {"x": ("near", 402, 3), "y": ("near", 733, 3)}),
    ("Type the password field value 'correct horse battery staple' (field already focused) and submit.", "type_text", {"text": ("contains", "correct horse battery staple")}),
    ("The spreadsheet needs to be moved right to reveal more columns. Scroll right.", "scroll", {"direction": "right"}),
    ("I just clicked 'Save'. Verify whether the save dialog appeared.", "screenshot", {}),
    ("Undo the last edit using the keyboard on Windows.", "key", {"keys": ("in", ["ctrl+z", "control+z"])}),
    ("Click the 'File' menu at the top-left, located at (24, 12).", "click", {"x": ("near", 24, 3), "y": ("near", 12, 3)}),
    ("In the focused terminal, type the command: ls -la /tmp", "type_text", {"text": ("contains", "ls -la /tmp")}),
    ("Scroll down by 5 steps in the settings list.", "scroll", {"direction": "down", "amount": 5}),
    ("Select all text in the focused document with a shortcut (Linux).", "key", {"keys": ("in", ["ctrl+a", "control+a"])}),
    ("The 'Next' arrow button is drawn at (1530, 870). Go to the next page.", "click", {"x": ("near", 1530, 3), "y": ("near", 870, 3)}),
    ("Before doing anything else, capture the screen so you know which app is in front.", "screenshot", {}),
    ("Open a new browser tab with the keyboard on Linux.", "key", {"keys": ("in", ["ctrl+t", "control+t"])}),
    ("The chat input is focused. Send the message: Running 5 minutes late", "type_text", {"text": ("contains", "Running 5 minutes late")}),
    ("The map view should move left. Scroll left once.", "scroll", {"direction": "left"}),
    ("The red 'Delete' button sits at (1188, 442). Click it.", "click", {"x": ("near", 1188, 3), "y": ("near", 442, 3)}),
    ("Dismiss the popup by pressing Escape.", "key", {"keys": ("in", ["escape", "esc"])}),
    ("Type 42 into the quantity box, which already has keyboard focus.", "type_text", {"text": ("contains", "42")}),
    ("A modal just opened and you can't see it yet. Observe the screen.", "screenshot", {}),
    ("The toggle for 'Dark mode' is at (960, 300). Turn it on.", "click", {"x": ("near", 960, 3), "y": ("near", 300, 3)}),
]


# --------------------------------------------------------------------------------------- client


class Client:
    def __init__(self, base_url: str, model: str, api_key: str | None, timeout: float, reasoning_effort: str | None,
                 provider: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.provider = provider  # optional OpenRouter provider-routing object
        self.served_by: dict[str, int] = {}

    def chat(self, messages: list[dict], *, tools: list | None = None, max_tokens: int = 256) -> tuple[dict, float]:
        body: dict = {"model": self.model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "seed": 0}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self.reasoning_effort == "no_think":
            body["chat_template_kwargs"] = {"reasoning_effort": "no_think"}
        elif self.reasoning_effort and self.reasoning_effort != "default":
            body["reasoning_effort"] = self.reasoning_effort
        if self.provider:
            body["provider"] = self.provider
        data = json.dumps(body).encode()
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        t0 = time.time()
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    resp = json.loads(r.read())
                    if isinstance(resp, dict) and resp.get("provider"):
                        p = str(resp["provider"])
                        self.served_by[p] = self.served_by.get(p, 0) + 1
                    return resp, time.time() - t0
            except urllib.error.HTTPError as e:
                err = e.read()[:400].decode("utf-8", "replace")
                if e.code < 500 or attempt == 2:
                    return {"error": f"HTTP {e.code}: {err}"}, time.time() - t0
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt == 2:
                    return {"error": f"{type(e).__name__}: {e}"}, time.time() - t0
            time.sleep(5 * (attempt + 1))
        return {"error": "unreachable"}, time.time() - t0


def _img_part(path: Path) -> dict:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"}}


_NUM = r"(-?\d+(?:\.\d+)?)"


def parse_point(text: str) -> tuple[float, float] | None:
    if not text:
        return None
    m = re.search(r'"x"\s*:\s*' + _NUM + r'\s*,\s*"y"\s*:\s*' + _NUM, text)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)", text)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"\[\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\]", text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def in_bbox(pt: tuple[float, float] | None, bb: list[float]) -> bool:
    return pt is not None and bb[0] <= pt[0] <= bb[2] and bb[1] <= pt[1] <= bb[3]


def alt_hits(pt, bb, w, h) -> dict:
    """Diagnostic: would the point hit under other coordinate conventions?"""
    if pt is None:
        return {"pixel": False, "norm1000": False, "norm1": False}
    x, y = pt
    return {
        "pixel": in_bbox((x, y), bb),
        "norm1000": in_bbox((x * w / 1000.0, y * h / 1000.0), bb),
        "norm1": (x <= 1.0 and y <= 1.0) and in_bbox((x * w, y * h), bb),
    }


def first_tool_call(resp: dict) -> tuple[str | None, dict | None, str]:
    """Return (tool name, parsed args, status) where status in ok|no_tool_call|bad_json|error."""
    if "error" in resp:
        return None, None, "error"
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return None, None, "no_tool_call"
    fn = tcs[0].get("function") or {}
    raw = fn.get("arguments")
    try:
        args = json.loads(raw) if isinstance(raw, str) else (raw or {})
        if not isinstance(args, dict):
            return fn.get("name"), None, "bad_json"
    except json.JSONDecodeError:
        return fn.get("name"), None, "bad_json"
    return fn.get("name"), args, "ok"


def check_args(args: dict, checks: dict) -> tuple[bool, list[str]]:
    bad = []
    for k, spec in checks.items():
        v = args.get(k)
        if isinstance(spec, tuple):
            kind = spec[0]
            if kind == "near":
                ok = isinstance(v, (int, float)) and abs(float(v) - spec[1]) <= spec[2]
            elif kind == "contains":
                ok = isinstance(v, str) and spec[1].lower() in v.lower()
            elif kind == "in":
                ok = isinstance(v, str) and v.strip().lower().replace(" ", "") in spec[1]
            else:
                ok = False
        else:
            ok = (v == spec) or (isinstance(v, str) and isinstance(spec, str) and v.lower() == spec.lower())
        if not ok:
            bad.append(f"{k}={v!r}")
    return not bad, bad


# --------------------------------------------------------------------------------------- run


def run_grounding(cli: Client, samples: list[dict], data_dir: Path, log) -> list[dict]:
    out = []
    for i, s in enumerate(samples):
        prompt = (f"This screenshot is {s['width']}x{s['height']} pixels. Find the UI element described as: "
                  f"\"{s['instruction']}\". Reply with ONLY a JSON object {{\"x\": <int>, \"y\": <int>}} giving the "
                  "pixel coordinate (origin top-left) where you would click to activate it.")
        msgs = [{"role": "user", "content": [_img_part(data_dir / s["image"]), {"type": "text", "text": prompt}]}]
        resp, dt = cli.chat(msgs, max_tokens=128)
        text = "" if "error" in resp else ((resp["choices"][0]["message"].get("content")) or "")
        pt = parse_point(text)
        rec = {"id": s["id"], "split": s["split"], "data_type": s["data_type"], "pred": pt,
               "hit": in_bbox(pt, s["bbox_xyxy"]), "alt": alt_hits(pt, s["bbox_xyxy"], s["width"], s["height"]),
               "parse_ok": pt is not None, "latency_s": round(dt, 2), "raw": text[:200],
               "error": resp.get("error"), "usage": resp.get("usage", {}).get("prompt_tokens")}
        out.append(rec)
        log(f"[grounding {i + 1}/{len(samples)}] {s['split']}/{s['data_type']} hit={rec['hit']} pred={pt} {dt:.1f}s")
    return out


def run_tool_text(cli: Client, log) -> list[dict]:
    out = []
    for i, (prompt, exp_tool, checks) in enumerate(TOOL_TEXT_CASES):
        msgs = [{"role": "system", "content": SYSTEM_TOOLS}, {"role": "user", "content": prompt}]
        resp, dt = cli.chat(msgs, tools=TOOLS, max_tokens=256)
        name, args, status = first_tool_call(resp)
        tool_ok = status == "ok" and name == exp_tool
        args_ok, bad = check_args(args or {}, checks) if tool_ok else (False, ["tool mismatch"])
        rec = {"idx": i, "expected": exp_tool, "got": name, "status": status, "valid": status == "ok",
               "tool_ok": tool_ok, "args_ok": bool(tool_ok and args_ok), "bad_args": bad, "args": args,
               "latency_s": round(dt, 2), "error": resp.get("error")}
        out.append(rec)
        log(f"[tool_text {i + 1}/{len(TOOL_TEXT_CASES)}] exp={exp_tool} got={name} status={status} args_ok={rec['args_ok']}")
    return out


def run_tool_vision(cli: Client, samples: list[dict], data_dir: Path, log) -> list[dict]:
    out = []
    for i, s in enumerate(samples):
        prompt = (f"Here is the current screen ({s['width']}x{s['height']} pixels). "
                  f"Click on: \"{s['instruction']}\".")
        msgs = [{"role": "system", "content": SYSTEM_TOOLS},
                {"role": "user", "content": [_img_part(data_dir / s["image"]), {"type": "text", "text": prompt}]}]
        resp, dt = cli.chat(msgs, tools=TOOLS, max_tokens=256)
        name, args, status = first_tool_call(resp)
        pt = None
        if status == "ok" and name == "click" and isinstance(args.get("x"), (int, float)) and isinstance(args.get("y"), (int, float)):
            pt = (float(args["x"]), float(args["y"]))
        rec = {"id": s["id"], "split": s["split"], "data_type": s["data_type"], "status": status, "got": name,
               "valid": status == "ok", "click_called": name == "click", "pred": pt, "hit": in_bbox(pt, s["bbox_xyxy"]),
               "alt": alt_hits(pt, s["bbox_xyxy"], s["width"], s["height"]), "latency_s": round(dt, 2),
               "error": resp.get("error")}
        out.append(rec)
        log(f"[tool_vision {i + 1}/{len(samples)}] got={name} status={status} hit={rec['hit']} pred={pt} {dt:.1f}s")
    return out


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def summarize(res: dict) -> dict:
    s: dict = {}
    g = res.get("grounding") or []
    if g:
        s["grounding_n"] = len(g)
        s["grounding_acc"] = _pct(sum(r["hit"] for r in g), len(g))
        s["grounding_parse_fail_pct"] = _pct(sum(not r["parse_ok"] for r in g), len(g))
        s["grounding_acc_alt_norm1000"] = _pct(sum(r["alt"]["norm1000"] for r in g), len(g))
        s["grounding_errors"] = sum(1 for r in g if r.get("error"))
        by: dict[str, list[bool]] = {}
        for r in g:
            by.setdefault(f"{r['split']}/{r['data_type']}", []).append(r["hit"])
        s["grounding_by_stratum"] = {k: {"n": len(v), "acc": _pct(sum(v), len(v))} for k, v in sorted(by.items())}
        s["grounding_latency_s_mean"] = round(sum(r["latency_s"] for r in g) / len(g), 2)
    t = res.get("tool_text") or []
    if t:
        s["tool_text_n"] = len(t)
        s["tool_text_valid_pct"] = _pct(sum(r["valid"] for r in t), len(t))
        s["tool_text_tool_correct_pct"] = _pct(sum(r["tool_ok"] for r in t), len(t))
        s["tool_text_args_correct_pct"] = _pct(sum(r["args_ok"] for r in t), len(t))
    v = res.get("tool_vision") or []
    if v:
        s["tool_vision_n"] = len(v)
        s["tool_vision_valid_pct"] = _pct(sum(r["valid"] for r in v), len(v))
        s["tool_vision_click_called_pct"] = _pct(sum(r["click_called"] for r in v), len(v))
        s["tool_vision_acc"] = _pct(sum(r["hit"] for r in v), len(v))
        s["tool_vision_acc_alt_norm1000"] = _pct(sum(r["alt"]["norm1000"] for r in v), len(v))
    return s


def cmd_run(a: argparse.Namespace) -> int:
    data_dir = Path(a.data_dir)
    samples = [json.loads(l) for l in open(data_dir / "samples.jsonl")]
    if a.limit:
        samples = samples[: a.limit]
    api_key = os.environ.get(a.api_key_env) if a.api_key_env else None
    provider = json.loads(a.provider_json) if a.provider_json else None
    cli = Client(a.base_url, a.model, api_key, a.timeout, a.reasoning_effort, provider)
    log_fh = open(a.out + ".log", "w") if a.out else None

    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_fh:
            log_fh.write(msg + "\n")
            log_fh.flush()

    suites = set(a.suites.split(","))
    res: dict = {}
    t0 = time.time()
    if "tool_text" in suites:
        res["tool_text"] = run_tool_text(cli, log)
    if "grounding" in suites:
        res["grounding"] = run_grounding(cli, samples, data_dir, log)
    if "tool_vision" in suites:
        n_tv = a.tool_vision_n
        rng = random.Random(1)
        tv = sorted(rng.sample(samples, min(n_tv, len(samples))), key=lambda s: s["id"])
        res["tool_vision"] = run_tool_vision(cli, tv, data_dir, log)
    doc = {
        "schema": "fitq-computer-use-eval/1",
        "endpoint": {"base_url": a.base_url, "model": a.model, "label": a.label},
        "settings": {"temperature": 0.0, "seed": 0, "reasoning_effort": a.reasoning_effort, "concurrency": 1,
                     "dataset": "OS-Copilot/ScreenSpot-v2 stratified subset", "n_samples": len(samples),
                     "tool_vision_n": a.tool_vision_n, "provider_routing": provider,
                     "served_by": cli.served_by},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summarize(res),
        "results": res,
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc["summary"], indent=1))
    return 0


def cmd_gate(a: argparse.Namespace) -> int:
    b = json.loads(Path(a.baseline).read_text())["summary"]
    c = json.loads(Path(a.candidate).read_text())["summary"]
    g = dict(GATE_DEFAULTS)
    checks = [
        ("grounding_acc", c["grounding_acc"] >= b["grounding_acc"] - g["grounding_acc_max_drop_pts"]),
        ("grounding_parse_fail", c["grounding_parse_fail_pct"] <= b["grounding_parse_fail_pct"] + g["parse_fail_max_increase_pts"]),
        ("tool_vision_acc", c["tool_vision_acc"] >= b["tool_vision_acc"] - g["tool_vision_acc_max_drop_pts"]),
        ("tool_text_valid", c["tool_text_valid_pct"] >= min(g["tool_text_valid_min_pct"], b["tool_text_valid_pct"])),
        ("tool_text_args_correct", c["tool_text_args_correct_pct"] >= b["tool_text_args_correct_pct"] - g["tool_text_correct_max_drop_pts"]),
    ]
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    ok_all = all(ok for _, ok in checks)
    print("SHIP GATE:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--data-dir", required=True)
    f.add_argument("--n", type=int, default=102)
    f.add_argument("--seed", type=int, default=20261226)
    r = sub.add_parser("run")
    r.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8012/v1")
    r.add_argument("--model", required=True)
    r.add_argument("--data-dir", required=True)
    r.add_argument("--out", default=None)
    r.add_argument("--label", default="")
    r.add_argument("--api-key-env", default=None, help="name of env var holding a bearer token (never logged)")
    r.add_argument("--reasoning-effort", default="none", help="none|low|high|max|default (keep identical across runs)")
    r.add_argument("--suites", default="tool_text,grounding,tool_vision")
    r.add_argument("--tool-vision-n", type=int, default=30)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument("--provider-json", default=None,
                   help='optional OpenRouter provider routing object, e.g. {"only":["Tencent"],"require_parameters":true}')
    gt = sub.add_parser("gate")
    gt.add_argument("--baseline", required=True)
    gt.add_argument("--candidate", required=True)
    a = ap.parse_args()
    return {"fetch": cmd_fetch, "run": cmd_run, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
