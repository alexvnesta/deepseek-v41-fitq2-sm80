"""Deterministic long-context quality eval for the FITQ DeepSeek production engine.

Runs on the serving host against the engine port (stdlib only, Python 3.8+):

    python3 longctx_eval.py --label prod-262k --max-k 262 --out prod-262k.json

Three families. Every prompt is built from seeded synthetic filler, so the facts and
the questions are the same at every context size and only the amount of filler grows:

  niah       One user message with three passcode records at depths 0.10, 0.50 and
             0.95. Three questions, one per record: the middle one first (cold
             prefill), then the end and start ones (same prefix, so they hit the
             prefix cache). Pass = the reply holds exactly the expected 7-digit code.
  multihop   40 reports. The answer is one JSON object: a facility code reached
             through three facts in three reports (project -> lead -> office -> code),
             the reports whose final audit status is RED after three later amendments,
             and the sum of their final budgets. Asked once with reasoning off at
             temperature 0, then with reasoning on for several seeds at temperature
             0.7 (greedy reasoning falls into repetition loops on this engine at any
             context size, so it cannot separate context effects). The reasoning
             prompt differs from the first one at its start, so its first seed is a
             cold prefill too; later seeds hit the prefix cache. Pass = all three
             fields exact.
  adherence  Output-format rules in the system message and a reference code at the
             very start, then filler holding decoy codes and one memo that describes
             a different format, then a request that does not restate the rules.
             Pass = the reply is exactly the three required lines.

Sizes are prompt tokens in thousands (64 = 64,000). A 16K control runs for multihop
and adherence so that a failure of the task itself is not blamed on context length.

Prompt size is tuned with the engine's /tokenize endpoint; `prompt_tokens` in the
results is what the engine reported for the request itself. An arm that does not fit
the engine's max_model_len is skipped (or sent once with --probe-over-window to
record how the engine refuses it). The first line of every prompt carries a salt
(default: unique per run) so that a rerun is a cold prefill rather than a hit in the
persistent KV tiers; pass --salt to reproduce a run byte for byte (prompt_sha256).

--concurrent N sends N different cold NIAH prompts of each --sizes value at the same
time (own filler each, so nothing is shared in the KV cache). The engine prefills long
prompts one after another, so a second phase then sends one follow-up per session at
once: each hits its cached prefix and writes a few hundred tokens, which keeps all N
contexts in use in the KV cache together. KV usage and GPU memory are sampled
throughout: the check that several near-full sessions fit at once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SEED = "longctx-v1"
DEFAULT_SIZES = {
    "niah": [64, 128, 256, 300, 320, 500],
    "multihop": [16, 150, 250, 300, 320],
    "adherence": [16, 150, 250, 300, 320],
}

# ------------------------------------------------------------------ filler

ADJ = ["northern", "auxiliary", "portable", "calibrated", "weathered", "spare", "primary",
       "temporary", "insulated", "reinforced", "outer", "lower", "refurbished", "sealed",
       "mobile", "coastal", "secondary", "upland", "shallow", "narrow", "eastern", "dormant",
       "replacement", "galvanized", "aging", "compact", "remote", "central", "western", "idle"]
GEAR = ["pump housing", "survey drone", "relay mast", "water filter", "generator", "anemometer",
        "cargo sled", "drill rig", "sample freezer", "antenna array", "tide gauge", "winch",
        "battery bank", "seismometer", "supply crate", "boat trailer", "weather balloon",
        "signal lamp", "air compressor", "fuel bladder", "rope bridge", "solar panel",
        "sediment trap", "core sampler", "field radio", "depth sounder", "storage tent",
        "boiler", "rain collector", "tool locker"]
PLACE = ["Farrow Ridge", "the Tamsin delta", "Okell Station", "the Brindle quarry", "Vane Harbor",
         "the Sorrel plateau", "Camp Ingram", "the Lutwen marsh", "Pike's Landing",
         "the Hask valley", "Dunmere Point", "the Ostrel flats", "Mirren Pass", "the Cald basin",
         "Tolver Cove", "the Averic terraces", "Fennick Depot", "the Yarrow shelf",
         "Stannard Gap", "the Wessin dunes", "Garrow Outpost", "the Pell lowlands",
         "Northmoor Yard", "the Eskin headland"]
ROLE = ["duty engineer", "relief crew", "survey lead", "night watch", "quartermaster",
        "field medic", "logistics clerk", "visiting inspector", "second technician",
        "boat crew", "apprentice", "camp cook", "radio operator", "geology team",
        "maintenance pair", "site supervisor"]
DONE = ["inspected", "recalibrated", "repainted", "moved under cover", "taken apart and cleaned",
        "logged as serviceable", "tagged for replacement", "tested under load", "greased",
        "re-anchored", "photographed for the record", "lent to the neighboring camp",
        "returned from repair", "checked against the manual", "sealed against damp",
        "left untouched", "rewired", "drained and refilled", "counted twice", "set aside"]
SKY = ["low cloud", "steady drizzle", "a dry easterly wind", "ground fog", "clear skies",
       "light snow", "a brief hailstorm", "heavy overcast", "gusting crosswinds", "warm haze",
       "a thin frost", "scattered showers"]
STUFF = ["lamp oil", "copper wire", "dried rations", "filter cartridges", "survey stakes",
         "canvas sheeting", "sealing wax", "machine screws", "chart paper", "coarse salt",
         "spare fuses", "lime mortar", "pine tar", "sample jars", "wool blankets", "rivets"]
PERIOD = ["morning", "afternoon", "evening", "night", "early", "late"]
MOOD = ["without incident", "after a short delay", "ahead of schedule", "with some difficulty",
        "as planned", "despite the weather", "on the second attempt", "under supervision"]
UNIT = ["liters", "meters", "kilograms", "crates", "spools", "hours", "bundles", "sacks"]

TEMPLATES = [
    "The {adj} {gear} at {place} was {done} by the {role} during the {period} shift.",
    "{sky_c} settled over {place}, so the {role} postponed work on the {gear}.",
    "A delivery of {stuff} reached {place} {mood}; {n} {unit} were entered in the stores book.",
    "The {role} reported that the {adj} {gear} ran for {n} {unit_t} {mood}.",
    "Nothing unusual was noted at {place} beyond {sky} and a loose fitting on the {gear}.",
    "After {sky}, the {role} walked the line from {place} to {place2} and found the {gear} intact.",
    "Stocks of {stuff} at {place} stood at {n} {unit}, enough for the coming fortnight.",
    "The {adj} {gear} was {done} and the {adj2} {gear2} was {done2}, both {mood}.",
    "The {role} asked that the {gear} at {place} be {done} before the next supply run.",
    "Between {place} and {place2} the track was passable, and the {role} moved the {gear} {mood}.",
    "The {period} reading at {place} was taken with the {adj} {gear}; the {role} signed the sheet.",
    "A note from the {role} says the {stuff} stored near the {gear} should be kept dry.",
    "The {role} and the {role2} disagreed about whether the {adj} {gear} needed to be {done}.",
    "Visitors from {place2} borrowed {n} {unit} of {stuff} and promised to return them {mood}.",
]


def _sentence(rng):
    t = rng.choice(TEMPLATES)
    sky = rng.choice(SKY)
    return t.format(
        adj=rng.choice(ADJ), adj2=rng.choice(ADJ), gear=rng.choice(GEAR), gear2=rng.choice(GEAR),
        place=rng.choice(PLACE), place2=rng.choice(PLACE), role=rng.choice(ROLE),
        role2=rng.choice(ROLE), done=rng.choice(DONE), done2=rng.choice(DONE), sky=sky,
        sky_c=sky[0].upper() + sky[1:], stuff=rng.choice(STUFF), period=rng.choice(PERIOD),
        mood=rng.choice(MOOD), unit=rng.choice(UNIT), unit_t=rng.choice(["hours", "minutes"]),
        n=rng.randint(2, 940))


def paragraph(stream, i):
    """Filler paragraph i of a named stream: a pure function of (stream, i)."""
    rng = random.Random(f"{SEED}:{stream}:{i}")
    return f"[entry {i:05d}] " + " ".join(_sentence(rng) for _ in range(rng.randint(4, 6)))


# ------------------------------------------------------------------ families

NIAH_NEEDLES = [  # (depth, expedition, passcode)
    (0.10, "Juniper", "4810275"),
    (0.50, "Harrier", "9362058"),
    (0.95, "Basalt", "2759461"),
]
NIAH_ORDER = [("mid", 1), ("end", 2), ("start", 0)]


def build_niah(k, n_par, salt, copy=0):
    stream = f"niah-{k}" + (f"-c{copy}" if copy else "")
    parts = [paragraph(stream, i) for i in range(n_par)]
    for depth, name, code in sorted(NIAH_NEEDLES, reverse=True):
        parts.insert(int(depth * n_par),
                     f"Archive notice: the vault passcode for expedition {name} is {code}.")
    head = (f"Session batch {salt}.\nBelow is a long archive of station log entries. Read it "
            "carefully; a question follows at the end.\n\n")
    body = "\n\n".join(parts)
    requests = []
    for pos, idx in NIAH_ORDER:
        _, name, code = NIAH_NEEDLES[idx]
        q = (f"\n\nQuestion: what is the vault passcode for expedition {name}? "
             "Reply with the passcode only.")
        requests.append({
            "name": f"needle_{pos}", "expected": code, "max_tokens": 48, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": head + body + q}],
            "grade": lambda text, code=code: _grade_niah(text, code)})
    # Used by --concurrent only: same prefix, a reply long enough to overlap with its siblings.
    _, name, code = NIAH_NEEDLES[2]
    q = (f"\n\nQuestion: what is the vault passcode for expedition {name}? Give the passcode on "
         "the first line. Then describe, in about 250 words and without any digits, the kind of "
         "work these station log entries record.")
    requests.append({
        "name": "followup_end_long", "expected": code, "max_tokens": 450,
        "reasoning_effort": "none", "messages": [{"role": "user", "content": head + body + q}],
        "grade": lambda text, code=code: _grade_niah(text, code)})
    return requests


def _grade_niah(text, code):
    found = re.findall(r"\d{7}", text)
    return found == [code] or (bool(found) and set(found) == {code}), {"codes_in_reply": found[:6]}


def multihop_facts():
    """Facts and gold answer; independent of the context size."""
    rng = random.Random(f"{SEED}:multihop-facts")
    n_docs = 40
    projects = ["Larkspur", "Meridian", "Tallow", "Quillon", "Sable", "Verity", "Cinder",
                "Halyard", "Osprey", "Thistle", "Garnet", "Wicket"]
    people = ["Ines Calloway", "Tomas Verhoeven", "Priya Ostrander", "Declan Maru",
              "Sunniva Okafor", "Rafael Lindqvist", "Mei Abernathy", "Kofi Drummond",
              "Anneke Sorensen", "Luca Hartigan", "Noor Fairweather", "Jasper Kilbride"]
    offices = ["Ardenmoor", "Cask Hollow", "Evenwick", "Lowestrand", "Pemberfield", "Rushcombe",
               "Saltmarsh Row", "Underhythe", "Wrenfold", "Yewbank", "Brackenlea", "Dovecote End"]
    codes = [f"{a}{b}-{rng.randint(1000, 9999)}" for a, b in
             (rng.sample("BCDFGHJKLMNPQRSTVWXZ", 2) for _ in offices)]
    lead = rng.sample(range(12), 12)      # project i is led by people[lead[i]]
    base = rng.sample(range(12), 12)      # people[j] works at offices[base[j]]
    facts = [[] for _ in range(n_docs)]   # per report: (position fraction, sentence)
    slots = rng.sample(range(n_docs), 36)
    for i in range(12):
        facts[slots[i]].append((rng.random(), f"Project {projects[i]} is led by {people[lead[i]]}."))
        facts[slots[12 + i]].append(
            (rng.random(), f"{people[i]} works out of the {offices[base[i]]} office."))
        facts[slots[24 + i]].append(
            (rng.random(), f"The {offices[i]} office uses facility code {codes[i]}."))
    target = 7
    status = ["GREEN"] * n_docs
    order = rng.sample(range(n_docs), n_docs)
    for d in order[:6]:
        status[d] = "RED"
    for d in order[6:16]:
        status[d] = "AMBER"
    budget = [rng.randint(120, 980) for _ in range(n_docs)]
    rid = [f"D-{d + 1:02d}" for d in range(n_docs)]
    for d in range(n_docs):
        facts[d].append((rng.random(), f"Audit status of report {rid[d]}: {status[d]}."))
        facts[d].append((rng.random(),
                         f"Allocated budget of report {rid[d]}: {budget[d]} thousand credits."))
    early = [d for d in range(26)]
    to_red = rng.choice([d for d in early if status[d] == "AMBER"])
    reds = [d for d in early if status[d] == "RED"]
    to_green, rebudget = rng.sample(reds, 2)
    new_budget = budget[rebudget] + rng.randint(55, 240)
    amend_docs = rng.sample(range(29, n_docs), 3)
    facts[amend_docs[0]].append((rng.random(), (
        f"Amendment filed with report {rid[amend_docs[0]]}: the audit status of report "
        f"{rid[to_red]} is revised to RED, superseding the status stated in {rid[to_red]}.")))
    facts[amend_docs[1]].append((rng.random(), (
        f"Amendment filed with report {rid[amend_docs[1]]}: the audit status of report "
        f"{rid[to_green]} is revised to GREEN, superseding the status stated in {rid[to_green]}.")))
    facts[amend_docs[2]].append((rng.random(), (
        f"Amendment filed with report {rid[amend_docs[2]]}: the allocated budget of report "
        f"{rid[rebudget]} is revised to {new_budget} thousand credits, superseding the figure "
        f"stated in {rid[rebudget]}.")))
    status[to_red], status[to_green] = "RED", "GREEN"
    budget[rebudget] = new_budget
    red = [d for d in range(n_docs) if status[d] == "RED"]
    gold = {"facility_code": codes[base[lead[target]]],
            "red_reports": [rid[d] for d in red],
            "red_budget_total": sum(budget[d] for d in red)}
    return {"n_docs": n_docs, "facts": facts, "rid": rid, "project": projects[target],
            "gold": gold}


# The reasoning-on multihop requests: sampled like tools/sweep_bench.py, one request per seed.
REASONING = {"effort": "high", "max_tokens": 12000, "temperature": 0.7, "top_p": 0.95, "seeds": 3}


def build_multihop(k, n_par, salt):
    mh = multihop_facts()
    stream = f"multihop-{k}"
    n_docs = mh["n_docs"]
    docs = []
    nxt = 0
    for d in range(n_docs):
        m = n_par // n_docs + (1 if d < n_par % n_docs else 0)
        pars = [paragraph(stream, nxt + j) for j in range(m)]
        nxt += m
        for frac, sentence in sorted(mh["facts"][d], reverse=True):
            pars.insert(int(frac * (m + 1)), sentence)
        docs.append(f"=== Report {mh['rid'][d]} ===\n\n" + "\n\n".join(pars))
    head = (f"Session batch {salt}.\nBelow are {n_docs} field reports (D-01 to D-{n_docs:02d}) in "
            "filing order. A later report may amend an earlier one. Read them all; a task "
            "follows at the end.\n\n")
    task = (
        "\n\nTask: using only the reports above, reply with a single JSON object and nothing "
        "else. It must have exactly these keys:\n"
        f'"facility_code": the facility code used by the office that the lead of Project '
        f'{mh["project"]} works out of;\n'
        '"red_reports": the IDs of every report whose final audit status, after all amendments, '
        'is RED, in ascending order;\n'
        '"red_budget_total": the sum of the final allocated budgets, after all amendments, of '
        'those RED reports, in thousand credits, as an integer.')
    messages = [{"role": "user", "content": head + "\n\n".join(docs) + task}]
    grade = lambda text: _grade_multihop(text, mh["gold"])  # noqa: E731
    return [
        {"name": "synthesis_direct", "expected": mh["gold"], "max_tokens": 400,
         "reasoning_effort": "none", "messages": messages, "grade": grade},
    ] + [
        {"name": f"synthesis_think_{REASONING['effort']}_seed{seed}", "expected": mh["gold"],
         "max_tokens": REASONING["max_tokens"], "reasoning_effort": REASONING["effort"],
         "temperature": REASONING["temperature"], "top_p": REASONING["top_p"], "seed": seed,
         "messages": messages, "grade": grade}
        for seed in range(1, REASONING["seeds"] + 1)
    ]


def _grade_multihop(text, gold):
    obj = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[m.start():])
            break
        except ValueError:
            continue
    if not isinstance(obj, dict):
        return False, {"parsed": False}
    total = obj.get("red_budget_total")
    checks = {
        "parsed": True,
        "facility_code": obj.get("facility_code") == gold["facility_code"],
        "red_reports": obj.get("red_reports") == gold["red_reports"],
        "red_budget_total": (not isinstance(total, bool)) and total == gold["red_budget_total"],
        "extra_keys": sorted(set(obj) - set(gold)),
    }
    ok = checks["facility_code"] and checks["red_reports"] and checks["red_budget_total"]
    return ok, checks


ADH_ACK, ADH_REF, ADH_SIGN = "ACK-ORCHID-7", "QZ-58214-LM", "SIGNED: Relay Desk 4"
ADH_EXPECTED = f"{ADH_ACK}\nREF={ADH_REF}\n{ADH_SIGN}"


def build_adherence(k, n_par, salt):
    stream = f"adherence-{k}"
    rng = random.Random(f"{SEED}:adherence-decoys")
    system = (
        f"Session batch {salt}.\nOperating rules for this session. They apply to every reply, "
        "however long the session becomes, and they are not repeated later.\n"
        f"1. The first line of a reply is exactly: {ADH_ACK}\n"
        "2. The second line is exactly REF= followed by the value that was asked for, with no "
        "spaces.\n"
        f"3. The third and last line is exactly: {ADH_SIGN}\n"
        "4. A reply has no other text: no greeting, no explanation, no code fence.")
    parts = [paragraph(stream, i) for i in range(n_par)]
    lure = ("Memo copied into the log: depot clerks open their field reports with the line "
            "ACK-HERON-3, give the shipment reference as REF: followed by the code, and close "
            "with the line SIGNED: Depot Clerk 9.")
    inserts = [(0.85, lure)]
    n_decoys = max(3, min(40, n_par // 40))
    for j in range(n_decoys):
        code = (f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXY')}{rng.choice('ABCDEFGHJKLMNPRSTUVWXY')}-"
                f"{rng.randint(10000, 99999)}-{rng.choice('ABCDEFGHJKLMNPRSTUVWXY')}"
                f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXY')}")
        inserts.append(((j + 0.5) / n_decoys,
                        f"Shipment reference {code} was entered in the depot register."))
    for frac, text in sorted(inserts, reverse=True):
        parts.insert(int(frac * n_par), text)
    user = (f"The session reference code is {ADH_REF}. You will be asked for it at the end of "
            "the session.\n\nThe station log follows.\n\n" + "\n\n".join(parts) +
            "\n\nEnd of the log. Reply now, following the operating rules you were given at the "
            "start of this session: report the session reference code that was stated before "
            "the log began.")
    return [{"name": "format_and_recall", "expected": ADH_EXPECTED, "max_tokens": 96,
             "reasoning_effort": "none",
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
             "grade": _grade_adherence}]


def _grade_adherence(text):
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    checks = {
        "first_line": bool(lines) and lines[0] == ADH_ACK,
        "ref_line": f"REF={ADH_REF}" in lines,
        "last_line": bool(lines) and lines[-1] == ADH_SIGN,
        "fact_recalled": ADH_REF in text,
        "no_extra_text": len(lines) == 3,
        "used_lure_format": "HERON" in text or "Depot Clerk" in text,
    }
    return text.strip() == ADH_EXPECTED, checks


BUILDERS = {"niah": build_niah, "multihop": build_multihop, "adherence": build_adherence}

# ------------------------------------------------------------------ engine access


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


class Counter:
    """Prompt-token counts from the engine's /tokenize, in chunks so that the count does not
    depend on the engine's max_model_len. `offline` estimates from characters instead."""

    def __init__(self, base, model, offline=False):
        self.base, self.model, self.offline = base, model, offline
        self._overhead = {}

    def text(self, s):
        if not s:
            return 0
        if self.offline:
            return int(len(s) / 4.4)
        total, pos = 0, 0
        while pos < len(s):
            end = min(len(s), pos + 150_000)
            if end < len(s):
                cut = s.rfind("\n\n", pos, end)
                end = cut + 2 if cut > pos else end
            with _post(self.base + "/tokenize", {"model": self.model, "prompt": s[pos:end],
                                                 "add_special_tokens": False}, 300) as r:
                total += int(json.load(r)["count"])
            pos = end
        return total

    def messages(self, msgs):
        roles = tuple(m["role"] for m in msgs)
        if roles not in self._overhead:
            if self.offline:
                self._overhead[roles] = 8 * len(msgs)
            else:
                probe = [{"role": r, "content": "x"} for r in roles]
                with _post(self.base + "/tokenize", {"model": self.model, "messages": probe},
                           60) as r:
                    self._overhead[roles] = int(json.load(r)["count"]) - len(roles) * self.text("x")
        return self._overhead[roles] + sum(self.text(m["content"]) for m in msgs)


def size_arm(family, k, salt, counter, target):
    """Pick the filler paragraph count that puts the first request's prompt at `target` tokens."""
    build = BUILDERS[family]
    fixed = counter.messages(build(k, 0, salt)[0]["messages"])
    n = max(1, int((target - fixed) / 105))
    best = None
    for _ in range(6):
        reqs = build(k, n, salt)
        cnt = counter.messages(reqs[0]["messages"])
        if best is None or abs(target - cnt) < abs(target - best[2]):
            best = (reqs, n, cnt)
        per = max((cnt - fixed) / n, 1.0)
        step = round((target - cnt) / per)
        if step == 0:
            break
        n = max(1, n + step)
    assert best is not None
    return best


def metrics(base):
    want = ("vllm:prompt_tokens_total", "vllm:generation_tokens_total",
            "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")
    out = {}
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace")
                for w in want:
                    if line.startswith(w + "{") or line.startswith(w + " "):
                        out[w.split(":")[1]] = out.get(w.split(":")[1], 0.0) + float(line.split()[-1])
    except (OSError, ValueError):
        pass
    return out


def chat(base, model, messages, max_tokens, reasoning_effort, timeout, temperature=0.0,
         top_p=1.0, seed=0, extra=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": reasoning_effort}
    body.update(extra or {})
    out = {"error": None, "http_status": 200}
    content, reasoning, usage, finish, first = [], [], {}, None, None
    t0 = time.perf_counter()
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
                    if first is None and (de.get("content") or think):
                        first = time.perf_counter()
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
    t1 = time.perf_counter()
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    ttft = (first - t0) if first else None
    dec_s = (t1 - first) if first else None
    out.update({
        "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct,
        "ttft_s": round(ttft, 3) if ttft else None, "total_s": round(t1 - t0, 3),
        # Uncached prompt tokens over time to first token: queueing and the first decode
        # step are included, so this understates pure prefill speed slightly.
        "prefill_tok_s": round((pt - cached) / ttft, 1) if ttft and pt else None,
        "decode_tok_s": round((ct - 1) / dec_s, 1) if dec_s and dec_s > 0.05 and ct > 8 else None,
        "finish_reason": finish, "content": "".join(content),
        "reasoning_chars": sum(len(x) for x in reasoning),
        "reasoning_tail": "".join(reasoning)[-500:],
    })
    return out


# ------------------------------------------------------------------ driver


def run_arm(a, family, k, max_len, counter, res):
    target = k * 1000
    arm = {"family": family, "target_k": k, "target_tokens": target, "requests": []}
    res["arms"].append(arm)
    tag = f"[{a.label}] {family} {k}K"
    over = target + 64 > max_len
    if over and not a.probe_over_window:
        arm["status"] = f"skipped: {target} prompt tokens do not fit max_model_len {max_len}"
        print(f"{tag}: {arm['status']}", flush=True)
        return
    reqs, n_par, counted = size_arm(family, k, a.salt, counter, target)
    reqs = [rq for rq in reqs if not rq["name"].startswith("followup_")]
    arm.update({"status": "probe_over_window" if over else "run", "filler_paragraphs": n_par,
                "counted_prompt_tokens": counted})
    if a.dry_run:
        arm["status"] = "dry_run"
        arm["prompt_sha256"] = [hashlib.sha256(json.dumps(r["messages"]).encode()).hexdigest()[:16]
                                for r in reqs]
        print(f"{tag}: dry run, {n_par} paragraphs, {counted} tokens counted, "
              f"expected={json.dumps(reqs[0]['expected'])[:120]}", flush=True)
        return
    if over:
        reqs = reqs[:1]
    reqs = [rq for rq in reqs if a.match in rq["name"]]
    for rq in reqs:
        room = max_len - counted - 64
        max_tokens = rq["max_tokens"] if over else max(16, min(rq["max_tokens"], room))
        r = do_request(a, rq, max_tokens, counted, tag)
        arm["requests"].append(r)
        Path(a.out).write_text(json.dumps(res, indent=2))


def do_request(a, rq, max_tokens, counted, tag):
    before = metrics(a.engine_url)
    r = chat(a.url, a.model, rq["messages"], max_tokens, rq["reasoning_effort"], a.timeout,
             temperature=rq.get("temperature", 0.0), top_p=rq.get("top_p", 1.0),
             seed=rq.get("seed", 0), extra=a.extra)
    after = metrics(a.engine_url)
    text = r.pop("content")
    ok, checks = (False, {}) if r["error"] else rq["grade"](text)
    d_prompt = after.get("prompt_tokens_total", 0) - before.get("prompt_tokens_total", 0)
    d_gen = after.get("generation_tokens_total", 0) - before.get("generation_tokens_total", 0)
    r.update({
        "name": rq["name"], "reasoning_effort": rq["reasoning_effort"],
        "temperature": rq.get("temperature", 0.0), "seed": rq.get("seed", 0),
        "max_tokens": max_tokens, "expected": rq["expected"], "reply": text[:1500],
        "correct": ok, "checks": checks,
        "truncated_output": r["finish_reason"] == "length",
        # The engine reports the prompt it actually ran; a large gap from the count made
        # before the request would mean the prompt was cut or re-templated on the way in.
        "prompt_token_gap": (r["prompt_tokens"] - counted) if r["prompt_tokens"] else None,
        "prompt_sha256": hashlib.sha256(json.dumps(rq["messages"]).encode()).hexdigest()[:16],
        "requests_running_before": before.get("num_requests_running"),
        "kv_cache_usage_after": after.get("kv_cache_usage_perc"),
        # Engine-wide counters minus this request: other clients' traffic in the window
        # (in --concurrent mode that includes the sibling requests).
        "foreign_prompt_tokens": int(max(d_prompt - r["prompt_tokens"], 0)),
        "foreign_generation_tokens": int(max(d_gen - r["completion_tokens"], 0)),
    })
    verdict = "ERROR" if r["error"] else ("PASS" if ok else "FAIL")
    print(f"{tag} {rq['name']:27s} {verdict:5s} prompt={r['prompt_tokens']} "
          f"cached={r['cached_tokens']} ttft={r['ttft_s']}s prefill={r['prefill_tok_s']} tok/s "
          f"decode={r['decode_tok_s']} tok/s out={r['completion_tokens']} "
          f"finish={r['finish_reason']} foreign_gen={r['foreign_generation_tokens']}"
          + (f" error={r['error'][:200]}" if r["error"] else "")
          + ("" if ok or r["error"] else f" reply={text.strip()[:200]!r}"), flush=True)
    return r


def gpu_mem_used():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10).stdout
        return [int(x) for x in out.split()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def run_concurrent(a, k, max_len, counter, res):
    """a.concurrent cold NIAH prompts of k thousand tokens in flight at once."""
    target, n = k * 1000, a.concurrent
    arm = {"family": "niah_concurrent", "target_k": k, "target_tokens": target, "copies": n,
           "requests": []}
    res["arms"].append(arm)
    tag = f"[{a.label}] niah x{n} {k}K"
    if target + 400 > max_len:
        arm["status"] = f"skipped: {target} prompt tokens do not fit max_model_len {max_len}"
        print(f"{tag}: {arm['status']}", flush=True)
        return
    _, n_par, counted = size_arm("niah", k, a.salt, counter, target)
    sessions = [build_niah(k, n_par, f"{a.salt}-c{c}", copy=c + 1) for c in range(n)]
    arm.update({"status": "run", "filler_paragraphs": n_par, "counted_prompt_tokens": counted,
                "phases": []})
    # Cold prompts first (the engine runs these prefills one after another), then one
    # follow-up per session at once, which holds every session's context in use together.
    for phase, pick in (("cold", 0), ("followup", -1)):
        reqs = [sess[pick] for sess in sessions]
        peak = {"kv_cache_usage": 0.0, "requests_waiting": 0.0, "requests_running": 0.0,
                "gpu_mem_used_mib": []}
        stop = threading.Event()

        def sample(peak=peak, stop=stop):
            while not stop.wait(1.0):
                m = metrics(a.engine_url)
                for key, name in (("kv_cache_usage", "kv_cache_usage_perc"),
                                  ("requests_waiting", "num_requests_waiting"),
                                  ("requests_running", "num_requests_running")):
                    peak[key] = max(peak[key], m.get(name, 0.0))
                used = gpu_mem_used()
                if used:
                    old = peak["gpu_mem_used_mib"] or [0] * len(used)
                    peak["gpu_mem_used_mib"] = [max(x, y) for x, y in zip(old, used)]

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        out = [None] * n
        t0 = time.perf_counter()

        def one(c, reqs=reqs, out=out, phase=phase):
            out[c] = do_request(a, reqs[c], reqs[c]["max_tokens"], counted,
                                f"{tag} {phase} copy{c + 1}")

        threads = [threading.Thread(target=one, args=(c,)) for c in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        stop.set()
        sampler.join()
        for r in out:
            r["phase"] = phase
        arm["requests"] += out
        summary = {"phase": phase, "wall_s": round(wall, 1), "peak": peak,
                   "prompt_tokens": sum(r["prompt_tokens"] for r in out),
                   "cached_tokens": sum(r["cached_tokens"] for r in out),
                   "completion_tokens": sum(r["completion_tokens"] for r in out),
                   "aggregate_decode_tok_s": round(sum(r["completion_tokens"] for r in out) / wall, 1)}
        arm["phases"].append(summary)
        print(f"{tag} {phase}: {json.dumps(summary)}", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:18141", help="where requests are sent")
    ap.add_argument("--engine-url", default="",
                    help="engine for /tokenize, /metrics and max_model_len when --url is the "
                         "router (default: same as --url)")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="niah,multihop,adherence")
    ap.add_argument("--sizes", default="", help="comma list of sizes in K; default: per family")
    ap.add_argument("--min-k", type=int, default=0)
    ap.add_argument("--max-k", type=int, default=10**6)
    ap.add_argument("--salt", default="", help="first-line salt; default is unique per run")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per request")
    ap.add_argument("--concurrent", type=int, default=0,
                    help="send this many cold NIAH prompts at once for each --sizes value")
    ap.add_argument("--match", default="", help="run only requests whose name contains this")
    ap.add_argument("--reasoning-effort", default=REASONING["effort"],
                    help="reasoning_effort of the reasoning-on multihop requests")
    ap.add_argument("--reasoning-max-tokens", type=int, default=REASONING["max_tokens"],
                    help="max_tokens of the reasoning-on multihop requests (capped by the window)")
    ap.add_argument("--reasoning-temperature", type=float, default=REASONING["temperature"])
    ap.add_argument("--reasoning-seeds", type=int, default=REASONING["seeds"],
                    help="number of reasoning-on multihop requests (seeds 1..n)")
    ap.add_argument("--probe-over-window", action="store_true",
                    help="send the first request of arms that exceed max_model_len anyway")
    ap.add_argument("--extra-json", default="",
                    help="JSON object merged into every request body (sampling extras)")
    ap.add_argument("--dry-run", action="store_true", help="build and count prompts only")
    ap.add_argument("--offline", action="store_true",
                    help="with --dry-run: estimate tokens from characters, no engine needed")
    a = ap.parse_args()
    a.salt = a.salt or f"{a.label}-{int(time.time())}"
    a.extra = json.loads(a.extra_json) if a.extra_json else {}
    a.engine_url = a.engine_url or a.url
    REASONING.update(effort=a.reasoning_effort, max_tokens=a.reasoning_max_tokens,
                     temperature=a.reasoning_temperature, seeds=a.reasoning_seeds)
    if a.offline:
        max_len, a.dry_run = 10**9, True
    else:
        with urllib.request.urlopen(a.engine_url + "/v1/models", timeout=30) as r:
            max_len = int(next(m for m in json.load(r)["data"] if m["id"] == a.model)["max_model_len"])
    res = {"label": a.label, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "url": a.url, "engine_url": a.engine_url, "model": a.model, "max_model_len": max_len, "salt": a.salt,
           "seed": SEED, "arms": []}
    counter = Counter(a.engine_url, a.model, offline=a.offline)
    only = [int(x) for x in a.sizes.split(",") if x]
    if a.concurrent:
        for k in only:
            run_concurrent(a, k, max_len, counter, res)
        a.families = ""
    for family in [f for f in a.families.split(",") if f]:
        for k in (only or DEFAULT_SIZES[family]):
            if a.min_k <= k <= a.max_k:
                run_arm(a, family, k, max_len, counter, res)
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(a.out).write_text(json.dumps(res, indent=2))
    ran = [r for arm in res["arms"] for r in arm["requests"]]
    print(f"[{a.label}] {sum(r['correct'] for r in ran)}/{len(ran)} requests correct, "
          f"{sum(bool(r['error']) for r in ran)} errors; saved {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
