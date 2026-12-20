#!/usr/bin/env python3
"""Before/after table of the -sw4 A/B windows from results/sweep-20261219/<label>-*.json
(written by tools/sw4_measure.sh).   sw4_table.py [--dir DIR] label [label ...]"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def row(d: Path, label: str) -> dict:
    out: dict = {"label": label}
    bench = load(d / f"{label}-bench.json") or {}
    for key, name in (("spec_decode_solo", "solo"), ("spec_decode_greedy", "greedy")):
        s = bench.get(key) or {}
        out[f"{name}_ms_step"] = s.get("ms_per_step")
        out[f"{name}_tok_s"] = s.get("pooled_decode_tok_s")
        out[f"{name}_tok_step"] = s.get("tokens_per_step")
        out[f"{name}_foreign"] = s.get("foreign_token_share")
    c4 = load(d / f"{label}-c4.json") or {}
    out["c4_agg_tok_s"] = c4.get("median_agg_tok_s")
    out["c4_ms_row"] = c4.get("median_ms_per_draft_row")
    out["c4_reps"] = [r.get("agg_tok_s") for r in c4.get("reps", [])]
    for p in ("fresh", "hot", "hot2"):
        pre = load(d / f"{label}-prefill-{p}.json") or {}
        for arm in pre.get("arms", []):
            out[f"prefill_{p}_{arm['arm'].split(':')[1]}k"] = arm.get("prefill_tok_s")
        out.setdefault("kv_tokens", pre.get("kv_capacity_tokens"))
    lat: dict[int, list[float]] = {}
    for i in (1, 2, 3):
        v = load(d / f"{label}-vision-lat{i}.json") or {}
        for e in v.get("latency", []):
            t = e.get("ttft_s", e.get("ttft"))
            if t is not None:
                lat.setdefault(e["images"], []).append(t)
    for n, ts in sorted(lat.items()):
        out[f"vision_ttft_{n}"] = ts
        out[f"vision_ttft_{n}_warm_median"] = round(statistics.median(ts[1:] or ts), 3)
    acc = (load(d / f"{label}-vision-acc.json") or {}).get("accuracy_summary")
    if acc:
        out["vision_acc"] = f"{acc['tasks_correct']}/{acc['tasks']} tasks, {acc['fields_correct']}/{acc['fields']} fields"
    boot = load(d / f"{label}-boot-after.json") or {}
    out["kv_tokens"] = boot.get("gpu_kv_tokens") or out.get("kv_tokens")
    out["boot_total_s"] = boot.get("boot_total_s")
    out["image"] = boot.get("container_image")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent.parent / "results/sweep-20261219"))
    ap.add_argument("labels", nargs="+")
    a = ap.parse_args()
    rows = [row(Path(a.dir), label) for label in a.labels]
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    width = max(len(k) for k in keys)
    for k in keys:
        print(f"{k:<{width}}  " + " | ".join(f"{str(r.get(k, '')):>24.24}" if not isinstance(r.get(k), list)
                                              else f"{str(r.get(k)):>24}" for r in rows))


if __name__ == "__main__":
    main()
