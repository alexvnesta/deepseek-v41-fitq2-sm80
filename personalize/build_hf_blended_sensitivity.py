#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Synthesize a domain-weighted + Unsloth-3.24M-stabilized FITQ 2.0 sensitivity map.

Combines:
  1. ``veau/DeepSeek-V4.1-Flash-1214-FITQ2-stage`` 7-domain Fisher sensitivity
     (``expert_fisher.by_domain`` + ``domain_units``), re-weighted toward engineering,
     agentic tool-use, and biomedical/STEM workloads while preserving general floors.
  2. ``unsloth/DeepSeek-V4.1-Flash-1214-GGUF`` 3.24M-token ``imatrix`` routing counts
     (50/50 frequency stabilization so 128-row sampling noise never starves hot experts).
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = {
    "code": 0.22,
    "agentic": 0.22,
    "stem": 0.20,
    "structured": 0.12,
    "chat": 0.10,
    "raw_anchor": 0.08,
    "multilingual": 0.06,
}


def build_blended_sensitivity(
    veau_sens_path: Path,
    unsloth_counts_path: Path,
    out_sens_path: Path,
    *,
    domain_weights: dict[str, float] = DEFAULT_DOMAIN_WEIGHTS,
    unsloth_alpha: float = 0.50,
) -> dict[str, float]:
    s = json.loads(veau_sens_path.read_text(encoding="utf-8"))
    u = json.loads(unsloth_counts_path.read_text(encoding="utf-8"))["counts"]
    out = copy.deepcopy(s)

    du = s["domain_units"]
    new_units = {}
    for uid, orig_curve in s["units"].items():
        if isinstance(orig_curve, dict):
            blended_curve = {}
            for wk, orig_v in orig_curve.items():
                num, den = 0.0, 0.0
                for dom, dw in domain_weights.items():
                    d_uid = du.get(dom, {}).get(uid)
                    if isinstance(d_uid, dict) and wk in d_uid:
                        num += dw * float(d_uid[wk])
                        den += dw
                blended_curve[wk] = (num / den) if den > 0 else float(orig_v)
            new_units[uid] = blended_curve
        else:
            new_units[uid] = orig_curve
    out["units"] = new_units

    ef = s["expert_fisher"]
    k0 = float(ef.get("eb_k0", 64.0))
    hits_by_dom = ef.get("hits_by_domain") or s["route_counts"]
    n_dom = len(domain_weights)

    new_blended: dict[str, dict[str, list[float]]] = {"gate_up": {}, "down": {}}
    corrs: list[float] = []
    for kind in ("gate_up", "down"):
        bd = ef["by_domain"][kind]
        for l in range(int(s["n_layers"])):
            lk = str(l)
            u_hits = np.asarray(u[lk], dtype=np.float64)
            u_hits_norm = u_hits / max(1e-12, float(u_hits.mean()))

            f_per_hit_w = np.zeros_like(u_hits)
            v_hits_w = np.zeros_like(u_hits)
            for dom, dw in domain_weights.items():
                f_dom = np.asarray(bd[dom][lk], dtype=np.float64)
                h_dom = np.asarray(hits_by_dom[dom][lk], dtype=np.float64)
                tot_h = float(h_dom.sum())
                prior = (float(f_dom.sum()) / tot_h) if tot_h > 0 else 0.0
                k_in = k0 / n_dom
                rate_eb = (f_dom + k_in * prior) / (h_dom + k_in)
                f_per_hit_w += dw * rate_eb
                v_hits_w += dw * (h_dom / max(1e-12, float(h_dom.mean())))

            hits_norm = (1.0 - unsloth_alpha) * v_hits_w + unsloth_alpha * u_hits_norm
            score = (np.maximum(hits_norm, 0.75) ** 0.25) * (np.maximum(f_per_hit_w, 0.0) ** 0.5)
            orig_bl = np.asarray(ef["blended_weights"][kind][lk], dtype=np.float64)
            if float(score.mean()) > 0 and float(orig_bl.mean()) > 0:
                score = score * (float(orig_bl.mean()) / float(score.mean()))
            new_blended[kind][lk] = [float(x) for x in score]
            corrs.append(float(np.corrcoef(score, orig_bl)[0, 1]))

    out["expert_fisher"]["blended_weights"] = new_blended
    out_sens_path.parent.mkdir(parents=True, exist_ok=True)
    out_sens_path.write_text(json.dumps(out), encoding="utf-8")
    return {"mean_corr_vs_veau": float(np.mean(corrs)), "min_corr_vs_veau": float(np.min(corrs))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--veau-sens", type=Path, required=True)
    ap.add_argument("--unsloth-counts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--unsloth-alpha", type=float, default=0.50)
    args = ap.parse_args()
    stats = build_blended_sensitivity(
        args.veau_sens, args.unsloth_counts, args.out, unsloth_alpha=args.unsloth_alpha
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
