#!/usr/bin/env python3
"""CPU-only analysis of DeepSeek-V4.1 text vs vision router biases (ffn.gate.bias vs ffn.gate.bias_vl).

Reads only safetensors headers plus the per-layer router tensors (``layers.N.ffn.gate.bias``,
``layers.N.ffn.gate.bias_vl``, ``layers.N.ffn.gate.weight``) through ``safe_open`` (mmap, no full shard
load, no GPU). Optionally joins the result with a real FITQ manifest to report which widths the
vision-favored experts received in a text-calibrated allocation, and emits a proposed protection set
plus an optional qf-widthmap/1 floor overlay.

Usage (ubuntuserver.local):
  /home/alex/work/fitq/.venv/bin/python personalize/analyze_vision_router_bias.py \
      --snapshot /data/hf_cache/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/<rev> \
      --manifest /data/fitq2_real_test/manifests/dsv41_2p60/fitq_manifest.json \
      --out /data/fitq2_real_test/computer_use_eval/router_bias_analysis.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

# Width ladder used by FITQ 2.0 routed experts (bits per weight).
CODE_BPW = {
    "fq0p5": 0.5, "fq0p75": 0.75, "fq1": 1.0, "fq1p25": 1.25, "fq1p5": 1.5, "fq1p75": 1.75,
    "fq2": 2.0, "fq2p5": 2.5, "fq3": 3.0, "fq3p5": 3.5, "fq4": 4.0, "fq4p5": 4.5, "fq5": 5.0,
    "fq5p5": 5.5, "fq6": 6.0,
}
# Measured in earlier audits: +1.00 bpw on all routed experts = ~63.3 GiB total (TP=2 -> /2 per GPU).
GIB_PER_BPW_ALL_EXPERTS = 63.3


def load_router(snapshot: Path) -> dict[int, dict[str, torch.Tensor]]:
    idx = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    rx = re.compile(r"^layers\.(\d+)\.ffn\.gate\.(bias|bias_vl|weight)$")
    by_file: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for k, f in idx.items():
        m = rx.match(k)
        if m:
            by_file[f].append((int(m.group(1)), m.group(2), k))
    out: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)
    for f, items in sorted(by_file.items()):
        with safe_open(str(snapshot / f), framework="pt", device="cpu") as fh:
            for layer, kind, key in items:
                out[layer][kind] = fh.get_tensor(key).float()
    return dict(sorted(out.items()))


def expert_widths(manifest: Path) -> dict[tuple[int, int], float]:
    """Mean bpw per (layer, expert) over its packed kinds (gate_up/down) from a real FITQ manifest."""
    t = json.loads(manifest.read_text())["tensors"]
    rx = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.")
    acc: dict[tuple[int, int], list[tuple[float, int]]] = defaultdict(list)
    for k, v in t.items():
        if v.get("kind") != "packed" or v.get("role") != "experts":
            continue
        m = rx.match(k)
        code = v.get("code")
        if not m or code not in CODE_BPW:
            continue
        shape = v.get("shape") or [1]
        n = int(math.prod(shape))
        acc[(int(m.group(1)), int(m.group(2)))].append((CODE_BPW[code], n))
    return {key: sum(b * n for b, n in xs) / max(1, sum(n for _, n in xs)) for key, xs in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--top-k", type=int, default=24, help="vision-favored experts per layer in the protection set")
    ap.add_argument("--floor-code", default="fq2")
    ap.add_argument("--write-floor-map", type=Path, default=None,
                    help="optional qf-widthmap/1-style floor overlay (keys use HF checkpoint names)")
    a = ap.parse_args()

    router = load_router(a.snapshot)
    widths = expert_widths(a.manifest) if a.manifest else {}
    floor_bpw = CODE_BPW[a.floor_code]
    per_layer = []
    protect: dict[int, list[int]] = {}
    all_corr = []
    for layer, d in router.items():
        if "bias" not in d or "bias_vl" not in d:
            per_layer.append({"layer": layer, "skipped": f"have {sorted(d)}"})
            continue
        b, bv = d["bias"], d["bias_vl"]
        n = b.numel()
        delta = bv - b
        dz = (delta - delta.mean()) / (delta.std() + 1e-12)
        corr = float(torch.corrcoef(torch.stack([b, bv]))[0, 1])
        all_corr.append(corr)
        order = torch.argsort(dz, descending=True)
        top = order[: a.top_k].tolist()
        protect[layer] = sorted(int(e) for e in top)
        pos = torch.clamp(delta - delta.median(), min=0)
        mass = pos[order]
        cum = torch.cumsum(mass, 0) / (mass.sum() + 1e-12)
        # How much does the vision bias reshuffle top-k membership under a flat score prior?
        k_route = 6
        flat_text = set(torch.argsort(b, descending=True)[:k_route * 8].tolist())
        flat_vis = set(torch.argsort(bv, descending=True)[:k_route * 8].tolist())
        rec = {
            "layer": layer, "n_experts": n,
            "bias_mean": float(b.mean()), "bias_std": float(b.std()),
            "bias_vl_mean": float(bv.mean()), "bias_vl_std": float(bv.std()),
            "delta_std": float(delta.std()),
            "delta_over_bias_std": float(delta.std() / (b.std() + 1e-12)),
            "corr_bias_bias_vl": corr,
            "n_dz_gt_2": int((dz > 2).sum()), "n_dz_gt_3": int((dz > 3).sum()),
            "top48_overlap_text_vs_vision": len(flat_text & flat_vis),
            "pos_delta_mass_top8": float(cum[7]), "pos_delta_mass_top24": float(cum[23]),
            "pos_delta_mass_top48": float(cum[47]),
            "top_vision_favored": [[int(e), round(float(dz[e]), 2)] for e in order[:8].tolist()],
        }
        if "weight" in d:
            w = d["weight"]
            rec["gate_weight_shape"] = list(w.shape)
            rn = w.norm(dim=1)
            rec["corr_rownorm_delta"] = float(torch.corrcoef(torch.stack([rn, delta]))[0, 1])
        if widths:
            wl = torch.tensor([widths.get((layer, e), float("nan")) for e in range(n)])
            ok = ~torch.isnan(wl)
            if ok.any():
                rec["manifest_mean_bpw_all"] = float(wl[ok].mean())
                sel = torch.tensor(top)
                ws = wl[sel]
                ws = ws[~torch.isnan(ws)]
                rec["manifest_mean_bpw_protect_set"] = float(ws.mean()) if ws.numel() else None
                rec["manifest_protect_below_floor"] = int((ws < floor_bpw - 1e-9).sum())
                rec["manifest_floor_deficit_bpw_sum"] = float(torch.clamp(floor_bpw - ws, min=0).sum())
                rec["corr_width_delta"] = float(torch.corrcoef(torch.stack([wl[ok], delta[ok]]))[0, 1])
                rec["corr_width_bias_text"] = float(torch.corrcoef(torch.stack([wl[ok], b[ok]]))[0, 1])
        per_layer.append(rec)

    n_layers = sum(1 for r in per_layer if "skipped" not in r)
    n_exp = next((r["n_experts"] for r in per_layer if "n_experts" in r), 384)
    gib_per_expert_bpw = GIB_PER_BPW_ALL_EXPERTS / max(1, n_layers * n_exp)
    n_prot = sum(len(v) for v in protect.values())
    deficit = sum(r.get("manifest_floor_deficit_bpw_sum", 0.0) for r in per_layer)
    summary = {
        "n_router_layers": n_layers, "n_experts": n_exp,
        "corr_bias_bias_vl_mean": sum(all_corr) / max(1, len(all_corr)),
        "corr_bias_bias_vl_min": min(all_corr) if all_corr else None,
        "corr_bias_bias_vl_max": max(all_corr) if all_corr else None,
        "protect_top_k_per_layer": a.top_k, "protect_floor_code": a.floor_code,
        "protect_n_experts": n_prot,
        "gib_per_expert_per_bpw": gib_per_expert_bpw,
        "worst_case_cost_gib_total_if_raised_from_fq1": n_prot * gib_per_expert_bpw * (floor_bpw - 1.0),
        "worst_case_cost_gib_per_gpu_tp2_if_raised_from_fq1": n_prot * gib_per_expert_bpw * (floor_bpw - 1.0) / 2,
    }
    if widths:
        summary["manifest"] = str(a.manifest)
        summary["manifest_protect_below_floor"] = sum(r.get("manifest_protect_below_floor", 0) for r in per_layer)
        summary["manifest_floor_cost_gib_total"] = deficit * gib_per_expert_bpw
        summary["manifest_floor_cost_gib_per_gpu_tp2"] = deficit * gib_per_expert_bpw / 2
        cw = [r["corr_width_delta"] for r in per_layer if "corr_width_delta" in r]
        summary["corr_width_delta_mean"] = sum(cw) / max(1, len(cw))
        pb = [r["manifest_mean_bpw_protect_set"] for r in per_layer if r.get("manifest_mean_bpw_protect_set")]
        pa = [r["manifest_mean_bpw_all"] for r in per_layer if r.get("manifest_mean_bpw_all")]
        summary["manifest_mean_bpw_protect_set"] = sum(pb) / max(1, len(pb))
        summary["manifest_mean_bpw_all_experts"] = sum(pa) / max(1, len(pa))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "per_layer": per_layer,
                                 "protect_set": {str(k): v for k, v in protect.items()}}, indent=1))
    if a.write_floor_map:
        groups = {}
        for layer, exps in protect.items():
            for e in exps:
                for kind in ("gate_up", "down"):
                    groups[f"layers.{layer}.ffn.experts.{e}.{kind}"] = a.floor_code
        a.write_floor_map.write_text(json.dumps({"format": "qf-widthmap/1", "kind": "floor-overlay",
                                                 "note": "minimum widths; merge with fitq auto_width_map.json via max()",
                                                 "groups": groups}, indent=1, sort_keys=True))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
