#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Generate clean, publication-grade benchmark figures for GitHub and Hugging Face.

Outputs 300-DPI PNG charts under ``docs/images/`` (or ``--out-dir``):
  1. ``bench_serving_speedup.png``  — Dual A100 80 GB serving throughput progression (Baseline -> Final)
  2. ``bench_quality_and_heal.png`` — 7-domain +0 B fitq heal KL reduction + local-llm-bench vs Hy4.1-Flash 6.0 bpw
  3. ``bench_niah_and_ram.png``     — Cold 39.9K-138.1K NIAH throughput (9/9 PASS) + Host RAM auto-sizing tiers
  4. ``bench_cast_ace_reasoning.png`` — Bounded-gate CAST-ACE L16:35 reasoning-token beeswarm & recovery vs 40L/OFF/API
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Restrained editorial palette (Nature Reviews / Open Targets style)
TEAL = "#0F766E"
NAVY = "#1E293B"
SLATE = "#64748B"
SLATE_LIGHT = "#CBD5E1"
AMBER = "#D97706"
BG = "#FFFFFF"
GRID = "#E2E8F0"


def _apply_editorial_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "text.color": NAVY,
        "legend.frameon": False,
        "legend.fontsize": 8.9,
        "savefig.dpi": 300,
        "savefig.facecolor": BG,
    })


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def make_serving_speedup_chart(
    out_path: Path,
    *,
    final_label: str = "SM80 Wave A-E\n(Final)",
    final_prefill: float = 8333.0,
    final_solo: float = 193.8,
    final_c4: float = 382.4,
) -> None:
    stages = [
        "Baseline\n(Python IO)",
        "+ Track 1\n(C11 FastIO)",
        "+ Track 3\n(SM80 Kernels)",
        "+ Track 4\n(WKV Opt)",
        "+ Round 2\n(HEAL+MTP)",
        final_label,
    ]
    prefill = [1728.3, 2742.4, 6460.7, 6863.4, 7024.0, final_prefill]
    solo_c1 = [83.5, 122.3, 153.4, 164.6, 165.2, final_solo]
    c4_agg = [196.9, 246.8, 301.3, 319.7, 343.9, final_c4]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(top=0.78, bottom=0.17, left=0.068, right=0.98, wspace=0.24)

    fig.suptitle(
        "DeepSeek-V4.1-Flash-1214 FITQ 2.0 (2.12 bpw) — Dual A100 80 GB PCIe Serving Speedup",
        fontsize=13.5, fontweight="bold", x=0.068, ha="left", y=0.955, color=NAVY,
    )
    fig.text(
        0.068, 0.892,
        "TP=2, 409.6K context, 1.75M HBM KV (4.28x), DSpark k=5 (prob/block), stage-major MoE & dense, TR=64 prefill, CE-DMA AR, LPT=512 (-57.9% mixed p99)",
        fontsize=8.9, color=SLATE, ha="left",
    )

    x = np.arange(len(stages))

    # Panel A: Cold 48K-64K Prefill
    colors_p = [SLATE_LIGHT, "#94A3B8", "#38BDF8", "#0284C7", "#0D9488", TEAL]
    bars1 = ax1.bar(x, prefill, width=0.58, color=colors_p, edgecolor="none", zorder=3)
    ax1.set_title("Cold Long-Context Prefill (0% Prefix Cache)", loc="left", pad=12)
    ax1.set_ylabel("Tokens / second")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.4)
    ymax_p = max(prefill) * 1.26
    ax1.set_ylim(0, ymax_p)
    ax1.xaxis.grid(False)
    _clean_spines(ax1)
    for b, val in zip(bars1, prefill):
        ax1.text(
            b.get_x() + b.get_width() / 2, val + 155,
            f"{val:,.0f}", ha="center", va="bottom", fontsize=8.7,
            fontweight="bold" if val == prefill[-1] else "normal",
            color=TEAL if val == prefill[-1] else NAVY,
        )
    mult_p = prefill[-1] / prefill[0]
    ax1.annotate(
        f"{mult_p:.2f}x prefill speedup",
        xy=(x[-1], prefill[-1] + 620), xytext=(x[0] + 0.35, ymax_p * 0.90),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.35, connectionstyle="arc3,rad=-0.08"),
        fontsize=9.4, fontweight="bold", color=TEAL,
    )

    # Panel B: Decode (Solo c=1 & c=4 Concurrent Aggregate, T=1.0)
    w = 0.36
    b_c1 = ax2.bar(x - w / 2, solo_c1, width=w, label="Solo c=1 (T=1.0, p=1.0; up to 208 @ p=0.95)", color=TEAL, zorder=3)
    b_c4 = ax2.bar(x + w / 2, c4_agg, width=w, label="Concurrent c=4 aggregate (T=1.0, p=1.0)", color=NAVY, zorder=3)
    ax2.set_title("Decode Throughput — Solo (c=1) & Concurrent (c=4)", loc="left", pad=12)
    ax2.set_ylabel("Tokens / second")
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=8.4)
    ax2.set_ylim(0, max(c4_agg) * 1.28)
    ax2.xaxis.grid(False)
    ax2.legend(loc="upper left", fontsize=8.4)
    _clean_spines(ax2)

    for b, val in zip(b_c1, solo_c1):
        ax2.text(
            b.get_x() + b.get_width() / 2, val + 6,
            f"{val:.0f}", ha="center", va="bottom", fontsize=8.4,
            fontweight="bold" if val == solo_c1[-1] else "normal",
            color=TEAL,
        )
    for b, val in zip(b_c4, c4_agg):
        ax2.text(
            b.get_x() + b.get_width() / 2, val + 6,
            f"{val:.0f}", ha="center", va="bottom", fontsize=8.4,
            fontweight="bold" if val == c4_agg[-1] else "normal",
            color=NAVY,
        )

    mult_c1 = solo_c1[-1] / solo_c1[0]
    mult_c4 = c4_agg[-1] / c4_agg[0]
    ax2.text(
        0.99, 0.96,
        f"Solo c=1: {mult_c1:.2f}x  |  c=4 agg: {mult_c4:.2f}x",
        transform=ax2.transAxes, ha="right", va="top",
        fontsize=9.1, fontweight="bold", color=TEAL,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_quality_and_heal_chart(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.095, right=0.975, wspace=0.28)

    fig.suptitle(
        "Quantization Fidelity (+0 B HEAL) & Official local-llm-bench Evaluation",
        fontsize=13.5, fontweight="bold", x=0.095, ha="left", y=0.955, color=NAVY,
    )
    fig.text(
        0.095, 0.895,
        "Left: Paired held-out fitq eval-compare (72 docs, 78,695 tokens, 7/7 domains improved, Wilcoxon p = 4.44e-9)  |  Right: Live T=1.0, effort=high",
        fontsize=9.3, color=SLATE, ha="left",
    )

    # Panel A: Horizontal paired bars for 7-domain KL before vs after HEAL
    domains = ["Code", "Structured", "STEM", "Agentic", "Multilingual", "Chat", "Raw Anchor"]
    pre_kl = [0.005980, 0.008700, 0.011227, 0.016410, 0.038425, 0.044172, 0.083480]
    post_kl = [0.005742, 0.008516, 0.010471, 0.015744, 0.035302, 0.041083, 0.076338]
    deltas = [(p1 - p0) / p0 * 100.0 for p0, p1 in zip(pre_kl, post_kl)]

    y = np.arange(len(domains))
    h = 0.34
    ax1.barh(y - h / 2, post_kl, height=h, color=TEAL, label="Post-HEAL 2.12 bpw (+0 B)", zorder=3)
    ax1.barh(y + h / 2, pre_kl, height=h, color="#94A3B8", label="Pre-HEAL 2.12 bpw", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(domains)
    ax1.invert_yaxis()
    ax1.set_xlabel("Forward KL Divergence vs. BF16 Teacher (lower is better)")
    ax1.set_title("7-Domain Held-Out KL — All 7/7 Domains Improved", loc="left", pad=12)
    ax1.set_xlim(0, 0.114)
    ax1.yaxis.grid(False)
    ax1.legend(loc="upper right", fontsize=8.8)
    _clean_spines(ax1)

    for yi, p0, p1, d in zip(y, pre_kl, post_kl, deltas):
        ax1.text(
            max(p0, p1) + 0.0020, yi,
            f"{p1:.4f} ({d:+.1f}%)",
            va="center", ha="left", fontsize=8.5, fontweight="bold", color=TEAL,
        )
    ax1.text(
        0.97, 0.56,
        "Pooled KL: -7.64%\n59/72 docs won\nHC flips: -13.0%\nPPL gap: -22.8%",
        transform=ax1.transAxes, ha="right", va="center",
        fontsize=8.6, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=SLATE_LIGHT, lw=0.8),
    )

    # Panel B: Official local-llm-bench Accuracy & NIAH Gate
    suites_acc = ["Reasoning\n(48Q)", "Agency\n(22 multi-step)", "HumanEval-Remix\n(60 tasks, c=4)", "Cold NIAH\n(48.8K-168.0K)"]
    ds_acc = [100.0, 100.0, 95.0, 100.0]
    hy_acc = [97.9, 100.0, 60.0]

    x2 = np.arange(len(suites_acc))
    w2 = 0.36
    b_ds = ax2.bar(
        [x2[0] - w2 / 2, x2[1] - w2 / 2, x2[2] - w2 / 2, x2[3]],
        ds_acc, width=w2, color=TEAL, label="DeepSeek-V4.1-Flash 2.12 bpw HEALED", zorder=3,
    )
    b_hy = ax2.bar(
        x2[:3] + w2 / 2, hy_acc, width=w2, color=AMBER, alpha=0.88,
        label="Hy4.1-Flash 6.00 bpw (local baseline)", zorder=3,
    )

    ax2.set_title("Official local-llm-bench Accuracy & NIAH Gate", loc="left", pad=28)
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(suites_acc, fontsize=8.7)
    ax2.set_ylim(0, 118)
    ax2.xaxis.grid(False)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.4, columnspacing=1.2, handletextpad=0.5)
    _clean_spines(ax2)

    ds_notes = ["48/48\n8.4s med", "22/22\n3.2s*", "57/60\n27.0s", "9/9 PASS\n7.82-8.22K/s"]
    for b, val, note in zip(b_ds, ds_acc, ds_notes):
        ax2.text(
            b.get_x() + b.get_width() / 2, val + 2.0,
            note, ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TEAL,
        )
    hy_notes = ["47/48\n35.9s med", "22/22\n3.4s", "36/60*\n162.6s"]
    for b, val, note in zip(b_hy, hy_acc, hy_notes):
        ax2.text(
            b.get_x() + b.get_width() / 2, val + 2.0,
            note, ha="center", va="bottom", fontsize=7.9, color="#B45309",
        )

    fig.text(
        0.095, 0.024,
        "*Hy4.1-Flash hit 32K thinking cutoffs on 23/60 HumanEval-Remix tasks (97.3% on answered). DeepSeek-V4.1 2.12 bpw HEALED runs 5.8x faster in decode (147-150 vs. 25.8 tok/s),\n uses 3.0x fewer reasoning tokens, and maintains 22/22 Agency (3.2s avg) and 47/48 Reasoning with always-on Maya L25 abliteration.",
        ha="left", va="bottom", fontsize=8.0, color=SLATE, linespacing=1.3,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def make_niah_and_ram_chart(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(top=0.77, bottom=0.18, left=0.072, right=0.975, wspace=0.25)

    fig.suptitle(
        "Long-Context Cold Prefill Stability (9/9 NIAH) & Configurable Host RAM Tiers",
        fontsize=13.5, fontweight="bold", x=0.072, ha="left", y=0.955, color=NAVY,
    )
    fig.text(
        0.072, 0.895,
        "Left: Zero-cache unique-nonce needle retrieval across 5%-98% context depth  |  Right: Asymmetric LFU-Clock Engram RAM auto-sizing",
        fontsize=9.4, color=SLATE, ha="left",
    )

    # Panel A: Cold NIAH throughput vs context length (post-Sprint 4 Wave E verified 9/9 PASS)
    ctx_k = [48.76, 52.90, 61.24, 64.80, 71.51, 83.59, 86.94, 90.52, 168.04]
    tps = [8193.4, 8215.8, 8207.4, 8153.3, 8189.8, 8130.6, 8108.3, 8093.2, 7822.0]

    ax1.plot(ctx_k, tps, color=TEAL, lw=2.3, marker="o", markersize=7.2, markerfacecolor=TEAL, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=4)
    ax1.fill_between(ctx_k, 6600, tps, color=TEAL, alpha=0.08, zorder=2)
    ax1.set_title("Cold Multi-Depth NIAH Prefill Speed (9/9 PASS)", loc="left", pad=12)
    ax1.set_xlabel("Prompt Length (thousands of tokens, 0% prefix cache)")
    ax1.set_ylabel("End-to-End Cold Prefill (tok/s)")
    ax1.set_xlim(38, 180)
    ax1.set_ylim(6650, 8850)
    _clean_spines(ax1)

    # Well-separated non-overlapping annotations
    annotations = [
        (1, (58, 8580), "52.9K (20%)\n8,216 tok/s (6.4s)"),
        (4, (86, 8500), "71.5K (65%)\n8,190 tok/s (8.7s)"),
        (7, (108, 7650), "90.5K (98%)\n8,093 tok/s (11.2s)"),
        (8, (151, 8240), "168.0K (52%)\n7,822 tok/s (21.5s)"),
    ]
    for idx, xy_txt, lbl in annotations:
        ax1.annotate(
            lbl,
            xy=(ctx_k[idx], tps[idx]), xytext=xy_txt,
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=NAVY,
            arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9, shrinkA=4, shrinkB=5),
        )
    ax1.text(
        0.03, 0.08,
        "All 9/9 needles retrieved verbatim\nSustains 95.2% of peak speed at 168.0K",
        transform=ax1.transAxes, fontsize=8.7, color=TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8),
    )

    # Panel B: Host RAM Auto-Sizing (VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=auto)
    ram_labels = ["32 GB", "64 GB", "96 GB", "128 GB", "160 GB*", "256 GB+"]
    tp0_bigram = [0, 5, 12, 18, 18, 93]
    tp1_trigram = [0, 23, 48, 73, 74, 93]
    x_r = np.arange(len(ram_labels))

    ax2.bar(x_r, tp0_bigram, width=0.56, color="#0284C7", label="TP0 Bigram Cache (GiB)", zorder=3)
    ax2.bar(x_r, tp1_trigram, width=0.56, bottom=tp0_bigram, color=TEAL, label="TP1 Trigram Cache (GiB, 31x hotter misses)", zorder=3)
    ax2.axhline(186, color=AMBER, ls="--", lw=1.2, zorder=4)
    ax2.text(
        0.02, 174, "186 GiB = 100% RAM-resident Engram (0 NVMe misses)",
        fontsize=8.3, color="#B45309", fontweight="bold", va="top",
    )

    ax2.set_title("Configurable Engram RAM Cache by Host RAM", loc="left", pad=28)
    ax2.set_xlabel("Host System RAM  (VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=auto)")
    ax2.set_ylabel("Engram LFU-Clock RAM Allocation (GiB)")
    ax2.set_xticks(x_r)
    ax2.set_xticklabels(ram_labels)
    ax2.set_ylim(0, 224)
    ax2.xaxis.grid(False)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.3, columnspacing=1.0, handletextpad=0.5)
    _clean_spines(ax2)

    for xi, b0, b1 in zip(x_r, tp0_bigram, tp1_trigram):
        tot = b0 + b1
        lbl = "O_DIRECT\nNVMe" if tot == 0 else f"{b0},{b1}\n({tot} GiB)"
        ax2.text(xi, tot + 4.5, lbl, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)

    fig.text(
        0.072, 0.032,
        "*160 GB shown with our production 18,74 GiB split (leaving 32 GiB headroom for a host CI VM); dedicated 160 GB hosts auto-size to 18,93 GiB (100% of trigrams in RAM).",
        ha="left", va="bottom", fontsize=8.2, color=SLATE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _beeswarm_offsets(xs: list[float], x_span: float, r_norm: float = 0.0155, max_dy: float = 0.27) -> list[float]:
    """Deterministic collision-free symmetric vertical jitter in row units."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    placed: list[tuple[float, float]] = []
    out = [0.0] * len(xs)
    min_d = 2.0 * r_norm
    min_d2 = min_d * min_d
    # Map y row units (~0.27 max) onto isotropic distance relative to x_span
    y_scale = 0.068
    for idx in order:
        xn = xs[idx] / max(x_span, 1.0)
        cands = [0.0]
        for step in range(1, 16):
            d = step * 0.036
            if d > max_dy:
                break
            cands.extend([-d, d])
        best_y = 0.0
        best_pen = float("inf")
        for cy in cands:
            collide = False
            max_pen = 0.0
            for px, py in placed:
                dx = xn - px
                if abs(dx) >= min_d:
                    continue
                dy = (cy - py) * y_scale
                d2 = dx * dx + dy * dy
                if d2 < min_d2:
                    collide = True
                    max_pen = max(max_pen, min_d - (d2 ** 0.5))
            if not collide:
                best_y = cy
                break
            if max_pen < best_pen:
                best_pen = max_pen
                best_y = cy
        out[idx] = best_y
        placed.append((xn, best_y))
    return out


def make_cast_ace_reasoning_chart(out_path: Path) -> None:
    # Exact verified R29 replicate draws across all 7 arms (55/55 PASS, effort=high, T=1.0)
    # Each entry: (label, color, is_promoted, [(tokens, top_p), ...])
    r29_arms = [
        ("API (1214)", "#0284C7", False, [
            (6394, 1.0), (7476, 1.0), (9335, 1.0), (11187, 1.0), (19096, 1.0),
        ]),
        ("Local OFF", "#475569", False, [
            (7909, 0.95), (12566, 0.95), (12709, 0.95), (27705, 0.95), (28515, 0.95),
            (8678, 1.0), (9592, 1.0), (13033, 1.0), (15334, 1.0), (16310, 1.0),
        ]),
        ("CAST-ACE L16:35", TEAL, True, [
            (11113, 0.95), (13420, 0.95), (19965, 0.95), (21794, 0.95), (23113, 0.95),
            (6432, 1.0), (11416, 1.0), (12797, 1.0), (16898, 1.0), (22394, 1.0),
        ]),
        ("L18:30 s=1.0", "#6366F1", False, [
            (8332, 0.95), (14038, 0.95), (19868, 0.95), (20791, 0.95), (30573, 0.95),
            (5314, 1.0), (8144, 1.0), (8899, 1.0), (13340, 1.0), (17957, 1.0),
        ]),
        ("40L s=1.0", AMBER, False, [
            (9127, 0.95), (14123, 0.95), (17736, 0.95), (19319, 0.95), (23302, 0.95),
            (11647, 1.0), (15454, 1.0), (22054, 1.0), (23392, 1.0), (27081, 1.0),
        ]),
        ("40L s=1.375 p=.95", "#EA580C", False, [
            (7859, 0.95), (9749, 0.95), (14338, 0.95), (21721, 0.95), (31185, 0.95),
        ]),
        ("40L s=1.375 p=1.0", "#DC2626", False, [
            (17700, 1.0), (18241, 1.0), (21620, 1.0), (24362, 1.0), (25664, 1.0),
        ]),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.0), gridspec_kw={"width_ratios": [1.30, 1.05]}
    )
    fig.subplots_adjust(top=0.78, bottom=0.155, left=0.125, right=0.975, wspace=0.25)

    fig.suptitle(
        "Bounded-Gate CAST-ACE + LiberShift (L16–L35) — Reasoning Length & KV Recovery",
        fontsize=13.5, fontweight="bold", x=0.055, ha="left", y=0.955, color=NAVY,
    )
    fig.text(
        0.055, 0.892,
        "185/185 PASS across 7 arms (effort=high, T=1.0) · 0-ULP bit-exact identity on benign tokens · +53.3K HBM KV (4.28x) · 8/8 clean compliance (think=F/T)",
        fontsize=8.85, color=SLATE, ha="left",
    )

    # Panel A: R29 Horizontal Beeswarm
    x_max = 35500.0
    api_med = 9335.0
    ax1.axvline(api_med, color="#0284C7", ls="--", lw=1.25, alpha=0.8, zorder=2)
    ax1.text(api_med + 450, -0.58, "API med 9.3k", fontsize=8.3, fontweight="bold", color="#0284C7", va="bottom")

    for row_idx, (label, color, promoted, pts) in enumerate(r29_arms):
        if promoted:
            ax1.axhspan(row_idx - 0.44, row_idx + 0.44, color="#F0FDFA", zorder=0)
        xs = [p[0] for p in pts]
        tps = [p[1] for p in pts]
        dys = _beeswarm_offsets(xs, x_max)

        q25, q50, q75 = np.percentile(xs, [25, 50, 75])
        ax1.plot([q25, q75], [row_idx, row_idx], color=color, lw=5.5, alpha=0.22, solid_capstyle="round", zorder=2)
        ax1.plot([q50, q50], [row_idx - 0.28, row_idx + 0.28], color=color, lw=2.3, solid_capstyle="round", zorder=4)

        for xv, tp, dy in zip(xs, tps, dys):
            is_p95 = tp < 0.99
            ax1.scatter(
                [xv], [row_idx + dy],
                s=44 if promoted else 38,
                facecolors="#FFFFFF" if is_p95 else color,
                edgecolors=color,
                linewidths=1.8 if is_p95 else 0.9,
                zorder=5,
            )

        med_txt = f"{q50/1000:.1f}k*" if promoted else f"{q50/1000:.1f}k"
        ax1.text(
            x_max - 300, row_idx, med_txt,
            ha="right", va="center", fontsize=8.7,
            fontweight="bold" if promoted else "normal",
            color=color,
        )

    ax1.set_yticks(range(len(r29_arms)))
    ax1.set_yticklabels([a[0] for a in r29_arms], fontsize=9.0)
    for tick, (_, color, promoted, _) in zip(ax1.get_yticklabels(), r29_arms):
        if promoted:
            tick.set_fontweight("bold")
            tick.set_color(TEAL)
    ax1.invert_yaxis()
    ax1.set_ylim(len(r29_arms) - 0.45, -0.78)
    ax1.set_xlim(0, x_max)
    ax1.set_xticks([0, 5000, 10000, 15000, 20000, 25000, 30000])
    ax1.set_xticklabels(["0", "5k", "10k", "15k", "20k", "25k", "30k"])
    ax1.set_xlabel("Completion Tokens (Thinking + Answer)")
    ax1.set_title("R29 Cuboid Surface Path — Replicate Beeswarm (n = 55)", loc="left", pad=12)
    ax1.yaxis.grid(False)
    _clean_spines(ax1)

    # Compact marker legend inside Panel A bottom-right
    h_p1 = ax1.scatter([], [], s=34, facecolors=NAVY, edgecolors=NAVY, label="top_p = 1.0")
    h_p95 = ax1.scatter([], [], s=34, facecolors="#FFFFFF", edgecolors=NAVY, lw=1.7, label="top_p = 0.95")
    ax1.legend(handles=[h_p1, h_p95], loc="upper right", bbox_to_anchor=(0.99, 1.01), ncol=2, fontsize=8.2, handletextpad=0.3, columnspacing=0.9)

    # Panel B: Median Tokens Normalized to API Median across R14, HE12, R29 (p=1.0)
    prompts = ["R14\n(Bridge)", "HE12\n(Infix Eval)", "R29 (p=1.0)\n(Cuboid)"]
    api_base = [1932.0, 2158.0, 9335.0]
    series = [
        ("API (1214)", [1932, 2158, 9335], "#0284C7"),
        ("Local OFF", [2709, 2472, 13033], "#64748B"),
        ("CAST-ACE L16:35", [2653, 2102, 12797], TEAL),
        ("Old 40L s=1.375", [3516, 3341, 21620], "#DC2626"),
    ]

    x_g = np.arange(len(prompts))
    w = 0.205
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    ax2.axhline(1.0, color="#0284C7", ls="--", lw=1.1, alpha=0.75, zorder=2)

    for (sname, vals, col), off in zip(series, offsets):
        ratios = [v / b for v, b in zip(vals, api_base)]
        bars = ax2.bar(x_g + off, ratios, width=w * 0.88, color=col, label=sname, zorder=3)
        for b, v, r in zip(bars, vals, ratios):
            lbl = f"{v/1000:.1f}k"
            ax2.text(
                b.get_x() + b.get_width() / 2, r + 0.045, lbl,
                ha="center", va="bottom", fontsize=7.3,
                fontweight="bold" if sname == "CAST-ACE L16:35" else "normal",
                color=TEAL if sname == "CAST-ACE L16:35" else NAVY,
            )

    ax2.set_xticks(x_g)
    ax2.set_xticklabels(prompts, fontsize=9.0)
    ax2.set_ylabel("Median Tokens ÷ Official API Median")
    ax2.set_ylim(0, 3.10)
    ax2.set_title("Median Token Recovery Across Core Prompts", loc="left", pad=26)
    ax2.xaxis.grid(False)
    ax2.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.005), ncol=4, fontsize=7.8, columnspacing=0.75, handletextpad=0.35)
    _clean_spines(ax2)

    ax2.text(
        0.02, 0.96,
        "Promoted CAST-ACE L16:35 vs Old 40L L25:\n"
        "• R29 (p=1.0): 12.8k vs 21.6k (-40.8%)\n"
        "• HBM KV: 1.75M vs 1.70M (+53.3K, 4.28x)\n"
        "• Decode c=1: 15.49 vs 15.57 ms/draft\n"
        "• Refusal gate: 8/8 think=F & 8/8 think=T",
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.0, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.85),
    )

    fig.text(
        0.055, 0.028,
        "*CAST-ACE L16:35 R29 median is 12.8k at top_p=1.0 (below Local OFF 13.0k) and 15.2k pooled n=10 (MW-U p=0.623 vs Local OFF 12.9k; 0-ULP benign identity, 0/0 ECC).",
        ha="left", va="bottom", fontsize=8.1, color=SLATE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs" / "images")
    ap.add_argument("--final-label", default="SM80 Wave A-E\n(Final)")
    ap.add_argument("--final-prefill", type=float, default=8333.0)
    ap.add_argument("--final-solo", type=float, default=194.8)
    ap.add_argument("--final-c4", type=float, default=382.4)
    args = ap.parse_args()

    _apply_editorial_style()
    make_serving_speedup_chart(
        args.out_dir / "bench_serving_speedup.png",
        final_label=args.final_label,
        final_prefill=args.final_prefill,
        final_solo=args.final_solo,
        final_c4=args.final_c4,
    )
    make_quality_and_heal_chart(args.out_dir / "bench_quality_and_heal.png")
    make_niah_and_ram_chart(args.out_dir / "bench_niah_and_ram.png")
    make_cast_ace_reasoning_chart(args.out_dir / "bench_cast_ace_reasoning.png")
    print("Generated 4 charts in", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
