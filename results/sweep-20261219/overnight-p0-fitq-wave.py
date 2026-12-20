import gzip, json, sys, collections, statistics
ev = [e for e in json.load(gzip.open(sys.argv[1], "rt"))["traceEvents"] if e.get("cat") == "kernel"]
out = {}
for tag, pat in (("gate_up", "gemm_kernel<12, true, 8, 4>"), ("down", "gemm_kernel<12, false, 8, 4>")):
    by = collections.defaultdict(list)
    for e in ev:
        if pat in e["name"]:
            by[e["args"]["correlation"]].append((e["ts"], e["dur"]))
    steps = [[d for _, d in sorted(v)] for v in by.values() if len(v) == 39]
    alld = [d for s in steps for d in s]
    hist = collections.Counter(int(d // 5) * 5 for d in alld)
    per_layer = [(i, round(min(s[i] for s in steps)), round(statistics.median(s[i] for s in steps)), round(max(s[i] for s in steps))) for i in range(39)]
    per_step = [round(sum(s) / 1000, 3) for s in steps]
    out[tag] = {"replays": len(steps), "hist_us_5us_bins": dict(sorted(hist.items())),
                "per_layer_min_median_max_us": per_layer,
                "per_replay_sum_ms": {"min": min(per_step), "median": statistics.median(per_step), "max": max(per_step)},
                "layers_whose_duration_varies_over_1p3x": sum(1 for _, lo, _, hi in per_layer if hi > 1.3 * lo)}
    print(tag, "replays", len(steps), "hist", dict(sorted(hist.items())))
    print("  per layer (idx,min,med,max):", per_layer)
    print("  per replay sum ms", out[tag]["per_replay_sum_ms"], "layers varying >1.3x:", out[tag]["layers_whose_duration_varies_over_1p3x"])
json.dump(out, open(sys.argv[2], "w"), indent=1)
