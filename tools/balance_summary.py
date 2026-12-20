"""Print the tables of BALANCE_RESULTS.md from the raw balance-* result files.

    python3 tools/balance_summary.py results/sweep-20261219

Stdlib only. Reads whatever balance-*.json files exist in the directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean


def load(d, name):
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def prefill(d):
    print("\n## Cold prefill probes\n")
    print("| File | Arm | Prompt tokens | tok/s | Engram read IOPS | Engram read MB/s | Bytes read per token | GPU util % | Container CPU cores |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in sorted(d.glob("balance-*prefill*.json")):
        for a in json.loads(p.read_text())["arms"]:
            h = a["host"]
            per = round(h.get("engram_read_mb_s", 0) * 1e6 * h.get("seconds", 0) / a["prompt_tokens"]) if a["prompt_tokens"] else None
            print(f"| {p.stem.replace('balance-', '')} | {a['arm']} | {a['prompt_tokens']:,} | {a['engine_prefill_tok_s']:,.0f} | "
                  f"{h.get('engram_read_iops', 0):,.0f} | {h.get('engram_read_mb_s')} | {per:,} | {h.get('gpu_util_mean')} | "
                  f"{h.get('container_cpu_cores')} |")


def synth(d):
    print("\n## Real-code synthesis\n")
    print("| File | Size | Effort | Prompt tokens | Structured all-correct | Structured fields | Review all checks | Fix code | Last section restates | Last line | Paths not in prompt | Repeated lines | Review words | Think tokens | Reply tokens | Decode tok/s | Request s (warm) | Cold TTFT s |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in sorted(d.glob("balance-*synth*.json")):
        for arm in json.loads(p.read_text())["arms"]:
            for effort in sorted({r["effort"] for r in arm["requests"]}):
                rs = [r for r in arm["requests"] if r["effort"] == effort and not r["error"]]
                if not rs:
                    continue
                c = [r["checks"] for r in rs]
                cold = [r["ttft_s"] for r in rs if r["cached_tokens"] == 0]
                warm = [r["total_s"] for r in rs if r["cached_tokens"] > 0]
                print(f"| {p.stem.replace('balance-', '')} | {arm['target_k']}K | {effort} | {rs[0]['prompt_tokens']:,} | "
                      f"{sum(x['structured_all'] for x in c)}/{len(c)} | {sum(x['structured_score'] for x in c)}/{sum(x['structured_max'] for x in c)} | "
                      f"{sum(x['review_ok'] for x in c)}/{len(c)} | {sum(x['patch_fixes'] for x in c)}/{sum(x['patch_fixes_max'] for x in c)} | "
                      f"{sum(x['final_restates_quota'] and x['final_names_broken'] for x in c)}/{len(c)} | {sum(x['last_line_exact'] for x in c)}/{len(c)} | "
                      f"{sum(len(x['paths_not_in_prompt']) for x in c)} of {sum(x['paths_cited'] for x in c)} | {sum(x['repeated_long_lines'] for x in c)} | "
                      f"{min(x['review_words'] for x in c)}-{max(x['review_words'] for x in c)} | {round(mean(r['reasoning_tokens'] for r in rs)):,} | "
                      f"{round(mean(r['content_tokens'] for r in rs)):,} | {min(r['decode_tok_s'] for r in rs)}-{max(r['decode_tok_s'] for r in rs)} | "
                      f"{'-' if not warm else f'{min(warm):.0f}-{max(warm):.0f}'} | {'-' if not cold else cold[0]} |")
                for r in rs:
                    x = r["checks"]
                    bad = [k for k in ("quota_nvme", "quota_ram", "importers_exact", "headings_in_order", "final_restates_quota",
                                       "final_names_broken", "last_line_exact") if not x[k]]
                    if bad or x["paths_not_in_prompt"] or not x["structured_all"] or not x["review_ok"]:
                        print(f"<!-- {arm['target_k']}K {effort} seed{r['seed']}: failed {bad}, helpers {x['helpers_file']}/{x['helpers_verdict']}, "
                              f"classes {x['classes_file']}/{x['classes_bases']}, constants {x['constants']}, fixes {x['patch_fixes']}/{x['patch_fixes_max']}, "
                              f"words {x['review_words']}, repeated {x['repeated_long_lines']}, bad paths {x['paths_not_in_prompt']} -->")


def _regrade(arm):
    """Files written before the ledger check accepted bare IDs (1,2 for T-1,T-2): apply it now."""
    import re
    for s in arm["sessions"]:
        for r in s["turns"]:
            c = r["checks"]
            if "ledger_line_strict" in c or "ledger_line" not in c:
                continue
            plan = arm["plan"][r["turn"] - 1]
            ids = ",".join(f"T-{i}" for i in plan["open"]) or "none"
            first = (r["reply"].strip().splitlines() or [""])[0].rstrip()
            m = re.match(r"LEDGER turn=(\d+) open=(\S+)$", first)
            c["ledger_line_strict"] = c["ledger_line"]
            c["ledger_line"] = bool(m) and int(m.group(1)) == r["turn"] and m.group(2) in (ids, ids.replace("T-", ""))
            c["rules_failed"] = [k for k in c["rules_failed"] if k != "ledger_line" or not c["ledger_line"]]
            c["rules_ok"] = not c["rules_failed"]
            r["correct"] = c["rules_ok"] and c.get("fact_in_first_bullet", True)
    for i, b in enumerate(arm["by_turn"]):
        rows = [s["turns"][i] for s in arm["sessions"] if len(s["turns"]) > i]
        b["rules_ok"] = sum(r["checks"].get("rules_ok", False) for r in rows)
        b["ledger_ok"] = sum(r["checks"].get("ledger_line", False) for r in rows)
        b["ledger_strict"] = sum(r["checks"].get("ledger_line_strict", False) for r in rows)


def drift(d):
    print("\n## Multi-turn drift\n")
    for p in sorted(d.glob("balance-*drift*.json")):
        for arm in json.loads(p.read_text())["arms"]:
            _regrade(arm)
            print(f"\n{p.stem.replace('balance-', '')} (pin={arm['pin']}, wall {arm.get('wall_s')} s)\n")
            print("| Turn | Kind | Prompt tokens | All rules | Ledger line | Ledger with T- prefix | Turn-1 fact | Adopted the vendored format | Rules failed |")
            print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
            for i, b in enumerate(arm["by_turn"]):
                failed = sorted({k for s in arm["sessions"] if len(s["turns"]) > i for k in s["turns"][i]["checks"].get("rules_failed", [])})
                fact = "-" if b["fact_ok"] is None else f"{b['fact_ok']}/{b['of']}"
                print(f"| {b['turn']} | {b['kind']} | {b['prompt_tokens']:,} | {b['rules_ok']}/{b['of']} | {b['ledger_ok']}/{b['of']} | {b.get('ledger_strict')}/{b['of']} | {fact} | "
                      f"{b['followed_lure']} | {', '.join(failed) or '-'} |")


def jitter(d):
    print("\n## Decode during a cold prefill\n")
    print("| File | Cold prompt | Cold prefill tok/s under load | Window s | Streams before: tok/s pooled, gap p50/p95/max ms | Streams during: tok/s pooled, gap p50/p95/max ms | Tokens per chunk | Follow-up TTFT during (s) | One stream alone tok/s, p50/p95 ms |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in sorted(d.glob("balance-*jitter*.json")):
        j = json.loads(p.read_text()).get("jitter")
        if not j:
            continue
        b, g, o = j["before_pooled"], j["during_pooled"], j["one_stream"]
        print(f"| {p.stem.replace('balance-', '')} | {j['cold_prompt_tokens']:,} | {j['cold_prefill_tok_s_under_load']} | {j['cold_window_s']} | "
              f"{b.get('tok_s')}, {b.get('gap_p50_ms')}/{b.get('gap_p95_ms')}/{b.get('gap_max_ms')} | "
              f"{g.get('tok_s')}, {g.get('gap_p50_ms')}/{g.get('gap_p95_ms')}/{g.get('gap_max_ms')} | "
              f"{b.get('tokens_per_chunk')} -> {g.get('tokens_per_chunk')} | {j['warm_followup_ttft_s_during']} | "
              f"{o.get('tok_s')}, {o.get('gap_p50_ms')}/{o.get('gap_p95_ms')} |")
        print(f"<!-- warm prefill alone {j['warm_prefill_tok_s_alone']}; two streams (no prefill) {j['two_streams_pooled']}; after {j['after_pooled']}; host {j['host_during']} -->")


def peak(d):
    print("\n## Fit and saturation\n")
    for p in sorted(d.glob("balance-*peak*.json")):
        r = json.loads(p.read_text())
        print(f"\n{p.stem.replace('balance-', '')}: GPU KV {r['kv_capacity_tokens']:,} tokens; fit {r.get('fit', {}).get('tokens_held')} "
              f"({r.get('fit', {}).get('share_of_gpu_kv')}); saturated {r.get('saturated', {}).get('tokens_held')} "
              f"({r.get('saturated', {}).get('share_of_gpu_kv')}); log errors {r.get('log_errors')}\n")
        print("| Phase | Correct | Errors | Wall s | Aggregate tok/s | Preemptions | KV peak | Waiting peak | GPU MiB peak | RAM to GPU MB (s) | GPU to RAM MB (s) | NVMe read MB | TTFT s per session | Decode tok/s per session | Gap p95 ms per session | Cached share |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for ph in r["phases"]:
            m, h, q = ph["metrics_delta"], ph["host"], ph["requests"]
            fs = sum(v for k, v in m.items() if k.startswith("kv_offload_tiering_read_bytes"))
            cached = sum(x["cached_tokens"] for x in q) / max(sum(x["prompt_tokens"] for x in q), 1)
            print(f"| {ph['phase']} | {ph['correct']}/{ph['of']} | {ph['errors']} | {ph['wall_s']} | {ph['aggregate_decode_tok_s']} | {ph['preemptions']:.0f} | "
                  f"{h.get('kv_usage_peak')} | {h.get('waiting_peak')} | {h.get('gpu_mem_peak_mib')} | "
                  f"{m.get('kv_offload_load_bytes_total', 0) / 1e6:.0f} ({m.get('kv_offload_load_time_total', 0):.2f}) | "
                  f"{m.get('kv_offload_store_bytes_total', 0) / 1e6:.0f} ({m.get('kv_offload_store_time_total', 0):.2f}) | {fs / 1e6:.0f} | "
                  f"{[x['ttft_s'] for x in q]} | {[x['decode_tok_s'] for x in q]} | {[x['itl'].get('gap_p95_ms') for x in q]} | {cached:.3f} |")


def main():
    d = Path(sys.argv[1])
    for name in sorted(d.glob("balance-*-boot.json")):
        b = json.loads(name.read_text())
        print(f"{name.stem}: kv={b.get('gpu_kv_tokens')} boot_s={b.get('boot_total_s')} ecc={b.get('nvidia_smi_idx_memused_eccunc_ecccorr')} "
              f"errors={len(b.get('errors', []))} warmup={[x[:120] for x in b.get('memory_after_warmup', [])]}")
    prefill(d)
    synth(d)
    drift(d)
    jitter(d)
    peak(d)


if __name__ == "__main__":
    main()
