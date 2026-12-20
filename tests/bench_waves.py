"""FITQ cold-MoE wave / occupancy / bandwidth diagnostic on a real `-1214` layer (CUDA-graph replay, CUDA events).

  VLLM_DSV41_FITQ_EXT=/out/_fitq_C_x.so python3 tests/bench_waves.py --model /m --fork /fork \
      --label x --json /out/waves_x.json --save /out/waves_x.pt [--ctas 2,3] [--sections nt,big,knobs]

Per stage (prep, gate-up GEMM, quant, down GEMM, combine) the time is the difference of two graph replays that
stop after k and k - 1 launches (knob 0). Routing is built so that a step has exactly `NT` distinct cold experts
(each <= 8 routed rows, so NT is also the number of decode row tiles). Achieved bandwidth = packed weight bytes the
GEMM reads / its time: gate-up 2 * I * D * 3 / 8 bytes per expert and rank, down D * I * 3 / 8.
`--save` stores the outputs of every case so two libraries can be compared bit for bit (`--compare a.pt b.pt`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch

D, I_FULL, TOPK, LIMIT = 5120, 2304, 6, 10.0
I_LOC = I_FULL // 2
GU_BYTES = 2 * I_LOC * D * 3 // 8   # 4,423,680 per expert and rank (t3, 3 bits per weight)
DN_BYTES = D * I_LOC * 3 // 8       # 2,211,840
NAMES = ["prep", "gemm_gu", "quant", "gemm_dn", "combine"]
K_STAGES, K_GRID_GU, K_GRID_DN, K_SPLIT, K_SPLIT_DN, K_CTAS, K_INFO = 0, 1, 2, 4, 6, 11, 15
IDLE_S = 0.25


def load_fork(fork_dir: Path):
    spec = importlib.util.spec_from_file_location("dsv41_fitq_moe", fork_dir / "patches" / "dsv41_fitq_moe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def time_graph(fn, iters):
    graph = torch.cuda.CUDAGraph()
    fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    time.sleep(IDLE_S)
    for _ in range(5):
        graph.replay()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        graph.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters * 1e3  # us


def compare(a_path, b_path):
    """Every case of b (any CTA setting) against the same routing in a at 2 CTAs per SM."""
    a, b = torch.load(a_path), torch.load(b_path)
    ref = lambda k: k.rsplit("_ctas", 1)[0] + "_ctas2"  # noqa: E731
    keys = sorted(k for k in b if ref(k) in a)
    bad = [k for k in keys if not torch.equal(a[ref(k)], b[k])]
    print(f"compared {len(keys)} cases of {len(b)}: {len(bad)} differ; PARITY {'FAIL' if bad or not keys else 'PASS'}")
    for k in bad[:20]:
        d = (a[ref(k)].float() - b[k].float()).abs()
        print(f"  DIFF {k}: {int((a[ref(k)] != b[k]).sum())} of {b[k].numel()} elements, max abs {float(d.max()):.3e}")
    return 1 if bad or not keys else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path)
    ap.add_argument("--fork", type=Path)
    ap.add_argument("--label", default="x")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--ctas", default="2")
    ap.add_argument("--sections", default="nt,big,knobs")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--nts", default="12,18,24,25,26,27,28,29,30,32,34,36")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))

    fork = load_fork(a.fork)
    ops = fork._load_fitq_ops()
    dev = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    pk = fork._pack_fitq_layer_for_tp(a.model / "fitq_t3" / "manifest.json", a.layer, a.rank, 2, D, I_LOC, dev)
    n_fitq = int(pk["n_fitq"])
    ws = torch.empty((int(ops.fitq_moe_workspace_size(2048, D, I_LOC, TOPK, 312)),), dtype=torch.int32, device=dev)
    knob = ops.fitq_moe_debug_knob
    res = {"label": a.label, "device": props.name, "sms": sms, "layer": a.layer, "rank": a.rank, "n_fitq": n_fitq,
           "gu_code": int(pk["gu_code_id"]), "dn_code": int(pk["dn_code_id"]), "rows": []}
    print(f"[{a.label}] {props.name} sms={sms} layer {a.layer} rank {a.rank}: {n_fitq} cold experts, codes "
          f"{res['gu_code']}/{res['dn_code']}")

    # Kernel attributes (libraries without the query store the value and return 0).
    info = {}
    has_info = knob(K_INFO, 2 + 4 + 8 + 16 * 2) > 30000
    if has_info:
        for ctas in (2, 3):
            for gu in (1, 0):
                for dec in (1, 0):
                    if not dec and ctas == 3:
                        continue
                    base = 2 + 4 * gu + 8 * dec + (64 if ctas == 3 else 0)
                    key = f"{'gate_up' if gu else 'down'}_{'decode' if dec else 'prefill'}_occ{ctas}"
                    info[key] = {"ctas_per_sm_fit": int(knob(K_INFO, base)), "registers": int(knob(K_INFO, base + 16)),
                                 "dyn_smem_bytes": int(knob(K_INFO, base + 32)),
                                 "static_smem_bytes": int(knob(K_INFO, base + 48))}
                    print(f"  kernel {key}: {info[key]}")
    else:
        knob(K_INFO, 0)
        print("  kernel attribute query not in this library")
    res["kernel_info"] = info
    ctas_list = [int(c) for c in a.ctas.split(",")]
    saved = {}

    def case(M, NT):
        g = torch.Generator(device="cpu").manual_seed(100000 + 1000 * M + NT)  # same inputs in every run
        pool = torch.randperm(n_fitq, generator=g)[:NT]
        seq = pool[torch.arange(M * TOPK) % NT].reshape(M, TOPK)
        ids = seq.to(torch.int32).to(dev)
        assert int(torch.unique(ids).numel()) == NT and all(len(set(r.tolist())) == TOPK for r in seq)
        x = (torch.randn(M, D, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        w = torch.softmax(torch.randn(M, TOPK, generator=g), -1).to(dev)
        out = torch.empty_like(x)

        def fn():
            ops.fitq_moe_fused(x, ids, w, pk["ptrs"], pk["meta"], pk["units"], pk["expert_map"], pk["shared_gu_sign"],
                               pk["shared_gu_rot_in"], I_LOC, LIMIT, out, ws, pk["gu_code_id"], pk["dn_code_id"])
        return fn, out

    def stage_times(fn, M, upto=5, frm=1):
        iters = 60 if M <= 48 else 12
        cum = {}
        for k in range(frm - 1, upto + 1):
            if k == 0:
                cum[0] = 0.0
                continue
            knob(K_STAGES, k)
            cum[k] = statistics.median(time_graph(fn, iters) for _ in range(a.reps))
        knob(K_STAGES, 99)
        return cum

    def full_out(fn, out):
        knob(K_STAGES, 99)
        out.zero_()
        fn()
        torch.cuda.synchronize()
        return out.clone()

    def run_case(M, NT, ctas, section):
        fn, out = case(M, NT)
        knob(K_CTAS, ctas)
        cum = stage_times(fn, M)
        st = [cum[k] - cum[k - 1] for k in range(1, 6)]
        o1 = full_out(fn, out)
        o2 = full_out(fn, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        det = bool(torch.equal(o1, o2) and torch.equal(o1, out))
        saved[f"M{M}_NT{NT}_ctas{ctas}"] = o1.cpu()
        row = {"section": section, "M": M, "NT": NT, "ctas": ctas, "stage_us": dict(zip(NAMES, [round(v, 2) for v in st])),
               "total_us": round(cum[5], 2), "gu_gbps": round(NT * GU_BYTES / st[1] / 1e3, 1),
               "dn_gbps": round(NT * DN_BYTES / st[3] / 1e3, 1), "deterministic": det,
               "finite": bool(torch.isfinite(o1.float()).all())}
        res["rows"].append(row)
        print(f"  M={M:4d} NT={NT:3d} ctas={ctas} | " + " ".join(f"{n} {v:7.1f}" for n, v in zip(NAMES, st)) +
              f" | total {cum[5]:8.1f} us | gu {row['gu_gbps']:6.0f} GB/s dn {row['dn_gbps']:6.0f} GB/s"
              f"{'' if det else '  NOT DETERMINISTIC'}")
        knob(K_CTAS, 2)

    secs = a.sections.split(",")
    if "nt" in secs:
        print("== NT sweep, M=6 (solo decode step)")
        for NT in [int(v) for v in a.nts.split(",")]:
            for ctas in ctas_list:
                run_case(6, NT, ctas, "nt")
    if "big" in secs:
        print("== M=24 (c=4) and M=1024 (prefill)")
        for M, NT in ((24, 48), (24, 72), (24, 96), (24, 120), (1024, min(244, n_fitq))):
            for ctas in ctas_list:
                run_case(M, NT, ctas, "big")
    if "knobs" in secs:
        print("== knob sweep, M=6, shipped kernels (2 CTAs per SM); '=' output equal to the default, '!' differs")
        res["knobs"] = []
        for NT in (24, 28, 32, 36):
            fn, out = case(6, NT)
            ref = full_out(fn, out)

            def one(name, sets, lo, hi):
                for k, v in sets:
                    knob(k, v)
                cum = stage_times(fn, 6, upto=hi, frm=hi)
                t = cum[hi] - cum[lo]
                same = bool(torch.equal(full_out(fn, out), ref))
                for k, v in sets:
                    knob(k, {K_GRID_GU: 0, K_GRID_DN: 0, K_SPLIT: 4, K_SPLIT_DN: 1}[k])
                res["knobs"].append({"NT": NT, "knob": name, "us": round(t, 2), "equal": same})
                return f"{name} {t:6.1f}{'=' if same else '!'}"

            gu = [one(f"grid_gu={m}sms", [(K_GRID_GU, m * sms if m != 2 else 0)], 1, 2) for m in (2, 1, 3, 4)]
            sp = [one(f"split_max={s}", [(K_SPLIT, s)], 1, 2) for s in (4, 2, 1)]
            dn = [one(f"grid_dn={m}sms,split_dn={s}", [(K_GRID_DN, m * sms if m != 2 else 0), (K_SPLIT_DN, s)], 3, 4)
                  for m in (2, 3) for s in (1, 2, 4)]
            print(f"  NT={NT} gate-up us: " + "  ".join(gu + sp))
            print(f"  NT={NT} down us:    " + "  ".join(dn))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    if a.save:
        torch.save(saved, a.save)
    print(f"[{a.label}] BENCH-WAVES-DONE")


if __name__ == "__main__":
    main()
