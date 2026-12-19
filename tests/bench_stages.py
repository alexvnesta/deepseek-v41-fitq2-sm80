"""Per-stage GPU timing of the fast path via the stage-limit knob (CUDA-graph replay, CUDA events).

  VLLM_DSV41_FITQ_EXT=... python3 tests/bench_stages.py --model /m --fork /fork [--knob idx=value ...] [--ms 1,6,16]
Stages: 1 prep (route + rot_in + A8), 2 gemm_gu (+ fused activation), 3 quant, 4 gemm_dn, 5 combine.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import torch

D, I_FULL, TOPK, LIMIT = 5120, 2304, 6, 10.0
NAMES = ["prep", "gemm_gu", "quant", "gemm_dn", "combine"]
DUP = 5  # knob index: duplicate stage


def load_fork(fork_dir: Path):
    spec = importlib.util.spec_from_file_location("dsv41_fitq_moe", fork_dir / "patches" / "dsv41_fitq_moe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IDLE_S = 0.3  # GPU 0 is power-capped: sustained load throttles the clock within ~0.3 s; rest before each window


def time_graph(fn, iters, idle=None):
    """One short timing window (like bench_hillclimb: 5 warm replays + `iters` timed) after an idle rest."""
    import time

    graph = torch.cuda.CUDAGraph()
    fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    time.sleep(IDLE_S if idle is None else idle)
    for _ in range(5):
        graph.replay()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        graph.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--fork", type=Path, required=True)
    ap.add_argument("--knob", action="append", default=[])
    ap.add_argument("--ms", default="1,6,16,48,256,2048")
    ap.add_argument("--total-only", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--drift", type=int, default=0)
    ap.add_argument("--sweep", default="", help="idx=v1,v2,...: total ms for each value of one knob")
    ap.add_argument("--idle", type=float, default=0.3)
    a = ap.parse_args()
    global IDLE_S
    IDLE_S = a.idle
    fork = load_fork(a.fork)
    ops = fork._load_fitq_ops()
    dev = torch.device("cuda", 0)
    for kv in a.knob:
        k, v = kv.split("=")
        ops.fitq_moe_debug_knob(int(k), int(v))
    pk = fork._pack_fitq_layer_for_tp(a.model / "fitq_t3" / "manifest.json", 2, 0, 2, D, I_FULL // 2, dev)
    ws = torch.empty((int(ops.fitq_moe_workspace_size(2048, D, I_FULL // 2, TOPK, 312)),), dtype=torch.int32, device=dev)
    n_fitq = int(pk["n_fitq"])
    torch.manual_seed(123)
    props = torch.cuda.get_device_properties(0)
    print(f"knobs: {a.knob}  device: {props.name} sms={props.multi_processor_count}")
    print("  M     | " + " | ".join(f"{n:>8s}" for n in NAMES) + " |    total ms")
    for M in [int(m) for m in a.ms.split(",")]:
        x = (torch.randn(M, D, device=dev) * 0.5).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(n_fitq, device=dev)[:TOPK] for _ in range(M)]).to(torch.int32)
        w = torch.softmax(torch.randn(M, TOPK, device=dev), -1)
        out = torch.empty_like(x)
        uniq = int(torch.unique(ids).numel())

        def fn():
            ops.fitq_moe_fused(x, ids, w, pk["ptrs"], pk["meta"], pk["units"], pk["expert_map"], pk["shared_gu_sign"],
                               pk["shared_gu_rot_in"], I_FULL // 2, LIMIT, out, ws, pk["gu_code_id"], pk["dn_code_id"])

        iters = 60 if M <= 48 else (20 if M <= 256 else 10)
        reps = a.reps

        def t():
            v = sorted(time_graph(fn, iters) for _ in range(reps))
            return v[len(v) // 2]

        if a.drift:
            import time

            def tele():
                try:
                    return f"{torch.cuda.temperature(0)}C {torch.cuda.power_draw(0) / 1000:.0f}W {torch.cuda.clock_rate(0)}MHz"
                except Exception as e:  # pynvml missing
                    return type(e).__name__

            t0 = time.time()
            for k in range(a.drift):
                v = time_graph(fn, iters, a.idle)
                print(f"  M={M} k={k:2d} t={time.time() - t0:6.2f}s {v:8.4f} ms  {tele()}")
            continue
        if a.sweep:
            idx, vals = a.sweep.split("=")
            row, ref = [], None
            for v in vals.split(","):
                ops.fitq_moe_debug_knob(int(idx), int(v))
                tv = t()
                fn()
                torch.cuda.synchronize()
                if ref is None:
                    ref = out.clone()
                row.append(f"{v}:{tv:.4f}{'=' if torch.equal(out, ref) else '!'}")
            print(f"  {M:5d} | uniq {uniq:3d} | knob {idx} -> " + "  ".join(row))
            continue
        base = t()
        if a.total_only:
            vals = sorted(time_graph(fn, iters) for _ in range(max(reps, 3)))
            print(f"  {M:5d} | uniq {uniq:3d} | min {vals[0]:8.4f}  med {vals[len(vals) // 2]:8.4f}  max {vals[-1]:8.4f} ms")
            continue
        d = []
        for s in range(1, 6):  # marginal cost of each stage: launch it twice
            ops.fitq_moe_debug_knob(DUP, s)
            d.append(t() - base)
        ops.fitq_moe_debug_knob(DUP, 0)
        print(f"  {M:5d} | " + " | ".join(f"{v * 1e3:8.1f}" for v in d) + f" | {base:9.4f}   (us per stage, uniq {uniq})")


if __name__ == "__main__":
    main()
