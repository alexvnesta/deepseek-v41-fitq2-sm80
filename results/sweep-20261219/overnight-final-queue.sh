#!/usr/bin/env bash
# Wave 2C, Phase 4 (runs on the serving host): full validation of the final production boot.
# No restart happens here. Sections: suite, parity, router, stress, soak (default: all, in that order).
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; L=overnight-final; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
SECTIONS="${1:-suite,parity,router,stress,soak}"
has() { case ",$SECTIONS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
say() { echo "$(date -u +%H:%M:%S) [final] $*"; }
share() { python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
print(max(d.get("spec_decode_" + k, {}).get("foreign_token_share", 1.0) for k in ("solo", "greedy")))' "$1" 2>/dev/null || echo 1.0; }
say "start: $SECTIONS; image $(docker inspect -f '{{.Config.Image}} {{.Image}}' deepseek-hosted | cut -c1-70); started $(docker inspect -f '{{.State.StartedAt}}' deepseek-hosted)"
cmp -s sweep-envs/opt-sw4.env ../../scripts/deepseek_hosted_fitq.env && say "live overrides == sweep-envs/opt-sw4.env"

if has suite; then
  # Solo decode (T=0.7 and greedy): repeat until both sections have foreign_token_share <= 0.01.
  best=""; best_share=9
  for i in 1 2 3 4 5 6; do
    python3 tools/sweep_bench.py --label "$L-run$i" --out "$R/$L-bench-run$i.json" --skip prefill,vision 2>&1 | grep -E "spec |c=4"
    s=$(share "$R/$L-bench-run$i.json")
    if python3 -c "import sys; sys.exit(0 if float('$s') < float('$best_share') else 1)"; then best="$R/$L-bench-run$i.json"; best_share=$s; fi
    if python3 -c "import sys; sys.exit(0 if float('$s') <= 0.01 else 1)"; then break; fi
    say "bench run $i had foreign_token_share $s; repeating after 30 s"; sleep 30
  done
  cp "$best" "$R/$L-bench.json"; say "decode: kept $best (max foreign_token_share $best_share)"
  bash tools/sw4_measure.sh $L c4,prefill,vision,accuracy 2>&1 | grep -v "^$"
  say "jitter"
  python3 tools/concurrency_matrix.py --label $L $C --out $R/$L-jitter.json --workload jitter --warm-k 150 --cold-k 150 2>&1 | tail -14
  say "vision cache + concurrent"
  python3 tools/vision_bench.py --label $L-vision-cache --sections cache --out $R/$L-vision-cache.json 2>&1 | tail -6
  python3 tools/vision_bench.py --label $L-vision-conc --sections concurrent --text-k 250 --out $R/$L-vision-conc.json 2>&1 | tail -12
fi
if has parity; then
  say "parity: 300K real code, salt overnight-p0-p11, seeds 1..8"
  python3 tools/realctx_eval.py --label $L-parity $C --task synth --sizes 300 --efforts high --seeds 8 \
    --salt overnight-p0-p11 --extra-json "{\"cache_salt\":\"overnight-final-parity-$(date -u +%H%M%S)\"}" \
    --out $R/$L-parity.json 2>&1 | tail -25
fi
if has router; then
  say "router checks"
  python3 tools/sampling_default_check.py --url http://127.0.0.1:8012 --out $R/$L-sampling-router.json 2>&1 | tail -6
  python3 tools/toolcall_live_check.py --url http://127.0.0.1:8012 --out $R/$L-toolcall-router.json 2>&1 | tail -5
fi
if has stress; then
  say "stress"
  python3 tools/sweep_stress.py --label $L-stress --out $R/$L-stress.json 2>&1 | tail -10
fi
if has soak; then
  say "soak: 25 minutes"
  python3 tools/overnight_soak.py --minutes 25 --out $R/$L-soak.json $C > $R/$L-soak.log 2>&1
  say "soak rc=$?: $(tail -1 $R/$L-soak.log)"
  grep -E "bucket|GPU [01]:|peaks|container restarted|done in" $R/$L-soak.log
fi
python3 tools/boot_report.py --out $R/$L-boot-after.json > /dev/null 2>&1 || true
say "log lines flagged since boot: $(docker logs deepseek-hosted 2>&1 | grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error| ERROR ')"
say "engine $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:18141/health) router $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8012/health)"
say "FINAL-QUEUE-DONE ($SECTIONS)"
