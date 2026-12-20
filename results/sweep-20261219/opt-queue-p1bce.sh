#!/usr/bin/env bash
# Optimization sprint, Phase 1: a clean 300K hot prefill on the window A boot, then scheduler
# windows B and C and the decode / all-reduce window E. Every restart goes through
# sweep_window.sh (waits for an idle engine, rolls back to the keep env on a failed boot).
# Ends on the keep env.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
KEEP=sweep-envs/opt-p1a-keep.env
foreign() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(max(int(a.get('foreign_generation_tokens',0) or 0) for a in (d.get('arms') or d.get('results') or [d])))" "$1" 2>/dev/null || echo -1; }
for n in 1 2 3; do
  python3 tools/prefill_probe.py --label opt-p1a-hot300-$n $C --out $R/opt-p1a-prefill-hot300-$n.json --stream-tag=o1 --arms code:300
  [ "$(foreign $R/opt-p1a-prefill-hot300-$n.json)" = 0 ] && break
done
echo P1A-HOT300-DONE
window() {  # label env
  ROLLBACK_ENV=$KEEP WAIT_IDLE_S=900 SKIP_BENCH=1 bash tools/sweep_window.sh "$1" "$2"
  local rc=$?; echo "WINDOW-$1 rc=$rc"; [ $rc = 0 ] || return 1
  docker logs deepseek-hosted 2>&1 | grep -E "GPU KV cache size|Memory after warmup" | cut -c1-330 | tail -3
  docker logs deepseek-hosted > $R/$1-docker-boot.log 2>&1
  sleep 20
}
measure_sched() {  # label
  python3 tools/concurrency_matrix.py --label $1 $C --out $R/$1-jitter.json --workload jitter --warm-k 150 --cold-k 280
  python3 tools/prefill_probe.py --label $1-hot $C --out $R/$1-prefill-hot.json --stream-tag=o1 --arms code:150
  python3 tools/boot_report.py --out $R/$1-boot-after.json > /dev/null 2>&1
  echo "MEASURED-$1"
}
measure_decode() {  # label
  python3 tools/sweep_bench.py --label $1 --out $R/$1-bench.json --skip prefill,vision
  python3 tools/prefill_probe.py --label $1-hot $C --out $R/$1-prefill-hot.json --stream-tag=o1 --arms code:30,code:150,code:300
  python3 tools/sweep_bench.py --label $1-2 --out $R/$1-bench-2.json --skip prefill,vision,concurrent
  python3 tools/boot_report.py --out $R/$1-boot-after.json > /dev/null 2>&1
  echo "MEASURED-$1"
}
window opt-p1b sweep-envs/opt-p1b-psi4-nocap.env && measure_sched opt-p1b || echo SKIPPED-opt-p1b
window opt-p1c sweep-envs/opt-p1c-lp512-psi4.env && measure_sched opt-p1c || echo SKIPPED-opt-p1c
window opt-p1e sweep-envs/opt-p1e-probdraft-b800.env && measure_decode opt-p1e || echo SKIPPED-opt-p1e
window opt-p1-keep $KEEP && echo RESTORED-KEEP
python3 tools/boot_report.py --out $R/opt-p1-keep-boot.json > /dev/null 2>&1
echo QUEUE-P1BCE-DONE
