#!/usr/bin/env bash
# Optimization sprint, Phase 1 scheduler windows B and C. Each: restart through sweep_window.sh
# (waits for an idle engine, rolls back to the keep env on a failed boot), then the mixed-load
# jitter workload and a solo hot prefill probe. Ends on the keep env.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
KEEP=sweep-envs/opt-p1a-keep.env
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
for spec in "$@"; do
  label=${spec%%=*}; env=${spec#*=}
  window "$label" "sweep-envs/$env" && measure_sched "$label" || echo "SKIPPED-$label"
done
window opt-p1-keep $KEEP && echo RESTORED-KEEP
echo QUEUE-P1BC-DONE
