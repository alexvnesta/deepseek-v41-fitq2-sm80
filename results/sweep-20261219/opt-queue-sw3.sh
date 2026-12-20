#!/usr/bin/env bash
# Phase 2 queue: boot image -sw3 with all winners, then one lean verification pass.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
ROLLBACK_ENV=sweep-envs/opt-p1a-keep.env WAIT_IDLE_S=300 SKIP_BENCH=1 bash tools/sweep_window.sh opt-sw3 sweep-envs/opt-sw3-all.env
rc=$?; echo "WINDOW-opt-sw3 rc=$rc"; [ $rc = 0 ] || { echo QUEUE-SW3-ABORTED; exit 1; }
docker logs deepseek-hosted > $R/opt-sw3-docker-boot.log 2>&1
python3 tools/prefill_probe.py --label opt-sw3-fresh $C --out $R/opt-sw3-prefill-fresh.json --stream-tag=o1 --arms code:30,code:150
python3 tools/prefill_probe.py --label opt-sw3-hot $C --out $R/opt-sw3-prefill-hot.json --stream-tag=o1 --arms code:30,code:150
python3 tools/sweep_bench.py --label opt-sw3 --out $R/opt-sw3-bench.json --skip prefill,vision
python3 tools/concurrency_matrix.py --label opt-sw3 $C --out $R/opt-sw3-jitter.json --workload jitter --warm-k 150 --cold-k 150
python3 tools/sweep_stress.py --label opt-sw3-stress --out $R/opt-sw3-stress.json
python3 tools/boot_report.py --out $R/opt-sw3-boot-after.json > /dev/null 2>&1
echo QUEUE-SW3-DONE
