#!/usr/bin/env bash
# After the point A queue: a fresh-content probe on A, then the point D window and its tests.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
while ! grep -q QUEUE-A-DONE $R/balance-a-queue.log; do sleep 5; done
python3 tools/prefill_probe.py --label balance-a-fresh $C --out $R/balance-a-prefill-fresh.json --stream-tag -x1 --arms code:30,code:150
ROLLBACK_ENV=sweep-envs/balance-a-320k-b1024.env WAIT_IDLE_S=600 SKIP_BENCH=1 \
  bash tools/sweep_window.sh balance-d sweep-envs/balance-d-320k-b1024-io8-lp512.env
rc=$?
echo "WINDOW-D rc=$rc"
[ $rc = 0 ] || { echo QUEUE-D-ABORTED; exit 1; }
docker exec deepseek-hosted printenv VLLM_DSV41_ENGRAM_IO_THREADS
docker logs deepseek-hosted 2>&1 | grep -E "GPU KV cache size|long_prefill|non-default args" | cut -c1-900
sleep 45
python3 tools/prefill_probe.py --label balance-d-hot $C --out $R/balance-d-prefill-hot.json --arms repeat:30,code:30,code:150
python3 tools/prefill_probe.py --label balance-d-fresh $C --out $R/balance-d-prefill-fresh.json --stream-tag -x2 --arms code:30,code:150
python3 tools/concurrency_matrix.py --label balance-d $C --out $R/balance-d-jitter.json --workload jitter --warm-k 150 --cold-k 280
echo QUEUE-D-DONE
