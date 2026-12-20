#!/usr/bin/env bash
# Point B (1536 batched tokens) and point C (409600 window), one after the other.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
A_ENV=sweep-envs/balance-a-320k-b1024.env
while ! grep -q "QUEUE-D4-DONE" $R/balance-d4-queue.log; do sleep 5; done

ROLLBACK_ENV=$A_ENV WAIT_IDLE_S=900 SKIP_BENCH=1 bash tools/sweep_window.sh balance-b sweep-envs/balance-b-320k-b1536.env
rc=$?; echo "WINDOW-B rc=$rc"
if [ $rc = 0 ]; then
  docker logs deepseek-hosted 2>&1 | grep -E "GPU KV cache size|Memory after warmup" | cut -c1-420
  sleep 30
  python3 tools/prefill_probe.py --label balance-b $C --out $R/balance-b-prefill.json --arms code:30
  python3 tools/prefill_probe.py --label balance-b-pass2 $C --out $R/balance-b-prefill-pass2.json --arms code:30,repeat:30
  python3 tools/concurrency_matrix.py --label balance-b $C --out $R/balance-b-jitter.json --workload jitter --warm-k 150 --cold-k 280
  python3 tools/boot_report.py --out $R/balance-b-boot-after.json > /dev/null 2>&1
fi
echo QUEUE-B-DONE

ROLLBACK_ENV=$A_ENV WAIT_IDLE_S=900 SKIP_BENCH=1 bash tools/sweep_window.sh balance-c sweep-envs/balance-c-400k-b1024-lp512.env
rc=$?; echo "WINDOW-C rc=$rc"
if [ $rc = 0 ]; then
  docker logs deepseek-hosted 2>&1 | grep -E "GPU KV cache size|Memory after warmup" | cut -c1-420
  sleep 30
  python3 tools/prefill_probe.py --label balance-c $C --out $R/balance-c-prefill.json --arms code:30
  python3 tools/prefill_probe.py --label balance-c-pass2 $C --out $R/balance-c-prefill-pass2.json --arms code:30,repeat:30
  python3 tools/realctx_eval.py --label balance-c $C --out $R/balance-c-synth.json --task synth --sizes 380 --salt balance-c-s1
  python3 tools/realctx_eval.py --label balance-c $C --out $R/balance-c-drift.json --task drift --drift-targets 40,80,120,160,200,240,280,320,350,380
  python3 tools/concurrency_matrix.py --label balance-c $C --out $R/balance-c-peak.json --workload peak --sizes 380,380,40,40 --extra 380,100,100 --rounds 2 --sat-rounds 2
  python3 tools/boot_report.py --out $R/balance-c-boot-after.json > /dev/null 2>&1
fi
echo QUEUE-C-DONE
