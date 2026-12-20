#!/usr/bin/env bash
# Final window: point E (327680 / 1024 / long-prefill cap 512), then the checks on the live boot.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
A_ENV=sweep-envs/balance-a-320k-b1024.env
while ! grep -q "QUEUE-C2-DONE" $R/balance-c2-queue.log; do sleep 5; done

ROLLBACK_ENV=$A_ENV WAIT_IDLE_S=900 SKIP_BENCH=1 EXPECT_KV_TOKENS=1284299 \
  bash tools/sweep_window.sh balance-e sweep-envs/balance-e-320k-b1024-lp512.env
rc=$?; echo "WINDOW-E rc=$rc"
[ $rc = 0 ] || { echo QUEUE-E-ABORTED; exit 1; }
docker logs deepseek-hosted 2>&1 | grep -E "GPU KV cache size|Memory after warmup" | cut -c1-420
sleep 30
python3 tools/prefill_probe.py --label balance-e $C --out $R/balance-e-prefill.json --arms code:30
python3 tools/prefill_probe.py --label balance-e-pass2 $C --out $R/balance-e-prefill-pass2.json --arms code:30,repeat:30
python3 tools/concurrency_matrix.py --label balance-e $C --out $R/balance-e-jitter.json --workload jitter --warm-k 150 --cold-k 280
echo E-JITTER-DONE
python3 tools/realctx_eval.py --label balance-e-pin $C --out $R/balance-e-drift-pin.json --task drift --pin
echo E-DRIFT-DONE
python3 tools/sweep_stress.py --label balance-e-stress --out $R/balance-e-stress.json
echo E-STRESS-DONE
python3 tools/longctx_eval.py --url http://127.0.0.1:8012 --engine-url http://127.0.0.1:18141 \
  --label balance-e-router --out $R/balance-e-router-smoke.json --families niah,adherence --sizes 32,300
echo E-ROUTER-DONE
python3 tools/boot_report.py --out $R/balance-e-boot-after.json > /dev/null 2>&1
echo QUEUE-E-DONE
