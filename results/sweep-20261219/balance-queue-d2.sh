#!/usr/bin/env bash
# Point D, second part: fresh-content probe, fit and saturation suite, pinned-reminder drift.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
while ! grep -q "QUEUE-D-DONE\|QUEUE-D-ABORTED" $R/balance-d-queue.log; do sleep 5; done
grep -q QUEUE-D-DONE $R/balance-d-queue.log || { echo QUEUE-D2-ABORTED; exit 1; }
python3 tools/prefill_probe.py --label balance-d-fresh $C --out $R/balance-d-prefill-fresh.json --stream-tag=x2 --arms code:30,code:150
python3 tools/concurrency_matrix.py --label balance-d $C --out $R/balance-d-peak.json --workload peak --sizes 290,290,40,40 --extra 290,290,80,80 --rounds 3 --sat-rounds 2
python3 tools/realctx_eval.py --label balance-d-pin $C --out $R/balance-d-drift-pin.json --task drift --pin --drift-targets 40,75,110,145,180,215,250,275,300
python3 tools/boot_report.py --out $R/balance-d-boot-after.json > /dev/null 2>&1
echo QUEUE-D2-DONE
