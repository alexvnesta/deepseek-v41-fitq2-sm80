#!/usr/bin/env bash
# Point D: true over-capacity run. Re-attaches to the 8 sessions of balance-d-peak (same salt, so
# their prompts are byte-identical and come from GPU KV, host RAM or NVMe) and adds a ninth.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
while ! grep -q "QUEUE-D3-DONE" $R/balance-d3-queue.log; do sleep 5; done
SALT=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["salt"])' $R/balance-d-peak.json)
python3 tools/concurrency_matrix.py --label balance-d-sat $C --out $R/balance-d-peak-saturate.json --workload peak --salt "$SALT" \
  --sizes 290,290,40,40 --extra 290,290,80,80,290 --rounds 1 --sat-rounds 2
python3 tools/boot_report.py --out $R/balance-d-boot-after.json > /dev/null 2>&1
echo QUEUE-D4-DONE
