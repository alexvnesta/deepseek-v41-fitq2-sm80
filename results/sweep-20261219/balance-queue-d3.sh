#!/usr/bin/env bash
# Point D, resequenced: fit and saturation suite, then hot-cache reruns of jitter and the probe.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
while pgrep -f "prefill_probe.py --label balance-d-fresh" >/dev/null; do sleep 3; done
python3 tools/concurrency_matrix.py --label balance-d $C --out $R/balance-d-peak.json --workload peak --sizes 290,290,40,40 --extra 290,290,80,80 --rounds 3 --sat-rounds 2
python3 tools/concurrency_matrix.py --label balance-d-hot $C --out $R/balance-d-jitter-hot.json --workload jitter --warm-k 150 --cold-k 280
python3 tools/prefill_probe.py --label balance-d-pass2 $C --out $R/balance-d-prefill-pass2.json --arms code:30,code:150,repeat:30
python3 tools/boot_report.py --out $R/balance-d-boot-after.json > /dev/null 2>&1
echo QUEUE-D3-DONE
