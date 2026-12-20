#!/usr/bin/env bash
# Point A (live 327680 / 1024 / 0.75 boot): probe pass 2, real-code synthesis, drift, jitter.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
python3 tools/boot_report.py --out $R/balance-a-boot.json > /dev/null 2>&1
python3 tools/prefill_probe.py --label balance-a-pass2 $C --out $R/balance-a-prefill-pass2.json --arms code:30,code:150,repeat:30
python3 tools/realctx_eval.py --label balance-a $C --out $R/balance-a-synth.json --task synth --sizes 150,300 --salt balance-a-s1
python3 tools/realctx_eval.py --label balance-a-low $C --out $R/balance-a-synth-low.json --task synth --sizes 300 --efforts low --salt balance-a-s1 > $R/balance-a-synth-low.log 2>&1 &
python3 tools/realctx_eval.py --label balance-a $C --out $R/balance-a-drift.json --task drift --drift-targets 40,75,110,145,180,215,250,275,300
wait
python3 tools/concurrency_matrix.py --label balance-a $C --out $R/balance-a-jitter.json --workload jitter --warm-k 150 --cold-k 280
echo QUEUE-A-DONE
