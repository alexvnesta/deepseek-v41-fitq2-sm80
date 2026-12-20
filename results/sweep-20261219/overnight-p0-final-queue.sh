#!/usr/bin/env bash
# After the restore, on production, no restart: vision latency again, the no-penalty 300K baseline
# for the Patch #11 comparison (same prompt and seeds), and one more solo bench.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
python3 tools/vision_bench.py --label overnight-p0-vision-prod --sections latency --out $R/overnight-p0-vision-prod.json
python3 tools/sweep_bench.py --label overnight-p0-restore-2 --out $R/overnight-p0-restore-bench-2.json --skip prefill,concurrent,vision 2>&1 | grep -E "spec|saved"
python3 tools/realctx_eval.py --label overnight-p0-p11-base $C --task synth --sizes 300 --efforts high --seeds 3 \
  --salt overnight-p0-p11 --out $R/overnight-p0-p11-synth300-base.json
python3 results/overnight-p0-p11-summary.py > /dev/null
python3 tools/boot_report.py --out $R/overnight-p0-final-boot.json > /dev/null 2>&1
echo FINAL-QUEUE-DONE
