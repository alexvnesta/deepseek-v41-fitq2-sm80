#!/usr/bin/env bash
# Overnight triage, queue 2: ONE diagnostic boot of -sw3 (verify 5000 + V3 + lp768), then
#   A  Engram fast staging verified on a cold 300K real-code prefill and its decode
#   V3 vision bench (latency, cache, accuracy, concurrent 4 images + 250K text)
#   S  jitter with the 768 cap
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
ENVF=${1:-sweep-envs/overnight-triage-diag.env}; TAG=${2:-diag}
ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=600 SKIP_BENCH=1 bash tools/sweep_window.sh overnight-triage-$TAG $ENVF
rc=$?; echo "WINDOW-$TAG rc=$rc"; [ $rc = 0 ] || { echo QUEUE-2-ABORTED; exit 1; }
docker logs deepseek-hosted > $R/overnight-triage-$TAG-docker-boot.log 2>&1
grep -h -E "GPU KV cache size|Engram fast staging on|vision|Vision" $R/overnight-triage-$TAG-docker-boot.log | cut -c1-400 | head -12
# A: cold 300K real code under verification (own cache_salt = cold prefill); 3 seeds use up the budget
python3 tools/realctx_eval.py --label overnight-triage-verify $C --task synth --sizes 300 --efforts high --seeds 3 \
  --salt overnight-p0-p11 --extra-json '{"cache_salt":"overnight-triage-verify"}' --out $R/overnight-triage-verify-synth300.json
docker logs deepseek-hosted 2>&1 | grep -E "Engram fast staging \(|Engram fast staging disabled|verification mismatch" > $R/overnight-triage-engram-verify.log
cat $R/overnight-triage-engram-verify.log | cut -c1-420
echo CHECK-A-DONE
python3 tools/vision_bench.py --label overnight-triage-v3 --sections latency,cache,accuracy --accuracy-modes none:0,high:0.7 --out $R/overnight-triage-vision-v3.json
python3 tools/vision_bench.py --label overnight-triage-v3-lat2 --sections latency --out $R/overnight-triage-vision-v3-lat2.json
python3 tools/vision_bench.py --label overnight-triage-v3-conc --sections concurrent --text-k 250 --out $R/overnight-triage-vision-v3-conc.json
echo VISION-DONE
python3 tools/concurrency_matrix.py --label overnight-triage-lp768 $C --out $R/overnight-triage-jitter-lp768.json \
  --workload jitter --warm-k 150 --cold-k 150
python3 tools/concurrency_matrix.py --label overnight-triage-lp768-b $C --out $R/overnight-triage-jitter-lp768-b.json \
  --workload jitter --warm-k 150 --cold-k 150
docker logs deepseek-hosted 2>&1 | grep -E "Engram fast staging \(|Engram fast staging disabled|verification mismatch" > $R/overnight-triage-engram-verify.log
echo "log errors: $(docker logs deepseek-hosted 2>&1 | grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error')"
python3 tools/boot_report.py --out $R/overnight-triage-$TAG-boot-after.json > /dev/null 2>&1
echo QUEUE-2-DONE
