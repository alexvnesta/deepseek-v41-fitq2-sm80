#!/usr/bin/env bash
# Overnight triage, queue 3: final production boot and its checks.
#   usage: overnight-triage-queue-3.sh <overrides.env> <expected GPU KV tokens>
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; ENVF=$1; KV=$2
ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=900 SKIP_BENCH=1 EXPECT_KV_TOKENS=$KV \
  bash tools/sweep_window.sh overnight-triage-final $ENVF
rc=$?; echo "WINDOW-final rc=$rc"
docker logs deepseek-hosted > $R/overnight-triage-final-docker-boot.log 2>&1
{
  cmp $ENVF ../../scripts/deepseek_hosted_fitq.env && echo "overrides file == $ENVF"
  echo "engine $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:18141/health) router $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8012/health)"
  echo "image: $(docker inspect -f '{{.Config.Image}}' deepseek-hosted)"
  echo "diagnostic flags in container env/args: $(docker inspect -f '{{.Config.Env}} {{.Args}}' deepseek-hosted | grep -c -E 'FASTIO_VERIFY|profiler')"
  echo "args tail: $(docker inspect -f '{{.Args}}' deepseek-hosted | grep -o -E '\-\-long-prefill-token-threshold [0-9]+|\-\-prefill-schedule-interval [0-9]+|\-\-mm-encoder-tp-mode [a-z]+' | tr '\n' ' ')"
  grep -h "GPU KV cache size" $R/overnight-triage-final-docker-boot.log | head -1
  grep -h "Engram fast staging on" $R/overnight-triage-final-docker-boot.log | head -2
  echo "log errors: $(grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error' $R/overnight-triage-final-docker-boot.log)"
  nvidia-smi --query-gpu=index,memory.used,ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total --format=csv,noheader
  systemctl --user show deepseek-hosted -p ActiveState -p Restart -p ExecStart | cut -c1-260
  systemctl --user is-active deepseek-autorecover.timer
} > $R/overnight-triage-final-checks.txt 2>&1
cat $R/overnight-triage-final-checks.txt
python3 tools/sweep_bench.py --label overnight-triage-final --out $R/overnight-triage-final-bench.json --skip prefill,concurrent,vision 2>&1 | tail -12
python3 tools/sampling_default_check.py --url http://127.0.0.1:8012 --out $R/overnight-triage-final-sampling-router.json 2>&1 | tail -6
python3 tools/vision_bench.py --label overnight-triage-final-vision --sections latency --out $R/overnight-triage-final-vision.json 2>&1 | tail -5
# second pass: the first image request after a boot pays a one-time render cost
python3 tools/vision_bench.py --label overnight-triage-final-vision-lat2 --sections latency --out $R/overnight-triage-final-vision-lat2.json 2>&1 | tail -5
python3 tools/vision_bench.py --label overnight-triage-final-vision-lat3 --sections latency --out $R/overnight-triage-final-vision-lat3.json 2>&1 | tail -5
echo "log errors after checks: $(docker logs deepseek-hosted 2>&1 | grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error')" | tee -a $R/overnight-triage-final-checks.txt
echo "engine $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:18141/health) router $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8012/health) (after checks)" | tee -a $R/overnight-triage-final-checks.txt
python3 tools/boot_report.py --out $R/overnight-triage-final-boot.json > /dev/null 2>&1
echo QUEUE-3-DONE
