#!/usr/bin/env bash
# Overnight profile: back to production (opt-sw3-all.env, no diagnostic flags) and verify it.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results
n=$(ls /tmp/overnight-p0-prof/*.json.gz 2>/dev/null | wc -l)
[ "$n" -ge 4 ] || { echo "RESTORE-REFUSED: only $n traces copied to /tmp/overnight-p0-prof"; exit 1; }
docker exec deepseek-hosted rm -rf /root/.cache/vllm-prof && echo "trace dir removed from the cache mount"
ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=900 SKIP_BENCH=1 EXPECT_KV_TOKENS=1563032 \
  bash tools/sweep_window.sh overnight-p0-restore sweep-envs/opt-sw3-all.env
rc=$?; echo "WINDOW-restore rc=$rc"
docker logs deepseek-hosted > $R/overnight-p0-restore-docker-boot.log 2>&1
{
  cmp sweep-envs/opt-sw3-all.env ../../scripts/deepseek_hosted_fitq.env && echo "overrides file == opt-sw3-all.env"
  echo "engine $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:18141/health) router $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8012/health)"
  echo "start_profile endpoint: $(curl -s -m 5 -o /dev/null -w '%{http_code}' -X POST localhost:18141/start_profile) (404 = profiler not configured)"
  echo "image: $(docker inspect -f '{{.Config.Image}}' deepseek-hosted)"
  echo "diagnostic flags in container env/args: $(docker inspect -f '{{.Config.Env}} {{.Args}}' deepseek-hosted | grep -c -E 'FASTIO_VERIFY|profiler')"
  grep -h "GPU KV cache size" $R/overnight-p0-restore-docker-boot.log | head -1
  grep -h "Engram fast staging on" $R/overnight-p0-restore-docker-boot.log | head -2
  echo "log errors: $(grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error' $R/overnight-p0-restore-docker-boot.log)"
  nvidia-smi --query-gpu=index,memory.used,ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total --format=csv,noheader
  systemctl --user show deepseek-hosted -p ActiveState -p Restart -p ExecStart | cut -c1-260
} > $R/overnight-p0-restore-checks.txt 2>&1
cat $R/overnight-p0-restore-checks.txt
python3 tools/sweep_bench.py --label overnight-p0-restore --out $R/overnight-p0-restore-bench.json --skip prefill,concurrent,vision 2>&1 | tail -12
python3 tools/boot_report.py --out $R/overnight-p0-restore-boot.json > /dev/null 2>&1
echo QUEUE-RESTORE-DONE
