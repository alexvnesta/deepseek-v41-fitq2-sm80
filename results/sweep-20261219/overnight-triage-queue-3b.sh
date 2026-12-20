#!/usr/bin/env bash
# Final production boot and checks (queue 3), then the mid-size-turn probe at cap 512.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
bash results/overnight-triage-queue-3.sh sweep-envs/opt-sw3-all.env 1563032
python3 tools/midturn_probe.py --label overnight-triage-midturn-lp512 --out results/overnight-triage-midturn-lp512.json --corpus vllm035-vo1-py.tgz --token-cache results/balance-tokcache.json 2>&1 | tail -8
echo "log errors after probe: $(docker logs deepseek-hosted 2>&1 | grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error')"
echo "engine $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:18141/health) router $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8012/health) (end of queue)"
echo QUEUE-3B-DONE
