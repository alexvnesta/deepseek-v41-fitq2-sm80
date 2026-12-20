#!/usr/bin/env bash
# Optimization sprint, Phase 1 window A: point E + indexer logits budget 256 MiB + workspace
# diagnostic + generation defaults. Pre-window controls first (same boot as the baseline).
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
E_ENV=sweep-envs/balance-e-320k-b1024-lp512.env
python3 tools/sampling_default_check.py --out $R/opt-base-sampling-engine.json
python3 tools/sampling_default_check.py --url http://127.0.0.1:8012 --out $R/opt-base-sampling-router.json
python3 tools/prefill_probe.py --label opt-base-hot2 $C --out $R/opt-base-prefill-hot2.json --stream-tag=o1 --arms code:300,code:30
python3 tools/sweep_bench.py --label opt-base-3 --out $R/opt-base-bench-3.json --skip prefill,concurrent,vision
echo PRE-P1A-DONE
ROLLBACK_ENV=$E_ENV WAIT_IDLE_S=900 SKIP_BENCH=1 \
  bash tools/sweep_window.sh opt-p1a sweep-envs/opt-p1a-lp512-logits256-gencfg.env
rc=$?; echo "WINDOW-P1A rc=$rc"
[ $rc = 0 ] || { echo QUEUE-P1A-ABORTED; exit 1; }
docker logs deepseek-hosted 2>&1 | grep -E "GPU KV cache size|Memory after warmup|default .*sampling|generation config" | cut -c1-520
docker logs deepseek-hosted > $R/opt-p1a-docker-boot.log 2>&1
sleep 20
python3 tools/sampling_default_check.py --out $R/opt-p1a-sampling-engine.json
python3 tools/sampling_default_check.py --url http://127.0.0.1:8012 --out $R/opt-p1a-sampling-router.json
python3 tools/prefill_probe.py --label opt-p1a-warm $C --out $R/opt-p1a-prefill-warm.json --stream-tag=o1 --arms code:30,code:150,code:300
python3 tools/prefill_probe.py --label opt-p1a-hot $C --out $R/opt-p1a-prefill-hot.json --stream-tag=o1 --arms code:30,code:150,code:300
echo P1A-PREFILL-DONE
python3 tools/sweep_bench.py --label opt-p1a --out $R/opt-p1a-bench.json --skip prefill,vision
python3 tools/concurrency_matrix.py --label opt-p1a $C --out $R/opt-p1a-jitter.json --workload jitter --warm-k 150 --cold-k 280
echo P1A-JITTER-DONE
python3 tools/sweep_stress.py --label opt-p1a-stress --out $R/opt-p1a-stress.json
python3 tools/boot_report.py --out $R/opt-p1a-boot-after.json > /dev/null 2>&1
echo QUEUE-P1A-DONE
