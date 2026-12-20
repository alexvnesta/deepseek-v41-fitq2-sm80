#!/usr/bin/env bash
# Overnight triage, queue 1: unprofiled c=4 py-spy split and jitter baseline on production (-sw3,
# opt-sw3-all.env), then ONE boot of -sw2 point E for the sw2 arm of the 300K parity check.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
PS=$(ls /tmp/overnight-triage/pyspy/py_spy-*.data/scripts/py-spy)
python3 tools/pyspy_gap.py --label overnight-triage-pyspy-w100 --out $R/overnight-triage-pyspy-c4-worker.json --conc 4 \
  --pyspy $PS --targets worker --rate 100 --duration 30 --max-tokens 9000
python3 tools/concurrency_matrix.py --label overnight-triage-base $C --out $R/overnight-triage-jitter-base.json \
  --workload jitter --warm-k 150 --cold-k 150
echo JITTER-BASE-DONE
cp -p ../../scripts/deepseek_hosted_fitq.env ../../scripts/deepseek_hosted_fitq.env.bak-pre-triage-20261220T0530Z
ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=600 SKIP_BENCH=1 EXPECT_KV_TOKENS=1284299 \
  bash tools/sweep_window.sh overnight-triage-sw2 ../../scripts/deepseek_hosted_fitq.env.bak-pre-opt-20261220T0213Z
rc=$?; echo "WINDOW-sw2 rc=$rc"; [ $rc = 0 ] || { echo QUEUE-1-ABORTED; exit 1; }
docker logs deepseek-hosted > $R/overnight-triage-sw2-docker-boot.log 2>&1
bash $R/overnight-triage-parity-queue.sh sw2
echo QUEUE-1-DONE
