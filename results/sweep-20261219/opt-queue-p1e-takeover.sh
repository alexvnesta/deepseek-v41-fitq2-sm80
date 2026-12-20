#!/usr/bin/env bash
# Takes over from opt-queue-p1bce.sh once window E has booted: that queue probes prefill once
# after the restart, which is a first-touch pass (loading the weights evicts the Engram page
# cache), and the MAX_BATCHED=800 question needs a hot pass. Stops the old queue by exact PID
# (its running benchmark finishes on its own), then: first-touch pass, hot pass, second decode
# bench, restore the keep env, and the hot baseline at 1024 on the keep boot.
#   usage: opt-queue-p1e-takeover.sh <queue pid> [<queue pid> ...]
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
KEEP=sweep-envs/opt-p1a-keep.env
Q=$R/opt-p1bce-queue.log
until grep -qa "WINDOW-opt-p1e rc=" $Q; do sleep 5; done
if ! grep -qa "WINDOW-opt-p1e rc=0" $Q; then echo "TAKEOVER: window E did not boot; leaving the queue alone"; exit 0; fi
sleep 30    # the queue is in its first decode bench now
for pid in "$@"; do
  if [ "$(ps -o comm= -p "$pid" 2>/dev/null)" = bash ] && tr '\0' ' ' < /proc/$pid/cmdline | grep -q opt-queue-p1bce.sh; then
    kill "$pid" && echo "TAKEOVER: stopped queue pid $pid"
  fi
done
while pgrep -f "sweep_bench.py --label opt-p1e " > /dev/null; do sleep 5; done
echo "TAKEOVER: first decode bench finished"
python3 tools/prefill_probe.py --label opt-p1e-warm $C --out $R/opt-p1e-prefill-warm.json --stream-tag=o1 --arms code:30,code:150,code:300
python3 tools/prefill_probe.py --label opt-p1e-hot $C --out $R/opt-p1e-prefill-hot.json --stream-tag=o1 --arms code:30,code:150,code:300
python3 tools/sweep_bench.py --label opt-p1e-2 --out $R/opt-p1e-bench-2.json --skip prefill,vision,concurrent
python3 tools/boot_report.py --out $R/opt-p1e-boot-after.json > /dev/null 2>&1
echo MEASURED-opt-p1e
ROLLBACK_ENV=$KEEP WAIT_IDLE_S=900 SKIP_BENCH=1 bash tools/sweep_window.sh opt-p1-keep $KEEP
rc=$?; echo "WINDOW-opt-p1-keep rc=$rc"; [ $rc = 0 ] || { echo TAKEOVER-ABORTED; exit 1; }
docker logs deepseek-hosted > $R/opt-p1-keep-docker-boot.log 2>&1
sleep 20
python3 tools/prefill_probe.py --label opt-p1-keep-warm $C --out $R/opt-p1-keep-prefill-warm.json --stream-tag=o1 --arms code:30,code:150,code:300
python3 tools/prefill_probe.py --label opt-p1-keep-hot $C --out $R/opt-p1-keep-prefill-hot.json --stream-tag=o1 --arms code:30,code:150,code:300
python3 tools/sweep_bench.py --label opt-p1-keep --out $R/opt-p1-keep-bench.json --skip prefill,vision
python3 tools/boot_report.py --out $R/opt-p1-keep-boot.json > /dev/null 2>&1
echo QUEUE-P1E-TAKEOVER-DONE
