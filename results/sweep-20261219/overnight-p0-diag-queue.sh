#!/usr/bin/env bash
# Overnight profile: ONE diagnostic boot (Engram verify 50 steps + torch profiler armed), then every
# measurement that needs it. Production is restored by overnight-p0-restore-queue.sh.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
P=/home/alex/dsv41-a100-qual-20261125/cache-fitq/vllm-prof
ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=900 SKIP_BENCH=1 EXPECT_KV_TOKENS=1563032 \
  bash tools/sweep_window.sh overnight-p0-diag sweep-envs/overnight-p0-diag.env
rc=$?; echo "WINDOW-diag rc=$rc"; [ $rc = 0 ] || { echo QUEUE-DIAG-ABORTED; exit 1; }
docker logs deepseek-hosted > $R/overnight-p0-diag-docker-boot.log 2>&1
python3 tools/prefill_probe.py --label overnight-p0-diag $C --out $R/overnight-p0-diag-prefill.json --stream-tag=v1 --arms code:30
python3 tools/decode_profile.py --label overnight-p0 --prefix c1 --conc 1 --iters 40 --out $R/overnight-p0-profile-c1.json
docker logs deepseek-hosted 2>&1 | grep -E "Engram fast staging|verif" > $R/overnight-p0-engram-verify.log
python3 tools/decode_profile.py --label overnight-p0 --prefix c4 --conc 4 --iters 40 --out $R/overnight-p0-profile-c4.json
python3 tools/decode_profile.py --label overnight-p0 --prefix vis4 --vision 4 --out $R/overnight-p0-profile-vis4.json
echo PROFILES-DONE; ls -la $P
mkdir -p /tmp/overnight-p0-prof && cp $P/* /tmp/overnight-p0-prof/ && echo TRACES-COPIED
python3 tools/vision_bench.py --label overnight-p0-vision --sections latency,cache,accuracy --accuracy-modes none:0,high:0.7 --out $R/overnight-p0-vision.json
python3 tools/vision_bench.py --label overnight-p0-vision-conc --sections concurrent --text-k 250 --out $R/overnight-p0-vision-conc.json
python3 tools/tokenize_timing.py $C --sizes 150,300 --salt overnight-p0-p11 --out $R/overnight-p0-tokenize.json
docker logs deepseek-hosted 2>&1 | grep -E "Engram fast staging|verif" > $R/overnight-p0-engram-verify.log
python3 tools/boot_report.py --out $R/overnight-p0-diag-boot-after.json > /dev/null 2>&1
echo QUEUE-DIAG-DONE
