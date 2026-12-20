#!/usr/bin/env bash
# -sw4 queue 1 (runs on the serving host):
#   1. back up the live overrides, wait for an idle engine, stop deepseek-hosted (by unit)
#   2. GPU kernel checks in throwaway containers (tools/sw4_gpu_tests.sh)
#   3. window-1 verification boot (E1 + S3 + S4 + V1 + V2, three verify modes on) and its traffic
#   4. window-1 measurement boot and tools/sw4_measure.sh
# A failed gate at any step puts -sw3 with opt-sw3-all.env back and stops the queue.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; SCRIPTS=../../scripts; UNIT=deepseek-hosted.service
C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
export ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=300 BOOT_TIMEOUT_S=900
say() { echo "$(date -u +%H:%M:%S) [queue-1] $*"; }
rollback() {
  say "ROLLBACK: $1"
  docker logs --tail 300 deepseek-hosted > "$R/sw4-queue-1-rollback-tail.log" 2>&1 || true
  systemctl --user stop "$UNIT"   # an engine with hung requests never reports idle
  SKIP_BENCH=1 bash tools/sweep_window.sh sw4-rollback sweep-envs/opt-sw3-all.env
  say "QUEUE-1-ROLLED-BACK (window rc=$?)"; exit 1
}

cmp -s sweep-envs/opt-sw3-all.env $SCRIPTS/deepseek_hosted_fitq.env || { say "live overrides are not opt-sw3-all.env; nothing done"; exit 2; }
ts=$(date -u +%Y%m%dT%H%M%SZ)
cp -p $SCRIPTS/deepseek_hosted_fitq.env "$SCRIPTS/deepseek_hosted_fitq.env.bak-pre-sw4-$ts"
say "overrides backed up to deepseek_hosted_fitq.env.bak-pre-sw4-$ts"

# 1. stop production once nothing is in flight
t0=$SECONDS
while :; do
  n=$(curl -s -m 5 http://127.0.0.1:18141/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ {s+=$NF} END {print s+0}')
  [ "${n%.*}" = 0 ] && break
  [ $((SECONDS - t0)) -ge 300 ] && { say "REFUSED: $n request(s) in flight for 300 s; nothing done"; exit 2; }
  sleep 2
done
python3 tools/boot_report.py --out $R/sw4-pre-gpu-outgoing-boot.json > /dev/null 2>&1 || true
say "stopping $UNIT for the GPU checks"
systemctl --user stop "$UNIT"
for _ in $(seq 1 90); do
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')
  [ -z "$apps" ] && ! docker inspect deepseek-hosted > /dev/null 2>&1 && break
  sleep 2
done

# 2. GPU checks
bash tools/sw4_gpu_tests.sh 2>&1 | tee $R/sw4-gpu-tests.log
last() { grep -v -i -E 'warn|deprecat' "$R/sw4-gpu-$1.log" | tail -1; }
say "GPU checks: wo_a=$(last wo-a) gemv=$(last gemv) vision=$(last vision) s4=$(last s4)"
[ "$(last s4)" = PASS ] || rollback "the S4 two-GPU parity test did not pass"
[ "$(last vision)" = PASS ] || rollback "the V1 GPU test did not pass"

# 3. verification boot
SKIP_BENCH=1 bash tools/sweep_window.sh sw4-w1-verify sweep-envs/sw4-w1-verify.env
rc=$?; say "WINDOW sw4-w1-verify rc=$rc"; [ $rc = 0 ] || { say "QUEUE-1-ABORTED (the window restored its rollback overrides)"; exit 1; }
docker logs deepseek-hosted > $R/sw4-w1-verify-docker-boot.log 2>&1
T="timeout 900"
$T python3 tools/prefill_probe.py --label sw4-w1v-a $C --out $R/sw4-w1v-prefill-a.json --stream-tag=sw4v --arms code:30 2>&1 | tail -2
[ "${PIPESTATUS[0]}" = 124 ] && rollback "a prefill request hung on the verification boot"
$T python3 tools/sweep_bench.py --label sw4-w1v --out $R/sw4-w1v-bench.json --skip prefill,vision --reps 1 2>&1 | grep -E "spec |c=4"
[ "${PIPESTATUS[0]}" = 124 ] && rollback "a decode request hung on the verification boot"
$T python3 tools/vision_bench.py --label sw4-w1v-vision --sections latency --counts 1,4 --out $R/sw4-w1v-vision.json 2>&1 | grep -c "latency"
[ "${PIPESTATUS[0]}" = 124 ] && rollback "a vision request hung on the verification boot"
sleep 11
$T python3 tools/prefill_probe.py --label sw4-w1v-b $C --out $R/sw4-w1v-prefill-b.json --stream-tag=sw4v --arms code:30 2>&1 | tail -2
[ "${PIPESTATUS[0]}" = 124 ] && rollback "a prefill request hung on the verification boot"
L=$R/sw4-w1-verify-docker-after.log; docker logs deepseek-hosted > $L 2>&1
grep -h -E "Engram fast staging \(verification finished\)|Engram decode-path staging|shared global top-k|prefetch (verified|verify|active|enabled)|prefetch: not used|prefetch not used|Lamport protocol|Engram fast staging disabled" $L \
  | sed -E 's/^.*\] //' | sort | uniq -c | sort -rn | cut -c1-330 > $R/sw4-w1-verify-lines.txt
cat $R/sw4-w1-verify-lines.txt
e1_done=$(grep -c "Engram fast staging (verification finished)" $L)
e1_bad=$(grep "Engram fast staging (verification finished)" $L | grep -v -c "mismatches=0;")
e1_dis=$(grep -c "Engram fast staging disabled" $L)
s3_ok=$(grep -c -E "shared global top-k verify: compared tables=[1-9][0-9]* .*mismatches=0( |$)" $L)
s3_bad=$(grep "shared global top-k verify" $L | grep -v -c -E "mismatches=0( |$)")
v1_ok=$(grep -c -E "prefetch verified passes=[0-9]+ stages=[0-9]+ mismatches=0( |$)" $L)
v1_bad=$(grep -c -E "prefetch verify MISMATCH|prefetch verified .*mismatches=[1-9]" $L)
s4=$(grep -c "runs the one-shot Lamport" $L)
errs=$(grep -c -E 'out of memory|OutOfMemory|Traceback|CUDA error' $L)
say "verify gates: E1 finished=$e1_done bad=$e1_bad disabled=$e1_dis | S3 ok-lines=$s3_ok bad=$s3_bad | V1 ok=$v1_ok bad=$v1_bad | S4 one-shot ranks=$s4 | log errors=$errs"
if [ "$e1_done" -lt 2 ] || [ "$e1_bad" != 0 ] || [ "$e1_dis" != 0 ] || [ "$s3_ok" -lt 1 ] || [ "$s3_bad" != 0 ] \
   || [ "$v1_ok" -lt 1 ] || [ "$v1_bad" != 0 ] || [ "$s4" != 2 ] || [ "$errs" != 0 ]; then
  rollback "a verification gate failed"
fi

# 4. measurement boot
SKIP_BENCH=1 bash tools/sweep_window.sh sw4-w1 sweep-envs/sw4-w1.env
rc=$?; say "WINDOW sw4-w1 rc=$rc"; [ $rc = 0 ] || { say "QUEUE-1-ABORTED (the window restored its rollback overrides)"; exit 1; }
docker logs deepseek-hosted > $R/sw4-w1-docker-boot.log 2>&1
grep -h "GPU KV cache size" $R/sw4-w1-docker-boot.log | head -1
bash tools/sw4_measure.sh sw4-w1 decode,prefill,vision,accuracy
docker logs deepseek-hosted 2>&1 | grep "Engram fast staging (progress)" | tail -2 | sed -E 's/^.*\] //' | cut -c1-330
say QUEUE-1-DONE
