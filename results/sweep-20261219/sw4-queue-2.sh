#!/usr/bin/env bash
# -sw4 queue 2 (runs on the serving host):
#   1. wait for an idle engine, stop deepseek-hosted (by unit)
#   2. S1 GPU kernel parity and timing in a throwaway container (tools/sw4_gpu_tests.sh wo_a)
#   3. window-1 verification boot (E1 + S3 + S4 + V1 + V2, three verify modes on) and its traffic
#   4. window 1 (E1 + S3 + S4 + V1 + V2): measurement boot and tools/sw4_measure.sh
#   5. window 1b (E1 + S3 + V2): the same without S4 and V1, to split decode, vision and GPU KV
# A failed gate at any step puts -sw3 with opt-sw3-all.env back and stops the queue.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; SCRIPTS=../../scripts; UNIT=deepseek-hosted.service
C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
export ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=300 BOOT_TIMEOUT_S=900
say() { echo "$(date -u +%H:%M:%S) [queue-2] $*"; }
rollback() {
  say "ROLLBACK: $1"
  docker logs --tail 300 deepseek-hosted > "$R/sw4-queue-2-rollback-tail.log" 2>&1 || true
  systemctl --user stop "$UNIT"   # an engine with hung requests never reports idle
  SKIP_BENCH=1 bash tools/sweep_window.sh sw4-rollback sweep-envs/opt-sw3-all.env
  say "QUEUE-2-ROLLED-BACK (window rc=$?)"; exit 1
}

cmp -s sweep-envs/opt-sw3-all.env $SCRIPTS/deepseek_hosted_fitq.env || { say "live overrides are not opt-sw3-all.env; nothing done"; exit 2; }
grep -q "^SW4-CPU-TESTS: PASS" $R/sw4-cpu-tests.log || { say "the CPU tests of the -sw4 image have not passed; nothing done"; exit 2; }
say "image $(docker images --format '{{.ID}}' vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4); overrides backup of queue 1: $(ls $SCRIPTS/deepseek_hosted_fitq.env.bak-pre-sw4-* | tail -1)"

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

# 2. S1 GPU check (its verdict gates window 2, not window 1)
bash tools/sw4_gpu_tests.sh wo_a 2>&1 | tee $R/sw4-gpu-tests-2.log
say "GPU check wo_a: $(grep -v -i -E 'warn|deprecat' "$R/sw4-gpu-wo-a.log" | tail -1 | cut -c1-200)"

# 3. verification boot
SKIP_BENCH=1 bash tools/sweep_window.sh sw4-w1-verify sweep-envs/sw4-w1-verify.env
rc=$?; say "WINDOW sw4-w1-verify rc=$rc"; [ $rc = 0 ] || { say "QUEUE-2-ABORTED (the window restored its rollback overrides)"; exit 1; }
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

kv() { grep -h "GPU KV cache size" "$1" | head -1 | sed -E 's/^.*GPU KV cache size: ([0-9,]+) tokens.*$/\1/' | tr -d ,; }
window() {  # label, env, measure sections
  SKIP_BENCH=1 bash tools/sweep_window.sh "$1" "sweep-envs/$2"
  local rc=$?; say "WINDOW $1 rc=$rc"; [ $rc = 0 ] || { say "QUEUE-2-ABORTED (the window restored its rollback overrides)"; exit 1; }
  docker logs deepseek-hosted > "$R/$1-docker-boot.log" 2>&1
  grep -h -E "Memory after warmup" "$R/$1-docker-boot.log" | sed -E 's/^.*\] //' | cut -c1-200
  say "$1 GPU KV tokens: $(kv "$R/$1-docker-boot.log")"
  timeout 3000 bash tools/sw4_measure.sh "$1" "$3"
  [ $? = 124 ] && rollback "the measurement of $1 hung"
  docker logs deepseek-hosted 2>&1 | grep "Engram fast staging (progress)" | tail -2 | sed -E 's/^.*\] //' | cut -c1-330
  docker logs deepseek-hosted > "$R/$1-docker-after.log" 2>&1
}

# 4. window 1
window sw4-w1 sw4-w1.env decode,prefill,vision,accuracy
# 5. window 1b
window sw4-w1b sw4-w1b.env decode,prefill,vision
say QUEUE-2-DONE
