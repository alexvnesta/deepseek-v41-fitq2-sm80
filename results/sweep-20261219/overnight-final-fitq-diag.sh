#!/usr/bin/env bash
# Wave 2C, Phase 1 item 3 (runs on the serving host): one stop of deepseek-hosted for the FITQ
# cold-MoE wave / occupancy / bandwidth microbench on both GPUs, then the parity and conformance
# checks of the candidate library. Leaves the unit STOPPED; the caller starts the next boot
# through tools/sweep_window.sh (candidate window or opt-sw4.env).
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=$PWD/results; UNIT=deepseek-hosted.service
W=/home/alex/dsv41-a100-qual-20261125/work/modcall-fitq-20261218
M=/home/alex/dsv41-a100-qual-20261125/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3
O=$R/overnight-final-fitq; mkdir -p "$O"
say() { echo "$(date -u +%H:%M:%S) [fitq-diag] $*"; }
cmp -s sweep-envs/opt-sw4.env ../../scripts/deepseek_hosted_fitq.env || { say "live overrides are not opt-sw4.env; nothing done"; exit 2; }
t0=$SECONDS
while :; do
  n=$(curl -s -m 5 http://127.0.0.1:18141/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ {s+=$NF} END {print s+0}')
  [ "${n%.*}" = 0 ] && break
  [ $((SECONDS - t0)) -ge 300 ] && { say "REFUSED: $n request(s) in flight for 300 s; nothing done"; exit 2; }
  sleep 2
done
python3 tools/boot_report.py --out $R/overnight-final-fitq-outgoing-boot.json > /dev/null 2>&1 || true
docker logs deepseek-hosted 2>&1 | grep -E "Engram fast staging" > $R/overnight-final-fitq-outgoing-engram.log
say "stopping $UNIT"
systemctl --user stop "$UNIT"
for _ in $(seq 1 90); do
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')
  [ -z "$apps" ] && ! docker inspect deepseek-hosted > /dev/null 2>&1 && break
  sleep 2
done
say "GPUs free: '$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')'"

run() {  # gpu, tag, library label, extra docker args, command
  local g=$1 tag=$2 so=$3 extra=$4; shift 4
  docker run --rm --name "w2c-fitq-g$g-$tag" --gpus "\"device=$g\"" --ipc=host --stop-timeout=20 $extra \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e VLLM_DSV41_FITQ_EXT=/out/_fitq_C_$so.so \
    -v $W/fitq-c-dsv41:/src:ro -v $W/vllm-dsv41-fitq:/fork:ro -v $W/build:/out:ro -v $W/cache:/cache \
    -v $M:/m:ro -v "$O:/res" --entrypoint timeout vllm-dsv41-fitq:0.35.0-sm80 -k 15 "${LIMIT:-600}" \
    bash -c "cd /src && $*" 2>&1 | grep -v -i -E 'warn|deprecat' > "$O/g$g-$tag.log"
  say "g$g $tag: $(tail -1 "$O/g$g-$tag.log" | cut -c1-160)"
}
bench() {
  local g=$1
  run $g waves-best best "" "python3 tests/bench_waves.py --model /m --fork /fork --label best-g$g --ctas 2 --sections nt,big,knobs --json /res/waves-best-g$g.json --save /res/waves-best-g$g.pt"
  run $g waves-cand w2c "" "python3 tests/bench_waves.py --model /m --fork /fork --label cand-g$g --ctas 2,3 --sections nt,big --json /res/waves-cand-g$g.json --save /res/waves-cand-g$g.pt"
  run $g parity w2c "" "python3 tests/bench_waves.py --compare /res/waves-best-g$g.pt /res/waves-cand-g$g.pt"
}
bench 0 & bench 1 & wait
say "benches done"
# Full conformance of the candidate: 3 CTAs per SM on one GPU, its default (2) on the other; then the
# cached-oracle gate (real layers 2 and 36, both ranks) with 3 CTAs per SM.
run 0 conf-ctas3 w2c "-e FITQ_DECODE_CTAS=3" "python3 tests/test_fitq_conformance.py --fork /fork" &
run 1 conf-ctas2 w2c "" "python3 tests/test_fitq_conformance.py --fork /fork" &
wait
run 0 hill-ctas3 w2c "-e FITQ_DECODE_CTAS=3" "python3 tests/bench_hillclimb.py --model /m --fork /fork --cache /cache/golden.npz --json /res/score-w2c-ctas3.json" &
run 1 hill-best best "" "python3 tests/bench_hillclimb.py --model /m --fork /fork --cache /cache/golden.npz --json /res/score-best.json" &
wait
rm -f "$O"/*.pt
for c in $(docker ps --filter name=w2c-fitq- --format '{{.Names}}'); do say "stopping leftover $c"; docker stop "$c" > /dev/null; done
say "apps left on the GPUs: '$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')'"
say "FITQ-DIAG-DONE (unit left stopped)"
