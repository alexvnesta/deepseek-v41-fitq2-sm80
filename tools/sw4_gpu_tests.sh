#!/usr/bin/env bash
# GPU checks of the -sw4 kernels in throwaway containers. Runs on the serving host and only
# while deepseek-hosted is stopped (the GPUs have about 500 MiB free while it serves).
#
#   sw4_gpu_tests.sh [wo_a,gemv,vision,s4]      (default: all four)
#
# Sources come from work/sw4/src (rsynced from the repo); the image is the built -sw4 tag.
# Reports land in results/sw4-gpu-*.{log,json}. Never stops or starts the unit itself.
set -uo pipefail
WHAT="${1:-wo_a,gemv,vision,s4}"
IMG="${IMG:-vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4}"
QUAL=/home/alex/dsv41-a100-qual-20261125
W=$QUAL/work/sweep-20261219; S=$W/work/sw4; R=$W/results
M=$QUAL/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3
has() { case ",$WHAT," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

state=$(systemctl --user is-active deepseek-hosted.service)
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')
if [ "$state" = active ] || [ "$state" = activating ] || [ -n "$apps" ]; then
  echo "REFUSED: deepseek-hosted is $state or the GPUs are in use ($apps)"; exit 2
fi
mkdir -p "$S/out"

run() {  # name, gpus, timeout seconds, command
  local name=$1 gpus=$2 limit=$3; shift 3
  echo "$(date -u +%H:%M:%S) [gpu-$name] start (GPUs $gpus)"
  # The time limit runs inside the container, so a timeout ends the container with it.
  docker run --rm --name "sw4-gpu-$name" --gpus "\"device=$gpus\"" \
    --ipc private --shm-size=8g --ulimit memlock=-1:-1 --stop-timeout=20 \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e VLLM_MARLIN_USE_ATOMIC_ADD=1 -e VLLM_DSV41_ALLOW_PCIE_P2P=1 \
    -e NCCL_P2P_LEVEL=SYS \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
    -v "$S/src:/src:ro" -v "$M:/m:ro" -v "$S/out:/out" \
    --entrypoint timeout "$IMG" -k 15 "$limit" bash -c "$*" > "$R/sw4-gpu-$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%H:%M:%S) [gpu-$name] rc=$rc: $(grep -v -i -E 'warn|deprecat' "$R/sw4-gpu-$name.log" | tail -1 | cut -c1-200)"
  return $rc
}

pids=()
if has wo_a; then
  run wo-a 0 900 'cp -r /src/serve /tmp/serve && cd /tmp/serve && python3 test_wo_a_fp8_gpu.py --model-dir /m --out /out/sw4-gpu-wo-a.json' & pids+=($!)
fi
if has gemv; then
  run gemv 1 900 'cp -r /src/tools /tmp/tools && cd /tmp/tools && python3 sm80_gemv_bench.py --out /out/sw4-gpu-gemv.json' & pids+=($!)
fi
for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
if has vision; then
  run vision 0 600 'cp -r /src/serve /tmp/serve && cd /tmp/serve && python3 test_vision_offload_gpu.py'
fi
if has s4; then
  run s4 0,1 1200 "${S4_CMD:-cp -r /src/serve /tmp/serve && cd /tmp/serve && python3 test_ampere_one_shot_tp2_gpu.py --timeout-scale 3}"
fi
cp "$S"/out/sw4-gpu-*.json "$R/" 2>/dev/null || true
for c in $(docker ps --filter name=sw4-gpu- --format '{{.Names}}'); do
  echo "stopping leftover container $c"; docker stop "$c" > /dev/null
done
echo "apps left on the GPUs: '$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')'"
echo "$(date -u +%H:%M:%S) GPU-TESTS-DONE"
