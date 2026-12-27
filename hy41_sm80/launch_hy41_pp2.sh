#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
#
# Launch Hy4.1-Flash FITQ 2.0 on 2x NVIDIA A100 80GB PCIe (sm_80) with PP=2 (25,17).
#   - Stage 0 (GPU 0): layers 0..24  (7 DSA + 18 SWA-512; Engram layers 1, 11, 21; 4.5 GiB LRU)
#   - Stage 1 (GPU 1): layers 25..41 (5 DSA + 12 SWA-512; Engram layer 31; 1.5 GiB LRU;
#                                     all 5 DFly 2.1 target cache layers 25, 29, 33, 37, 41)
#   - Zero full-table GPU allocation: 118.02 GiB Engram tables stream via os.pread + 6 GiB RAM LRU.
#
# Modes:
#   --smoke   Eager mode (--enforce-eager), NO DFly drafter, shorter context for fast bringup.
#   --prod    Production CUDA graphs + DFly 2.1 (num_speculative_tokens=4) + hy_v4 parsers.
#   --dry-run Print the exact docker command without probing GPUs or starting a container.
#   -h|--help Show usage.
set -euo pipefail

MODE="prod"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: launch_hy41_pp2.sh [--smoke | --prod] [--dry-run] [-h|--help]

Modes:
  --smoke     Eager mode (--enforce-eager), no drafter, MAX_MODEL_LEN=16384 (default)
  --prod      CUDA graphs + DFly 2.1 (num_speculative_tokens=4) + hy_v4 parsers (default)
  --dry-run   Print resolved docker run command and exit 0 (skips GPU/file checks)

Environment overrides:
  MODEL_DIR               Checkpoint path (default: /data2/models/Hy4.1-flash-FITQ2-4bpw)
  IMAGE                   Docker image (default: vllm-hy41-fitq2:0.36.0-sm80)
  CONTAINER_NAME          Container name (default: hy41-sm80-pp2)
  PORT                    Host/container bind port on 127.0.0.1 (default: 18142)
  SERVED_MODEL_NAME       OpenAI model name (default: hy4.1-flash)
  HY41_ENGRAM_CACHE_MIB   Total bounded Engram LRU RAM budget MiB (default: 6144)
  HY41_ENGRAM_PREFETCH_WORKERS  Async pread worker threads per rank (default: 3)
  CUDAGRAPH_MODE          --compilation-config cudagraph_mode in --prod (default: FULL_AND_PIECEWISE; set PIECEWISE to rollback)
  GPU_MEM_UTIL            --gpu-memory-utilization (default: 0.92)
  MAX_MODEL_LEN           --max-model-len (default: 16384 in --smoke, 262144 in --prod)
  MAX_BATCHED             --max-num-batched-tokens (default: 2048)
  MAX_NUM_SEQS            --max-num-seqs (default: 4 in --smoke, 8 in --prod)
  DFLY_SPEC_TOKENS        DFly 2.1 num_speculative_tokens in --prod (default: 4)
  CACHE_DIR               Persistent Triton/TileLang JIT cache root (default: /tmp/hy41-jit-cache)
  EXTRA_ENV               Space-separated NAME=VALUE pairs passed to container
  EXTRA_VLLM_ARGS         Extra flags appended to `vllm serve`
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --smoke) MODE="smoke"; shift ;;
    --prod) MODE="prod"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

MODEL_DIR="${MODEL_DIR:-/data2/models/Hy4.1-flash-FITQ2-4bpw}"
IMAGE="${IMAGE:-vllm-hy41-fitq2:0.36.0-sm80}"
CONTAINER_NAME="${CONTAINER_NAME:-hy41-sm80-pp2}"
PORT="${PORT:-18142}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-hy4.1-flash}"
PP_PARTITION="${VLLM_PP_LAYER_PARTITION:-25,17}"
HY41_ENGRAM_CACHE_MIB="${HY41_ENGRAM_CACHE_MIB:-6144}"
HY41_ENGRAM_PREFETCH_WORKERS="${HY41_ENGRAM_PREFETCH_WORKERS:-3}"
HY41_ENGRAM_PRELOAD="${HY41_ENGRAM_PRELOAD:-1}"
HY41_PP_DECODE_SPLIT="${HY41_PP_DECODE_SPLIT:-0}"
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_AND_PIECEWISE}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
DFLY_SPEC_TOKENS="${DFLY_SPEC_TOKENS:-7}"
CACHE_DIR="${CACHE_DIR:-/tmp/hy41-jit-cache}"
EXTRA_ENV="${EXTRA_ENV:-}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

if [ "$MODE" = "smoke" ]; then
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
else
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
fi

# ubuntuserver.local 2x A100 80GB PCIe UUIDs & PCI bus IDs (overrideable)
GPU0="${GPU0:-GPU-1f51f7f3-263d-d8b8-a015-5a5bfa7c6bd0}"
GPU1="${GPU1:-GPU-f4dcf365-3914-4c24-2550-22d0a737d102}"
GPU0_PCI="${GPU0_PCI:-0000:01:00.0}"
GPU1_PCI="${GPU1_PCI:-0000:49:00.0}"

minor_for() {
  awk '/Device Minor/ {print $3}' "/proc/driver/nvidia/gpus/$1/information" 2>/dev/null || true
}

M0="0"
M1="1"
if [ "$DRY_RUN" = 0 ]; then
  EXISTING=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)
  if [ -n "$EXISTING" ]; then
    echo "REFUSED: GPU compute apps already active: $EXISTING" >&2
    exit 2
  fi
  [ -f "$MODEL_DIR/config.json" ] || { echo "REFUSED: missing $MODEL_DIR/config.json" >&2; exit 2; }
  [ -f "$MODEL_DIR/fitq_manifest.json" ] || { echo "REFUSED: missing $MODEL_DIR/fitq_manifest.json" >&2; exit 2; }

  M0=$(minor_for "$GPU0_PCI")
  M1=$(minor_for "$GPU1_PCI")
  [ -n "$M0" ] && [ -n "$M1" ] || { echo "REFUSED: could not resolve GPU device minors for $GPU0_PCI / $GPU1_PCI" >&2; exit 2; }

  mkdir -p "$CACHE_DIR/triton" "$CACHE_DIR/tilelang"
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
fi

DOCKER_CMD=(
  docker run --rm --pull=never --name "$CONTAINER_NAME" --restart no
  --entrypoint ""
  --stop-timeout=60
  -p "127.0.0.1:$PORT:$PORT"
  --ipc private --shm-size=32g
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
  --gpus "\"device=$GPU0,$GPU1\""
  --device "/dev/nvidia$M0" --device "/dev/nvidia$M1"
  --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools
  -v "$MODEL_DIR:$MODEL_DIR:ro"
  -v "$CACHE_DIR:/jit-cache"
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  -e "VLLM_PP_LAYER_PARTITION=$PP_PARTITION"
  -e "HY41_ENGRAM_CACHE_MIB=$HY41_ENGRAM_CACHE_MIB"
  -e "HY41_ENGRAM_PREFETCH_WORKERS=$HY41_ENGRAM_PREFETCH_WORKERS"
  -e "HY41_ENGRAM_PRELOAD=$HY41_ENGRAM_PRELOAD"
  -e "HY41_PP_DECODE_SPLIT=$HY41_PP_DECODE_SPLIT"
  -e "HY41_ENGRAM_MAX_STAGED_TOKENS=$MAX_BATCHED"
  -e TRITON_CACHE_DIR=/jit-cache/triton
  -e TILELANG_CACHE_DIR=/jit-cache/tilelang
)

if [ -n "$EXTRA_ENV" ]; then
  for kv in $EXTRA_ENV; do
    DOCKER_CMD+=(-e "$kv")
  done
fi

DOCKER_CMD+=(
  "$IMAGE"
  vllm serve "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --quantization fitq
  --tensor-parallel-size 1
  --pipeline-parallel-size 2
  --kv-cache-dtype bfloat16
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-batched-tokens "$MAX_BATCHED"
  --max-num-seqs "$MAX_NUM_SEQS"
  --release-weight-page-cache
)

if [ "$MODE" = "smoke" ]; then
  DOCKER_CMD+=(--enforce-eager)
else
  SPEC_CONFIG="{\"method\": \"dfly\", \"num_speculative_tokens\": $DFLY_SPEC_TOKENS}"
  DOCKER_CMD+=(
    -cc.cudagraph_mode="$CUDAGRAPH_MODE"
    --speculative-config "$SPEC_CONFIG"
    --enable-auto-tool-choice
    --reasoning-parser hy_v4
    --tool-call-parser hy_v4
  )
fi

if [ -n "$EXTRA_VLLM_ARGS" ]; then
  # shellcheck disable=SC2206
  EXTRA_WORDS=($EXTRA_VLLM_ARGS)
  DOCKER_CMD+=("${EXTRA_WORDS[@]}")
fi

if [ "$DRY_RUN" = 1 ]; then
  printf '%q ' "${DOCKER_CMD[@]}"
  printf '\n'
  exit 0
fi

echo "hy41-sm80-pp2: mode=$MODE image=$IMAGE model=$MODEL_DIR pp_partition=$PP_PARTITION engram_cache_mib=$HY41_ENGRAM_CACHE_MIB max_model_len=$MAX_MODEL_LEN" >&2
exec "${DOCKER_CMD[@]}"
