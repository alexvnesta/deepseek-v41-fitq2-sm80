#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
# Launch DeepSeek-V4.1-Flash-1214 FITQ 2.0 on dual A100 80GB PCIe via vLLM 0.35.0.
# Matches production run_deepseek_hosted_fitq.sh flags + Phase 1 FITQ 2.0 VRAM reclaim.
set -euo pipefail

MODEL_DIR="${1:-${MODEL_DIR:-}}"
if [ -z "$MODEL_DIR" ] || [ ! -f "$MODEL_DIR/fitq_manifest.json" ]; then
  echo "Usage: $0 <FITQ2_MODEL_DIR>" >&2
  echo "REFUSED: missing fitq_manifest.json in '$MODEL_DIR'" >&2
  exit 2
fi
MODEL_DIR="$(readlink -f "$MODEL_DIR")"
MODEL_NAME_DIR="$(basename "$MODEL_DIR")"

IMAGE="${IMAGE:-vllm-dsv41-fitq2:0.35.0-sm80-dev}"
FITQ2_SO="${FITQ2_SO:-}"
CACHE_DIR="${CACHE_DIR:-${QUAL_ROOT:+${QUAL_ROOT}/cache-fitq2}}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/dsv41-fitq2}"
KV_L3_DIR="${KV_L3_DIR:-${QUAL_ROOT:+${QUAL_ROOT}/kv-l3-prod}}"
KV_L3_DIR="${KV_L3_DIR:-$CACHE_DIR/kv-l3}"
KV_L3_MIN_FREE_GIB="${KV_L3_MIN_FREE_GIB:-40}"
NAME="${NAME:-deepseek-fitq2-serve}"
PORT="${PORT:-18141}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"

MAX_BATCHED="${MAX_BATCHED:-2048}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-2048}"
PREFILL_SCHEDULE_INTERVAL="${PREFILL_SCHEDULE_INTERVAL:-2}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-409600}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
DSPARK_K="${DSPARK_K:-5}"
DSPARK_DRAFT_SAMPLE_METHOD="${DSPARK_DRAFT_SAMPLE_METHOD:-probabilistic}"
DSPARK_REJECTION_SAMPLE_METHOD="${DSPARK_REJECTION_SAMPLE_METHOD:-block}"
DSPARK_SPEC_JSON="${DSPARK_SPEC_JSON:-}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-1}"
VLLM_MOE_SKIP_PADDING="${VLLM_MOE_SKIP_PADDING:-1}"
KV_RESERVE_SCALE="${KV_RESERVE_SCALE:-0.75}"
GPU_UTIL="${GPU_UTIL:-0.985}"
JIT_CACHE="${JIT_CACHE:-1}"
DETACH="${DETACH:-0}"

# Phase 1 FITQ 2.0 VRAM reclaim defaults (all opt-out via 0 for A/B)
VLLM_FITQ2_LINEAR_MODE="${VLLM_FITQ2_LINEAR_MODE:-a8}"
VLLM_FITQ2_WO_A_A8="${VLLM_FITQ2_WO_A_A8:-1}"
VLLM_FITQ2_LM_HEAD_A8="${VLLM_FITQ2_LM_HEAD_A8:-1}"
VLLM_FITQ2_EMBED_INT8="${VLLM_FITQ2_EMBED_INT8:-1}"
VLLM_FITQ2_PACK_THREADS="${VLLM_FITQ2_PACK_THREADS:-8}"
VLLM_FITQ2_VERIFY_HASHES="${VLLM_FITQ2_VERIFY_HASHES:-open}"

# Track 3: SM80 FITQ 2.0 kernels (default ON, opt-out via 0)
VLLM_FITQ2_WO_A_BATCHED="${VLLM_FITQ2_WO_A_BATCHED:-1}"
VLLM_FITQ2_SHARED_MLP_FUSED="${VLLM_FITQ2_SHARED_MLP_FUSED:-1}"
VLLM_FITQ2_SHARED_MLP_MAX_M="${VLLM_FITQ2_SHARED_MLP_MAX_M:-32}"
VLLM_FITQ2_LINEAR_PREFILL_FAST="${VLLM_FITQ2_LINEAR_PREFILL_FAST:-1}"
VLLM_FITQ2_MOE_PREFILL_TR64="${VLLM_FITQ2_MOE_PREFILL_TR64:-1}"
FITQ2_HEAVY_FIRST="${FITQ2_HEAVY_FIRST:-1}"

# Track 1: Native C++ ABI 3 Engram FastIO + 2-bit LFU-Clock cache + one-shot TP=2 AR
VLLM_DSV41_ENGRAM_FASTIO="${VLLM_DSV41_ENGRAM_FASTIO:-1}"
VLLM_DSV41_ENGRAM_FASTIO_MODE="${VLLM_DSV41_ENGRAM_FASTIO_MODE:-direct}"
VLLM_DSV41_ENGRAM_FASTIO_THREADS="${VLLM_DSV41_ENGRAM_FASTIO_THREADS:-32}"
VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM="${VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM:-1}"
VLLM_DSV41_ENGRAM_FASTIO_READAHEAD="${VLLM_DSV41_ENGRAM_FASTIO_READAHEAD:-1}"
VLLM_DSV41_ENGRAM_FASTIO_DECODE="${VLLM_DSV41_ENGRAM_FASTIO_DECODE:-1}"
# Engram RAM cache budget in GiB:
#   - "auto" (default): safely auto-sizes asymmetric "TP0,TP1" to host RAM from /proc/meminfo
#     (reserving HOST_RAM_RESERVE_GIB + CPU_KV_BYTES for OS, vLLM, and optional host workloads;
#      e.g. 64GB -> 5,23 | 96GB -> 12,48 | 128GB -> 18,73 | 256GB+ -> 93,93).
#   - Explicit symmetric integer (e.g. "32" = 32 GiB/rank = 64 GiB total)
#   - Explicit asymmetric "TP0,TP1" (e.g. "18,74" = 18 GiB bigrams + 74 GiB trigrams)
#   - "0" for pure O_DIRECT NVMe mode (minimal RAM hosts)
VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB="${VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB:-auto}"
HOST_RAM_RESERVE_GIB="${HOST_RAM_RESERVE_GIB:-}"
VLLM_DSV41_ENGRAM_FASTIO_WARM_DIR="${VLLM_DSV41_ENGRAM_FASTIO_WARM_DIR:-/root/.cache/engram-warm}"
VLLM_DSV41_ENGRAM_FASTIO_VERIFY="${VLLM_DSV41_ENGRAM_FASTIO_VERIFY:-0}"
VLLM_DSV41_ENGRAM_FASTIO_LOG_EVERY="${VLLM_DSV41_ENGRAM_FASTIO_LOG_EVERY:-20000}"
VLLM_DSV41_AMPERE_ONE_SHOT_TP2="${VLLM_DSV41_AMPERE_ONE_SHOT_TP2:-1}"

# Track 2: Adaptive DSpark k + causal confidence masking + TP=2 DRAFT_1AG INT8 shortlist
VLLM_DSPARK_CAUSAL_PREFIX="${VLLM_DSPARK_CAUSAL_PREFIX:-}"
VLLM_DSV41_DSPARK_ADAPTIVE_K="${VLLM_DSV41_DSPARK_ADAPTIVE_K:-0}"
VLLM_DSV41_DSPARK_CONFIDENCE_MASK="${VLLM_DSV41_DSPARK_CONFIDENCE_MASK:-0}"
VLLM_DSV41_DSPARK_INT8_SHORTLIST="${VLLM_DSV41_DSPARK_INT8_SHORTLIST:-0}"
VLLM_DSV41_DSPARK_SHORTLIST_K="${VLLM_DSV41_DSPARK_SHORTLIST_K:-128}"
VLLM_DSV41_DSPARK_SHORTLIST_W2_MODE="${VLLM_DSV41_DSPARK_SHORTLIST_W2_MODE:-sharded}"

# Track 4: Engram WKV compaction/replicated prefill/early gather + Hybrid PLD
VLLM_DSV41_ENGRAM_WKV_COMPACT="${VLLM_DSV41_ENGRAM_WKV_COMPACT:-1}"
VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL="${VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL:-1}"
VLLM_DSV41_ENGRAM_EARLY_GATHER="${VLLM_DSV41_ENGRAM_EARLY_GATHER:-0}"
VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE="${VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE:-0}"
VLLM_DSV41_PLD_ENABLED="${VLLM_DSV41_PLD_ENABLED:-0}"

# Optional runtime weightless abliteration (rank-1 orthogonal residual projection, GGUF v2/v3)
VLLM_DSV41_ABLATION_GGUF="${VLLM_DSV41_ABLATION_GGUF:-}"
VLLM_DSV41_ABLATION_SHA256="${VLLM_DSV41_ABLATION_SHA256:-}"
VLLM_DSV41_ABLATION_SCALE="${VLLM_DSV41_ABLATION_SCALE:-1.0}"
VLLM_DSV41_ABLATION_TENSOR="${VLLM_DSV41_ABLATION_TENSOR:-direction.1}"

EXTRA_ENV="${EXTRA_ENV:-}"

# GPU selection: default GPU_DEVICES="0,1" (portable on any dual-80GB SM80 host).
# Optionally set GPU0/GPU1 (UUIDs) + GPU0_PCI/GPU1_PCI to pin exact PCI devices.
GPU_DEVICES="${GPU_DEVICES:-0,1}"
GPU0="${GPU0:-}"
GPU1="${GPU1:-}"
GPU0_PCI="${GPU0_PCI:-}"
GPU1_PCI="${GPU1_PCI:-}"

FITQ2_EXT_ARGS=()
if [ -n "$FITQ2_SO" ]; then
  [ -f "$FITQ2_SO" ] || { echo "REFUSED: missing FITQ2_SO=$FITQ2_SO" >&2; exit 2; }
  FITQ2_EXT_ARGS=(-v "$FITQ2_SO:/fitq/_fitq2_C.so:ro" -e VLLM_FITQ2_EXT=/fitq/_fitq2_C.so)
else
  FITQ2_EXT_ARGS=(-e VLLM_FITQ2_EXT=/opt/fitq2/_fitq2_C.so)
fi

if [ "${ALLOW_EXISTING_GPU_APPS:-0}" != "1" ]; then
  EXISTING=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | tr -d '[:space:]')
  if [ -n "$EXISTING" ]; then
    echo "REFUSED: GPU compute apps already active: $EXISTING (set ALLOW_EXISTING_GPU_APPS=1 to override)" >&2
    exit 2
  fi
fi

GPU_DOCKER_ARGS=()
if [ -n "$GPU0" ] && [ -n "$GPU1" ]; then
  GPU_DOCKER_ARGS=(--gpus "\"device=$GPU0,$GPU1\"")
  if [ -n "$GPU0_PCI" ] && [ -n "$GPU1_PCI" ]; then
    minor_for() { awk '/Device Minor/ {print $3}' "/proc/driver/nvidia/gpus/$1/information" 2>/dev/null; }
    M0=$(minor_for "$GPU0_PCI"); M1=$(minor_for "$GPU1_PCI")
    [ -n "$M0" ] && [ -n "$M1" ] || { echo "REFUSED: could not resolve GPU device minors for $GPU0_PCI/$GPU1_PCI" >&2; exit 2; }
    GPU_DOCKER_ARGS+=(--device "/dev/nvidia$M0" --device "/dev/nvidia$M1" --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools)
  fi
else
  GPU_DOCKER_ARGS=(--gpus "\"device=$GPU_DEVICES\"")
fi

CPU_KV_BYTES="${CPU_KV_BYTES:-2147483648}"

# Resolve VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=auto safely from host /proc/meminfo
if [ "$VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB" = "auto" ]; then
  MEM_KB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)
  TOTAL_GIB=$(( MEM_KB / 1048576 ))
  CPU_KV_GIB=$(( (CPU_KV_BYTES + 1073741823) / 1073741824 ))
  if [ -n "$HOST_RAM_RESERVE_GIB" ]; then
    RESERVE_GIB=$(( HOST_RAM_RESERVE_GIB + CPU_KV_GIB ))
  else
    PCT_RES=$(( TOTAL_GIB * 22 / 100 ))
    BASE_RES=$(( PCT_RES > 32 ? PCT_RES : 32 ))
    RESERVE_GIB=$(( BASE_RES + CPU_KV_GIB ))
  fi
  BUDGET_GIB=$(( TOTAL_GIB - RESERVE_GIB ))
  if [ "$BUDGET_GIB" -ge 186 ]; then
    VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB="93,93"
  elif [ "$BUDGET_GIB" -ge 24 ]; then
    TP0_GIB=$(( BUDGET_GIB * 20 / 100 ))
    [ "$TP0_GIB" -lt 4 ] && TP0_GIB=4
    [ "$TP0_GIB" -gt 18 ] && TP0_GIB=18
    TP1_GIB=$(( BUDGET_GIB - TP0_GIB ))
    [ "$TP1_GIB" -gt 93 ] && TP1_GIB=93
    VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB="${TP0_GIB},${TP1_GIB}"
  elif [ "$BUDGET_GIB" -ge 4 ]; then
    TP0_GIB=$(( BUDGET_GIB / 4 ))
    [ "$TP0_GIB" -lt 1 ] && TP0_GIB=1
    TP1_GIB=$(( BUDGET_GIB - TP0_GIB ))
    VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB="${TP0_GIB},${TP1_GIB}"
  else
    VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB="0"
  fi
  echo "dsv41-fitq2-serve: auto-sized Engram RAM cache=${VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB} GiB (host=${TOTAL_GIB} GiB, reserve=${RESERVE_GIB} GiB incl. cpu_kv=${CPU_KV_GIB} GiB)" >&2
fi

mkdir -p "$CACHE_DIR" "$KV_L3_DIR"
AVAIL=$(df -BG --output=avail "$KV_L3_DIR" | tail -1 | tr -dc '0-9')
if [ "$AVAIL" -lt "$KV_L3_MIN_FREE_GIB" ]; then
  echo "REFUSED: only ${AVAIL} GiB free for L3 KV ($KV_L3_DIR; need ${KV_L3_MIN_FREE_GIB} GiB or set KV_L3_MIN_FREE_GIB)" >&2
  exit 2
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

JIT_ARGS=()
if [ "$JIT_CACHE" = "1" ]; then
  JIT_CACHE_KEY="${JIT_CACHE_KEY:-$(docker image inspect -f '{{.Id}}' "$IMAGE" | sed 's/^sha256://' | cut -c1-12)}"
  mkdir -p "$CACHE_DIR/jit/$JIT_CACHE_KEY"
  JIT_ARGS=(-v "$CACHE_DIR/jit/$JIT_CACHE_KEY:/jit-cache"
            -e TRITON_CACHE_DIR=/jit-cache/triton -e TILELANG_CACHE_DIR=/jit-cache/tilelang)
fi

# Mount MODEL_DIR plus any unique real directories referenced by symlinks inside MODEL_DIR
EXTRA_MOUNTS=(-v "$MODEL_DIR:$MODEL_DIR:ro")
while IFS= read -r target_dir; do
  [ -z "$target_dir" ] && continue
  [ "$target_dir" = "$MODEL_DIR" ] && continue
  case " ${EXTRA_MOUNTS[*]} " in
    *" -v $target_dir:$target_dir:ro "*) ;;
    *) EXTRA_MOUNTS+=(-v "$target_dir:$target_dir:ro") ;;
  esac
done < <(find "$MODEL_DIR" -maxdepth 1 -type l -exec readlink -f {} \; 2>/dev/null | xargs -r -n1 dirname | sort -u)
DEFAULT_GEN_CONFIG='{"temperature":1.0,"top_p":1.0}'
GEN_CONFIG="${GEN_CONFIG:-$DEFAULT_GEN_CONFIG}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
REASONING_CONFIG='{"reasoning_start_str": "<think>", "reasoning_end_str": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"}'
KV_CONFIG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":$CPU_KV_BYTES,\"eviction_policy\":\"lru\",\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"/kv-l3\",\"n_read_threads\":16,\"n_write_threads\":8}]}}"

EXTRA_ENV_ARGS=()
for kv in $EXTRA_ENV; do EXTRA_ENV_ARGS+=(-e "$kv"); done

EXTRA_ARGS_ARR=()
if [ -n "$EXTRA_VLLM_ARGS" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS_ARR=($EXTRA_VLLM_ARGS)
fi

SPEC_ARGS=()
if [ -n "$DSPARK_SPEC_JSON" ]; then
  SPEC_ARGS=(--speculative-config "$DSPARK_SPEC_JSON")
elif [ "$DSPARK_K" -gt 0 ]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":$DSPARK_K,\"draft_sample_method\":\"$DSPARK_DRAFT_SAMPLE_METHOD\",\"rejection_sample_method\":\"$DSPARK_REJECTION_SAMPLE_METHOD\"}")
fi

ASYNC_ARGS=()
if [ "$ASYNC_SCHEDULING" = "1" ]; then
  ASYNC_ARGS=(--async-scheduling)
fi

CAUSAL_PREFIX_ARGS=()
if [ -n "$VLLM_DSPARK_CAUSAL_PREFIX" ]; then
  CAUSAL_PREFIX_ARGS=(-e "VLLM_DSPARK_CAUSAL_PREFIX=$VLLM_DSPARK_CAUSAL_PREFIX")
fi

ABLATION_ARGS=()
if [ -n "$VLLM_DSV41_ABLATION_GGUF" ]; then
  ABLATION_HOST_PATH="$(readlink -f "$VLLM_DSV41_ABLATION_GGUF")"
  [ -f "$ABLATION_HOST_PATH" ] || { echo "REFUSED: missing VLLM_DSV41_ABLATION_GGUF=$VLLM_DSV41_ABLATION_GGUF" >&2; exit 2; }
  ABLATION_CTR_PATH="/ablation/$(basename "$ABLATION_HOST_PATH")"
  ABLATION_ARGS=(
    -v "$ABLATION_HOST_PATH:$ABLATION_CTR_PATH:ro"
    -e "VLLM_DSV41_ABLATION_GGUF=$ABLATION_CTR_PATH"
    -e "VLLM_DSV41_ABLATION_SCALE=$VLLM_DSV41_ABLATION_SCALE"
    -e "VLLM_DSV41_ABLATION_TENSOR=$VLLM_DSV41_ABLATION_TENSOR"
  )
  if [ -n "$VLLM_DSV41_ABLATION_SHA256" ]; then
    ABLATION_ARGS+=(-e "VLLM_DSV41_ABLATION_SHA256=$VLLM_DSV41_ABLATION_SHA256")
  fi
fi

RUN_MODE=()
if [ "$DETACH" = "1" ]; then
  RUN_MODE=(-d)
fi

echo "dsv41-fitq2-serve: model=$MODEL_DIR image=$IMAGE port=$PORT dspark_k=$DSPARK_K max_model_len=$MAX_MODEL_LEN linear=$VLLM_FITQ2_LINEAR_MODE wo_a=$VLLM_FITQ2_WO_A_A8 lm_head=$VLLM_FITQ2_LM_HEAD_A8 embed_int8=$VLLM_FITQ2_EMBED_INT8 fastio=$VLLM_DSV41_ENGRAM_FASTIO(mode=$VLLM_DSV41_ENGRAM_FASTIO_MODE,cache_gib=$VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB) one_shot_tp2=$VLLM_DSV41_AMPERE_ONE_SHOT_TP2" >&2

exec docker run ${RUN_MODE[@]+"${RUN_MODE[@]}"} --rm --pull=never --name "$NAME" --restart no \
  --stop-timeout=60 \
  -p "127.0.0.1:$PORT:$PORT" \
  --ipc private --shm-size=32g \
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  --log-driver json-file --log-opt max-size=100m --log-opt max-file=3 \
  "${GPU_DOCKER_ARGS[@]}" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  "${FITQ2_EXT_ARGS[@]}" \
  -e VLLM_FITQ2_LINEAR_MODE="$VLLM_FITQ2_LINEAR_MODE" \
  -e VLLM_FITQ2_WO_A_A8="$VLLM_FITQ2_WO_A_A8" \
  -e VLLM_FITQ2_LM_HEAD_A8="$VLLM_FITQ2_LM_HEAD_A8" \
  -e VLLM_FITQ2_EMBED_INT8="$VLLM_FITQ2_EMBED_INT8" \
  -e VLLM_FITQ2_PACK_THREADS="$VLLM_FITQ2_PACK_THREADS" \
  -e VLLM_FITQ2_VERIFY_HASHES="$VLLM_FITQ2_VERIFY_HASHES" \
  -e VLLM_FITQ2_WO_A_BATCHED="$VLLM_FITQ2_WO_A_BATCHED" \
  -e VLLM_FITQ2_SHARED_MLP_FUSED="$VLLM_FITQ2_SHARED_MLP_FUSED" \
  -e VLLM_FITQ2_SHARED_MLP_MAX_M="$VLLM_FITQ2_SHARED_MLP_MAX_M" \
  -e VLLM_FITQ2_LINEAR_PREFILL_FAST="$VLLM_FITQ2_LINEAR_PREFILL_FAST" \
  -e VLLM_FITQ2_MOE_PREFILL_TR64="$VLLM_FITQ2_MOE_PREFILL_TR64" \
  -e FITQ2_HEAVY_FIRST="$FITQ2_HEAVY_FIRST" \
  -e VLLM_DSV41_SM80_MXFP8_MODE=marlin \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  -e VLLM_DSV41_ALLOW_PCIE_P2P=1 \
  -e VLLM_DSV41_ENGRAM_IO_THREADS=0 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e VLLM_SKIP_P2P_CHECK=0 \
  -e NCCL_P2P_LEVEL=SYS \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_DSV41_OFFLOAD_VISION_EMBED=1 \
  -e VLLM_EXTENSIBLE_KV_CACHE_TORCH_RESERVE_SCALE="$KV_RESERVE_SCALE" \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 \
  -e VLLM_DSV41_INDEXER_WORKSPACE_ROWS_MULT=2 \
  -e VLLM_DSV41_SHARE_GLOBAL_TOPK=1 \
  -e VLLM_DSV41_VISION_OFFLOAD_PREFETCH=1 \
  -e VLLM_DSV41_MM_PREPROCESS_POOL=1 \
  -e VLLM_DSV41_ENGRAM_FASTIO="$VLLM_DSV41_ENGRAM_FASTIO" \
  -e VLLM_DSV41_ENGRAM_FASTIO_MODE="$VLLM_DSV41_ENGRAM_FASTIO_MODE" \
  -e VLLM_DSV41_ENGRAM_FASTIO_THREADS="$VLLM_DSV41_ENGRAM_FASTIO_THREADS" \
  -e VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM="$VLLM_DSV41_ENGRAM_FASTIO_SCALE_RAM" \
  -e VLLM_DSV41_ENGRAM_FASTIO_READAHEAD="$VLLM_DSV41_ENGRAM_FASTIO_READAHEAD" \
  -e VLLM_DSV41_ENGRAM_FASTIO_DECODE="$VLLM_DSV41_ENGRAM_FASTIO_DECODE" \
  -e VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB="$VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB" \
  -e VLLM_DSV41_ENGRAM_FASTIO_WARM_DIR="$VLLM_DSV41_ENGRAM_FASTIO_WARM_DIR" \
  -e VLLM_DSV41_ENGRAM_FASTIO_VERIFY="$VLLM_DSV41_ENGRAM_FASTIO_VERIFY" \
  -e VLLM_DSV41_ENGRAM_FASTIO_LOG_EVERY="$VLLM_DSV41_ENGRAM_FASTIO_LOG_EVERY" \
  -e VLLM_DSV41_AMPERE_ONE_SHOT_TP2="$VLLM_DSV41_AMPERE_ONE_SHOT_TP2" \
  -e VLLM_DSV41_DSPARK_ADAPTIVE_K="$VLLM_DSV41_DSPARK_ADAPTIVE_K" \
  -e VLLM_DSV41_DSPARK_CONFIDENCE_MASK="$VLLM_DSV41_DSPARK_CONFIDENCE_MASK" \
  -e VLLM_DSV41_DSPARK_INT8_SHORTLIST="$VLLM_DSV41_DSPARK_INT8_SHORTLIST" \
  -e VLLM_DSV41_DSPARK_SHORTLIST_K="$VLLM_DSV41_DSPARK_SHORTLIST_K" \
  -e VLLM_DSV41_DSPARK_SHORTLIST_W2_MODE="$VLLM_DSV41_DSPARK_SHORTLIST_W2_MODE" \
  -e VLLM_DSV41_ENGRAM_WKV_COMPACT="$VLLM_DSV41_ENGRAM_WKV_COMPACT" \
  -e VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL="$VLLM_DSV41_ENGRAM_WKV_REPLICATED_PREFILL" \
  -e VLLM_DSV41_ENGRAM_EARLY_GATHER="$VLLM_DSV41_ENGRAM_EARLY_GATHER" \
  -e VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE="$VLLM_DSV41_ENGRAM_EARLY_GATHER_CAPTURE" \
  -e VLLM_DSV41_PLD_ENABLED="$VLLM_DSV41_PLD_ENABLED" \
  -e VLLM_MOE_SKIP_PADDING="$VLLM_MOE_SKIP_PADDING" \
  ${CAUSAL_PREFIX_ARGS[@]+"${CAUSAL_PREFIX_ARGS[@]}"} \
  ${ABLATION_ARGS[@]+"${ABLATION_ARGS[@]}"} \
  ${EXTRA_ENV_ARGS[@]+"${EXTRA_ENV_ARGS[@]}"} \
  ${JIT_ARGS[@]+"${JIT_ARGS[@]}"} \
  ${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"} \
  -v "$CACHE_DIR:/root/.cache" \
  -v "$KV_L3_DIR:/kv-l3" \
  --entrypoint vllm "$IMAGE" \
  serve "$MODEL_DIR" \
  --host 0.0.0.0 --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --tensor-parallel-size 2 \
  --max-model-len "$MAX_MODEL_LEN" \
  --tokenizer-mode deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --engram-config '{"disk_offload":true}' \
  --kernel-config '{"enable_flashinfer_autotune":false}' \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --max-num-batched-tokens "$MAX_BATCHED" --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --trust-remote-code \
  --reasoning-config "$REASONING_CONFIG" \
  --kv-transfer-config "$KV_CONFIG" \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD" \
  --prefill-schedule-interval "$PREFILL_SCHEDULE_INTERVAL" \
  --override-generation-config "$GEN_CONFIG" \
  ${ASYNC_ARGS[@]+"${ASYNC_ARGS[@]}"} \
  ${EXTRA_ARGS_ARR[@]+"${EXTRA_ARGS_ARR[@]}"}
