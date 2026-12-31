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
FITQ2_SO="${FITQ2_SO:-/home/alex/work/fitq2-overlay-build/_fitq2_C.so}"
QUAL_ROOT="${QUAL_ROOT:-/home/alex/dsv41-a100-qual-20261125}"
CACHE_DIR="${CACHE_DIR:-$QUAL_ROOT/cache-fitq2}"
KV_L3_DIR="${KV_L3_DIR:-$QUAL_ROOT/kv-l3-prod}"
KV_L3_MIN_FREE_GIB="${KV_L3_MIN_FREE_GIB:-120}"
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
VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB="${VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB:-18,74}"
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
EXTRA_ENV="${EXTRA_ENV:-}"

GPU0="GPU-1f51f7f3-263d-d8b8-a015-5a5bfa7c6bd0"   # 0000:01:00.0, 128 SMs
GPU1="GPU-f4dcf365-3914-4c24-2550-22d0a737d102"   # 0000:49:00.0, 124 SMs

[ -f "$FITQ2_SO" ] || { echo "REFUSED: missing $FITQ2_SO" >&2; exit 2; }
EXISTING=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | tr -d '[:space:]')
if [ -n "$EXISTING" ]; then
  echo "REFUSED: GPU compute apps already active: $EXISTING" >&2
  exit 2
fi

minor_for() { awk '/Device Minor/ {print $3}' "/proc/driver/nvidia/gpus/$1/information" 2>/dev/null; }
M0=$(minor_for 0000:01:00.0); M1=$(minor_for 0000:49:00.0)
[ -n "$M0" ] && [ -n "$M1" ] || { echo "REFUSED: could not resolve GPU device minors" >&2; exit 2; }

mkdir -p "$CACHE_DIR" "$KV_L3_DIR"
AVAIL=$(df -BG --output=avail "$KV_L3_DIR" | tail -1 | tr -dc '0-9')
if [ "$AVAIL" -lt "$KV_L3_MIN_FREE_GIB" ]; then
  echo "REFUSED: only ${AVAIL} GiB free for L3 KV ($KV_L3_DIR)" >&2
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

# Mount any extra parent roots needed when MODEL_DIR contains symlinks (e.g. Track B overlay -> Track A)
EXTRA_MOUNTS=()
for root in /data /data2 /home/alex/work/models /mnt/ple/dsv41-engram; do
  if [ -d "$root" ]; then
    EXTRA_MOUNTS+=(-v "$root:$root:ro")
  fi
done

CPU_KV_BYTES="${CPU_KV_BYTES:-2147483648}"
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
  --gpus "\"device=$GPU0,$GPU1\"" \
  --device "/dev/nvidia$M0" --device "/dev/nvidia$M1" \
  --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e VLLM_FITQ2_EXT=/fitq/_fitq2_C.so \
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
  ${EXTRA_ENV_ARGS[@]+"${EXTRA_ENV_ARGS[@]}"} \
  ${JIT_ARGS[@]+"${JIT_ARGS[@]}"} \
  ${EXTRA_MOUNTS[@]+"${EXTRA_MOUNTS[@]}"} \
  -v "$FITQ2_SO:/fitq/_fitq2_C.so:ro" \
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
