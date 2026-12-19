#!/usr/bin/env bash
# Production foreground launcher: DeepSeek-V4.1-Flash-1214 UNCENSORED F2 FITQ-t3 (Modcall) on dual A100 80GB.
# Promoted 2026-12-19 (replaces run_deepseek_hosted.sh / A4NX 2.2bpw PP=2; that script is kept for rollback).
#   - Clean-room _fitq_C_best.so (Apache-2.0, ~/development/fitq-c-dsv41 branch v3-hillclimb a0a6fef)
#   - vLLM 0.35.0 + ToyBox456/vllm-dsv41-fitq patches + clean-room CPU vision offload (image ...-vo1)
#   - 2026-12-19 sweep winners (image ...-vo1-sw2, serve/Dockerfile.sweep; see SWEEP_RESULTS.md):
#     zero-copy FITQ packer, persistent Triton/TileLang caches + wider JIT warmup, and KV sizing
#     that reserves the measured transient peak (521K GPU KV tokens instead of 273K)
#   - TP=2, VLLM_DSV41_ALLOW_PCIE_P2P=1 (Lamport all-reduce over PCIe), NCCL_P2P_LEVEL=SYS
#   - Explicit /dev/nvidia* pinning (survives host `systemctl daemon-reload`; minors are swapped on this host)
#   - Disk-offloaded Engram (/mnt/ple P41), 3-tier KV: GPU HBM -> 16 GiB host RAM -> NVMe L3 on / (990 PRO)
#   - DSpark k=5 (k=6 measured slower, 2026-12-19), served as deepseek-v4.1-flash on 127.0.0.1:18141
#   - max_model_len from MAX_MODEL_LEN (default 262144; see LONGCTX_RESULTS.md). It is only the
#     per-request cap: KV blocks are allocated per token stored, so GPU KV tokens do not change with it
# Intended to run under: flock --nonblock --no-fork /home/alex/strata-deepseek-test-20261024/experiment.lock
set -euo pipefail

QUAL_ROOT=/home/alex/dsv41-a100-qual-20261125
MODEL_NAME_DIR=Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3
MODEL_DIR="$QUAL_ROOT/models/$MODEL_NAME_DIR"
FITQ_SO="$QUAL_ROOT/fitq/_fitq_C_best.so"
FITQ_SHA256="cc2bdb1ae8a8"                     # prefix of the verified build
CACHE_DIR="$QUAL_ROOT/cache-fitq"              # persistent TileLang/Triton/FlashInfer JIT caches
KV_L3_DIR="$QUAL_ROOT/kv-l3-prod"
KV_L3_MIN_FREE_GIB=150
NAME=deepseek-hosted

# Optional overrides for one A/B restart window (see SWEEP_PREP_REPORT.md). The file is absent in
# steady state; every knob below then takes its production default. Removing the file and
# restarting the unit is the rollback for any experiment that only used these knobs.
# Pre-sweep configuration, for rollback: IMAGE=vllm-dsv41-fitq:0.35.0-sm80-vo1 JIT_CACHE=0
# (that image ignores FITQ_FASTPACK and KV_RESERVE_SCALE).
OVERRIDES="$QUAL_ROOT/scripts/deepseek_hosted_fitq.env"
if [ -f "$OVERRIDES" ]; then
  # shellcheck disable=SC1090
  . "$OVERRIDES"
  echo "deepseek-hosted: applying overrides from $OVERRIDES" >&2
fi
IMAGE="${IMAGE:-vllm-dsv41-fitq:0.35.0-sm80-vo1-sw2}"
MAX_BATCHED="${MAX_BATCHED:-2048}"            # --max-num-batched-tokens
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"             # --max-num-seqs
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"      # --max-model-len (prompt + output tokens per request)
case "$MAX_MODEL_LEN" in
  ''|*[!0-9]*) echo "REFUSED: MAX_MODEL_LEN='$MAX_MODEL_LEN' is not a whole number" >&2; exit 2 ;;
esac
# fp8 resolves to nvfp4_ds_mla (native FP4 QAT) on this model. fp8_ds_mla is an A/B only: it
# roughly doubles the bytes per token, so GPU KV tokens halve.
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"       # --kv-cache-dtype
DSPARK_K="${DSPARK_K:-5}"                     # DSpark num_speculative_tokens (trained block size is 5)
if [ -z "${SPEC_CONFIG:-}" ]; then
  SPEC_CONFIG="{\"method\":\"dspark\",\"num_speculative_tokens\":$DSPARK_K}"
fi
FITQ_FASTPACK="${FITQ_FASTPACK:-1}"           # 0 = shipped packer (images with patch_fitq_fastpack only)
JIT_CACHE="${JIT_CACHE:-1}"                   # 1 = keep Triton/TileLang compile caches across boots
JIT_CACHE_KEY="${JIT_CACHE_KEY:-}"            # cache namespace; default is the image id (see below)
# Share of torch's reservation growth that KV sizing keeps free for transient activations, never
# less than the measured peak. 1 = stock vLLM (273K tokens); 0.75 reserves exactly the peak here.
KV_RESERVE_SCALE="${KV_RESERVE_SCALE:-0.75}"
EXTRA_ENV="${EXTRA_ENV:-}"                    # space-separated NAME=VALUE pairs passed to the container
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"        # extra words appended to `vllm serve`
PORT=18141
GPU0="GPU-1f51f7f3-263d-d8b8-a015-5a5bfa7c6bd0"   # 0000:01:00.0, 128 SMs
GPU1="GPU-f4dcf365-3914-4c24-2550-22d0a737d102"   # 0000:49:00.0, 124 SMs

EXISTING=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | tr -d '[:space:]')
if [ -n "$EXISTING" ]; then
  echo "REFUSED: GPU compute apps already active: $EXISTING" >&2
  exit 2
fi
[ -f "$MODEL_DIR/config.json" ] || { echo "REFUSED: missing $MODEL_DIR/config.json" >&2; exit 2; }
sha256sum "$FITQ_SO" | grep -q "^$FITQ_SHA256" || { echo "REFUSED: $FITQ_SO sha256 mismatch" >&2; exit 2; }

# Device nodes by PCI bus id (minor numbers do not follow PCI order on this host).
minor_for() { awk '/Device Minor/ {print $3}' "/proc/driver/nvidia/gpus/$1/information" 2>/dev/null; }
M0=$(minor_for 0000:01:00.0); M1=$(minor_for 0000:49:00.0)
[ -n "$M0" ] && [ -n "$M1" ] || { echo "REFUSED: could not resolve GPU device minors" >&2; exit 2; }

mkdir -p "$CACHE_DIR" "$KV_L3_DIR"
AVAIL=$(df -BG --output=avail "$KV_L3_DIR" | tail -1 | tr -dc '0-9')
if [ "$AVAIL" -lt "$KV_L3_MIN_FREE_GIB" ]; then
  echo "REFUSED: only ${AVAIL} GiB free for L3 KV ($KV_L3_DIR); prune it first (fs tier never evicts)" >&2
  exit 2
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

# Triton and TileLang would otherwise compile into /root/.triton and /root/.tilelang, which
# `docker run --rm` discards. The host directory is keyed by image id so a rebuilt image can never
# load kernels compiled from another image's sources; the path inside the container is constant
# because Triton records absolute cache paths.
JIT_ARGS=()
if [ "$JIT_CACHE" = 1 ]; then
  if [ -z "$JIT_CACHE_KEY" ]; then
    JIT_CACHE_KEY=$(docker image inspect -f '{{.Id}}' "$IMAGE" | sed 's/^sha256://' | cut -c1-12)
  fi
  [ -n "$JIT_CACHE_KEY" ] || { echo "REFUSED: could not resolve the image id of $IMAGE" >&2; exit 2; }
  mkdir -p "$CACHE_DIR/jit/$JIT_CACHE_KEY"
  JIT_ARGS=(-v "$CACHE_DIR/jit/$JIT_CACHE_KEY:/jit-cache"
            -e TRITON_CACHE_DIR=/jit-cache/triton -e TILELANG_CACHE_DIR=/jit-cache/tilelang)
fi

REASONING_CONFIG='{"reasoning_start_str": "<think>", "reasoning_end_str": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"}'
KV_CONFIG='{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":17179869184,"eviction_policy":"lru","secondary_tiers":[{"type":"fs","root_dir":"/kv-l3","n_read_threads":16,"n_write_threads":8}]}}'

EXTRA_ENV_ARGS=()
for kv in $EXTRA_ENV; do EXTRA_ENV_ARGS+=(-e "$kv"); done
# shellcheck disable=SC2206
EXTRA_ARGS=($EXTRA_VLLM_ARGS)
echo "deepseek-hosted: image=$IMAGE max_model_len=$MAX_MODEL_LEN kv_cache_dtype=$KV_CACHE_DTYPE max_batched=$MAX_BATCHED max_num_seqs=$MAX_NUM_SEQS" \
     "spec=$SPEC_CONFIG fastpack=$FITQ_FASTPACK kv_reserve_scale=$KV_RESERVE_SCALE jit_cache=$JIT_CACHE:$JIT_CACHE_KEY extra_env='$EXTRA_ENV' extra_args='$EXTRA_VLLM_ARGS'" >&2

exec docker run --rm --pull=never --name "$NAME" --restart no \
  --stop-timeout=60 \
  -p "127.0.0.1:$PORT:$PORT" \
  --ipc private --shm-size=32g \
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  --log-driver json-file --log-opt max-size=100m --log-opt max-file=3 \
  --gpus "\"device=$GPU0,$GPU1\"" \
  --device "/dev/nvidia$M0" --device "/dev/nvidia$M1" \
  --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e VLLM_DSV41_FITQ_EXT=/fitq/_fitq_C_best.so \
  -e VLLM_DSV41_SM80_MXFP8_MODE=marlin \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  -e VLLM_DSV41_ALLOW_PCIE_P2P=1 \
  -e VLLM_DSV41_ENGRAM_IO_THREADS=0 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  -e VLLM_SKIP_P2P_CHECK=0 \
  -e NCCL_P2P_LEVEL=SYS \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_DSV41_OFFLOAD_VISION_EMBED=1 \
  -e VLLM_DSV41_FITQ_FASTPACK="$FITQ_FASTPACK" \
  -e VLLM_EXTENSIBLE_KV_CACHE_TORCH_RESERVE_SCALE="$KV_RESERVE_SCALE" \
  ${JIT_ARGS[@]+"${JIT_ARGS[@]}"} \
  ${EXTRA_ENV_ARGS[@]+"${EXTRA_ENV_ARGS[@]}"} \
  -v "$MODEL_DIR:/models/$MODEL_NAME_DIR:ro" \
  -v "$FITQ_SO:/fitq/_fitq_C_best.so:ro" \
  -v "$CACHE_DIR:/root/.cache" \
  -v /mnt/ple/dsv41-engram:/mnt/ple/dsv41-engram:ro \
  -v "$KV_L3_DIR:/kv-l3" \
  --entrypoint vllm "$IMAGE" \
  serve "/models/$MODEL_NAME_DIR" \
  --host 0.0.0.0 --port "$PORT" \
  --served-model-name deepseek-v4.1-flash \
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
  --gpu-memory-utilization 0.985 \
  --trust-remote-code \
  --reasoning-config "$REASONING_CONFIG" \
  --kv-transfer-config "$KV_CONFIG" \
  --speculative-config "$SPEC_CONFIG" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
