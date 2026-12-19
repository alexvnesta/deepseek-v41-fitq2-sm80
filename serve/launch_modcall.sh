#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# launch_modcall.sh -- parameterized A/B launcher for
#   Modcall/DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3
# on ubuntuserver (2x A100 80GB PCIe, TP=2), image vllm-dsv41-fitq:0.35.0-sm80.
#
# Run it ON the server (it reads /proc and drives the local Docker daemon):
#   ./launch_modcall.sh [start|print|args-json|kv-json|preflight|stop|logs|prune-l3]
#
#   start      preflight, then `docker run -d`, then wait for /health (default)
#   print      preflight (read-only) and print the docker command; starts nothing
#   args-json  print the `vllm serve` argv as a JSON array (for verify_kv_config.py)
#   kv-json    print only the --kv-transfer-config JSON
#   preflight  run the read-only checks and report
#   stop       stop and remove the container this script started (by name + label)
#   logs       follow the container log
#   prune-l3   delete L3 KV files older than KV_L3_MAX_AGE_MIN (explicit action only)
#
# A/B knobs (environment):
#   FITQ_SO=/path/_fitq_C.so   FITQ MoE kernel to load (image ships none; required)
#   ALLOW_P2P=0|1              VLLM_DSV41_ALLOW_PCIE_P2P (SM80 Lamport all-reduce/gather)
#   VISION_OFFLOAD=0|1|uva|gpu 0   text only (--language-model-only)
#                              1   vision enabled, tower on host RAM, per-stage upload
#                                  (needs the Dockerfile.overlay image, IMAGE_VO)
#                              uva vision enabled, vLLM-native UVA weight offload
#                                  (--cpu-offload-gb/--cpu-offload-params, base image)
#                              gpu vision enabled, tower resident in VRAM (control arm)
#   KV_TIER=ssd|ram|none       ssd  L1 GPU -> L2 host RAM -> L3 NVMe (TieringOffloadingSpec + fs)
#                              ram  L1 GPU -> L2 host RAM (CPUOffloadingSpec)
#                              none GPU KV only
#   KV_RAM_GIB=N               L2 size in GiB (default 24 for ram, 16 for ssd)
#   DSPARK=1|0                 DSpark speculative decoding (5 draft tokens)
#   MAX_BATCHED=1024|2048      --max-num-batched-tokens
#   PORT=18142
#
# Safety properties:
#   - never stops, restarts or reconfigures anything it did not start;
#   - refuses to start when the port is taken, the container name exists, or a
#     target GPU already holds memory (another job is running there);
#   - DRY_RUN=1 (or `print`/`args-json`/`kv-json`) writes nothing and never calls
#     nvidia-smi;
#   - GPU device nodes are resolved from /proc/driver/nvidia by PCI bus id and
#     passed explicitly (on this host minor numbers are swapped vs PCI order).
set -euo pipefail

ME=launch_modcall
die()  { printf '%s: ERROR: %s\n' "$ME" "$*" >&2; exit 1; }
warn() { printf '%s: WARNING: %s\n' "$ME" "$*" >&2; }
log()  { printf '%s: %s\n' "$ME" "$*" >&2; }

ACTION="${1:-start}"

# ---------------------------------------------------------------- parameters
QUAL_ROOT="${QUAL_ROOT:-/home/alex/dsv41-a100-qual-20261125}"
WORK_DIR="${WORK_DIR:-$QUAL_ROOT/work/modcall-fitq-20261218}"
MODEL_DIR="${MODEL_DIR:-$QUAL_ROOT/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3}"
FITQ_SO="${FITQ_SO:-$WORK_DIR/build/_fitq_C.so}"

ALLOW_P2P="${ALLOW_P2P:-0}"
VISION_OFFLOAD="${VISION_OFFLOAD:-0}"
KV_TIER="${KV_TIER:-ram}"
DSPARK="${DSPARK:-1}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
PORT="${PORT:-18142}"

IMAGE="${IMAGE:-vllm-dsv41-fitq:0.35.0-sm80}"
IMAGE_VO="${IMAGE_VO:-vllm-dsv41-fitq:0.35.0-sm80-vo1}"   # built from Dockerfile.overlay
NAME="${NAME:-modcall-fitq-$PORT}"
BIND_ADDR="${BIND_ADDR:-127.0.0.1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v41-f2-fitq}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.985}"
TP_SIZE=2

# GPUs by PCI bus id, in CUDA order (CUDA_DEVICE_ORDER=PCI_BUS_ID is set below):
# cuda:0 = 0000:01:00.0 (128 SMs), cuda:1 = 0000:49:00.0 (124 SMs).
GPU_BUS_IDS="${GPU_BUS_IDS:-0000:01:00.0 0000:49:00.0}"
PIN_DEVICES="${PIN_DEVICES:-1}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1024}"
ALLOW_BUSY_GPU="${ALLOW_BUSY_GPU:-0}"

# KV tiers. L3 must live on the Samsung 990 PRO root filesystem: Docker's own
# storage is on a hard disk (/data/docker) and /mnt/ple holds the Engram shards.
case "$KV_TIER" in ssd) : "${KV_RAM_GIB:=16}" ;; *) : "${KV_RAM_GIB:=24}" ;; esac
KV_L3_DIR="${KV_L3_DIR:-$WORK_DIR/kv-l3}"
KV_L3_MIN_FREE_GIB="${KV_L3_MIN_FREE_GIB:-150}"   # refuse to start below this much free space
KV_L3_MAX_GIB="${KV_L3_MAX_GIB:-200}"             # refuse to start when L3 already holds more
KV_L3_MAX_AGE_MIN="${KV_L3_MAX_AGE_MIN:-720}"     # prune-l3 threshold
KV_L3_READ_THREADS="${KV_L3_READ_THREADS:-16}"
KV_L3_WRITE_THREADS="${KV_L3_WRITE_THREADS:-8}"
HOST_RAM_MARGIN_GIB="${HOST_RAM_MARGIN_GIB:-32}"
SHM_SLACK_GIB="${SHM_SLACK_GIB:-16}"

# NCCL carries every all-reduce above the custom-all-reduce size limit in both
# P2P arms, so its settings are held constant across the A/B. Empty = NCCL default.
NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL-SYS}"
P2P_VERIFY="${P2P_VERIFY:-1}"                     # 1: VLLM_SKIP_P2P_CHECK=0 (real peer-copy test)
HF_OFFLINE="${HF_OFFLINE:-1}"
MM_TP_MODE="${MM_TP_MODE:-}"                      # weights (default, TP-sharded tower) | data
UVA_OFFLOAD_GB="${UVA_OFFLOAD_GB:-1}"
API_KEY_FILE="${API_KEY_FILE:-}"                  # optional; value is never printed
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

CACHE_DIR="${CACHE_DIR:-$WORK_DIR/serve-cache}"
RUNS_DIR="${RUNS_DIR:-$WORK_DIR/serve-runs}"
DRY_RUN="${DRY_RUN:-0}"
WAIT="${WAIT:-1}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-2400}"
STOP_ON_TIMEOUT="${STOP_ON_TIMEOUT:-1}"

case "$ACTION" in print|args-json|kv-json) DRY_RUN=1 ;; esac

# ---------------------------------------------------------------- validation
is_uint() { [[ $1 =~ ^[0-9]+$ ]]; }
[[ $ALLOW_P2P == 0 || $ALLOW_P2P == 1 ]] || die "ALLOW_P2P must be 0 or 1"
[[ $DSPARK == 0 || $DSPARK == 1 ]] || die "DSPARK must be 0 or 1"
case "$VISION_OFFLOAD" in 0|1|uva|gpu) ;; *) die "VISION_OFFLOAD must be 0, 1, uva or gpu" ;; esac
case "$KV_TIER" in ssd|ram|none) ;; *) die "KV_TIER must be ssd, ram or none" ;; esac
case "$MM_TP_MODE" in ''|weights|data) ;; *) die "MM_TP_MODE must be weights or data" ;; esac
is_uint "$MAX_BATCHED" && (( MAX_BATCHED >= 256 )) || die "MAX_BATCHED must be an integer >= 256"
[[ $MAX_BATCHED == 1024 || $MAX_BATCHED == 2048 ]] || warn "MAX_BATCHED=$MAX_BATCHED is outside the planned 1024|2048 A/B"
is_uint "$PORT" && (( PORT > 1023 && PORT < 65536 )) || die "PORT must be 1024..65535"
is_uint "$KV_RAM_GIB" && (( KV_RAM_GIB >= 1 )) || die "KV_RAM_GIB must be a positive integer"
for v in KV_L3_MIN_FREE_GIB KV_L3_MAX_GIB KV_L3_MAX_AGE_MIN KV_L3_READ_THREADS KV_L3_WRITE_THREADS \
         HOST_RAM_MARGIN_GIB SHM_SLACK_GIB GPU_BUSY_MIB READY_TIMEOUT_S MAX_NUM_SEQS MAX_MODEL_LEN UVA_OFFLOAD_GB; do
  is_uint "${!v}" || die "$v must be a non-negative integer"
done
[[ $NAME =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "NAME has characters Docker does not accept"

VISION_IMAGE="$IMAGE"
[[ $VISION_OFFLOAD == 1 ]] && VISION_IMAGE="$IMAGE_VO"

# One L3 namespace per benchmark arm. vLLM's fs tier names its directory after
# the model name, KV dtype and KV groups only, so two FITQ kernels (or P2P on
# and off) would otherwise read each other's KV blocks and contaminate the A/B.
fitq_sha() {
  if [[ -f $FITQ_SO ]]; then sha256sum "$FITQ_SO" | cut -c1-64; else printf 'missing'; fi
}
FITQ_SHA="$(fitq_sha)"
ARM_ID="$(printf '%s|%s|%s|%s|%s' "$FITQ_SHA" "$DSPARK" "$VISION_OFFLOAD" "$ALLOW_P2P" "$VISION_IMAGE" | sha256sum | cut -c1-12)"
KV_L3_ARM_DIR="$KV_L3_DIR/arm-$ARM_ID"
L3_MARKER=".launch_modcall_kv_l3"

# ---------------------------------------------------------------- KV config
kv_json() {
  local bytes=$(( KV_RAM_GIB * 1073741824 ))
  case "$KV_TIER" in
    ssd)
      printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":%d,"eviction_policy":"lru","secondary_tiers":[{"type":"fs","root_dir":"/kv-l3","n_read_threads":%d,"n_write_threads":%d}]}}' \
        "$bytes" "$KV_L3_READ_THREADS" "$KV_L3_WRITE_THREADS" ;;
    ram)
      printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"spec_name":"CPUOffloadingSpec","cpu_bytes_to_use":%d,"eviction_policy":"lru"}}' \
        "$bytes" ;;
    none) : ;;
  esac
}

# ---------------------------------------------------------------- vllm argv
MODEL_MOUNT="/models/$(basename "$MODEL_DIR")"
build_vllm_args() {
  VLLM_ARGS=(
    serve "$MODEL_MOUNT"
    --host 0.0.0.0
    --port "$PORT"
    --served-model-name "$SERVED_MODEL_NAME"
    --tensor-parallel-size "$TP_SIZE"
    --max-model-len "$MAX_MODEL_LEN"
    --tokenizer-mode deepseek_v41
    --reasoning-parser deepseek_v41
    --tool-call-parser deepseek_v41
    --enable-auto-tool-choice
    --kv-cache-dtype fp8
    --engram-config '{"disk_offload":true}'
    --kernel-config '{"enable_flashinfer_autotune":false}'
    --enable-prefix-caching
    --enable-prompt-tokens-details
    --max-num-batched-tokens "$MAX_BATCHED"
    --max-num-seqs "$MAX_NUM_SEQS"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --trust-remote-code
    --reasoning-config '{"reasoning_start_str": "<think>", "reasoning_end_str": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"}'
  )
  # Deliberately absent: --disable-custom-all-reduce. The SM80 Lamport paths
  # (and vLLM's own custom all-reduce) need the CustomAllreduce communicator.
  # Deliberately absent: --kv-offloading-backend/--kv-offloading-size. The
  # tiering spec has no CLI backend name; one --kv-transfer-config JSON is the
  # whole KV-offload configuration.
  case "$VISION_OFFLOAD" in
    0)   VLLM_ARGS+=(--language-model-only) ;;
    uva) VLLM_ARGS+=(--cpu-offload-gb "$UVA_OFFLOAD_GB" --cpu-offload-params vision aligner) ;;
    1|gpu) ;;
  esac
  if [[ $VISION_OFFLOAD != 0 && -n $MM_TP_MODE ]]; then
    VLLM_ARGS+=(--mm-encoder-tp-mode "$MM_TP_MODE")
  fi
  if [[ $KV_TIER != none ]]; then
    VLLM_ARGS+=(--kv-transfer-config "$(kv_json)")
  fi
  if [[ $DSPARK == 1 ]]; then
    VLLM_ARGS+=(--speculative-config '{"method":"dspark","num_speculative_tokens":5}')
  fi
  if [[ -n $EXTRA_VLLM_ARGS ]]; then
    local extra; read -r -a extra <<<"$EXTRA_VLLM_ARGS"
    local a
    for a in "${extra[@]}"; do
      case "$a" in
        --disable-custom-all-reduce*) die "EXTRA_VLLM_ARGS must not disable custom all-reduce (breaks the SM80 P2P paths)" ;;
        --kv-offloading-size*|--kv-offloading-backend*) die "EXTRA_VLLM_ARGS must not add --kv-offloading-*; use KV_TIER/KV_RAM_GIB" ;;
      esac
    done
    VLLM_ARGS+=("${extra[@]}")
  fi
}

# ---------------------------------------------------------------- GPU nodes
# /proc/driver/nvidia/gpus/<bus>/information is plain procfs: reading it does
# not open the GPU or wake NVML. It gives the UUID (for --gpus) and the device
# minor (for --device /dev/nvidia<minor>).
GPU_UUIDS=(); GPU_MINORS=()
resolve_gpus() {
  local bus info uuid minor node
  for bus in $GPU_BUS_IDS; do
    info="/proc/driver/nvidia/gpus/$bus/information"
    [[ -r $info ]] || die "no NVIDIA GPU at PCI $bus ($info not readable)"
    uuid=$(awk '/^GPU UUID:/ {print $NF; exit}' "$info")
    minor=$(awk '/^Device Minor:/ {print $NF; exit}' "$info")
    [[ $uuid =~ ^GPU-[0-9a-f-]{36}$ ]] || die "could not read the UUID of the GPU at $bus"
    is_uint "$minor" || die "could not read the device minor of the GPU at $bus"
    node="/dev/nvidia$minor"
    [[ -c $node ]] || die "$node (GPU at $bus) is not a character device"
    # The node must really carry that minor (major 195 = 0xc3); a stale or
    # hand-made node would hand the container the wrong GPU.
    [[ $(stat -c '%t' "$node") == c3 ]] || die "$node does not have the NVIDIA major number"
    (( 16#$(stat -c '%T' "$node") == minor )) || die "$node has minor 0x$(stat -c '%T' "$node"), expected $minor"
    GPU_UUIDS+=("$uuid"); GPU_MINORS+=("$minor")
  done
  (( ${#GPU_UUIDS[@]} == TP_SIZE )) || die "need exactly $TP_SIZE GPUs, got ${#GPU_UUIDS[@]} from GPU_BUS_IDS"
  [[ ${GPU_UUIDS[0]} != "${GPU_UUIDS[1]}" ]] || die "GPU_BUS_IDS names the same GPU twice"
}

gpu_busy_check() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
  local uuid used target busy=0
  while IFS=', ' read -r uuid used; do
    for target in "${GPU_UUIDS[@]}"; do
      if [[ $uuid == "$target" ]] && is_uint "$used" && (( used > GPU_BUSY_MIB )); then
        warn "GPU $uuid already has ${used} MiB in use"
        busy=1
      fi
    done
  done < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits)
  if (( busy )); then
    [[ $ALLOW_BUSY_GPU == 1 ]] || die "a target GPU is busy (another job is running); not starting. ALLOW_BUSY_GPU=1 overrides."
  fi
}

# ---------------------------------------------------------------- mounts
# The checkpoint directory holds symlinks (the two Engram shards live on
# /mnt/ple). A symlink only resolves inside the container if its target is
# mounted at the same path, so every out-of-tree target directory is mounted
# read-only at its own path.
LINK_MOUNT_DIRS=()
collect_link_mounts() {
  local link target dir seen d
  [[ -d $MODEL_DIR ]] || return 0
  while IFS= read -r -d '' link; do
    target=$(readlink -f "$link") || die "broken symlink in the checkpoint: $link"
    [[ -e $target ]] || die "symlink target missing: $link -> $target"
    case "$target" in "$MODEL_DIR"/*) continue ;; esac
    dir=$(dirname "$target"); seen=0
    for d in "${LINK_MOUNT_DIRS[@]:-}"; do [[ $d == "$dir" ]] && seen=1; done
    (( seen )) || LINK_MOUNT_DIRS+=("$dir")
  done < <(find "$MODEL_DIR" -maxdepth 2 -type l -print0)
}

fs_target() { findmnt -no TARGET -T "$1"; }
nearest_existing() { local p=$1; while [[ ! -e $p ]]; do p=$(dirname "$p"); done; printf '%s' "$p"; }

l3_preflight() {
  local base src fstype tgt avail rota docker_root d
  base=$(nearest_existing "$KV_L3_DIR")
  read -r src fstype tgt < <(findmnt -no SOURCE,FSTYPE,TARGET -T "$base")
  log "L3 dir $KV_L3_ARM_DIR -> filesystem $tgt ($src, $fstype)"
  case "$fstype" in ext4|xfs|btrfs|f2fs) ;; *) die "L3 directory is on $fstype; use a local NVMe filesystem" ;; esac
  docker_root=$(docker info -f '{{.DockerRootDir}}')
  [[ $(fs_target "$docker_root") != "$tgt" ]] || die "L3 directory shares a filesystem with Docker's storage ($docker_root)"
  for d in "${LINK_MOUNT_DIRS[@]:-}"; do
    [[ -n $d ]] || continue
    [[ $(fs_target "$d") != "$tgt" ]] || die "L3 directory shares a filesystem with the Engram shards ($d); they would contend for the same NVMe"
  done
  rota=$(lsblk -no ROTA "$src" 2>/dev/null | head -1 | tr -d ' ')
  [[ $rota == 0 ]] || die "L3 directory is on rotational or unknown storage (ROTA=${rota:-?})"
  avail=$(df -BG --output=avail "$base" | tail -1 | tr -dc '0-9')
  (( avail >= KV_L3_MIN_FREE_GIB )) || die "only ${avail} GiB free under $tgt; KV_L3_MIN_FREE_GIB=$KV_L3_MIN_FREE_GIB (the fs tier never evicts)"
  [[ $DRY_RUN == 1 ]] && return 0

  mkdir -p "$KV_L3_ARM_DIR"
  [[ -e $KV_L3_DIR/$L3_MARKER ]] || : >"$KV_L3_DIR/$L3_MARKER"
  local used
  used=$(du -s -BG "$KV_L3_DIR" | cut -f1 | tr -dc '0-9')
  (( used <= KV_L3_MAX_GIB )) || die "L3 already holds ${used} GiB (> KV_L3_MAX_GIB=$KV_L3_MAX_GIB); run '$0 prune-l3' first"
  # vLLM probes O_DIRECT itself and falls back to buffered I/O; report which
  # one this filesystem will get (dm-crypt/ext4 normally supports O_DIRECT).
  local probe="$KV_L3_ARM_DIR/.odirect-probe.$$"
  if dd if=/dev/zero of="$probe" bs=1M count=4 oflag=direct status=none 2>/dev/null; then
    log "L3 O_DIRECT probe: ok"
  else
    warn "L3 O_DIRECT probe failed; vLLM will use buffered I/O (page cache competes with the L2 tier)"
  fi
  rm -f "$probe"
}

ram_preflight() {
  local avail_kb need
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  need=0
  [[ $KV_TIER != none ]] && need=$KV_RAM_GIB
  (( avail_kb / 1048576 >= need + HOST_RAM_MARGIN_GIB )) || \
    die "MemAvailable $((avail_kb / 1048576)) GiB < L2 tier ${need} GiB + margin ${HOST_RAM_MARGIN_GIB} GiB"
}

preflight() {
  command -v docker >/dev/null || die "docker not found (run this on the server)"
  [[ -d $MODEL_DIR && -f $MODEL_DIR/config.json ]] || die "MODEL_DIR has no config.json: $MODEL_DIR"
  [[ -f $FITQ_SO ]] || die "FITQ_SO not found: $FITQ_SO (the image ships no _fitq_C.so)"
  [[ -z $API_KEY_FILE || -r $API_KEY_FILE ]] || die "API_KEY_FILE is not readable"
  resolve_gpus
  collect_link_mounts
  ram_preflight
  [[ $KV_TIER == ssd ]] && l3_preflight

  if ! docker image inspect "$VISION_IMAGE" >/dev/null 2>&1; then
    if [[ $VISION_OFFLOAD == 1 ]]; then
      local hint="build it first: docker build -f Dockerfile.overlay -t $IMAGE_VO ."
      if [[ $DRY_RUN == 1 ]]; then warn "image $VISION_IMAGE not present; $hint"; else die "image $VISION_IMAGE not present; $hint"; fi
    else
      die "image $VISION_IMAGE not present"
    fi
  elif [[ $VISION_OFFLOAD == 1 ]]; then
    [[ $(docker image inspect -f '{{index .Config.Labels "bio.orchestrated.fitq.vision-offload"}}' "$VISION_IMAGE") == 1 ]] || \
      die "$VISION_IMAGE does not carry the vision-offload patch label"
  fi

  [[ $DRY_RUN == 1 ]] && return 0
  # Process substitution, not a pipe: with pipefail a `cmd | grep -q` can
  # report failure when grep exits early, which would hide a taken port.
  if grep -q . < <(ss -Hltn "sport = :$PORT"); then die "port $PORT is already in use"; fi
  if grep -Fxq "$NAME" < <(docker ps -a --format '{{.Names}}'); then
    die "container $NAME already exists; '$0 stop' removes it (only if this script created it)"
  fi
  gpu_busy_check
}

# ---------------------------------------------------------------- docker argv
build_run() {
  local shm=$SHM_SLACK_GIB i
  [[ $KV_TIER != none ]] && shm=$(( KV_RAM_GIB + SHM_SLACK_GIB ))
  local uuids; uuids=$(IFS=,; printf '%s' "${GPU_UUIDS[*]}")

  RUN=(docker run --name "$NAME" --restart no
    --label fitq.launcher=launch_modcall --label "fitq.arm=$ARM_ID"
    -p "$BIND_ADDR:$PORT:$PORT"
    # Private IPC: the replicated-MLA KV region is ONE shared copy of
    # cpu_bytes_to_use in the container's /dev/shm, gone when the container is.
    --ipc private "--shm-size=${shm}g"
    --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
    --log-driver json-file --log-opt max-size=100m --log-opt max-file=3
    --gpus "\"device=$uuids\"")
  [[ $ACTION == start && $DRY_RUN != 1 ]] && RUN+=(-d)

  if [[ $PIN_DEVICES == 1 ]]; then
    # Explicit nodes keep the GPUs reachable after `systemctl daemon-reload`
    # rewrites the container's device cgroup (cgroup v2 + systemd driver).
    for i in "${GPU_MINORS[@]}"; do RUN+=(--device "/dev/nvidia$i"); done
    local ctl
    for ctl in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
      [[ -e $ctl ]] && RUN+=(--device "$ctl")
    done
  fi

  local env=(
    CUDA_DEVICE_ORDER=PCI_BUS_ID
    "VLLM_DSV41_FITQ_EXT=/fitq/$(basename "$FITQ_SO")"
    VLLM_DSV41_SM80_MXFP8_MODE=marlin
    VLLM_MARLIN_USE_ATOMIC_ADD=1
    "VLLM_DSV41_ALLOW_PCIE_P2P=$ALLOW_P2P"
    VLLM_DSV41_ENGRAM_IO_THREADS=0
    VLLM_NO_USAGE_STATS=1
    DO_NOT_TRACK=1
  )
  [[ $P2P_VERIFY == 1 ]] && env+=(VLLM_SKIP_P2P_CHECK=0)
  [[ -n $NCCL_P2P_LEVEL ]] && env+=("NCCL_P2P_LEVEL=$NCCL_P2P_LEVEL")
  [[ $HF_OFFLINE == 1 ]] && env+=(HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
  [[ $VISION_OFFLOAD == 1 ]] && env+=(VLLM_DSV41_OFFLOAD_VISION_EMBED=1)
  local e; for e in "${env[@]}"; do RUN+=(-e "$e"); done
  # Name only: Docker copies the value from this process's environment, so the
  # key never appears in the printed command, `ps`, or the run manifest.
  [[ -n $API_KEY_FILE ]] && RUN+=(-e VLLM_API_KEY)

  RUN+=(-v "$MODEL_DIR:$MODEL_MOUNT:ro" -v "$FITQ_SO:/fitq/$(basename "$FITQ_SO"):ro" -v "$CACHE_DIR:/root/.cache")
  local d
  for d in "${LINK_MOUNT_DIRS[@]:-}"; do [[ -n $d ]] && RUN+=(-v "$d:$d:ro"); done
  [[ $KV_TIER == ssd ]] && RUN+=(-v "$KV_L3_ARM_DIR:/kv-l3")

  # The image's entrypoint (serve.sh) hard-codes --language-model-only and the
  # native RAM-only offload flags, so it is bypassed.
  RUN+=(--entrypoint vllm "$VISION_IMAGE" "${VLLM_ARGS[@]}")
}

print_run() { printf '%q ' "${RUN[@]}"; printf '\n'; }

summary() {
  log "arm $ARM_ID: FITQ_SO=$(basename "$FITQ_SO") (sha256 ${FITQ_SHA:0:12}) ALLOW_P2P=$ALLOW_P2P VISION_OFFLOAD=$VISION_OFFLOAD KV_TIER=$KV_TIER KV_RAM_GIB=$KV_RAM_GIB DSPARK=$DSPARK MAX_BATCHED=$MAX_BATCHED"
  log "image $VISION_IMAGE, container $NAME, http://$BIND_ADDR:$PORT, served model '$SERVED_MODEL_NAME'"
  log "GPUs: ${GPU_BUS_IDS// /, } -> /dev/nvidia${GPU_MINORS[0]}, /dev/nvidia${GPU_MINORS[1]}"
}

write_manifest() {
  mkdir -p "$RUNS_DIR"
  local out stamp image_id
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  out="$RUNS_DIR/$NAME-$stamp.json"
  image_id=$(docker image inspect -f '{{.Id}}' "$VISION_IMAGE")
  ARM_ID="$ARM_ID" FITQ_SO="$FITQ_SO" FITQ_SHA="$FITQ_SHA" ALLOW_P2P="$ALLOW_P2P" VISION_OFFLOAD="$VISION_OFFLOAD" \
  KV_TIER="$KV_TIER" KV_RAM_GIB="$KV_RAM_GIB" DSPARK="$DSPARK" MAX_BATCHED="$MAX_BATCHED" PORT="$PORT" \
  IMAGE_REF="$VISION_IMAGE" IMAGE_ID="$image_id" NAME="$NAME" \
  GPU_BUS_IDS="$GPU_BUS_IDS" GPU_MINORS="${GPU_MINORS[*]}" KV_JSON="$(kv_json)" KV_L3_ARM_DIR="$KV_L3_ARM_DIR" \
  NCCL_P2P_LEVEL="$NCCL_P2P_LEVEL" P2P_VERIFY="$P2P_VERIFY" \
  python3 - "$out" "${VLLM_ARGS[@]}" <<'PY'
import json, os, sys, time
keys = ("ARM_ID FITQ_SO FITQ_SHA ALLOW_P2P VISION_OFFLOAD KV_TIER KV_RAM_GIB DSPARK MAX_BATCHED PORT "
        "IMAGE_REF IMAGE_ID NAME GPU_BUS_IDS GPU_MINORS KV_JSON KV_L3_ARM_DIR NCCL_P2P_LEVEL P2P_VERIFY").split()
doc = {k.lower(): os.environ.get(k, "") for k in keys}
doc["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
doc["vllm_argv"] = sys.argv[2:]
with open(sys.argv[1], "w") as f:
    json.dump(doc, f, indent=2, sort_keys=True)
    f.write("\n")
PY
  log "run manifest: $out"
}

save_logs() {
  mkdir -p "$RUNS_DIR"
  local out stamp
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  out="$RUNS_DIR/$NAME-$stamp.log"
  docker logs "$NAME" >"$out" 2>&1 || true
  log "container log saved to $out"
}

# The Lamport all-reduce spins on mailbox flags; a peer that never publishes
# shows up as a silent hang, not an error. The wait is therefore bounded.
wait_ready() {
  local host=$BIND_ADDR state deadline=$(( SECONDS + READY_TIMEOUT_S ))
  [[ $host == 0.0.0.0 ]] && host=127.0.0.1
  log "waiting up to ${READY_TIMEOUT_S}s for http://$host:$PORT/health"
  while (( SECONDS < deadline )); do
    state=$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null || echo gone)
    if [[ $state != running ]]; then
      save_logs
      die "container $NAME is '$state' before becoming healthy (see the saved log)"
    fi
    if curl -fsS -o /dev/null --max-time 5 "http://$host:$PORT/health" 2>/dev/null; then
      log "healthy after ${SECONDS}s"
      docker logs "$NAME" 2>&1 | grep -E 'GPU KV cache size|Maximum concurrency|kv_tp_replicas|replicated|vision tower|Loaded DeepSeek-V4.1 FITQ|AmpereAll|PCIe' | tail -20 >&2 || true
      return 0
    fi
    sleep 5
  done
  save_logs
  if [[ $STOP_ON_TIMEOUT == 1 ]]; then
    warn "not healthy after ${READY_TIMEOUT_S}s; stopping $NAME (STOP_ON_TIMEOUT=1) so it does not hold both GPUs"
    docker stop -t 30 "$NAME" >/dev/null || true
  fi
  die "startup watchdog expired"
}

own_container() {
  [[ $(docker inspect -f '{{index .Config.Labels "fitq.launcher"}}' "$NAME" 2>/dev/null) == launch_modcall ]]
}

# ---------------------------------------------------------------- actions
case "$ACTION" in
  kv-json)
    kv_json; printf '\n' ;;

  args-json)
    build_vllm_args
    python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${VLLM_ARGS[@]}" ;;

  preflight)
    preflight; build_vllm_args; summary; log "preflight passed (DRY_RUN=$DRY_RUN)" ;;

  print)
    preflight; build_vllm_args; build_run; summary; print_run ;;

  start)
    preflight; build_vllm_args; build_run; summary
    if [[ $DRY_RUN == 1 ]]; then print_run; exit 0; fi
    mkdir -p "$CACHE_DIR"
    if [[ -n $API_KEY_FILE ]]; then VLLM_API_KEY="$(<"$API_KEY_FILE")"; export VLLM_API_KEY; fi
    write_manifest
    "${RUN[@]}" >/dev/null
    log "started $NAME"
    if [[ $WAIT == 1 ]]; then wait_ready; fi ;;

  stop)
    docker inspect "$NAME" >/dev/null 2>&1 || die "no container named $NAME"
    own_container || die "$NAME was not started by this script; not touching it"
    save_logs
    docker stop -t 60 "$NAME" >/dev/null
    docker rm "$NAME" >/dev/null
    log "stopped and removed $NAME" ;;

  logs)
    exec docker logs -f --tail 200 "$NAME" ;;

  prune-l3)
    # vLLM's fs tier has no capacity limit and never deletes. Its lookups are
    # os.path.exists checks and a failed load is recomputed, so removing old
    # block files under a running server costs a recompute, not an error.
    [[ -f $KV_L3_DIR/$L3_MARKER ]] || die "$KV_L3_DIR has no $L3_MARKER marker; refusing to delete anything"
    command -v docker >/dev/null || die "docker not found"
    # Files are written by the container's root user, hence a (CPU-only,
    # network-less) helper container instead of a host-side rm.
    # *.bin are published blocks; *.tmp are write leftovers of a crashed run.
    pred=(/kv-l3 -xdev -type f '(' -name '*.bin' -o -name '*.tmp' ')' -mmin "+$KV_L3_MAX_AGE_MIN")
    if [[ $DRY_RUN == 1 ]]; then
      n=$(docker run --rm --network none -e CUDA_VISIBLE_DEVICES= --entrypoint find -v "$KV_L3_DIR:/kv-l3:ro" "$IMAGE" "${pred[@]}" -print | wc -l)
      log "would delete $n block files older than ${KV_L3_MAX_AGE_MIN} min under $KV_L3_DIR"
    else
      n=$(docker run --rm --network none -e CUDA_VISIBLE_DEVICES= --entrypoint find -v "$KV_L3_DIR:/kv-l3" "$IMAGE" "${pred[@]}" -print -delete | wc -l)
      log "deleted $n block files older than ${KV_L3_MAX_AGE_MIN} min under $KV_L3_DIR"
    fi ;;

  *)
    die "unknown action '$ACTION' (start|print|args-json|kv-json|preflight|stop|logs|prune-l3)" ;;
esac
