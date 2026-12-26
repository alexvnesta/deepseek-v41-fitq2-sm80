#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Guarded, resumable end-to-end personalized FITQ 2.0 conversion script for
# deepseek-ai/DeepSeek-V4.1-Flash-1214 on ubuntuserver.local (dual A100 80GB PCIe).
#
# 3-Drive Zero-Deletion Layout (full crash-resumability, NO --low-disk-noresume):
#   - HF_HOME      : /data/hf_cache          (/data 2TB HDD, 1.6 TiB free; 510 GB source)
#   - --work       : /home/alex/work/fitq2_convert_work    (/ 990 PRO NVMe, 1.1 TB free; 539 GB scratch)
#   - --scratch-dir: /home/alex/work/fitq2_convert_scratch (/ 990 PRO NVMe)
#   - OUT          : /data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-<bpw>bpw-personal (/data2 SSD, 592 GiB free; 353 GB out)
#
# Usage:
#   # Safe CPU-only preflight (NEVER touches GPUs or live services):
#   bash personalize/run_dsv41_fitq2_convert.sh --dry-run
#
#   # Live conversion (requires explicit --confirm-live, run inside tmux after Alex approval):
#   bash personalize/run_dsv41_fitq2_convert.sh --confirm-live --budget 2.10
set -euo pipefail

MODEL_ID="deepseek-ai/DeepSeek-V4.1-Flash-1214"
BUDGET_BPW="2.10"
TABLE_MODE="exact"
DRAFTER_MODE="fq6"
VISION_MODE="fq6"
MAX_EXPERT_CODES="1"
MAX_RAM="112G"
GPUS="0,1"
DO_HEAL=1
RUN_EVAL=0
DRY_RUN=0
CONFIRM_LIVE=0

FITQ_BIN="${FITQ_BIN:-/home/alex/work/fitq/.venv/bin/fitq}"
HF_CACHE_DIR="${HF_HOME:-/data/hf_cache}"
PERSONAL_CALIB="/home/alex/work/fitq/personal/personal_calib.jsonl"
PERSONAL_EVAL="/home/alex/work/fitq/personal/personal_eval.jsonl"
WORK_DIR="/home/alex/work/fitq2_convert_work"
SCRATCH_DIR="/home/alex/work/fitq2_convert_scratch"
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: run_dsv41_fitq2_convert.sh [options]
  --model ID_OR_PATH       Base HF model ID or local dir (default: deepseek-ai/DeepSeek-V4.1-Flash-1214)
  --budget BPW             Target trunk bits-per-weight (alias: --bpw; default: 2.10 -> 137.8 GiB text VRAM)
  --bpw BPW                Alias for --budget
  --table MODE             Host table storage: exact | fq6 | int8 (default: exact)
  --drafter MODE           Built-in MTP drafter storage (default: fq6)
  --vision MODE            Vision tower storage (default: fq6)
  --max-expert-codes N     MoE max distinct expert codes/layer: 1 (uniform/peak speed) | 3 (default) | 0 (default: 1)
  --personalize FILE       Personal calib JSONL (default: /home/alex/work/fitq/personal/personal_calib.jsonl)
  --eval-personal FILE     Disjoint personal eval JSONL (default: /home/alex/work/fitq/personal/personal_eval.jsonl)
  --hf-home DIR            HF_HOME directory (default: /data/hf_cache)
  --work DIR               Resumable FITQ work dir on NVMe (default: /home/alex/work/fitq2_convert_work)
  --scratch-dir DIR        Ephemeral spill/carry scratch dir (default: /home/alex/work/fitq2_convert_scratch)
  --out DIR                Final FITQ 2.0 output dir (default: /data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-<bpw>bpw-personal)
  --max-ram SIZE           Host RAM ceiling (default: 112G)
  --gpus IDS               GPU IDs (default: 0,1)
  --no-heal                Skip integrated +0 B post-quantization healing (heal is ON by default)
  --run-eval               Run single-pass dual-suite fitq eval after verified conversion
  --dry-run                CPU-only preflight check (zero GPU/service impact)
  --confirm-live           Required safety latch to stop live serving and run GPU conversion
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_ID="$2"; shift 2 ;;
    --budget|--bpw) BUDGET_BPW="$2"; shift 2 ;;
    --table) TABLE_MODE="$2"; shift 2 ;;
    --drafter) DRAFTER_MODE="$2"; shift 2 ;;
    --vision) VISION_MODE="$2"; shift 2 ;;
    --max-expert-codes) MAX_EXPERT_CODES="$2"; shift 2 ;;
    --personalize) PERSONAL_CALIB="$2"; shift 2 ;;
    --eval-personal) PERSONAL_EVAL="$2"; shift 2 ;;
    --hf-home) HF_CACHE_DIR="$2"; shift 2 ;;
    --work) WORK_DIR="$2"; shift 2 ;;
    --scratch-dir) SCRATCH_DIR="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --max-ram) MAX_RAM="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --no-heal) DO_HEAL=0; shift ;;
    --run-eval) RUN_EVAL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --confirm-live) CONFIRM_LIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="/data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-${BUDGET_BPW}bpw-personal"
fi

if (( DRY_RUN == 0 && CONFIRM_LIVE == 0 )); then
  echo "ERROR: Refusing to stop live serving / launch 25h+ GPU conversion without --confirm-live." >&2
  echo "       Run with --dry-run for a safe CPU-only preflight check." >&2
  exit 2
fi

if [[ ! -x "$FITQ_BIN" ]]; then
  echo "ERROR: FITQ binary not found or not executable: $FITQ_BIN" >&2
  exit 1
fi
if [[ ! -f "$PERSONAL_CALIB" ]]; then
  echo "ERROR: personal calibration file missing: $PERSONAL_CALIB" >&2
  exit 1
fi
if [[ ! -f "$PERSONAL_EVAL" ]]; then
  echo "ERROR: personal eval file missing: $PERSONAL_EVAL" >&2
  exit 1
fi

export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

LOG_DIR="/home/alex/work/fitq/logs"
mkdir -p "$LOG_DIR"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_LOG="$LOG_DIR/dsv41_fitq2_${BUDGET_BPW}bpw_${TS}.log"
THERMAL_LOG="$LOG_DIR/dsv41_thermal_${TS}.log"

ECC_BASELINE_REMAP=""

check_ecc_zero() {
  local label="$1"
  local ecc_out
  ecc_out="$(nvidia-smi --query-gpu=index,uuid,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.correctable,remapped_rows.uncorrectable --format=csv,noheader,nounits)"
  echo "[ecc:${label}] (index, uuid, volatile_corr, volatile_uncorr, remap_corr, remap_uncorr)" | tee -a "$RUN_LOG"
  echo "$ecc_out" | tee -a "$RUN_LOG"
  if echo "$ecc_out" | awk -F', ' '($3 != "[N/A]" && $3+0 > 0) || ($4 != "[N/A]" && $4+0 > 0) { bad=1 } END { exit !bad }'; then
    echo "ERROR: non-zero volatile ECC errors detected (${label})!" | tee -a "$RUN_LOG" >&2
    return 1
  fi
  local cur_remap
  cur_remap="$(echo "$ecc_out" | awk -F', ' '{printf "%s:%s,%s ", $1, $5, $6}')"
  if [[ "$label" == "pre" ]]; then
    ECC_BASELINE_REMAP="$cur_remap"
  elif [[ -n "$ECC_BASELINE_REMAP" && "$cur_remap" != "$ECC_BASELINE_REMAP" ]]; then
    echo "ERROR: remapped_rows changed during run! pre=[$ECC_BASELINE_REMAP] post=[$cur_remap]" | tee -a "$RUN_LOG" >&2
    return 1
  fi
  echo "[ecc:${label}] PASS (0/0 volatile corrected/uncorrected ECC; remapped_rows stable: ${cur_remap})" | tee -a "$RUN_LOG"
}

check_disk_gb() {
  local path="$1"
  local min_gb="$2"
  local label="$3"
  local probe="$path"
  while [[ ! -e "$probe" && "$probe" != "/" ]]; do
    probe="$(dirname "$probe")"
  done
  local avail_kb avail_gb mnt
  avail_kb="$(df -Pk "$probe" | awk 'NR==2 {print $4}')"
  avail_gb="$(( avail_kb / 1000000 ))"
  mnt="$(df -Pk "$probe" | awk 'NR==2 {print $6}')"
  echo "[disk:${label}] path=$path mount=$mnt avail=${avail_gb} GB (min=${min_gb} GB)" | tee -a "$RUN_LOG"
  if (( avail_gb < min_gb )); then
    echo "ERROR: insufficient free disk for ${label} on ${mnt} (${avail_gb} GB < ${min_gb} GB)" | tee -a "$RUN_LOG" >&2
    return 1
  fi
}

echo "=== FITQ 2.0 Personalized DeepSeek-V4.1 Conversion Preflight (${TS}) ===" | tee -a "$RUN_LOG"
echo "  mode=$( (( DRY_RUN )) && echo DRY-RUN || echo LIVE )" | tee -a "$RUN_LOG"
echo "  model=$MODEL_ID bpw=$BUDGET_BPW table=$TABLE_MODE drafter=$DRAFTER_MODE vision=$VISION_MODE max_expert_codes=$MAX_EXPERT_CODES heal=$DO_HEAL" | tee -a "$RUN_LOG"
echo "  hf_home=$HF_CACHE_DIR" | tee -a "$RUN_LOG"
echo "  work=$WORK_DIR" | tee -a "$RUN_LOG"
echo "  scratch=$SCRATCH_DIR" | tee -a "$RUN_LOG"
echo "  out=$OUT_DIR" | tee -a "$RUN_LOG"
echo "  personalize=$PERSONAL_CALIB (eval=$PERSONAL_EVAL)" | tee -a "$RUN_LOG"

# 1. Check disk budgets across all 3 drives
check_disk_gb "$WORK_DIR" 600 "work_nvme"
check_disk_gb "$OUT_DIR" 400 "out_ssd"
check_disk_gb "$HF_CACHE_DIR" 550 "hf_cache"

# 2. Confirm fan control is active & ECC is clean (read-only!)
systemctl is-active --quiet a100-fan-control.service || {
  echo "ERROR: a100-fan-control.service is NOT active! Refusing to proceed." | tee -a "$RUN_LOG" >&2
  exit 1
}
echo "[thermal] a100-fan-control.service is active" | tee -a "$RUN_LOG"
check_ecc_zero "pre"

# 3. Inspect FITQ environment probe (CPU-only metadata check)
PROBE_JSON="$("$FITQ_BIN" probe --json)"
TORCH_CUDA="$(echo "$PROBE_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("packages",{}).get("torch_cuda", False))')"
echo "[probe] torch_cuda=$TORCH_CUDA" | tee -a "$RUN_LOG"

# 4. Run header-only fitq plan validation (zero weight load, zero GPU touch)
PLAN_CMD=(
  "$FITQ_BIN" plan "$MODEL_ID"
  --bpw "$BUDGET_BPW"
  --table "$TABLE_MODE"
  --drafter "$DRAFTER_MODE"
  --vision "$VISION_MODE"
  --personalize "$PERSONAL_CALIB"
  --gpus "$GPUS"
  --json
)
PLAN_OUT="$("${PLAN_CMD[@]}")"
printf '%s' "$PLAN_OUT" | python3 -c '
import json, sys
d = json.load(sys.stdin)
s = d["summary"]
cr = s["conversion_resources"]
print("[plan] PASS fitq_format=%s target_bpw=%s predicted_bpw=%s" % (s["fitq_format"], s["target_bpw"], s["predicted_bpw"]))
print("[plan] text_gpu_vram_gib=%s gpu_weights_gib=%s disk_gb=%s host_table_gb=%s" % (s["text_gpu_vram_gib"], s["gpu_weights_gib"], s["disk_gb"], s["host_table_gb"]))
print("[plan] scratch_gb=%s orig_gb=%s host_ram_gib=%s fused_hout=%s" % (cr["estimated_scratch_disk_gb"], cr["orig_model_gb"], cr["estimated_host_ram_gib"], cr["fused_hout"]))
print("[plan] native_tp=%s warnings=%s" % (s["native_tp"], s["warnings"]))
' | tee -a "$RUN_LOG"

# Build exact fitq convert command
CONVERT_CMD=(
  "$FITQ_BIN" convert "$MODEL_ID" "$OUT_DIR"
  --bpw "$BUDGET_BPW"
  --table "$TABLE_MODE"
  --drafter "$DRAFTER_MODE"
  --vision "$VISION_MODE"
  --max-expert-codes "$MAX_EXPERT_CODES"
  --personalize "$PERSONAL_CALIB"
  --work "$WORK_DIR"
  --scratch-dir "$SCRATCH_DIR"
  --max-ram "$MAX_RAM"
  --gpus "$GPUS"
  -y
)
if (( DO_HEAL == 1 )); then
  CONVERT_CMD+=(--heal)
fi

echo "[cmd] convert: ${CONVERT_CMD[*]}" | tee -a "$RUN_LOG"
echo "[cmd] verify : $FITQ_BIN verify $OUT_DIR --json" | tee -a "$RUN_LOG"
if (( RUN_EVAL == 1 )); then
  echo "[cmd] eval   : $FITQ_BIN eval $MODEL_ID $OUT_DIR --suite default_eval=default --suite personal=$PERSONAL_EVAL --gpus $GPUS --max-ram $MAX_RAM --out-dir $OUT_DIR/evals" | tee -a "$RUN_LOG"
fi

if (( DRY_RUN == 1 )); then
  if [[ "$TORCH_CUDA" != "True" ]]; then
    echo "[dry-run] NOTE: torch_cuda=False in /home/alex/work/fitq/.venv — install before live run:" | tee -a "$RUN_LOG"
    echo "          cd /home/alex/work/fitq && uv pip install --python .venv/bin/python -e '.[cuda]'" | tee -a "$RUN_LOG"
  fi
  echo "[dry-run] PASS: preflight checks succeeded (zero GPU/service changes)." | tee -a "$RUN_LOG"
  exit 0
fi

# ---------------------------------------------------------------------------
# LIVE EXECUTION PATH (only reached with --confirm-live and without --dry-run)
# ---------------------------------------------------------------------------
if [[ "$TORCH_CUDA" != "True" ]]; then
  echo "ERROR: torch_cuda=False in $FITQ_BIN environment. Install .[cuda] first." | tee -a "$RUN_LOG" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR" "$SCRATCH_DIR" "$HF_CACHE_DIR"

MON_PID=""
SERVICES_STOPPED=0

cleanup_and_restore() {
  local rc=$?
  echo "[restore] EXIT rc=$rc — stopping watchdog, checking ECC, restoring live serving..." | tee -a "$RUN_LOG"
  if [[ -n "$MON_PID" ]] && kill -0 "$MON_PID" 2>/dev/null; then
    kill "$MON_PID" 2>/dev/null || true
    wait "$MON_PID" 2>/dev/null || true
  fi
  check_ecc_zero "post" || true
  if (( SERVICES_STOPPED == 1 )); then
    sudo systemctl start a100-fan-control.service || true
    sudo systemctl start llm-router.service || true
    sudo systemctl start a100-idle-clock.service || true
    systemctl is-active a100-fan-control.service llm-router.service a100-idle-clock.service | tee -a "$RUN_LOG" || true
  fi
  exit "$rc"
}
trap cleanup_and_restore EXIT

echo "[live] stopping a100-idle-clock.service + llm-router.service + deepseek-hosted..." | tee -a "$RUN_LOG"
SERVICES_STOPPED=1
sudo systemctl stop a100-idle-clock.service llm-router.service
if docker ps --format '{{.Names}}' | grep -qx 'deepseek-hosted'; then
  docker stop deepseek-hosted | tee -a "$RUN_LOG"
fi
sudo /usr/bin/python3 -I -B /usr/local/libexec/a100-idle-clock.py --restore
nvidia-smi --query-gpu=index,memory.used,clocks.current.sm,clocks.current.memory,temperature.gpu,temperature.memory,power.draw --format=csv | tee -a "$RUN_LOG"

# Verify GPUs are completely free before starting
if nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1+0 > 500 { busy=1 } END { exit !busy }'; then
  echo "ERROR: GPUs still show > 500 MiB VRAM in use after stopping llm-router/deepseek-hosted!" | tee -a "$RUN_LOG" >&2
  exit 1
fi

# Background thermal + fan + ECC + RAM + disk monitor (30s interval)
(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    gpu_csv="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,temperature.memory,power.draw,ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits | tr '\n' ';')"
    fan_line="$(journalctl -u a100-fan-control.service -n 1 --no-pager -o cat 2>/dev/null || echo 'no-fan-log')"
    mem_line="$(free -g | awk '/^Mem:/ {printf "ram_used=%sG ram_avail=%sG", $3, $7}')"
    df_line="$(df -h / /data /data2 /dev/shm | awk 'NR>1 {printf "%s:%s(%s) ", $6, $4, $5}')"
    echo "$ts | GPU=[$gpu_csv] | $mem_line | DF=[$df_line] | FAN=$fan_line" >> "$THERMAL_LOG"
    if nvidia-smi --query-gpu=temperature.gpu,temperature.memory,ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits \
       | awk -F', ' '$1 >= 76 || $2 >= 85 || ($3 != "[N/A]" && $3+0 > 0) { found=1 } END { exit !found }'; then
      echo "$ts | ALERT: Thermal or ECC threshold triggered! Check $THERMAL_LOG immediately." | tee -a "$THERMAL_LOG" >&2
    fi
    sleep 30
  done
) &
MON_PID=$!
echo "[live] thermal watchdog PID=$MON_PID -> $THERMAL_LOG" | tee -a "$RUN_LOG"

# Execute resumable conversion
echo "[live] launching fitq convert..." | tee -a "$RUN_LOG"
"${CONVERT_CMD[@]}" 2>&1 | tee -a "$RUN_LOG"

# Ship gate: mandatory verify
echo "[live] running fitq verify..." | tee -a "$RUN_LOG"
"$FITQ_BIN" verify "$OUT_DIR" --json 2>&1 | tee -a "$RUN_LOG"

# Optional dual-suite held-out eval
if (( RUN_EVAL == 1 )); then
  echo "[live] running dual-suite fitq eval..." | tee -a "$RUN_LOG"
  "$FITQ_BIN" eval "$MODEL_ID" "$OUT_DIR" \
    --suite default_eval=default \
    --suite "personal=${PERSONAL_EVAL}" \
    --gpus "$GPUS" \
    --max-ram "$MAX_RAM" \
    --out-dir "$OUT_DIR/evals" 2>&1 | tee -a "$RUN_LOG"
fi

echo "[live] COMPLETE! Verified checkpoint at: $OUT_DIR" | tee -a "$RUN_LOG"
