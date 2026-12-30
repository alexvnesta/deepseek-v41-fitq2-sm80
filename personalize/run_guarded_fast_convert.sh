#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
# Guarded 2-GPU fast HF-guided FITQ 2.0 conversion wrapper for DeepSeek-V4.1-Flash-1214.
# Uses precomputed veau Stage-1 H_out + HF-blended/vision-floor width map + --table exact
# (skips Stage-1 sensitivity, Stage-1 H_out, and 200B Engram trellis encoding).
set -euo pipefail

OUT_DIR="${1:?Usage: $0 <OUT_DIR> <WIDTH_MAP> <WORK_DIR> <SCRATCH_DIR> <LOG_FILE>}"
WIDTH_MAP="${2:?Missing WIDTH_MAP}"
WORK_DIR="${3:?Missing WORK_DIR}"
SCRATCH_DIR="${4:?Missing SCRATCH_DIR}"
LOG_FILE="${5:?Missing LOG_FILE}"

MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-/data/hf_cache/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522}"
HOUT_DIR="${HOUT_DIR:-/home/alex/work/fitq/hf_stats/veau_dsv41_hout_compat}"
MODEL_SETTINGS="${MODEL_SETTINGS:-/home/alex/work/fitq/hf_stats/deepseek_v41_veau_hout.json}"
FITQ_BIN="${FITQ_BIN:-/home/alex/work/fitq/.venv/bin/fitq}"
LOCK_FILE="${LOCK_FILE:-/home/alex/strata-deepseek-test-20261024/experiment.lock}"
GPUS="${GPUS:-0,1}"
MAX_RAM="${MAX_RAM:-112G}"
HEAD_MODE="${HEAD_MODE:-int8}"
TABLE_MODE="${TABLE_MODE:-int8}"
DRAFTER_MODE="${DRAFTER_MODE:-omit}"
DOMAIN_WEIGHTS="${DOMAIN_WEIGHTS:-code=0.22,agentic=0.22,stem=0.20,structured=0.12,chat=0.10,raw_anchor=0.08,multilingual=0.06}"

mkdir -p "$(dirname "$OUT_DIR")" "$(dirname "$LOG_FILE")" "$WORK_DIR" "$SCRATCH_DIR"

[ -f "$MODEL_SNAPSHOT/config.json" ] || { echo "REFUSED: missing $MODEL_SNAPSHOT/config.json" >&2; exit 2; }
[ -f "$WIDTH_MAP" ] || { echo "REFUSED: missing $WIDTH_MAP" >&2; exit 2; }
[ -f "$HOUT_DIR/layer039.pt" ] || { echo "REFUSED: missing $HOUT_DIR/layer039.pt" >&2; exit 2; }
systemctl is-active --quiet a100-fan-control.service || { echo "REFUSED: a100-fan-control.service not active" >&2; exit 2; }

exec 9>"$LOCK_FILE"
flock --nonblock 9 || { echo "REFUSED: could not acquire $LOCK_FILE" >&2; exit 2; }

{
  echo "=== GUARDED FAST CONVERT START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  echo "MODEL_SNAPSHOT=$MODEL_SNAPSHOT"
  echo "OUT_DIR=$OUT_DIR"
  echo "WIDTH_MAP=$WIDTH_MAP"
  echo "HOUT_DIR=$HOUT_DIR"
  echo "WORK_DIR=$WORK_DIR"
  echo "SCRATCH_DIR=$SCRATCH_DIR"
  echo "GPUS=$GPUS MAX_RAM=$MAX_RAM HEAD_MODE=$HEAD_MODE TABLE_MODE=$TABLE_MODE DRAFTER_MODE=$DRAFTER_MODE"
  nvidia-smi --query-gpu=index,temperature.gpu,clocks.mem,memory.used,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv
  df -h / /data /data2
} | tee -a "$LOG_FILE"

# Check zero uncorrected ECC before starting
UE=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
if [ "$UE" -ne 0 ]; then
  echo "REFUSED: non-zero uncorrected ECC errors ($UE)" | tee -a "$LOG_FILE"
  exit 3
fi

WATCHDOG_PID=""
CHILD_PID=""
cleanup() {
  if [ -n "$WATCHDOG_PID" ]; then
    kill "$WATCHDOG_PID" 2>/dev/null || true
    wait "$WATCHDOG_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# 30-second thermal / ECC / fan / disk watchdog
(
  while true; do
    sleep 30
    if ! systemctl is-active --quiet a100-fan-control.service; then
      echo "[WATCHDOG $(date -u +%H:%M:%SZ)] ABORT: a100-fan-control stopped!" >> "$LOG_FILE"
      [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null || true
      exit 1
    fi
    TMAX=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | awk 'BEGIN{m=0} {if($1+0>m) m=$1+0} END{print int(m)}')
    UE_NOW=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
    CE_NOW=$(nvidia-smi --query-gpu=ecc.errors.corrected.volatile.total --format=csv,noheader,nounits | awk '{s+=$1} END{print s+0}')
    ROOT_FREE=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
    if [ "$UE_NOW" -gt 0 ]; then
      echo "[WATCHDOG $(date -u +%H:%M:%SZ)] ABORT: uncorrected ECC=$UE_NOW" >> "$LOG_FILE"
      [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null || true
      exit 1
    fi
    if [ "$TMAX" -ge 86 ]; then
      echo "[WATCHDOG $(date -u +%H:%M:%SZ)] ABORT: GPU temp=${TMAX}C >= 86C" >> "$LOG_FILE"
      [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null || true
      exit 1
    fi
    if [ "$ROOT_FREE" -lt 25 ]; then
      echo "[WATCHDOG $(date -u +%H:%M:%SZ)] ABORT: root free=${ROOT_FREE}G < 25G" >> "$LOG_FILE"
      [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null || true
      exit 1
    fi
    if [ $(( $(date +%s) % 300 )) -lt 30 ]; then
      echo "[WATCHDOG $(date -u +%H:%M:%SZ)] OK Tmax=${TMAX}C CE=${CE_NOW} UE=${UE_NOW} root_free=${ROOT_FREE}G" >> "$LOG_FILE"
    fi
  done
) &
WATCHDOG_PID=$!

export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin:$PATH"
export HF_HOME=/data/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1

"$FITQ_BIN" convert \
  "$MODEL_SNAPSHOT" \
  "$OUT_DIR" \
  --width-map "$WIDTH_MAP" \
  --hout "$HOUT_DIR" \
  --model-settings "$MODEL_SETTINGS" \
  --work "$WORK_DIR" \
  --scratch-dir "$SCRATCH_DIR" \
  --table "$TABLE_MODE" \
  --drafter "$DRAFTER_MODE" \
  --vision exact \
  --head "$HEAD_MODE" \
  --coverage none \
  --domain-weights "$DOMAIN_WEIGHTS" \
  --gpus "$GPUS" \
  --max-ram "$MAX_RAM" \
  -y >> "$LOG_FILE" 2>&1 &
CHILD_PID=$!

set +e
wait "$CHILD_PID"
RC=$?
set -e

echo "=== GUARDED FAST CONVERT END $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$RC ===" | tee -a "$LOG_FILE"
nvidia-smi --query-gpu=index,temperature.gpu,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv | tee -a "$LOG_FILE"
df -h / /data /data2 | tee -a "$LOG_FILE"
exit "$RC"
