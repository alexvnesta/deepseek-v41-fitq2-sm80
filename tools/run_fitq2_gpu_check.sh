#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Safe GPU conformance + SM80 microbenchmark runner for _fitq2_C.so on ubuntuserver.local.
#
# MANDATORY HARDWARE GUARDRAILS enforced on the GPU host:
#   1. Pre-run nvidia-smi volatile ECC check across ALL GPUs (MUST be 0/0 CE/UE).
#   2. Free VRAM check on target GPU (refuses loudly if < 4 GiB = 4096 MiB free, rather than
#      OOMing live deepseek-hosted!).
#   3. Explicitly stops a100-idle-clock.service and verifies active HBM clocks (>= 1800 MHz,
#      NOT 756 MHz idle!), with an EXIT trap that ALWAYS restarts a100-idle-clock.service
#      cleanly afterward.
#   4. Runs inside docker run --rm --gpus '"device=<GPU>"' ... vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4.
#   5. Post-run nvidia-smi volatile ECC check across ALL GPUs (MUST remain 0/0).
#
# Usage (on ubuntuserver.local):
#   ./tools/run_fitq2_gpu_check.sh --so /path/to/_fitq2_C.so [options]
#
# Usage (from Mac, syncing worktree to ubuntuserver.local and running there):
#   ./tools/run_fitq2_gpu_check.sh --remote [ubuntuserver.local] --so /remote/path/_fitq2_C.so [options]
#
# Options:
#   --so PATH                Path to built _fitq2_C.so on the GPU host (required)
#   --baseline-so PATH       Optional FITQ 1.0 _fitq_C_best.so for side-by-side comparison
#   --gpu IDX                GPU index (default: 0)
#   --image IMG              Docker image (default: vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4)
#   --mode MODE              all | conformance | bench (default: all)
#   --min-free-mib N         Minimum free VRAM MiB required (default: 4096)
#   --min-hbm-mhz N          Minimum active HBM clock MHz required (default: 1800)
#   --timeout SEC            Timeout per container step in seconds (default: 900)
#   --out-dir DIR            Directory on GPU host for logs + JSON reports
#   --remote [HOST]          Rsync this repo to HOST (default: ubuntuserver.local) and execute there
#   --remote-dir DIR         Remote sync directory (default: /home/alex/dsv41-a100-qual-20261125/work/fitq2-sm80)
#   --stages                 Forward --stages to tests/bench_fitq2_sm80.py (per-stage breakdown)
#   --tune-sweep             Forward --tune-sweep to tests/bench_fitq2_sm80.py (knob grid sweep)
#   --compare PATH           Forward --compare PATH (host or /results/... prior bench_sm80.json)
#   --suite SUITE            Forward --suite all|dsv41|hy41 to tests/bench_fitq2_sm80.py
#   --skip-main              Forward --skip-main to tests/bench_fitq2_sm80.py
#   --skip-general           Forward --skip-general to tests/bench_fitq2_sm80.py
#   --skip-eager             Forward --skip-eager to tests/bench_fitq2_sm80.py
#   --extra-test-args "..."  Extra args forwarded to tests/test_fitq2_conformance.py
#   --extra-bench-args "..." Extra args forwarded to tests/bench_fitq2_sm80.py
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SO_PATH=""
BASELINE_SO=""
GPU_IDX="0"
IMAGE="${IMAGE:-vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4}"
MODE="all"
MIN_FREE_MIB=4096
MIN_HBM_MHZ=1800
TIMEOUT_S=900
OUT_DIR=""
REMOTE_HOST=""
REMOTE_DIR="${REMOTE_DIR:-/home/alex/dsv41-a100-qual-20261125/work/fitq2-sm80}"
EXTRA_TEST_ARGS=""
EXTRA_BENCH_ARGS=""
BENCH_STAGES=0
BENCH_TUNE_SWEEP=0
BENCH_COMPARE=""
BENCH_SUITE=""
BENCH_SKIP_MAIN=0
BENCH_SKIP_GENERAL=0
BENCH_SKIP_EAGER=0

usage() {
  sed -n '2,41p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --so) SO_PATH="${2:?--so requires a path}"; shift 2 ;;
    --baseline-so) BASELINE_SO="${2:?--baseline-so requires a path}"; shift 2 ;;
    --gpu) GPU_IDX="${2:?--gpu requires an index}"; shift 2 ;;
    --image) IMAGE="${2:?--image requires an image}"; shift 2 ;;
    --mode) MODE="${2:?--mode requires all|conformance|bench}"; shift 2 ;;
    --min-free-mib) MIN_FREE_MIB="${2:?--min-free-mib requires MiB}"; shift 2 ;;
    --min-hbm-mhz) MIN_HBM_MHZ="${2:?--min-hbm-mhz requires MHz}"; shift 2 ;;
    --timeout) TIMEOUT_S="${2:?--timeout requires seconds}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?--out-dir requires a dir}"; shift 2 ;;
    --remote)
      if [[ $# -ge 2 && "${2}" != --* ]]; then
        REMOTE_HOST="$2"; shift 2
      else
        REMOTE_HOST="ubuntuserver.local"; shift 1
      fi
      ;;
    --remote-dir) REMOTE_DIR="${2:?--remote-dir requires a dir}"; shift 2 ;;
    --stages) BENCH_STAGES=1; shift 1 ;;
    --tune-sweep) BENCH_TUNE_SWEEP=1; shift 1 ;;
    --compare) BENCH_COMPARE="${2:?--compare requires a JSON path}"; shift 2 ;;
    --suite) BENCH_SUITE="${2:?--suite requires all|dsv41|hy41}"; shift 2 ;;
    --skip-main) BENCH_SKIP_MAIN=1; shift 1 ;;
    --skip-general) BENCH_SKIP_GENERAL=1; shift 1 ;;
    --skip-eager) BENCH_SKIP_EAGER=1; shift 1 ;;
    --extra-test-args) EXTRA_TEST_ARGS="${2:-}"; shift 2 ;;
    --extra-bench-args) EXTRA_BENCH_ARGS="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$MODE" in
  all|conformance|bench) ;;
  *) echo "ERROR: --mode must be all, conformance, or bench (got: $MODE)" >&2; exit 2 ;;
esac

if [[ -z "$SO_PATH" ]]; then
  echo "ERROR: --so /path/to/_fitq2_C.so is required" >&2
  exit 2
fi

# --------------------------------------------------------------------------- Remote delegation mode
if [[ -n "$REMOTE_HOST" ]]; then
  echo "=== Syncing $ROOT -> ${REMOTE_HOST}:${REMOTE_DIR}/src/ ==="
  ssh -o BatchMode=yes "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR/src' '$REMOTE_DIR/results'"
  rsync -a --exclude .git --exclude '__pycache__' --exclude '*.pyc' \
    "$ROOT/" "${REMOTE_HOST}:${REMOTE_DIR}/src/"
  remote_args=(
    --so "$SO_PATH"
    --gpu "$GPU_IDX"
    --image "$IMAGE"
    --mode "$MODE"
    --min-free-mib "$MIN_FREE_MIB"
    --min-hbm-mhz "$MIN_HBM_MHZ"
    --timeout "$TIMEOUT_S"
    --out-dir "${OUT_DIR:-$REMOTE_DIR/results}"
  )
  [[ -n "$BASELINE_SO" ]] && remote_args+=(--baseline-so "$BASELINE_SO")
  [[ "$BENCH_STAGES" -eq 1 ]] && remote_args+=(--stages)
  [[ "$BENCH_TUNE_SWEEP" -eq 1 ]] && remote_args+=(--tune-sweep)
  [[ -n "$BENCH_COMPARE" ]] && remote_args+=(--compare "$BENCH_COMPARE")
  [[ -n "$BENCH_SUITE" ]] && remote_args+=(--suite "$BENCH_SUITE")
  [[ "$BENCH_SKIP_MAIN" -eq 1 ]] && remote_args+=(--skip-main)
  [[ "$BENCH_SKIP_GENERAL" -eq 1 ]] && remote_args+=(--skip-general)
  [[ "$BENCH_SKIP_EAGER" -eq 1 ]] && remote_args+=(--skip-eager)
  [[ -n "$EXTRA_TEST_ARGS" ]] && remote_args+=(--extra-test-args "$EXTRA_TEST_ARGS")
  [[ -n "$EXTRA_BENCH_ARGS" ]] && remote_args+=(--extra-bench-args "$EXTRA_BENCH_ARGS")
  quoted_args="$(printf '%q ' "${remote_args[@]}")"
  exec ssh -o BatchMode=yes "$REMOTE_HOST" \
    "cd '$REMOTE_DIR/src' && bash tools/run_fitq2_gpu_check.sh $quoted_args"
fi

# --------------------------------------------------------------------------- Local GPU host mode
if [[ "$(uname -s)" != "Linux" ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "REFUSED: must run on the Linux GPU host (ubuntuserver.local) or pass --remote ubuntuserver.local" >&2
  exit 2
fi

if [[ ! -f "$SO_PATH" ]]; then
  echo "ERROR: _fitq2_C.so not found at: $SO_PATH" >&2
  exit 2
fi
SO_PATH="$(readlink -f "$SO_PATH")"
SO_DIR="$(dirname "$SO_PATH")"
SO_BASE="$(basename "$SO_PATH")"

BASE_MOUNT=()
BASE_CONTAINER_PATH=""
if [[ -n "$BASELINE_SO" ]]; then
  if [[ ! -f "$BASELINE_SO" ]]; then
    echo "ERROR: --baseline-so not found at: $BASELINE_SO" >&2
    exit 2
  fi
  BASELINE_SO="$(readlink -f "$BASELINE_SO")"
  BASE_MOUNT=(-v "$(dirname "$BASELINE_SO"):/baseline:ro")
  BASE_CONTAINER_PATH="/baseline/$(basename "$BASELINE_SO")"
fi

COMPARE_MOUNT=()
COMPARE_CONTAINER_PATH=""
if [[ -n "$BENCH_COMPARE" ]]; then
  if [[ "$BENCH_COMPARE" == /results/* ]]; then
    COMPARE_CONTAINER_PATH="$BENCH_COMPARE"
  else
    if [[ ! -f "$BENCH_COMPARE" ]]; then
      echo "ERROR: --compare JSON not found at: $BENCH_COMPARE" >&2
      exit 2
    fi
    BENCH_COMPARE="$(readlink -f "$BENCH_COMPARE")"
    COMPARE_MOUNT=(-v "$(dirname "$BENCH_COMPARE"):/compare:ro")
    COMPARE_CONTAINER_PATH="/compare/$(basename "$BENCH_COMPARE")"
  fi
fi

OUT_DIR="${OUT_DIR:-$ROOT/results/fitq2-gpu-check-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(readlink -f "$OUT_DIR")"

CONTAINER_NAME="fitq2-gpu-check-$$"
NEED_RESTART_IDLE_CLOCK=0

say() { echo "$(date -u +%H:%M:%S) [fitq2-gpu-check] $*"; }

# --------------------------------------------------------------------------- Hardware guardrail helpers
check_ecc_zero() {
  local phase="$1"
  local rows bad=0
  rows="$(nvidia-smi --query-gpu=index,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,temperature.gpu --format=csv,noheader,nounits)" || {
    echo "REFUSED ($phase): nvidia-smi ECC query failed" >&2
    return 1
  }
  while IFS=',' read -r idx ce ue temp; do
    idx="$(echo "$idx" | xargs)"
    ce="$(echo "$ce" | xargs)"
    ue="$(echo "$ue" | xargs)"
    temp="$(echo "$temp" | xargs)"
    say "$phase GPU ${idx}: volatile ECC CE/UE=${ce}/${ue}, temp=${temp}C"
    if [[ "$ce" != "0" || "$ue" != "0" ]]; then
      echo "REFUSED ($phase): GPU ${idx} volatile ECC is NOT 0/0 (got ${ce}/${ue})!" >&2
      bad=1
    fi
  done <<< "$rows"
  return "$bad"
}

check_free_vram() {
  local row free_mib used_mib total_mib ds_state apps
  row="$(nvidia-smi -i "$GPU_IDX" --query-gpu=memory.free,memory.used,memory.total --format=csv,noheader,nounits)" || {
    echo "REFUSED: cannot query free VRAM on GPU ${GPU_IDX}" >&2
    return 1
  }
  IFS=',' read -r free_mib used_mib total_mib <<< "$row"
  free_mib="$(echo "$free_mib" | xargs)"
  used_mib="$(echo "$used_mib" | xargs)"
  total_mib="$(echo "$total_mib" | xargs)"
  ds_state="$(systemctl --user is-active deepseek-hosted.service 2>/dev/null || echo unknown)"
  apps="$(nvidia-smi -i "$GPU_IDX" --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';' || true)"
  say "GPU ${GPU_IDX} VRAM: free=${free_mib} MiB / total=${total_mib} MiB (used=${used_mib} MiB; deepseek-hosted=${ds_state}; apps=${apps:-none})"
  if ! [[ "$free_mib" =~ ^[0-9]+$ ]] || (( free_mib < MIN_FREE_MIB )); then
    echo "REFUSED: GPU ${GPU_IDX} has only ${free_mib} MiB free VRAM (< ${MIN_FREE_MIB} MiB = $((MIN_FREE_MIB / 1024)) GiB)!" >&2
    echo "REFUSED: deepseek-hosted (${ds_state}) or another compute process is holding VRAM; refusing to risk OOMing live service." >&2
    return 1
  fi
  return 0
}

verify_active_hbm_clocks() {
  # Verify a100-idle-clock.service is stopped AND live BAR0 HBM clock is active (>= MIN_HBM_MHZ, NOT 756 MHz idle).
  local svc_state
  svc_state="$(systemctl is-active a100-idle-clock.service 2>/dev/null || true)"
  if [[ "$svc_state" == "active" || "$svc_state" == "activating" ]]; then
    echo "REFUSED: a100-idle-clock.service is still '$svc_state'!" >&2
    return 1
  fi

  python3 - "$GPU_IDX" "$MIN_HBM_MHZ" <<'PY'
import json
import os
import re
import subprocess
import sys

gpu_idx = int(sys.argv[1])
min_mhz = int(sys.argv[2])

# 1. Check /var/lib/a100-idle-clock/status.json for idle/faulted latch
status_file = "/var/lib/a100-idle-clock/status.json"
if os.path.isfile(status_file):
    try:
        st = json.loads(open(status_file, encoding="utf-8").read())
        if st.get("hbm_faulted") is True:
            print(f"REFUSED: {status_file} reports hbm_faulted=true! Do NOT run GPU workloads.", file=sys.stderr)
            sys.exit(1)
        if st.get("status") in ("idle_clocks", "hbm_idle"):
            print(f"REFUSED: {status_file} still reports idle state: {st}", file=sys.stderr)
            sys.exit(1)
    except Exception as exc:
        print(f"WARNING: could not parse {status_file}: {exc}", file=sys.stderr)

# 2. Query live HBM clock from ubuntuserver BAR0 helpers (a100-tune.py / hbm_idle_a100 / hbm_mclk_a100)
#    because gpu_unlock BAR0 PLL sets 2133/1890 MHz active vs 756 MHz idle while nvidia-smi shows 1512 MHz VBIOS.
observed_mhz = []
sources_checked = []

def extract_mhz_from_text(txt: str):
    found = []
    # Try JSON first
    try:
        doc = json.loads(txt)
        def walk(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    kl = k.lower()
                    if ("hbm" in kl or "mclk" in kl or "mem" in kl) and "mhz" in kl and isinstance(v, (int, float)):
                        found.append(float(v))
                    elif "ndiv" in kl and isinstance(v, (int, float)) and 20 <= v <= 100:
                        found.append(float(v) * 27.0)
                    else:
                        walk(v)
            elif isinstance(obj, list):
                for it in obj:
                    walk(it)
        walk(doc)
        if found:
            return found
    except Exception:
        pass
    # Regex fallback for CLI output like "2133 MHz", "mclk=2133", "ndiv=79 (2133 MHz)"
    for m in re.finditer(r'(?:hbm|mclk|mem)[^0-9\n]{0,20}(\d{3,4})\s*MHz', txt, re.I):
        found.append(float(m.group(1)))
    if not found:
        for m in re.finditer(r'\bndiv\s*[=:]\s*(\d{2})\b', txt, re.I):
            found.append(int(m.group(1)) * 27.0)
    return found

probe_cmds = [
    (["sudo", "-n", "/usr/local/libexec/a100-tune.py", "--status"], "a100-tune.py --status"),
    (["sudo", "-n", "/usr/local/libexec/hbm_idle_a100", "status"], "hbm_idle_a100 status"),
    (["sudo", "-n", "/usr/local/libexec/hbm_idle_a100", "--status"], "hbm_idle_a100 --status"),
    (["sudo", "-n", "/usr/local/libexec/hbm_mclk_a100", "--status"], "hbm_mclk_a100 --status"),
]
for cmd, label in probe_cmds:
    if not os.path.exists(cmd[2]):
        continue
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        vals = extract_mhz_from_text(combined)
        if res.returncode == 0 and vals:
            observed_mhz.extend(vals)
            sources_checked.append(f"{label}={vals}")
            break
    except Exception:
        continue

# Fallback to /var/lib/a100-tune/status.json + nvidia-smi memory clock if BAR0 helper didn't return direct reading
if not observed_mhz:
    tune_json = "/var/lib/a100-tune/status.json"
    if os.path.isfile(tune_json):
        vals = extract_mhz_from_text(open(tune_json, encoding="utf-8").read())
        if vals:
            observed_mhz.extend(vals)
            sources_checked.append(f"{tune_json}={vals}")

if not observed_mhz:
    res = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=clocks.current.memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    )
    if res.returncode == 0 and res.stdout.strip().isdigit():
        val = float(res.stdout.strip())
        observed_mhz.append(val)
        sources_checked.append(f"nvidia-smi={val}MHz")

if not observed_mhz:
    print("REFUSED: could not verify live HBM clock frequency from BAR0 helpers or nvidia-smi", file=sys.stderr)
    sys.exit(1)

min_obs = min(observed_mhz)
max_obs = max(observed_mhz)
print(f"Verified live HBM clock readback: min={min_obs:.0f} MHz, max={max_obs:.0f} MHz ({'; '.join(sources_checked)})")
if min_obs < min_mhz:
    print(
        f"REFUSED: HBM clock {min_obs:.0f} MHz < required {min_mhz} MHz (756 MHz idle clock risk — "
        "running CUDA kernels at idle HBM triggers uncorrectable HBM DBE / Xid 48)!",
        file=sys.stderr,
    )
    sys.exit(1)
PY
}

cleanup() {
  local rc=$?
  set +e
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER_NAME"; then
    say "Cleanup: stopping leftover container $CONTAINER_NAME"
    docker stop -t 10 "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  if [[ "$NEED_RESTART_IDLE_CLOCK" -eq 1 ]]; then
    say "Cleanup: restarting a100-idle-clock.service..."
    if sudo -n systemctl start a100-idle-clock.service 2>/dev/null || sudo systemctl start a100-idle-clock.service; then
      say "Cleanup: a100-idle-clock.service is now $(systemctl is-active a100-idle-clock.service 2>/dev/null || echo unknown)"
    else
      echo "CRITICAL: failed to restart a100-idle-clock.service — run 'sudo systemctl start a100-idle-clock.service' manually!" >&2
      rc=99
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

# --------------------------------------------------------------------------- Execute Guardrails
say "=== [1/5] Pre-run volatile ECC check (0/0 required across all GPUs) ==="
check_ecc_zero "PRE" || exit 2

say "=== [2/5] Free VRAM check on GPU ${GPU_IDX} (>= ${MIN_FREE_MIB} MiB required) ==="
check_free_vram || exit 3

say "=== [3/5] Stopping a100-idle-clock.service & verifying active HBM clocks (>= ${MIN_HBM_MHZ} MHz) ==="
if systemctl list-unit-files a100-idle-clock.service 2>/dev/null | grep -q "a100-idle-clock.service"; then
  NEED_RESTART_IDLE_CLOCK=1
  if ! (sudo -n systemctl stop a100-idle-clock.service 2>/dev/null || sudo systemctl stop a100-idle-clock.service); then
    echo "REFUSED: failed to stop a100-idle-clock.service (need passwordless sudo or interactive TTY)" >&2
    exit 4
  fi
  # Give a100-idle-clock.py SIGTERM handler a moment to finish stepped PLL wake to 2133 MHz
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    st="$(systemctl is-active a100-idle-clock.service 2>/dev/null || true)"
    [[ "$st" != "active" && "$st" != "deactivating" ]] && break
    sleep 0.5
  done
  say "a100-idle-clock.service state: $(systemctl is-active a100-idle-clock.service 2>/dev/null || true)"
else
  say "WARNING: a100-idle-clock.service unit not found on this host; still verifying HBM clock >= ${MIN_HBM_MHZ} MHz"
fi

verify_active_hbm_clocks || exit 4

# --------------------------------------------------------------------------- Run Container Checks
run_in_container() {
  local label="$1"
  local cmd="$2"
  local log_file="$OUT_DIR/${label}.log"
  say "=== [4/5] Running ${label} on GPU ${GPU_IDX} in ${IMAGE} (timeout ${TIMEOUT_S}s) ==="
  docker run --rm --name "$CONTAINER_NAME" \
    --gpus "\"device=${GPU_IDX}\"" \
    --ipc=host \
    --ulimit memlock=-1:-1 \
    --stop-timeout=20 \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_NO_USAGE_STATS=1 \
    -e DO_NOT_TRACK=1 \
    -e FITQ2_SO="/out/${SO_BASE}" \
    -v "${ROOT}:/src:ro" \
    -v "${SO_DIR}:/out:ro" \
    -v "${OUT_DIR}:/results" \
    ${BASE_MOUNT[@]+"${BASE_MOUNT[@]}"} \
    ${COMPARE_MOUNT[@]+"${COMPARE_MOUNT[@]}"} \
    --entrypoint timeout \
    "$IMAGE" \
    -k 15 "$TIMEOUT_S" bash -c "cd /src && ${cmd}" 2>&1 | tee "$log_file"
  return "${PIPESTATUS[0]}"
}

STEP_RC=0
if [[ "$MODE" == "all" || "$MODE" == "conformance" ]]; then
  run_in_container "conformance" \
    "python3 tests/test_fitq2_conformance.py --so '/out/${SO_BASE}' --json /results/conformance.json ${EXTRA_TEST_ARGS}" \
    || STEP_RC=$?
fi

if [[ "$STEP_RC" -eq 0 && ("$MODE" == "all" || "$MODE" == "bench") ]]; then
  BENCH_FLAGS=()
  [[ -n "$BASE_CONTAINER_PATH" ]] && BENCH_FLAGS+=(--baseline-so "$BASE_CONTAINER_PATH")
  [[ "$BENCH_STAGES" -eq 1 ]] && BENCH_FLAGS+=(--stages)
  [[ "$BENCH_TUNE_SWEEP" -eq 1 ]] && BENCH_FLAGS+=(--tune-sweep)
  [[ -n "$COMPARE_CONTAINER_PATH" ]] && BENCH_FLAGS+=(--compare "$COMPARE_CONTAINER_PATH")
  [[ -n "$BENCH_SUITE" ]] && BENCH_FLAGS+=(--suite "$BENCH_SUITE")
  [[ "$BENCH_SKIP_MAIN" -eq 1 ]] && BENCH_FLAGS+=(--skip-main)
  [[ "$BENCH_SKIP_GENERAL" -eq 1 ]] && BENCH_FLAGS+=(--skip-general)
  [[ "$BENCH_SKIP_EAGER" -eq 1 ]] && BENCH_FLAGS+=(--skip-eager)
  BENCH_FLAG_STR=""
  if [[ ${#BENCH_FLAGS[@]} -gt 0 ]]; then
    BENCH_FLAG_STR="$(printf '%q ' "${BENCH_FLAGS[@]}")"
  fi
  run_in_container "bench" \
    "python3 tests/bench_fitq2_sm80.py --so '/out/${SO_BASE}' ${BENCH_FLAG_STR} --json /results/bench_sm80.json ${EXTRA_BENCH_ARGS}" \
    || STEP_RC=$?
fi

say "=== [5/5] Post-run volatile ECC check (0/0 required across all GPUs) ==="
ECC_POST_RC=0
check_ecc_zero "POST" || ECC_POST_RC=5

if [[ "$ECC_POST_RC" -ne 0 ]]; then
  echo "FAIL: post-run volatile ECC check detected errors!" >&2
  exit "$ECC_POST_RC"
fi
if [[ "$STEP_RC" -ne 0 ]]; then
  echo "FAIL: GPU check step exited with status ${STEP_RC} (see logs in ${OUT_DIR})" >&2
  exit "$STEP_RC"
fi

say "ALL CHECKS PASSED (0/0 volatile ECC before & after; reports in ${OUT_DIR})"
exit 0
