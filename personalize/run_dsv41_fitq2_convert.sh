#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Guarded, resumable end-to-end personalized FITQ 2.0 conversion script for
# deepseek-ai/DeepSeek-V4.1-Flash-1214 on ubuntuserver.local (dual A100 80GB PCIe).
#
# Incorporates ALL P0/P1 findings from docs/audits/SERVING_INTEGRATION_AUDIT.md:
#   - P0-1: Default --table fq6 (149.0 GB packedrow Engram, ~305.2 GB total on /data2,
#           ~81% hot in 112.4 GiB Linux page cache). Explicit --table exact warns loudly
#           (writes 393.23 GB BF16, ~549.5 GB total, 3.26x RAM oversubscription) and
#           requires >= 600 GB free on /data2 instead of 400 GB.
#   - P0-2: Live TP=2 serving adds ~+3.11 GiB/GPU above fitq plan. Default --profile
#           dspark-1p95 sets --bpw 1.95 --drafter fq6 (74.55-75.53 GiB/GPU -> 2.9M-4.0M
#           NVFP4 KV tokens). Alternate --profile nodspark-2p10 sets --bpw 2.10
#           --drafter omit (75.34-76.33 GiB/GPU -> 2.2M-3.3M NVFP4 KV tokens).
#   - P0-3: Default --vision exact (~0.88 GB BF16 on disk, 0 B GPU VRAM via CPU offload;
#           avoids uninitialized ViT weights in current vLLM deepseek_v4_vl.py).
#   - P1-4: Default --max-expert-codes 3 (preserves within-layer personalization and
#           avoids -20.4% quality penalty) passed identically to fitq plan & fitq convert.
#   - P0-6: Acquires exclusive flock on /home/alex/strata-deepseek-test-20261024/experiment.lock
#           (verified live lock checked by deepseek-hosted.service & deepseek_autorecover.py),
#           stops/restores deepseek-hosted.service via systemctl --user + llm-router.service
#           + a100-idle-clock.service, verifies live BAR0 HBM clocks >= 1800 MHz and
#           hbm_faulted==false before GPU launch, traps EXIT INT TERM with set +e, and
#           gates live service restart on clean post-run volatile ECC (0/0 CE/UE).
#   - P1-5: Active background watchdog sends SIGTERM to fitq convert if UE>0, CE>0,
#           remapped rows increase, a100-fan-control.service dies, GPU core >= 82 C
#           (or HBM >= 88 C), or any mount (/, /data, /data2) drops < 30 GB free.
#   - P2-2: Uses df -PB1 / 1000000000 (exact decimal GB matching fitq plan).
#
# 3-Drive Zero-Deletion Layout (full crash-resumability, NO --low-disk-noresume):
#   - HF_HOME      : /data/hf_cache                          (/data 2TB HDD; 510.3 GB source)
#   - --work       : /home/alex/work/fitq2_convert_work/<p>  (/ 990 PRO NVMe; 539.0 GB scratch)
#   - --scratch-dir: /home/alex/work/fitq2_convert_scratch/<p> (/ 990 PRO NVMe)
#   - OUT          : /data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-<bpw>bpw-<profile>-personal
#
# Usage:
#   # Safe CPU-only preflight (NEVER touches GPUs, locks, or live services):
#   bash personalize/run_dsv41_fitq2_convert.sh --dry-run --profile dspark-1p95
#   bash personalize/run_dsv41_fitq2_convert.sh --dry-run --profile nodspark-2p10
#
#   # Live conversion (requires explicit --confirm-live, run inside tmux after Alex approval):
#   bash personalize/run_dsv41_fitq2_convert.sh --confirm-live --profile dspark-1p95
set -euo pipefail

MODEL_ID="deepseek-ai/DeepSeek-V4.1-Flash-1214"
PROFILE="dspark-1p95"
BUDGET_OVERRIDE=""
DRAFTER_OVERRIDE=""
TABLE_MODE="fq6"
VISION_MODE="exact"
MAX_EXPERT_CODES="3"
MAX_RAM="112G"
GPUS="0,1"
MIN_HBM_MHZ=1800
DO_HEAL=1
RUN_EVAL=0
DRY_RUN=0
CONFIRM_LIVE=0
SENSITIVITY_DIR=""
HOUT_DIR=""
MODEL_SETTINGS=""
MTP_CODE=""
FAST_CONVERSION=0
USE_PERSONALIZE=1
COVERAGE_MODE=""

FITQ_BIN="${FITQ_BIN:-/home/alex/work/fitq/.venv/bin/fitq}"
HF_CACHE_DIR="${HF_HOME:-/data/hf_cache}"
PERSONAL_CALIB="/home/alex/work/fitq/personal/personal_calib.jsonl"
PERSONAL_EVAL="/home/alex/work/fitq/personal/personal_eval.jsonl"
EXPERIMENT_LOCK="/home/alex/strata-deepseek-test-20261024/experiment.lock"
# Computer-use preservation gate (docs/audits/COMPUTER_USE_PRESERVATION.md). fitq calibration is text-only
# and routes calibration tokens with ffn.gate.bias only (never bias_vl), so vision/computer-use quality is
# NOT covered by fitq verify/eval or by the --heal general guard. The new build must be served and pass
# tests/eval_computer_use.py gate against this baseline before it replaces production.
CU_BASELINE="/data/fitq2_real_test/computer_use_eval/baseline_modcall_v2.json"
# Routed-expert width floor (fitq --role-widths experts=...). Text-only calibration starves experts that text
# rarely routes to but image tokens (routed with ffn.gate.bias_vl) still use; a floor bounds that damage.
# Budget-neutral: fitq re-balances within --bpw (dry-run: text_gpu_vram_gib 128.297 with and without).
EXPERT_FLOOR="fq1p5"
CU_EVAL_PY="${CU_EVAL_PY:-/home/alex/work/fitq_cu_audit/eval_computer_use.py}"
CU_DATA_DIR="/data/fitq2_real_test/computer_use_eval/screenspot_v2_subset"
WORK_DIR=""
SCRATCH_DIR=""
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: run_dsv41_fitq2_convert.sh [options]
  --profile NAME           Serving VRAM profile (default: dspark-1p95):
                             dspark-1p95   : --bpw 1.95 --drafter fq6  (74.6-75.5 GiB/GPU, 2.9M-4.0M KV)
                             nodspark-2p10 : --bpw 2.10 --drafter omit (75.3-76.3 GiB/GPU, 2.2M-3.3M KV)
  --model ID_OR_PATH       Base HF model ID or local dir (default: deepseek-ai/DeepSeek-V4.1-Flash-1214)
  --budget BPW             Override profile target trunk bits-per-weight (alias: --bpw)
  --bpw BPW                Alias for --budget
  --table MODE             Host table storage: fq6 (default, 149 GB) | int8 | exact (393 GB BF16!)
  --drafter MODE           Override profile MTP drafter storage: fq6 | fq5 | fq4 | int8 | exact | omit
  --vision MODE            Vision tower storage: exact (default, 0 B GPU VRAM w/ offload) | fq6 | ...
  --max-expert-codes N     MoE max distinct expert codes/layer: 3 (default) | 2 | 1 | 0
  --personalize FILE       Personal calib JSONL (default: /home/alex/work/fitq/personal/personal_calib.jsonl)
  --eval-personal FILE     Disjoint personal eval JSONL (default: /home/alex/work/fitq/personal/personal_eval.jsonl)
  --hf-home DIR            HF_HOME directory (default: /data/hf_cache)
  --work DIR               Resumable FITQ work dir on NVMe (default: /home/alex/work/fitq2_convert_work/<profile>)
  --scratch-dir DIR        Ephemeral spill/carry scratch dir (default: /home/alex/work/fitq2_convert_scratch/<profile>)
  --out DIR                Final FITQ 2.0 output dir (default: /data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-<bpw>bpw-<profile>-personal)
  --lock-file FILE         Exclusive GPU flock path (default: /home/alex/strata-deepseek-test-20261024/experiment.lock)
  --min-hbm-mhz N          Minimum live BAR0 HBM clock MHz required before GPU launch (default: 1800)
  --max-ram SIZE           Host RAM ceiling (default: 112G)
  --gpus IDS               GPU IDs (default: 0,1)
  --no-heal                Skip integrated +0 B post-quantization healing (heal is ON by default)
  --expert-floor CODE      Minimum routed-expert width via fitq --role-widths experts=CODE..fq6
                           (default: fq1p5; budget-neutral, VRAM unchanged; 'none' disables).
                           Computer-use preservation: see docs/audits/COMPUTER_USE_PRESERVATION.md
  --cu-baseline FILE       Computer-use eval baseline JSON for the post-serve ship gate
                           (default: /data/fitq2_real_test/computer_use_eval/baseline_modcall_v2.json;
                           see docs/audits/COMPUTER_USE_PRESERVATION.md)
  --run-eval               Run single-pass dual-suite fitq eval after verified conversion
  --dry-run                CPU-only preflight check (zero GPU/lock/service impact)
  --confirm-live           Required safety latch to stop live serving and run GPU conversion
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:?--profile requires dspark-1p95 or nodspark-2p10}"; shift 2 ;;
    --model) MODEL_ID="${2:?--model requires a value}"; shift 2 ;;
    --budget|--bpw) BUDGET_OVERRIDE="${2:?--bpw requires a value}"; shift 2 ;;
    --table) TABLE_MODE="${2:?--table requires a value}"; shift 2 ;;
    --drafter|--mtp) DRAFTER_OVERRIDE="${2:?--drafter requires a value}"; shift 2 ;;
    --vision) VISION_MODE="${2:?--vision requires a value}"; shift 2 ;;
    --max-expert-codes) MAX_EXPERT_CODES="${2:?--max-expert-codes requires a value}"; shift 2 ;;
    --personalize) PERSONAL_CALIB="${2:?--personalize requires a file}"; shift 2 ;;
    --eval-personal) PERSONAL_EVAL="${2:?--eval-personal requires a file}"; shift 2 ;;
    --hf-home) HF_CACHE_DIR="${2:?--hf-home requires a dir}"; shift 2 ;;
    --work) WORK_DIR="${2:?--work requires a dir}"; shift 2 ;;
    --scratch-dir) SCRATCH_DIR="${2:?--scratch-dir requires a dir}"; shift 2 ;;
    --out) OUT_DIR="${2:?--out requires a dir}"; shift 2 ;;
    --lock-file) EXPERIMENT_LOCK="${2:?--lock-file requires a path}"; shift 2 ;;
    --min-hbm-mhz) MIN_HBM_MHZ="${2:?--min-hbm-mhz requires MHz}"; shift 2 ;;
    --max-ram) MAX_RAM="${2:?--max-ram requires a size}"; shift 2 ;;
    --gpus) GPUS="${2:?--gpus requires IDs}"; shift 2 ;;
    --no-heal) DO_HEAL=0; shift ;;
    --no-personalize) USE_PERSONALIZE=0; shift ;;
    --sensitivity) SENSITIVITY_DIR="${2:?--sensitivity requires a dir}"; shift 2 ;;
    --hout) HOUT_DIR="${2:?--hout requires a dir}"; shift 2 ;;
    --model-settings) MODEL_SETTINGS="${2:?--model-settings requires a file}"; shift 2 ;;
    --mtp-code) MTP_CODE="${2:?--mtp-code requires a code}"; shift 2 ;;
    --fast-conversion) FAST_CONVERSION=1; shift ;;
    --coverage) COVERAGE_MODE="${2:?--coverage requires a value}"; shift 2 ;;
    --expert-floor) EXPERT_FLOOR="${2:?--expert-floor requires a code or none}"; shift 2 ;;
    --cu-baseline) CU_BASELINE="${2:?--cu-baseline requires a file}"; shift 2 ;;
    --run-eval) RUN_EVAL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --confirm-live) CONFIRM_LIVE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PROFILE" in
  dspark-1p95)
    BUDGET_BPW="1.95"
    DRAFTER_MODE="fq6"
    ;;
  dspark-2p10)
    BUDGET_BPW="2.10"
    DRAFTER_MODE="exact"
    ;;
  dspark-2p17-fq2)
    BUDGET_BPW="2.17"
    DRAFTER_MODE="fq4"
    MTP_CODE="${MTP_CODE:-fq2}"
    ;;
  nodspark-2p10)
    BUDGET_BPW="2.10"
    DRAFTER_MODE="omit"
    ;;
  *)
    echo "ERROR: unsupported --profile '$PROFILE' (expected: dspark-1p95 | dspark-2p10 | dspark-2p17-fq2 | nodspark-2p10)" >&2
    exit 2
    ;;
esac

if [[ -n "$BUDGET_OVERRIDE" ]]; then
  BUDGET_BPW="$BUDGET_OVERRIDE"
fi
if [[ -n "$DRAFTER_OVERRIDE" ]]; then
  DRAFTER_MODE="$DRAFTER_OVERRIDE"
fi

# Expand --expert-floor CODE into the allowed routed-expert ladder CODE..fq6 for fitq --role-widths.
EXPERT_LADDER=(fq0p5 fq0p75 fq1 fq1p25 fq1p5 fq1p75 fq2 fq2p5 fq3 fq3p5 fq4 fq4p5 fq5 fq5p5 fq6)
EXPERT_ROLE_WIDTHS=""
if [[ "$EXPERT_FLOOR" != "none" ]]; then
  _found=0; _ws=()
  for _w in "${EXPERT_LADDER[@]}"; do
    [[ "$_w" == "$EXPERT_FLOOR" ]] && _found=1
    (( _found == 1 )) && _ws+=("$_w")
  done
  if (( _found == 0 )); then
    echo "ERROR: --expert-floor must be one of ${EXPERT_LADDER[*]} or none (got '$EXPERT_FLOOR')" >&2
    exit 2
  fi
  EXPERT_ROLE_WIDTHS="experts=$(IFS=,; echo "${_ws[*]}")"
fi

if [[ -z "$WORK_DIR" ]]; then
  WORK_DIR="/home/alex/work/fitq2_convert_work/${PROFILE}"
fi
if [[ -z "$SCRATCH_DIR" ]]; then
  SCRATCH_DIR="/home/alex/work/fitq2_convert_scratch/${PROFILE}"
fi
if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="/data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-${BUDGET_BPW}bpw-${PROFILE}-personal"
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
RUN_LOG="$LOG_DIR/dsv41_fitq2_${PROFILE}_${BUDGET_BPW}bpw_${TS}.log"
THERMAL_LOG="$LOG_DIR/dsv41_thermal_${PROFILE}_${TS}.log"
WATCHDOG_ABORT_FILE="$LOG_DIR/.watchdog_abort_${TS}"

ECC_BASELINE_REMAP=""

check_ecc_zero() {
  local label="$1"
  local ecc_out
  ecc_out="$(nvidia-smi --query-gpu=index,uuid,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.correctable,remapped_rows.uncorrectable --format=csv,noheader,nounits)" || {
    echo "ERROR: nvidia-smi ECC query failed (${label})!" | tee -a "$RUN_LOG" >&2
    return 1
  }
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

avail_decimal_gb() {
  local path="$1"
  local probe="$path"
  while [[ ! -e "$probe" && "$probe" != "/" ]]; do
    probe="$(dirname "$probe")"
  done
  df -PB1 "$probe" | awk 'NR==2 {printf "%d", int($4 / 1000000000)}'
}

check_disk_gb() {
  local path="$1"
  local min_gb="$2"
  local label="$3"
  local probe="$path"
  while [[ ! -e "$probe" && "$probe" != "/" ]]; do
    probe="$(dirname "$probe")"
  done
  local avail_b avail_gb mnt
  avail_b="$(df -PB1 "$probe" | awk 'NR==2 {print $4}')"
  avail_gb="$(( avail_b / 1000000000 ))"
  mnt="$(df -PB1 "$probe" | awk 'NR==2 {print $6}')"
  echo "[disk:${label}] path=$path mount=$mnt avail=${avail_gb} GB decimal (min=${min_gb} GB)" | tee -a "$RUN_LOG"
  if (( avail_gb < min_gb )); then
    echo "ERROR: insufficient free disk for ${label} on ${mnt} (${avail_gb} GB < ${min_gb} GB)" | tee -a "$RUN_LOG" >&2
    return 1
  fi
}

verify_active_hbm_clocks() {
  local require_stopped="${1:-1}"
  local svc_state
  svc_state="$(systemctl is-active a100-idle-clock.service 2>/dev/null || true)"
  if (( require_stopped == 1 )) && [[ "$svc_state" == "active" || "$svc_state" == "activating" ]]; then
    echo "REFUSED: a100-idle-clock.service is still '${svc_state}'!" | tee -a "$RUN_LOG" >&2
    return 1
  fi

  python3 - "$GPUS" "$MIN_HBM_MHZ" "$require_stopped" <<'PY' 2>&1 | tee -a "$RUN_LOG"
import json
import os
import re
import subprocess
import sys

gpu_ids = [int(x.strip()) for x in sys.argv[1].split(",") if x.strip().isdigit()]
min_mhz = int(sys.argv[2])
require_stopped = int(sys.argv[3]) == 1

# 1. Check /var/lib/a100-idle-clock/status.json for hbm_faulted or idle state (root-only file)
status_file = "/var/lib/a100-idle-clock/status.json"
status_txt = None
try:
    if os.path.isfile(status_file) and os.access(status_file, os.R_OK):
        status_txt = open(status_file, encoding="utf-8").read()
    else:
        res = subprocess.run(
            ["sudo", "-n", "/bin/cat", status_file],
            capture_output=True, text=True, timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            status_txt = res.stdout
except Exception as exc:
    print(f"[hbm] WARNING: could not read {status_file}: {exc}", file=sys.stderr)

if status_txt:
    try:
        st = json.loads(status_txt)
        print(
            "[hbm] status.json: status=%s hbm_mhz=%s hbm_is_idle=%s hbm_faulted=%s"
            % (st.get("status"), st.get("hbm_mhz"), st.get("hbm_is_idle"), st.get("hbm_faulted"))
        )
        if st.get("hbm_faulted") is True:
            print(f"REFUSED: {status_file} reports hbm_faulted=true! Do NOT run GPU workloads.", file=sys.stderr)
            sys.exit(1)
        if require_stopped and (st.get("hbm_is_idle") is True or st.get("status") in ("idle_clocks", "hbm_idle")):
            print(f"REFUSED: {status_file} still reports idle HBM state: {st}", file=sys.stderr)
            sys.exit(1)
    except Exception as exc:
        print(f"[hbm] WARNING: could not parse {status_file}: {exc}", file=sys.stderr)

# 2. Query live BAR0 HBM clocks from a100-tune.py --status (covers gpu_unlock 2133 MHz vs 756 MHz idle)
observed_mhz = []
sources_checked = []

res = subprocess.run(
    ["sudo", "-n", "/usr/bin/python3", "-I", "-B", "/usr/local/libexec/a100-tune.py", "--status"],
    capture_output=True, text=True, timeout=10,
)
if res.returncode == 0 and res.stdout.strip():
    try:
        doc = json.loads(res.stdout)
        gpus = doc.get("gpus", [])
        for g in gpus:
            idx = g.get("index")
            if gpu_ids and idx not in gpu_ids:
                continue
            bar0 = g.get("bar0", {}) or {}
            mhz = bar0.get("mhz")
            ndiv = bar0.get("ndiv")
            uniform_pll = bar0.get("uniform_pll")
            ce = g.get("volatile_ce", 0)
            ue = g.get("volatile_ue", 0)
            eff_mhz = float(mhz) if isinstance(mhz, (int, float)) else (float(ndiv) * 27.0 if isinstance(ndiv, (int, float)) else None)
            if eff_mhz is not None:
                observed_mhz.append(eff_mhz)
                sources_checked.append(f"gpu{idx}:bar0={eff_mhz:.0f}MHz(ndiv={ndiv},uniform_pll={uniform_pll},ecc={ce}/{ue})")
            if uniform_pll is False:
                print(f"REFUSED: GPU {idx} BAR0 uniform_pll=False!", file=sys.stderr)
                sys.exit(1)
            if (isinstance(ce, (int, float)) and ce > 0) or (isinstance(ue, (int, float)) and ue > 0):
                print(f"REFUSED: GPU {idx} a100-tune reports volatile ECC {ce}/{ue}!", file=sys.stderr)
                sys.exit(1)
    except Exception as exc:
        print(f"[hbm] WARNING: failed parsing a100-tune.py --status JSON: {exc}", file=sys.stderr)

# Fallback BAR0 / nvidia-smi probes if a100-tune.py wasn't available
if not observed_mhz:
    def extract_mhz(txt: str):
        found = []
        for m in re.finditer(r'(?:hbm|mclk|mem)[^0-9\n]{0,20}(\d{3,4})\s*MHz', txt, re.I):
            found.append(float(m.group(1)))
        if not found:
            for m in re.finditer(r'\bndiv\s*[=:]\s*(\d{2})\b', txt, re.I):
                found.append(int(m.group(1)) * 27.0)
        return found

    for cmd, label in (
        (["sudo", "-n", "/usr/local/libexec/hbm_idle_a100", "status"], "hbm_idle_a100"),
        (["sudo", "-n", "/usr/local/libexec/hbm_mclk_a100", "--status"], "hbm_mclk_a100"),
    ):
        if not os.path.exists(cmd[2]):
            continue
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        vals = extract_mhz((r.stdout or "") + "\n" + (r.stderr or ""))
        if r.returncode == 0 and vals:
            observed_mhz.extend(vals)
            sources_checked.append(f"{label}={vals}")
            break

if not observed_mhz:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,clocks.current.memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    )
    if r.returncode == 0:
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                if not gpu_ids or int(parts[0]) in gpu_ids:
                    observed_mhz.append(float(parts[1]))
                    sources_checked.append(f"gpu{parts[0]}:nvidia-smi={parts[1]}MHz")

if not observed_mhz:
    print("REFUSED: could not verify live HBM clock frequency from BAR0 helpers or nvidia-smi", file=sys.stderr)
    sys.exit(1)

min_obs = min(observed_mhz)
max_obs = max(observed_mhz)
if min_obs < min_mhz:
    if require_stopped:
        print(f"[hbm] live readback: min={min_obs:.0f} MHz, max={max_obs:.0f} MHz ({'; '.join(sources_checked)})")
        print(
            f"REFUSED: HBM clock {min_obs:.0f} MHz < required {min_mhz} MHz "
            "(756 MHz idle clock risk — running CUDA kernels at idle HBM triggers Xid 48 / DBE)!",
            file=sys.stderr,
        )
        sys.exit(1)
    else:
        print(
            f"[hbm] INFO (dry-run): GPUs currently at {min_obs:.0f} MHz idle clock ({'; '.join(sources_checked)}); "
            f"live mode stops a100-idle-clock.service, restores 2133 MHz, and enforces >= {min_mhz} MHz."
        )
else:
    print(f"[hbm] PASS live readback: min={min_obs:.0f} MHz, max={max_obs:.0f} MHz ({'; '.join(sources_checked)})")
PY
  return "${PIPESTATUS[0]}"
}

echo "=== FITQ 2.0 Personalized DeepSeek-V4.1 Conversion Preflight (${TS}) ===" | tee -a "$RUN_LOG"
echo "  mode=$( (( DRY_RUN )) && echo DRY-RUN || echo LIVE ) profile=$PROFILE" | tee -a "$RUN_LOG"
echo "  model=$MODEL_ID bpw=$BUDGET_BPW table=$TABLE_MODE drafter=$DRAFTER_MODE vision=$VISION_MODE max_expert_codes=$MAX_EXPERT_CODES heal=$DO_HEAL" | tee -a "$RUN_LOG"
echo "  hf_home=$HF_CACHE_DIR" | tee -a "$RUN_LOG"
echo "  work=$WORK_DIR" | tee -a "$RUN_LOG"
echo "  scratch=$SCRATCH_DIR" | tee -a "$RUN_LOG"
echo "  out=$OUT_DIR" | tee -a "$RUN_LOG"
echo "  lock_file=$EXPERIMENT_LOCK" | tee -a "$RUN_LOG"
echo "  personalize=$PERSONAL_CALIB (eval=$PERSONAL_EVAL)" | tee -a "$RUN_LOG"

# Audit P0-1 & P0-3 explicit safety warnings on risky overrides
OUT_MIN_GB=400
if [[ "$TABLE_MODE" == "exact" ]]; then
  OUT_MIN_GB=600
  echo "WARNING [P0-1]: --table exact writes 393.23 GB BF16 for DeepSeek-V4.1 Engram (~549.5 GB total" | tee -a "$RUN_LOG" >&2
  echo "                output, 3.26x host RAM page-cache oversubscription vs 149.00 GB for --table fq6)!" | tee -a "$RUN_LOG" >&2
  echo "                Raising /data2 minimum free-space gate from 400 GB -> 600 GB." | tee -a "$RUN_LOG" >&2
fi
if [[ "$VISION_MODE" != "exact" && "$VISION_MODE" != "omit" ]]; then
  echo "WARNING [P0-3]: --vision $VISION_MODE quantizes the ViT, which current vLLM deepseek_v4_vl.py" | tee -a "$RUN_LOG" >&2
  echo "                does not load (risk of uninitialized ViT weights). Recommended: --vision exact." | tee -a "$RUN_LOG" >&2
fi
if [[ "$MAX_EXPERT_CODES" == "1" ]]; then
  echo "WARNING [P1-4]: --max-expert-codes 1 disables within-layer personalization (~+20.4% damage)." | tee -a "$RUN_LOG" >&2
  echo "                Recommended default is --max-expert-codes 3." | tee -a "$RUN_LOG" >&2
fi

# 1. Check disk budgets across all 3 drives (decimal GB via df -PB1)
check_disk_gb "$WORK_DIR" 600 "work_nvme"
check_disk_gb "$OUT_DIR" "$OUT_MIN_GB" "out_ssd"
# Account for already-cached source weights in HF_HOME when checking remaining headroom
HF_CACHED_GB=0
if [[ -d "$HF_CACHE_DIR" ]]; then
  HF_CACHED_B="$(du -sB1 "$HF_CACHE_DIR" 2>/dev/null | awk '{print $1}' || echo 0)"
  HF_CACHED_GB="$(( HF_CACHED_B / 1000000000 ))"
fi
HF_NEED_GB=$(( 550 - HF_CACHED_GB ))
if (( HF_NEED_GB < 50 )); then
  HF_NEED_GB=50
fi
echo "[disk:hf_cache] cached=${HF_CACHED_GB} GB already present in ${HF_CACHE_DIR} -> required additional free=${HF_NEED_GB} GB" | tee -a "$RUN_LOG"
check_disk_gb "$HF_CACHE_DIR" "$HF_NEED_GB" "hf_cache"

# 2. Confirm fan control is active, ECC is clean, and inspect live systemd + BAR0 HBM state (read-only!)
systemctl is-active --quiet a100-fan-control.service || {
  echo "ERROR: a100-fan-control.service is NOT active! Refusing to proceed." | tee -a "$RUN_LOG" >&2
  exit 1
}
DS_USER_STATE="$(systemctl --user is-active deepseek-hosted.service 2>/dev/null || echo inactive)"
AR_TIMER_STATE="$(systemctl --user is-active deepseek-autorecover.timer 2>/dev/null || echo inactive)"
ROUTER_STATE="$(systemctl is-active llm-router.service 2>/dev/null || echo inactive)"
IDLE_STATE="$(systemctl is-active a100-idle-clock.service 2>/dev/null || echo inactive)"
echo "[services] fan=active deepseek-hosted(user)=$DS_USER_STATE autorecover.timer=$AR_TIMER_STATE llm-router=$ROUTER_STATE a100-idle-clock=$IDLE_STATE" | tee -a "$RUN_LOG"
echo "[lock] path=$EXPERIMENT_LOCK exists=$( [[ -e "$EXPERIMENT_LOCK" ]] && echo yes || echo no )" | tee -a "$RUN_LOG"
check_ecc_zero "pre"

if (( DRY_RUN == 1 )); then
  verify_active_hbm_clocks 0
fi

# 3. Inspect FITQ environment probe (CPU-only metadata check)
PROBE_JSON="$("$FITQ_BIN" probe --json)"
TORCH_CUDA="$(printf '%s' "$PROBE_JSON" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("packages",{}).get("torch_cuda", False))')"
FITQ_VER="$("$FITQ_BIN" --version 2>/dev/null | head -n 1 || echo unknown)"
echo "[probe] fitq_version=${FITQ_VER} torch_cuda=$TORCH_CUDA" | tee -a "$RUN_LOG"

# 4. Run header-only fitq plan validation (zero weight load, zero GPU touch; matches convert flags identically!)
PLAN_CMD=(
  "$FITQ_BIN" plan "$MODEL_ID"
  --bpw "$BUDGET_BPW"
  --table "$TABLE_MODE"
  --drafter "$DRAFTER_MODE"
  --vision "$VISION_MODE"
  --max-expert-codes "$MAX_EXPERT_CODES"
  --gpus "$GPUS"
  --json
)
if (( USE_PERSONALIZE == 1 )) && [[ -z "$SENSITIVITY_DIR" ]]; then
  PLAN_CMD+=(--personalize "$PERSONAL_CALIB")
fi
if [[ -n "$SENSITIVITY_DIR" ]]; then
  PLAN_CMD+=(--sensitivity "$SENSITIVITY_DIR")
fi
if [[ -n "$MODEL_SETTINGS" ]]; then
  PLAN_CMD+=(--model-settings "$MODEL_SETTINGS")
fi
if (( FAST_CONVERSION == 1 )); then
  PLAN_CMD+=(--fast-conversion)
fi
if [[ -n "$EXPERT_ROLE_WIDTHS" ]]; then
  PLAN_CMD+=(--role-widths "$EXPERT_ROLE_WIDTHS")
fi
PLAN_TMP="$(mktemp)"
"${PLAN_CMD[@]}" > "$PLAN_TMP"
python3 - "$PLAN_TMP" "$VISION_MODE" "$DRAFTER_MODE" <<'PY' | tee -a "$RUN_LOG"
import json, sys

plan_path, vision_mode, drafter_mode = sys.argv[1], sys.argv[2], sys.argv[3]
with open(plan_path, encoding="utf-8") as fh:
    d = json.load(fh)
s = d["summary"]
cr = s["conversion_resources"]
text_gib = float(s["text_gpu_vram_gib"])
# Audit P0-2 calibrated live TP=2 per-GPU budget (vision offloaded to CPU -> 0 B VRAM):
#   text/2 + 3.11 GiB (TP=2 rep norms/router/bf16 head/shared_experts) + 4.33 GiB (CUDA/NCCL/graphs/reserve)
#   + 3.99 GiB if fq6 DSpark MTP drafter enabled (-0.98 GiB if VLLM_FITQ2_LINEAR_MODE=a8)
text_per_gpu = text_gib / 2.0
mtp_per_gpu = 3.99 if drafter_mode == "fq6" else (0.0 if drafter_mode == "omit" else 3.99)
live_auto = text_per_gpu + 3.11 + 4.33 + mtp_per_gpu
live_a8 = live_auto - 0.98
kv_auto = 78.80 - live_auto
kv_a8 = 78.80 - live_a8

print("[plan] PASS fitq_format=%s target_bpw=%s predicted_bpw=%s" % (s["fitq_format"], s["target_bpw"], s["predicted_bpw"]))
print("[plan] text_gpu_vram_gib=%s gpu_weights_gib=%s disk_gb=%s host_table_gb=%s" % (s["text_gpu_vram_gib"], s["gpu_weights_gib"], s["disk_gb"], s["host_table_gb"]))
print("[plan] scratch_gb=%s orig_gb=%s host_ram_gib=%s fused_hout=%s" % (cr["estimated_scratch_disk_gb"], cr["orig_model_gb"], cr["estimated_host_ram_gib"], cr["fused_hout"]))
print("[plan] live_tp2_est (P0-2): %.2f GiB/GPU (a8) .. %.2f GiB/GPU (auto) -> KV headroom %.2f..%.2f GiB/GPU (~%.1fM..%.1fM NVFP4 tok)" % (
    live_a8, live_auto, kv_auto, kv_a8, max(0.0, kv_auto) * 0.90, max(0.0, kv_a8) * 0.94
))
print("[plan] native_tp=%s warnings=%s" % (s["native_tp"], s["warnings"]))
PY
rm -f "$PLAN_TMP"

# Build exact fitq convert command (identical flags to fitq plan)
CONVERT_CMD=(
  "$FITQ_BIN" convert "$MODEL_ID" "$OUT_DIR"
  --bpw "$BUDGET_BPW"
  --table "$TABLE_MODE"
  --drafter "$DRAFTER_MODE"
  --vision "$VISION_MODE"
  --max-expert-codes "$MAX_EXPERT_CODES"
  --work "$WORK_DIR"
  --scratch-dir "$SCRATCH_DIR"
  --max-ram "$MAX_RAM"
  --gpus "$GPUS"
  -y
)
if (( USE_PERSONALIZE == 1 )) && [[ -z "$SENSITIVITY_DIR" ]]; then
  CONVERT_CMD+=(--personalize "$PERSONAL_CALIB")
fi
if [[ -n "$SENSITIVITY_DIR" ]]; then
  CONVERT_CMD+=(--sensitivity "$SENSITIVITY_DIR")
fi
if [[ -n "$HOUT_DIR" ]]; then
  CONVERT_CMD+=(--hout "$HOUT_DIR")
fi
if [[ -n "$MODEL_SETTINGS" ]]; then
  CONVERT_CMD+=(--model-settings "$MODEL_SETTINGS")
fi
if [[ -n "$MTP_CODE" ]]; then
  CONVERT_CMD+=(--mtp-code "$MTP_CODE")
fi
if (( FAST_CONVERSION == 1 )); then
  CONVERT_CMD+=(--fast-conversion)
fi
if [[ -n "$COVERAGE_MODE" ]]; then
  CONVERT_CMD+=(--coverage "$COVERAGE_MODE")
fi
if [[ -n "$EXPERT_ROLE_WIDTHS" ]]; then
  CONVERT_CMD+=(--role-widths "$EXPERT_ROLE_WIDTHS")
fi
if (( DO_HEAL == 1 )); then
  CONVERT_CMD+=(--heal)
fi

echo "[cmd] convert: ${CONVERT_CMD[*]}" | tee -a "$RUN_LOG"
echo "[cmd] verify : $FITQ_BIN verify $OUT_DIR --json" | tee -a "$RUN_LOG"
if [[ -f "$CU_BASELINE" ]]; then
  echo "[cu-gate] baseline present: $CU_BASELINE" | tee -a "$RUN_LOG"
else
  echo "WARNING [cu-gate]: computer-use baseline missing ($CU_BASELINE); capture it from production BEFORE" | tee -a "$RUN_LOG" >&2
  echo "                   conversion: python3 $CU_EVAL_PY run --base-url http://127.0.0.1:8012/v1 --model deepseek-v4.1-flash --data-dir $CU_DATA_DIR --out $CU_BASELINE" | tee -a "$RUN_LOG" >&2
fi
if (( DO_HEAL == 1 )); then
  echo "[cu-gate] NOTE: --heal trains s_row on personal TEXT only (guard = general text KL <= +0.5%); the" | tee -a "$RUN_LOG"
  echo "          pre-heal rollback ($OUT_DIR/pre_personal_heal_rollback.safetensors) is the fallback if the CU gate fails." | tee -a "$RUN_LOG"
fi
if (( RUN_EVAL == 1 )); then
  echo "[cmd] eval   : $FITQ_BIN eval $MODEL_ID $OUT_DIR --suite default_eval=default --suite personal=$PERSONAL_EVAL --gpus $GPUS --max-ram $MAX_RAM --out-dir $OUT_DIR/evals" | tee -a "$RUN_LOG"
fi

if (( DRY_RUN == 1 )); then
  if [[ "$TORCH_CUDA" != "True" ]]; then
    echo "[dry-run] NOTE: torch_cuda=False in /home/alex/work/fitq/.venv — install before live run:" | tee -a "$RUN_LOG"
    echo "          cd /home/alex/work/fitq && uv pip install --python .venv/bin/python -e '.[cuda]'" | tee -a "$RUN_LOG"
  fi
  echo "[dry-run] PASS: preflight checks succeeded (zero GPU/lock/service changes)." | tee -a "$RUN_LOG"
  exit 0
fi

# ---------------------------------------------------------------------------
# LIVE EXECUTION PATH (only reached with --confirm-live and without --dry-run)
# ---------------------------------------------------------------------------
if [[ "$TORCH_CUDA" != "True" ]]; then
  echo "ERROR: torch_cuda=False in $FITQ_BIN environment. Install .[cuda] first." | tee -a "$RUN_LOG" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_DIR")" "$WORK_DIR" "$SCRATCH_DIR" "$HF_CACHE_DIR" "$(dirname "$EXPERIMENT_LOCK")"

MON_PID=""
FITQ_PID=""
TAIL_PID=""
LOCK_HELD=0
DEEPSEEK_WAS_USER_ACTIVE=0
HY41_WAS_USER_ACTIVE=0
ROUTER_WAS_ACTIVE=0
IDLE_CLOCK_WAS_ACTIVE=0
CLEANUP_DONE=0

cleanup_and_restore() {
  local rc=$?
  set +e
  if (( CLEANUP_DONE == 1 )); then
    exit "$rc"
  fi
  CLEANUP_DONE=1

  echo "[restore] EXIT rc=$rc — stopping conversion/watchdog, verifying post-run ECC..." | tee -a "$RUN_LOG"

  if [[ -n "$FITQ_PID" ]] && kill -0 "$FITQ_PID" 2>/dev/null; then
    echo "[restore] sending SIGTERM to fitq convert PID=$FITQ_PID..." | tee -a "$RUN_LOG"
    kill -TERM "$FITQ_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
      kill -0 "$FITQ_PID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$FITQ_PID" 2>/dev/null; then
      echo "[restore] fitq convert PID=$FITQ_PID did not exit after 15s; sending SIGKILL" | tee -a "$RUN_LOG"
      kill -KILL "$FITQ_PID" 2>/dev/null || true
    fi
    wait "$FITQ_PID" 2>/dev/null || true
  fi

  if [[ -n "$MON_PID" ]] && kill -0 "$MON_PID" 2>/dev/null; then
    kill "$MON_PID" 2>/dev/null || true
    wait "$MON_PID" 2>/dev/null || true
  fi
  if [[ -n "$TAIL_PID" ]] && kill -0 "$TAIL_PID" 2>/dev/null; then
    kill "$TAIL_PID" 2>/dev/null || true
    wait "$TAIL_PID" 2>/dev/null || true
  fi

  # Always ensure cooling fan daemon is running
  sudo -n systemctl start a100-fan-control.service 2>/dev/null || true

  # Gate live serving restart on clean post-run volatile ECC (0/0 CE/UE & stable remapped rows)
  local post_ecc_rc=0
  check_ecc_zero "post" || post_ecc_rc=$?

  # Release exclusive experiment.lock BEFORE starting deepseek-hosted.service (which flock's it!)
  if (( LOCK_HELD == 1 )); then
    flock -u 9 2>/dev/null || true
    exec 9>&- 2>/dev/null || true
    LOCK_HELD=0
    echo "[restore] released exclusive flock on $EXPERIMENT_LOCK" | tee -a "$RUN_LOG"
  fi

  if (( post_ecc_rc != 0 )); then
    echo "CRITICAL [P0-6]: Post-run ECC check FAILED (rc=$post_ecc_rc)!" | tee -a "$RUN_LOG" >&2
    echo "CRITICAL [P0-6]: Leaving deepseek-hosted.service, llm-router.service, and a100-idle-clock.service" | tee -a "$RUN_LOG" >&2
    echo "                 STOPPED so GPUs remain idle for hardware inspection!" | tee -a "$RUN_LOG" >&2
    if (( rc == 0 )); then
      rc=98
    fi
    exit "$rc"
  fi

  if (( DEEPSEEK_WAS_USER_ACTIVE == 1 )); then
    echo "[restore] restarting user unit deepseek-hosted.service..." | tee -a "$RUN_LOG"
    systemctl --user start deepseek-hosted.service 2>&1 | tee -a "$RUN_LOG" || true
  fi
  if (( HY41_WAS_USER_ACTIVE == 1 )); then
    echo "[restore] restarting user unit hy41-hosted.service..." | tee -a "$RUN_LOG"
    systemctl --user start hy41-hosted.service 2>&1 | tee -a "$RUN_LOG" || true
  fi
  if (( ROUTER_WAS_ACTIVE == 1 )); then
    echo "[restore] restarting llm-router.service..." | tee -a "$RUN_LOG"
    sudo -n systemctl start llm-router.service 2>&1 | tee -a "$RUN_LOG" || true
  fi
  if (( IDLE_CLOCK_WAS_ACTIVE == 1 )); then
    echo "[restore] restarting a100-idle-clock.service..." | tee -a "$RUN_LOG"
    sudo -n systemctl start a100-idle-clock.service 2>&1 | tee -a "$RUN_LOG" || true
  fi

  echo "[restore] post-restore states: fan=$(systemctl is-active a100-fan-control.service 2>/dev/null || true) router=$(systemctl is-active llm-router.service 2>/dev/null || true) idle-clock=$(systemctl is-active a100-idle-clock.service 2>/dev/null || true) deepseek-hosted=$(systemctl --user is-active deepseek-hosted.service 2>/dev/null || true)" | tee -a "$RUN_LOG"
  exit "$rc"
}
trap cleanup_and_restore EXIT INT TERM

# 5. Stop live serving & idle-clock cleanly, acquire experiment.lock (blocks deepseek-autorecover race!)
echo "[live] stopping a100-idle-clock.service + llm-router.service + deepseek-hosted.service..." | tee -a "$RUN_LOG"

if systemctl is-active --quiet a100-idle-clock.service 2>/dev/null; then
  IDLE_CLOCK_WAS_ACTIVE=1
  sudo -n systemctl stop a100-idle-clock.service
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    st="$(systemctl is-active a100-idle-clock.service 2>/dev/null || true)"
    [[ "$st" != "active" && "$st" != "deactivating" ]] && break
    sleep 0.5
  done
fi

if systemctl is-active --quiet llm-router.service 2>/dev/null; then
  ROUTER_WAS_ACTIVE=1
  sudo -n systemctl stop llm-router.service
fi

if systemctl --user list-unit-files deepseek-hosted.service 2>/dev/null | grep -q "deepseek-hosted.service"; then
  if systemctl --user is-active --quiet deepseek-hosted.service 2>/dev/null; then
    DEEPSEEK_WAS_USER_ACTIVE=1
    systemctl --user stop deepseek-hosted.service 2>&1 | tee -a "$RUN_LOG"
  fi
fi
if systemctl --user list-unit-files hy41-hosted.service 2>/dev/null | grep -q "hy41-hosted.service"; then
  if systemctl --user is-active --quiet hy41-hosted.service 2>/dev/null; then
    HY41_WAS_USER_ACTIVE=1
    systemctl --user stop hy41-hosted.service 2>&1 | tee -a "$RUN_LOG"
  fi
fi
# Fallback if containers were started outside systemd user units
for _cname in deepseek-hosted hy41-hosted; do
  if docker ps --format '{{.Names}}' | grep -qx "$_cname"; then
    docker stop -t 60 "$_cname" 2>&1 | tee -a "$RUN_LOG"
  fi
done

# Acquire exclusive flock immediately so deepseek-autorecover.timer sees lock_held and stays out!
exec 9>>"$EXPERIMENT_LOCK"
if ! flock -w 30 9; then
  echo "ERROR: could not acquire exclusive flock on $EXPERIMENT_LOCK within 30s!" | tee -a "$RUN_LOG" >&2
  exit 1
fi
LOCK_HELD=1
echo "[live] acquired exclusive flock on $EXPERIMENT_LOCK (FD 9)" | tee -a "$RUN_LOG"

# Restore full active HBM (2133 MHz) + unlocked SM clocks and verify live BAR0 readback (>= 1800 MHz)
sudo -n /usr/bin/python3 -I -B /usr/local/libexec/a100-idle-clock.py --restore 2>&1 | tee -a "$RUN_LOG"
verify_active_hbm_clocks 1

nvidia-smi --query-gpu=index,memory.used,clocks.current.sm,clocks.current.memory,temperature.gpu,temperature.memory,power.draw --format=csv | tee -a "$RUN_LOG"

# Verify GPUs are completely free before starting
if nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1+0 > 500 { busy=1 } END { exit !busy }'; then
  echo "ERROR: GPUs still show > 500 MiB VRAM in use after stopping llm-router/deepseek-hosted!" | tee -a "$RUN_LOG" >&2
  exit 1
fi

# 6. Launch fitq convert (closing FD 9 so child never retains lock after parent unlock)
rm -f "$WATCHDOG_ABORT_FILE"
echo "[live] launching fitq convert..." | tee -a "$RUN_LOG"
(
  exec 9>&-
  exec "${CONVERT_CMD[@]}"
) >> "$RUN_LOG" 2>&1 &
FITQ_PID=$!
echo "[live] fitq convert PID=$FITQ_PID (streaming $RUN_LOG)" | tee -a "$RUN_LOG"

# Mirror conversion output to stdout without masking FITQ_PID or holding FD 9
(
  exec 9>&-
  exec tail --pid="$FITQ_PID" -n 0 -f "$RUN_LOG"
) &
TAIL_PID=$!

# 7. Active background thermal + ECC + fan + disk watchdog (30s interval, actively SIGTERMs FITQ_PID on fault)
(
  exec 9>&-
  while kill -0 "$FITQ_PID" 2>/dev/null; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    gpu_rows="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,temperature.memory,power.draw,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,remapped_rows.correctable,remapped_rows.uncorrectable --format=csv,noheader,nounits 2>/dev/null || echo 'NVIDIA_SMI_FAIL')"
    gpu_csv="$(echo "$gpu_rows" | tr '\n' ';')"
    fan_active="yes"
    if ! systemctl is-active --quiet a100-fan-control.service; then
      fan_active="NO"
    fi
    fan_line="$(journalctl -u a100-fan-control.service -n 1 --no-pager -o cat 2>/dev/null || echo 'no-fan-log')"
    mem_line="$(free -g | awk '/^Mem:/ {printf "ram_used=%sG ram_avail=%sG", $3, $7}')"
    root_gb="$(df -PB1 / | awk 'NR==2 {printf "%d", int($4 / 1000000000)}')"
    data_gb="$(df -PB1 /data | awk 'NR==2 {printf "%d", int($4 / 1000000000)}')"
    data2_gb="$(df -PB1 /data2 | awk 'NR==2 {printf "%d", int($4 / 1000000000)}')"
    df_line="/:${root_gb}GB /data:${data_gb}GB /data2:${data2_gb}GB"
    echo "$ts | GPU=[$gpu_csv] | $mem_line | DF=[$df_line] | fan_active=$fan_active | FAN=$fan_line" >> "$THERMAL_LOG"

    abort_reason=""
    if [[ "$gpu_rows" == "NVIDIA_SMI_FAIL" ]]; then
      abort_reason="nvidia-smi query failed"
    else
      # Hard trip checks: CE>0, UE>0, core>=82C, HBM>=88C
      hard_gpu="$(echo "$gpu_rows" | awk -F', ' '
        ($7 != "[N/A]" && $7+0 > 0) { printf "volatile_ce=%s(gpu%s) ", $7, $1 }
        ($8 != "[N/A]" && $8+0 > 0) { printf "volatile_ue=%s(gpu%s) ", $8, $1 }
        ($4 != "[N/A]" && $4+0 >= 82) { printf "core_temp=%sC(gpu%s) ", $4, $1 }
        ($5 != "[N/A]" && $5+0 >= 88) { printf "hbm_temp=%sC(gpu%s) ", $5, $1 }
      ')"
      if [[ -n "$hard_gpu" ]]; then
        abort_reason="${abort_reason}GPU_FAULT[${hard_gpu}] "
      fi
      cur_remap="$(echo "$gpu_rows" | awk -F', ' '{printf "%s:%s,%s ", $1, $9, $10}')"
      if [[ -n "$ECC_BASELINE_REMAP" && "$cur_remap" != "$ECC_BASELINE_REMAP" ]]; then
        abort_reason="${abort_reason}REMAP_CHANGED[pre=${ECC_BASELINE_REMAP} cur=${cur_remap}] "
      fi
      # Early thermal warning (non-abort)
      if echo "$gpu_rows" | awk -F', ' '($4 != "[N/A]" && $4+0 >= 76) || ($5 != "[N/A]" && $5+0 >= 85) { found=1 } END { exit !found }'; then
        echo "$ts | WARNING: Elevated GPU temp (core>=76C or HBM>=85C). Monitor $THERMAL_LOG." >> "$THERMAL_LOG"
      fi
    fi

    if [[ "$fan_active" != "yes" ]]; then
      abort_reason="${abort_reason}FAN_CONTROL_INACTIVE "
    fi
    if (( root_gb < 30 || data_gb < 30 || data2_gb < 30 )); then
      abort_reason="${abort_reason}LOW_DISK[${df_line}] "
    fi

    if [[ -n "$abort_reason" ]]; then
      echo "$ts | CRITICAL WATCHDOG ABORT: $abort_reason — sending SIGTERM to fitq convert PID=$FITQ_PID!" | tee -a "$THERMAL_LOG" "$RUN_LOG" >&2
      printf '%s\n' "$abort_reason" > "$WATCHDOG_ABORT_FILE"
      kill -TERM "$FITQ_PID" 2>/dev/null || true
      break
    fi

    sleep 30
  done
) &
MON_PID=$!
echo "[live] active thermal/ECC/fan/disk watchdog PID=$MON_PID -> $THERMAL_LOG" | tee -a "$RUN_LOG"

CONVERT_RC=0
wait "$FITQ_PID" || CONVERT_RC=$?
FITQ_PID=""

if [[ -n "$TAIL_PID" ]] && kill -0 "$TAIL_PID" 2>/dev/null; then
  kill "$TAIL_PID" 2>/dev/null || true
  wait "$TAIL_PID" 2>/dev/null || true
  TAIL_PID=""
fi
if [[ -n "$MON_PID" ]] && kill -0 "$MON_PID" 2>/dev/null; then
  kill "$MON_PID" 2>/dev/null || true
  wait "$MON_PID" 2>/dev/null || true
  MON_PID=""
fi

if [[ -f "$WATCHDOG_ABORT_FILE" ]]; then
  ABORT_MSG="$(cat "$WATCHDOG_ABORT_FILE")"
  echo "ERROR: Conversion aborted by hardware watchdog: $ABORT_MSG" | tee -a "$RUN_LOG" >&2
  exit 97
fi
if (( CONVERT_RC != 0 )); then
  echo "ERROR: fitq convert exited with status $CONVERT_RC" | tee -a "$RUN_LOG" >&2
  exit "$CONVERT_RC"
fi

# 8. Ship gate: mandatory verify (close FD 9 in child)
echo "[live] running fitq verify..." | tee -a "$RUN_LOG"
(exec 9>&-; "$FITQ_BIN" verify "$OUT_DIR" --json) 2>&1 | tee -a "$RUN_LOG"

# 9. Optional dual-suite held-out eval (close FD 9 in child)
if (( RUN_EVAL == 1 )); then
  echo "[live] running dual-suite fitq eval..." | tee -a "$RUN_LOG"
  (
    exec 9>&-
    "$FITQ_BIN" eval "$MODEL_ID" "$OUT_DIR" \
      --suite default_eval=default \
      --suite "personal=${PERSONAL_EVAL}" \
      --gpus "$GPUS" \
      --max-ram "$MAX_RAM" \
      --out-dir "$OUT_DIR/evals"
  ) 2>&1 | tee -a "$RUN_LOG"
fi

# 10. Computer-use ship gate is PENDING until the build is served and evaluated (no GPU work here).
cat > "$OUT_DIR/CU_GATE_PENDING.txt" <<CUEOF
Computer-use ship gate NOT yet run for this build. fitq verify/eval are text-only.
1) Serve this checkpoint on a non-production port (same vLLM image/flags as deepseek-hosted).
2) python3 $CU_EVAL_PY run --base-url http://127.0.0.1:<port>/v1 --model <served-name> \\
     --data-dir $CU_DATA_DIR --out $OUT_DIR/evals/computer_use_candidate.json
3) python3 $CU_EVAL_PY gate --baseline $CU_BASELINE --candidate $OUT_DIR/evals/computer_use_candidate.json
Delete this file only after step 3 prints 'SHIP GATE: PASS'.
CUEOF
echo "[live] computer-use gate pending -> $OUT_DIR/CU_GATE_PENDING.txt" | tee -a "$RUN_LOG"

echo "[live] COMPLETE! Verified checkpoint at: $OUT_DIR (CU gate pending)" | tee -a "$RUN_LOG"
