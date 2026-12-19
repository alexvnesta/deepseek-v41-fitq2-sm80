#!/usr/bin/env bash
# One A/B restart window for deepseek-hosted (runs on the serving host).
#
#   sweep_window.sh <label> <overrides.env | none> [bench args...]
#
# Installs the overrides file read by run_deepseek_hosted_fitq.sh (or removes it for "none"),
# restarts the unit, waits for the engine and the router to be healthy, then writes
# results/<label>-boot.json and results/<label>-bench.json. If the engine does not come up, the
# overrides are removed and the unit is started again on its defaults (exit code 3).
#
# Stops only by unit name (systemctl --user stop); never kills processes; never daemon-reloads.
set -uo pipefail

LABEL="${1:?label}"; ENV_SRC="${2:?overrides file or 'none'}"; shift 2
QUAL=/home/alex/dsv41-a100-qual-20261125
SWEEP="$QUAL/work/sweep-20261219"
ENV_DST="$QUAL/scripts/deepseek_hosted_fitq.env"
UNIT=deepseek-hosted.service
ENGINE=http://127.0.0.1:18141
ROUTER=http://127.0.0.1:8012
BOOT_TIMEOUT_S="${BOOT_TIMEOUT_S:-1500}"
RES="$SWEEP/results"; mkdir -p "$RES"
LOG="$RES/$LABEL-window.log"
say() { echo "$(date -u +%H:%M:%S) [$LABEL] $*" | tee -a "$LOG"; }
code() { curl -s -m 5 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null || true; }

install_overrides() {  # $1 = file or "none"
  if [ "$1" = none ]; then rm -f "$ENV_DST"; else install -m 0644 "$1" "$ENV_DST"; fi
}

stop_unit() {
  say "stopping $UNIT"
  systemctl --user stop "$UNIT"
  for _ in $(seq 1 90); do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')
    if [ -z "$apps" ] && ! docker inspect deepseek-hosted >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  say "ERROR: GPUs or container still busy after stop"; return 1
}

start_and_wait() {
  # StartLimitBurst=2 per 600 s on this unit: clear the counter so a rollback start is not refused.
  systemctl --user reset-failed "$UNIT" 2>/dev/null || true
  say "starting $UNIT"
  systemctl --user start "$UNIT" || { say "ERROR: systemctl start failed"; return 1; }
  local t0=$SECONDS
  while [ $((SECONDS - t0)) -lt "$BOOT_TIMEOUT_S" ]; do
    state=$(systemctl --user show "$UNIT" -p ActiveState --value)
    if [ "$state" != active ] && [ "$state" != activating ]; then
      say "ERROR: unit state '$state' during boot"; return 1
    fi
    models=$(curl -s -m 5 "$ENGINE/v1/models" 2>/dev/null || true)
    if [ "$(code $ENGINE/health)" = 200 ] && [[ "$models" == *deepseek-v4.1-flash* ]]; then
      say "engine healthy after $((SECONDS - t0)) s"; return 0
    fi
    sleep 5
  done
  say "ERROR: engine not healthy within $BOOT_TIMEOUT_S s"; return 1
}

wait_router() {
  for _ in $(seq 1 60); do
    [ "$(code $ROUTER/health)" = 200 ] && { say "router healthy"; return 0; }
    sleep 5
  done
  say "ERROR: router not healthy"; return 1
}

save_failure_log() { docker logs --tail 400 deepseek-hosted > "$RES/$LABEL-failed-tail.log" 2>&1 || true; }

say "window start; overrides: $ENV_SRC"
[ "$ENV_SRC" = none ] || [ -f "$ENV_SRC" ] || { say "ERROR: $ENV_SRC not found"; exit 2; }
running=$(curl -s -m 5 "$ENGINE/metrics" | awk '/^vllm:num_requests_running/ {s+=$NF} END {print s+0}')
[ "${running%.*}" = 0 ] || { say "REFUSED: $running request(s) in flight on the engine"; exit 2; }

python3 "$SWEEP/tools/boot_report.py" --out "$RES/$LABEL-outgoing-boot.json" >/dev/null 2>&1 || true
install_overrides "$ENV_SRC"
stop_unit || exit 4
if start_and_wait; then
  ok=1
else
  ok=0; save_failure_log
  say "ROLLBACK: removing overrides and restarting on defaults"
  journalctl --user -u "$UNIT" -n 40 --no-pager >> "$LOG" 2>&1 || true
  systemctl --user stop "$UNIT"; sleep 5
  install_overrides none
  stop_unit; start_and_wait || { say "FATAL: default configuration did not start either"; exit 5; }
fi
wait_router
python3 "$SWEEP/tools/boot_report.py" --out "$RES/$LABEL-boot.json" >> "$LOG" 2>&1
if [ "$ok" = 1 ]; then
  python3 "$SWEEP/tools/sweep_bench.py" --label "$LABEL" --out "$RES/$LABEL-bench.json" "$@" 2>&1 | tee -a "$LOG"
  python3 "$SWEEP/tools/boot_report.py" --out "$RES/$LABEL-boot-after-bench.json" >/dev/null 2>&1 || true
  say "window done"; exit 0
fi
say "window failed and was rolled back to defaults"; exit 3
