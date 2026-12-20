#!/usr/bin/env bash
# -sw4 queue 4 (runs on the serving host): window 1d = E1 + V1 + V2, the final set without S3.
# If its GPU KV is back at the -sw3 figure, S3 is what costs KV and 1d is measured in full as
# the production candidate; otherwise decode only, and the final set (opt-sw4.env) goes back.
# A failed boot or a hung measurement puts -sw3 with opt-sw3-all.env back.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; SCRIPTS=../../scripts; UNIT=deepseek-hosted.service
export ROLLBACK_ENV=sweep-envs/opt-sw3-all.env WAIT_IDLE_S=300 BOOT_TIMEOUT_S=900
say() { echo "$(date -u +%H:%M:%S) [queue-4] $*"; }
rollback() {
  say "ROLLBACK: $1"
  docker logs --tail 300 deepseek-hosted > "$R/sw4-queue-4-rollback-tail.log" 2>&1 || true
  systemctl --user stop "$UNIT"   # an engine with hung requests never reports idle
  SKIP_BENCH=1 bash tools/sweep_window.sh sw4-rollback sweep-envs/opt-sw3-all.env
  say "QUEUE-4-ROLLED-BACK (window rc=$?)"; exit 1
}
kv() { grep -h "GPU KV cache size" "$1" | head -1 | sed -E 's/^.*GPU KV cache size: ([0-9,]+) tokens.*$/\1/' | tr -d ,; }
boot() {  # label, env
  SKIP_BENCH=1 bash tools/sweep_window.sh "$1" "sweep-envs/$2"
  local rc=$?; say "WINDOW $1 rc=$rc"; [ $rc = 0 ] || { say "QUEUE-4-ABORTED (the window restored its rollback overrides)"; exit 1; }
  docker logs deepseek-hosted > "$R/$1-docker-boot.log" 2>&1
  grep -h -E "Memory after warmup" "$R/$1-docker-boot.log" | sed -E 's/^.*\] //' | cut -c1-200
  say "$1 GPU KV tokens: $(kv "$R/$1-docker-boot.log")"
}
measure() {  # label, sections
  timeout 3000 bash tools/sw4_measure.sh "$1" "$2"
  [ $? = 124 ] && rollback "the measurement of $1 hung"
  docker logs deepseek-hosted > "$R/$1-docker-after.log" 2>&1
}

cmp -s sweep-envs/opt-sw4.env $SCRIPTS/deepseek_hosted_fitq.env || { say "live overrides are not opt-sw4.env; nothing done"; exit 2; }
boot sw4-w1d sw4-w1d.env
k=$(kv "$R/sw4-w1d-docker-boot.log")
if [ "${k:-0}" -ge 1560000 ]; then
  say "GPU KV is back at the -sw3 figure without S3: full measurement of window 1d"
  measure sw4-w1d decode,prefill,vision,accuracy,stress
  say "QUEUE-4-DONE (production on sw4-w1d.env)"
else
  say "GPU KV without S3 is $k: S3 is not what costs it; decode only, then back to opt-sw4.env"
  measure sw4-w1d decode
  boot sw4-final-b opt-sw4.env
  measure sw4-final-b decode
  say "QUEUE-4-DONE (production on opt-sw4.env)"
fi
say "final: unit $(systemctl --user is-active $UNIT), Restart=$(systemctl --user show -p Restart --value $UNIT), engine $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:18141/health), router $(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:8012/health)"
