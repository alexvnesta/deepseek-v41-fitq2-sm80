#!/usr/bin/env bash
# Start queue 2 as soon as queue 1 has finished (or stop if it aborted).
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
for _ in $(seq 1 240); do
  grep -q QUEUE-1-ABORTED results/overnight-triage-queue-1.log && { echo CHAIN-STOPPED; exit 1; }
  grep -q QUEUE-1-DONE results/overnight-triage-queue-1.log && break
  sleep 5
done
grep -q QUEUE-1-DONE results/overnight-triage-queue-1.log || { echo CHAIN-TIMEOUT; exit 1; }
bash results/overnight-triage-queue-2.sh sweep-envs/overnight-triage-diag.env diag
