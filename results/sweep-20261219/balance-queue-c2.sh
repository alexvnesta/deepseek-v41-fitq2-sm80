#!/usr/bin/env bash
# Point C, follow-up: is the runaway reasoning at 380K a property of the prompt length?
# More sampling seeds at 380K (same prompt as balance-c-synth, so it is a prefix-cache hit), with
# the reasoning text kept, and a 300K control on this same 409600 boot.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
while ! grep -q "QUEUE-C-DONE" $R/balance-bc-queue.log; do sleep 5; done
python3 tools/realctx_eval.py --label balance-c-380-more $C --out $R/balance-c-synth-380-more.json --task synth --sizes 380 --salt balance-c-s1 --seed-list 2,3,4,5,6 --synth-parallel 2
python3 tools/realctx_eval.py --label balance-c-300-control $C --out $R/balance-c-synth-300-control.json --task synth --sizes 300 --salt balance-a-s1 --seed-list 1,2,3,4,5 --synth-parallel 2
echo QUEUE-C2-DONE
