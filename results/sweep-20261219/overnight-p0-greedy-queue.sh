#!/usr/bin/env bash
# Greedy (temperature 0) reasoning at 16K: does repetition_penalty over the last 128 tokens stop the loop?
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results
run() {
  python3 tools/longctx_eval.py --label overnight-p0-greedy16-$1 --families multihop --sizes 16 \
    --reasoning-temperature 0 --reasoning-seeds 3 --salt overnight-p0-greedy16 --extra-json "$2" \
    --out $R/overnight-p0-greedy16-$1.json > $R/overnight-p0-greedy16-$1.log 2>&1
}
run base '{}' &
run rp103 '{"repetition_penalty":1.03,"repeat_last_n":128}' &
run rp105 '{"repetition_penalty":1.05,"repeat_last_n":128}' &
wait
echo GREEDY-DONE
