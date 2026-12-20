#!/usr/bin/env bash
# Same probe on the two 16K prompts that looped at temperature 0 on 2026-12-19 (their salts rebuild them).
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results
run() {  # arm-name extra-json salt-tag salt
  python3 tools/longctx_eval.py --label overnight-p0-greedy16-$3-$1 --families multihop --sizes 16 \
    --reasoning-temperature 0 --reasoning-seeds 3 --reasoning-max-tokens 6000 --match synthesis_think \
    --salt $4 --extra-json "$2" --out $R/overnight-p0-greedy16-$3-$1.json > $R/overnight-p0-greedy16-$3-$1.log 2>&1
}
for pair in s1:stab16-high-2-1797708919 s2:prod-262k-1797708183; do
  tag=${pair%%:*}; salt=${pair#*:}
  run base '{}' $tag $salt &
  run rp103 '{"repetition_penalty":1.03,"repeat_last_n":128}' $tag $salt &
  run rp105 '{"repetition_penalty":1.05,"repeat_last_n":128}' $tag $salt &
  wait
done
echo GREEDY2-DONE
