#!/usr/bin/env bash
# Patch #11 probe on the live engine (no restart): repetition_penalty over the last 128 tokens.
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; C="--corpus vllm035-vo1-py.tgz --token-cache $R/balance-tokcache.json"
for rp in 1.03 1.05; do
  tag=${rp/./}
  python3 tools/realctx_eval.py --label overnight-p0-p11-rp$tag $C --task synth --sizes 300 --efforts high --seeds 3 \
    --salt overnight-p0-p11 --extra-json "{\"repetition_penalty\":$rp,\"repeat_last_n\":128}" \
    --out $R/overnight-p0-p11-synth300-rp$tag.json
done
echo P11-SYNTH-DONE
for arm in base:'{}' rp103:'{"repetition_penalty":1.03,"repeat_last_n":128}' rp105:'{"repetition_penalty":1.05,"repeat_last_n":128}'; do
  name=${arm%%:*}; js=${arm#*:}
  python3 tools/longctx_eval.py --label overnight-p0-greedy16-$name --families multihop --sizes 16 \
    --reasoning-temperature 0 --reasoning-seeds 3 --salt overnight-p0-greedy16 --extra-json "$js" \
    --out $R/overnight-p0-greedy16-$name.json
done
echo P11-QUEUE-DONE
