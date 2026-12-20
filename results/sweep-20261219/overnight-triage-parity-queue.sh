#!/usr/bin/env bash
# Overnight triage, Check B: 300K real-code synthesis, the SAME prompt (salt overnight-p0-p11,
# 299,363 tokens) and the SAME seeds 1..8 on each image. `cache_salt` differs per arm so that each
# arm runs its own cold prefill (the NVMe KV tier would otherwise hand one image's prefix to the
# other); it changes the block hashes only, not a single prompt token.
#   usage: overnight-triage-parity-queue.sh <arm>     arm = sw3 | sw2 | ...
cd /home/alex/dsv41-a100-qual-20261125/work/sweep-20261219
R=results; ARM=$1
echo "image: $(docker inspect -f '{{.Config.Image}}' deepseek-hosted)  $(date -u +%FT%TZ)"
python3 tools/realctx_eval.py --label overnight-triage-parity-$ARM --corpus vllm035-vo1-py.tgz \
  --token-cache $R/balance-tokcache.json --task synth --sizes 300 --efforts high --seeds 8 \
  --salt overnight-p0-p11 --extra-json "{\"cache_salt\":\"overnight-triage-parity-$ARM\"}" \
  --out $R/overnight-triage-parity-$ARM.json
echo "PARITY-$ARM-DONE $(date -u +%FT%TZ)"
