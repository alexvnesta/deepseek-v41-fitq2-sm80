#!/usr/bin/env bash
# Build candidate _fitq_C.so on ubuntuserver (inside vllm/vllm-openai:v0.35.0) and run the
# cached-oracle correctness gate + multi-M CUDA-graph benchmark on GPU 0.
# Usage: ./tools/eval_candidate.sh [label]
set -euo pipefail

LABEL="${1:-cand}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="ubuntuserver.local"
W="/home/alex/dsv41-a100-qual-20261125/work/modcall-fitq-20261218"
M="/home/alex/dsv41-a100-qual-20261125/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3"

echo "=== [1/3] Syncing $ROOT -> $HOST:$W/fitq-c-dsv41/ ==="
rsync -a --exclude .git --exclude manifest.json --exclude '*.npz' --exclude '__pycache__' \
  "$ROOT/" "$HOST:$W/fitq-c-dsv41/"

echo "=== [2/3] Building _fitq_C_${LABEL}.so (sm_80, torch 2.14 cu132) ==="
ssh -o BatchMode=yes "$HOST" "cd $W && timeout 600 docker run --rm --entrypoint bash \
  -e CUDA_VISIBLE_DEVICES= \
  -v $W/fitq-c-dsv41:/src:ro -v $W/build:/out \
  vllm/vllm-openai:v0.35.0 \
  -c 'python3 /src/tools/build.py --out /out/_fitq_C_${LABEL}.so' > build_${LABEL}.log 2>&1; rc=\$?; \
  grep -E 'error:|Error|ptxas info|spill|built ' build_${LABEL}.log | tail -40; exit \$rc"

echo "=== [3/3] Running cached-oracle gate + multi-M bench on GPU 0 ==="
ssh -o BatchMode=yes "$HOST" "cd $W && timeout 600 docker run --rm --name fitqc-eval-${LABEL} \
  --gpus '\"device=0\"' --ipc=host --entrypoint bash \
  -e VLLM_DSV41_FITQ_EXT=/out/_fitq_C_${LABEL}.so \
  -v $W/fitq-c-dsv41:/src:ro -v $W/vllm-dsv41-fitq:/fork:ro \
  -v $W/build:/out:ro -v $W/cache:/cache -v $M:/m:ro \
  vllm-dsv41-fitq:0.35.0-sm80 \
  -c 'cd /src && python3 tests/bench_hillclimb.py --model /m --fork /fork --cache /cache/golden.npz --json /cache/score_${LABEL}.json' \
  2>&1 | grep -v -i -E 'warn|deprecat' | tee eval_${LABEL}.log; rc=\${PIPESTATUS[0]}; \
  echo -n 'GPU0 ECC/temp: '; nvidia-smi -i 0 --query-gpu=ecc.errors.uncorrected.volatile.total,temperature.gpu --format=csv,noheader; \
  exit \$rc"
