#!/usr/bin/env bash
# Run a short one-off Python script from this repo on GPU 0 inside the vllm-dsv41-fitq:0.35.0-sm80 container
# (<= 60 s, --rm) against a previously built candidate. Usage: ./tools/remote_py.sh <label> <script> [args...]
# Extra environment for the container: REMOTE_ENV="FITQ_KERNEL=v2 FOO=1" ./tools/remote_py.sh ...
set -euo pipefail

LABEL="$1"; SCRIPT="$2"; shift 2
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="ubuntuserver.local"
W="/home/alex/dsv41-a100-qual-20261125/work/modcall-fitq-20261218"
M="/home/alex/dsv41-a100-qual-20261125/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3"
ENVS=""
for kv in ${REMOTE_ENV:-}; do ENVS="$ENVS -e $kv"; done

rsync -a --exclude .git --exclude manifest.json --exclude '*.npz' --exclude '__pycache__' \
  "$ROOT/" "$HOST:$W/fitq-c-dsv41/"
ssh -o BatchMode=yes "$HOST" "cd $W && timeout 60 docker run --rm --name fitqc-py-${LABEL}-\$\$ \
  --gpus '\"device=0\"' --ipc=host --entrypoint bash \
  -e VLLM_DSV41_FITQ_EXT=/out/_fitq_C_${LABEL}.so $ENVS \
  -v $W/fitq-c-dsv41:/src:ro -v $W/vllm-dsv41-fitq:/fork:ro \
  -v $W/build:/out:ro -v $W/cache:/cache -v $M:/m:ro \
  vllm-dsv41-fitq:0.35.0-sm80 \
  -c 'cd /src && python3 $SCRIPT $*' 2>&1 | grep -v -i -E 'warn|deprecat'"
