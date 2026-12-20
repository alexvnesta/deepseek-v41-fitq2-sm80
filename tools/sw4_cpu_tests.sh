#!/usr/bin/env bash
# All CPU unit tests of the -sw4 image in a throwaway container (runs on the serving host;
# no GPU, safe while production serves).   sw4_cpu_tests.sh [image]
set -uo pipefail
IMG="${1:-vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4}"
W=/home/alex/dsv41-a100-qual-20261125/work/sweep-20261219; S=$W/work/sw4
mkdir -p "$S/tmp"
docker run --rm --name "sw4-cpu-tests-$$" --cpus 10 --entrypoint bash \
  -v "$S/src/serve:/src:ro" -v "$S/tmp:/scratch" -v /mnt/ple/dsv41-engram:/mnt/ple/dsv41-engram:ro \
  -e ENGRAM_FASTIO_TEST_DIR=/scratch \
  -e ENGRAM_FASTIO_REAL_SHARD=/mnt/ple/dsv41-engram/model-00047-of-00048.safetensors \
  "$IMG" /src/run_sw4_cpu_tests.sh
