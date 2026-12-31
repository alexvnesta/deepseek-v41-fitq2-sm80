#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
#
# One-command reproducible Docker build for serving DeepSeek-V4.1-Flash-1214 FITQ 2.0
# on 2x 80 GB NVIDIA Ampere (sm_80) GPUs with vLLM 0.35.0.
#
# Usage:
#   ./serve/build_dsv41_fitq2_image.sh
#   TARGET_IMAGE=vllm-dsv41-fitq2:0.35.0-sm80-dev MAX_JOBS=8 ./serve/build_dsv41_fitq2_image.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BASE_VLLM_IMAGE="${BASE_VLLM_IMAGE:-vllm/vllm-openai:v0.35.0}"
TOYBOX_BASE_IMAGE="${TOYBOX_BASE_IMAGE:-vllm-dsv41-fitq:0.35.0-sm80}"
TOYBOX_REPO="${TOYBOX_REPO:-https://github.com/ToyBox456/vllm-dsv41-fitq.git}"
TARGET_IMAGE="${TARGET_IMAGE:-vllm-dsv41-fitq2:0.35.0-sm80-dev}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
MAX_JOBS="${MAX_JOBS:-8}"

# Step 1: Ensure the ToyBox456 SM80 vLLM 0.35.0 base image exists locally
if ! docker image inspect "$TOYBOX_BASE_IMAGE" >/dev/null 2>&1; then
  echo "[build] Pulling $BASE_VLLM_IMAGE and building $TOYBOX_BASE_IMAGE from $TOYBOX_REPO..."
  TMP_DIR="$(mktemp -d -t toybox_vllm_XXXXXX)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  git clone --depth 1 "$TOYBOX_REPO" "$TMP_DIR/vllm-dsv41-fitq"
  docker build \
    --build-arg BASE_IMAGE="$BASE_VLLM_IMAGE" \
    --build-arg BUILD_FITQ_EXT=0 \
    -t "$TOYBOX_BASE_IMAGE" \
    "$TMP_DIR/vllm-dsv41-fitq"
else
  echo "[build] Found existing base image: $TOYBOX_BASE_IMAGE"
fi

# Step 2: Build the standalone FITQ 2.0 + SM80 optimization image
echo "[build] Building $TARGET_IMAGE (TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST, MAX_JOBS=$MAX_JOBS)..."
docker build \
  -f "$REPO_ROOT/serve/Dockerfile.dsv41-fitq2-standalone" \
  --build-arg BASE_IMAGE="$TOYBOX_BASE_IMAGE" \
  --build-arg TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" \
  --build-arg MAX_JOBS="$MAX_JOBS" \
  -t "$TARGET_IMAGE" \
  "$REPO_ROOT"

echo "[build] Done! Launch with:"
echo "  IMAGE=$TARGET_IMAGE ./serve/run_dsv41_fitq2_serve.sh /path/to/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw"
