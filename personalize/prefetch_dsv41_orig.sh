#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Resumable, IPv4-forced Hugging Face prefetch of deepseek-ai/DeepSeek-V4.1-Flash-1214
# (~510.3 GB) onto /data/hf_cache on ubuntuserver.local.
#
# Usage:
#   bash personalize/prefetch_dsv41_orig.sh --dry-run
#   bash personalize/prefetch_dsv41_orig.sh                # full resumable download
#   bash personalize/prefetch_dsv41_orig.sh --repo tencent/Hy4.1-flash --min-free-gb 500
set -euo pipefail

REPO_ID="deepseek-ai/DeepSeek-V4.1-Flash-1214"
HF_CACHE_DIR="${HF_HOME:-/data/hf_cache}"
FITQ_PY="${FITQ_PY:-/home/alex/work/fitq/.venv/bin/python}"
MIN_FREE_GB=580
MAX_WORKERS=6
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: prefetch_dsv41_orig.sh [options]
  --repo ID           Hugging Face repo ID (default: deepseek-ai/DeepSeek-V4.1-Flash-1214)
  --hf-home DIR       HF_HOME destination directory (default: /data/hf_cache)
  --min-free-gb N     Required free GB headroom on destination mount (default: 580)
  --workers N         Concurrent download workers (default: 6)
  --python PATH       Python executable with huggingface_hub (default: /home/alex/work/fitq/.venv/bin/python)
  --dry-run           Verify disk headroom, IPv4 HF reachability, and repo size without downloading weights
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO_ID="$2"; shift 2 ;;
    --hf-home) HF_CACHE_DIR="$2"; shift 2 ;;
    --min-free-gb) MIN_FREE_GB="$2"; shift 2 ;;
    --workers) MAX_WORKERS="$2"; shift 2 ;;
    --python) FITQ_PY="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! -x "$FITQ_PY" ]]; then
  echo "ERROR: Python executable not found or not executable: $FITQ_PY" >&2
  exit 1
fi

mkdir -p "$HF_CACHE_DIR/logs"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_FILE="$HF_CACHE_DIR/logs/prefetch_${TS}.log"

# Disk headroom check (10^9 decimal GB to match HF reported sizes)
AVAIL_KB="$(df -Pk "$HF_CACHE_DIR" | awk 'NR==2 {print $4}')"
AVAIL_GB="$(( AVAIL_KB / 1000000 ))"
MOUNT_PT="$(df -Pk "$HF_CACHE_DIR" | awk 'NR==2 {print $6}')"

echo "[prefetch] host=$(hostname) time_utc=$TS repo=$REPO_ID" | tee -a "$LOG_FILE"
echo "[prefetch] hf_home=$HF_CACHE_DIR mount=$MOUNT_PT avail=${AVAIL_GB} GB (min_required=${MIN_FREE_GB} GB)" | tee -a "$LOG_FILE"

if (( AVAIL_GB < MIN_FREE_GB )); then
  echo "ERROR: insufficient free disk on $MOUNT_PT (${AVAIL_GB} GB < ${MIN_FREE_GB} GB required)" | tee -a "$LOG_FILE" >&2
  exit 1
fi

# Verify IPv4 connectivity to huggingface.co
echo "[prefetch] checking IPv4 connectivity to huggingface.co..." | tee -a "$LOG_FILE"
curl -4 -fsSIL --connect-timeout 15 --max-time 30 "https://huggingface.co/api/models/${REPO_ID}" >/dev/null

export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=60
export PYTHONUNBUFFERED=1

# Run metadata inspection or resumable snapshot_download with forced IPv4 DNS resolution
"$FITQ_PY" - "$REPO_ID" "$HF_CACHE_DIR" "$MAX_WORKERS" "$DRY_RUN" <<'PYEOF' 2>&1 | tee -a "$LOG_FILE"
import json
import os
import socket
import sys
import time
from pathlib import Path

# Force IPv4-only address resolution for reliable sustained HF transfers
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    try:
        res = _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
        if res:
            return res
    except OSError:
        pass
    return _orig_getaddrinfo(host, port, family, type, proto, flags)
socket.getaddrinfo = _ipv4_getaddrinfo

import huggingface_hub
from huggingface_hub import HfApi, snapshot_download

repo_id = sys.argv[1]
hf_home = Path(sys.argv[2])
max_workers = int(sys.argv[3])
dry_run = bool(int(sys.argv[4]))

print(f"[prefetch] huggingface_hub={huggingface_hub.__version__} HF_HOME={hf_home} workers={max_workers} dry_run={dry_run}")

api = HfApi()
info = api.model_info(repo_id, files_metadata=True)
siblings = info.siblings or []
total_bytes = sum((s.size or 0) for s in siblings)
st_files = [s for s in siblings if (s.rfilename or "").endswith(".safetensors")]
print(f"[prefetch] repo={repo_id} rev={info.sha} files={len(siblings)} safetensors={len(st_files)} total={total_bytes/1e9:.2f} GB ({total_bytes/(1024**3):.2f} GiB)")

if dry_run:
    print("[prefetch] DRY-RUN PASS: disk headroom, IPv4 HF API, and metadata verified (0 weight bytes downloaded).")
    sys.exit(0)

t0 = time.monotonic()
local_dir = snapshot_download(
    repo_id=repo_id,
    cache_dir=str(hf_home / "hub"),
    max_workers=max_workers,
    etag_timeout=60,
)
dt = max(1e-6, time.monotonic() - t0)
avg_mbs = (total_bytes / 1e6) / dt
print(f"[prefetch] COMPLETE: snapshot_path={local_dir}")
print(f"[prefetch] elapsed={dt:.1f}s ({dt/3600:.2f}h) effective_rate={avg_mbs:.2f} MB/s (includes any resumed cache hits)")
PYEOF

echo "[prefetch] final disk usage:" | tee -a "$LOG_FILE"
df -h "$HF_CACHE_DIR" | tee -a "$LOG_FILE"
echo "[prefetch] log saved to $LOG_FILE"
