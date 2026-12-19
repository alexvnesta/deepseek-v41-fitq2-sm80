#!/usr/bin/env bash
# Prune the NVMe L3 KV tier of deepseek-hosted (vLLM fs tier never evicts on its own).
# Deleting a block file is safe: the engine treats a missing block as a load failure and recomputes
# (kv_load_failure_policy=recompute). Runs as root inside the container because the files are root-owned.
set -euo pipefail
MAX_AGE_MIN="${MAX_AGE_MIN:-1440}"   # drop blocks not written in the last 24 h
CAP_GIB="${CAP_GIB:-120}"            # then delete oldest-first until the tier is under this size
C=deepseek-hosted

if ! docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null | grep -q true; then
  echo "prune-kv-l3: $C not running; nothing to do"
  exit 0
fi

docker exec -i "$C" python3 - "$MAX_AGE_MIN" "$CAP_GIB" <<'EOF'
import os, sys, time
root = "/kv-l3"
max_age_s = int(sys.argv[1]) * 60
cap = int(sys.argv[2]) * 2**30
now = time.time()
files, removed, freed = [], 0, 0
for dp, _, fns in os.walk(root):
    for fn in fns:
        p = os.path.join(dp, fn)
        try:
            st = os.stat(p)
        except FileNotFoundError:
            continue
        if now - st.st_mtime > max_age_s:
            try:
                os.remove(p); removed += 1; freed += st.st_size
            except FileNotFoundError:
                pass
        else:
            files.append((st.st_mtime, st.st_size, p))
total = sum(s for _, s, _ in files)
files.sort()
for _, s, p in files:
    if total <= cap:
        break
    try:
        os.remove(p); removed += 1; freed += s; total -= s
    except FileNotFoundError:
        pass
for dp, dns, fns in os.walk(root, topdown=False):
    if dp != root and dp.count(os.sep) > root.count(os.sep) + 1 and not os.listdir(dp):
        try:
            os.rmdir(dp)
        except OSError:
            pass
print(f"prune-kv-l3: removed {removed} files ({freed / 2**30:.2f} GiB); tier now {total / 2**30:.2f} GiB")
EOF
