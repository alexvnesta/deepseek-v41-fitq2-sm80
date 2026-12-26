# DeepSeek-V4.1 Prefetch & `Morrowmake/fitq` Optimization Branch Log

> **Timestamp:** `2026-12-26T21:39Z` | **Host:** `ubuntuserver.local` | **GPU Impact:** Zero (live `deepseek-hosted` untouched at `~79.8 GiB/GPU`)

---

## 1. Live `deepseek-ai/DeepSeek-V4.1-Flash-1214` (510.31 GB) Background Prefetch

- **Command:** `nohup bash /home/alex/work/fitq/personal/prefetch_dsv41_orig.sh > /home/alex/work/fitq/personal/prefetch_dsv41.log 2>&1 < /dev/null &`
- **Wrapper PID:** `915564` (saved in `/home/alex/work/fitq/personal/prefetch_dsv41.pid`)
- **Python / `hf-xet` Worker PID:** `915599` (`/home/alex/work/fitq/.venv/bin/python - deepseek-ai/DeepSeek-V4.1-Flash-1214 /data/hf_cache 6 0`)
- **Target Repo & Revision:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaad349c28fa53ee02584ff0b48c1728522` (`85` files, `48` `.safetensors` shards, `510.31 GB` / `475.26 GiB`)
- **Destination:** `HF_HOME=/data/hf_cache` (`/data` 2 TB drive, `1,672 GB` free)
- **Logs:**
  - Wrapper stdout/stderr: `/home/alex/work/fitq/personal/prefetch_dsv41.log`
  - Timestamped transfer log: `/data/hf_cache/logs/prefetch_20261226T213523Z.log`
  - `hf-xet` telemetry log: `/data/hf_cache/xet/logs/xet_20261226T213524439+0000_915599.log`
- **Observed Live Telemetry (`21:39:04Z` -> `21:39:24Z`, ~4 min elapsed):**
  - `13.11 GB` -> `13.74 GB` (`+625.6 MB / 10s = 62.56 MB/s`) -> `14.37 GB` (`+630.0 MB / 10s = 63.00 MB/s`)
  - **Sustained wire rate:** **`~62.8 MB/s` (`~502 Mbps`)** over 62–64 concurrent IPv4 streams, `success_ratio = 1.000`, `0` errors
  - **Flushed on `/data/hf_cache` at 4 min:** `7.8 GB` (`36/85` files completed; remaining large shards actively streaming)
  - **Projected Completion ETA:** `~2h 12m` from `21:39Z` (`~23:51Z`)

### Quick Monitor / Safe Stop Commands (Never use `pkill`)
```bash
# Check live progress & recent Xet throughput
ssh ubuntuserver.local 'ps -fp 915564 915599; du -sh /data/hf_cache; grep "observed bytes sent so far" /data/hf_cache/xet/logs/xet_* | tail -n 3; tail -n 5 /home/alex/work/fitq/personal/prefetch_dsv41.log'

# Stop cleanly by exact PID if ever needed (100% resumable via re-running prefetch_dsv41_orig.sh)
ssh ubuntuserver.local 'kill 915599 915564'
```

---

## 2. `ubuntuserver.local:/home/alex/work/fitq` Branch & PR `#71` / `#72` Audit

### Branch State (Preserves `v2.0.1` Intact)
- **`main` (untouched):** `ee2a20d` (`tag: v2.0.1`)
- **`fitq-2.0.1-dsv41-opt` (active HEAD):** **`c36cae3`** (based cleanly on upstream `v2.0.2` **`d39814e`** + 1 surgical 10-line VRAM reclaim commit)

### What Upstream `v2.0.2` (`d39814e`) Already Shipped
Fetching `origin/main` revealed upstream **`v2.0.2`** (`d39814e`) already shipped with **zero `FORMAT.md` / wire-format changes** (`git diff ee2a20d..v2.0.2 -- FORMAT.md fitq/format/ check_spec_20.py reader2/` is empty) and already includes **PR `#72`** plus several high-impact DeepSeek-V4.1 / A100 80 GB ECC fixes:
- **PR `#72`** (`06aa611`, polished in `c68a1d3`): `_RowGatherFn` row-wise deterministic sparse-attention gather backward (`index_select` forward + FP32 `index_add_` backward) in `fitq/convert/families/deepseek_v41.py` — avoids `512×` head-dim-expanded deterministic `gather_backward` during `fisher_sens` with 0-bit exact parity.
- **PR `#68`** (`1d9b7e4`): Recognizes `79.3 GiB` ECC 80 GB GPUs (`2× A100 80GB`) and skips host-RAM `G_cur` cap when GPU-resident.
- **PR `#69`** (`a6326db`): Honors `PLE_CACHE_BYTES` / `max_bytes` and chunks large DeepSeek-V4.1 Engram FP32 fetches (`262,144` rows/chunk, capping transient RAM spikes on 152 GiB host).
- **PR `#70`** (`9af9555`): Eliminates `shared_experts` `open_readonly` eviction TOCTOU race and keeps 4 disk blobs.
- **PR `#73`** (`24516ce`): Defers unshared 3D expert stand-ins past layer backward and evicts carry/spill page cache via `POSIX_FADV_DONTNEED`.
- **PR `#80`** (`1a24c82`): Reclaims PyTorch `CachingHostAllocator` pinned host Shmem (`release_pinned_host_cache()`) and adds `FITQ_STREAM_PIN=0` opt-out.
- **Issue `#66`** (`c68a1d3`): Fixes eager `torch.cuda.Stream` allocation on cache hits and hardens `cuSOLVER`/multi-stream VRAM flush + recovery.

### PR `#71` Review & Surgical Commit `c36cae3`
- Upstream PR `#71` (`state=closed, merged=False`, branch head reset to `d39814e`) originally had two parts:
  1. *Heterogeneous GPU wide-dense shard deferral:* Not applicable to our homogeneous `2× A100 80GB` server (where both cards have identical `79.3 GiB` ECC VRAM).
  2. *`gc.collect() + torch.cuda.empty_cache()` VRAM reclaim inside `wide_fp64_to_host()` before offloading wide FP64 (`w >= 8192`, e.g., DeepSeek-V4.1 `32K wq_b`, requiring ~40 GiB for 4× FP64 matrices + headroom) to CPU RAM:* **Still missing from `v2.0.2` (`fitq/convert/runner.py:414`)**.
- **Applied as commit `c36cae3`** (`fitq/convert/runner.py`, `+10` lines):
  - Zero overhead on the fast path (`(free_b + cached_free) >= (need_b + headroom_b)` returns `False` immediately without touching `gc` or `empty_cache`).
  - Only when a `> 20 GiB` GPU looks too tight for wide FP64 (`width >= 8192`), calls `gc.collect()` + `torch.cuda.empty_cache()` and re-checks `_cap_mem_get_info()` before falling back to host RAM.
  - Zero binary-format, math, or model-name assumptions.

---

## 3. CPU-Only Verification Results (`CUDA_VISIBLE_DEVICES=""`, Zero GPU Touch)

| Check | Result | Notes |
|---|---|---|
| `.venv/bin/fitq --version` | **PASS** | `fitq 2.0.2` (editable from `/home/alex/work/fitq` @ `c36cae3`) |
| `check_spec_20.py` | **PASS** | 19 vectors + signed-i8 + A8 ties + v2 container alignment/invariance |
| `check_spec_20.py --plant-fault` | **PASS** | Failed loudly with non-zero exit as required |
| `reader2/fitq_read.py --vectors-v2 FORMAT.md` | **PASS** | `v2 weights_sha256`, 33/33 single & sharded, 15/15 `e2e_256x512`, `0` diffs |
| `reader2/fitq_read.py --check vectors_v2/EXPECTED.json` | **PASS** | `2 files, 0 failures` |
| `wide_fp64_to_host` reclaim mock unit test (3 cases) | **PASS** | Verified reclaim-saves-GPU, no-op fast path, and still-tight offload |
| CPU `pytest` (10 suites incl. `test_deepseek_v41_row_gather.py`, `test_deepseek_v41_family.py`, `test_fisher_*`, `test_shared_offload_ram.py`, `test_solver_dp.py`, `test_format_storage.py`, `test_w12_*`) | **124 passed, 2 skipped, 1 pre-existing CPU-only mock leak** | Single failure is upstream `test_issue66_multistream_cache_fallback_and_hinv_cusolver_recovery` (leaves `torch.eye` monkeypatched when part (c) runs on CPU under `CUDA_VISIBLE_DEVICES=""`; unrelated to `c36cae3`). All DeepSeek-V4.1 `_RowGatherFn`, Engram cache, Fisher, solver, and format tests **100% PASS**. |
| `bash /home/alex/work/fitq/personal/run_dsv41_fitq2_convert.sh --dry-run` | **PASS** | `torch_cuda=True`, `0/0` volatile ECC, `a100-fan-control` active, `fitq plan --bpw 2.10 --table exact --personalize ...` PASS (`warnings=[]`) |
