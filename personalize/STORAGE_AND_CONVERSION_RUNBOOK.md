# FITQ 2.0 Storage, Thermal & Conversion Runbook (`ubuntuserver.local`)

This runbook captures the **live, verified** storage layout, hardware/thermal controls, audit-hardened FITQ 2.0 conversion profiles, smoke-test candidates, and exact commands to convert, heal, verify, and evaluate **DeepSeek-V4.1-Flash-1214** and **Hy4.1-flash** on `ubuntuserver.local` once `_fitq2_C.so` passes validation.

> **Live Service Safety:** Do **not** stop `deepseek-hosted.service`, `llm-router.service`, or `a100-idle-clock.service` until Alex gives explicit green light to begin conversion. Never stop `a100-fan-control.service`.

---

## 1. Live `ubuntuserver.local` Hardware, Services & Storage Map (Verified `2026-12-26`)

### Compute & Memory
- **GPUs:** `2× NVIDIA A100 80GB PCIe` (`160.0 GiB` total VRAM, compute capability `8.0`, FP64 tier `1/2`, power cap `250 W` per card via `a100-tune.service`):
  - **GPU 0 (`0000:01:00.0`):** `128 SMs` (active BAR0 HBM `2133 MHz` / `ndiv=79`, `1410 MHz` core)
  - **GPU 1 (`0000:49:00.0`):** `124 SMs` (active BAR0 HBM `2133 MHz` / `ndiv=79`, `1410 MHz` core)
  - *Historical ECC baseline:* `0/0` volatile CE/UE across both GPUs; `2` historical lifetime `remapped_rows.uncorrectable` per GPU (`0:0,2 1:0,2`). Any non-zero volatile CE/UE or remapped-row delta aborts conversion and blocks auto-restart.
  - *Current live occupancy:* `deepseek-hosted.service` (`vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4`) uses `~78.7–80.5 GiB` per GPU while serving.
- **CPU / Host RAM / `/dev/shm`:** `64` threads, **`152.8 GiB` host RAM** (`~112.4 GiB` available for Linux page cache alongside serving overhead; `~140+ GiB` available while serving is stopped), **`76.4 GiB` `/dev/shm`** (0% used), **`76.4 GiB` `/tmp`** (tmpfs), `23 GiB` swap (0% used).
- **CUDA Toolkit & FITQ Environment:** `nvcc 13.3` (`/usr/local/bin/nvcc`). `/home/alex/work/fitq/.venv` runs **`fitq 2.0.2`** on local branch `fitq-2.0.1-dsv41-opt` (`c36cae3`, upstream `v2.0.2` + `wide_fp64_to_host()` VRAM reclaim) with **`torch_cuda=True`** already installed.

### Live Systemd Units & Exclusive GPU Lock (Verified)
- **`deepseek-hosted.service`** (user unit: `systemctl --user stop/start deepseek-hosted.service`): launches `vllm-dsv41-fitq` under `/usr/bin/flock --nonblock --no-fork /home/alex/strata-deepseek-test-20261024/experiment.lock`.
- **`deepseek-autorecover.timer` / `deepseek-autorecover.service`** (user unit, fires every 30s with `AUTORECOVER_LIVE=1`): checks `/proc/locks` on **`/home/alex/strata-deepseek-test-20261024/experiment.lock`** and backs off (`STOP, lock_held`) whenever an exclusive `flock` is held on that file.
- **`llm-router.service`** (system unit: `sudo -n systemctl stop/start llm-router.service`): model switcher on `:8012`.
- **`a100-idle-clock.service`** (system unit, `BindsTo=llm-router.service`): drops HBM to `756 MHz` when idle; `ExecStopPost` runs `a100-idle-clock.py --restore` back to `2133 MHz`. Live status lives at `/var/lib/a100-idle-clock/status.json` (root-readable via `sudo -n cat`).
- **`a100-fan-control.service`** (system unit): controls `nct6798 pwm6` (`W_PUMP+`) using `max(core, hbm - 12)`. **NEVER stop this service.**

### Mounted Linux Storage Topology

| Mountpoint | Device | Drive Model & Bus | Media | Total | Baseline Free (Pre-Prefetch) | Current Contents / Role |
|---|---|---|---|---:|---:|---|
| **`/`** | `nvme0n1p3` (LUKS+LVM) | **Samsung SSD 990 PRO 2TB** (PCIe NVMe) | SSD (`ROTA=0`) | 1.8T (`1,830 GiB`) | **`~1,103 GB`** (`1.0 TiB`) | OS, `/home/alex`, `/home/alex/work/fitq2_convert_work`, Docker images |
| **`/data2`** | `sdb1` | **Samsung SSD 850 1TB** (SATA SSD) | SSD (`ROTA=0`) | 916G | **`~636 GB`** (`592 GiB`) | `/data2/models/...` (final FITQ 2.0 checkpoint output), `/data2/alex-backups`, `/data2/alex/models` (`124G` old GGUFs) |
| **`/data`** | `sda1` | **ST2000DM006 2TB** (SATA HDD) | HDD (`ROTA=1`) | 1.8T | **`~1,718 GB`** (`1.6 TiB`) | `/data/hf_cache` (510.3 GB `DeepSeek-V4.1-Flash-1214` source prefetch), `/data/fitq2_real_test`, `/data/libvirt-images` |
| **`/mnt/ple`** | `nvme1n1p7` | **SHPP41-2000GM 2TB** (PCIe NVMe) | SSD (`ROTA=0`) | 227G | **`38 GiB`** | Live `dsv41-engram` (`190G`, 2× 95G shards used by `deepseek-hosted`). *(Do NOT touch `nvme1n1p4` NTFS.)* |

**Total Linux free disk before prefetch (zero deletions):** **`~3.45 TB`** across `/`, `/data2`, and `/data`!

---

## 2. Audit-Hardened DeepSeek-V4.1 Profiles & Exact Peak Budgets (`SERVING_INTEGRATION_AUDIT.md`)

All defaults in [`personalize/run_dsv41_fitq2_convert.sh`](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/run_dsv41_fitq2_convert.sh) incorporate the P0/P1 audit findings:
- **P0-1 (`--table fq6` default):** `fitq` writes DeepSeek-V4.1's Engram table as **`393.23 GB` BF16** under `--table exact` (NOT `196.61 GB` FP8!), yielding `~549.5 GB` total disk on `/data2` and `3.26×` host RAM page-cache oversubscription. Defaulting to **`--table fq6`** shrinks Engram to **`149.00 GB`** (`~305.2 GB` total on `/data2`, ~81% resident in `112.4 GiB` page cache). Passing `--table exact` raises the `/data2` free-space gate from `400 GB` -> `600 GB` and warns loudly.
- **P0-2 (Live TP=2 VRAM `+3.11 GiB/GPU` overhead above `fitq plan`):** Replicated norms/router, FP8->BF16 casts, CUDA/NCCL context, CUDA graphs, and PyTorch allocator add **`+3.11 GiB/GPU`** (`+6.22 GiB` total) over `fitq plan` weights. Two validated serving profiles are built into `--profile`:
  - **`--profile dspark-1p95` (DEFAULT):** `--bpw 1.95 --drafter fq6 --table fq6 --vision exact --max-expert-codes 3` -> **`74.55–75.53 GiB/GPU`** live TP=2 VRAM with DSpark MTP -> **`3.27–4.25 GiB/GPU` KV (`~2.9M–4.0M` NVFP4 KV tokens)**.
  - **`--profile nodspark-2p10`:** `--bpw 2.10 --drafter omit --table fq6 --vision exact --max-expert-codes 3` -> **`75.34–76.33 GiB/GPU`** live TP=2 VRAM without MTP -> **`2.47–3.45 GiB/GPU` KV (`~2.2M–3.3M` NVFP4 KV tokens)**.
- **P0-3 (`--vision exact` default):** Current vLLM `deepseek_v4_vl.py` does not load FITQ-quantized ViT weights (`--vision fq6` risks uninitialized ViT weights). **`--vision exact`** costs only `~0.88 GB` BF16 on disk and **`0.00 GiB` GPU VRAM** with `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`.
- **P1-4 (`--max-expert-codes 3` default):** `--max-expert-codes 1` silently disables within-layer personalization (`+20.4%` sensitivity damage and `2.10 -> 1.976` bpw drop). Both `fitq plan` and `fitq convert` now pass **`--max-expert-codes 3`** identically.

### Model & Profile Footprint Comparison

| Model & Profile | Orig HF Weights | Work / Scratch (`--work` + `--scratch-dir`) | Final Output (`OUT`) | **Peak Total Disk** | Live TP=2 VRAM / GPU *(incl. +3.11 GiB)* | Host Table (`RAM/SSD`) |
|---|---:|---:|---:|---:|---:|---:|
| **DSv4.1 `--profile dspark-1p95`** *(DEFAULT: `1.95 bpw`, `--table fq6`, `--drafter fq6`, `--vision exact`, `--max-expert-codes 3`)* | `510.3 GB` | `539.0 GB` *(incl. `111.8 GB` fused `H_out`)* | **`~295.0 GB`** (`~146.0 GB` GPU+MTP+vis + `149.0 GB` `fq6` Engram) | **`~1,344 GB`** | **`74.55–75.53 GiB/GPU`** *(~2.9M–4.0M NVFP4 KV)* | `149.0 GB` (`fq6`, ~81% RAM-hot) |
| **DSv4.1 `--profile nodspark-2p10`** *(`2.10 bpw`, `--table fq6`, `--drafter omit`, `--vision exact`, `--max-expert-codes 3`)* | `510.3 GB` | `539.0 GB` | **`~297.8 GB`** (`~148.8 GB` GPU+vis + `149.0 GB` `fq6` Engram) | **`~1,347 GB`** | **`75.34–76.33 GiB/GPU`** *(~2.2M–3.3M NVFP4 KV)* | `149.0 GB` (`fq6`, ~81% RAM-hot) |
| **DSv4.1 `--table exact`** *(override ONLY; requires `>= 600 GB` free on `/data2`)* | `510.3 GB` | `539.0 GB` | **`~540–550 GB`** (`393.23 GB` BF16 Engram!) | **`~1,599 GB`** | Same per-GPU VRAM | `393.2 GB` (`exact` BF16, 3.26× RAM!) |
| **Hy4.1-flash** `--bpw 4.0 --table int8 --drafter fq6 --vision exact` | `440.5 GB` | `168.9 GB` *(incl. `105.2 GB` fused `H_out`)* | **`146.3 GB`** (`81.6 GB` GPU+MTP+vis + `64.7 GB` `int8row`) | **`755.7 GB`** | **`~41.0 GiB/GPU`** *(~86 GiB KV)* | `64.7 GB` (`int8`) |

### Recommended 3-Drive Placement (Zero Deletions, Full Crash-Resumability!)

Because `HF_HOME`, `--work`/`--scratch-dir`, and `OUT` live on three independent drives (and `fitq` writes atomic temp files inside each target directory, avoiding cross-device `EXDEV`), **DeepSeek-V4.1's `~1,344 GB` peak fits cleanly without `--low-disk-noresume` and without deleting any live files**:

| Role | Path | Drive | Required | Baseline Free | **Free at Peak** | Peak Use % | Rationale |
|---|---|---|---:|---:|---:|---:|---|
| **Source HF Cache (`HF_HOME`)** | `/data/hf_cache` | `/data` (2 TB SATA HDD) | `510.3 GB` | `~1,718 GB` | `~1,208 GB` | `~40%` | Sequential layer reads (`~13 GB/layer`, zero bottleneck vs ~25h compute) |
| **Hot Work & Scratch (`--work`, `--scratch-dir`)** | `/home/alex/work/fitq2_convert_work/<profile>` & `.../fitq2_convert_scratch/<profile>` | `/` (`990 PRO` NVMe) | `539.0 GB` | `~1,103 GB` | `~564 GB` | `~71%` | PCIe Gen4 NVMe bandwidth for random `H_out`/Hessian spill & resumable checkpoints |
| **Final FITQ 2.0 Output (`OUT`)** | `/data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-<bpw>bpw-<profile>-personal` | `/data2` (`Samsung 850` SATA SSD) | `~295–298 GB` (`fq6`) | `~636 GB` | `~338 GB` | `~63%` | Fast SATA SSD (`~500 MB/s`) with `~338 GB` headroom; auto-verified before work cleanup |

> **DO NOT delete** `/home/alex/dsv41-a100-qual-20261125/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-V2-FITQ-t3` (`144 GB`) or `/mnt/ple/dsv41-engram` (`190 GB`) until the new FITQ 2.0 checkpoint is verified and qualified in production. Never use `--low-disk-noresume` on `ubuntuserver.local`.

---

## 3. Staged Remote Assets on `ubuntuserver.local` (Verified)

All personalization inputs and guarded scripts are staged under `/home/alex/work/fitq/personal/`:
- `/home/alex/work/fitq/personal/personal_calib.jsonl` (289 docs, 674K tokens, 0 secrets)
- `/home/alex/work/fitq/personal/personal_eval.jsonl` (61 strictly disjoint docs, 159K tokens, 0 overlap)
- `/home/alex/work/fitq/personal/prefetch_dsv41_orig.sh` (resumable 510.3 GB prefetch into `/data/hf_cache`)
- `/home/alex/work/fitq/personal/run_dsv41_fitq2_convert.sh` (hardened P0/P1 guarded conversion wrapper)
- `/home/alex/work/fitq` on branch `fitq-2.0.1-dsv41-opt` (`c36cae3`, `fitq 2.0.2`, `torch_cuda=True`)

---

## 4. Tiny / Real FITQ 2.0 Loader Smoke-Test Candidates

1. **Tiny Local Conformance Fixtures (`< 1.2 MiB`, already on `ubuntuserver.local`):**
   - `/home/alex/work/fitq/vectors_v2/single/` (`~48 KiB`), `/home/alex/work/fitq/vectors_v2/sharded/` (`~90 KiB`), `/home/alex/work/fitq/vectors_v2/e2e_256x512/` (`~1.1 MiB`).
2. **Staged Real Single MoE Shard (already on `ubuntuserver.local`):**
   - `/data/fitq2_real_test/dsv41_sample/model-00004-of-00054.safetensors` (`4.295 GB`, real `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` routed MoE layer, bit-exact verified against `reader2`).
3. **Full Published HF FITQ 2.0 Repos (metadata audited only; none `<= 2 GiB`):**
   - `abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw` (`25.18 GiB`), `Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw` (`46.94 GiB`), `Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw` (`50.96 GiB`), `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` (`334.24 GiB`).

---

## 5. Hardware, Lock & Watchdog Guardrails in `run_dsv41_fitq2_convert.sh` (P0-6 & P1-5)

Before launching any GPU compute (`--confirm-live` only), [`personalize/run_dsv41_fitq2_convert.sh`](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/run_dsv41_fitq2_convert.sh) enforces:
1. **Decimal-GB disk checks (`df -PB1`):** `>= 600 GB` on `/` NVMe, `>= 400 GB` on `/data2` (`>= 600 GB` if `--table exact`), and `>= max(50, 550 - cached)` GB on `/data`.
2. **Pre-run ECC & cooling check:** `a100-fan-control.service` active; `0/0` volatile CE/UE across both GPUs; baseline `remapped_rows` recorded (`0:0,2 1:0,2`).
3. **Race-free service teardown + `experiment.lock` acquisition:**
   - Stops `a100-idle-clock.service` and `llm-router.service` via `sudo -n systemctl stop`.
   - Stops `deepseek-hosted.service` cleanly via `systemctl --user stop deepseek-hosted.service` (with `docker stop -t 60 deepseek-hosted` fallback).
   - Immediately acquires exclusive `flock` (FD 9) on **`/home/alex/strata-deepseek-test-20261024/experiment.lock`**, preventing `deepseek-autorecover.timer` (30s poll) from restarting `deepseek-hosted.service`. All child processes (`fitq`, watchdog, `tail`) close FD 9 (`exec 9>&-`) so lock release is instantaneous.
4. **Live BAR0 HBM clock verification (`verify_active_hbm_clocks`):**
   - Runs `sudo -n /usr/bin/python3 -I -B /usr/local/libexec/a100-idle-clock.py --restore`.
   - Verifies `/var/lib/a100-idle-clock/status.json` (via `sudo -n cat`) has `hbm_faulted != true` and `hbm_is_idle != true`.
   - Verifies live `sudo -n /usr/bin/python3 -I -B /usr/local/libexec/a100-tune.py --status` reports `bar0.mhz >= 1800 MHz`, `uniform_pll == true`, and `0/0` volatile ECC on both GPUs, plus `<= 500 MiB` VRAM used.
5. **Active 30s hardware watchdog (P1-5):**
   - Monitors both GPUs, `a100-fan-control.service`, RAM, and `/`, `/data`, `/data2` every 30 seconds.
   - **Actively sends `SIGTERM` to `fitq convert` (`$FITQ_PID`)** if ANY of:
     - volatile `CE > 0` or `UE > 0`
     - `remapped_rows` changes from pre-run baseline
     - `a100-fan-control.service` becomes inactive
     - GPU core temp `>= 82°C` or HBM temp `>= 88°C` (early warning logged at `76°C / 85°C`)
     - Free space on `/`, `/data`, or `/data2` drops `< 30 GB`
6. **`trap cleanup_and_restore EXIT INT TERM` with `set +e` & ECC-gated restart:**
   - Terminates `$FITQ_PID`, watchdog, and `tail` cleanly; keeps `a100-fan-control.service` active.
   - Runs `check_ecc_zero "post"` and releases `experiment.lock` FD 9 **before** restarting `deepseek-hosted.service`.
   - **ONLY restarts `deepseek-hosted.service`, `llm-router.service`, and `a100-idle-clock.service` if post-run volatile ECC is `0/0` and `remapped_rows` are unchanged.** On any ECC fault, leaves live GPU serving STOPPED and exits `98`.

---

## 6. Ready-to-Execute Commands on `ubuntuserver.local`

### Stage 0: Safe CPU-Only Preflight (`--dry-run`, zero GPU/lock/service touch)
```bash
# Default DSpark MTP profile (1.95 bpw, fq6 table & drafter, exact vision, 3 expert codes):
bash /home/alex/work/fitq/personal/run_dsv41_fitq2_convert.sh --dry-run --profile dspark-1p95

# No-DSpark higher-bpw profile (2.10 bpw, fq6 table, omit drafter, exact vision, 3 expert codes):
bash /home/alex/work/fitq/personal/run_dsv41_fitq2_convert.sh --dry-run --profile nodspark-2p10
```

### Stage 1: Full Guarded Conversion + Mandatory Verify + Dual-Suite Eval (Run Inside `tmux` After Alex Approval)
```bash
# Recommended default: DSpark MTP 1.95 bpw (74.6-75.5 GiB/GPU, 2.9M-4.0M NVFP4 KV tokens)
tmux new -s fitq2-convert
bash /home/alex/work/fitq/personal/run_dsv41_fitq2_convert.sh \
  --confirm-live \
  --profile dspark-1p95 \
  --run-eval

# Alternative: No-DSpark 2.10 bpw (75.3-76.3 GiB/GPU, 2.2M-3.3M NVFP4 KV tokens)
bash /home/alex/work/fitq/personal/run_dsv41_fitq2_convert.sh \
  --confirm-live \
  --profile nodspark-2p10 \
  --run-eval
```

### Stage 2: Optional Standalone `fitq plan --time-probe`, `fitq heal`, `fitq verify`, and `fitq eval`
```bash
export FITQ=/home/alex/work/fitq/.venv/bin/fitq
export HF_HOME=/data/hf_cache
export PERS_CALIB=/home/alex/work/fitq/personal/personal_calib.jsonl
export PERS_EVAL=/home/alex/work/fitq/personal/personal_eval.jsonl
export OUT_DIR=/data2/models/DeepSeek-V4.1-Flash-1214-FITQ2-1.95bpw-dspark-1p95-personal

# Real-hardware timing probe (~1-2 min once GPUs are free and HF cache is complete):
$FITQ plan deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --bpw 1.95 --table fq6 --drafter fq6 --vision exact --max-expert-codes 3 \
  --personalize "$PERS_CALIB" --heal --gpus 0,1 --time-probe

# Standalone +0 B heal rollback (if personalized heal ever needs reverting):
$FITQ heal "$OUT_DIR" --revert "$OUT_DIR/pre_personal_heal_rollback.safetensors"

# Ship gate verification:
$FITQ verify "$OUT_DIR" --json

# Single-pass dual-suite held-out eval (general 7-domain + Alex's strictly disjoint personal suite):
$FITQ eval deepseek-ai/DeepSeek-V4.1-Flash-1214 "$OUT_DIR" \
  --suite default_eval=default \
  --suite personal="$PERS_EVAL" \
  --gpus 0,1 --max-ram 112G --out-dir "$OUT_DIR/evals"
```

### Stage 3: Hy4.1-flash Personalized `4.0 bpw` (Future Follow-On Run)
```bash
$FITQ convert tencent/Hy4.1-flash \
  /data2/models/Hy4.1-flash-FITQ2-4.00bpw-personal \
  --bpw 4.0 --table int8 --drafter fq6 --vision exact --max-expert-codes 3 \
  --personalize "$PERS_CALIB" --heal \
  --work /home/alex/work/fitq2_convert_work/hy41-4p00 \
  --scratch-dir /home/alex/work/fitq2_convert_scratch/hy41-4p00 \
  --max-ram 112G --gpus 0,1 -y
```
