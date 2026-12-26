# FITQ 2.0 Storage, Thermal & Conversion Runbook (`ubuntuserver.local`)

This runbook captures the **live, verified** storage layout, hardware/thermal controls, FITQ 2.0 CLI flags, smoke-test candidates, and exact commands to convert, heal, verify, and evaluate **DeepSeek-V4.1-Flash-1214** and **Hy4.1-flash** on `ubuntuserver.local` once `_fitq2_C.so` passes validation.

> **Live Service Safety:** Do **not** stop `llm-router.service` / `deepseek-hosted` or `a100-idle-clock.service` until Alex gives explicit green light to begin conversion. Never stop `a100-fan-control.service`.

---

## 1. Live `ubuntuserver.local` Hardware & Storage Map (Verified `2026-12-26`)

### Compute & Memory
- **GPUs:** `2× NVIDIA A100 80GB PCIe` (`160.0 GiB` total VRAM, compute capability `8.0`, FP64 tier `1/2`, power cap `250 W` per card via `a100-tune.service`; card 0 `0000:01:00.0` 124 SMs, card 1 `0000:49:00.0` 128 SMs).
  - *Current live occupancy:* `deepseek-hosted` (`vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4`) uses `~80.5 GiB` on GPU 0 and `~80.3 GiB` on GPU 1 (`< 1 GiB` free while serving).
- **CPU / Host RAM / `/dev/shm`:** `64` threads, **`152.8 GiB` host RAM** (`77.5 GiB` available while `deepseek-hosted` runs; `~140+ GiB` available once `llm-router` + `deepseek-hosted` stop), **`76.4 GiB` `/dev/shm`** (0% used), **`76.4 GiB` `/tmp`** (tmpfs), `23 GiB` swap (0% used).
- **CUDA Toolkit:** `nvcc 13.3` (`/usr/local/bin/nvcc`).

### Mounted Linux Storage Topology

| Mountpoint | Device | Drive Model & Bus | Media | Total | Used | **Available** | Current Contents / Role |
|---|---|---|---|---:|---:|---:|---|
| **`/`** | `nvme0n1p3` (LUKS+LVM) | **Samsung SSD 990 PRO 2TB** (PCIe NVMe) | SSD (`ROTA=0`) | 1.8T (`1,830 GiB`) | 728G | **`1.1T` (`1,027 GiB` / ~1,103 GB)** | OS, `/home/alex` (`257G`, incl. live FITQ-v1 DeepSeek `144G` + KV-L3 `18G`), Docker images (`121.5G`, `61G` reclaimable) |
| **`/data2`** | `sdb1` | **Samsung SSD 850 1TB** (SATA SSD) | SSD (`ROTA=0`) | 916G | 316G | **`592 GiB` (~636 GB)** | `/data2/alex-backups` (`141G`), `/data2/alex/models` (`124G` old Qwen3.8 GGUFs), `/data2/archived-root-data` (`41G`), `/data2/llm-models/glm53-production` (`5.7G`) |
| **`/data`** | `sda1` | **ST2000DM006 2TB** (SATA HDD) | HDD (`ROTA=1`) | 1.8T | 202G | **`1.6 TiB` (~1,718 GB)** | `/data/libvirt-images` (`58G`), `/data/docker`, `/data/containerd`, `/data/drugadopt-methods-public` (`4.5G`), `/data/scratch` (`3.3G`) |
| **`/mnt/ple`** | `nvme1n1p7` | **SHPP41-2000GM 2TB** (PCIe NVMe) | SSD (`ROTA=0`) | 227G | 190G | **`38 GiB`** | Live `dsv41-engram` (`190G`, 2× 95G shards used by `deepseek-hosted`). *(Note: `nvme1n1p4` is a `1.6T` NTFS Windows partition — do NOT touch.)* |

**Total immediately free Linux disk (zero deletions):** **`~3.45 TB`** across `/`, `/data2`, and `/data`!

---

## 2. Exact Peak Disk Budgets & Multi-Drive Split Plan (Zero `--low-disk-noresume` Needed!)

All footprint numbers below come directly from header-only `fitq plan <MODEL> ... --gpus 0,1 --json` on `ubuntuserver.local` (`fitq 2.0.1`):

### Model Footprint Comparison

| Model & Target | Orig HF Weights | Work / Scratch (`--work` + `--scratch-dir`) | Final Output (`OUT`) | **Peak Total Disk** | GPU Text VRAM (`TP=2`) | Host Table (`RAM/NVMe`) | `fitq plan` Host RAM / GPU VRAM |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1214** `--bpw 2.1 --table exact` *(fits 2× A100 160 GiB w/ ~22 GiB KV)* | `510.3 GB` | `539.0 GB` *(incl. `111.8 GB` fused `H_out`)* | **`352.9 GB`** (`156.2 GB` GPU + `196.6 GB` exact Engram) | **`1,402.2 GB`** (~1,403 GB) | **`137.8 GiB`** (`145.5 GiB` w/ MTP+vis) | `196.6 GB` (`exact`) | `72.9 GiB` RAM / `92.6 GiB` VRAM |
| **DeepSeek-V4.1-Flash-1214** `--size 138G --table exact` (`1.83 bpw`, ~39 GiB KV headroom) | `510.3 GB` | `539.0 GB` | **`334.6 GB`** (`138.0 GB` GPU + `196.6 GB` Engram) | **`1,383.9 GB`** | **`120.8 GiB`** (`128.5 GiB` w/ MTP+vis) | `196.6 GB` (`exact`) | `72.9 GiB` RAM / `92.6 GiB` VRAM |
| **DeepSeek-V4.1-Flash-1214** `--bpw 2.1 --table fq6` *(compressed Engram)* | `510.3 GB` | `539.0 GB` | **`305.2 GB`** (`156.2 GB` GPU + `149.0 GB` `fq6` Engram) | **`1,354.5 GB`** | **`137.8 GiB`** | `149.0 GB` (`fq6`) | `72.9 GiB` RAM / `92.6 GiB` VRAM |
| **DeepSeek-V4.1-Flash-1214** `--bpw 2.6 --table exact` *(matches Morrowmake release; exceeds 160 GiB VRAM without offload)* | `510.3 GB` | `539.0 GB` | **`387.1 GB`** (`190.5 GB` GPU + `196.6 GB` Engram) | **`1,436.4 GB`** | `169.7 GiB` | `196.6 GB` (`exact`) | `72.9 GiB` RAM / `92.6 GiB` VRAM |
| **Hy4.1-flash** `--bpw 4.0 --table int8` *(fits 2× A100 w/ ~86 GiB KV)* | `440.5 GB` | `168.9 GB` *(incl. `105.2 GB` fused `H_out`)* | **`145.8 GB`** (`81.1 GB` GPU + `64.7 GB` `int8row` table) | **`755.2 GB`** | **`73.6 GiB`** (`75.6 GiB` w/ MTP+vis) | `64.7 GB` (`int8`) | `35.2 GiB` RAM / `41.5 GiB` VRAM |
| **Hy4.1-flash** `--bpw 5.0 --table int8` *(fits 2× A100 w/ ~65 GiB KV)* | `440.5 GB` | `168.9 GB` | **`166.5 GB`** (`101.8 GB` GPU + `64.7 GB` table) | **`775.9 GB`** (~765 GB avg) | `92.8 GiB` (`94.8 GiB` w/ MTP+vis) | `64.7 GB` (`int8`) | `35.2 GiB` RAM / `41.5 GiB` VRAM |
| **Hy4.1-flash** `--bpw 4.0 --table exact` *(zero table loss, 126.7 GB BF16 table)* | `440.5 GB` | `168.9 GB` | **`207.8 GB`** (`81.1 GB` GPU + `126.7 GB` `exact` table) | **`817.2 GB`** | **`73.6 GiB`** | `126.7 GB` (`exact`) | `35.2 GiB` RAM / `41.5 GiB` VRAM |

### Recommended Drive Placement (Zero Deletions, Full Crash-Resumability!)

Because FITQ 2.0 keeps `HF_HOME` (source model), `--work` + `--scratch-dir` (hot layer checkpoints & fused `H_out`), and `OUT` (final sharded safetensors) on **independent paths** (atomic temp files are written inside each target directory, so separate mountpoints never hit cross-device `EXDEV` rename errors), **DeepSeek-V4.1's `1,403 GB` peak fits cleanly across the 3 existing drives without `--low-disk-noresume` and without deleting any live files**:

| Role | Path | Drive | Required | Free Before | **Free at Peak** | Peak Use % | Rationale |
|---|---|---|---:|---:|---:|---:|---|
| **Source HF Cache (`HF_HOME`)** | `/data/hf-cache` | `/data` (2 TB SATA HDD) | `510.3 GB` (DSv4.1) / `440.5 GB` (Hy4.1) | `~1,718 GB` | `~1,208 GB` | `~40%` | Read sequentially layer-by-layer (`~13 GB/layer` ~70s on HDD vs ~29h compute) — zero bottleneck |
| **Hot Work & Scratch (`--work`, `--scratch-dir`)** | `/home/alex/work/fitq-runs/<run>.work` & `<run>.scratch` | `/` (`990 PRO` NVMe) | `539.0 GB` (DSv4.1) / `168.9 GB` (Hy4.1) | `~1,103 GB` | `~564 GB` | `~71%` | Maximum PCIe Gen4 NVMe bandwidth for random `H_out`/Hessian spill and resumable layer checkpoints |
| **Final FITQ 2.0 Output (`OUT`)** | `/data2/fitq-out/<model-name>` | `/data2` (`Samsung 850` SATA SSD) | `352.9 GB` (DSv4.1) / `145.8–207.8 GB` (Hy4.1) | `~636 GB` | `~283 GB` | `~69%` | Fast SATA SSD (`~500 MB/s`) with ~280 GB headroom; automatically verified before `<run>.work` auto-cleans |

> **Optional Reclaimable Space (only if you want an all-SSD layout or to keep multiple outputs):**
> - `/data2/alex/models/` (`124 GB`): old `qwen3.8-flash-next-abliterated-q4km` and `qwen38-27b-unleashed-ud-q3-k-xl` GGUFs (Aug 2026) — freeing lifts `/data2` SSD to **`~760 GB` free** (enough to hold the `510 GB` HF cache on SSD too!).
> - `docker image prune` on `/` (`61.0 GB` reclaimable out of `121.5 GB` total Docker images — check active tags before pruning).
> - **DO NOT delete** `/home/alex/dsv41-a100-qual-20261125/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-V2-FITQ-t3` (`144 GB`) or `/mnt/ple/dsv41-engram` (`190 GB`) until the new FITQ 2.0 checkpoint is verified and qualified in production!
> - **Do NOT use `--low-disk-noresume`** on `ubuntuserver.local`: the 3-drive split keeps every volume at `<= 71%` peak usage with full crash-resume protection.

---

## 3. Prerequisites Before First Conversion

### A. Install CUDA PyTorch & Converter Extras into `/home/alex/work/fitq/.venv`
Live `fitq probe --json` on `2026-12-26` confirmed `/home/alex/work/fitq/.venv` currently has only the core lightweight dependencies (`fitq 2.0.1`, `numpy`, `huggingface-hub`) and **no `torch` yet** (`"torch": null, "torch_cuda": false`). Before running `--time-probe`, `convert`, `heal`, or `eval`, install the `[cuda]` extra (host CUDA is `13.3`):
```bash
ssh ubuntuserver.local '
cd /home/alex/work/fitq && \
uv pip install --python .venv/bin/python -e ".[cuda]" && \
.venv/bin/fitq probe --json
'
```
Verify `"torch_cuda": true`, `"recommended_device": "cuda"`, and `"warnings": []` in the probe JSON.

### B. Copy Verified Personalization Pack to `ubuntuserver.local`
```bash
ssh ubuntuserver.local 'mkdir -p /home/alex/work/fitq-runs/personalize /data/hf-cache /data2/fitq-out'
scp personalize/out/personal_calib.jsonl personalize/out/personal_eval.jsonl \
  ubuntuserver.local:/home/alex/work/fitq-runs/personalize/
```

---

## 4. Tiny / Real FITQ 2.0 Loader Smoke-Test Candidates (DO NOT Download > 2 GiB Yet)

Checked live against the Hugging Face API on `2026-12-26` (zero files downloaded):

1. **Tiny Local Conformance Fixtures (`< 1.2 MiB`, already on `ubuntuserver.local`!):**
   - `/home/alex/work/fitq/vectors_v2/single/` (`~48 KiB`, 1 safetensors shard + `fitq_manifest.json`)
   - `/home/alex/work/fitq/vectors_v2/sharded/` (`~90 KiB`, 4 safetensors shards + `fitq_manifest.json` + `config.json`)
   - `/home/alex/work/fitq/vectors_v2/e2e_256x512/` (`~1.1 MiB`, 256×512 end-to-end checkpoint + `e2e_reference.npz` + `e2e_expected.json`)
2. **Real Hugging Face FITQ 2.0 MoE Checkpoints (None are `<= 2 GiB`):**
   - *Note:* The small `0.42–0.57 GiB` `Morrowmake/*-DFlash2-FITQ-6.00bpw-Morrowmake` drafters on HF are **legacy FITQ 1.0 (`.fitq`)** containers (`v2_manifest=False`) and cannot be used to test a FITQ 2.0 loader.
   - Smallest verified **FITQ 2.0** (`fitq_manifest.json` + sharded `.safetensors`) MoE repos on Hugging Face:
     - `abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw` — **`25.18 GiB`** (`27.04 GB`, 12 shards, base `mistralai/NemoChonk-Nano-95B-A7B-Preview`)
     - `Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw` — **`46.94 GiB`** (`50.40 GB`, 16 shards, official Morrowmake, base `Qwen/Qwen4-35B-A3B`)
     - `Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw` — **`50.96 GiB`** (`54.71 GB`, 17 shards, official Morrowmake)
     - `Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw` — **`54.97 GiB`** (`59.03 GB`, 18 shards, official Morrowmake)
     - `cglab-org/Hy4.1-flash-FITQ2-3.05bpw` — **`83.62 GiB`** (base `tencent/Hy4.1-flash-INT4`)
     - `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` — **`334.24 GiB`** (`358.88 GB`, 54 shards, official Morrowmake DeepSeek-V4.1 FITQ 2.0)
   - *Alternative `<= 2 GiB` real MoE smoke checkpoint:* Once `fitq/.venv` has CUDA PyTorch installed, converting a tiny HF MoE (e.g. `Qwen/Qwen1.5-MoE-A2.7B` at `--bpw 3.0`, ~`~1.2 GiB` output) locally takes minutes and exercises full real-model FITQ 2.0 sharding + `_fitq2_C.so` loading without a `25–55 GiB` download.

---

## 5. Exact `a100-idle-clock` Stop/Restore & Thermal/Fan Monitoring Wrapper

### Critical Service Coupling on `ubuntuserver.local`
- `a100-idle-clock.service` has `BindsTo=llm-router.service` and `PartOf=llm-router.service`, with `ExecStopPost=/usr/bin/python3 -I -B /usr/local/libexec/a100-idle-clock.py --restore` (restores full HBM `NDIV 79 / 2133 MHz` and unlocked `1410 MHz` graphics clocks automatically on stop).
- `a100-fan-control.service` (`/usr/local/libexec/cmp-gpu-fan-control.py`) controls motherboard header `nct6798 pwm6` (`W_PUMP+`, `fan6` splitter tach) using `max(core, hbm - 12)`, with emergency 100% PWM at `core >= 78°C` or `hbm >= 88°C` and hard firmware handoff at `core >= 82°C` or `hbm >= 92°C`. **KEEP `a100-fan-control.service` RUNNING!**

### Safe Conversion Wrapper Script (Stop Idle-Clock/Router -> Monitor Thermals -> Restore Always)
Run inside `tmux` on `ubuntuserver.local` **only after Alex approves taking live serving offline**:

```bash
#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="/home/alex/work/fitq-runs/logs"
mkdir -p "$LOG_DIR"
MON_LOG="$LOG_DIR/thermal_$(date -u +%Y%m%dT%H%M%SZ).log"
MON_PID=""

restore_services() {
  echo "[wrapper] Restoring live serving & a100-idle-clock..."
  if [[ -n "$MON_PID" ]] && kill -0 "$MON_PID" 2>/dev/null; then
    kill "$MON_PID" 2>/dev/null || true
    wait "$MON_PID" 2>/dev/null || true
  fi
  sudo systemctl start a100-fan-control.service
  sudo systemctl start llm-router.service
  # a100-idle-clock.service is WantedBy=llm-router.service; start explicitly to be certain:
  sudo systemctl start a100-idle-clock.service
  systemctl is-active a100-fan-control.service llm-router.service a100-idle-clock.service
}
trap restore_services EXIT

# 1. Confirm fan control is healthy BEFORE starting heavy compute
systemctl is-active --quiet a100-fan-control.service || { echo "ERROR: a100-fan-control.service not active!"; exit 1; }

# 2. Stop idle-clock + router + deepseek-hosted container cleanly (ExecStopPost restores full HBM 2133 MHz + 1410 MHz core)
sudo systemctl stop a100-idle-clock.service llm-router.service
if docker ps --format '{{.Names}}' | grep -qx 'deepseek-hosted'; then
  docker stop deepseek-hosted
fi

# 3. Verify 0 MiB VRAM used & unlocked clocks before launching FITQ
nvidia-smi --query-gpu=index,memory.used,clocks.current.sm,clocks.current.memory,temperature.gpu,temperature.memory,power.draw --format=csv
sudo /usr/bin/python3 -I -B /usr/local/libexec/a100-idle-clock.py --restore

# 4. Start background thermal + fan + RAM + disk watchdog (polls every 30s)
(
  while true; do
    ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    gpu_csv="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,temperature.memory,power.draw,ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits | tr '\n' ';' )"
    fan_line="$(journalctl -u a100-fan-control.service -n 1 --no-pager -o cat 2>/dev/null || echo 'no-fan-log')"
    mem_line="$(free -g | awk '/^Mem:/ {printf "ram_used=%sG ram_avail=%sG", $3, $7}')"
    df_line="$(df -h / /data /data2 /dev/shm | awk 'NR>1 {printf "%s:%s(%s) ", $6, $4, $5}')"
    echo "$ts | GPU=[$gpu_csv] | $mem_line | DF=[$df_line] | FAN=$fan_line" >> "$MON_LOG"
    # Alert loudly in log if HBM >= 85 C, core >= 76 C, or any uncorrected ECC > 0
    if nvidia-smi --query-gpu=temperature.gpu,temperature.memory,ecc.errors.uncorrected.volatile.total --format=csv,noheader,nounits \
       | awk -F', ' '$1 >= 76 || $2 >= 85 || ($3 != "[N/A]" && $3+0 > 0) { found=1 } END { exit !found }'; then
      echo "$ts | WARNING: THERMAL OR ECC THRESHOLD REACHED! Inspect immediately!" | tee -a "$MON_LOG" >&2
    fi
    sleep 30
  done
) &
MON_PID=$!
echo "[wrapper] Thermal/fan monitor running (PID $MON_PID) -> $MON_LOG"

# 5. Execute the passed command
"$@"
```

---

## 6. Exact Verified FITQ 2.0 CLI Flags (`fitq convert --help-all`)

Key flags verified on `ubuntuserver.local` (`fitq 2.0.1`):
- `--bpw BPW` / `--size GB`: Target trunk average bits per weight or GPU weight GB cap (mutually exclusive).
- `--table exact|int8|fq2..fq6`: **Required** on table models (DeepSeek-V4.1 Engram & Hy4.1 PLE). Use `--table exact` for FP8 Engram (already 1 byte/weight, zero accuracy loss) and `--table int8` or `--table exact` for BF16 Hy4.1 PLE.
- `--drafter fq6|fq5|fq4|int8|exact|omit` (alias `--mtp`): Built-in MTP/NextN drafter storage (default `fq6`: `7.93 GB` on DSv4.1, `1.70 GB` on Hy4.1).
- `--vision fq6|fq5|fq4|int8|exact|omit`: Vision tower storage (default `fq6`: `0.37 GB` on DSv4.1, `0.42 GB` on Hy4.1).
- `--personalize FILE`: Path to `personal_calib.jsonl` (enables convex sensitivity blend + 25% personal Hessian blend + fused `H_out`).
- `--heal`: Opt-in `+0 B` post-quantization row-scale polish (recommended for `< 3 bpw` and all Personalized runs; writes reversible rollback sidecar when personalized).
- `--max-expert-codes {0,1,2,3}`: Default `3`; set `--max-expert-codes 1` if uniform per-layer routed-expert width is desired for peak SM80 kernel batching speed (keeps full cross-layer bit allocation).
- `--work DIR` & `--scratch-dir DIR`: Put both on `/` (`990 PRO` NVMe). Never combine `--keep-work` with `--low-disk-noresume`.
- `--max-ram SIZE` (alias `--max-host-ram`): Optional host RAM ceiling (e.g. `--max-ram 112G` on our `152.8 GiB` server so kernel page cache and `/dev/shm` never swap; note changing `--max-ram` invalidates an existing sensitivity plan signature, so choose it up front!).
- `--gpus 0,1`: Explicitly target both A100 80GB PCIe GPUs.

---

## 7. Ready-to-Execute Conversion, Healing, Verification & Eval Commands

All commands below assume:
```bash
export FITQ=/home/alex/work/fitq/.venv/bin/fitq
export HF_HOME=/data/hf-cache
export PERS_CALIB=/home/alex/work/fitq-runs/personalize/personal_calib.jsonl
export PERS_EVAL=/home/alex/work/fitq-runs/personalize/personal_eval.jsonl
```

### Stage 1: Real-Hardware Timing Probe (`~1–2 min` after HF weights are cached)

**DeepSeek-V4.1-Flash-1214 (Personalized, `2.1 bpw` -> `137.8 GiB` text GPU VRAM on 2× A100, exact Engram, +0 B heal):**
```bash
$FITQ plan deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --bpw 2.1 --table exact --drafter fq6 --vision fq6 \
  --personalize "$PERS_CALIB" --heal \
  --gpus 0,1 --time-probe
```

**Hy4.1-flash (Personalized, `4.0 bpw` -> `73.6 GiB` text GPU VRAM on 2× A100, `int8` table, +0 B heal):**
```bash
$FITQ plan tencent/Hy4.1-flash \
  --bpw 4.0 --table int8 --drafter fq6 --vision fq6 \
  --personalize "$PERS_CALIB" --heal \
  --gpus 0,1 --time-probe
```

### Stage 2: Full Conversion (`fitq convert`, full crash-resume, NO `--low-disk-noresume`)

**DeepSeek-V4.1-Flash-1214 Personalized `2.1 bpw` (`137.8 GiB` text VRAM, `352.9 GB` disk):**
```bash
$FITQ convert deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers \
  --bpw 2.1 \
  --table exact \
  --drafter fq6 \
  --vision fq6 \
  --max-expert-codes 1 \
  --personalize "$PERS_CALIB" \
  --heal \
  --work /home/alex/work/fitq-runs/dsv41-2.10bpw-pers.work \
  --scratch-dir /home/alex/work/fitq-runs/dsv41-2.10bpw-pers.scratch \
  --max-ram 112G \
  --gpus 0,1 -y
```
*(Note: Omit `--max-expert-codes 1` if you want FITQ's default `3` distinct expert codes per layer; keep `--max-expert-codes 1` if `_fitq2_C.so` benchmarks faster with uniform per-layer expert codes!)*

**Hy4.1-flash Personalized `4.0 bpw` (`73.6 GiB` text VRAM, `145.8 GB` disk):**
```bash
$FITQ convert tencent/Hy4.1-flash \
  /data2/fitq-out/Hy4.1-flash-FITQ2-4.00bpw-pers \
  --bpw 4.0 \
  --table int8 \
  --drafter fq6 \
  --vision fq6 \
  --personalize "$PERS_CALIB" \
  --heal \
  --work /home/alex/work/fitq-runs/hy41-4.00bpw-pers.work \
  --scratch-dir /home/alex/work/fitq-runs/hy41-4.00bpw-pers.scratch \
  --max-ram 112G \
  --gpus 0,1 -y
```

### Stage 3: Standalone `+0 B` Healing & Instant Rollback (if `--heal` was skipped or re-tuned)
```bash
# Personalized +0 B heal in-place (auto-enables general-domain safety guard + rollback sidecar):
$FITQ heal deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers \
  --personalize "$PERS_CALIB" \
  --in-place --gpus 0,1 \
  --report /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers/heal_report.json

# Revert personalized heal back to pre-heal scales if ever needed:
$FITQ heal /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers \
  --revert /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers/pre_personal_heal_rollback.safetensors
```

### Stage 4: Mandatory Verification Ship Gate (`fitq verify`)
```bash
$FITQ verify /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers --json
$FITQ verify /data2/fitq-out/Hy4.1-flash-FITQ2-4.00bpw-pers --json
```
Confirm `PASS`, `0` errors, valid `fq` codes, finite normal FP32 `s_row`, valid `meta.signature` + `meta.weights_sha256`, and `native_tp` containing `2`.

### Stage 5: Single-Pass Dual-Suite Held-Out Evaluation (`fitq eval`)
Measures BOTH general 7-domain capability (`default_eval=default`) AND Alex's strictly disjoint personal held-out set (`personal=personal_eval.jsonl`) in one pass over the model layers (automatically checking `calib_doc_hashes` for zero overlap):
```bash
$FITQ eval deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers \
  --suite default_eval=default \
  --suite personal="$PERS_EVAL" \
  --gpus 0,1 \
  --max-ram 112G \
  --out-dir /data2/fitq-out/DeepSeek-V4.1-Flash-1214-FITQ2-2.10bpw-pers/evals
```
*(Same command with `tencent/Hy4.1-flash` and `/data2/fitq-out/Hy4.1-flash-FITQ2-4.00bpw-pers` for Hy4.1!)*
