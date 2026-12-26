# FITQ 2.0 vLLM 0.35.0 Serving Stack & Personalized Conversion Pipeline — Production Readiness Audit

**Audit Date:** 2026-12-26  
**Target Host:** `ubuntuserver.local` — `2× NVIDIA A100 80GB PCIe` (`sm_80`, `160.0 GiB` total VRAM, `250 W` cap, PCIe P2P, no NVLink, no hardware FP8), `64` CPU threads, `152.8 GiB` host RAM, `76.4 GiB` `/dev/shm`  
**Production Baseline:** `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` (vLLM `v0.35.0` `e16080db`, FITQ 1.0 Modcall V2 `deepseek-hosted`, `MAX_MODEL_LEN=409600`, `1,563,032` GPU KV tokens, `VLLM_DSV41_ENGRAM_FASTIO=1`, `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`)  
**Audited Worktree:** `/Users/alex/development/worktrees/fitq2-sm80-20261226` (FITQ 2.0 SM80 overlay + `personalize/` conversion suite)  
**Scope:** End-to-end production readiness, exact VRAM/host-RAM/KV memory budgeting, CUDA Graph / hot-path / TP=2 sharding verification, cold-boot / Sleep Mode / rollback safety, and 24–29h unattended conversion script audit.

---

## Executive Summary & Ship-Gate Verdict

**VERDICT: NO-GO** for both **live TP=2 serving** and the **unattended 24–29h personalized conversion run** until **6 P0 blockers** are resolved.

While the core FITQ 2.0 MoE kernel (`csrc_v2/fitq2_fast.cu`), SM80 Tensor-Core linear kernel (`csrc_v2/fitq2_linear_fast.cu`), TP=2 backbone linear sharding (`serve/dsv41_fitq2_moe.py`), and production FITQ 1.0 coexistence isolation (`serve/patch_fitq2_vllm.py`) are architecturally solid, **six hard P0 defects** will cause disk exhaustion (`ENOSPC`), boot-time GPU OOM, silent vision corruption, broken DSpark speculative decoding, Engram FastIO fallback cliffs, or unguarded HBM idle-clock / autorecover conflicts on `ubuntuserver.local`.

### Summary of Findings by Severity

| Severity | Count | IDs & Headline Impact |
|---|---:|---|
| **P0 (Blocker)** | **6** | **P0-1:** `--table exact` actually writes **`393.23 GB` BF16** (not `196.61 GB` FP8 -> `/data2` `ENOSPC` & `3.27×` RAM thrash)<br>**P0-2:** `--bpw 2.10` (`max_expert_codes=3`) **OOMs at boot (`80.33 GiB/GPU > 78.80 GiB`)** when serving with DSpark MTP `fq6`<br>**P0-3:** `--vision fq6` leaves **all 130 vision linears silently uninitialized** (`quant_config=None` in `vision.py`)<br>**P0-4:** **DSpark / MTP (`--drafter fq6`) fails to load / OOMs** (`model.layers.{40..42}` vs manifest `mtp.{0..2}.*` mismatch)<br>**P0-5:** `-sw4` `VLLM_DSV41_ENGRAM_FASTIO=1` crashes `FastStaging._build_layers()` on FITQ 2.0 + single-threaded Python `os.preadv` Engram fallback cliff<br>**P0-6:** Conversion script ignores `deepseek-hosted.service` / `experiment.lock` / live `deepseek-autorecover`, skips BAR0 HBM clock verification (Xid 48 risk), and omits `INT`/`TERM` traps & service restart |
| **P1 (High)** | **8** | **P1-1:** Unconditional `cudaFuncSetAttribute` on every MoE decode launch (80 driver calls/step + CUDA Graph capture risk)<br>**P1-2:** `_dequantize_head_to_bf16_tensor()` decodes `fq6` `lm_head` in full FP64 NumPy on both ranks (`~36–40 GiB` CPU RAM spike)<br>**P1-3:** Sleep Mode L2 incompatible (`CuMemAllocator` `"fitq"` tag + reload `data_ptr()` churn), buffered prepack cache evicts page cache (~70–90s vs ~17s `O_DIRECT`), missing prepack data checksum<br>**P1-4:** `run_dsv41_fitq2_convert.sh` hardcodes `MAX_EXPERT_CODES=1` (silent `2.10 -> 1.976 bpw`, `+20.4%` damage) and omits it from `fitq plan`<br>**P1-5:** Passive thermal/ECC/disk watchdog during 24–29h run (logs alerts only; never stops/pauses conversion or checks fan service / corrected ECC / disk)<br>**P1-6:** Per-call `at::empty` (`xq/xs/xsum/partials`) in `fitq2_linear_a8` + 3 extra allocs & `torch.cat` per layer on unfused `attn.fused_wqa_wkv`<br>**P1-7:** `_FITQ2_CKPT_CACHE` pins `48,920`-entry manifest dicts (`~0.8–1.5 GiB` across 2 ranks) in host RAM forever post-load<br>**P1-8:** Only `safetensors_weights_iterator` is patched; `--load-format fastsafetensors` / `runai_streamer` / `enable_multithread_load` bypasses FITQ 2.0 shard handling |
| **P2 (Polish)** | **4** | **P2-1:** Path & SM-count drift between `STORAGE_AND_CONVERSION_RUNBOOK.md` and `run_dsv41_fitq2_convert.sh` / `run_deepseek_hosted_fitq.sh`<br>**P2-2:** `df -Pk` KiB / `1000000` decimal-GB mixing in `check_disk_gb` + missing `HF_TOKEN` / `--resume` notes<br>**P2-3:** Sequential FP64 CPU unrotation in `_load_bf16_weight()` (`120–160` tensors -> ~15–25s extra boot time)<br>**P2-4:** Zero-regression isolation of FITQ 1.0 Modcall V2 (`deepseek-hosted`) — **VERIFIED SOUND** (documented with SHA-256 receipts) |

---

## Section 1: Exact 2× A100 80GB VRAM & 152.8 GiB Host RAM Budget

### 1.1 Why `fitq plan`'s `137.79 GiB` Understates Live TP=2 VRAM by `+6.21 GiB` (`+3.11 GiB/GPU`)

Running `fitq 2.0.1` header-only `fitq plan deepseek-ai/DeepSeek-V4.1-Flash-1214 --bpw 2.10 --table exact --drafter fq6 --vision fq6 --gpus 0,1 --json` yields:
- **Default `--max-expert-codes 3` (`c3`):** `predicted_bpw = 2.0996`, `text_gpu_vram_gib = 137.7892 GiB` (`68.895 GiB/GPU` disk/2), `replicated_text_vram_gib = 0.9176 GiB`, `head_width = fq6`, `embedding_mode = int8row`, `mtp_disk_gb = 7.9329 GB`, `vision_disk_gb = 0.3664 GB`, `gpu_weights_gib = 145.5185 GiB`.
- **Script default `--max-expert-codes 1` (`c1`, `run_dsv41_fitq2_convert.sh:21`):** `predicted_bpw = 1.9758`, `text_gpu_vram_gib = 129.8791 GiB` (`64.940 GiB/GPU` disk/2), `gpu_weights_gib = 137.6084 GiB`, `predicted_damage_proxy` degrades from `19,579.9` to `23,568.7` (`+20.4%`).

However, `fitq plan`'s `text_gpu_vram_gib / 2` measures **compressed disk bytes divided by 2**, NOT live TP=2 GPU allocations in `vllm` + `serve/dsv41_fitq2_moe.py`. Two runtime effects inflate per-GPU VRAM above `text_gpu_vram_gib / 2`:

1. **Runtime BF16 Dequantization Inflation (`+2.48 GiB/GPU` in `auto` mode; `+1.49 GiB/GPU` in `a8` mode):**
   - **`attn.wo_a` forced BF16** (`dsv41_fitq2_moe.py:1143-1145`): SM80 `DeepseekV4GroupedWoA` reads `layer.weight` directly in `torch.bmm`. `40L × [4096, 4096] × 2 B = 1.2500 GiB/GPU` vs `0.4694 GiB/GPU` (`fq6`) -> **`+0.7806 GiB/GPU`**.
   - **`shared_experts.{w1,w3,w2}` auto BF16** (`dsv41_fitq2_moe.py:1149-1151`): `VLLM_FITQ2_LINEAR_MODE=auto` dequantizes `shared_experts` to BF16 (`40L × (2304×5120 + 5120×1152) × 2 B = 1.3184 GiB/GPU`) vs `0.3307 GiB/GPU` (`fq4`) or `0.4955 GiB/GPU` (`fq6`) -> **`+0.9877 GiB/GPU`** (vs `fq4`; `+0.8229 GiB/GPU` vs `fq6`). Switching to `VLLM_FITQ2_LINEAR_MODE=a8` reclaims **`~0.82–0.99 GiB/GPU`** immediately now that `csrc_v2/fitq2_linear_fast.cu` implements native SM80 Tensor-Core IMMA for all 15 `fq*` codes!
   - **`embed_tokens` BF16** (`dsv41_fitq2_moe.py:1451-1461`): `iter_fitq2_safetensors_shard` dequantizes `int8row` `[129280, 5120]` to BF16 (`[64640, 5120]/GPU = 0.6165 GiB/GPU` vs `0.3082 GiB/GPU` `int8row/2`) -> **`+0.3082 GiB/GPU`**.
   - **`lm_head` BF16** (`dsv41_fitq2_moe.py:1464-1492`): Dequantized from `fq6` to BF16 (`0.6165 GiB/GPU` vs `0.2314 GiB/GPU` `fq6/2`) -> **`+0.3850 GiB/GPU`**.
   - **`expert_meta`, `expert_map`, 16-word stream alignment padding:** **`+0.015 GiB/GPU`**.
2. **TP=2 Tensor Replication Overhead (`+0.63 GiB/GPU` over `disk / 2`):**
   - Replicated non-MoE tensors (`attn.fused_wqa_wkv` `disable_tp=True` = `0.3421 GiB`, `router` + `mHC` + `norms` `~0.50 GiB`, `indexer` `0.042 GiB`, `compressor` `0.034 GiB`; `fitq plan` reports `replicated_text_vram_gib = 0.9176 GiB` -> **`+0.4588 GiB/GPU`** above `disk/2`).
   - **Replicated `dn_srow` & `dn_out_signs` in MoE (`fitq2_loader.py:2513-2523`):** `down` is row-sharded along `K` (`I_loc = 1152`), so its full `N = 5120` output-row FP32 scales (`40L × 384E × 5120 × 4 B = 0.2930 GiB`) and `out_signs` (`0.0092 GiB`) are held in full on **both** GPUs -> **`+0.1511 GiB/GPU`** above `disk/2`.
   - Runtime Ampere mHC `hc_*_boundary_weight` copies -> **`+0.020 GiB/GPU`**.

### 1.2 Exact Per-GPU VRAM Breakdown (`TP=2`, A100 80GB PCIe, `gpu_memory_utilization = 0.985` -> `78.80 GiB/GPU` Cap)

Every weight and workspace number below is computed directly from exact DeepSeek-V4.1 tensor shapes (`40L`, `384E`, `D=5120`, `I_loc=1152`, `V_loc=64640`), `csrc_v2/fitq2_common.h:132-167`, and measured live `-sw4` non-weight baselines (`LONGCTX_RESULTS.md`, `SW4_AB_RESULTS.md`):

| VRAM Component (Per GPU, `TP=2`) | `bpw=2.10` (`c3`) `auto` BF16 sh | `bpw=2.10` (`c3`) `a8` `fq4` sh | `bpw=1.976` (`c1`) `auto` BF16 sh | **Rec. `bpw=1.95` (`c3`) `auto` BF16 sh** | **Rec. `bpw=1.95` (`c3`) `a8` `fq4` sh** | Notes / Exact Basis |
|---|---:|---:|---:|---:|---:|---|
| Routed MoE streams (`40L × 384E`, TP=2) | `65.41 GiB` | `65.41 GiB` | `61.46 GiB` | `60.62 GiB` | `60.62 GiB` | From `fitq plan` `text_gpu_vram_gib / 2` minus non-MoE disk/2 |
| Routed MoE metadata (`gu_srow`, rep `dn_srow`, signs, meta) | `0.44 GiB` | `0.44 GiB` | `0.44 GiB` | `0.44 GiB` | `0.44 GiB` | `gu_srow=0.132`, rep `dn_srow=0.293`, signs+meta=`0.016 GiB` |
| `attn.wo_a` (forced BF16, `40L × [4096,4096]`) | `1.25 GiB` | `1.25 GiB` | `1.25 GiB` | `1.25 GiB` | `1.25 GiB` | SM80 `_o_proj` `torch.bmm` reads `layer.weight` (`+0.781` vs `fq6`) |
| `shared_experts.{w1,w3,w2}` (`40L`, TP=2) | `1.32 GiB` | `0.33 GiB` | `1.32 GiB` | `1.32 GiB` | `0.33 GiB` | `auto` = BF16 (`1.318 GiB`); `a8` `fq4` = `0.331 GiB` (`fq6` = `0.496 GiB`) |
| Other `attn` (`fused_wqa_wkv` rep `0.342`, `wq_b` `0.588`, `wo_b` `0.587`, `comp` `0.034`) | `1.55 GiB` | `1.55 GiB` | `1.55 GiB` | `1.55 GiB` | `1.55 GiB` | `plain8` (`fused_wqa_wkv`), `fq6` (`wq_b`, `wo_b`), `exact` (`compressor`) |
| `engram.wkv` (`2L`, `0.147`) + `indexer` (`0.042`) + `router`/`mHC`/`norms` (`~0.61`) | `0.80 GiB` | `0.80 GiB` | `0.80 GiB` | `0.80 GiB` | `0.80 GiB` | Replicated `router`/`mHC`/`indexer` + TP=2 `engram.wkv` |
| `embed_tokens` (`0.616`) + `lm_head` (`0.616`) (both BF16 TP=2) | `1.23 GiB` | `1.23 GiB` | `1.23 GiB` | `1.23 GiB` | `1.23 GiB` | Dequantized on load by `iter_fitq2_safetensors_shard` |
| **Subtotal: Text Backbone Weights** | **`72.00 GiB`** | **`71.01 GiB`** | **`68.05 GiB`** | **`67.21 GiB`** | **`66.22 GiB`** | **`+3.11 GiB/GPU` (`auto`) / `+2.12` (`a8`) above `fitq plan / 2`** |
| **Vision Tower** (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`) | **`0.00 GiB`** | **`0.00 GiB`** | **`0.00 GiB`** | **`0.00 GiB`** | **`0.00 GiB`** | CPU-resident (`~0.44 GiB` pinned host/rank; `0.44 GiB/GPU` if GPU-resident) |
| CUDA ctx + PyTorch + NCCL + Lamport + Engram `staged_rows` | `1.70 GiB` | `1.70 GiB` | `1.70 GiB` | `1.70 GiB` | `1.70 GiB` | Matches live `-sw4` baseline (`~1.55–1.85 GiB`) |
| `_fitq2_C` shared workspace (`make_layout_v2`, `R=1024`) | `0.07 GiB` | `0.07 GiB` | `0.07 GiB` | `0.07 GiB` | `0.07 GiB` | Exact: `74.52 MiB` (`R=1024`), `66.27 MiB` (`R=512`), `83.02 MiB` (`R=2048`), `10.05 MiB` (`R=64`) |
| CUDA Graph capture pool (incl. `fitq2_linear_a8` private pool) | `0.80 GiB` | `0.80 GiB` | `0.80 GiB` | `0.80 GiB` | `0.80 GiB` | Includes `<= 32 MiB` Split-K `partials` in graph private pool |
| Transient activation peak reserve (`KV_RESERVE_SCALE=0.75`) | `0.76 GiB` | `0.76 GiB` | `0.76 GiB` | `0.76 GiB` | `0.76 GiB` | Verified `0.76 GiB` at `MAX_BATCHED=1024` (`LONGCTX_RESULTS.md:173`; `0.96 GiB` at `2048`) |
| vLLM allocator safety margin | `1.00 GiB` | `1.00 GiB` | `1.00 GiB` | `1.00 GiB` | `1.00 GiB` | Standard vLLM `v0.35.0` safety buffer (+ `1.20 GiB` above `0.985` cap) |
| **Subtotal: Runtime Non-Weight Overhead** | **`4.33 GiB`** | **`4.33 GiB`** | **`4.33 GiB`** | **`4.33 GiB`** | **`4.33 GiB`** | (`4.54 GiB` at `MAX_BATCHED=2048`) |
| **Total WITHOUT DSpark MTP** | **`76.33 GiB`** | **`75.34 GiB`** | **`72.38 GiB`** | **`71.54 GiB`** | **`70.55 GiB`** | Against **`78.80 GiB`** cap (`0.985 × 80 GiB`) |
| **Remaining KV Cache (NO MTP)** | **`2.47 GiB`** | **`3.45 GiB`** | **`6.42 GiB`** | **`7.26 GiB`** | **`8.25 GiB`** | **`~2.2M–2.3M`** (`auto`) / **`~3.1M–3.3M`** (`a8`) tokens at `bpw=2.10` |
| **+ DSpark MTP (`--drafter fq6`, `7.93 GB` disk, after P0-4 fix)** | `+3.99 GiB` | `+3.99 GiB` | `+3.99 GiB` | `+3.99 GiB` | `+3.99 GiB` | `3.694 GiB` disk/2 + `~0.30 GiB` TP=2 rep + 3L `wo_a`/`shared` BF16 *(Note: `--drafter exact` = `+13.6 GiB` -> instant OOM!)* |
| **Total WITH DSpark MTP (`fq6`)** | **`80.33 GiB`** | **`79.34 GiB`** | **`76.37 GiB`** | **`75.53 GiB`** | **`74.55 GiB`** | **`80.33 GiB` exceeds even physical 80.00 GiB A100 VRAM!** |
| **Remaining KV Cache (WITH DSpark MTP)** | **`-1.53 GiB` (OOM)** | **`-0.54 GiB` (OOM)** | **`+2.43 GiB`** | **`+3.27 GiB`** | **`+4.25 GiB`** | See exact token conversion below |
| **Est. GPU KV Capacity (WITH DSpark MTP, `nvfp4_ds_mla`)** | **BOOT OOM** | **BOOT OOM** | **`~2.15M–2.29M` tok** (`~5.4×` 409K) | **`~2.90M–3.08M` tok** (`~7.3×` 409K) | **`~3.78M–4.00M` tok** (`~9.5×` 409K) | Calibrated to empirical SM80 `~890K–942K tok/GiB` (`SW4_AB_RESULTS.md:50-51`) |

> **Empirical SM80 KV Calibration (`nvfp4_ds_mla`):** In `SW4_AB_RESULTS.md:50-51`, adding S2 (`618 MiB/GPU = 0.6035 GiB/GPU`) reduced GPU KV from `2,229,760` to `1,661,031` tokens (`-568,729` tokens -> **`942,384 tokens/GiB`**, or **`1,139 B/token/GPU`**), while S1 (`~0.73 GiB/GPU` saved) added `+689,254` tokens (`~944K tok/GiB`). Note `LONGCTX_RESULTS.md:170-173` also observed `±0.33 GiB/GPU` boot profiling variance across `max_model_len`, so target **`>= 2.0 GiB/GPU` (`~1.8M+` KV tokens)** minimum headroom to stay safely above the `1,500,000`-token production floor.
>
> **Bottom Line on Target BPW (P0-2):**
> - `--bpw 2.10` (`c3`) **ONLY fits WITHOUT DSpark MTP** (`~2.47 GiB` KV `auto` / `~3.45 GiB` `a8`). With DSpark MTP `fq6`, it **OOMs at boot (`80.33 GiB/GPU`)** even after switching `shared_experts` to `a8` (`79.34 GiB/GPU > 78.80 GiB`).
> - `--bpw 2.00` (`c3`) + DSpark MTP `fq6` gives only `1.67 GiB/GPU` KV in `auto` mode (tight against `±0.33 GiB` profiling variance), or `2.65 GiB/GPU` (`~2.4M–2.5M` tokens) with `VLLM_FITQ2_LINEAR_MODE=a8`.
> - **`--bpw 1.95` with `--max-expert-codes 3`** (strictly better quantization quality than `--bpw 2.10 --max-expert-codes 1` which drops to `1.976` with `+20.4%` worse damage proxy!) fits **with DSpark MTP `fq6`** and yields **`3.27 GiB/GPU` KV (`~2.9M–3.1M` tokens, ~2× live FITQ 1.0 `-sw4`'s `1.56M` tokens)** in `auto` mode, or **`4.25 GiB/GPU` (`~3.8M–4.0M` tokens)** in `a8` mode!

---

### 1.3 Host RAM (`152.8 GiB`) & Engram Table Storage Comparison (`/data2` SATA SSD vs `/mnt/ple` NVMe)

#### Host RAM Budget (`152.8 GiB` Physical, `76.4 GiB` `/dev/shm`)

| Host RAM Consumer | Steady-State Serving (`TP=2`) | Cold-Boot Peak (`TP=2`) | Notes |
|---|---:|---:|---|
| Linux OS + Docker daemon + `llm-router` + `a100-fan-control` | `~4.0 GiB` | `~4.0 GiB` | Verified host idle baseline |
| 2× vLLM Python / PyTorch / CUDA worker processes | `~18.0 GiB` | `~20.0 GiB` | `~9–10 GiB/rank` RSS |
| KV Cache L2 CPU tier (`OffloadingConnector` `num_cpu_blocks`) | `16.0 GiB` | `16.0 GiB` | Production `deepseek_hosted_fitq.env` config |
| CPU-offloaded Vision Tower pinned arenas (`2 × ~0.44 GiB`) | `~0.9 GiB` | `~0.9 GiB` | `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` |
| Disk-Engram pinned staging + `_FITQ2_CKPT_CACHE` manifest dicts | `~1.5 GiB` | `~1.5 GiB` | **P1-7:** `48,920`-entry manifest dicts retained forever post-boot |
| Transient cold-boot `lm_head` `fq6` FP64 decode (`2` ranks concurrently) | `0.0 GiB` | **`+36.0–40.0 GiB`** | **P1-2:** `_dequantize_head_to_bf16_tensor()` decodes full `[129280,5120]` in FP64! |
| Transient cold-boot `pack_moe_layer` NumPy buffers (`2` ranks) | `0.0 GiB` | `+3.0 GiB` | `~1.5 GiB/layer/rank` during packing |
| **Total Non-Cache Host RAM** | **`~40.4 GiB`** | **`~81.4–85.4 GiB`** | Safe from host OOM, **but evicts ~45 GiB of hot Engram page cache on boot** |
| **Remaining RAM Available for Linux Engram Page Cache** | **`~112.4 GiB`** | `~67–71 GiB` | Governs Engram cache hit rate on `/data2` SATA SSD |

#### CRITICAL DISCOVERY (P0-1): `--table exact` Emits **`393.23 GB` BF16**, NOT `196.61 GB` FP8!

Direct inspection of installed `fitq 2.0.1` on `ubuntuserver.local` (`assembly.py:46-83`, `exact_stream.py:258-291`, `inspect_model.py:714`) proves a **2× sizing bug in `fitq plan`** for DeepSeek-V4.1's MXFP8 Engram tables (`384,006,168 + 384,016,682 = 768,022,850` rows × `256` dim):
- `fitq plan` (`inspect_model.py:714`) estimates `host_table_gb` from source FP8 element size (`1 B/elem` -> `768,022,850 × 256 = 196.61 GB`, reporting total output `352.9 GB`).
- **At conversion time**, `fitq convert` dequantizes MXFP8 source tables to BF16 (`2 B/elem`) during loading, and `exact_stream.py:258-291` + `assembly.py:46-83` write `exact` tables directly as **raw `BF16` (`512 B/row`)** -> **`393.23 GB` (`366.22 GiB`)**!
- Total output on `/data2` (`620 GB` free) becomes **`156.2 + 393.2 = 549.5 GB`** (leaving only `~70 GB` free during final shard assembly — plus temp files can trigger `ENOSPC` after 24–29 hours because `run_dsv41_fitq2_convert.sh:156` only checks `min_gb=400` and `fitq`'s `_resolve_assembly_disk_policy` skips upfront free-space abort when `--work` (`/`) and `OUT` (`/data2`) are on different filesystems!).

#### Engram Table Mode Comparison on `/data2` SATA SSD (`~500 MB/s`) + `112.4 GiB` Available Page Cache

| Table Mode | Row Size | Table Size on Disk | Total Output on `/data2` (`620 GB` free) | Ratio vs `112.4 GiB` Page Cache | Hot-in-RAM Coverage | Cold-Read Amplification vs `fq6` | Accuracy & Serving Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`--table exact`** *(actual `fitq 2.0.1` BF16!)* | `512 B` | **`393.23 GB`** (`366.22 GiB`) | **`549.5 GB`** (**DANGER: `ENOSPC` risk!**) | **`3.26×`** | `~31%` | **`2.64×`** | Zero loss, but **severe page-cache thrashing** on SATA SSD + blows `/data2` margin! |
| **`--table int8`** (`int8row`) | `258 B` (`256B + fp16`) | `198.15 GB` (`184.54 GiB`) | `354.4 GB` (`266 GB` free) | `1.64×` | `~61%` | `1.33×` | Lossy re-quant of block-32 MXFP8 into per-row INT8 (`1` scale per 256 elems) |
| **`--table fq6`** (`packedrow`) **[RECOMMENDED]** | **`194 B`** (`48×4B + fp16`) | **`149.00 GB`** (`138.76 GiB`) | **`305.2 GB`** (`315 GB` free) | **`1.23×`** | **`~81%`** | **`1.00×`** | Matches `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`; 6-bit trellis per 256-dim row; **81% fits hot in Linux page cache!** |
| **Bonus: Reuse `/mnt/ple/dsv41-engram`** *(existing PCIe NVMe P41 MXFP8)* | `264 B` (`256B + 8B` block-32) | `188.83 GiB` *(already on NVMe!)* | `156.2 GB` (`464 GB` free) | `1.68×` | `~60%` *(fast NVMe backing!)* | `1.36×` *(on 7 GB/s NVMe!)* | Zero conversion loss, zero SATA SSD bottleneck, reuses `-sw4` C `engram_fastio` (32 threads + RAM scales)! Requires manifest/symlink bridge. |

> **Recommendation:** Convert with **`--table fq6`** (`149.00 GB`, `305.2 GB` total on `/data2`, ~81% page-cache resident) — or if exact MXFP8 fidelity + maximum NVMe IOPS is desired, explore bridging to the already-resident `/mnt/ple/dsv41-engram` shards on `nvme1n1p7`. **Do NOT run `--table exact` on `/data2` under `fitq 2.0.1` without first reclaiming `/data2/alex/models` (`124 GB`) and accepting 3.26× page-cache oversubscription.**

---

## Section 2: CUDA Graph Capture, Runtime Hot-Path & TP=2 Sharding Audit

### 2.1 Line-by-Line Hot-Path Audit of `Fitq2TP2MoEMethod.apply()` & `csrc_v2/fitq2_fast.cu`

Audited [serve/dsv41_fitq2_moe.py:678-750](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/dsv41_fitq2_moe.py#L678-L750), [csrc_v2/fitq2_ref_ops.cu:1120-1270](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_ref_ops.cu#L1120-L1270), and [csrc_v2/fitq2_fast.cu:1215-1433](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L1215-L1433):

| Audit Check | Status | Exact Evidence |
|---|---|---|
| Hidden host sync (`.item()`, `.cpu()`, `.numpy()`, `cudaStreamSynchronize`) | **PASS** | Zero host syncs anywhere in `Fitq2TP2MoEMethod.apply()` (`dsv41_fitq2_moe.py:678-750`), `fitq2_moe_fused` (`fitq2_ref_ops.cu:1120-1270`), or `run_fast2` (`fitq2_fast.cu:1278-1431`). |
| Python branching on GPU tensor values | **PASS** | Branches strictly on static Python/host shapes (`M == 0`, `M <= self._ws_max_rows`) and tensor metadata (`dtype`, `is_contiguous()`). |
| Non-static workspace growth during CUDA Graph capture | **PASS** | `_get_shared_workspace()` (`dsv41_fitq2_moe.py:224-251`) is called **only once in `process_weights_after_loading()`**, sized for `max(max_num_batched_tokens, 512)`. `apply()` never reallocates `self._ws`; if `M > _ws_max_rows`, it loops in slices of `_ws_max_rows`. |
| CUDA stream & device guard hygiene | **PASS** | `fitq2_moe_fused` (`fitq2_ref_ops.cu:1232-1233`) sets `c10::cuda::OptionalCUDAGuard guard(x.device())` and launches all 5 stages on `c10::cuda::getCurrentCUDAStream()`. |
| Dtype / contiguity copies on hot path | **PASS (verify upstream)** | Fast-path checks `x.dtype == torch.bfloat16 and x.is_contiguous()`, `topk_ids.dtype == torch.int32` (matches `topk_indices_dtype` property at `line 532`), `topk_weights.dtype == torch.float32`. Zero copy when vLLM's router supplies matching dtypes. |
| `shared_experts` ignored in `Fitq2TP2MoEMethod.apply()` | **PASS (verified)** | Checked vLLM `v0.35.0` `moe_runner.py:610-670` & `shared_experts.py:124-155`: because `Fitq2TP2MoEMethod` has `moe_kernel = None`, `_mk_can_overlap_shared_experts()` returns `False`, so `MoERunner` always runs `shared_experts` outside `apply()` (via `MULTI_STREAM_OVERLAPPED` or `NO_OVERLAP`) and adds its output before the TP=2 `all_reduce`. |
| **`cudaFuncSetAttribute` inside hot path / CUDA Graph capture** | **P1-1 (FAIL)** | **`csrc_v2/fitq2_fast.cu:1218-1223`** (`launch_gemm<GU, 8, 4, OCC>`): `GemmSmem<8, 4>::SMEM = 51,248 B > 49,152 B` (`48 KiB`), so `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, smem)` is invoked **unconditionally on EVERY decode launch** (`40 layers × 2 passes = 80 global CUDA driver calls per forward step`, including during CUDA Graph capture!). Same unguarded pattern at `fitq2_fast.cu:1330,1372`, `fitq2_ref_ops.cu:736-740` (`ensure_smem`), and `fitq2_linear_fast.cu:1025,1034` (currently dead since linear SMEM `<= 34.8 KiB`). |
| `device_sms_v2()` caching | **PASS** | Cached in `static int cache[64]` (`fitq2_ref_ops.cu:752-761`); runs once per GPU during warmup, zero driver calls on steady-state/capture. |

### 2.2 Line-by-Line Hot-Path Audit of `Fitq2LinearMethod.apply()` & `csrc_v2/fitq2_linear_fast.cu`

Audited [serve/dsv41_fitq2_moe.py:1032-1097](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/dsv41_fitq2_moe.py#L1032-L1097), [csrc_v2/fitq2_ref_ops.cu:907-1080](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_ref_ops.cu#L907-L1080), and [csrc_v2/fitq2_linear_fast.cu:1-1136](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_linear_fast.cu#L1-L1136):

- **SM80 Tensor-Core Linear Fast Path Confirmed Present:** Contrary to older notes in `docs/UPSTREAM_VLLM_SM80_AUDIT.md` & `REAL_MANIFEST_AUDIT.md`, `csrc_v2/fitq2_linear_fast.cu` (1,136 lines) **IS already implemented and wired** at `fitq2_ref_ops.cu:1011-1044` for all 15 `fq0p5..fq6` codes + `plain8` (`N % 128 == 0`, `K % 128 == 0`, `b_a8 == 128`, `rot_out <= 128`), using SM80 `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`, bit-exact zero-I2F magic float bias (`0x4B400000`), and deterministic Split-K.
- **Hidden Host Syncs / GPU-Value Branching / Stream Guard:** **PASS** — zero `.item()` / `.cpu()`, proper `OptionalCUDAGuard` + `getCurrentCUDAStream()`.
- **P1-6 — Per-Call Temporary Allocations in `fitq2_linear_a8` & Unfused `attn.fused_wqa_wkv`:**
  - `fitq2_ref_ops.cu:982-984, 1034-1037` allocates `xq [M, K]`, `xs [M, nb_k]`, `xsum [M, nb_k]`, and (when `split_k > 1`, e.g., `M=1..8` decode on `attn.wo_b` `[5120, 4096]` or `attn.fused_wqa_wkv`) `partials [split_k, M, N]` (capped at `32 MiB`) via `at::empty` on **every single linear call**.
  - For unfused multi-part linears with distinct `sign_in` (`attn.fused_wqa_wkv`: 2 parts `wq_a` + `wkv`), `Fitq2LinearMethod.apply()` (`dsv41_fitq2_moe.py:1074-1093`) allocates `out_0`, `out_1`, and a third concatenated tensor `torch.cat(part_outs, dim=-1)` every layer (`120` extra allocations + `40` `cat` kernels per forward step).
  - While PyTorch's CUDA Graph private caching-allocator pool replays these allocations without breaking capture, they inflate captured graph memory across multiple batch sizes and add eager-mode launch overhead. **Fix:** Add a shared per-device linear scratch workspace (sized for worst-case `xq + xs + xsum + 32 MiB partials`) and optional `out_stride` / preallocated destination buffer to `fitq2_linear_a8` so `fused_wqa_wkv` writes directly into `[M, N0+N1]` without `torch.cat`.

### 2.3 Complete TP=2 Weight Sharding & `all_reduce` Verification Matrix

Verified every linear and MoE module in DeepSeek-V4.1 against vLLM `v0.35.0` (`models/deepseek_v4/common/{attention,grouped_wo_a,vision}.py`, `models/deepseek_v4/nvidia/model.py`, `models/deepseek_v41/common/engram.py`, `models/deepseek_v41/nvidia/{dspark.py,specialized_decode/ampere/indexer.py}`), `serve/dsv41_fitq2_moe.py`, and `serve/fitq2_loader.py`:

| Module / Prefix | vLLM Layer Class | Full `[N, K]` -> Local `[N_loc, K_loc]` | Manifest Key(s) & Kind | `Fitq2LinearMethod` Sharding & Mode | TP=2 `all_reduce` Ordering | Verdict |
|---|---|---|---|---|---|---|
| `layers.{l}.ffn.experts` | `RoutedExperts` | `gu [4608,5120] -> [2304,5120]`<br>`dn [5120,2304] -> [5120,1152]` | `layers.{l}.ffn.experts.{e}.{gate_up,down}` (`packed`) | `pack_moe_layer`: `gu` split half-gate/half-up (`col_fused2`), `dn` K-slab (`row`) | `reduce_results=True` (or fused Ampere mHC `boundary_all_reduce` once after routed+shared sum) | **PASS** |
| `layers.{l}.attn.wq_b` | `ColumnParallelLinear` | `[32768,1280] -> [16384,1280]` | `layers.{l}.attn.wq_b.weight` (`fq6`) | `sharding="col"` (`a8`) | No AR (attention heads are TP-sharded) | **PASS** |
| `layers.{l}.attn.wo_a` | `DeepseekV4GroupedWoA` | `[8192,4096] -> [4096,4096]` | `layers.{l}.attn.wo_a.weight` (`fq6`) | `sharding="col"`, **forced `"bf16"`** (`_is_wo_a_layer`, `line 1144`) -> binds `layer.weight` | No AR (`torch.bmm` per local head) | **PASS** |
| `layers.{l}.attn.wo_b` | `RowParallelLinear` | `[5120,8192] -> [5120,4096]` | `layers.{l}.attn.wo_b.weight` (`fq6`) | `sharding="row"` (`a8`, `rot_in=128 \| 4096`) | `reduce_results=False` when `fuse_mhc_all_reduce=True` -> single fused mHC `boundary_all_reduce` | **PASS** |
| `layers.{l}.attn.fused_wqa_wkv` | `MergedColumnParallelLinear(..., disable_tp=True)` | `[1792,5120] -> [1792,5120]` | `(wq_a.weight, wkv.weight)` (`plain8`, distinct `sign_in`) | `sharding="none"` (`in_sharded=False, out_sharded=False`, 2-part `a8`) | Replicated (no AR) | **PASS** *(P1-6 `cat` overhead)* |
| `layers.{l}.ffn.shared_experts.gate_up_proj` | `MergedColumnParallelLinear` | `[4608,5120] -> [2304,5120]` | `(w1.weight, w3.weight)` (`fq4`, shared `sign_in`) | `sharding="col"` slices `w1` & `w3` each by TP=2 (`1152+1152`), matches `SiluAndMulWithClamp`! `auto`=`"bf16"`, `a8`=coalesced 1-launch! | No AR | **PASS** |
| `layers.{l}.ffn.shared_experts.down_proj` | `RowParallelLinear(..., reduce_results=False)` | `[5120,2304] -> [5120,1152]` | `layers.{l}.ffn.shared_experts.w2.weight` (`fq4`) | `sharding="row"`, `auto`=`"bf16"`, `a8`=`"a8"` | `reduce_results=False`; summed with routed partial before single TP AR | **PASS** |
| `layers.{1,14}.engram.wkv` | `ColumnParallelLinear` | `[25600,6144] -> [12800,6144]` | `layers.{1,14}.engram.wkv.weight` (`plain8`) | `sharding="col"` (`a8`) | Downstream Lamport `all_gather_columns` | **PASS** |
| `layers.{l}.attn.indexer.wq_b` | `ReplicatedLinear` | `[4096,1280] -> [4096,1280]` | `layers.{l}.attn.indexer.wq_b.weight` (`plain8`/`fq2p5`) | `sharding="none"` (`a8`); `AmpereIndexer.forward_q` calls `self._wq_b_proj -> self.wq_b(qr)` | Replicated (no AR) | **PASS** |
| `model.embed_tokens` | `VocabParallelEmbedding` | `[129280,5120] -> [64640,5120]` | `embed.weight` (`int8row`) | Dequantized in `iter_fitq2_safetensors_shard` -> BF16, vLLM TP-slices rows | `VocabParallelEmbedding` AR | **PASS** |
| `lm_head` | `ParallelLMHead` | `[129280,5120] -> [64640,5120]` | `head.weight` (`fq6` or `plain8`) | Dequantized in `iter_fitq2_safetensors_shard` -> BF16, vLLM TP-slices rows (`AmpereLogitsProcessor` safe) | `all_gather` logits | **PASS** *(P1-2 load RAM spike for `fq6`!)* |
| **Vision Tower (`vision_encoder.*`, `130` linears)** | `DeepseekV4ViT` / `DeepseekV4Aligner` (`quant_config=None`!) | Various (`fq6` if `--vision fq6`) | `vision.*` (`packed` `fq6`, `role="vision"`) | **NEVER CALLED (`quant_config=None`) + SKIPPED BY SHARD ITERATOR!** | N/A | **P0-3 FAIL (SILENT GARBAGE WEIGHTS!)** |
| **DSpark / MTP (`model.layers.{40..42}.*`, `main_proj`, `context_wkv_proj`)** | `DSparkDeepseekV41` (`dspark.py:124,165,194,554`) | 3 MoE/Attn layers + 2 projs (`7.93 GB` `fq6`) | `mtp.{0,1,2}.*` (`layer=-1, role="mtp"`) | **PREFIX MISMATCH -> FALLS BACK TO UNQUANTIZED BF16 (`~13.6 GiB/GPU`) + SKIPPED BY SHARD ITERATOR!** | N/A | **P0-4 FAIL (OOM / UNLOADED WEIGHTS!)** |

#### Detailed Analysis & Fixes for P0-3, P0-4, and P0-5

- **P0-3 — `--vision fq6` Leaves All 130 Vision Linear Weights Silently Uninitialized:**
  - **Root Cause:** In vLLM `v0.35.0` `models/deepseek_v4/common/vision.py:85,114,124,162,172,331,338`, `DeepseekV4ViT` and `DeepseekV4Aligner` instantiate every linear with `quant_config=None` (so `Fitq2Config.get_quant_method` is never invoked). Simultaneously, `iter_fitq2_safetensors_shard()` (`serve/dsv41_fitq2_moe.py:1532-1540`) skips **every** `packed`/`plain8` tensor whose `role != "head"`, and vLLM's `default_loader.py:579` skips unloaded-parameter verification whenever `quantization is not None`. Result: **boot succeeds with 0 errors while all 130 vision weights remain uninitialized `torch.empty()` garbage!**
  - **Fix (2-part):**
    1. Change `run_dsv41_fitq2_convert.sh:20` default from `VISION_MODE="fq6"` to **`VISION_MODE="exact"`** (`~0.88 GB` BF16 on disk, `0.00 GiB` GPU VRAM with `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`).
    2. In `serve/dsv41_fitq2_moe.py:1532-1540`, extend `iter_fitq2_safetensors_shard` so `packed`/`plain8` tensors with `rec.get("role") == "vision"` are dequantized to BF16 (so any existing `--vision fq6` checkpoint such as `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` also loads valid vision weights!).

- **P0-4 — DSpark / MTP (`--drafter fq6`) Completely Fails to Load / OOMs:**
  - **Root Cause:** In vLLM `v0.35.0` `models/deepseek_v41/nvidia/dspark.py:124,165,194,554`, DSpark constructs 3 draft layers with prefixes `model.layers.40.*`, `model.layers.41.*`, `model.layers.42.*` plus `model.main_proj` and `model.context_wkv_proj`. In FITQ 2.0 manifests (`fitq 2.0.1` & `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`), those tensors live under `mtp.{0,1,2}.*` with `rec["layer"] == -1` and `rec["role"] == "mtp"`. Neither `discover_layer_experts(40)` (`fitq2_loader.py:2106`) nor `resolve_manifest_tensor_names()` (`dsv41_fitq2_moe.py:300-360`) maps `layers.{40..42}` -> `mtp.{0..2}`, `main_proj` -> `mtp.0.main_proj.weight`, or `context_wkv_proj` -> `(mtp.0.attn.wkv.weight, mtp.1.attn.wkv.weight, mtp.2.attn.wkv.weight)`. Consequently, `Fitq2Config.get_quant_method` (`dsv41_fitq2_moe.py:1277-1288`) falls back to `UnquantizedFusedMoEMethod` + `UnquantizedLinearMethod`, allocating `~13.6 GiB/GPU` BF16 -> immediate OOM (while `iter_fitq2_safetensors_shard` skips all `packed` `mtp.*` tensors).
  - **Fix:** Until DSpark MTP support is explicitly wired, launch FITQ 2.0 **without** `--speculative-config` (or convert with `--drafter fq6` so weights are archived on disk, then implement the MTP prefix/expert bridge in `fitq2_loader.py` and `dsv41_fitq2_moe.py`: map `layer_idx >= num_hidden_layers` to `mtp.{layer_idx - num_hidden_layers}.*`, add `discover_mtp_experts(stage)` matching `mtp.{stage}.ffn.experts.{e}.{gate_up,down}` with `rec["role"] == "mtp"`, map `main_proj` & `context_wkv_proj`, and verify MTP TP=2 sharding).

- **P0-5 — `-sw4` `VLLM_DSV41_ENGRAM_FASTIO=1` Crashes `FastStaging._build_layers()` + Single-Threaded Engram Fallback Cliff:**
  - **Root Cause 1 (Crash on Startup):** In live production (`deepseek_hosted_fitq.env`), `VLLM_DSV41_ENGRAM_FASTIO=1` is enabled. Because `patch_fitq2_vllm.py:173-185` sets `table.is_bound = True` when `self._fitq2_reader is not None` while leaving `table._weight_file = None`, `FastStaging._build_layers()` (`serve/dsv41_engram_fastio.py:254-255, 338`) calls `_Layer.__init__(table)` which crashes with `TypeError: cannot unpack non-iterable NoneType object` on `w_fd, w_base, _, w_bytes = table._weight_file`. Although `FastStaging.__init__` catches/logs the traceback and falls back to `shipped_stage_step`, it leaves error tracebacks on every boot and disables all fast I/O!
  - **Root Cause 2 (Severe Prefill & Decode Latency Cliff):** The fallback `stage_fitq2_engram_layer()` (`dsv41_fitq2_moe.py:1656-1680`) + `Fitq2TableReader.lookup_raw_rows()` (`fitq2_loader.py:1105-1180`) performs:
    1. **Single-threaded Python loop** of `os.preadv` (`QD=1`, holding the GIL between syscalls) with `posix_fadvise(WILLNEED)` explicitly disabled (`patch_fitq2_vllm.py:217-226`)! For a 1,024-token cold prefill chunk (`~24,576` unique rows across 2 tables) on `/data2` SATA SSD (~100 µs random read at `QD=1`), that stalls **`~2.4 seconds per chunk` (~400 tok/s prefill vs `-sw4`'s 5,700 tok/s — a `14×` regression!)**.
    2. **Pageable CPU tensor copy:** `staged_cpu = torch.from_numpy(gathered).to(out.dtype)...; out.copy_(staged_cpu, non_blocking=True)` (`dsv41_fitq2_moe.py:1674-1677`) allocates fresh unpinned NumPy + PyTorch buffers every step, forcing PyTorch CUDA H2D into a **synchronous bounce-buffer copy** that stalls the host thread!
    3. **Per-step `packedrow` `fq6` Python/NumPy ring decoding** (`fitq2_loader.py:1197-1208`) on CPU for up to 24,576 rows per chunk.
  - **Fix:**
    1. In `serve/dsv41_engram_fastio.py:338` (`_build_layers`), check `if any(getattr(t, "_fitq2_reader", None) is not None for t in tables): return False` (clean skip, no exception/traceback).
    2. Upgrade `Fitq2TableReader` & `stage_fitq2_engram_layer`: (a) re-enable coalesced `posix_fadvise(WILLNEED)` in `advise_rows()` for `_fitq2_reader`, (b) read `scale` plane once into RAM for `fq6`/`int8row` (`768M × 2 B = 1.43 GiB` total across both tables — tiny!), (c) use a persistent C/`ThreadPoolExecutor` (`16–32` threads) or extend `libengram_fastio.so` to read `194 B`/`256 B`/`512 B` rows at `QD=32` directly into a **pre-allocated CUDA pinned host buffer** (`pin_memory=True`) for true async H2D, and (d) decode `fq6` rings on GPU (a tiny 30-line CUDA kernel reusing `csrc_v2/fitq2_codec.h`) rather than NumPy on CPU!

---

## Section 3: Cold-Boot Load Time, Sleep Mode & Rollback Safety

### 3.1 Cold-Boot Load Time, Page-Cache Eviction & Prepack Cache Audit (`P1-2`, `P1-3`, `P1-7`, `P1-8`)

1. **`_dequantize_head_to_bf16_tensor()` `fq6` CPU RAM Spike (`P1-2`, `dsv41_fitq2_moe.py:1464-1492` + `fitq2_loader.py:880-930`):**
   - The streaming 4,096-row chunked path in `_dequantize_head_to_bf16_tensor()` (`line 1468`) ONLY triggers for `rec["kind"] == "plain8" and rot_out == 1`.
   - For DeepSeek-V4.1 `--bpw 2.10` (and `--bpw 1.95`), `fitq plan` selects **`head_width = fq6`** (`kind == "packed"`, `rot_out == 1`). It falls through to `line 1490`: `ckpt.load_linear(logical_name, tp_rank=0, tp_size=1, sharding="none")` -> `dequantize_linear_to_fp32(loaded)` which allocates **`[129280, 5120]` in FP64 (`5.30 GiB`) + intermediate copies (`3–4×` peak = `~18–20 GiB/rank`, `~36–40 GiB` across 2 TP ranks concurrently)** AND runs single-threaded NumPy FWHT for ~30–60s!
   - **Fix:** Stream `packed` (`fq*`) `rot_out == 1` `head.weight` in 4,096-row (`256` N-tile) chunks (and TP-slice rows before decoding!), cutting peak host RAM from `~36–40 GiB` to `< 0.5 GiB` and halving decode time — or run `lm_head` directly through `Fitq2LinearMethod(linear_mode="a8")` (which also saves `0.385 GiB/GPU` VRAM and halves decode token-read bandwidth!).

2. **Prepack Cache (`VLLM_FITQ2_PREPACK_CACHE_DIR`) — Buffered I/O, Page-Cache Pollution & Invalidation Gaps (`P1-3`, `fitq2_loader.py:2540-2645`):**
   - **Cache Key & Invalidation (`fitq2_loader.py:2591-2639`):** Keys by `weights_sha256[:16]` directory + full `weights_sha256`, `format="fitq2-prepack/1"`, `layer_idx`, `tp_rank`, `tp_size`, and `bin_bytes` size check, written atomically via `os.replace`. **Good baseline.** However, two invalidation gaps remain:
     - **No data integrity checksum (SHA-256 / CRC32C / xxHash) on `.fitq2pack` bytes** and no `f.flush(); os.fsync(f.fileno())` before `os.replace` (`lines 2553-2589`). A power loss or crash during prepack creation can leave a zero-filled/corrupt `.fitq2pack` whose `st_size == bin_bytes` silently passes validation!
     - **Missing format-invariant keys in metadata:** `FITQ2_STREAM_WORD_ALIGN` (`16`), `fitq2_codec` version, and `dn_unit_ratio` pre-scaling flag are not recorded in `.json`.
   - **Cold-Boot Speed & Page-Cache Eviction:** `load_prepacked_moe_layer()` (`fitq2_loader.py:2607-2618`) opens `.fitq2pack` with buffered `os.open(O_RDONLY)`, reads into pageable NumPy via `os.preadv`, and transfers synchronously with `torch.from_numpy(...).to(device)`. Because vLLM `v0.35.0` also lacks upstream PR `#58625` (`--release-weight-page-cache`), loading `~130–145 GiB` of FITQ 2.0 shards/prepacks **evicts every hot Engram page from Linux page cache** and takes `~70–90s` (`~1.5–2.0 GB/s`) instead of `ToyBox456`'s `O_DIRECT` + `2 × 32 MiB` pinned double-buffered async H2D (`16–17s` at `~7.3 GB/s`).
   - **Fix:** (a) Use `O_DIRECT` (with 4 KiB-aligned TOC offsets) + `2 × 32 MiB` pinned host buffers + async H2D copies in `load_prepacked_moe_layer()`, (b) call `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)` after closing every non-table shard in `iter_fitq2_safetensors_shard()` and `pack_moe_layer()`, and (c) add `fsync()` + per-file `sha256` (or `blake2b`) + `stream_word_align` to prepack `.json`.

3. **Persistent Manifest Cache RAM Leak (`P1-7`, `dsv41_fitq2_moe.py:130, 200-222`):**
   - `_FITQ2_CKPT_CACHE` retains the full `Fitq2Checkpoint` object (`48,920`-entry `self.tensors` dicts, `self._shard_headers`, `self._part_locs`) in **both** TP worker processes forever after boot (`~400–750 MiB/rank` = `~0.8–1.5 GiB` wasted host RAM).
   - **Fix:** Add a post-load hook (e.g., at the end of `load_model` or lazily after layer 39's `process_weights_after_loading`) that clears `_FITQ2_CKPT_CACHE` (detaching open `Fitq2TableReader`s first since `DiskOffloadEngramTable` already owns their lifecycle).

4. **`--load-format` Bypass Guard (`P1-8`, `patch_fitq2_vllm.py:130-156`):**
   - `patch_fitq2_vllm.py` ONLY intercepts `safetensors_weights_iterator` in `weight_utils.py`. If an operator launches a FITQ 2.0 checkpoint with `--load-format fastsafetensors`, `--load-format runai_streamer`, or `enable_multithread_load=True`, vLLM bypasses `iter_fitq2_safetensors_shard`, tries to `mmap` giant Engram shards and load raw `.streams`/`.s_row` keys directly, and crashes/OOMs.
   - **Fix:** In `Fitq2Config.__init__()` or `default_loader.py`, assert `load_format in ("auto", "safetensors", "dummy")` and `not enable_multithread_load` when `is_fitq2_model_dir()` is True (failing fast with a clear message).

### 3.2 Sleep Mode L1 / L2 Compatibility Audit (`ToyBox456` Patch `#14`, `P1-3`)

Audited `Fitq2TP2MoEMethod` (`dsv41_fitq2_moe.py:570-660`) and `Fitq2LinearMethod` (`dsv41_fitq2_moe.py:865-1025`) against vLLM `v0.35.0` Sleep Mode L1/L2 and `ToyBox456/vllm-dsv41-fitq@6d66d0d183` Patch `#14`:

- **Sleep Mode L1 (CPU offload):** Works functionally for tensors registered as buffers/parameters on `layer`, **EXCEPT** `140+ GiB` of GPU weights exceed available free host RAM (`~112 GiB`) -> **host OOM if L1 sleep is invoked on 2× A100!**
- **Sleep Mode L2 (discard weights & reload on wake) — CURRENTLY INCOMPATIBLE:**
  1. `Fitq2TP2MoEMethod.process_weights_after_loading()` and `Fitq2LinearMethod.process_weights_after_loading()` allocate all `fitq2_*` buffers via `torch.from_numpy(...).to(device)` outside any `CuMemAllocator` `"fitq"` tag context, so L2 sleep either ignores them or backs them up into host RAM (OOM).
  2. Calling `process_weights_after_loading()` on wake allocates **new tensors with new `data_ptr()`s** and calls `layer.register_buffer(...)` / `layer.weight = nn.Parameter(...)` (`dsv41_fitq2_moe.py:859-864`), which **silently invalidates every captured CUDA Graph** referencing the previous addresses!
  3. **Fix (if Sleep Mode L2 is needed):** Port `ToyBox456` Patch `#14`: wrap `fitq2_*` allocations in `CuMemAllocator.get_instance().use_memory_pool(tag="fitq")` (deferrable/discardable on L2 sleep), and on wake/reload, reuse existing buffers via `.copy_(..., non_blocking=True)` in-place (preserving exact `data_ptr()`s for CUDA Graphs) instead of re-binding `register_buffer` / `nn.Parameter`.

### 3.3 Rollback Safety & Zero-Regression Isolation of FITQ 1.0 Modcall V2 (`P2-4` — **VERIFIED SOUND**)

Direct verification against all 4 pristine files extracted from `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` confirms **100% clean isolation** of live production `deepseek-hosted`:

| Verification Layer | Evidence | Verdict |
|---|---|---|
| **Pristine SHA-256 pinning (`patch_fitq2_vllm.py:61-260`)** | All 4 target digests (`quantization/__init__.py`, `deepseek_v41/quant_config.py`, `weight_utils.py`, `disk_engram.py`) match `-sw4` byte-for-byte. | **PASS** |
| **Orthogonality with `patch_vllm_sm80_fixes.py`** | `Dockerfile.fitq2:20-23` applies both patchers; `patch_vllm_sm80_fixes.py` touches 6 completely disjoint files (`compressor_utils.py`, `torch_utils.py`, `index_group.py`, `rejection_sampler_utils.py`, `deepseek_v41_encoding.py`, `host_memory.py`, `engram.py` — 0 overlap). | **PASS** |
| **Runtime activation gating** | `Fitq2Config` activates ONLY on `quant_method == "fitq"` (`version` starting with `"2"`, `tile_order == "input_major"`). `CudaPlatformBase.supported_quantization == []` (`v0.35.0` `platforms/interface.py:179`), so `"fitq"` passes platform checks cleanly. `quant_config.py` checks `is_fitq2_model_dir()` (`fitq_manifest.json` v2); `weight_utils.py` checks `is_fitq2_safetensors_shard()` (`__metadata__.format == "fitq"`); `disk_engram.py` checks `self._fitq2_reader is not None`. FITQ 1.0 (`quant_method == "fp8"` + `.fitq` container) never hits any FITQ 2.0 branch. | **PASS** |
| **Image & revert isolation** | `Dockerfile.fitq2` builds separate tag `vllm-dsv41-fitq2:0.35.0-sm80-dev`, leaving production `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` immutable. `patch_fitq2_vllm.py --revert` verifies `.orig-fitq2` pristine SHA-256 and restores byte-identically. | **PASS** |

---

## Section 4: Unattended 24–29h Conversion Script & Thermal/ECC Guard Audit

Audited [personalize/run_dsv41_fitq2_convert.sh](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/run_dsv41_fitq2_convert.sh), [personalize/STORAGE_AND_CONVERSION_RUNBOOK.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/personalize/STORAGE_AND_CONVERSION_RUNBOOK.md), live `ubuntuserver.local` `deepseek-autorecover.service` (`AUTORECOVER_LIVE=1`), `/usr/local/libexec/a100-idle-clock.py`, and `tools/run_fitq2_gpu_check.sh`.

### 4.1 Critical Safety Failures Blocking a 24–29h Unattended Run

1. **P0-1 — `/data2` `ENOSPC` Risk After 24–29h (`run_dsv41_fitq2_convert.sh:18, 156`):**
   - `TABLE_MODE="exact"` actually writes `393.23 GB` BF16 -> **`549.5 GB` total output** on `/data2` (`620 GB` free), while `line 156` checks `check_disk_gb "$OUT_DIR" 400 "out_ssd"`. If temp shard assembly or concurrent `/data2` writes exceed `70 GB`, conversion dies with `ENOSPC` at the final assembly stage after ~25h!
   - **Fix:** Default `TABLE_MODE="fq6"` (`305.2 GB` total -> `min_gb=360`), OR if `TABLE_MODE="exact"` is explicitly passed, require `min_gb=600` (enforcing cleanup of `/data2/alex/models` first).

2. **P0-6 — Service-Stop / Autorecover Race, Missing BAR0 HBM Clock Verification (Xid 48 Hazard) & Trap Bugs (`run_dsv41_fitq2_convert.sh:244-272`):**
   - **Live `deepseek-autorecover.service` (`AUTORECOVER_LIVE=1`, 30s timer) conflict:** `lines 262-265` run `docker stop deepseek-hosted` directly instead of `systemctl --user stop deepseek-hosted.service`, and **never acquire `flock` on `/home/alex/strata-deepseek-test-20261024/experiment.lock`**! Without `systemctl --user stop` (which logs the systemd stop job that `deepseek-autorecover` checks) AND without holding `experiment.lock`, `deepseek-autorecover` can detect `deepseek-hosted` as crashed within 30 seconds and attempt to restart vLLM right on top of `fitq convert`!
   - **Missing `deepseek-hosted.service` restart in `cleanup_and_restore()` (`lines 244-256`):** Only restarts `a100-fan-control.service`, `llm-router.service`, and `a100-idle-clock.service` — **never restarts `deepseek-hosted.service`** (leaving production down after conversion finishes or aborts!). Also `cleanup_and_restore()` runs under `set -e` without `set +e` at function entry, and `trap cleanup_and_restore EXIT` (`line 257`) omits `INT TERM` (if killed via `SIGTERM`, bash may exit cleanly only if signal is trapped explicitly so the child `fitq convert` and `$MON_PID` are stopped cleanly before services restart!).
   - **CRITICAL HBM Idle-Clock Xid 48 Hazard (`line 266`):** `run_dsv41_fitq2_convert.sh:266` runs `a100-idle-clock.py --restore` and prints `nvidia-smi`, **without verifying that BAR0 HBM clocks actually returned to `>= 1800 MHz` (`2133 MHz` nominal, vs `756 MHz` idle) or checking `/var/lib/a100-idle-clock/status.json` for `hbm_faulted`**! Launching sustained 250 W FP64/BF16 GPU quantization while an A100 is stuck at `756 MHz` idle HBM clock risks uncorrectable HBM double-bit ECC errors (`Xid 48`). Note `tools/run_fitq2_gpu_check.sh:235-330` already implements the exact `verify_active_hbm_clocks()` check — copy it!
   - **Unsafe blind restart on ECC fault:** If post-run `check_ecc_zero "post"` fails (`volatile_uncorr > 0` or `remapped_rows` increased), the script MUST **not** blindly restart `deepseek-hosted.service` / `a100-idle-clock.service` (which could hide a hardware fault or crash under idle-clock transition); instead leave GPUs idle and alert loudly.

3. **P1-4 — Silent BPW Drop (`2.10 -> 1.976`) & `plan`/`convert` Flag Divergence (`run_dsv41_fitq2_convert.sh:21, 172-215`):**
   - `line 21` hardcodes `MAX_EXPERT_CODES="1"`, passes `--max-expert-codes "$MAX_EXPERT_CODES"` to `fitq convert` (`line 206`), **but omits `--max-expert-codes` from `fitq plan`** (`lines 172-181`). Consequently, `--dry-run` reports `predicted_bpw=2.0996, text_gpu_vram_gib=137.79` while live `fitq convert` silently produces **`1.9758 bpw`** with **`+20.4%` worse `predicted_damage_proxy`** (`19,579.9 -> 23,568.7`)!
   - Furthermore, `docs/BENCHMARK_SM80_RESULTS.md` already proved heterogeneous 3-code `mix` runs at `61.1 µs` (`M=1`) vs `63.4 µs` uniform `fq2`, so `--max-expert-codes 1` provides **zero SM80 speed advantage**!
   - **Fix:** Default `MAX_EXPERT_CODES="3"`, default `BUDGET_BPW="1.95"` (if targeting DSpark MTP) or `"2.10"` (no MTP), AND pass `--max-expert-codes "$MAX_EXPERT_CODES"` identically to **both** `fitq plan` and `fitq convert`.

4. **P1-5 — Passive Thermal / ECC / Disk / Fan Watchdog (`run_dsv41_fitq2_convert.sh:275-290`):**
   - Over a 24–29h unattended run, the background watchdog (`lines 275-290`) ONLY prints `ALERT:` to log/stderr and **never terminates or pauses `fitq convert`** (even though `fitq convert` is 100% crash-resumable from `--work`!).
   - Also misses four critical signals: (a) `ecc.errors.corrected.volatile.total` surge (`> 0`), (b) `remapped_rows` delta, (c) `a100-fan-control.service` crashing/stopping mid-run, and (d) live free disk dropping below `30 GB` on `/` or `/data2`.
   - **Fix:** Launch `fitq convert` in background (`FITQ_PID=$!`), pass `$FITQ_PID` to the watchdog, and **actively `kill -TERM "$FITQ_PID"`** (graceful resumable abort) if: `core >= 78°C`, `hbm >= 88°C`, `volatile_uncorr > 0`, `volatile_corr >= 10`, `! systemctl is-active --quiet a100-fan-control.service`, or free space on `/` or `/data2` `< 30 GB`!

5. **Crash-Resume Idempotency Check (`run_dsv41_fitq2_convert.sh:109-111, 200-212`):**
   - **PASS on `--work`:** `fitq convert` without `--low-disk-noresume` resumes cleanly from `$WORK_DIR` when re-invoked with identical `--bpw`, `--max-ram`, `--max-expert-codes`, `--table`, `--drafter`, `--vision`, `--personalize`.
   - **Minor Gap:** `OUT_DIR` default includes `${BUDGET_BPW}` (`line 95`), so re-running after a mid-run crash safely targets the same `$WORK_DIR` and `$OUT_DIR`, **provided** `fitq convert` does not refuse an existing partial `$OUT_DIR` (verify `--resume` or clean partial `$OUT_DIR` only if `fitq_manifest.json` is absent) and **provided** `--max-ram` / `--max-expert-codes` are never changed across resumes (changing either invalidates the sensitivity plan signature!).

6. **P2-1 & P2-2 — Runbook / Script Path & Hardware Doc Drift:**
   - `STORAGE_AND_CONVERSION_RUNBOOK.md` uses `/data/hf-cache`, `/home/alex/work/fitq-runs/personalize/`, `/data2/fitq-out/...`; `run_dsv41_fitq2_convert.sh` uses `/data/hf_cache`, `/home/alex/work/fitq/personal/`, `/data2/models/...`.
   - `STORAGE_AND_CONVERSION_RUNBOOK.md:12` says `card 0 = 124 SMs, card 1 = 128 SMs`, contradicting `serve/run_deepseek_hosted_fitq.sh:57-58` (`GPU0 0000:01:00.0 = 128 SMs, GPU1 0000:49:00.0 = 124 SMs`).
   - `STORAGE_AND_CONVERSION_RUNBOOK.md:48` still states `torch_cuda: false` (already resolved per `REAL_MANIFEST_AUDIT.md:130`).
   - `run_dsv41_fitq2_convert.sh:137` divides `df -Pk` KiB by `1000000` (mixing binary KiB and decimal GB; ~2.4% conservative — switch to `df -PB1` or `1048576` for clarity).

---

## Section 5: Master Findings Register & Pre-Launch Remediation Sequence

| ID | Sev | Exact Location (`file:line`) | Issue Summary | Actionable Fix |
|---|---|---|---|---|
| **P0-1** | **P0** | `personalize/run_dsv41_fitq2_convert.sh:18,156`; `personalize/STORAGE_AND_CONVERSION_RUNBOOK.md:27,41`; `fitq 2.0.1` `assembly.py:46-83`, `exact_stream.py:258-291`, `inspect_model.py:714` | `--table exact` writes **`393.23 GB` BF16** (not `196.61 GB` FP8 -> `549.5 GB` total on `/data2` w/ `620 GB` free -> `ENOSPC` risk + `3.26×` host RAM thrashing). | Default `TABLE_MODE="fq6"` (`149.0 GB`, `305.2 GB` total, ~81% page-cache hot); if `exact` is explicitly requested, require `>= 600 GB` free on `/data2`. |
| **P0-2** | **P0** | `personalize/run_dsv41_fitq2_convert.sh:17`; `serve/dsv41_fitq2_moe.py:1143-1151,1451-1492` | `--bpw 2.10` (`c3`) inflates `+3.11 GiB/GPU` (`auto`) / `+2.12 GiB/GPU` (`a8`) above `fitq plan / 2` (`72.00 GiB` backbone + `3.99 GiB` MTP + `4.33 GiB` runtime = **`80.33 GiB/GPU` > `78.80 GiB` -> OOM at boot with DSpark MTP**). | Target **`--bpw 1.95` with `--max-expert-codes 3`** when serving with DSpark MTP `fq6` (`3.27 GiB/GPU` KV `auto` / `4.25 GiB/GPU` `a8` -> `~2.9M–4.0M` tokens), OR drop MTP (`--drafter omit`) if keeping `--bpw 2.10`. |
| **P0-3** | **P0** | `serve/dsv41_fitq2_moe.py:1532-1540`; `personalize/run_dsv41_fitq2_convert.sh:20`; vLLM `models/deepseek_v4/common/vision.py:85,114,124,162,172,331,338` | `--vision fq6` leaves all 130 vision linears silently uninitialized (`quant_config=None` + shard iterator skips `role != "head"` + `default_loader.py:579` skips unloaded check). | Default `VISION_MODE="exact"` (`~0.88 GB` BF16, `0 B` GPU VRAM via CPU vision offload) AND dequantize `role == "vision"` in `iter_fitq2_safetensors_shard`. |
| **P0-4** | **P0** | `serve/dsv41_fitq2_moe.py:300-360,1129-1195,1277-1288,1532-1540`; `serve/fitq2_loader.py:2106`; vLLM `models/deepseek_v41/nvidia/dspark.py:124,165,194,554` | DSpark / MTP (`--drafter fq6`) fails to resolve `model.layers.{40..42}.*` / `main_proj` / `context_wkv_proj` against manifest `mtp.{0..2}.*` (`layer=-1, role="mtp"`), falling back to unquantized BF16 (`~13.6 GiB/GPU` -> OOM) while skipping `packed` `mtp.*`. | Disable DSpark until wired, OR add `layers.{40+s}` -> `mtp.{s}`, `main_proj` -> `mtp.0.main_proj.weight`, `context_wkv_proj` -> `(mtp.{0,1,2}.attn.wkv.weight)`, and `discover_mtp_experts(stage)`. |
| **P0-5** | **P0** | `serve/dsv41_engram_fastio.py:254-255,338`; `serve/patch_fitq2_vllm.py:173-185,217-226`; `serve/dsv41_fitq2_moe.py:1656-1680`; `serve/fitq2_loader.py:1105-1180` | `VLLM_DSV41_ENGRAM_FASTIO=1` crashes `FastStaging._build_layers()` on `table._weight_file=None`; fallback runs single-threaded Python `os.preadv` (`QD=1`, `posix_fadvise` disabled) + unpinned sync H2D copy (`~14×` cold prefill cliff on SATA SSD). | Guard `FastStaging._build_layers()` against `_fitq2_reader is not None`; re-enable `advise_rows`, cache `fp16` row scales in RAM (`1.43 GiB`), use threaded/C reader into pre-allocated pinned host buffer, and decode `fq6` rows on GPU. |
| **P0-6** | **P0** | `personalize/run_dsv41_fitq2_convert.sh:244-272` | Stops container with `docker stop` instead of `systemctl --user stop deepseek-hosted.service`, holds no `flock` on `experiment.lock` (races live `deepseek-autorecover`!), skips BAR0 HBM clock `>= 1800 MHz` + `hbm_faulted` check (Xid 48 hazard), omits `INT TERM` trap & `deepseek-hosted.service` restore. | Hold `flock` on `experiment.lock`, stop/restore via `systemctl --user`, copy `verify_active_hbm_clocks()` from `tools/run_fitq2_gpu_check.sh:235-330`, trap `EXIT INT TERM` with `set +e`, and gate service restart on clean post-ECC. |
| **P1-1** | **P1** | `csrc_v2/fitq2_fast.cu:1218-1223,1330,1372`; `csrc_v2/fitq2_ref_ops.cu:736-740`; `csrc_v2/fitq2_linear_fast.cu:1025,1034` | `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 51248)` runs unconditionally on every decode MoE launch (80 CUDA driver calls/step + CUDA Graph capture hazard). | Guard every `cudaFuncSetAttribute` with per-template `static bool` / `std::call_once` warmed up outside CUDA Graph capture. |
| **P1-2** | **P1** | `serve/dsv41_fitq2_moe.py:1464-1492`; `serve/fitq2_loader.py:880-930` | `_dequantize_head_to_bf16_tensor()` decodes `fq6` `head.weight` in full FP64 NumPy on both ranks concurrently -> **`~36–40 GiB` CPU RAM spike** + 30–60s cold-boot stall. | Stream `packed` (`rot_out==1`) `head.weight` in 4,096-row chunks (with early TP row slicing) or run `lm_head` via `Fitq2LinearMethod(linear_mode="a8")`. |
| **P1-3** | **P1** | `serve/dsv41_fitq2_moe.py:570-660,859-1025`; `serve/fitq2_loader.py:2540-2645` | Sleep Mode L2 incompatible (no `CuMemAllocator` `"fitq"` tag; reload mutates `data_ptr()` breaking CUDA Graphs). Prepack cache uses buffered `os.preadv` + sync H2D (~70–90s + evicts Engram page cache) and lacks `fsync`/data hash. | Add `O_DIRECT` + 2×32 MiB pinned async H2D + `posix_fadvise(DONTNEED)` + `fsync`/data hash to prepack cache; port `ToyBox456` Patch `#14` (`"fitq"` tag + in-place `.copy_()`) before enabling Sleep L2. |
| **P1-4** | **P1** | `personalize/run_dsv41_fitq2_convert.sh:21,172-215` | `MAX_EXPERT_CODES=1` silently drops `2.10 -> 1.976 bpw` (`+20.4%` damage) and is omitted from `fitq plan`, hiding the mismatch during `--dry-run`. | Default `MAX_EXPERT_CODES="3"` and pass `--max-expert-codes "$MAX_EXPERT_CODES"` to both `fitq plan` and `fitq convert`. |
| **P1-5** | **P1** | `personalize/run_dsv41_fitq2_convert.sh:275-290` | Thermal/ECC watchdog only logs alerts; never aborts `fitq convert` on thermal/ECC/fan/disk trip and omits corrected ECC, remapped rows, fan-service status, and free-disk threshold checks. | Run `fitq convert` in background and have watchdog send graceful `SIGTERM` on `core>=78°C`, `hbm>=88°C`, `uncorr_ecc>0`, `corr_ecc>=10`, fan service down, or `<30 GB` free on `/` or `/data2`. |
| **P1-6** | **P1** | `csrc_v2/fitq2_ref_ops.cu:982-984,1034-1037`; `serve/dsv41_fitq2_moe.py:1074-1093` | `fitq2_linear_a8` allocates `xq`/`xs`/`xsum`/`partials` via `at::empty` every call; unfused `attn.fused_wqa_wkv` adds 3 allocs + `torch.cat` per layer (120 allocs/40 `cat`s per step). | Reuse a shared per-device linear scratch buffer for `xq/xs/xsum/partials` and allow writing directly into output slices (eliminating `torch.cat`). |
| **P1-7** | **P1** | `serve/dsv41_fitq2_moe.py:130,200-222` | `_FITQ2_CKPT_CACHE` keeps `48,920`-entry manifest dicts (`~0.8–1.5 GiB` across 2 ranks) resident in host RAM forever after boot. | Clear `_FITQ2_CKPT_CACHE` (detaching live `Fitq2TableReader`s) once model loading finishes. |
| **P1-8** | **P1** | `serve/patch_fitq2_vllm.py:130-156` | Only `safetensors_weights_iterator` is patched; incompatible `--load-format` (`fastsafetensors`, `runai_streamer`) or `enable_multithread_load` bypasses FITQ 2.0 shard filtering. | Fail fast in `Fitq2Config` / loader if `is_fitq2_model_dir()` is paired with unsupported `load_format` or `enable_multithread_load`. |
| **P2-1** | **P2** | `personalize/STORAGE_AND_CONVERSION_RUNBOOK.md:12,41-48,225-245` vs `personalize/run_dsv41_fitq2_convert.sh:34-39`; `serve/run_deepseek_hosted_fitq.sh:57-58` | Path drift (`/data/hf-cache` vs `/data/hf_cache`, `/data2/fitq-out` vs `/data2/models`, `fitq-runs` vs `fitq`), swapped GPU 0/1 SM counts, stale `torch_cuda: false` note. | Reconcile runbook paths, SM counts (`GPU0=128, GPU1=124`), and `torch_cuda: true` status with live scripts. |
| **P2-2** | **P2** | `personalize/run_dsv41_fitq2_convert.sh:137` | `df -Pk` KiB divided by `1000000` mixes binary KiB and decimal GB (~2.4% conservative). | Use `df -PB1` divided by `1000000000` (GB) or `1073741824` (GiB) consistently. |
| **P2-3** | **P2** | `serve/dsv41_fitq2_moe.py:868-899` | `_load_bf16_weight()` decodes `wo_a` and `shared_experts` sequentially in single-threaded FP64 NumPy (~15–25s cold boot). | Parallelize `_load_bf16_weight()` with `ThreadPoolExecutor` or unrotate via GPU FP32/FP64 FWHT (<1s). |
| **P2-4** | **P2** | `serve/patch_fitq2_vllm.py`; `serve/Dockerfile.fitq2`; `serve/patch_vllm_sm80_fixes.py` | Production FITQ 1.0 Modcall V2 (`deepseek-hosted`) zero-regression isolation. | **VERIFIED SOUND** — all 4 pristine SHA-256s match `-sw4`, orthogonal to `patch_vllm_sm80_fixes.py`, strict manifest/metadata gating, separate image tag, verified `--revert`. |

### Recommended Pre-Launch Remediation Sequence

1. **Before starting the 24–29h personalized conversion (`ubuntuserver.local`):**
   - Fix **P0-1**, **P0-2** (decision: `--bpw 1.95` + `--max-expert-codes 3` for DSpark MTP headroom, or `--bpw 2.10` + `--drafter omit`), **P0-3** (`--vision exact`), **P0-6** (`experiment.lock` + `systemctl --user` + BAR0 HBM clock guard + `INT`/`TERM` trap + gated restore), **P1-4**, and **P1-5** (active watchdog `SIGTERM`) in `personalize/run_dsv41_fitq2_convert.sh`.
   - Cherry-pick upstream `Morrowmake/fitq` open PRs `#71` (32K `wq_b` VRAM reclaim) & `#72` (`_RowGatherFn` deterministic DeepSeek-V4.1 Fisher backward speedup) into `/home/alex/work/fitq` before live conversion.
2. **Before building the production FITQ 2.0 serving image (`vllm-dsv41-fitq2:0.35.0-sm80-dev`):**
   - Fix **P0-3** (vision `packed` dequant fallback), **P0-4** (DSpark MTP `mtp.{0..2}.*` loader bridge — or explicitly gate DSpark off for Phase 1), **P0-5** (guard `FastStaging._build_layers()` + threaded/pinned Engram reader + GPU `fq6` decode), **P1-1** (`static bool` guard on `cudaFuncSetAttribute`), **P1-2** (chunked `fq6` `lm_head` decode or `a8` `lm_head`), **P1-3** (`posix_fadvise(DONTNEED)` + `O_DIRECT`/checksummed prepack cache), **P1-7** (release `_FITQ2_CKPT_CACHE`), and **P1-8** (`--load-format` guard).
   - Benchmark `VLLM_FITQ2_LINEAR_MODE=a8` vs `auto` on `shared_experts` now that `csrc_v2/fitq2_linear_fast.cu` provides SM80 Tensor-Core IMMA (`a8` reclaims `+0.82–0.99 GiB/GPU` -> `+0.8M–0.9M` extra KV tokens!).
