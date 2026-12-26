# Upstream vLLM, `vllm-sm80`, and Morrowmake Ecosystem Audit

**Date:** 2026-12-26  
**Target host:** `ubuntuserver.local` — 2× NVIDIA A100 80GB PCIe (`sm_80`, PCIe P2P, no NVLink, no hardware FP8)  
**Audited production image:** `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4`  
**Audited worktree:** `/Users/alex/development/worktrees/fitq2-sm80-20261226` (FITQ 2.0 SM80 port)  
**Related doc:** [HY41_SM80_PORT_ASSESSMENT.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/HY41_SM80_PORT_ASSESSMENT.md)

---

## Executive Summary — Top 5 High-Impact Findings

1. **Apache-2.0 SM80 FITQ 2.0 + Hy4.1-Flash + DFly 2.1 + Sparse-MLA Stack Already Exists (`circuitbreaker77/vllm-fitq-a100`):**  
   Updated 2026-12-25 (`Apache-2.0`), [circuitbreaker77/vllm-fitq-a100](https://github.com/circuitbreaker77/vllm-fitq-a100) runs FITQ 2.0 on unmodified vLLM with A100-tuned CUDA kernels **and already serves Hy4.1-Flash + DFly 2.1 on SM80** at 62/82/89 tok/s (essay/code/JSON) and 5,000–6,400 tok/s prefill via a 252-LOC `sparse_attention.cu` (`K=512/576, V=512, H=32/64, learnable_sink`, 2-part BF16 hi+lo weights) and 240-LOC `fp8_index.cu`. This drops Hy4.1-Flash SM80 porting effort from ~2–3 weeks (from scratch) to **~3–5 days** (primarily adding NVMe/UVA offload for Hy4.1's 4×29.5 GiB = 118 GiB Engram tables on 2×80GB, plus PP=2 or `H=16` TP=2 support and backporting vLLM `#77374`).
2. **Immediate Bit-Exact & High-ROI SM80 FITQ 2.0 Kernel Wins for `csrc_v2/`:**
   - **Zero-I2F magic float bias (`0x4B400000` = `1.5 * 2^23`):** Eliminates `I2F.F32.S32` (16 ops/clk/SM) in our block-128 flush loop in [fitq2_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L651-L676) in favor of FP32 subtraction (64 ops/clk/SM) — **100% bit-exact** across all 15 FITQ 2.0 codes (`max |2*iacc - 229*sum| = 3.72M < 2^22 = 4.19M`).
   - **Fast dense/`plain8` linear kernel + BF16 small shared experts:** Our [fitq2_ref_ops.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_ref_ops.cu#L252-L280) currently has only a reference `fitq2_linear_a8`. `circuitbreaker77` demonstrated `[n/16][k/64][16][64]` `plain8` layout (`37.5 → 31.8 µs`), wide `128×256` dense prefill (`+10–14%` in FITQ 2.0), and that unpacking small shared experts to BF16 is 2–3× faster than FITQ while keeping `lm_head` in `plain8` halves token-read bandwidth.
   - **CUDA 13.2 `nvcc` miscompilation warning:** `nvcc 13.2` (our exact container compiler!) miscompiled C++ struct-array member initializers (`Sums acc[G][2]`, initializing only `[0][0]`). Keep explicit loop initialization in `csrc_v2/`.
3. **Critical Strategic Warning on Upstream `vllm-project/vllm` Ampere Kernel Deletion:**  
   - `vllm` **`v0.36.0`** (released 2026-12-25, commit `770a0d5eab`) **still retains all 16 files** in `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/`.
   - **However, post-`v0.36.0` `main` already merged [`#75813`](https://github.com/vllm-project/vllm/pull/75813) (2026-12-22), which DELETED `ampere/all_reduce.py`, `ampere/mhc.py`, and `ampere/mhc_projection.py`** (breaking `patch_ampere_one_shot_tp2.py` and fused Ampere mHC), and **open PR [`#77746`](https://github.com/vllm-project/vllm/pull/77746) (updated 2026-12-26) proposes deleting the entire `specialized_decode/ampere/` directory** (all remaining 13 files: `sparse_mla.py`, `mqa_logits.py`, `topk.py`, `indexer.py`, `gemv.py`, etc.). **Do not blindly rebase DeepSeek-V4.1 onto `vllm` `main`/future `v0.37.0` without vendoring `specialized_decode/ampere/`.**
   - Also note: **Hy4.1-Flash support ([`#77374`](https://github.com/vllm-project/vllm/pull/77374), merged 2026-12-24) is NOT in `v0.35.0` or `v0.36.0`** — `main` nightly ≥ 2026-12-24 only (or a clean 13-file backport).
4. **Five Small, High-Priority Upstream vLLM Bugfixes Missing on `v0.35.0`:**
   - [`#73388`](https://github.com/vllm-project/vllm/pull/73388): 3-line guard in `CompressedSlotMappingKernel` preventing writes to shared reserved `null_block = 0` (silent KV cache corruption; not even in `v0.36.0`).
   - [`#74126`](https://github.com/vllm-project/vllm/pull/74126): Create sparse-MLA/aux CUDA streams outside PyTorch's 32-stream round-robin pool (fixes hidden CUDA-graph stream-aliasing stalls; not in `v0.36.0`).
   - [`#74588`](https://github.com/vllm-project/vllm/pull/74588): Reject `NaN` draft logits in speculative rejection sampling instead of silently accepting/collapsing to `token_id=0` (not in `v0.36.0`).
   - [`#77451`](https://github.com/vllm-project/vllm/pull/77451): Fix DeepSeek-V4.1 leading `system` message missing `<｜Assistant｜>` header (in `v0.36.0`).
   - [`#70550`](https://github.com/vllm-project/vllm/pull/70550): Clear pending CUDA error after failed host (un)registration in `deepseek_v41/common/engram.py` (in `v0.36.0`).
5. **Upstream `ToyBox456/vllm-dsv41-fitq` & `Morrowmake/fitq` Updates:**
   - Our base repo [ToyBox456/vllm-dsv41-fitq](https://github.com/ToyBox456/vllm-dsv41-fitq) shipped commit [`6d66d0d183`](https://github.com/ToyBox456/vllm-dsv41-fitq/commit/6d66d0d183) (2026-12-25) with **Patch #14** (Sleep Mode L2 with deferrable `"fitq"` tag, `-6 GiB` boot peak via target/draft MemPool split, and `Mxfp4MoEMethod._setup_kernel` `+500 MiB/cycle` reload leak fix) plus `O_DIRECT` + pinned double-buffered async H2D TP=2 prepack (`100s → 16–17s` cold load).
   - Local `/home/alex/work/fitq` is already at `Morrowmake/fitq` HEAD (`v2.0.1`, `ee2a20dc32`, 2026-12-26). Open PRs [`#72`](https://github.com/Morrowmake/fitq/pull/72) (`_RowGatherFn` for deterministic DeepSeek-V4.1 sparse-attention Fisher backward) and [`#71`](https://github.com/Morrowmake/fitq/pull/71) (32K `wq_b` VRAM reclaim before host FP64 punt) are directly relevant when we run FITQ 2.0 quantization/personalization on 2× 80GB A100s.

---

## 1. Exact Baseline & Patch Inventory of `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4`

Verified read-only from `docker image inspect` and container filesystem inspection on `ubuntuserver.local`:

| Layer / Source | Version / Commit | Date | Contents |
|---|---|---|---|
| **Upstream Base** | `vllm/vllm-openai:v0.35.0`<br>`ai.vllm.build.commit`: `e16080dbffc222034c85eb8cc0bcce00a2ef0463` | 2026-12-08 | vLLM 0.35.0, Python 3.14, PyTorch 2.14, CUDA 13.2.1 (`13.2.75-1`), Triton 3.8.0, `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 12.0"`. Includes full 16-file `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/` and `vllm/models/hy_v4{,_flash}/` (Hy4.0 only; no Hy4.1 DFly 2.1). |
| **Base SM80/FITQ1 Patch Layer** | [ToyBox456/vllm-dsv41-fitq](https://github.com/ToyBox456/vllm-dsv41-fitq) `@78da0397a6` (`/opt/vllm-dsv41-fitq`) | 2026-12-18 | Patches `#1–#13`: Disk-Engram zero-mmap (`#1–#6`), SM80 dense MXFP8 Marlin `-8.5 GiB/GPU` (`#7a–#7b`), mHC/columns (`#8a–#8b`), Ampere PCIe P2P `all_reduce`/`all_gather` (`#9a–#9b`), `dsv4_topk` (`#10`), sampling penalties (`#11a–#11c`), FITQ 1.0 hybrid 2-bucket MoE (`#12`), DSpark (`#13`). **Missing:** 2026-12-25 commit `6d66d0d183` (Patch `#14` Sleep L2, `O_DIRECT` prepack, Trellis opt). |
| **Overlay 1 (`vo1`)** | [Dockerfile.overlay](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/Dockerfile.overlay) | 2026-12-19 | `vision_offload` (CPU-resident ViT tower via `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`). |
| **Overlay 2 (`sw2`)** | [Dockerfile.sweep](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/Dockerfile.sweep) | 2026-12-19 | `fitq_fastpack`, `kv_reserve_scale`, `dspark_causal_prefix`, `jit_warmup`. |
| **Overlay 3 (`sw3`)** | [Dockerfile.sw3](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/Dockerfile.sw3) | 2026-12-20 | `engram_fastio` (C threaded reader + RAM scales + read-ahead), `indexer_workspace`, `dsv41_toolcalls` (tool-arg grounding & slot args). |
| **Overlay 4 (`sw4`, Live)** | [Dockerfile.sw4](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/Dockerfile.sw4) | 2026-12-20 | `engram_fastio` (ABI 2 batched decode staging), `shared_topk` (S3, live), `wo_a_fp8` (S1, adapted from `Morrowmake/vllm-cmp170hx@e11b375`), `sm80_gemv_hybrid` (S2), `ampere_one_shot_tp2` (S4), `vision_offload` (V1 two-buffer H2D prefetch), `mm_preprocess_pool` (V2). |
| **Dev FITQ 2.0 Overlay** | [Dockerfile.fitq2](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/Dockerfile.fitq2) + [patch_fitq2_vllm.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/patch_fitq2_vllm.py) | 2026-12-26 | 4 sha256-pinned vLLM edits + `_fitq2_C.so` ([fitq2_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu) + [fitq2_ref_ops.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_ref_ops.cu)) + [fitq2_loader.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/fitq2_loader.py) + [dsv41_fitq2_moe.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/dsv41_fitq2_moe.py). Coexists with FITQ 1.0. |

---

## 2. Inventory of Morrowmake's Repositories & Forks

All 20 public repositories under `github.com/Morrowmake` were audited via GitHub API on 2026-12-26:

| Repository | Fork? | Default / Active | Last Pushed | Relevance & Key Findings |
|---|---|---|---|---|
| **[Morrowmake/fitq](https://github.com/Morrowmake/fitq)** | No | `main` (`ee2a20dc32`, `v2.0.1`) | 2026-12-26 | **Active primary format + quantizer** (Apache-2.0 / CC BY 4.0). `/home/alex/work/fitq` on `ubuntuserver.local` is already at exact HEAD (`v2.0.1`). **Contains no inference/serving CUDA kernels** (spec, `reader2/`, quantizer, calibration/healing, `vectors_v2/` only). See §2.1 below. |
| **[Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx)** | Yes (`vllm`) | `plugin` (`249b45b16d`), `plugin-dev` (`b2c9487dd5`), `queue/330c5bffee`, `queue/165213f911`, frozen `ampere` | 2026-11-02 | **Frozen/quiet since Nov 2** (based on ~v0.33 upstream; **no FITQ 2.0, no Hy4/Hy4.1**). Contains rich SM80 `vllm_sm80` plugin + EXL3/Marlin extensions + DeepSeek-V4.1 ops (`sm80_wo_a_grouped.py`, split-KV decode attention, compressed Flags all-reduce, native `engram_fetch.cpp`). See §2.2 below. |
| **[Morrowmake/TensorFold](https://github.com/Morrowmake/TensorFold)** | Yes (`ashhart/TensorFold`) | `main` (`78d4b02110`) + `feat/fitq-pr1..pr4` | 2026-12-12 | FITQ 1.0 branches only. Active FITQ 2.0 work moved upstream into `ashhart/TensorFold` (PRs `#11425`, `#11944`, `#12050`). See §2.3 below. |
| **[Morrowmake/dsv41-flash-cmp170hx-recipe](https://github.com/Morrowmake/dsv41-flash-cmp170hx-recipe)** | No | `main` (`b6b5bfcf7b`, v1.0.2) | 2026-11-02 | 4× CMP 170HX EXL3 DeepSeek-V4.1 recipe pinning `vllm-cmp170hx@e11b375ab9`. Superseded for FITQ by newer community recipes. |
| Other TensorFold / vLLM recipes & tools (`glm53-*`, `qwen38-*`, `Qwen4-35B-*`, `Inkling-2-Mini-*`, `tensorfold-fitq-images`, `cmpunlocker`, `ga100vfi`, `stitch-*`, `local-studio`) | Mix | — | Sep–Dec 12 | No FITQ 2.0 vLLM kernels or Hy4.1/DSv4.1 SM80 updates. |

### 2.1 `Morrowmake/fitq` (`v2.0.0` → `v2.0.1` & Open PRs/Issues)

- **Key commits in `v2.0.1` (`9a65196ce5..ee2a20dc32`, already in `/home/alex/work/fitq`):**
  - [`f9906ae6d7`](https://github.com/Morrowmake/fitq/commit/f9906ae6d7) (PR `#53`): Added `.up` to `UNIVERSAL_TP_ROW_SHARDED_SUFFIXES` and enforced uniform `rot_out` across fused `gate_up` tensors. Fixed a silent split-`rot_out` bug (e.g., `I=2304, tp_div=4 → 576 = 9×64` previously emitted `rot_out=64` for `gate` and `128` for `up`). Note: older v2.0.0/v1.0 files in the wild can still exhibit split `gate`/`up` `rot_out` (handled explicitly in `circuitbreaker77`'s `CURIOSITIES`); our `fitq2_loader.py` validates uniform `rot_out` cleanly for v2.0.1+ checkpoints.
  - [`8d7f7f24c7`](https://github.com/Morrowmake/fitq/commit/8d7f7f24c7): Enabled activation-weighted `gamma_H` row scales and combined shrink-KL pricing by default (improves quantization quality in new conversions).
  - [`6d1e749f3a`](https://github.com/Morrowmake/fitq/commit/6d1e749f3a) (PR `#64`): Ling-3.3-flash support (CSA sparse indexer, list `layer_group_size`).
  - [`b8fe17acc8`](https://github.com/Morrowmake/fitq/commit/b8fe17acc8): Fisher unified-memory auto-sizing, scratch overrides, content resume.
- **High-value open PRs / issues to track for our own FITQ 2.0 quantization & testing:**
  - **[PR `#72`](https://github.com/Morrowmake/fitq/pull/72)** (`perf(deepseek_v41): use row-wise _RowGatherFn`): Replaces `kv.gather` with `index_select`/`index_add_` under deterministic autograd (`512×` fewer scatter indices in DeepSeek-V4.1 `fisher_sens` backward, 0-bit exact parity). **Apply/cherry-pick if running `fisher_sens` personalization on DeepSeek-V4.1!**
  - **[PR `#71`](https://github.com/Morrowmake/fitq/pull/71)** (`fix(convert): reclaim VRAM before punting wide FP64 H_out to host and route 32K wq_b shards to >=70 GiB GPUs`): Prevents host-RAM OOM when converting DeepSeek-V4.1's `32768×32768` `attn.wq_b` (~28 GiB FP64 Cholesky).
  - **[PR `#70`](https://github.com/Morrowmake/fitq/pull/70)** (eliminates `SharedExpertStore` `open_readonly` eviction TOCTOU race during multi-GPU Fisher backward), **[PR `#78`](https://github.com/Morrowmake/fitq/pull/78)** (prevents `checked_digest` hang on full queue), and **[PR `#80`](https://github.com/Morrowmake/fitq/pull/80)** (reclaims PyTorch `CachingHostAllocator` pinned `/dev/shm`, `FITQ_STREAM_PIN=0`).
  - **[Issue `#87`](https://github.com/Morrowmake/fitq/issues/87)** (`vectors_v2` conformance suite): Upcoming refusal + golden test vectors covering `packedrow`, `int8row`, `plain8`, and all 15 `fq*` codes — run against our `fitq2_loader.py` & `_fitq2_C.so` once merged.

### 2.2 `Morrowmake/vllm-cmp170hx` — Reusable SM80 Techniques (Apache-2.0)

Although `vllm-cmp170hx` stopped advancing on 2026-11-02 (`plugin` = `249b45b16d`, `plugin-dev` = `b2c9487dd5`), four DeepSeek-V4.1 SM80 techniques remain notable:

1. **Two-part BF16 (`hi + lo`) softmax weights in split-KV decode attention** ([`f31937ca95`](https://github.com/Morrowmake/vllm-cmp170hx/commit/f31937ca95), [`ffce2f3333`](https://github.com/Morrowmake/vllm-cmp170hx/commit/ffce2f3333), `VLLM_DEEPSEEK_V41_SPLITKV_DECODE`): Splits `p` into `hi = bf16(p)` and `lo = bf16(p - hi)` across two BF16 MMAs with FP32 accumulation (`~2^-17` relative error vs FP64, eliminating single-BF16 probability rounding drift). Also independently used by `circuitbreaker77/vllm-fitq-a100`'s `sparse_attention.cu`.
2. **Lossless compressed Flags All-Reduce v2 + 1-shot `<=8 KiB`** ([`76a34eb2c8`](https://github.com/Morrowmake/vllm-cmp170hx/commit/76a34eb2c8), `VLLM_SM80_ALLREDUCE_COMPRESS`): Per-warp shared-exponent 3/4-bit delta wire format (`~27%` fewer PCIe link bytes, bitwise identical, 1.23–1.39× speedup at TP4) plus 1-shot for `<=8 KiB` (`8.5 → 6.2 µs`). Our `-sw4` already has 1-shot TP2 (`patch_ampere_one_shot_tp2.py`), but not wire compression (primarily helpful on bandwidth-limited PCIe at larger M/prefill).
3. **CUDA-graph-safe SSD Engram via `cudaLaunchHostFunc` + THP non-pinned host scale/row cache** (`csrc/exl3/engram_fetch.cpp`, `vllm_sm80/models/deepseek_v41/sm80_engram.py`):
   - Queues native GIL-free fetch directly on the lookup CUDA stream via `cudaLaunchHostFunc` between D2H index copy and H2D row copy (graph-capturable in FULL graphs).
   - Allocates resident scales/row-cache as `mmap` anonymous memory with `MADV_HUGEPAGE` rather than CUDA pinned allocator (avoiding PyTorch caching pinned allocator's power-of-two rounding bloat: e.g., 22.9 GiB → 32 GiB!).
4. **`sm80_wo_a_grouped.py`** ([`e11b375ab9`](https://github.com/Morrowmake/vllm-cmp170hx/commit/e11b375ab9)): Already adapted into our [serve/dsv41_wo_a_fp8.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/dsv41_wo_a_fp8.py) (S1).

### 2.3 FITQ 2.0 Integration Gotcha from `ashhart/TensorFold#11944`

- **[`ashhart/TensorFold#11944`](https://github.com/ashhart/TensorFold/pull/11944)** (merged 2026-12-26) caught a subtle FITQ 2.0 folder trap: `Morrowmake/fitq` writes a `quantization_config` field into `config.json`, so `sha256(config.json)` on disk **differs from `meta.model.config_sha256`** (which records the original unquantized `config.json` hash for drafter pairing, whereas `meta.source_files` holds the hash of the written `config.json`).
- **Status in our worktree:** Verified [serve/fitq2_loader.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/fitq2_loader.py) — we validate `meta.signature` and `meta.weights_sha256` without rejecting `config.json` against `meta.model.config_sha256`, so we do **not** hit this bug. Keep this distinction if `config.json` hash verification is ever added.

---

## 3. Community SM80 & FITQ 2.0 Repositories Audit

Four highly active community repositories (updated 2026-12-24 to 2026-12-26) contain concrete SM80 kernels, Hy4.1-Flash ports, and runtime optimizations directly applicable to our 2× A100 80GB host:

### 3.1 `circuitbreaker77/vllm-fitq-a100` (Apache-2.0, updated 2026-12-25) — **Highest-Impact Discovery**

[circuitbreaker77/vllm-fitq-a100](https://github.com/circuitbreaker77/vllm-fitq-a100) is an Apache-2.0 vLLM plugin (`--quantization fitq --load-format fitq`, no vLLM fork) built specifically for **A100 80GB PCIe (`sm_80`)**, PyTorch 2.14, CUDA 13.2, and vLLM nightly `0.36.0rc1.dev870+gfbad252b9`. It supports **both FITQ 1.0 and FITQ 2.0** (PP-only, no TP, no `packedrow`).

#### A. Hy4 / Hy4.1-Flash + DFly 2.1 on A100 SM80 (Working Today!)

Measured on 4× A100 80GB PCIe (175 W, PP=4, BF16 KV, FITQ 2.0 4.0 bpw):
- **Hy4.1-Flash + DFly 2.1:** `62 / 82 / 89 tok/s` (essay/code/JSON), `5,000 tok/s` prefill (`6,400 tok/s` without drafter).
- **Complete Apache-2.0 SM80 attention + indexer stack (~1,087 LOC total):**
  - `kernels/sparse_attention.cu` (252 LOC): Native SM80 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` online-softmax sparse-MLA kernel (`kValues=512`, `D ∈ {512, 576}`, `H ∈ {32, 64}`, optional FP32 `learnable_sink`, 2-part BF16 `hi+lo` softmax weights, bank-conflict-free `row_of_column` permutation + SMEM padding, `cp.async` double-buffering). Delivers **2.0–2.6× speedup** over gather+BMM on prompts (`17.2 → 6.7 ms` for Hy4 32H/2048 rows; `6.0 → 3.3 ms` for Hy4 64H/512 rows). For `<64` tokens, `vllm_fitq/sparse_mla.py` (152 LOC) uses gather + Triton 2-part BF16 softmax + `torch.bmm`.
  - `kernels/fp8_index.cu` (240 LOC): Bit-exact software E4M3 quantization (`to_e4m3` with subnormal rounding + power-of-two scale), warp-level orthonormal 128-pt Hadamard, and pooled key ring buffer matching vLLM's exact `132B` `IndexPoolCache` page layout.
  - `vllm_fitq/hy4flash.py` (371 LOC) + `vllm_fitq/hy4dfly.py` (72 LOC):
    - **Shortcut eliminating `mqa_logits.py` edits:** Calls vLLM's existing `ampere.mqa_logits.candidate_mqa_logits` directly with `every = arange(pages)` and `block_size=1` for decode, and `ampere.topk.decode_topk` (rounded up to multiple of 4 then trimmed to 511)!
    - **Critical cache-corruption guard (`store_keys`):** Explicitly masks `live & (page != 0)` so unused padded slots never clobber vLLM's shared physical page 0 across overlaid KV cache groups.
    - **SM80 iHC fallback:** Sets `vllm_ops.ihc_boundary_supported = lambda *_: False`, falling back cleanly to vLLM's Triton iHC kernels.
    - **DFly 2.1 draft attention quirk:** Sets `self.windowed = True` on `DraftAttention` because draft token index lists have a gap between target's 2,048 rows and the draft block's own tokens (cannot truncate to `max_seq_len`).
- **Remaining gap for our 2× A100 80GB (`160 GB`) host:**
  1. **Engram tables (4 × 29.5 GiB BF16 = 118 GiB):** `circuitbreaker77` keeps all 4 tables in GPU VRAM across 4×80GB (320 GB). On 2×80GB, we must wire NVMe FastIO (`int8row`/`packedrow`) or UVA pinned host RAM (plus upstream PR `#70039` async Engram prefetch).
  2. **Parallelism & head count:** On PCIe-only 2× A100 (no NVLink), **`PP=2`** avoids TP all-reduces AND matches `sparse_attention.cu`'s `H=32`/`H=64` directly! If `TP=2` is desired instead, add an `H=16` template instantiation to `sparse_attention.cu` (trivial).
  3. **KV cache dtype:** `sparse_attention.cu` currently reads BF16 KV (`1,152 B/tok`); adding an `fp8_ds_mla` (`656 B/tok`) decoder using `ampere/codecs.py::e4m3x2_bf16` would nearly double KV capacity on 2×80GB.
  4. **vLLM version:** Requires vLLM PR [`#77374`](https://github.com/vllm-project/vllm/pull/77374) (merged 2026-12-24 on `main`, **not** in `v0.35.0` or `v0.36.0`).

#### B. FITQ 2.0 SM80 CUDA Kernel Optimizations & Gotchas (Directly Comparable to `csrc_v2/`)

| Technique / Finding (`circuitbreaker77/vllm-fitq-a100`) | Status in Our `csrc_v2/` | Impact & Actionability |
|---|---|---|
| **Magic float bias (`1.5 * 2^23` = `0x4B400000`) zero-I2F int32→fp32** | **Missing** (`fitq2_fast.cu:656,669` uses `float(iacc - mA)` → `I2F.F32.S32`) | **High (Bit-Exact Win).** Eliminates `8*G` `I2F` instructions (16 ops/clk/SM) per block-128 using FP32 add/sub (64 ops/clk/SM). Verified 100% bit-exact for all 15 `fq*` codes even with per-block integer centering (`max \|2*iacc - 229*sum\| = 3.72M < 2^22 = 4.19M`). |
| **Swapped MMA operands (16 outputs × 8 rows, `u8 × s8`)** | **Already implemented!** (`fitq2_fast.cu:73` uses weights as A `16×32`, activations as B `32×8`) | Already captured (`+10–14%` FITQ 2.0 large-batch win). |
| **Register-only `convert_regs` (`rot_in <= 128`, zero SMEM)** | **Already implemented!** (`fitq2_fast.cu:336` `b_rot <= 128`, `quant_kernel` skips SMEM when `dn_rot_in <= 128`) | Already captured. |
| **Factored single-subtraction center removal (`sum(s_b*acc_b) - c*sum(s_b*asum_b)`)** | **Partial** (`fitq2_ref_ops.cu` uses factored center; `fitq2_fast.cu` loads `osum` and subtracts per block-128) | **Medium.** Eliminates `p.osum` loads and `c*sum_b` multiplies/subs from the K-loop; verify numerical parity vs `FORMAT.md §4` (worst-case cancellation loses ~4–6 FP32 bits, leaving 18+ bits vs BF16's 7 bits). |
| **`by_block` scheduling + `TR=64/128` expert prefill tiles** | **Missing** (`fitq2_fast.cu` caps prefill at `TR=32` (`G=4`) with both `iacc[2][4][4]` & `facc[2][4][4]` live = 64 regs) | **Medium.** Decoding 128 K-elements once and stepping 8-row groups caps registers ≤128 (2 CTAs/SM) and unlocks `TR=64/128` (`+3–18%` MoE prefill at 2,048 rows). |
| **Fast dense / `plain8` linear kernels (`small.cu`, `large.cu` `128×256`, `plain8` `[n/16][k/64][16][64]`)** | **Missing** (`fitq2_ref_ops.cu::fitq2_linear_a8` is a single reference kernel) | **High if checkpoint quantizes dense/attention/`lm_head`.** `plain8` `[16][64]` warp-1KB layout cut 42 MB linear `37.5 → 31.8 µs`; `128×256` wide dense cut prefill `10–14%`. Conversely, **unpack small shared experts to BF16** (2–3× faster than FITQ). |
| **Quad word-interleaved weight layout `[n/16][k/64][word][4]`** | **Different** (`csrc_v2` reads native `input_major` `[K/16, N/16, W]` via `cp.async` SMEM ring) | **Low/Medium.** Our `input_major` + `cp.async` ring avoids load-time re-interleaving and already achieves coalesced 16B loads across `N/16`; worth A/B testing only for M=1–4 dense linears. |
| **`nvcc 13.2` struct-array member-initializer bug (`Sums acc[G][2]`)** | **Safe today** (`fitq2_fast.cu` uses explicit loops) | **Critical Guardrail.** Never rely on C++ default member initializers in nested structs/arrays on CUDA 13.2! |
| **`__launch_bounds__(256, 1)` regression & `9–16` row 3-CTA/SM sweet spot** | **Safe today** (`OCC=2/3` explicit) | **Medium.** Never pass minimum `1` when meaning "unconstrained" (use `0`); benchmark `OCC=3` specifically for `9–16` rows in FITQ 2.0 (`+7–22%`). |
| **Decode/prefill MoE BF16 intermediate rounding parity** | **Check** (`fitq2_fast.cu` writes FP32 `ar` before `quant_kernel` in both paths — already consistent!) | Good: avoids the `0.7% → 0.003%` prefill-vs-decode drift `circuitbreaker77` saw when mixing BF16/FP32 gate_up staging. |
| **Runtime LoRA / weight edits (`edits.py` + `low_rank.cu`)** | **Missing** | **Low/Nice-to-have.** Fuses `y + (x P) Q^T` on top of FITQ matrices without touching checkpoint shards. |

### 3.2 `ToyBox456/vllm-dsv41-fitq` (`6d66d0d183`, Apache-2.0, 2026-12-25)

Our own upstream base repo received a major update 7 days after the `78da0397a6` commit baked into our `-sw4` image:
- **Patch `#14` (Sleep Mode Level 2 + Cold-Boot Peak Trim + MXFP4 Leak Guard):**
  1. Adds deferrable `CuMemAllocator` tag `"fitq"` (`0 B` CPU backup on sleep, in-place `data_ptr()`-preserving reload on wake: Sleep `1.2s → ~1.7 GiB`, Wake `~23s`, `0 MiB` leak).
  2. Splits target vs. draft `weights` MemPools to reclaim `~7 GiB` of freed PWAL segments before FITQ pool allocation (**`-6 GiB` cold-boot peak**).
  3. **Bugfix in `mxfp4.py` (`Mxfp4MoEMethod._setup_kernel`):** Guards `if self.moe_kernel is None: self._build_moe_kernel(layer)` — without this, `reload_weights` pins temporary scale/workspace tensors and leaks **`+500 MiB/cycle`** outside `CuMemAllocator`.
- **`scripts/prepack_fitq_tp2.py` (`O_DIRECT` + 2×32 MiB pinned double-buffered async H2D):** Cuts cold TP=2 FITQ load from `~100s` to **`16–17s`** (`~7.3 GB/s` NVMe saturation). Directly applicable to our `serve/fitq2_loader.py` prepack cache (`VLLM_FITQ2_PREPACK_CACHE_DIR`).
- **`scripts/patch_fitq_csrc.py`:** Deterministic 2-way Split-K on `gate_up` writing FP32 partials side-by-side into existing scratch (zero `atomicAdd`, zero `memset`, `cg_diff=0.0`, eliminates 126/108 asymmetric SM bottleneck: `M=1 -39.9%`, `M=6 -24.8%`) + `uint4` vec8 combine (`39.6 → 5.4 µs`). *(Note: our `csrc_v2/fitq2_fast.cu` already has `uint4` vec8 combine and uneven block-128 split-K via arrival counter; side-by-side non-atomic `S=2` is worth testing if `kcnt` atomic arrival shows contention on our 128+124 SM A100 pair.)*

### 3.3 `CaseyMountains/dsv41-flash-fitq-pp4-recipe` (MIT, 2026-12-26)

- **Direct Sparse Candidate Scoring on `L24, L28, L32, L36`** ([`5543869870`](https://github.com/CaseyMountains/dsv41-flash-fitq-pp4-recipe/commit/5543869870), `patches/sm80_attn_core_pp.py` & `sm80_attn_pipeline_pp.py`): Replaces full-context dense indexer scoring on upper sparse layers with 256-tile parallel candidate scoring (`_index_candidate_scores_tile_kernel`) + single-CTA in-register 16K 4-byte radix top-512 + global remap (`_select_remap_cand_reg_kernel`, `num_warps=16`): **`5.45×` faster 196K decode upper-indexers** (`0.531 → 0.098 ms`) and **`15.04×` faster 196K prefill upper-indexers** (`10.683 → 0.710 ms`, 0 mismatches through 262K). *(Check whether our vLLM 0.35.0 `ampere/indexer.py` already uses `candidate_mqa_logits` at high context or still hits a slow path on prefill!)*
- **Hybrid BF16 dense trunk (`VLLM_FITQ_HYBRID_BF16=1`, `patches/fitq_quant_packed.py`):** Dequantizes the ~4.7B always-read dense/attention trunk once at load time to native cuBLASLt BF16 (~1.2 GiB/GPU net, zero quality loss).

### 3.4 `adrienbrault/deepseek-v4.1-flash-4x-cmp170hx` (Custom/NOASSERTION license — study ideas only, do NOT copy code; Wave 16, 2026-12-24)

Notable SM80 DeepSeek-V4.1 architectural optimization ideas demonstrated in Wave 1–16 receipts:
- **1-launch SM80 CUDA C++ `wo_a` BF16 grouped GEMM** (`VLLM_DSV41_WO_A_CUDA=1`) replacing Triton `wo_a`.
- **Retain compressed KV across sharing layers (`VLLM_DSV41_RETAIN_COMPRESSED_KV=1`):** Reduces compressed KV gathers from `38 → 4` per step (since layers 2–19 reuse L2/L8/L14 and layers 20–39 reuse L20).
- **CuTe `sparse_mla` `L2::128B` + `prefetch.global.L2` + software pipelining** (check if vLLM 0.35.0 `ampere/sparse_mla.py` benefits from L2 prefetch hints).
- **Cross-chunk Engram lookahead (`LOOKAHEAD=2`) + packed `u8[264]` Engram FP8 AllGather + L14 decode deferral.**
- **BAR1 P2P IPC AllGather V2 (`<=256 KiB`)** and **INT8 Block-16 `kTrueRing` all-reduce** (`cvt.pack.sat.s8`).

---

## 4. Upstream `vllm-project/vllm` (`v0.35.0` → `v0.36.0` → `main` HEAD) Audit

### 4.1 Release Topology & Critical Ampere Removal Warning

Verified directly against git tags and file contents on `vllm-project/vllm`:

| Target | Commit / Date | `deepseek_v41/.../ampere/` | HY4.1-Flash (`#77374`) | `#73388` (Null Blk 0) | `#74126` (Stream Pool) | `#74588` (NaN Draft) | `#77451` (DSv4.1 Sys) | `#70550` (Host Reg) |
|---|---|---|---|---|---|---|---|---|
| **Our image (`v0.35.0`)** | `e16080db` (2026-12-08) | **All 16 files intact** | No | No | No | No | No | No |
| **`v0.36.0` release** | `770a0d5e` (2026-12-25) | **All 16 files intact** | **No** | **No** | **No** | **No** | **Yes** | **Yes** |
| **`main` HEAD** | 2026-12-26 | **13 files (`all_reduce.py`, `mhc.py`, `mhc_projection.py` DELETED by `#75813`)** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** |
| **Open PR `#77746`** | Open (2026-12-26) | **DELETES ALL REMAINING 13 AMPERE FILES + `quantization.py` (`-8,780 LOC`)!** | — | — | — | — | — | — |

> **Critical Takeaway:** Upstream vLLM is actively stripping `deepseek_v41/nvidia/specialized_decode/ampere/` on `main` (toward `v0.37.0`). **`v0.36.0` is the last upstream release with intact Ampere DeepSeek-V4.1 kernels.** For DeepSeek-V4.1 FITQ 2.0, **stay on `v0.35.0` (`-sw4`) and backport the 4–5 small high-priority bugfixes directly**, or plan a deliberate `v0.36.0` base bump later — **never blindly track `main` without vendoring `specialized_decode/ampere/`.**

### 4.2 Ranked Matrix of Upstream Fixes: Already Have vs. Missing

#### HIGH Priority (Cherry-pick / patch onto `v0.35.0` soon)

| PR / Commit | Status | Target File(s) | Impact | Scope |
|---|---|---|---|---|
| **[`#73388`](https://github.com/vllm-project/vllm/pull/73388)** (`4ac22c71d9`, `main`) | **Missing** (not in `v0.36.0`) | `v1/attention/backends/mla/compressor_utils.py` (+5/-2) | **Silent KV corruption bugfix:** Guards `CompressedSlotMappingKernel` with `other=0` and `is_valid & (block_numbers != 0)` so dummy/padded rows never write into shared physical null block 0 (overlaid across all KV cache groups). | **DSv4.1 FITQ 2.0** (3-line backport) |
| **[`#74126`](https://github.com/vllm-project/vllm/pull/74126)** (`57b4b14e55`, `main`) | **Missing** (not in `v0.36.0`) | `utils/torch_utils.py`, `v1/attention/backends/mla/index_group.py` | **CUDA-graph serialization bugfix:** Creates sparse-MLA/aux streams outside PyTorch's fixed 32-stream round-robin pool (`cudaStreamCreateWithFlags`), preventing false stream-aliasing edges during CUDA graph capture. | **DSv4.1 & Hy4.1** |
| **[`#74588`](https://github.com/vllm-project/vllm/pull/74588)** (`main`) | **Missing** (not in `v0.36.0`) | `v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | **Spec-decode correctness bugfix:** Rejects `NaN` draft logits (or `(-inf)-(-inf)`) instead of IEEE `minNum` turning `NaN` into `0.0` (unconditional accept) or resampling `token_id = 0` under `temperature > 0`. | **DSv4.1 DSpark & Hy4.1 DFly** |
| **[`#77451`](https://github.com/vllm-project/vllm/pull/77451)** (`v0.36.0` & `main`) | **Missing** | `tokenizers/deepseek_v41_encoding.py` | **Chat-template correctness bugfix:** Emits `<｜Assistant｜>` header on system-only or `[system, assistant]` prompts (aligns Python encoder with Rust renderer `#75493`). | **DSv4.1** |
| **[`#70550`](https://github.com/vllm-project/vllm/pull/70550)** (`6886c6a909`, `v0.36.0`) | **Missing** | `models/deepseek_v41/common/engram.py`, `utils/host_memory.py` | **CUDA error hygiene bugfix:** Clears pending CUDA error after failed `cudaHostRegister`/`Unregister` so it cannot poison subsequent CUDA calls. | **DSv4.1 Engram** |

#### MEDIUM Priority (Evaluate for `v0.36.0` bump, Hy4.1 Phase 2, or targeted backport)

| PR / Commit | Status | Summary & Relevance | Scope |
|---|---|---|---|
| **[`#77374`](https://github.com/vllm-project/vllm/pull/77374)** (`a8a0566cc6`, `main`) | **Missing** (not in `v0.36.0`) | Adds **HY4.1-Flash + DFly 2.1** (`logit_correction`, 3-slot last-state feed, fused packed `weight_shape` skip; 13 files, +1001/-186). Mandatory prerequisite for Hy4.1-Flash. | **Hy4.1 SM80** |
| **[`#70039`](https://github.com/vllm-project/vllm/pull/70039)** (`4b924cae38`, `v0.36.0`) | **Missing** | Asynchronous CUDA side-stream prefetch for HY4-Flash CPU-offloaded Engram lookups (4 files, +114/-13). Directly helps Hy4.1 on 2×80GB! | **Hy4.1 SM80** |
| **[`#58625`](https://github.com/vllm-project/vllm/pull/58625)** (`v0.36.0`) | **Missing** | `--release-weight-page-cache`: calls `posix_fadvise(DONTNEED)` after weight load so loading 150 GB of model shards doesn't evict hot Disk-Engram pages from Linux page cache. | **DSv4.1 & Hy4.1** |
| **[`#66792`](https://github.com/vllm-project/vllm/pull/66792)** (`v0.36.0`) | **Missing** | `~3×` faster exact Triton top-k/top-p sampler. | **General decode** |
| **[`#71152`](https://github.com/vllm-project/vllm/pull/71152)** (`198327ec5a`, `v0.36.0`) | **Missing** | Warm up each MRV2 CUDA graph regime once (faster cold boot; complements our `patch_jit_warmup.py`). | **Startup latency** |
| **[`#63030`](https://github.com/vllm-project/vllm/pull/63030)** (`fa2e5caf21`, `main`) | **Missing** | CUDA-graph `WHILE`-node draft early exit for autoregressive drafters (`draft_early_exit`, zero host sync). Evaluate for DSpark. | **Spec-decode** |
| **[`#71712`](https://github.com/vllm-project/vllm/pull/71712)** (`v0.36.0`) | **Missing** | Prevents `--load-format fastsafetensors` from staging CPU-offloaded Engram shards in GPU HBM. *(Our FITQ 2.0 loader uses `safetensors_weights_iterator` zero-mmap, so unaffected unless `fastsafetensors` is enabled.)* | **Engram loading** |
| **[`#73765`](https://github.com/vllm-project/vllm/pull/73765)** (`v0.36.0`) | **Missing** | Sleep Mode isolates post-load runtime state from `weights` pool (complements `ToyBox456` Patch `#14`). | **Sleep Mode** |
| **[`#73672`](https://github.com/vllm-project/vllm/pull/73672) / [`#73986`](https://github.com/vllm-project/vllm/pull/73986)** (`v0.36.0`) | **Missing** | NCCL 2.32.3 multi-segment VMM IPC fix & CUDA 13 `nvidia-cublas` 13.8.2.12 override. | **SM80 stability** |
| **[`#74134`](https://github.com/vllm-project/vllm/pull/74134)** (`main`) | **Missing** | Optimizes `reshape_and_cache_flash` launch config, HND mapping, and FP8 conversion. | **KV cache perf** |
| **[`#77926`](https://github.com/vllm-project/vllm/pull/77926) / [`#77937`](https://github.com/vllm-project/vllm/pull/77937)** (open) | **Missing** | HYV4 tool-call parser fixes (`Ignore </tool_call>` / structural markers inside open `<arg_value>`). | **Hy4.1 tool calls** |
| **[`#77956`](https://github.com/vllm-project/vllm/pull/77956)** (open) | **Missing** | Fixes multimodal encoder crashes when weights are offloaded without UVA. | **Vision offload** |

#### LOW Priority / Already Covered or Non-SM80

- **Already covered by our `-sw4` overlays:** DSV4.1 tool-arg grounding & slot args (`patch_dsv41_toolcalls.py`), native threaded Disk-Engram (`patch_engram_fastio.py`), shared global top-k (`patch_shared_topk.py`), grouped FP8 `wo_a` (`patch_wo_a_fp8.py`), CPU vision offload + prefetch (`patch_vision_offload.py`, `patch_mm_preprocess_pool.py`), one-shot Lamport TP=2 all-reduce (`patch_ampere_one_shot_tp2.py`).
- **Not applicable to 2× A100 SM80 TP=2:** `#78001` (EP-only), `#76311` / `#77145` / `#77788` (PCP-only), `#71811` / `#72393` / `#74658` / `#78105` (Hopper SM90-only), `#77180` / `#77582` / `#77543` / `#77544` / `#77523` (ROCm gfx942-only), `#69240` (DSpark MXFP4→FP8 requant), `#72020` (dense `TritonMLA`), `#76893` (width-1 Hadacore).

---

## 5. Concrete Action Recommendations

### Track A — Immediate Actions for DeepSeek-V4.1 FITQ 2.0 (Phase 1, Low Risk, High ROI)

1. **Stay on `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` for Phase 1 launch**, and add a tiny 3-fix safety patch to [patch_fitq2_vllm.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/patch_fitq2_vllm.py) (or a follow-up `-sw5` overlay) backporting:
   - **`#73388`** (3 lines in `compressor_utils.py` — null block 0 guard),
   - **`#74588`** (`rejection_sampler_utils.py` — `NaN` draft logit guard for `temp > 0` DSpark),
   - **`#77451`** (`deepseek_v41_encoding.py` — leading `system` turn header),
   - plus **`#74126`** (`index_group.py` non-pool CUDA streams) if profiler traces show cross-layer graph wait dependencies.
2. **Optimize `csrc_v2/` using Apache-2.0 lessons from `circuitbreaker77/vllm-fitq-a100` & `ToyBox456`:**
   - **Priority 1 (bit-exact, ~30 LOC):** Apply the **magic float bias `0x4B400000` (`1.5 * 2^23`)** to `iacc` in [fitq2_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu#L651-L676) to eliminate `8*G` `I2F.F32.S32` instructions per block-128.
   - **Priority 2 (if dense/`plain8` matrices are FITQ-quantized in our checkpoint):** Add a fast SM80 `plain8` / `packed` dense linear path (replacing reference `fitq2_linear_a8` in `fitq2_ref_ops.cu`), using `plain8` `[n/16][k/64][16][64]` warp-1KB loads for `lm_head`/large projections while **unpacking small shared experts (and `wo_a`) to BF16** (matching both `circuitbreaker77` and `CaseyMountains` findings).
   - **Priority 3 (prefill & load-time):** Evaluate `by_block` scheduling with `TR=64/128` for prefill MoE (`+3–18%`), upgrade `VLLM_FITQ2_PREPACK_CACHE_DIR` to `O_DIRECT` + 2×32 MiB pinned double-buffered async H2D (`ToyBox456` pattern, `~6×` faster cold boot), and drop weight page cache after load (`posix_fadvise(DONTNEED)`, `#58625` pattern) to protect hot NVMe Engram pages.
   - **Priority 4 (optional Sleep Mode L2):** Port `ToyBox456` Patch `#14` (`"fitq"` `CuMemAllocator` tag + target/draft MemPool split `-6 GiB` boot peak + `mxfp4.py` `self.moe_kernel is None` leak guard) if Sleep Mode or cold-boot VRAM headroom becomes tight.
3. **When running `Morrowmake/fitq` conversion / Fisher personalization on `ubuntuserver.local`:**
   - Keep `/home/alex/work/fitq` on `v2.0.1` (`ee2a20d`) and cherry-pick open PRs **`#72`** (`_RowGatherFn` deterministic DeepSeek-V4.1 sparse-attention backward speedup) and **`#71`** (32K `wq_b` FP64 VRAM reclaim before host punt) to avoid OOM and speed up `fisher_sens`.
   - Run upcoming **`Issue #87`** (`vectors_v2` refusal + golden suite) against `serve/fitq2_loader.py` and `_fitq2_C.so` once published.
4. **High-context indexer audit (200K–300K):** Check whether our `v0.35.0` `ampere/indexer.py` already runs candidate-only scoring on `L24/L28/L32/L36` during prefill, or if porting `CaseyMountains`' MIT-licensed direct candidate scoring kernel (`5.45×` decode / `15.04×` prefill at 196K) yields a large long-context prefill win.

### Track B — Revised Strategy for Hy4.1-Flash SM80 (Phase 2 — Now ~3–5 Days Instead of 2–3 Weeks!)

Thanks to **`circuitbreaker77/vllm-fitq-a100` (Apache-2.0)**, we do **not** need to write a 1,100-LOC CuTe DSL 576K/512V sparse-MLA kernel from scratch:

1. **Reuse Apache-2.0 `sparse_attention.cu` (252 LOC) + `fp8_index.cu` (240 LOC) + `hy4flash.py` / `hy4dfly.py` / `sparse_mla.py`**, attributing `circuitbreaker77/vllm-fitq-a100` in `NOTICE`.
2. **Choose base vLLM carefully:**
   - **Option 1 (Recommended for dual DeepSeek-V4.1 + Hy4.1 image):** Upgrade base from `v0.35.0` → **`v0.36.0`** (last release keeping all 16 `deepseek_v41/.../ampere/` files intact, plus `#70039` HY4 async Engram prefetch, `#58625`, `#66792`, `#71152`, `#77451`, `#70550`) and backport **`#77374`** (Hy4.1-Flash + DFly 2.1, 13 files) + `#73388`/`#74126`/`#74588`.
   - **Option 2 (Dedicated Hy4.1 image):** Build on a pinned vLLM nightly `>= 2026-12-24` (pre-`#77746`, so `ampere/mqa_logits.py` & `ampere/topk.py` still exist!) with `circuitbreaker77`'s plugin directly.
3. **Solve the 2× 80GB (`160 GB`) memory envelope for Hy4.1-Flash:**
   - Wire our FITQ 2.0 `Fitq2TableReader` (`int8row`/`packedrow`) + `#70039` async prefetch (or UVA pinned host RAM if host RAM ≥ 160 GB free) to offload Hy4.1's **4 × 29.5 GiB = 118 GiB** Engram tables off GPU VRAM.
   - **Evaluate `PP=2` first on our PCIe-only 2× A100s:** eliminates TP all-reduce over PCIe AND uses `sparse_attention.cu`'s `H=32`/`H=64` unmodified (only verify DFly 2.1 target cache layers 25/29/33/37/41 all land on stage 1 via `VLLM_PP_LAYER_PARTITION=21,21`). If `TP=2` is needed, add `H=16` to `sparse_attention.cu`.
   - Optionally add `fp8_ds_mla` (`656 B/tok`) decoding into `sparse_attention.cu` if BF16 KV (`1,152 B/tok`) proves too tight for target context length.
