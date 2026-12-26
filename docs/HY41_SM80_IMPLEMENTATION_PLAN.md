# Hy4.1-Flash + DFly 2.1 on 2× A100 80GB (`sm_80`) — Phase 2 Implementation Plan

**Date:** 2026-12-26  
**Target host:** `ubuntuserver.local` — 2× NVIDIA A100 80GB PCIe (`sm_80`, 160 GiB total VRAM, PCIe P2P, no NVLink, no hardware FP8; 152.8 GiB host RAM, ~78 GiB available)  
**Target checkpoint:** `wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw` (manifest audited at `/data/fitq2_real_test/manifests/hy41_4p0/fitq_manifest.json`)  
**Estimated effort:** **~3–5 engineering days** (revised down from 2–3 weeks by building on Apache-2.0 [circuitbreaker77/vllm-fitq-a100](https://github.com/circuitbreaker77/vllm-fitq-a100) + our worktree's `_fitq2_C.so`, `fitq2_loader.py`, and [hy41_engram_offload.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/hy41_sm80/hy41_engram_offload.py))

---

## 1. Exact Checkpoint Anatomy (`wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw`)

Verified directly from `/data/fitq2_real_test/manifests/hy41_4p0/{config.json,fitq_manifest.json}`:

- **Architecture:** `HYV4FlashForConditionalGeneration` (`model_type = hy_v4_flash`, 42 decoder layers, `hidden_size = 3072`, `hc_mult = 4` iHC, `vocab_size = 120,832`, `max_position_embeddings = 1,048,576`).
- **Attention:**
  - **12 sparse DSA layers** (`[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]`): `32` query heads, `q_lora_rank = 1024`, `kv_lora_rank = 512`, `qk_nope = 192`, `qk_rope = 64` (absorbed kernel geometry `K = 576, V = 512`), `learnable_sink = True`, gated `IndexPoolCache` (ratio 4, `16` scoring heads, `index_head_dim = 128`, `group_topk = 512`, `candidate_topk = 2048`).
  - **30 SWA-512 layers** (`swa_pattern = 1`): `64` query heads, `sliding_window = 512` (`window_size = [511, 0]`), same absorbed `K = 576, V = 512 + learnable_sink` MLA geometry.
- **MoE:** Layer 0 dense (`intermediate_size = 13,824`), layers 1–41 **Latent MoE** (`512` routed experts, `top-16`, `routed_expert_hidden_size = 1536`, `moe_intermediate_size = 1536`, `1` shared expert, `swiglu_limit = 10.0`).
  - All 41,984 expert tensors use uniform `(rot_in=128, rot_out=128)` and heterogeneous codes `fq1p75..fq5p5` (`fq4p5` / `fq5` dominant).
- **Built-in Drafter (DFly 2.1):** 5 dense unquantized (`exact` BF16) draft layers (`dfly_intermediate_size = 9216`, `dfly_block_size = 8`, `dfly_enable_logit_correction = True`, `dfly_use_mtp_fuse012 = True`, `1.587 GiB` total), aliasing target KV caches & top-k snapshots of layers **`[25, 29, 33, 37, 41]`**.
- **Engram Tables (118.018 GiB total — MUST be offloaded off GPU on 2× 80GB!):**
  - 4 dedicated `exact` BF16 shards (`role = "table"`, `group = "tables"`, `data_offset = 512`, `192 B/row`, 16 hash columns/token = `3 KiB/token/layer`):
    - `model.layers.1.engram_layer.multi_head_embedding.embedding.weight` (`[164,994,380, 96]` BF16, `29.503 GiB`, shard 23 = `model-00024-of-00027.safetensors`)
    - `model.layers.11.engram_layer.multi_head_embedding.embedding.weight` (`[164,999,008, 96]` BF16, `29.504 GiB`, shard 24 = `model-00025-of-00027.safetensors`)
    - `model.layers.21.engram_layer.multi_head_embedding.embedding.weight` (`[165,004,086, 96]` BF16, `29.505 GiB`, shard 25 = `model-00026-of-00027.safetensors`)
    - `model.layers.31.engram_layer.multi_head_embedding.embedding.weight` (`[165,008,942, 96]` BF16, `29.506 GiB`, shard 26 = `model-00027-of-00027.safetensors`)
  - Note: `config.json` lists 1-indexed `engram_layer_ids: [2, 12, 22, 32]`, corresponding to 0-indexed layers `{1, 11, 21, 31}`.
- **Total checkpoint footprint:** `195.46 GiB` (27 shards, 65,201 tensors) = **`118.018 GiB`** Engram tables + **`77.44 GiB`** non-Engram weights (`68.52 GiB` experts, `4.48 GiB` attn, `1.59 GiB` DFly 2.1, `0.87 GiB` shared experts, `0.87 GiB` vision, `0.35 GiB` `int8row` embed, `0.35 GiB` `plain8` `lm_head`, `0.41 GiB` misc/norms/routers/indexer/dense L0).
- **Load-time BF16 unpack deltas:** `kv_b_proj` (`481.8 → 1,008.0 MiB`, **`+526.2 MiB`**) and `.engram_layer.` projections (`90.2 → 180.0 MiB`, **`+89.8 MiB`**) must unpack to BF16 for vLLM's absorbed MLA and stacked Engram ops → **`78.02 GiB`** total non-Engram weights in GPU VRAM (with vision + DFly 2.1).

---

## 2. Exact `PP=2` vs. `TP=2` VRAM & Host RAM Budget (2× A100 80GB)

Because layers 0–15 average `1.1–1.5 GiB/layer` while layers 16–41 average `2.0–2.3 GiB/layer`, **`PP=2` with `21,21` is badly skewed by 16.1 GiB**. Shifting the split to **`VLLM_PP_LAYER_PARTITION=25,17`** achieves near-perfect balance **AND puts all 5 DFly 2.1 target cache layers (`25, 29, 33, 37, 41`) cleanly on Stage 1!**

### 2.1 Per-GPU VRAM Breakdown (`80.0 GiB` HBM, `gpu_memory_utilization = 0.92` → `73.6 GiB` usable)

| Configuration | GPU 0 Weights | GPU 1 Weights | Graphs + Activations + Workspaces (est.) | Free VRAM for KV Cache (bottleneck GPU) | Est. BF16 KV Capacity (Hybrid SWA-aware / Uniform-block lower bound) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`PP=2 (25,17)` + Vision + DFly 2.1 (RECOMMENDED)** | **`39.57 GiB`** (`40,521 MiB`) | **`38.45 GiB`** (`39,376 MiB`) | `~4.5–5.5 GiB` | **`~28.5 GiB`** (GPU 0) / **`~29.6 GiB`** (GPU 1) | **`~2.5M–3.3M tok`** *(uniform bound: `~1.05M tok`)* | **Zero PCIe TP all-reduce; zero changes to `sparse_attention.cu` (`H=32/64`); all 5 DFly layers (`25..41`) on GPU 1.** |
| `PP=2 (25,17)` Text-only + DFly 2.1 | `38.70 GiB` (`39,631 MiB`) | `38.45 GiB` (`39,376 MiB`) | `~4.0–5.0 GiB` | **`~29.9 GiB`** | **`~2.7M–3.5M tok`** | Vision (`0.87 GiB`) omitted. |
| `PP=2 (24,18)` + Vision + DFly 2.1 | `37.33 GiB` (`38,229 MiB`) | `40.69 GiB` (`41,668 MiB`) | `~4.5–5.5 GiB` | `~27.4 GiB` (GPU 1) | `~2.4M–3.2M tok` | Slightly heavier GPU 1. |
| `PP=2 (21,21)` + Vision + DFly 2.1 | `30.96 GiB` (`31,700 MiB`) | `47.07 GiB` (`48,197 MiB`) | `~4.5–5.5 GiB` | `~21.0 GiB` (GPU 1) | `~1.8M–2.5M tok` | **Avoid:** 16.1 GiB skew. |
| **`TP=2` + Vision + DFly 2.1** | **`40.25 GiB`** (`41,212 MiB`) | **`40.25 GiB`** (`41,212 MiB`) | `~5.0–6.0 GiB` | **`~27.4 GiB` / GPU** | **`~1.8M–2.0M tok`** *(all 12 DSA layers on both GPUs)* | Needs `H=16` in `sparse_attention.cu`, `LatentUpProjection` `reduce_commutative=False`, + 84 PCIe all-reduces/tok; unlocks `enable_adaptive_verification` + 2× c=1 MoE BW. |

*KV Cache Math Verification:*
- Absorbed MLA BF16 KV cache: `576 × 2 = 1,152 B/tok/layer`.
- Compressed `IndexPoolCache` (ratio 4, 132 B/group): `132 / 4 = 33 B/tok/DSA-layer`.
- Under `PP=2 (25,17)`: GPU 0 hosts **7 DSA layers** (`0,1,5,9,13,17,21`) + **18 SWA-512 layers** → **`7 × 1,185 = 8,295 B/tok` (`8.10 KiB/tok`)** global growth + `18 × 512 × 1,152 = 10.1 MiB` per active request for SWA-512! GPU 1 hosts **5 DSA layers** (`25,29,33,37,41`) + **12 SWA-512 layers** → `5,925 B/tok` (`5.79 KiB/tok`) global growth (DFly 2.1 aliases GPU 1's 5 DSA caches at `+0 B` KV overhead).
- Even the full `1,048,576`-token max context uses only `8.10 GiB` on GPU 0 in BF16 KV — **no `fp8_ds_mla` KV kernel is needed for Phase 2 MVP!**

### 2.2 Host RAM Budget (`152.8 GiB` total, `~78 GiB` currently available)

| Component | Host RAM Usage | Notes |
|---|---:|---|
| 4× Hy4.1 Engram tables on NVMe (zero-mmap `os.pread`) | **`0 GiB`** | Never mmap'd or pinned in full (saves `118.02 GiB`!). |
| `Hy41EngramOffloadManager` bounded LRU slab (`total_cache_mib=6144`) | **`6.0 GiB`** total (`4.5 GiB` on Stage 0 / `1.5 GiB` on Stage 1 under `PP=2 (25,17)`) | Holds **`~19.2 million` hot BF16 rows** (after 128B/entry overhead accounting); strictly bounded by contiguous NumPy slab. Configurable 4–8 GiB. |
| Pinned H2D staging buffers (`max_tokens=2048, 16 heads, 96 BF16`) | **`24 MiB`** total (`6 MiB`/table) | Zero-copy `torch.bfloat16` pinned view. |
| vLLM worker processes + Python + tokenizers + OS headroom | `~8–12 GiB` | Leaves **`>55 GiB`** free RAM for Linux NVMe page cache / L2 CPU KV offload! |

### 2.3 Verdict: Ship **`PP=2 (25,17)` First**, Defer `TP=2` Until Benchmarked
- `PP=2 (25,17)` gives **more free KV VRAM** (`28.5 GiB` vs `27.4 GiB`), **zero PCIe all-reduce tax**, **zero `sparse_attention.cu` head-count changes**, **zero `LatentUpProjection` commutative-reduce surgery**, and puts all 5 DFly layers on GPU 1.
- Only add `TP=2` later if single-user decode latency (`c=1`) is noticeably GPU-bandwidth-bound and outweighs 84 PCIe P2P all-reduces per token.

---

## 3. Exact Upstream `#77374` Backport Checklist (`v0.35.0` vs. `v0.36.0`)

As verified in [UPSTREAM_VLLM_SM80_AUDIT.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/UPSTREAM_VLLM_SM80_AUDIT.md):
- **`v0.35.0` AND `v0.36.0` BOTH lack Hy4.1-Flash** ([PR `#77374`](https://github.com/vllm-project/vllm/pull/77374), commit `a8a0566cc6`, merged 2026-12-24 on `main` only).
- **`v0.36.0` (2026-12-25) is the LAST upstream release retaining all 16 `deepseek_v41/.../ampere/` files** (post-`0.36.0` `main` merged `#75813` deleting Ampere `all_reduce`/`mhc`, and open PR `#77746` proposes deleting ALL 13 remaining Ampere files including `mqa_logits.py` and `topk.py` which Hy4.1 SM80 uses!).

### Recommended Base Strategy
- **Preferred:** Build the Phase 2 Hy4.1 image on **`vllm/vllm-openai:v0.36.0`** (already includes `#70039` HY4 async Engram prefetch, `#58625` `--release-weight-page-cache`, `#66792` 3× faster Triton sampler, `#71152` MRV2 graph warmup, `#77451`, `#70550`, AND all 16 Ampere files intact!) and apply **only the 10 production files of `#77374`** plus the 3 small bugfixes `#73388`/`#74126`/`#74588`.
- **Fallback (stay on `v0.35.0` `-sw4`):** Same 10 production files of `#77374` + `#70039` (4 files, `+114/-13` for async Engram prefetch) + `#73388`/`#74126`/`#74588`. Slightly more merge friction on `v1/worker/gpu/spec_decode/dfly/` since `v0.35.0 → v0.36.0` refactored DFly adaptive verification (`#71287`).

### Exact File-by-File Checklist for PR `#77374` (`a8a0566cc6`)

| File | Diff | Required for FITQ 2.0 Hy4.1 + DFly 2.1? |
|---|---:|---|
| `vllm/models/hy_v4/nvidia/dfly.py` | `+271/-27` | **YES** — DFly 2.1 `fuse012` 3-slot last-state feed + `logit_correction` head. |
| `vllm/models/hy_v4/dfly_config.py` | `+148/-10` | **YES** — Parses `dfly_enable_logit_correction`, `dfly_use_mtp_fuse012`, `dfly_logit_correction_*`. |
| `vllm/models/hy_v4/common/dfly_speculator.py` | `+132/-26` | **YES** — Speculator driver for DFly 2.1 logit correction & anchor sampling. |
| `vllm/models/hy_v4_flash/common/model.py` | `+15/-2` | **YES** — Routes `logit_correction.` / `lm_head.` draft weights cleanly. |
| `vllm/models/hy_v4_flash/dfly_config.py` | `+4/-2` | **YES** — Passes `model_path` into `derive_draft_hf_config`. |
| `vllm/v1/worker/gpu/spec_decode/dfly/config.py` | `+16/-6` | **YES** — DFly worker spec-decode config fields. |
| `vllm/v1/worker/gpu/spec_decode/speculator.py` | `+12/-2` | **YES** — Speculator hookup. |
| `vllm/models/hy_v4/amd/dfly.py` | `+144/-96` | Skip (ROCm-only). |
| `vllm/model_executor/layers/quantization/compressed_tensors/*.py` (2 files) | `+8/-14` | Skip (compressed-tensors W4A8 only; not used by FITQ 2.0). |
| `tests/models/hy_v4/test_dfly_config.py`, `tests/models/hy_v4_flash/test_sm120_sink.py`, `tests/v1/spec_decode/test_dfly_quantization.py` | `+251/-1` | Cherry-pick as CPU verification tests. |

---

## 4. Apache-2.0 Vendoring & Attribution Checklist (`circuitbreaker77/vllm-fitq-a100`)

[circuitbreaker77/vllm-fitq-a100](https://github.com/circuitbreaker77/vllm-fitq-a100) is licensed under **Apache-2.0** (`Copyright 2026 circuitbreaker77`, verified `LICENSE` + `NOTICE`).

### Files to Vendor / Adapt into `hy41_sm80/`

| Upstream File (`circuitbreaker77/vllm-fitq-a100`) | LOC | Adaptation Needed for Our Stack |
|---|---:|---|
| `kernels/sparse_attention.cu` | 252 | Vendor verbatim (keep SPDX header & copyright) into `hy41_sm80/csrc/sparse_attention.cu`, compile into `_hy41_sm80_C.so` (or alongside `_fitq2_C.so`) with `-arch=sm_80` (no `--use_fast_math`). **For `PP=2`: zero kernel edits!** **For `TP=2` (optional later):** add `H=16` specialization (`attention_shape` admits `heads == 16`, 4 warps = 128 threads, `AttentionBlock<16, 576, 2, 32>`). |
| `kernels/fp8_index.cu` | 240 | Vendor verbatim (`fp8_rotated`, `fp8_queries`, `fp8_keys`, `fp8_pooled_keys`) into `hy41_sm80/csrc/fp8_index.cu`. Provides bit-exact SM80 software E4M3 + 128-pt Hadamard for `FlashCompressedIndexer` without Triton `tl.float8e4nv` PTX issues. |
| `vllm_fitq/sparse_mla.py` | 152 | Adapt `AmpereMLASparseBackend`, `AmpereMLASparseImpl`, `attend_rows`, `no_dense_workspace` to call `_hy41_sm80_C.sparse_attention`. |
| `vllm_fitq/hy4flash.py` | 371 | Adapt `SinkAttentionBackend` / `SinkAttention`, `AmpereIndexPool` (using `ampere.mqa_logits.candidate_mqa_logits` + `ampere.topk.decode_topk` + `store_keys` null-page-0 guard), `vllm_ops.ihc_boundary_supported = lambda *_: False`, **AND replace GPU-resident `FlashEmbedding._load_shard` with our `Hy41EngramOffloadManager`!** |
| `vllm_fitq/hy4dfly.py` | 72 | Adapt `DraftAttentionBackend` (`windowed=True`), `FitqHy4DFlyConfig`, `FitqHy4DFlySpeculator` for DFly 2.1 over FITQ 2.0 `Fitq2Config`. |
| `NOTICE` | — | Add explicit Apache-2.0 attribution block: `Portions adapted from circuitbreaker77/vllm-fitq-a100 (https://github.com/circuitbreaker77/vllm-fitq-a100, Apache-2.0, Copyright 2026 circuitbreaker77)`. |

---

## 5. Day-by-Day Execution Roadmap (~3–5 Days to Live Serving)

| Day | Deliverable | Verification Gate |
|---|---|---|
| **Day 0 (Done Today)** | Host-streaming Engram offload bridge ([hy41_engram_offload.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/hy41_sm80/hy41_engram_offload.py)) + CPU tests ([test_hy41_engram_offload.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/hy41_sm80/test_hy41_engram_offload.py)). | `pytest -v hy41_sm80/test_hy41_engram_offload.py` passes (bit-exact BF16 gather, LRU bounds, async overlap, real manifest discovery). |
| **Day 1** | Build `vllm-hy41-fitq2:0.36.0-sm80` base image (`v0.36.0` + 7 production files of `#77374` + `#73388`/`#74126`/`#74588`). Compile `_hy41_sm80_C.so` (`sparse_attention.cu` + `fp8_index.cu`) alongside `_fitq2_C.so`. | CPU unit tests for DFly 2.1 config + GPU micro-tests comparing `sparse_attention` and `fp8_rotated` against FP64 PyTorch reference. |
| **Day 2** | Wire `hy41_sm80/hy41_vllm_plugin.py` (`SinkAttentionBackend`, `AmpereIndexPool`, `FitqHy4DFlySpeculator`, `Fitq2TP2MoEMethod` at `d_latent=1536` / `TP=1` for `PP=2`, `kv_b_proj` & `engram_layer` BF16 unpack, `int8row` `embed_tokens` + `plain8` `lm_head`, and `Hy41EngramOffloadManager` replacing `FlashEmbedding` with `#70039`-style per-step async prefetch). | Model boots cleanly on 2× A100 80GB (`VLLM_PP_LAYER_PARTITION=25,17`, `total_cache_mib=6144`, eager mode first, no drafter). Verify coherent output + zero OOM. |
| **Day 3** | Enable CUDA graphs + DFly 2.1 (`--speculative-config '{"method": "dfly", "num_speculative_tokens": 4}'`) + tool/reasoning parsers (`--reasoning-parser hy_v4 --tool-call-parser hy_v4`). Wire `cudaLaunchHostFunc` (or eager graph break via `@eager_break_during_capture` matching vLLM's own `FlashEngram._wait_for_lookup`) for Engram prefetch handoff. | Decode/prefill agreement test (`< 0.04` logprob delta), GSM8K / coding / tool-call / vision smoke checks, DFly acceptance rate check. |
| **Day 4–5 (Hardening & Optional `TP=2`)** | Long-context soak (64K → 262K → 512K) measuring Engram LRU hit rate & NVMe overlap latency; tune `total_cache_mib` (4–8 GiB) and `prefetch_workers` (2–4). Optionally benchmark `TP=2` (`H=16` in `sparse_attention.cu` + `LatentUpProjection` `reduce_commutative=False`) if `PP=2` `c=1` decode throughput needs a boost. | 25-minute soak passes with `0` CUDA errors, bounded host RAM, and verified tok/s & acceptance receipts. |
