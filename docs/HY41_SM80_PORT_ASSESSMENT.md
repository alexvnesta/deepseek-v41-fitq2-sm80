# Hy4.1-Flash SM80 Port Feasibility & ROI Assessment

**Target host:** `ubuntuserver.local` — 2× NVIDIA A100 80GB PCIe (`sm_80`, 128 + 124 SMs, PCIe P2P, no NVLink, no hardware FP8 tensor cores).  
**Inspected runtime image:** `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` (live container `deepseek-hosted`, vLLM 0.35.0, Python 3.14, CUDA 13.2, CuTe DSL + Triton).  
**Date:** 2026-12-26.

---

## 1. Executive Verdict

**Deploy DeepSeek-V4.1-Flash FITQ 2.0 first. Treat Hy4.1-Flash SM80 as a Phase 2 engineering project (~2–3 weeks) only after DeepSeek-V4.1 FITQ 2.0 is live.**

- **DeepSeek-V4.1-Flash FITQ 2.0 (ROI: High, Effort: ~1–2 days to live validation):** Every non-MoE subsystem on SM80 is already built, tuned, and verified through 300K context and 25-minute soaks inside `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` (`ampere/` CuTe DSL sparse-MLA, indexer MQA logits, exact radix `DecodeTopK`, NVFP4 compressed KV, Lamport PCIe P2P all-reduce, disk-offloaded Engram FastIO, CPU vision offload, DSpark `k=5`, 3-tier KV cache). Upgrading to FITQ 2.0 swaps only the MoE/linear weight loader and CUDA kernel (`_fitq2_C.so` + `fitq2_loader.py` + `dsv41_fitq2_moe.py`), immediately unlocking standard HF sharded safetensors, pure 384-expert heterogeneous `fq0p5..fq6` layers (eliminating 2-bucket MXFP4+FITQ launch overhead), and block-128 dynamic `A8` with FP32 `s_row`.
- **Hy4.1-Flash FITQ 2.0 on SM80 (Feasible, Effort: ~10–16 engineering days / ~2–3 weeks):** Surprising finding from inspecting `deepseek-hosted`: **vLLM 0.35.0 already ships the complete `vllm/models/hy_v4/` and `vllm/models/hy_v4_flash/` model trees**, and several major subsystems (iHC, MRoPE, sandwich norms, elementwise gated MLA, and even an SM80 E4M3 MQA logits kernel in DeepSeek's `ampere/mqa_logits.py`) already run or nearly run on SM80. **However, Hy4.1-Flash is hard-gated to Hopper/Blackwell (`capability.major in (9, 10)`) because vLLM 0.35.0 has zero SM80 sparse-MLA attention kernel for Hy4.1-Flash's absorbed `K=576 / V=512 + learnable_sink` geometry, and `FlashCompressedIndexer` calls Hopper/Blackwell-only DeepGEMM `fp8_fp4_paged_mqa_logits`.**

---

## 2. Architecture Comparison: DeepSeek-V4.1 SM80 vs. Hy4.1-Flash

All file paths below were verified read-only inside `/usr/local/lib/python3.14/dist-packages/vllm/` in `deepseek-hosted`.

| Dimension | DeepSeek-V4.1-Flash (SM80 **Live Today**) | Hy4.1-Flash (`hy_v4_flash/`, SM90/SM100 **Only Today**) | SM80 Reuse / Gap |
|---|---|---|---|
| **Layer mix** | 40 layers (`compress_ratios` 0 / 1 / 2), uniform head geometry | **42 layers:** 12 compressed-indexer DSA layers (**32H**, 16H/GPU @ TP=2) + 30 SWA-512 layers (**64H**, 32H/GPU @ TP=2) | Both DSA & SWA-512 layers share `HYV4FlashMLASparseBackend` (SWA uses `FlashWindowIndexer` to emit causal window indices into sparse MLA). |
| **MLA head geometry** | `DIM = 512` (`448 NoPE + 64 RoPE`), **`K == V == 512`**, inverse RoPE fused in attention (`ampere/sparse_mla.py`), then grouped `wo_a` / `wo_b` | Absorbed V3-style MLA: `q_lora_rank=1024`, `kv_lora_rank=512`, `qk_nope=192`, `qk_rope=64`, `v_dim=256`. Kernel runs **`K=576 (512+64)`, `V=512`** after `W_UK` absorption, then `W_UV` -> `256` | **#1 Hard Gap.** `ampere/sparse_mla.py` (1,126 LOC CuTe DSL) hardcodes `DIM=512` (`K=V=512`). Cannot be reused unmodified. |
| **KV cache layout** | SWA `528B` MXFP8 + compressed `288B` NVFP4 (or `584B` V4 records) | `BF16` (`[blocks, page, 576]` = `1,152 B/tok`) or `fp8_ds_mla` (`[blocks, page, 656]` = `512B` E4M3 + `16B` scales + `128B` BF16 RoPE) | New SM80 sparse-MLA kernel needs BF16-576 + `fp8_ds_mla`-656 decoders (no `nvfp4_ds_mla`, which is SM100-only). |
| **Attention sink** | Per-head `sink` already folded in `ampere/sparse_mla.py` | Mandatory `learnable_sink` (`out *= exp(lse)/(exp(lse)+exp(sink))`) via `HYV4FlashMLASparseImpl` | Easy to copy `_finish_pair` / `SparseMlaMerge` sink math from `ampere/sparse_mla.py`. |
| **Sparse indexer** | `ampere/indexer.py` + `ampere/mqa_logits.py` (698 LOC CuTe DSL, MXFP4 68B **and** E4M3 132B!) + `ampere/topk.py` (623 LOC exact radix top-k) | `FlashCompressedIndexer`: ratio-4 gated `IndexPoolCache` (`[blocks, 64, 132]` u8 = 128B E4M3 + 4B FP32/UE8M0 scale) + tail ring (`131` FP32). Calls **DeepGEMM `fp8_fp4_paged_mqa_logits`** (SM90/SM100 only!) + `get_indexer_topk` | **Major shortcut found!** `ampere/mqa_logits.py` already implements `_decode_e4m3_chunk` (`132B` pages = exact `IndexPoolCache` layout when `mx_scales=False`!). Only needs `fp8=True` exposed on `paged_mqa_logits()` + SM80 FP8 cast verification in `indexpool_ops.py`. |
| **Gating / Norms / Residual / RoPE** | mHC (`ampere/mhc.py` + Lamport PCIe P2P `ampere/all_reduce.py`) | Elementwise `gated_mla` (`fused_sigmoid_gate_mul`), sandwich `RMSNorm` (`fused_allreduce_rms_norm`), iHC (`triton_ihc.py`), 3-axis MRoPE (`mrope.py`) | **Already works on SM80.** Pure BF16/FP32 Triton kernels; `hpc_gated_mla_supported` falls back cleanly to `fused_sigmoid_gate_mul`. |
| **MoE architecture** | Standard `RoutedExperts` (`D=5120`, `I=2304`, 384 experts) | **Latent MoE** (`hy_v4_flash/nvidia/moe.py`): `routed_expert_down_proj` (`D -> d_latent`) -> `RoutedExperts` -> `LatentUpProjection` (`d_latent -> D`) | `Fitq2TP2MoEMethod` drops into inner `RoutedExperts` at `d_latent`. `LatentUpProjection` commutes TP all-reduce only when unquantized (`UnquantizedLinearMethod`); keep BF16 or disable `reduce_commutative` if FITQ 2.0 quantized. |
| **Engram tables** | Disk-offloaded NVMe FastIO (`dsv41_engram_fastio.py` + `engram_fastio.c`) | `hy_v4_flash/common/engram.py`: **explicitly refuses `disk_offload`**; supports GPU or UVA pinned CPU RAM (`cpu_offload`); `engram_ops.py` loads FP8 or BF16 | Must wire FITQ 2.0 `Fitq2TableReader` (`int8row`/`packedrow`) for CPU/NVMe lookup, or use UVA pinned host RAM if tables fit in host memory; verify FP8 load in `engram_ops.py` on SM80. |
| **Speculative drafting** | DSpark `k=5` (live on SM80) | **DFly2.1** (`hy_v4/nvidia/dfly.py`, `hy_v4_flash/dfly_config.py`, `dfly_target_reuse.py`): aliases target sparse KV storage & reuses target `topk_snapshot` | Works automatically once SM80 `HYV4FlashMLASparseBackend` supports `supports_sink()=True` and `kv_sharing_target_layer_name`. Keep DFly2.1 weights BF16 on SM80 (or extend `HYV4DFlyQuantizationConfig` for FITQ 2.0 `plain8`). |

---

## 3. Why Stock vLLM 0.35.0 Fails Immediately on SM80 for Hy4.1-Flash

Every MLA sparse backend installed in `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` was audited for `supports_compute_capability`:

1. **`hy_v4_flash/nvidia/attention.py:85–89`** — Explicit hard stop at model init:
   ```python
   capability = current_platform.get_device_capability()
   if capability is None or capability.major not in (9, 10):
       raise NotImplementedError("Flash MLA requires Hopper or Blackwell data-center GPUs")
   ```
2. **`v1/attention/backends/mla/flashmla_sparse.py:243–244`** (`HYV4FlashMLASparseBackend` / `FlashSparseBackend` / `FlashSWABackend` base):
   - `supports_compute_capability` returns `capability.major in [9, 10]` (`is_flashmla_sparse_supported()` in `v1/attention/ops/flashmla.py:65–73` enforces the same SM90/SM100 gate).
   - `HYV4FlashMLASparseImpl._flashinfer_decode` (`hy_v4/nvidia/flashmla_sparse.py:105–112`) is SM100-only (`trtllm_batch_decode_with_kv_cache_mla`).
3. **Other sparse MLA backends in vLLM 0.35.0:**
   - `FLASH_ATTN_MLA_SPARSE` (`flashattn_mla_sparse.py:86`): `capability.major == 9` (Hopper only).
   - `FLASHINFER_MLA_SPARSE_TRTLLM` (`flashinfer_mla_sparse.py:121, 224`): `capability.major in {10, 12}` (Blackwell only).
   - `CUTLASS_MLA` (`cutlass_mla.py:65`): `capability.major == 10` (Blackwell only).
   - `TRITON_MLA` (`triton_mla.py:178`): `supports_compute_capability` is `True` on SM80, **but** it is dense-only (`is_sparse = False`), does not accept `topk_indices`, has no `learnable_sink`, raises on prefill with sliding window, and does not decode `fp8_ds_mla` 656B rows.
4. **`hy_v4_flash/nvidia/compressed_indexer.py:190` (`FlashCompressedIndexer`):**
   - Calls `vllm.utils.deep_gemm.fp8_fp4_paged_mqa_logits(...)`.
   - `is_deep_gemm_supported()` (`vllm/utils/deep_gemm.py:166–170`) is Hopper/Blackwell-only (WGMMA/UMMA FP8 instructions do not exist on A100 SM80; `import deep_gemm` is not even installed in the SM80 container).
   - `indexpool_ops.py:104–107` casts to `tl.float8e4nv` inside `_rotate_fwht_quantize` (Triton FP8 conversion on `sm_80` lacks hardware `cvt.rn.satfinite.e4m3x2.f32` and must be verified/replaced with software E4M3 packing if PTX lowering fails or regresses).
   - `get_indexer_topk` (`indexer_topk.py:183–203`): `deep_select` and `flashinfer_gvr2` are SM100-only; SM80 must use `cooperative`/`persistent`, `flashinfer`, or DeepSeek's CuTe DSL `ampere/topk.py::decode_topk`.

---

## 4. Concrete File-by-File Porting Plan & Effort Estimate

| # | Component / Target File(s) | Current SM80 Status | Exact Work Required | Est. Effort |
|---|---|---|---|---|
| **1** | **SM80 Absorbed Sparse-MLA Kernel (576K / 512V + sink)**<br>New: `vllm/models/hy_v4_flash/nvidia/ampere_sparse_mla.py`<br>Wire: `vllm/models/hy_v4/nvidia/flashmla_sparse.py`, `hy_v4_flash/nvidia/swa.py`, `hy_v4_flash/nvidia/attention.py` | **Missing (Hard Blocker)** | Port CuTe DSL template from `deepseek_v41/.../ampere/sparse_mla.py` (1,126 LOC) from `K=V=512` to **`K=576 (512+64), V=512`**, `inverse_rope=False`, per-head `learnable_sink`, supporting `16H` (DSA @ TP=2) and `32H` (SWA-512 @ TP=2), single-list `topk_indices` (`-1`-terminated), split-K decode + prefill, and **two KV decoders**: BF16 (`1152B`) + `fp8_ds_mla` (`656B`, 512 E4M3 + 16B scales + 128B BF16 RoPE using `ampere/codecs.py::e4m3x2_bf16`). Remove `major not in (9, 10)` gate in `attention.py:85` and add SM80 `AmpereFlashSparseBackend` / `AmpereFlashSWABackend` subclasses. | **4–6 days** (2.5d BF16 kernel + 1.5d `fp8_ds_mla` 656B + 1–2d split-K / 64H SWA / CUDA-graph parity) |
| **2** | **SM80 Compressed Indexer MQA Logits & Top-K**<br>Edit: `deepseek_v41/.../ampere/mqa_logits.py`, `hy_v4_flash/nvidia/compressed_indexer.py`, `hy_v4_flash/nvidia/indexpool_ops.py` | **Blocked on DeepGEMM** (90% kernel already exists!) | Expose `fp8=True` on `ampere/mqa_logits.py::paged_mqa_logits()` (the underlying `_kernel(..., fp8=True)` + `_decode_e4m3_chunk` for `132B` pages already exists for `candidate_mqa_logits`!), force `mx_scales=False` (`FP32` scales in `IndexPoolCache`), route `FlashCompressedIndexer` to `ampere.mqa_logits.paged_mqa_logits(..., fp8=True)` and `ampere.topk.decode_topk` on SM80. Verify `tl.float8e4nv` in `indexpool_ops.py:104–107` on SM80; replace with bit-exact software FP8 E4M3 pack helper if needed. | **1.5–2.5 days** |
| **3** | **FITQ 2.0 MoE, Linear & Quantization Wiring**<br>Edit: `hy_v4_flash/nvidia/moe.py`, `hy_v4_flash/nvidia/model.py` + `hy_v4` quant config | **Missing** | Register `fitq` v2 auto-dispatch for `HYV4FlashMoE` inner `RoutedExperts` (`Fitq2TP2MoEMethod`, hidden=`routed_expert_hidden_size`) and dense/attention/shared/lm_head projections (`Fitq2LinearMethod`). Ensure `LatentUpProjection` keeps `reduce_commutative=False` if FITQ-quantized (or keep latent down/up BF16). Handle `HYV4FlashForCausalLM.hf_to_vllm_mapper` weight names (`fused_qkv_a_proj`, `gate_up_proj`, `.compressed_indexer.`). | **1.5–2 days** |
| **4** | **Hy4.1-Flash Engram FITQ 2.0 / Offload Support**<br>Edit: `hy_v4_flash/common/engram.py`, `hy_v4_flash/common/engram_ops.py` | **UVA/GPU only; no disk offload; no `int8row`** | Wire `Fitq2TableReader` (`int8row`/`packedrow`) for CPU/NVMe-staged lookup (or load dequantized/UVA tables into host RAM if host RAM headroom permits). If `engram_fp8_embedding=True` is used on SM80, verify Triton FP8-to-FP32 load in `engram_ops.py:39` (replace with `e4m3` LUT/bit-decode if SM80 Triton fails). | **1.5–2 days** |
| **5** | **DFly2.1 Speculator on SM80**<br>Check/edit: `hy_v4/nvidia/dfly.py`, `hy_v4/common/dfly_target_reuse.py` | **Blocked only by #1** | Validate `kv_sharing_target_layer_name` aliasing and `topk_snapshot` reuse with the SM80 `AmpereFlashSparseBackend` (must advertise `supports_sink()=True`). Keep DFly2.1 draft layers BF16 on SM80 (or add FITQ 2.0 `plain8` drafter support to `HYV4DFlyQuantizationConfig`). | **1–2 days** |
| **6** | **PCIe P2P TP=2 Tuning & Long-Context / Soak Validation** | **Works via NCCL; optional Lamport** | Stock `fused_allreduce_rms_norm` works over PCIe P2P NCCL; optionally wire SM80 one-shot Lamport all-reduce if TP=2 decode latency is communication-bound. Run correctness parity (vs. CPU/BF16 reference), CUDA-graph capture, and 128K–262K context soak. | **1–1.5 days** |
| **Total** | | | **Full production port (FP8 KV + FITQ 2.0 + Engram + DFly2.1 + graphs)**<br>**MVP bring-up (BF16 KV, no DFly2.1, eager/basic graphs)** | **10.5–16 days (~2–3 weeks)**<br>**~6–9 days** |

### Components That Already Work Out-of-the-Box on SM80 (Zero Porting Needed)
- `hy_v4/nvidia/triton_ihc.py` and `hy_v4/nvidia/hc.py` (independent Hyper-Connections — pure BF16/FP32 Triton)
- `hy_v4/common/mrope.py` (3-axis M-RoPE + `fused_mrope_norm` — pure Triton)
- `hy_v4_flash/nvidia/swa.py::_window_indices_kernel` (causal SWA-512 index generation — pure Triton)
- `hy_v4_flash/nvidia/indexpool_prepare.py` (`_group_prefix`, `_gather_groups`, `_query_metadata`, `_write_tails` — pure Triton)
- `hy_v4_flash/nvidia/indexpool_ops.py::_expand_groups_kernel` (group expansion — pure Triton)
- `vllm/kernels/triton/fused_sigmoid_gate_mul.py` (elementwise `gated_mla` fallback — pure Triton)
- `vllm/models/common/ops/fused_allreduce_rms_norm.py` (sandwich norm + TP all-reduce)

---

## 5. DeepSeek-V4.1 FITQ 2.0 vs. Hy4.1-Flash FITQ 2.0: ROI Verdict

| Criterion | DeepSeek-V4.1-Flash FITQ 2.0 | Hy4.1-Flash FITQ 2.0 |
|---|---|---|
| **Time to first live serving on 2× A100 80GB** | **1–2 days** (loader + `_fitq2_C.so` drop into existing `-sw4` stack) | **2–3 weeks** (new 576K/512V sparse-MLA CuTe DSL kernel + indexer/Engram/DFly wiring) |
| **Attention & long-context risk** | **Zero** (existing SM80 sparse-MLA + NVFP4 KV + DSpark `k=5` already soak-tested to 300K) | **High** (new 576K/512V + 656B `fp8_ds_mla` + 32H/64H dual-head-count + DFly2.1 KV aliasing must all be validated from scratch) |
| **VRAM efficiency on 160 GB (2× A100)** | **High** — NVFP4 compressed KV (`288B/tok`) already achieves 521K–1.54M KV tokens; pure FITQ 2.0 heterogeneous MoE shrinks weight footprint further | **Tighter KV budget** — `fp8_ds_mla` (`656B/tok`) is ~2.3× larger per compressed token than DeepSeek's NVFP4 KV (`288B/tok`), and 30 SWA-512 layers use `64H` (`kv_b_proj` + `linear_gate` + `o_proj` weights are larger); BF16 KV (`1152B/tok`) would halve KV capacity again |
| **Reusable leverage** | Immediately validates the entire FITQ 2.0 stack (`_fitq2_C.so`, `fitq2_loader.py`, `dsv41_fitq2_moe.py`, heterogeneous 15-code MoE, `int8row` Engram, TP=2 prepack) in production | Directly benefits from battle-tested `_fitq2_C.so` and `fitq2_loader.py` once DeepSeek-V4.1 FITQ 2.0 is stable |

### Recommendation
1. **Immediate priority (Phase 1):** Ship **DeepSeek-V4.1-Flash FITQ 2.0** on `ubuntuserver.local` using `serve/fitq2_loader.py` + `serve/dsv41_fitq2_moe.py` + `_fitq2_C.so` inside `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4`. This delivers immediate FITQ 2.0 format, quality, and VRAM gains with zero attention-kernel risk and proves out the entire FITQ 2.0 runtime stack end-to-end.
2. **Deferred follow-on (Phase 2):** Only invest the 2–3 week SM80 sparse-MLA port for **Hy4.1-Flash FITQ 2.0** if benchmark evaluations show a compelling quality or latency advantage over DeepSeek-V4.1-Flash FITQ 2.0 that justifies maintaining a bespoke 576K/512V SM80 CuTe DSL MLA kernel alongside DeepSeek's `ampere/` stack.
