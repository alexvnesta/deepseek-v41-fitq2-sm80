# Track 3 FITQ 2.0 SM80 (`_fitq2_C.so`) Integration Plan

- **Target Hardware:** `2× NVIDIA A100 80 GB PCIe` (`sm_80`, `124` SMs reported in repo receipts, `1.41 GHz` boost, HBM `2133 MHz`, tuned peak bandwidth `2,367 GB/s`, `40 MiB` L2, `624 INT8 TOPS` peak)
- **Model & Sharding:** DeepSeek-V4.1-Flash FITQ 2.0, `TP=2`, `43` transformer layers, `D = 5120`, `H_local = I_loc = 1152` (`nb_H = 9`), `top_k = 6`, `E_loc = 384`, grouped `wo_a` (`G = 4`, `N_g = 1024`, `K = 4096`)
- **Build Toolchain:** `vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4` (Python `3.14.10`, PyTorch `2.14.0+cu132`, CUDA `13.2`, `-arch=sm_80`, `-O3 -std=c++20 -lineinfo --ptxas-options=-v`, strict IEEE RNE — **NEVER `--use_fast_math`**)
- **Owned Track 3 Deliverables:**
  1. [fitq2_grouped_woa_and_prefill.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_grouped_woa_and_prefill.cu)
  2. [test_fitq2_track3_gpu.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/tests/test_fitq2_track3_gpu.py)
  3. [TRACK3_INTEGRATION_PLAN.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/TRACK3_INTEGRATION_PLAN.md) (this document)

---

## 1. Audit: Existing `csrc_v2/` vs. Upstream TensorFold (`0002` + `0005`) vs. Track 3

We audited our existing SM80 kernels ([fitq2_linear_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_linear_fast.cu), [fitq2_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu), [fitq2_ref_ops.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_ref_ops.cu), [module_v2.cpp](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/module_v2.cpp), [dsv41_fitq2_moe.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/dsv41_fitq2_moe.py)) against upstream `Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold` (`patches/upstream/0002-fitq-cuda-kernels-and-runtime.patch` and `0005-exact-fitq-reductions.patch`) and our own roofline disassembly ([KERNEL_ROOFLINE_AUDIT.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/audits/KERNEL_ROOFLINE_AUDIT.md)).

| Component | Current `csrc_v2/` Bottleneck | Upstream TensorFold `0002` / `0005` | Track 3 Upgrade (`fitq2_grouped_woa_and_prefill.cu`) |
|---|---|---|---|
| **A. Grouped `wo_a`** (`4 × [1024, 4096]`) | [apply_fitq2_grouped_wo_a](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/dsv41_fitq2_moe.py#L1598-L1643) runs `transpose(0,1).contiguous()` + `4 × fitq2_linear_a8` (each doing `prep` + `gemm` with only `8` N-tiles forcing `split_k=10` still underfilling `124` SMs + `split_epilogue` = `3` kernels) + output transpose/reshape = **14 kernel launches + 2 transposes per layer (`602` launches / `86` transposes per step across 43 layers)**. | `fitq2_dec_multi.cuh` / `fitq2_dec_attention.cuh` batch multi-projection decode using in-CTA SMEM quantization (`double-buffered sA[2]`) and `atom.acq_rel.gpu` self-resetting Split-K, avoiding HBM `xq` round-trips. | **`fitq2_grouped_woa_a8`:** Single-launch batched kernel on contiguous `x [M, G, K]` -> `out [M, G, N_g]` (zero transposes). Decode (`M <= 16, rot_in <= 128`) fuses on-the-fly `rot_in` + block-128 A8 into double-buffered XOR-swizzled SMEM (`zero xq HBM traffic`), launches `4 × 8 = 32` N-tiles with `split_k = 4..8` saturating all `124` SMs, and uses deterministic self-resetting Split-K (`1` launch/layer = **`43` launches/step** with pre-zeroed `ws`, or `2` launches without `ws`). Supports all `15` packed codes (`0..14`) + `plain8` (`15`), plus `TR=64`/`128×96` prefill for `M > 16`. |
| **B. Shared-Expert SwiGLU MLP** (`D=5120, H_local=1152`) | [_resolve_linear_mode](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/serve/dsv41_fitq2_moe.py#L1864-L1865) forces `.shared_experts.` to `bf16` (costing **`~0.72 GiB/GPU`** extra VRAM at `fq4`) because running unfused `a8` requires **7 kernel launches/layer** (`prep` + `gu` + `split_epi` + `silu_and_mul` + `prep` + `dn` + `split_epi` = **`301` launches/step**) + 2 BF16 intermediate global round-trips. | `fitq2_dec_fused_mlp.cuh` fuses `gate_up + SwiGLU + down` inside one cooperative grid (`this_grid().sync()`), **but hardcodes `H_local ∈ {512, 640}`** (`n ∈ {4, 5}` warp-groups/CTA; structurally impossible for `H_local = 1152` where `nb_H = 9` would need `9 × 128 = 1152 > 1024` threads/CTA). | **`fitq2_shared_mlp_a8`:** Generalizes cleanly to **any `H_local % 128 == 0`** (including `H_local = 1152`, `nb_H = 9`). Decode (`M <= 32, rot_in <= 128`) runs ONE `cudaLaunchCooperativeKernel` (`this_grid().sync()`): Phase 0 warp-distributed A8 prep + `kcnt` zero -> Phase 1 Split-K `gate_up` (`256` rows/CTA, `S_gu <= 16`) + inline `gu_rot_out` + clamped SwiGLU + `dn_rot_in` + `warp_quant_block128` -> L2-resident `int8 aq` (`1.2 KiB` at `M=1`, `36 KiB` at `M=32`, **zero BF16 intermediate round-trip**) -> Phase 2 uneven Split-K `down` (`128` rows/CTA, `40 × 3 = 120` CTAs with exact `3+3+3` block splits for `nb_H=9`). Prefill (`M > 32`) runs fused `TR=64` GU+SwiGLU+A8 -> `TR=64`/`128×96` DN. |
| **C1. Dense Linear Prefill** (`M = 32..4096`) | [fitq2_linear_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_linear_fast.cu) ALREADY uses `mma.m16n8k32.u8.s8` (not scalar fallback), **but caps `choose_tr(M)` at `TR = 32`** (`128×32`, `G=4`), reads `xs`/`xsum` via strided `__ldg` inside the K-loop, lacks 2D L2 CTA rasterization, and repeatedly bit-decodes packed weights `M / 32` times (`64×` at `M=2048`!). | `fitq2_pre.cu` / `fitq2_pre_tile.cuh` decouple packed decode via a single-pass pre-decode (`predec`) into pre-swizzled `uint8` tiles followed by a high-throughput `128×96` (`192t`, `2×3` warp-tile, `4×4` IMMA/warp, `OCC=2`, `43.1 KiB` SMEM) Tensor-Core GEMM with 2D L2 rasterization. | **`fitq2_linear_prefill_a8`:** Two-tier SM80 Tensor-Core engine: (1) **Engine C1-Direct (`TR=64`, `128×64`, `G=8`, `OCC=2`)** with SMEM-staged `xs`/`xsum`, zero-`MOV` `mma_u8s8_init`, and `raster2_2d<8>` L2 swizzling for all `15` packed codes + `plain8`; (2) **Engine C1-PreDec + `128×96`** (`6` warps = `192t`, `4×4` IMMA/warp, `43.125 KiB` SMEM, `OCC=2`) running directly on `plain8` (`M >= 96`) and via single-pass pre-swizzled `fitq2_predec_to_u8_kernel` for packed codes `0..14` (`M >= 256`, `N*K <= 64 MiB`). |
| **C2. MoE Prefill** (`M = 32..4096`) | [fitq2_fast.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_fast.cu) ALREADY uses `mma.m16n8k32.u8.s8`, **but caps prefill at `TR = 32`** (`G=4`, `33.8–39.3%` TC utilization) because simultaneous `iacc[2][8][4] + facc[2][8][4] = 128` regs blocks `TR=64`, lacks SMEM-staged `oscale`/`osum`, and runs `DN` at `256` output rows (`j ∈ {0,1}`) despite `dn_rot_out <= 128` independence. | `fitq2_moe_pre.cuh` / `fitq2_moe_prefill_band.cuh` combine wider tile batches (`TR=64`), SMEM-staged metadata, and `128`-row `DN` tiles (`by_block`). | **`fitq2_moe_prefill_a8`:** Unlocks **`TR=64`** (`G_MAX ∈ {1, 4, 8}` with uniform `g < g_req`) using **`j=0`-then-`j=1` scheduling** across `NST=3` stages on `GU` (`96` acc regs -> `OCC=2`, zero K-loop spills, `<= 51,072 B` SMEM = `99.8 KiB` for `2` CTAs/SM), SMEM-staged `oscale`/`osum`, inline SwiGLU + block-128 A8, and **`128`-output `by_block` on `DN`** (`64` acc regs, `2×` fewer `ldmatrix` instructions, `2×` smaller weight ring, `<= 39.2 KiB` SMEM). 100% bit-compatible with existing `fitq2_moe_workspace_size` (`LayoutV2`) and `combine_kernel`. |

### Note on Upstream `0005-exact-fitq-reductions.patch`
Upstream `0005` targets vLLM's FP16/BF16 `all_reduce`, `rms_norm`, and `k_norm` determinism (outside `_fitq2_C.so`). Within `_fitq2_C.so`, Track 3 already enforces the matching determinism and precision invariants:
- **Zero `--use_fast_math`** (strict IEEE RNE `__fsub_rn`, `fmaf`, `__float2int_rn`, exact `0x4B400000` magic bias).
- **Deterministic Split-K reduction order:** Both `woa_decode_epilogue` and `shared_mlp_coop_kernel` store per-split FP32 partials indexed by split rank `s ∈ [0, S)` and reduce strictly in order `o = 0 .. S-1` on the last-arriving CTA — zero nondeterministic `atomicAdd` on floating-point accumulators.

---

## 2. New `_fitq2_C` Exported ABI & CUDA-Graph Invariants

All 6 ops are defined in [fitq2_grouped_woa_and_prefill.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_grouped_woa_and_prefill.cu) with external linkage for [module_v2.cpp](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/module_v2.cpp):

1. `fitq2_grouped_woa_workspace_size(int max_rows, int groups, int n_group, int k) -> int`
   - Returns `int32` word count for pre-zeroed `ws` (`torch.zeros((words,), dtype=torch.int32, device=dev)`).
   - **M-Invariant Layout Guard:** `L.kcnt = 0` (`units = G * (N_g / 128)`) and `L.parts = al4(units + 16)` are independent of `M ∈ [1, 16]`, and the last-arriving Split-K CTA resets `kcnt[ub]` via `atomicExch(p.kcnt + ub, 0)`. One shared pre-zeroed `_WOA_WS` (`~4.0 MiB` for `G=4, N_g=1024, K=4096`) is safely reusable across all `43` layers and mixed CUDA Graph captures (`M = 1, 2, 4, 8, 16`).
2. `fitq2_grouped_woa_a8(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, Tensor(a!) out, Tensor(b!) ws) -> ()`
   - `x`: contiguous CUDA BF16/FP32 `[M, G, K]` or `[M, G*K]`; `out`: `[M, G, N_g]` or `[M, G*N_g]`.
   - `streams`: packed `int32/uint32 [G, K/16, N_g/16, W]` (16B aligned) or plain8 `uint8 [G, N_g, K]`.
   - `s_row`: `float32 [G, N_g]`; `sign_in`: `[K/32]` (shared) or `[G, K/32]` (per-group); `out_signs`: `[G, N_g/32]`.
   - `ws`: optional pre-zeroed `int32` workspace (`torch.empty(0, ...)` triggers a 2-launch external-partial fallback).
3. `fitq2_shared_mlp_workspace_size(int max_rows, int hidden, int inter) -> int`
   - Returns `int32` word count for `ws` (no pre-zeroing required; Phase 0 zeroes `kcnt_gu`/`kcnt_dn` before `grid.sync()`). For `max_rows = 32, D = 5120, H = 1152`, `ws` is `~5.1 MiB` (shared across all `43` layers).
4. `fitq2_shared_mlp_a8(Tensor x, Tensor gu_streams, Tensor gu_srow, Tensor gu_sign_in, Tensor gu_out_signs, Tensor dn_streams, Tensor dn_srow, Tensor dn_sign_in, Tensor dn_out_signs, int gu_code_id, int dn_code_id, int gu_rot_in, int gu_rot_out, int dn_rot_in, int dn_rot_out, int a8_block_size, float gu_unit, float gu_centre, float dn_unit, float dn_centre, float swiglu_limit, Tensor(a!) out, Tensor(b!) ws) -> ()`
   - `gu_streams`: packed `[D/16, (2*H)/16, W_gu]` or plain8 `[2*H, D]` (exact match to coalesced `shared_experts.gate_up_proj.fitq2_streams`).
   - `dn_streams`: packed `[H/16, D/16, W_dn]` or plain8 `[D, H]` (exact match to `shared_experts.down_proj.fitq2_streams`).
   - Single cooperative-grid launch for `M <= 32, gu_rot_in <= 128, dn_rot_in <= 128`; CUDA Graph safe (`cudaLaunchCooperativeKernel` is natively supported in CUDA 13.2 stream capture on SM80).
5. `fitq2_linear_prefill_a8(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, Tensor(a!) out) -> ()`
   - Exact drop-in signature parity with `fitq2_linear_a8`.
6. `fitq2_moe_prefill_a8(Tensor x, Tensor topk_ids, Tensor topk_w, Tensor gu_streams, Tensor dn_streams, Tensor gu_srow, Tensor dn_srow, Tensor gu_out_signs, Tensor dn_out_signs, Tensor gu_sign_in, Tensor dn_sign_in, Tensor expert_meta, Tensor expert_map, int gu_rot_in, int gu_rot_out, int dn_rot_in, int dn_rot_out, int a8_block_size, int inter, float swiglu_limit, Tensor(a!) out, Tensor(b!) ws, int max_w=0) -> ()`
   - Exact drop-in signature & workspace (`fitq2_moe_workspace_size`) parity with `fitq2_moe_fused`.

---

## 3. Exact Integration Diff Snippets

### 3.1 `csrc_v2/module_v2.cpp`

```diff
--- a/csrc_v2/module_v2.cpp
+++ b/csrc_v2/module_v2.cpp
@@ -52,6 +52,41 @@ void fitq2_moe_fused(const at::Tensor& x, const at::Tensor& topk_ids, const at::
                      int64_t dn_rot_out, int64_t a8_block_size, int64_t inter, double swiglu_limit, at::Tensor& out,
                      at::Tensor& ws, int64_t max_w);
 
+#ifndef FITQ2_GENERAL_ONLY
+int64_t fitq2_grouped_woa_workspace_size(int64_t max_rows, int64_t groups, int64_t n_group, int64_t k);
+
+void fitq2_grouped_woa_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
+                          const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
+                          int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out,
+                          at::Tensor& ws);
+
+int64_t fitq2_shared_mlp_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter);
+
+void fitq2_shared_mlp_a8(const at::Tensor& x, const at::Tensor& gu_streams, const at::Tensor& gu_srow,
+                         const at::Tensor& gu_sign_in, const at::Tensor& gu_out_signs, const at::Tensor& dn_streams,
+                         const at::Tensor& dn_srow, const at::Tensor& dn_sign_in, const at::Tensor& dn_out_signs,
+                         int64_t gu_code_id, int64_t dn_code_id, int64_t gu_rot_in, int64_t gu_rot_out,
+                         int64_t dn_rot_in, int64_t dn_rot_out, int64_t a8_block_size, double gu_unit,
+                         double gu_centre, double dn_unit, double dn_centre, double swiglu_limit, at::Tensor& out,
+                         at::Tensor& ws);
+
+void fitq2_linear_prefill_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
+                             const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
+                             int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out);
+
+void fitq2_moe_prefill_a8(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
+                          const at::Tensor& gu_streams, const at::Tensor& dn_streams, const at::Tensor& gu_srow,
+                          const at::Tensor& dn_srow, const at::Tensor& gu_out_signs, const at::Tensor& dn_out_signs,
+                          const at::Tensor& gu_sign_in, const at::Tensor& dn_sign_in, const at::Tensor& expert_meta,
+                          const at::Tensor& expert_map, int64_t gu_rot_in, int64_t gu_rot_out, int64_t dn_rot_in,
+                          int64_t dn_rot_out, int64_t a8_block_size, int64_t inter, double swiglu_limit,
+                          at::Tensor& out, at::Tensor& ws, int64_t max_w);
+#endif
+
 TORCH_LIBRARY(_fitq2_C, m) {
   m.def("fitq2_code_id(str code) -> int", &fitq2_code_id);
   m.def("fitq2_code_words(int code_id) -> int", &fitq2_code_words);
@@ -70,11 +105,40 @@ TORCH_LIBRARY(_fitq2_C, m) {
       "int dn_rot_in, int dn_rot_out, int a8_block_size, int inter, float swiglu_limit, "
       "Tensor(a!) out, Tensor(b!) ws, int max_w=0) -> ()");
+#ifndef FITQ2_GENERAL_ONLY
+  m.def(
+      "fitq2_grouped_woa_workspace_size(int max_rows, int groups, int n_group, int k) -> int",
+      &fitq2_grouped_woa_workspace_size);
+  m.def(
+      "fitq2_grouped_woa_a8(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
+      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, "
+      "Tensor(a!) out, Tensor(b!) ws) -> ()");
+  m.def(
+      "fitq2_shared_mlp_workspace_size(int max_rows, int hidden, int inter) -> int",
+      &fitq2_shared_mlp_workspace_size);
+  m.def(
+      "fitq2_shared_mlp_a8(Tensor x, Tensor gu_streams, Tensor gu_srow, Tensor gu_sign_in, Tensor gu_out_signs, "
+      "Tensor dn_streams, Tensor dn_srow, Tensor dn_sign_in, Tensor dn_out_signs, "
+      "int gu_code_id, int dn_code_id, int gu_rot_in, int gu_rot_out, int dn_rot_in, int dn_rot_out, "
+      "int a8_block_size, float gu_unit, float gu_centre, float dn_unit, float dn_centre, "
+      "float swiglu_limit, Tensor(a!) out, Tensor(b!) ws) -> ()");
+  m.def(
+      "fitq2_linear_prefill_a8(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
+      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, Tensor(a!) out) -> ()");
+  m.def(
+      "fitq2_moe_prefill_a8(Tensor x, Tensor topk_ids, Tensor topk_w, Tensor gu_streams, Tensor dn_streams, "
+      "Tensor gu_srow, Tensor dn_srow, Tensor gu_out_signs, Tensor dn_out_signs, Tensor gu_sign_in, "
+      "Tensor dn_sign_in, Tensor expert_meta, Tensor expert_map, int gu_rot_in, int gu_rot_out, "
+      "int dn_rot_in, int dn_rot_out, int a8_block_size, int inter, float swiglu_limit, "
+      "Tensor(a!) out, Tensor(b!) ws, int max_w=0) -> ()");
+#endif
 }
 
 TORCH_LIBRARY_IMPL(_fitq2_C, CUDA, m) {
   m.impl("fitq2_linear_a8", &fitq2_linear_a8);
   m.impl("fitq2_moe_fused", &fitq2_moe_fused);
+#ifndef FITQ2_GENERAL_ONLY
+  m.impl("fitq2_grouped_woa_a8", &fitq2_grouped_woa_a8);
+  m.impl("fitq2_shared_mlp_a8", &fitq2_shared_mlp_a8);
+  m.impl("fitq2_linear_prefill_a8", &fitq2_linear_prefill_a8);
+  m.impl("fitq2_moe_prefill_a8", &fitq2_moe_prefill_a8);
+#endif
 }
```

### 3.2 `tools/build_v2.py`

No new `nvcc` flags are needed — existing `-O3 -std=c++20 -lineinfo --ptxas-options=-v` with `TORCH_CUDA_ARCH_LIST=8.0` and the glibc >= 2.42 `rsqrt` compat shim are exact matches (and the existing `assert "--use_fast_math" not in extra_nvcc` guard remains enforced). Only append `fitq2_grouped_woa_and_prefill.cu` to `sources`:

```diff
--- a/tools/build_v2.py
+++ b/tools/build_v2.py
@@ -87,6 +87,8 @@ def build_local(args: argparse.Namespace) -> None:
         sources.append("fitq2_fast.cu")
         if (csrc / "fitq2_linear_fast.cu").is_file():
             sources.append("fitq2_linear_fast.cu")
+        if (csrc / "fitq2_grouped_woa_and_prefill.cu").is_file():
+            sources.append("fitq2_grouped_woa_and_prefill.cu")
```

*(Note: because `fitq2_grouped_woa_and_prefill.cu` compiles all 15-code specializations across 4 kernels, keep `--jobs 4` so `fitq2_fast.cu`, `fitq2_linear_fast.cu`, `fitq2_ref_ops.cu`, and `fitq2_grouped_woa_and_prefill.cu` compile fully in parallel inside the CPU-only build container. Do **NOT** pass `-maxrregcount`; per-kernel `__launch_bounds__(256, OCC)` / `__launch_bounds__(192, 2)` control register targets directly.)*

### 3.3 `serve/dsv41_fitq2_moe.py` & `serve/patch_fitq2_vllm.py`

#### A. Batched Grouped `wo_a` (`_load_grouped_wo_a_a8` + `apply_fitq2_grouped_wo_a`)

Stack the per-group buffers once at load time into contiguous `[G, ...]` tensors (`fitq2_wo_a_streams`, `fitq2_wo_a_srow`, `fitq2_wo_a_out_signs`) instead of `4` separate `fitq2_wo_a_g{g}_*` buffers, and reuse a single module-level pre-zeroed `_WOA_WS_BY_DEV` workspace per device:

```diff
--- a/serve/dsv41_fitq2_moe.py
+++ b/serve/dsv41_fitq2_moe.py
@@ -1401,18 +1401,20 @@ class Fitq2LinearMethod(LinearMethodBase):
                 torch.empty((0,), dtype=torch.int32, device=device),
                 persistent=False,
             )
-            for g in range(groups):
-                layer.register_buffer(
-                    f"fitq2_wo_a_g{g}_streams",
-                    torch.full((N_g, K_loc), 128, dtype=torch.uint8, device=device),
-                    persistent=False,
-                )
-                layer.register_buffer(
-                    f"fitq2_wo_a_g{g}_srow",
-                    torch.ones((N_g,), dtype=torch.float32, device=device),
-                    persistent=False,
-                )
-                layer.register_buffer(
-                    f"fitq2_wo_a_g{g}_out_signs",
-                    torch.empty((0,), dtype=torch.int32, device=device),
-                    persistent=False,
-                )
+            layer.register_buffer(
+                "fitq2_wo_a_streams",
+                torch.full((groups, N_g, K_loc), 128, dtype=torch.uint8, device=device),
+                persistent=False,
+            )
+            layer.register_buffer(
+                "fitq2_wo_a_srow",
+                torch.ones((groups, N_g), dtype=torch.float32, device=device),
+                persistent=False,
+            )
+            layer.register_buffer(
+                "fitq2_wo_a_out_signs",
+                torch.empty((0,), dtype=torch.int32, device=device),
+                persistent=False,
+            )
             layer.fitq2_wo_a_grouped = True
             return
@@ -1470,34 +1472,30 @@ class Fitq2LinearMethod(LinearMethodBase):
         nt_g = N_g // 16
         os_words_g = N_g // 32
+        st_list, sr_list, os_list = [], [], []
         for g in range(groups):
             if lp.kind == "packed":
                 st_np = np.ascontiguousarray(lp.streams_i32[:, g * nt_g : (g + 1) * nt_g, :])
             else:
                 assert lp.q_u8 is not None
                 st_np = np.ascontiguousarray(lp.q_u8[g * N_g : (g + 1) * N_g, :])
-            sr_np = np.ascontiguousarray(lp.s_row_f32[g * N_g : (g + 1) * N_g])
-            if int(lp.rot_out) > 1:
-                os_np = np.ascontiguousarray(
-                    lp.out_signs_i32[g * os_words_g : (g + 1) * os_words_g]
-                )
-            else:
-                os_np = np.empty((0,), dtype=np.int32)
-            layer.register_buffer(
-                f"fitq2_wo_a_g{g}_streams",
-                torch.from_numpy(st_np).to(device),
-                persistent=False,
-            )
-            layer.register_buffer(
-                f"fitq2_wo_a_g{g}_srow",
-                torch.from_numpy(sr_np).to(device),
-                persistent=False,
-            )
-            layer.register_buffer(
-                f"fitq2_wo_a_g{g}_out_signs",
-                torch.from_numpy(os_np).to(device),
-                persistent=False,
-            )
+            st_list.append(st_np)
+            sr_list.append(lp.s_row_f32[g * N_g : (g + 1) * N_g])
+            if int(lp.rot_out) > 1:
+                os_list.append(lp.out_signs_i32[g * os_words_g : (g + 1) * os_words_g])
+        layer.register_buffer(
+            "fitq2_wo_a_streams",
+            torch.from_numpy(np.ascontiguousarray(np.stack(st_list, axis=0))).to(device),
+            persistent=False,
+        )
+        layer.register_buffer(
+            "fitq2_wo_a_srow",
+            torch.from_numpy(np.ascontiguousarray(np.stack(sr_list, axis=0))).to(device),
+            persistent=False,
+        )
+        layer.register_buffer(
+            "fitq2_wo_a_out_signs",
+            torch.from_numpy(np.ascontiguousarray(np.stack(os_list, axis=0))).to(device)
+            if os_list
+            else torch.empty((0,), dtype=torch.int32, device=device),
+            persistent=False,
+        )
         layer.fitq2_wo_a_grouped = True
@@ -1598,46 +1596,52 @@ def apply_fitq2_grouped_wo_a(
+_WOA_WS_BY_DEV: dict[tuple[int, int, int, int], torch.Tensor] = {}
+
+def _get_woa_workspace(
+    fitq2_ops: Any, device: torch.device, groups: int, n_group: int, k: int
+) -> torch.Tensor:
+    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
+    key = (dev_idx, groups, n_group, k)
+    ws = _WOA_WS_BY_DEV.get(key)
+    if ws is None:
+        words = int(fitq2_ops.fitq2_grouped_woa_workspace_size(16, groups, n_group, k))
+        ws = torch.zeros((words,), dtype=torch.int32, device=device)
+        _WOA_WS_BY_DEV[key] = ws
+    return ws
+
 def apply_fitq2_grouped_wo_a(
     wo_a_layer: torch.nn.Module,
     attn_out: torch.Tensor,
     groups: int,
     o_lora_rank: int,
 ) -> torch.Tensor:
     num_tokens = int(attn_out.shape[0])
     if num_tokens == 0:
         return torch.empty(
             (0, groups * o_lora_rank), dtype=torch.bfloat16, device=attn_out.device
         )
     qm = wo_a_layer.quant_method
     fitq2_ops = _load_fitq2_ops()
-    x_bf = attn_out if attn_out.dtype == torch.bfloat16 else attn_out.to(torch.bfloat16)
-    x_grp = x_bf.view(num_tokens, groups, -1).transpose(0, 1).contiguous()
-    out_grp = torch.empty(
-        (groups, num_tokens, o_lora_rank), dtype=torch.bfloat16, device=x_bf.device
+    x_bf = (
+        attn_out
+        if (attn_out.dtype == torch.bfloat16 and attn_out.is_contiguous())
+        else attn_out.to(torch.bfloat16).contiguous()
     )
-    ...
-    for g in range(groups):
-        fitq2_ops.fitq2_linear_a8(...)
-    return out_grp.transpose(0, 1).reshape(num_tokens, groups * o_lora_rank)
+    k_group = x_bf.numel() // (num_tokens * groups)
+    out = torch.empty(
+        (num_tokens, groups * o_lora_rank), dtype=torch.bfloat16, device=x_bf.device
+    )
+    ws = _get_woa_workspace(fitq2_ops, x_bf.device, groups, o_lora_rank, k_group)
+    fitq2_ops.fitq2_grouped_woa_a8(
+        x_bf.view(num_tokens, groups, k_group),
+        wo_a_layer.fitq2_wo_a_streams,
+        wo_a_layer.fitq2_wo_a_srow,
+        wo_a_layer.fitq2_wo_a_sign_in,
+        wo_a_layer.fitq2_wo_a_out_signs,
+        int(qm.code_id),
+        int(qm.rot_in),
+        int(qm.rot_out),
+        int(qm.a8_block_size),
+        float(qm.unit),
+        float(qm.centre),
+        out,
+        ws,
+    )
+    return out
```

#### B. Fused Shared-Expert SwiGLU MLP (`VLLM_FITQ2_SHARED_MLP_FUSED=1`)

Because `Fitq2LinearMethod` ALREADY coalesces `shared_experts.{w1, w3}` into `gate_up_proj.fitq2_*` with identical `[D/16, (2*H)/16, W]` layout and loads `down_proj.fitq2_*` as `[H/16, D/16, W]`, wiring Kernel B requires only two small additions:

1. In `serve/dsv41_fitq2_moe.py::_resolve_linear_mode` (line 1864):

```diff
--- a/serve/dsv41_fitq2_moe.py
+++ b/serve/dsv41_fitq2_moe.py
@@ -1861,7 +1861,9 @@ def _resolve_linear_mode(
     if any(ckpt.tensors[n].get("kind") == "exact" for n in names):
         return "bf16"
     if mode == "auto":
         if ".shared_experts." in prefix or ".shared_expert." in prefix:
+            if os.environ.get("VLLM_FITQ2_SHARED_MLP_FUSED", "0").strip() == "1":
+                return "a8"
             return "bf16"
         return "a8"
```

2. Add `apply_fitq2_shared_mlp(shared_mlp, x)` in `serve/dsv41_fitq2_moe.py` (called from a 10-line guard at the top of `DeepseekV2MLP.forward` in `serve/patch_fitq2_vllm.py` whenever `gate_up_proj` and `down_proj` both carry `Fitq2LinearMethod` in `"a8"` mode with `not _part_specs`, `a8_block_size == 128`, `H % 128 == 0`, `D % 128 == 0`):

```python
_SHARED_MLP_WS_BY_DEV: dict[tuple[int, int, int], torch.Tensor] = {}

def apply_fitq2_shared_mlp(mlp: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    M, D = int(x_2d.shape[0]), int(x_2d.shape[1])
    if M == 0:
        return torch.empty_like(x)
    x_bf = x_2d if (x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous()) else x_2d.to(torch.bfloat16).contiguous()
    gu, dn = mlp.gate_up_proj, mlp.down_proj
    gu_qm, dn_qm = gu.quant_method, dn.quant_method
    H = int(gu_qm.output_size_per_partition) // 2
    fitq2_ops = _load_fitq2_ops()
    dev_idx = x_bf.device.index if x_bf.device.index is not None else torch.cuda.current_device()
    ws_key = (dev_idx, D, H)
    ws = _SHARED_MLP_WS_BY_DEV.get(ws_key)
    if ws is None:
        words = int(fitq2_ops.fitq2_shared_mlp_workspace_size(32, D, H))
        ws = torch.empty((words,), dtype=torch.int32, device=x_bf.device)
        _SHARED_MLP_WS_BY_DEV[ws_key] = ws
    out = torch.empty((M, D), dtype=torch.bfloat16, device=x_bf.device)
    fitq2_ops.fitq2_shared_mlp_a8(
        x_bf,
        gu.fitq2_streams, gu.fitq2_srow, gu.fitq2_sign_in, gu.fitq2_out_signs,
        dn.fitq2_streams, dn.fitq2_srow, dn.fitq2_sign_in, dn.fitq2_out_signs,
        int(gu_qm.code_id), int(dn_qm.code_id),
        int(gu_qm.rot_in), int(gu_qm.rot_out), int(dn_qm.rot_in), int(dn_qm.rot_out),
        int(gu_qm.a8_block_size),
        float(gu_qm.unit), float(gu_qm.centre),
        float(dn_qm.unit), float(dn_qm.centre),
        0.0,  # shared_experts uses unclamped SwiGLU; pass swiglu_limit if configured
        out, ws,
    )
    if getattr(dn, "reduce_results", False) and getattr(dn, "tp_size", 1) > 1:
        from vllm.distributed import tensor_model_parallel_all_reduce
        out = tensor_model_parallel_all_reduce(out)
    if getattr(dn, "bias", None) is not None and not getattr(dn, "skip_bias_add", False):
        out.add_(dn.bias)
    return out.reshape(orig_shape)
```

*(Note: when `shared_experts` is executed alongside routed MoE inside `DeepseekV2MoE`, `down_proj.reduce_results` is `False` so the single TP AllReduce after `routed_out + shared_out` stays unchanged!)*

#### C. High-Occupancy Prefill Dispatch (`Fitq2LinearMethod.apply` + `Fitq2TP2MoEMethod._launch_moe_fused`)

```diff
--- a/serve/dsv41_fitq2_moe.py
+++ b/serve/dsv41_fitq2_moe.py
@@ -983,6 +983,16 @@ class Fitq2TP2MoEMethod(FusedMoEMethodBase):
                 fitq2_ops.fitq2_moe_debug_knob(_KNOB_FORCE_GENERAL, prev)
             return
 
+        # Track 3: dispatch large prefill batches to TR=64 GU (j=0-then-j=1) + 128-out DN
+        # using the exact same LayoutV2 workspace `ws` when the average expert tile load >= 3 rows.
+        m_cur = int(x_slice.shape[0])
+        t_cur = int(ids_slice.shape[1])
+        if (
+            hasattr(fitq2_ops, "fitq2_moe_prefill_a8")
+            and self.a8_block_size == 128
+            and m_cur * t_cur > max(384, 3 * self.num_local_experts)
+        ):
+            fitq2_ops.fitq2_moe_prefill_a8(*call_args)
+            return
         fitq2_ops.fitq2_moe_fused(*call_args)
@@ -1553,10 +1563,21 @@ class Fitq2LinearMethod(LinearMethodBase):
         fitq2_ops = _load_fitq2_ops()
+        use_prefill = (
+            M >= 32
+            and hasattr(fitq2_ops, "fitq2_linear_prefill_a8")
+            and self.a8_block_size == 128
+            and (x_bf.shape[1] % 128) == 0
+        )
         if not self._part_specs:
             out_2d = torch.empty(
                 (M, self.output_size_per_partition), dtype=torch.bfloat16, device=x_bf.device
             )
-            fitq2_ops.fitq2_linear_a8(
+            lin_fn = (
+                fitq2_ops.fitq2_linear_prefill_a8
+                if (use_prefill and (self.output_size_per_partition % 128) == 0 and self.rot_out <= 128)
+                else fitq2_ops.fitq2_linear_a8
+            )
+            lin_fn(
                 x_bf,
                 layer.fitq2_streams,
                 ...
@@ -1574,7 +1595,12 @@ class Fitq2LinearMethod(LinearMethodBase):
             for idx, n_i, cid, ri, ro, a8_bs, unit, centre in self._part_specs:
                 out_i = torch.empty((M, n_i), dtype=torch.bfloat16, device=x_bf.device)
-                fitq2_ops.fitq2_linear_a8(
+                lin_fn = (
+                    fitq2_ops.fitq2_linear_prefill_a8
+                    if (M >= 32 and hasattr(fitq2_ops, "fitq2_linear_prefill_a8") and a8_bs == 128 and (x_bf.shape[1] % 128) == 0 and (n_i % 128) == 0 and ro <= 128)
+                    else fitq2_ops.fitq2_linear_a8
+                )
+                lin_fn(
                     x_bf,
                     getattr(layer, f"fitq2_p{idx}_streams"),
```

---

## 4. Quantitative Performance Projections (`2× A100 80 GB PCIe`, `sm_80`)

All projections below are analytically derived from A100 hardware specs (`124` SMs, `2,367 GB/s` tuned HBM, `624 INT8 TOPS` peak) and calibrated against our measured Round 2b SM80 receipts ([BENCHMARK_SM80_RESULTS.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/BENCHMARK_SM80_RESULTS.md), [KERNEL_ROOFLINE_AUDIT.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/audits/KERNEL_ROOFLINE_AUDIT.md)). These are projections awaiting direct A100 measurement via [test_fitq2_track3_gpu.py](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/tests/test_fitq2_track3_gpu.py).

### 4.1 Decode Latency Savings per Step (`43` Layers, `M = 1..16`)

1. **Kernel A — Batched Grouped `wo_a` (`G = 4, N_g = 1024, K = 4096`):**
   - **Weight traffic/layer:** `12.58 MiB` (`fq6`, `W=48`) or `16.78 MiB` (`plain8`). At `1,350–1,450 GB/s` effective HBM bandwidth (saturated across `4 × 8 × split_k(8) = 256` CTAs on `124` SMs), pure weight-stream floor is **`~8.7–9.3 µs`** (`fq6`) / **`~11.6–12.4 µs`** (`plain8`).
   - **Current `apply_fitq2_grouped_wo_a` (unfused 4-group loop):** `14` launches/layer (`2` transpose/copy + `4 × 3` linear launches; ~`2.5–3.5 µs` launch+barrier overhead per kernel even inside CUDA Graph, plus `8`-tile SM underfill per group) -> **`~48–62 µs/layer`** (`~2.06–2.67 ms/step`).
   - **Track 3 `fitq2_grouped_woa_a8` (single launch, pre-zeroed `ws`):** `1` launch/layer, `0` transposes, `0` HBM `xq` writes -> projected **`~13–17 µs/layer`** (`fq6`) / **`~15–19 µs/layer`** (`plain8`).
   - **Projected Decode Savings (`43` layers):** **`~33–45 µs/layer`** = **`~1.4–1.9 ms/step`** saved (**`3.2–3.8×` faster** than legacy grouped `a8`, cutting `602 -> 43` launches/step while keeping the **`+0.78 GiB/GPU`** VRAM savings of native `a8` over BF16!).

2. **Kernel B — Fused Shared-Expert SwiGLU MLP (`D = 5120, H_local = 1152`, `fq4`):**
   - **Weight traffic/layer (`fq4`, `4 bpw`):** `gate_up` (`2304 × 5120 × 0.5 B = 5.90 MiB`) + `down` (`5120 × 1152 × 0.5 B = 2.95 MiB`) = **`8.85 MiB/layer`** (vs `35.4 MiB/layer` in BF16 = **`~1.14 GiB/GPU`** raw weight reduction, **`~0.72–1.10 GiB/GPU`** net VRAM reclaimed across 43 layers depending on code mix).
   - **HBM floor at `1,350 GB/s`:** `8.85 MiB / 1350 GB/s = 6.55 µs` (`+ ~3–5 µs` for two `grid.sync()` barriers + L2-resident Split-K merge + `aq` quant).
   - **Current unfused `a8` (`7` launches/layer):** **`~46–62 µs/layer`** (`~2.0–2.7 ms/step`).
   - **Current BF16 cuBLAS (`3` launches/layer, `35.4 MiB` HBM):** **`~24–30 µs/layer`** (`~1.03–1.29 ms/step`, HBM floor `15.0 µs` at `2,367 GB/s`).
   - **Track 3 `fitq2_shared_mlp_a8` (single cooperative launch):** projected **`~12–17 µs/layer`** (`~0.52–0.73 ms/step`).
   - **Projected Decode Savings (`43` layers):** **`~1.4–2.0 ms/step`** saved vs unfused `a8` (**`3.0–4.0×` faster**), AND **`~0.4–0.6 ms/step` faster than BF16 cuBLAS** while simultaneously reclaiming **`~0.72–1.10 GiB/GPU` VRAM** for larger KV cache!

### 4.2 Prefill Compute Throughput (`M = 1024..2048`, `2× A100 80 GB PCIe` TP=2)

1. **Kernel C1 — Dense Linear Prefill (`[5120, 5120]` / `[4096, 5120]` / `[2304, 5120]`, `M = 1024..2048`):**
   - **Current `fitq2_linear_fast.cu` (`TR = 32`):** Decodes weights `M / 32 = 32..64×` per matrix and caps at `G = 4` (`~160–220 effective INT8 TOPS`, `~26–35%` of A100's `624 TOPS`).
   - **Track 3 Engine C1-PreDec + `128×96` (`M >= 256`):**
     - One-time `fitq2_predec_to_u8_kernel` on `[5120, 5120]` writes `26.2 MiB` once at `~1,500 GB/s` = **`~17–22 µs`** (amortized to `< 0.01 µs/token` at `M = 2048`!).
     - `linear_prefill_128x96_kernel` (`192t`, `2×3` warp-tile, `4×4` IMMA/warp, `OCC=2`, `43.1 KiB` SMEM, zero decode ALU in K-loop) targets **`~380–470 effective INT8 TOPS`** (`61–75%` of peak, matching TensorFold's SM80 `128×96` regime).
     - **Projected Speedup:** **`1.8–2.4×`** on dense projections at `M = 1024..2048` (and **`1.4–1.7×`** on `M = 64..192` via Engine C1-Direct `TR = 64`).

2. **Kernel C2 — MoE Prefill (`D = 5120, I_loc = 1152, top_k = 6, E_loc = 384`, `M = 1024..2048`):**
   - At `M = 1024`, average active tokens/expert is `1024 × 6 / 384 = 16.0` (skewed heavy experts hit `32–64+`); at `M = 2048`, average is `32.0` (heavy experts hit `64–128+`).
   - **Current `fitq2_fast.cu` (`TR = 32`):** Caps tiles at `32` rows (`G = 4`), forcing `2×` weight reads on `33..64`-token experts and running `DN` at `256` rows (`j ∈ {0,1}`).
   - **Track 3 `fitq2_moe_prefill_a8` (`TR = 64`):**
     - `GU` (`j=0`-then-`j=1`, `G_MAX ∈ {1, 4, 8}`, SMEM-staged scales/sums): **`+32–46%`** throughput on `33..64+`-row expert tiles (matches [KERNEL_ROOFLINE_AUDIT.md](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/docs/audits/KERNEL_ROOFLINE_AUDIT.md) §Executive Summary #5).
     - `DN` (`128`-row `by_block`, `2×` fewer `ldmatrix`, `2×` smaller weight ring, full `NST = 3` pipelining even for `plain8`): **`+55–80%`** `DN` throughput on `33..64+`-row tiles.
     - **Combined MoE Prefill Speedup:** **`1.35–1.55×`** at `M = 1024..2048` (`~1.2–1.3×` at `M = 512` where fewer experts exceed 32 tokens).

3. **Projected End-to-End Prefill `tok/s` (`2× A100 80 GB PCIe`, TP=2, `M = 2048` chunked prefill):**
   - Weight-compute breakdown per layer at `M = 2048` (excluding FlashMLA attention which scales quadratically with context length):
     - Routed MoE (`~48–55%` of linear/FFN time): `1.35–1.55×` faster (Kernel C2).
     - Dense projections (`q/kv/o`, `wo_a`, `shared_experts`, `~30–35%` of linear/FFN time): `1.8–2.3×` faster (Kernels C1 + A + B).
     - Attention + norms + TP AllReduce (`~15–20%` at `2k–4k` prompt length): unchanged.
   - **Net End-to-End Prefill Speedup (short-to-medium prompts `2k–8k`):** **`~1.35–1.55×`** higher prefill `tok/s` (e.g., lifting a `~3,500–4,500 tok/s` baseline to **`~4,800–6,800 tok/s`** on `2× A100` TP=2; at very long `32k+` contexts where attention dominates, net gain moderates proportionally to the FFN+projection share).

---

## 5. Verification Status & Remote GPU Runbook

### Local Verification (Completed on macOS Worktree — No GPU / No SSH)
| Check | Status | Notes |
|---|---|---|
| Static C++/CUDA bracket, PTX `asm volatile` operand, 15-code `switch` exhaustiveness, and struct/layout audit of [fitq2_grouped_woa_and_prefill.cu](file:///Users/alex/development/worktrees/fitq2-sm80-20261226/csrc_v2/fitq2_grouped_woa_and_prefill.cu) | **PASS** | All `11` PTX `asm` blocks verified (`0` operand mismatches), all `8` code switches cover `0..14` + `default`, zero `--use_fast_math`, zero placeholder stubs, `M`-invariant `WoaLayout` verified. |
| `python3 -m py_compile tests/test_fitq2_track3_gpu.py` | **PASS** | Clean bytecode compile. |
| `python3 tests/test_fitq2_track3_gpu.py --cpu-check` | **PASS** | All `16` FITQ 2.0 code tables and helper invariants verified. |
| Remote `nvcc -arch=sm_80` build & A100 GPU parity/benchmark | **PENDING** | Intentionally not run by Track 3 worker (strict local-only constraint). |

### Remote Build & GPU Validation Commands (For Integrator on `ubuntuserver.local`)

After applying the `module_v2.cpp` and `build_v2.py` diffs above:

```bash
# 1. Build _fitq2_C.so inside throwaway CPU-only container on ubuntuserver.local
#    (inspect --ptxas-options=-v output: verify 0 inner-loop stack spills and OCC=2/3 targets!)
python3 tools/build_v2.py --remote \
  --out /tmp/_fitq2_C_track3.so \
  --remote-out /home/alex/work/fitq2-build/_fitq2_C_track3.so \
  --arch 8.0 --jobs 4

# 2. Run Track 3 GPU parity + CUDA Graph + microbenchmark suite on A100 (single GPU)
#    Verifies max_abs_diff <= 1e-2 (BF16), 0 NaNs, CUDA Graph 5x replay, and prints us/speedup table
python3 tests/test_fitq2_track3_gpu.py \
  --so /path/to/_fitq2_C_track3.so \
  --bench \
  --json-out /tmp/track3_sm80_results.json

# 3. Regression-check existing conformance suite
python3 tests/test_fitq2_real_and_linear.py --so /path/to/_fitq2_C_track3.so
python3 tests/test_fitq2_win3_gpu.py --so /path/to/_fitq2_C_track3.so
```

### Key `ptxas` Metrics to Inspect on First Compile
- `linear_prefill_128x96_kernel`: expect `<= 168` regs/thread (`OCC=2`, `192t`), `0` stack bytes, `44,160 B` static SMEM.
- `grouped_woa_decode_packed_kernel<8, 4, 1, 3>` / `<16, 3, 2, 2>`: expect `<= 80` / `<= 128` regs/thread, `0` stack bytes in K-loop.
- `shared_mlp_coop_kernel<8|16|32, 3, 1|2|4, 2>`: expect `<= 128` regs/thread (`OCC=2`, `248` max resident CTAs on `124` SMs), `0` stack bytes in K-loop.
- `moe_pre_gu_tr64_kernel` / `moe_pre_dn_tr64_128_kernel`: expect `<= 128` regs/thread (`OCC=2`), `0` K-loop spills (same outer-unit metadata tolerance as existing `TR=32`), dynamic SMEM `<= 51,072 B` (GU) / `<= 39,296 B` (DN).
