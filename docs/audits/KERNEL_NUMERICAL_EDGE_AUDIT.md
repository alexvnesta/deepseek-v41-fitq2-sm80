# FITQ 2.0 CUDA C++ Numerical Precision, Bit-Exactness, Memory Safety & Edge-Case Audit

**Scope (read-only line-by-line audit against `ref/fitq2/FORMAT.md`):**
- `ref/fitq2/FORMAT.md` (normative specification, container v2, unified 15-code `fq` ladder + `plain8`, block-128 dynamic A8)
- `csrc_v2/fitq2_codec.h` (383 lines)
- `csrc_v2/fitq2_common.h` (201 lines)
- `csrc_v2/fitq2_fast.cu` (1,433 lines — SM80 MoE fast path)
- `csrc_v2/fitq2_linear_fast.cu` (1,136 lines — SM80 linear fast path, 15 packed codes + `plain8`)
- `csrc_v2/fitq2_ref_ops.cu` (1,270 lines — reference/general kernels & Torch dispatch)
- `csrc_v2/module_v2.cpp` (81 lines — `TORCH_LIBRARY` bindings)
- Cross-checked build flags (`tools/build_v2.py`) and loader/caller ABI (`serve/fitq2_loader.py`, `serve/dsv41_fitq2_moe.py`).

**Severity Definitions:**
- **P0**: Concrete bug, crash, data race, or silent data corruption.
- **P1**: Edge-case hazard at large `M`, unusual shapes/rotations, non-default alignment/units, or extreme floating-point values.
- **P2**: Hardening, API cleanliness, or minor spec/precision tradeoff.

---

## Executive Summary

| Severity | Count | Key Themes |
|---|---:|---|
| **P0** | **5** | SM80 split-K L1-coherence/acquire data race (`fitq2_fast.cu`); `plain8` MoE experts silently return uninitialized garbage on fast path; SwiGLU `fminf`/`fmaxf` clamping swallows `NaN` in both fast and general paths; `K == 0` `SIGFPE` divide-by-zero before `TORCH_CHECK` in `fitq2_linear_a8`; workspace `r2` under-allocation crashes `run_general_v2` whenever `dn_rot_out > 128` at moderate/large `M`. |
| **P1** | **9** | 32-bit signed overflow / `uint32_t` wrap in `offA_g0`/`offB_g0` (`fitq2_fast.cu`); `DN` int16 epilogue `32767.0f / m` overflows to `+Inf` for normal `0 < m < 9.63e-35f`; `plain8` `uint8` unaligned `uint32_t*` dereference in `fitq2_linear_a8` fallback; unchecked 16 B alignment of per-expert `expert_meta[e, 2..3]` for `cp.async.16`; missing same-device checks across all CUDA tensor arguments; dynamic SMEM limit crash on whole-token A8 (`a8_block_size <= 0`) or huge `rot_in`/`rot_out`; systematic 1-ULP scale error for `dn_rot_in in {256, 1024, 4096}` on fast path; hardcoded default `unit` in `fitq2_moe_fused` ABI vs `FORMAT.md`; `gridDim.y` 65535 overflow in `fitq2_linear_fast.cu` at `M > 2,097,120`. |
| **P2** | **8** | `Kl > 65535` `gridDim.y` & `INT_MAX` narrowing guards; non-atomic `knobs_v2()[kKnobLastPath]` shared across linear & MoE; `fitq2_code_words` 32-bit truncation; FP32 `unit * s_row` subnormal loss & accumulator dynamic range vs FP64; missing non-empty buffer checks for `gu_srow`/`dn_srow`/`streams`; wave-dependent split-K rounding; `swiglu_limit = NaN` silent disable; internal `split_k > nb_K` & `G` parity assertions. |

**Core math invariants mechanically verified clean (0 errors):**
- All 15 packed codes' constants (`W`, `V`, `L`, `kS_c`, `f_bits`, `sc`, `delta`, `mode`, `Wc`, `c2`, `centre`, `unit_bits`, `K0`, `K1`), bit-exact `decode_quad_alu` / `lin_decode_quad` / `ROTL` fine-scaling masks vs `FORMAT.md` §2.1 & `check_spec_20.py`, and `kDivHalfW` reciprocal division across all 15 codes and all `wv < 16*W`.
- Zero-`I2F` magic bias (`0x4B400000`) exactness across all 15 packed codes (`max |v| = 3,722,624 < 2^22 = 4,194,304` on `fq5`, even if `a = -128` -> `3,751,936 < 2^22`) AND `plain8` (`max |v| = 2,080,768 < 2^22`, or `2,097,152` at `a = -128`).
- `cp.async` ring pipeline (`NST = 3, 4`, including `b_cnt = 1` empty commits), `cp16_full` padded-row `rs = 0` safety, `hdr[0] == 0` empty-routing safety, `make_layout_v2` monotonicity in `R`, `plain8` XOR-swizzled `ldmatrix.x4` layout, and `nvcc 13.2` C++20 / no-`--use_fast_math` compliance.

---

## P0 Findings (Bug / Crash / Data Corruption)

### [P0-1] Split-K Merge Data Race & Missing Acquire / L1-Cache Bypass on SM80
- **Location:** `csrc_v2/fitq2_fast.cu:947-972`
- **Code:**
  ```cpp
  float4* mine = reinterpret_cast<float4*>(p.parts + (int64_t(ub) * S + s) * kPartInts + tid * 8);
  mine[0] = make_float4(facc[0][0][0], facc[0][0][1], facc[0][0][2], facc[0][0][3]);
  mine[1] = make_float4(facc[1][0][0], facc[1][0][1], facc[1][0][2], facc[1][0][3]);
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const bool last = (atomicAdd(p.kcnt + ub, 1) == S - 1);
    if (last) p.kcnt[ub] = 0;
    flag[0] = last ? 1 : 0;
  }
  __syncthreads();
  if (!flag[0]) return;
  ...
  for (int o = 0; o < S; ++o) {
    const float4* oth = reinterpret_cast<const float4*>(p.parts + (int64_t(ub) * S + o) * kPartInts + tid * 8);
    const float4 x0 = oth[0], x1 = oth[1];
  ```
- **Failure Mode:**
  1. **PTX memory-model data race (missing consumer acquire):** `atomicAdd` compiles to relaxed `atom.global.add.s32` (not `.acq_rel.gpu`), and there is **no acquire fence** (`fence.acq_rel.gpu` / `membar.gl` / `ld.acquire.gpu`) on the winning CTA before reading `oth[0], oth[1]`. Under PTX ISA §8.3, weak `ld.global.v4.f32` loads from another CTA without an acquire synchronization chain form a formal data race.
  2. **Non-coherent SM80 L1 cache stale reads:** Plain `oth[0], oth[1]` compiles to L1-cached `LDG.E.128` (`.ca`). On Ampere (SM80), per-SM L1 data caches are **not coherent across SMs**. Because `p.parts` slots `(ub*S + 0 .. ub*S + S - 1)` are contiguous (allowing hardware L1 prefetching across split slots while a CTA runs at `OCC = 3`) and because CUDA Graph replay / `kKnobDup` / multi-layer workspace reuse repeatedly access the exact same `p.parts` virtual addresses, the last-arriving CTA can silently read stale L1 lines instead of other splits' L2 writes.
  3. **Mixed atomic / non-atomic write on `p.kcnt[ub]`:** Line 954 resets `p.kcnt[ub] = 0` with a plain non-atomic store after `atomicAdd` on the same address (C++/CUDA memory-model UB).
- **Note:** `csrc_v2/fitq2_linear_fast.cu` is **not** affected because it uses a two-kernel split-K (`linear_packed_kernel`/`linear_plain8_kernel` followed by `linear_split_epilogue_kernel` across a grid boundary).
- **Minimal Patch:**
  1. Add small PTX helpers in `fitq2_fast.cu`:
     ```cpp
     __device__ __forceinline__ int atomic_add_acq_rel_gpu(int* addr, int val) {
       int old;
       asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
       return old;
     }
     __device__ __forceinline__ float4 ldg_cg_f4(const float4* ptr) {
       float4 v;
       asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                    : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
       return v;
     }
     ```
  2. In `run_unit` lines 950–963: keep `__threadfence(); __syncthreads();` before `tid == 0`, replace `atomicAdd(p.kcnt + ub, 1)` with `atomic_add_acq_rel_gpu(p.kcnt + ub, 1)`, replace `p.kcnt[ub] = 0` with `atomicExch(p.kcnt + ub, 0)` (or `st.relaxed.gpu.global.s32`), and replace `oth[0], oth[1]` with `ldg_cg_f4(oth + 0), ldg_cg_f4(oth + 1)`.

---

### [P0-2] `plain8` (`code_id == 15`) MoE Experts Silently Produce Uninitialized Garbage on Fast Path
- **Location:** `csrc_v2/fitq2_fast.cu:782-783, 1260-1279`; `csrc_v2/fitq2_ref_ops.cu:471-473, 1263-1269`
- **Code:**
  ```cpp
  // csrc_v2/fitq2_fast.cu:782-783
  const int code = int(em[GU ? 0 : 1]);
  if (code < 0 || code >= kNumPackedCodes) return;
  ```
- **Failure Mode:**
  - Both `serve/fitq2_loader.py:2259-2260, 2451, 2501` and `csrc_v2/fitq2_ref_ops.cu:471` (`moe_gemm_a8_kernel`) explicitly support `plain8` (`code_id == 15`) routed MoE experts (homogeneous or mixed with `fq0p5..fq6`) via `expert_meta`, and `serve/dsv41_fitq2_moe.py:677` calls `fitq2_moe_fused` directly without setting `kKnobForceGeneral`.
  - Because `expert_meta` lives in device memory, `fast2_supported(c)` cannot inspect expert code IDs and returns `true` for any shape satisfying the fast-path dimension/rotation predicates.
  - Inside `run_unit`, `code == 15 >= kNumPackedCodes` triggers an early `return;` **without writing `p.ar`, `p.y`, or `p.yscale`**. Subsequent `quant_kernel` and `combine_kernel` stages read **uninitialized workspace garbage** (stale data from earlier layers/steps in `ws`) for every token routed to a `plain8` expert — silent numerical corruption.
  - Similarly, invalid code IDs (`< 0` or `> 15`) silently skip writing output buffers in both `fitq2_fast.cu:783` and `fitq2_ref_ops.cu:473`.
- **Minimal Patch:**
  - **Short-term (ABI-preserving):** Add a host-side check/flag (e.g., `serve/dsv41_fitq2_moe.py` forces general path or passes a host flag when `15 in gu_codes_set or 15 in dn_codes_set`), OR add a `case 15:` `plain8` path to `fitq2_fast.cu` (note: `fitq2_linear_fast.cu:776-951` already implements SM80 `mma_u8s8` + `0x4B400000` magic bias for `plain8`!).
  - **Defense in depth:** If `code < 0 || code >= kNumPackedCodes` is ever hit in `fitq2_fast.cu:783`, trap (`__trap();`) rather than silently corrupting workspace outputs.

---

### [P0-3] SwiGLU Clamping (`swiglu_limit > 0`) Silently Swallows `NaN` in Both Fast and General MoE Paths
- **Location:** `csrc_v2/fitq2_fast.cu:1041-1044`; `csrc_v2/fitq2_ref_ops.cu:685-688`
- **Code:**
  ```cpp
  // fitq2_fast.cu:1041-1044 (and identical in fitq2_ref_ops.cu:685-688)
  if (p.limit > 0.f) {
    gg = fminf(gg, p.limit);
    uu = fminf(fmaxf(uu, -p.limit), p.limit);
  }
  ```
- **Failure Mode:**
  - IEEE-754 / CUDA `fminf(NaN, y)` and `fmaxf(NaN, y)` have `minNum`/`maxNum` semantics: when `y` is finite (`±limit`), `fminf(NaN, limit)` returns **`limit`** and `fminf(fmaxf(NaN, -limit), limit)` returns **`-limit`**.
  - Both kernels carefully propagate `NaN`/`Inf` through `warp_quant_block128` (`nf += v * 0.f`) and `quantize_chunk_a8`, **only for SwiGLU clamping to completely erase every `NaN`** whenever `swiglu_limit > 0`, turning corrupt `NaN` activations into finite `silu(limit) * (-limit)`!
  - This also violates PyTorch `torch.clamp` semantics (which preserves `NaN`).
- **Minimal Patch:** Replace `fminf`/`fmaxf` with NaN-preserving comparisons (compiles to branchless `FSETP` + `SEL`):
  ```cpp
  if (p.limit > 0.f) {
    if (gg > p.limit) gg = p.limit;
    if (uu < -p.limit) uu = -p.limit;
    if (uu > p.limit) uu = p.limit;
  }
  ```
  Verified behavior: `NaN` stays `NaN`; `gg = +Inf -> limit`, `gg = -Inf -> -Inf`; `uu = ±Inf -> ±limit`.

---

### [P0-4] Integer Divide-by-Zero (`SIGFPE`) in `fitq2_linear_a8` Before `TORCH_CHECK` When `K == 0`
- **Location:** `csrc_v2/fitq2_ref_ops.cu:921-925`
- **Code:**
  ```cpp
  const int64_t K = x.size(x.dim() - 1);
  const int64_t N = out.size(out.dim() - 1);
  const int64_t M = x.numel() / K;
  TORCH_CHECK(N >= 16 && K >= 16 && N % 16 == 0 && K % 16 == 0,
              "_fitq2_C: N and K must be positive multiples of 16, got N=", N, " K=", K);
  ```
- **Failure Mode:** Passing a tensor with trailing dimension `K == 0` (e.g. `torch.empty(4, 0, device="cuda")`) executes `x.numel() / 0` one line before the `K >= 16` check, crashing the host process with `SIGFPE` instead of raising a PyTorch exception.
- **Minimal Patch:** Move `TORCH_CHECK(N >= 16 && K >= 16 ...)` immediately above `const int64_t M = x.numel() / K;`.

---

### [P0-5] Workspace `r2` Under-Allocation Crashes `run_general_v2` When `dn_rot_out > 128`
- **Location:** `csrc_v2/fitq2_common.h:65-70, 130-165`; `csrc_v2/fitq2_ref_ops.cu:837-839`
- **Code:**
  ```cpp
  // fitq2_common.h:160
  const int64_t ybytes = (A * 512 > kPassBytesV2) ? (A * 512) : std::min(A * D * 4, kPassBytesV2);
  // fitq2_ref_ops.cu:837-839
  const int64_t prow = fitq2::down_rows_per_pass_f32(MT, D, dn_rot_inline ? kRows : c.dn_rot_out);
  const int64_t r2_bytes = (L.words - L.r2) * 4;
  TORCH_CHECK(int64_t(MT) * prow * 4 <= r2_bytes, "_fitq2_C: down pass buffer exceeds workspace r2");
  ```
- **Failure Mode:**
  - `fast2_supported` rejects `dn_rot_out > 128` (`fitq2_fast.cu:1268`), so every checkpoint with `dn_rot_out in {256, 512, 1024, 2048, 4096}` unconditionally executes `run_general_v2`.
  - `down_rows_per_pass_f32` enforces `prow >= dn_rot_out`, requiring at least `MT * dn_rot_out * 4` bytes in `r2`.
  - However, `make_layout_v2` does not take `dn_rot_out` and only guarantees `ybytes >= A * 512` (`128` FP32 columns per routed slot). Whenever `A * dn_rot_out * 4 > max(64 MiB, A * I * 4, hbytes)`, `run_general_v2` **crashes immediately at `TORCH_CHECK`**, even at moderate prefill:
    - `M=2048, T=8 (A=16,384), D=4096, I=512, dn_rot_out=4096`: needs `256.0 MiB`, `r2` has `64.0 MiB` -> **CRASH**
    - `M=4096, T=8 (A=32,768), D=2048, I=256, dn_rot_out=1024`: needs `128.0 MiB`, `r2` has `64.0 MiB` -> **CRASH**
    - `M=8192, T=8 (A=65,536), D=4096, I=256, dn_rot_out=512`: needs `128.0 MiB`, `r2` has `64.0 MiB` -> **CRASH**
    - `M=16384, T=8 (A=131,072), D=4096, I=128, dn_rot_out=256`: needs `128.0 MiB`, `r2` has `80.0 MiB` -> **CRASH**
- **Minimal Patch (ABI-preserving, zero extra VRAM):** In `run_general_v2` Stage 4 (`fitq2_ref_ops.cu:835-855`), if `int64_t(MT) * prow * 4 > r2_bytes`, chunk Stage 4 over routed slots or allocate/cap `prow` alongside a slot-pass fallback (e.g., accumulate into `out` across slot chunks, OR add `dn_rot_out` to `fitq2_moe_workspace_size` if breaking ABI is acceptable). Note: for `dn_rot_out <= 128`, `A * 128 * 4 == A * 512 <= ybytes`, so `dn_rot_out <= 128` never triggers this crash.

---

## P1 Findings (Large-M / Unusual-Shape / Extreme-Input Hazards)

### [P1-1] 32-Bit Signed Overflow & `uint32_t` Wrap in `offA_g0` / `offB_g0` During Prefill Tail Tiles
- **Location:** `csrc_v2/fitq2_fast.cu:440-441, 689-690, 918-919, 1113`
- **Code:**
  ```cpp
  // fitq2_fast.cu:918-919
  const int idxA = GU ? (p.sorted[first + rsA] / p.T) : (first + rsA);
  const int idxB = GU ? (p.sorted[first + rsB] / p.T) : (first + rsB);
  st.offA_g0 = uint32_t(idxA * nb_K + b_lo);
  st.offB_g0 = uint32_t(idxB * nb_K + b_lo);
  ```
- **Analysis:**
  - Although `G == 1` is primarily used in decode (`TR == 8`), **prefill (`TR == 32`) also dispatches to `G == 1`** at `fitq2_fast.cu:1113` (`if (g_req <= 1) run_unit<GU, TR, NST, 1>(...)`) for every expert with `1..8` tokens and every expert whose final 32-row tile has `cnt[e] % 32 in 1..8` (~25% of all active experts).
  - For down GEMM (`GU == false`), `idxA` ranges up to `A - 1 = M * T - 1` and `nb_K = I / 128`.
  - `idxA * nb_K` is evaluated in **signed 32-bit `int`** (UB at `A * nb_K >= 2^31`) and stored in `uint32_t` (wraps mod `2^32` at `A * nb_K >= 2^32`), whereas `fitq2_moe_fused` allows `A = M * T < 2^30` (`fitq2_ref_ops.cu:1178`).
  - Concrete trigger within allowed ABI bounds: `M = 65536, T = 64` (`kMaxTopK = 64`), `I = 65536` (`nb_K = 512`) -> `A * nb_K = 2^31` (signed overflow); or any `A > 2^28` with `I >= 2048` -> wraps `uint32_t` and reads wrong scales/sums from `as`/`asum`!
  - Note: DeepSeek-scale `M = 65536, T = 8, I = 2048..16384` gives `A * nb_K <= 67.1M << 2^31` (safe today), and `fitq2_linear_fast.cu:732-733, 845-846` is safe because `G == 1` only runs for `M <= 8`.
- **Minimal Patch (0 extra registers in `gemm_kernel`):**
  1. Guard in `fast2_supported(c)`: `if (int64_t(c.M) * c.T * (std::max(c.D, c.I) >> 7) >= (int64_t(1) << 31)) return false;`
  2. Eliminate signed-int UB at lines 918–919: `st.offA_g0 = static_cast<uint32_t>(int64_t(idxA) * nb_K + b_lo);`.

---

### [P1-2] `DN` Int16 Epilogue `32767.0f / m` Overflows to `+Inf` for Small Normal Blocks (`0 < m < 9.63e-35f`)
- **Location:** `csrc_v2/fitq2_fast.cu:1071-1077`
- **Code:**
  ```cpp
  const float qs = m > 0.f ? 32767.0f / m : 0.0f;
  int q[4];
  for (int i = 0; i < 4; ++i) q[i] = max(-32767, min(32767, __float2int_rn(v[i] * qs)));
  ...
  if (lane == 0) p.yscale[yp * (p.D >> 7) + 2 * blk + hf] = m / 32767.0f + nf;
  ```
- **Analysis:**
  - Unlike `warp_quant_block128` (which floors `amax` at `1e-8f`), the `DN` int16 block-128 quantizer only checks `m > 0.f`.
  - For any normal FP32 block max in `0 < m < 32767.0f / FLT_MAX ≈ 9.63e-35f` (>3 orders of magnitude above `FLT_MIN = 1.175e-38f`, reachable when `s_row` is near `FORMAT.md`'s `2^-126` lower bound or on near-zero activations), `qs = 32767.0f / m` overflows to **`+Inf`**, while `m / 32767.0f` remains a non-zero subnormal down to `1.4e-45f`.
  - Consequently, every zero channel computes `0.0f * (+Inf) = NaN -> __float2int_rn(NaN)`, and every tiny non-zero channel slams to `±32767` (distorting relative values by up to 32,767×).
- **Minimal Patch:** Replace `m > 0.f` with `m > 1e-33f` (since `32767.0f / 1e-33f = 3.28e37f < FLT_MAX` and `1e-33f` is well below the `bf16` subnormal scale `~9.2e-41` after combining).

---

### [P1-3] Unchecked 4-Byte Alignment on `plain8` `uint8` `streams` in `fitq2_linear_a8` General Path
- **Location:** `csrc_v2/fitq2_ref_ops.cu:326-327, 946-953`
- **Code:**
  ```cpp
  qa = static_cast<int>(*reinterpret_cast<const uint32_t*>(streams_u8 + off_a) ^ 0x80808080u);
  ```
- **Analysis:** `fitq2_linear_a8` accepts `streams.scalar_type() == at::kByte` (`uint8`) without checking 4-byte pointer alignment. If a caller passes a contiguous `uint8` slice with `uintptr_t(ptr) % 4 != 0`, `linear_fast2_supported` rejects it (checks `% 16 == 0`), falling back to `linear_gemm_a8_kernel`, which dereferences an unaligned `uint32_t*` and crashes with `cudaErrorMisalignedAddress`.
- **Minimal Patch:** Either `TORCH_CHECK((reinterpret_cast<uintptr_t>(streams.data_ptr()) & 3u) == 0u, ...)` in `fitq2_linear_a8`, or assemble `qa`/`qb` from 4 byte loads in `linear_gemm_a8_kernel` when unaligned.

---

### [P1-4] Unchecked 16-Byte Alignment of Per-Expert `expert_meta[e, 2..3]` Stream Offsets for `cp.async.16`
- **Location:** `csrc_v2/fitq2_fast.cu:785, 825-844, 1277-1278`
- **Analysis:** `fast2_supported` checks 16-byte alignment of the base pointers `gu_streams` and `dn_streams`, and all intra-expert tile offsets are provably multiples of 64 bytes (`D % 256 == 0`, `I % 128 == 0`, `W` even). However, `streams_e = streams + em[2/3]` adds device-side `u32` word offsets `em[2]`/`em[3]` that are **neither validated nor documented in `fitq2_common.h`** as requiring 4-word (`16 B`) alignment. Any caller packing `expert_meta` with an offset where `em[2] % 4 != 0` or `em[3] % 4 != 0` will trigger `cudaErrorMisalignedAddress` in `cp16_full` (`cp.async.cg ... 16`). (Note: `serve/fitq2_loader.py` currently aligns via `FITQ2_STREAM_WORD_ALIGN`.)
- **Minimal Patch:** Document the mandatory `em[2] % 4 == 0 && em[3] % 4 == 0` invariant explicitly in `fitq2_common.h` and `test_fitq2_conformance.py` ABI contracts.

---

### [P1-5] Missing Same-Device Validation Across CUDA Tensor Arguments
- **Location:** `csrc_v2/fitq2_ref_ops.cu:911-971` (`fitq2_linear_a8`), `csrc_v2/fitq2_ref_ops.cu:1129-1219` (`fitq2_moe_fused`)
- **Analysis:** Both ops verify `.is_cuda()` on every input tensor, but **never verify `t.device() == x.device()`**. Under multi-GPU TP/EP serving, passing a weight, sign, metadata, output, or workspace tensor residing on another CUDA device silently launches a kernel that dereferences a peer/invalid pointer, crashing with `cudaErrorIllegalAddress`.
- **Minimal Patch:** Add a helper `check_same_device(x, t, name)` checking `t.device() == x.device()` on every required CUDA tensor argument in both `fitq2_linear_a8` and `fitq2_moe_fused`.

---

### [P1-6] Dynamic Shared Memory Exceeds Hardware Limit on Whole-Token A8 (`a8_block_size <= 0`) or Huge Rotations
- **Location:** `csrc_v2/fitq2_ref_ops.cu:736-740, 801, 812-813, 836, 1021-1026, 1054-1059, 1087-1092`
- **Analysis:** `quant_rot_in_a8_kernel`, `act_rot_q_v2_kernel`, `inv_rot_out_kernel`, and `moe_inv_rot_inplace_kernel` stage `chunk = max(rot, b_a8)` `float`s in dynamic SMEM (`4 * chunk` B, plus `384` B static SMEM in quant kernels).
  - Under `FORMAT.md` §4, `meta.a8_block_size = null` (`a8_block_size <= 0`) selects whole-token A8 (`b_a8 = K`), which `TORCH_CHECK` explicitly accepts.
  - On SM80 (A100, 163 KiB max opt-in dynamic SMEM), any `K > 41,600` (or `K > 24,576` on SM86/SM89 99 KiB) with `a8_block_size <= 0` — or `rot_in`/`rot_out > 41,600` — causes `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, smem)` to fail with `cudaErrorInvalidValue`.
- **Minimal Patch:** Query `cudaDevAttrMaxSharedMemoryPerBlockOptin` once per device and fail with a clear `TORCH_CHECK` message when `smem` exceeds device capacity; optionally implement a streaming two-pass global reduction for `a8_block_size <= 0` when `chunk * 4 > max_smem`.

---

### [P1-7] Systematic 1-ULP Scale Error & Double Rounding for `dn_rot_in in {256, 1024, 4096}` on MoE Fast Path
- **Location:** `csrc_v2/fitq2_fast.cu:1000-1001, 1052, 1155`
- **Code:**
  ```cpp
  // GU epilogue (fitq2_fast.cu:1000-1001, 1052):
  rin = min(128, p.dn_rot_in);
  rsi = dscale(rin);
  *reinterpret_cast<float4*>(p.ar + ...) = make_float4(av[0] * rsi, ...);
  // quant_kernel (fitq2_fast.cu:1155):
  pre = dscale(p.dn_rot_in / 128);
  ```
- **Analysis:** When `dn_rot_in > 128`, the fast path scales twice: first by `dscale(128) = 2^-3 * float(1/sqrt(2))`, then by `dscale(dn_rot_in / 128)`. For every even power of two `dn_rot_in in {256, 1024, 4096}`, `dn_rot_in / 128` is an odd power of two, multiplying two rounded `float(1/sqrt(2)) = 0x3F3504F3` values:
  - `dn_rot_in = 256`: `dscale(128) * dscale(2) = 0x3D7FFFFF` vs exact `0.0625f = 0x3D800000` (**-1 ULP**)
  - `dn_rot_in = 1024`: `dscale(128) * dscale(8) = 0x3CFFFFFF` vs exact `0.03125f = 0x3D000000` (**-1 ULP**)
  - `dn_rot_in = 4096`: `dscale(128) * dscale(32) = 0x3C7FFFFF` vs exact `0x3C800000` (**-1 ULP**)
  - This introduces a systematic 1-ULP scale bias plus an extra FP32 rounding before block-128 A8 quantization, diverging from `FORMAT.md` §4 and `fitq2_ref_ops.cu` (note: `rot_a8_block` at `fitq2_fast.cu:285-315` already avoids this by scaling once after the full FWHT!).
- **Minimal Patch (2 lines):**
  - `fitq2_fast.cu:1001`: `rsi = (p.dn_rot_in <= 128) ? dscale(rin) : 1.0f;`
  - `fitq2_fast.cu:1155`: `pre = dscale(p.dn_rot_in);`

---

### [P1-8] `fitq2_moe_fused` ABI Hardcodes Informative Default `unit` Instead of Stored Manifest `unit`
- **Location:** `ref/fitq2/FORMAT.md` §1.2 item 10 & §2; `csrc_v2/fitq2_common.h:88-90`; `csrc_v2/fitq2_fast.cu:977`; `csrc_v2/fitq2_ref_ops.cu:485`
- **Analysis:** `FORMAT.md` §2 normatively specifies: *"The `unit` column above is informative (the converter's canonical default for each code): decoders MUST ALWAYS decode using the stored FP32 `unit` from each tensor's manifest record."*
  - `fitq2_linear_a8` complies fully (explicit `unit` parameter).
  - `fitq2_moe_fused`'s `expert_meta[Kl, 6]` has no `unit` column; both `fitq2_fast.cu:977` (`kUnitBits[code]`) and `fitq2_ref_ops.cu:485` (`code_unit(code)`) hardcode the default `unit`.
  - While `serve/fitq2_loader.py:2271-2279` works around this by pre-multiplying `s_row` by `float32(rec_unit / default_unit)`, that introduces 1–2 ULP rounding error relative to `s_row * rec_unit` and can subnormal/underflow `s_row` near `FORMAT.md`'s `2^-126` floor when `rec_unit < default_unit`.
- **Minimal Patch:** Document this loader-pre-scaling ABI contract explicitly in `fitq2_common.h`, or add optional per-expert `gu_unit`/`dn_unit` FP32 tensors (or columns in `expert_meta`) in a future ABI revision for bit-exact custom-unit conformance.

---

### [P1-9] `gridDim.y` Exceeds CUDA 65,535 Limit in `fitq2_linear_fast.cu` for `M > 2,097,120`
- **Location:** `csrc_v2/fitq2_linear_fast.cu:1032-1047, 1100`
- **Code:**
  ```cpp
  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
  ```
- **Analysis:** CUDA hardware limits `gridDim.y <= 65535` (whereas `gridDim.x <= 2^31 - 1`). Placing `m_tiles = (M + 31) / 32` in `gridDim.y` causes `cudaErrorInvalidConfiguration` when `M > 2,097,120`, and `linear_fast2_supported` does not guard `m_tiles <= 65535` (or `n_tiles <= 65535` if swapped). (`egrid.y = (M + 7) / 8` at line 1115 is bounded in practice because `S > 1` requires `m_tiles * n_tiles < sms`.)
- **Minimal Patch:** Add `if ((c.M + 31) / 32 > 65535) return false;` in `linear_fast2_supported` (or swap `m_tiles` into `gridDim.x` and guard `n_tiles <= 65535`).

---

## P2 Findings (Hardening / Cleanliness / Spec Notes)

1. **[P2-1] Unchecked `Kl <= 65535` (`gridDim.y`) & `INT_MAX` Narrowing in Host Dispatch (`csrc_v2/fitq2_ref_ops.cu:807, 993-995, 1245-1255`):**
   - `run_general_v2` launches `gridDim.y = min(Kl, MT)` without checking `Kl <= 65535`.
   - `fitq2_linear_a8` narrows `M, N, K` to `int` and `fitq2_moe_fused` narrows `D, I, E, Kl` to `int` without `<= INT_MAX` guards (`M * T < 2^30` already guards `M, T` in MoE).
   - **Patch:** Add `TORCH_CHECK(Kl <= 65535)` (for general path) and `<= INT_MAX` checks on narrowed dimensions.

2. **[P2-2] Non-Atomic Global `knobs_v2()[kKnobLastPath]` Shared by Linear and MoE Ops (`csrc_v2/fitq2_ref_ops.cu:868, 1040, 1044, 1264, 1268`):**
   - Concurrent host threads (e.g., multi-GPU thread-per-rank inference) have a C++ data race writing `knobs_v2()[kKnobLastPath]`, and calling `fitq2_linear_a8` overwrites the last-path diagnostic recorded by `fitq2_moe_fused`.
   - **Patch:** Make `knobs_v2()` elements `std::atomic<int>` (relaxed load/store) or add a dedicated linear last-path knob.

3. **[P2-3] `fitq2_code_words(int64_t)` Silent 32-Bit Truncation (`csrc_v2/module_v2.cpp:31-33`):**
   - `static_cast<int>(code_id)` maps `code_id = (1LL << 32)` to `0` (`fq0p5`, returning `4`) instead of `0`.
   - **Patch:** `if (code_id < 0 || code_id >= fitq2::kNumCodes) return 0;`.

4. **[P2-4] FP32 `unit * s_row` Subnormal Loss & FP32 Accumulator Dynamic Range vs FP64 Reference (`csrc_v2/fitq2_fast.cu:686-715, 991-992`; `csrc_v2/fitq2_linear_fast.cu:268-269, 973-976`):**
   - Per `FORMAT.md` §1.2 item 9, valid `s_row` reaches `2^-126` (`1.175e-38f`). Multiplying `unit * s_row` in FP32 with `unit = 0.033` (`fq5`) produces subnormal `3.88e-40` (~5 mantissa bits lost vs `fitq2_ref_ops.cu`'s FP64 `scale_a`). Similarly, FP32 `facc` overflows to `±Inf` for `|x_rot| > ~1e31` whereas `fitq2_ref_ops.cu` accumulates in FP64. Expected SM80 FP32 fast-path behavior; note that `--use_fast_math` / `-ftz=true` is correctly forbidden (`tools/build_v2.py:90`), so subnormals are not flushed to zero.

5. **[P2-5] Missing Minimum Buffer-Size Checks on `gu_streams`, `dn_streams`, `gu_srow`, `dn_srow` (`csrc_v2/fitq2_ref_ops.cu:1160-1168`):**
   - When `Kl > 0`, `fitq2_moe_fused` verifies dtype/contiguity/CUDA but not `numel() > 0` (or `gu_srow.numel() >= 2 * I`, `dn_srow.numel() >= D`). Passing empty tensors causes GPU illegal memory access.

6. **[P2-6] Wave-Dependent Split-K Rounding (`csrc_v2/fitq2_fast.cu:1100-1104`, `csrc_v2/fitq2_linear_fast.cu:1049-1064`):**
   - Split count `S` depends on GPU SM count (`c.sms`), `kKnobDecodeCtas`, and batch active tiles `NT`. Outputs are 100% bit-reproducible for a fixed GPU/config, but differ by ~1–2 ULPs when `S` changes across GPUs or tuning knobs.

7. **[P2-7] `swiglu_limit = NaN` Silently Disables Clamping (`csrc_v2/fitq2_fast.cu:1041`, `csrc_v2/fitq2_ref_ops.cu:685`):**
   - `NaN > 0.0f` evaluates to `false`, silently disabling clamping. Add `TORCH_CHECK(std::isfinite(swiglu_limit), ...)` in `fitq2_moe_fused`.

8. **[P2-8] Internal Precondition Hardening in `fitq2_linear_fast.cu` (`csrc_v2/fitq2_linear_fast.cu:513, 648, 805, 868`):**
   - `run_lin_kloop` and `linear_plain8_kernel` assume `G == 1 || (G % 2) == 0` (true for instantiated `G in {1, 2, 4}`); add `static_assert(G == 1 || (G % 2) == 0)`.
   - If `run_linear_fast2_gemm` were ever called directly with `c.split_k > K / 128`, splits with `b_cnt == 0` return without writing `partials[s]`, which `linear_split_epilogue_kernel` then sums. Guard `S = std::min(S, nb_K)` (safe today via `linear_fast2_split_k`).

---

## Verified Clean Invariants (Audit Checklist Sign-Off)

| Audit Area | Verified Detail | Result |
|---|---|---|
| **FORMAT.md §2 Tables** | All 15 codes (`fq0p5`..`fq6`) + `plain8`: `W`, `V`, `L`, `kS_c`, `f_bits`, `sc`, `delta`, `mode`, `Wc`, `Wf`, `centre`, `c2 = 2*centre`, `unit_bits`, `K0`, `K1` across `fitq2_codec.h`, `fitq2_fast.cu`, `fitq2_linear_fast.cu`, and `check_spec_20.py`. | **EXACT MATCH (0 diffs)** |
| **Bit-Exact Decode ALU** | Mechanically verified `fitq2_fast.cu` / `fitq2_linear_fast.cu` (`decode_quad_alu`, `decode_tile_imm`, `ROTL` scaled masks `0x08080808`/`0x0C0C0C0C`/`0x3C3C3C3C`, `w0h`/`w1h`, `fhalf()`, `fb=3` split words, `L=24` mask) vs bit-by-bit `FORMAT.md` §2.1 reference on all 15 codes × 64 quads × extremal/random bitstreams. | **0 MISMATCHES** |
| **Reciprocal Table `kDivHalfW`** | Exhaustively checked `((wv >> 2) * kDivHalfW[code]) >> 16 == wv / (2*W)` (GU & linear) and `((wv >> 3) * kDivHalfW[code]) >> 16 == wv / (4*W)` (DN) for all 15 codes and every `wv in [0, 16*W - 1]`. | **0 ERRORS** |
| **Magic Bias `0x4B400000`** | Checked all 15 packed codes + `plain8` for `a in [-127, 127]` AND `a in [-128, 128]`. Worst case `fq5` (`c2=229`, odd): `128 * 229 * 127 = 3,722,624 < 2^22 = 4,194,304` (`3,751,936 < 2^22` at `a=-128`); `plain8` (`c2=256`, even): `128 * 128 * 127 = 2,080,768 < 2^22` (`2,097,152` at `a=-128`). `0.5f * sA_v` is exact for all finite `sA_v >= 1e-8f / 127.0f`. | **BIT-EXACT (0 ULP)** |
| **Block-128 A8 Quant (`FORMAT.md` §4)** | `1e-8f` floor, `127.0f / amax`, `__float2int_rn` (IEEE RNE), strict `[-127, 127]` clamp, `amax / 127.0f + nf`, no `--use_fast_math` (asserted in `tools/build_v2.py:90`), default `--fmad=true` verified harmless to `v * 0.f` and `__fsub_rn`. | **CONFORMANT** |
| **`cp16_full` Padded-Row `rs = 0`** | `route_block` emits tiles strictly with `take >= 1`; when `rtotal == 0`, `hdr[1] == 0`, `hdr[kPassBase+0..1] == 0`, `NT == 0`, `run_unit` is never entered. When entered, `first + 0 < rtotal` and `sorted[first]` is always a valid token index in `[0, M*T - 1]`. Same in `fitq2_linear_fast.cu` (`if (nrows_m <= 0) return;`). | **SAFE** |
| **`cp.async` Ring Pipeline** | Verified `NST = 3, 4` for `b_cnt = 1` (`nchunk = 2`, empty `cp_commit()` slots) and `b_cnt >= 2`: `__syncthreads()` always precedes reuse of stage slot `ld_off`, and `cp_wait<0>(); __syncthreads();` drains before epilogue / next persistent unit. | **SAFE** |
| **MMA & `ldmatrix` Swizzles** | Verified `mma.m16n8k32.row.col.s32.u8.s8.s32` A/B/D fragments, XOR swizzle `(c ^ ((r >> 1) & 3)) * 16`, `plain8` weight `ldmatrix.x4` mapping (`wa_off0`/`wa_off1`), and `zs` skew `kZsTok` (`260` / `132`) across `G in {1, 2, 4}`. | **EXACT MATCH** |
| **Multi-Pass `gemm_dn` (`nbp < NB`) & `kKnobDup`** | `gp.smax = (nbp < NB) ? 1 : kn[kKnobSplitMaxDn]` disables split-K in multi-pass DN; `y` and `yscale` indexing align cleanly across passes including tail pass `nblk < nbp`; `kKnobDup` stages are idempotent once **P0-1** is fixed. | **SAFE (post P0-1)** |
| **`make_layout_v2` Monotonicity** | Verified monotonic in `max_rows` (`R`) across `D, I, T, R` sweeps; `L.tiles` upper bound `min(A, Kl) + A/8 + kMaxPasses + 1` tightly bounds `route_block`; `L.gtab` sub-slices (`counts`, `fill`, `total`, `offsets[Kl+1]`, `active`) fit within `4*Kl + 128` without overlap. | **SAFE (except P0-5 `dn_rot_out > 128`)** |
| **`nvcc 13.2` / C++20 Hygiene** | Zero struct-array default member initializers; flat POD param structs (`PrepParams`, `GemmParams`, `KLoopSetup`, `QuantParams`, `LinearGemmParams`, `LinKSetup`); valid `-std=c++20` template lambdas; deterministic fixed-order reductions throughout. | **CLEAN** |
