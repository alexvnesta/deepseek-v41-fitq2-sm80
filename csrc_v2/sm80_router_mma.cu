// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Orchestrated Biosciences
//
// Wave C1: High-Bandwidth SM80 Fused MoE Gate GEMM + sqrt(softplus) + Bias/VL + Top-K Router.
//
// Replaces cuBLAS BF16->FP32 gate GEMM (`GateLinear` Tier 6) + Triton/CUDA top-K
// (`_dsv4_topk_kernel` / `ops.topk_hash_softplus_sqrt`) on NVIDIA Ampere (sm_80) for decode
// batches (1 <= M <= 64) with a deterministic, 100% non-cooperative, zero-atomic 2-kernel
// pipeline captured cleanly inside CUDA graphs:
//
//   Kernel 1 (`sm80_router_gemm_splitk_kernel`):
//     - 128 threads (2 N-warps x 2 K-warps), BN=32 experts, BK=64 K-elements.
//     - Native SM80 Tensor Core BF16 MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//       with W as MMA-A ([16,16]) and X as MMA-B ([8,16]) so M=6 fits in 1 n=8 group.
//     - 128B XOR-swizzled SMEM (`col_vec ^ (row & 7)`), 0 bank conflicts on both `cp.async`
//       (`cg` + `L2::evict_first` for W, `ca` for X) and `ldmatrix.sync.aligned.m8n8.{x4,x2}`.
//     - Multi-stage async pipeline (NST=4 for M<=32, NST=3 for M<=64, <=32 KiB SMEM).
//     - Deterministic 2-warp K-reduction -> coalesced `float4` stores to row-major L2-resident
//       `partials[M, split_k, E]` (0 global atomics, 0 `__threadfence()`, 0 cooperative grid).
//     - Auto split-K: E=384, K=5120 -> split_k=10 (120 CTAs <= 124 SMs);
//                     E=128, K=5120 -> split_k=20 (80 CTAs).
//
//   Kernel 2 (`sm80_router_reduce_topk_kernel`):
//     - Grid = (M,) CTAs (all M rows 100% parallel across SMs -> flat latency M=1..64).
//     - 1 thread per expert (384t for E=384, 128t for E=128, 512t for E<=512) reduces
//       `split_k` partials in deterministic s=0..split_k-1 order, computes strict IEEE RNE
//       `score = sqrtf(x > 20.0f ? x : logf(1.0f + expf(x)))`, applies `bias` or vision
//       `bias_vl` (`input_ids in [image_sentinel_lo, image_sentinel_lo + 5)`), NaN -> -1e30f,
//       and encodes order-preserving 32-bit `uint32_t` keys.
//     - Single-stage Warp 0 top-K using SM80 hardware `REDUX.SYNC.MAX.U32` (`__reduce_max_sync`)
//       + `__ballot_sync` + `__ffs` over contiguous expert blocks per lane -> 100% exact
//       lexicographic `(max biased_score, min expert_id)` tie-breaking, exact renormalization
//       (`routed_scaling_factor / (w_sum > 0 ? w_sum : 1.0)`), and `is_padding` masking
//       (`topk_weights=0.0f, topk_ids=-1`).
//
// Safety & numerical invariants:
//   - 100% non-cooperative -> zero deadlock or serialization with `shared_mlp_coop_plain8_kernel`
//     running concurrently on vLLM's `aux_stream`.
//   - 100% CUDA-graph capture & replay safe (zero host syncs, zero workspace counters).
//   - Strict IEEE RNE arithmetic: NEVER compile with `--use_fast_math`.
//   - Verified STACK: 0, LOCAL: 0 across every instantiated kernel.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

#ifndef SM80_ROUTER_NO_TORCH
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <torch/library.h>
#endif

namespace sm80_router {
namespace {

constexpr int kGemmThreads = 128;
constexpr int kBN = 32;
constexpr int kBK = 64;
constexpr int kMaxM = 64;
constexpr int kMaxE = 512;
constexpr int kMaxTopK = 8;
constexpr int kMaxSplitK = 20;
constexpr int64_t kAlignBytes = 256;

__host__ __device__ __forceinline__ int64_t align_up(int64_t x, int64_t a) {
  return (x + a - 1) & ~(a - 1);
}

// ---------------------------------------------------------------------------
// SM80 PTX primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ void cp16_cg_evict(
    uint32_t dst, const void* src, uint64_t pol) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
      :: "r"(dst), "l"(src), "l"(pol));
}

__device__ __forceinline__ void cp16_cg_zfill_evict(
    uint32_t dst, const void* src, int src_bytes, uint64_t pol) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
      :: "r"(dst), "l"(src), "r"(src_bytes), "l"(pol));
}

__device__ __forceinline__ void cp16_ca_zfill(
    uint32_t dst, const void* src, int src_bytes) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;"
      :: "r"(dst), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

__device__ __forceinline__ void ldm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldm2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
      : "=r"(r0), "=r"(r1)
      : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact DeepSeek-V4.1 sqrt(softplus(logit)) matching vllm dsv4_topk.py:
//   weights = tl.sqrt(tl.where(logits > 20.0, logits, tl.log(1.0 + tl.exp(logits))))
__device__ __forceinline__ float sqrt_softplus_f32(float x) {
  const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
  return sqrtf(sp);
}

// Order-preserving IEEE-754 float -> uint32_t mapping for SM80 REDUX.SYNC.MAX.U32:
//   - NaN -> -1e30f (matches dsv4_topk.py)
//   - -0.0f -> +0.0f (so signed zero ties identically)
//   - Every non-NaN IEEE float (including -INF = 0x007FFFFFu) maps strictly > 0u,
//     reserving 0u as an exact strictly-smaller sentinel for padded / consumed slots.
__device__ __forceinline__ uint32_t f32_to_mono(float v) {
  if (isnan(v)) v = -1e30f;
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---------------------------------------------------------------------------
// Kernel 1: SM80 BF16 MMA Split-K Gate GEMM -> row-major partials[M, split_k, E]
//           128 threads = 2 N-warps x 2 K-warps, BN=32, BK=64
// ---------------------------------------------------------------------------

template <int G_TOK, int NST, bool E_ALIGNED>
__global__ void __launch_bounds__(kGemmThreads, 4)
sm80_router_gemm_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partials,
    int M,
    int K,
    int E,
    int split_k) {
  constexpr int MT = 8 * G_TOK;
  constexpr int W_STAGE_BYTES = kBN * kBK * 2;     // 4096 B
  constexpr int X_STAGE_BYTES = MT * kBK * 2;      // 1024 * G_TOK B
  constexpr int STAGE_BYTES = W_STAGE_BYTES + X_STAGE_BYTES;
  constexpr int PIPE_BYTES = NST * STAGE_BYTES;
  constexpr int KRED_BYTES = 2 * G_TOK * 32 * 16;  // 1024 * G_TOK B (2 N-warps x wk=1)
  constexpr int TILE_BYTES = MT * kBN * 4;         // 1024 * G_TOK B
  constexpr int SMEM_BYTES =
      (PIPE_BYTES > KRED_BYTES ? (PIPE_BYTES > TILE_BYTES ? PIPE_BYTES : TILE_BYTES)
                               : (KRED_BYTES > TILE_BYTES ? KRED_BYTES : TILE_BYTES));

  __shared__ __align__(16) unsigned char smraw[SMEM_BYTES];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wn = warp >> 1;  // 0..1 (expert half: 0..15 or 16..31)
  const int wk = warp & 1;   // 0..1 (K half: 0..31 or 32..63 -> 2 MMAs/stage)

  const int n_tile = blockIdx.x;
  const int k_split = blockIdx.y;
  const int n0 = n_tile * kBN;

  const int total_k_chunks = K >> 6;  // K / 64 (K % 64 == 0 guaranteed by host)
  const int chunk_start = (k_split * total_k_chunks) / split_k;
  const int chunk_end = ((k_split + 1) * total_k_chunks) / split_k;
  const int k_chunks = chunk_end - chunk_start;

  // Precompute cp.async coordinates for W (2 x 16B vectors per thread = 256 vectors = 4096 B).
  const int wr0 = tid >> 3;           // 0..15
  const int wr1 = (tid + 128) >> 3;   // 16..31
  const int wc = tid & 7;             // 0..7
  const uint32_t wd0 = static_cast<uint32_t>((wr0 * 8 + (wc ^ (wr0 & 7))) * 16);
  const uint32_t wd1 = static_cast<uint32_t>((wr1 * 8 + (wc ^ (wr1 & 7))) * 16);
  const int ge0 = n0 + wr0;
  const int ge1 = n0 + wr1;
  const bool win0 = E_ALIGNED ? true : (ge0 < E);
  const bool win1 = E_ALIGNED ? true : (ge1 < E);
  const __nv_bfloat16* wp0 = w + static_cast<int64_t>(win0 ? ge0 : (E - 1)) * K + wc * 8;
  const __nv_bfloat16* wp1 = w + static_cast<int64_t>(win1 ? ge1 : (E - 1)) * K + wc * 8;
  const int wsb0 = win0 ? 16 : 0;
  const int wsb1 = win1 ? 16 : 0;
  const uint64_t evict_pol = make_evict_first_policy();

  // Precompute bank-conflict-free ldmatrix offsets for both k-substeps (ks=0, ks=1).
  const int ar = wn * 16 + (lane & 15);
  const int ac0 = (wk << 2) | (lane >> 4);
  const int ac1 = (wk << 2) | 2 | (lane >> 4);
  const uint32_t a_off0 = static_cast<uint32_t>((ar * 8 + (ac0 ^ (ar & 7))) * 16);
  const uint32_t a_off1 = static_cast<uint32_t>((ar * 8 + (ac1 ^ (ar & 7))) * 16);

  const int b2r = lane & 7;
  const int b2c0 = (wk << 2) | ((lane >> 3) & 1);
  const int b2c1 = (wk << 2) | 2 | ((lane >> 3) & 1);
  const uint32_t b2_off0 =
      static_cast<uint32_t>(W_STAGE_BYTES + (b2r * 8 + (b2c0 ^ b2r)) * 16);
  const uint32_t b2_off1 =
      static_cast<uint32_t>(W_STAGE_BYTES + (b2r * 8 + (b2c1 ^ b2r)) * 16);

  const int b4r = ((lane >> 4) << 3) | (lane & 7);
  const uint32_t b4_off0 =
      static_cast<uint32_t>(W_STAGE_BYTES + (b4r * 8 + (b2c0 ^ (b4r & 7))) * 16);
  const uint32_t b4_off1 =
      static_cast<uint32_t>(W_STAGE_BYTES + (b4r * 8 + (b2c1 ^ (b4r & 7))) * 16);

  auto issue_stage = [&](int st, int k_chunk) {
    const uint32_t sb = sm_base + static_cast<uint32_t>(st * STAGE_BYTES);
    const int k0 = k_chunk << 6;
    if constexpr (E_ALIGNED) {
      cp16_cg_evict(sb + wd0, wp0 + k0, evict_pol);
      cp16_cg_evict(sb + wd1, wp1 + k0, evict_pol);
    } else {
      cp16_cg_zfill_evict(sb + wd0, wp0 + k0, wsb0, evict_pol);
      cp16_cg_zfill_evict(sb + wd1, wp1 + k0, wsb1, evict_pol);
    }

    constexpr int X_VECS = MT * 8;
    const uint32_t xsb = sb + static_cast<uint32_t>(W_STAGE_BYTES);
#pragma unroll
    for (int idx = tid; idx < X_VECS; idx += kGemmThreads) {
      const int xr = idx >> 3;
      const int xc = idx & 7;
      const uint32_t xd = xsb + static_cast<uint32_t>((xr * 8 + (xc ^ (xr & 7))) * 16);
      const bool xin = (xr < M);
      const __nv_bfloat16* xsrc =
          x + static_cast<int64_t>(xin ? xr : (M - 1)) * K + k0 + xc * 8;
      cp16_ca_zfill(xd, xsrc, xin ? 16 : 0);
    }
  };

  float acc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g) {
    acc[g][0] = 0.0f;
    acc[g][1] = 0.0f;
    acc[g][2] = 0.0f;
    acc[g][3] = 0.0f;
  }

#pragma unroll
  for (int st = 0; st < NST - 1; ++st) {
    if (st < k_chunks) issue_stage(st, chunk_start + st);
    cp_commit();
  }

  int rd = 0;
  int wr = (NST - 1) % NST;
  for (int step = 0; step < k_chunks; ++step) {
    cp_wait<NST - 2>();
    __syncthreads();

    if (step + (NST - 1) < k_chunks) {
      issue_stage(wr, chunk_start + step + (NST - 1));
    }
    cp_commit();

    const uint32_t rb = sm_base + static_cast<uint32_t>(rd * STAGE_BYTES);
    // K sub-step 0 (16 K-elements)
    {
      uint32_t a[4];
      ldm4(rb + a_off0, a);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        uint32_t b[4];
        ldm4(rb + b4_off0 + static_cast<uint32_t>(g * 1024), b);
        mma_bf16(acc[g], a, b[0], b[1]);
        mma_bf16(acc[g + 1], a, b[2], b[3]);
      }
      if constexpr ((G_TOK & 1) != 0) {
        constexpr int g = G_TOK - 1;
        uint32_t b0, b1;
        ldm2(rb + b2_off0 + static_cast<uint32_t>(g * 1024), b0, b1);
        mma_bf16(acc[g], a, b0, b1);
      }
    }
    // K sub-step 1 (next 16 K-elements)
    {
      uint32_t a[4];
      ldm4(rb + a_off1, a);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        uint32_t b[4];
        ldm4(rb + b4_off1 + static_cast<uint32_t>(g * 1024), b);
        mma_bf16(acc[g], a, b[0], b[1]);
        mma_bf16(acc[g + 1], a, b[2], b[3]);
      }
      if constexpr ((G_TOK & 1) != 0) {
        constexpr int g = G_TOK - 1;
        uint32_t b0, b1;
        ldm2(rb + b2_off1 + static_cast<uint32_t>(g * 1024), b0, b1);
        mma_bf16(acc[g], a, b0, b1);
      }
    }

    rd = (rd + 1 == NST) ? 0 : (rd + 1);
    wr = (wr + 1 == NST) ? 0 : (wr + 1);
  }

  cp_wait<0>();
  __syncthreads();

  // Deterministic intra-CTA warp-K reduction (wk=0 + wk=1 -> wk=0).
  float4* s_kred = reinterpret_cast<float4*>(smraw);
  if (wk == 1) {
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      s_kred[(wn * G_TOK + g) * 32 + lane] =
          make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
    }
  }
  __syncthreads();

  if (wk == 0) {
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      const float4 v = s_kred[(wn * G_TOK + g) * 32 + lane];
      acc[g][0] += v.x;
      acc[g][1] += v.y;
      acc[g][2] += v.z;
      acc[g][3] += v.w;
    }
  }
  __syncthreads();

  // Transpose reduced [32 experts, MT tokens] -> SMEM [MT, 32].
  float* s_tile = reinterpret_cast<float*>(smraw);
  if (wk == 0) {
    const int r = lane >> 2;
    const int c2 = (lane & 3) << 1;
    const int e_lo = wn * 16 + r;
    const int e_hi = e_lo + 8;
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      const int m0 = 8 * g + c2;
      s_tile[m0 * kBN + e_lo] = acc[g][0];
      s_tile[(m0 + 1) * kBN + e_lo] = acc[g][1];
      s_tile[m0 * kBN + e_hi] = acc[g][2];
      s_tile[(m0 + 1) * kBN + e_hi] = acc[g][3];
    }
  }
  __syncthreads();

  // Coalesced float4 stores to row-major partials[m, k_split, e] (fast path when aligned & in-bounds).
  if constexpr (E_ALIGNED) {
    for (int idx = tid; idx < M * 8; idx += kGemmThreads) {
      const int m = idx >> 3;
      const int v = idx & 7;
      float* dst = partials + (static_cast<int64_t>(m) * split_k + k_split) * E + n0;
      reinterpret_cast<float4*>(dst)[v] =
          reinterpret_cast<const float4*>(s_tile + m * kBN)[v];
    }
  } else {
    if (n0 + kBN <= E && (E & 3) == 0) {
      for (int idx = tid; idx < M * 8; idx += kGemmThreads) {
        const int m = idx >> 3;
        const int v = idx & 7;
        float* dst = partials + (static_cast<int64_t>(m) * split_k + k_split) * E + n0;
        reinterpret_cast<float4*>(dst)[v] =
            reinterpret_cast<const float4*>(s_tile + m * kBN)[v];
      }
    } else {
      for (int idx = tid; idx < M * kBN; idx += kGemmThreads) {
        const int m = idx >> 5;
        const int el = idx & 31;
        const int eg = n0 + el;
        if (eg < E) {
          partials[(static_cast<int64_t>(m) * split_k + k_split) * E + eg] = s_tile[idx];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Parallel Row-wise Split-K Reduction + sqrt(softplus) + Bias/VL +
//           SM80 REDUX.SYNC.MAX.U32 Single-Stage Exact Top-K + Renorm + Padding
// ---------------------------------------------------------------------------

struct TopKParams {
  const float* partials;         // [M, split_k, E] FP32
  const float* bias;             // [E] FP32 or nullptr
  const float* bias_vl;          // [E] FP32 or nullptr
  const void* input_ids;         // [M] int32/int64 or nullptr
  const uint8_t* is_padding;     // [M] bool/uint8 or nullptr
  float* out_weights;            // [M, top_k] FP32
  void* out_ids;                 // [M, top_k] int32 or int64
  int E;
  int split_k;
  int top_k;
  int64_t image_sentinel_lo;
  float routed_scaling_factor;
  int has_vl;
  int ids_are_64bit;
  int out_int64;
  int renormalize;
};

template <int MAX_CE, int TOP_K_CONST, int SK_CONST>
__global__ void __launch_bounds__(MAX_CE * 32, 2)
sm80_router_reduce_topk_kernel(const TopKParams p) {
  constexpr int kCap = MAX_CE * 32;  // 128, 384, or 512 (1 thread per expert!)
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int top_k = (TOP_K_CONST > 0) ? TOP_K_CONST : p.top_k;
  const int64_t out_off = static_cast<int64_t>(m) * top_k;

  __shared__ uint32_t s_key[kCap];
  __shared__ float s_sc[kCap];

  const int E = p.E;
  const int split_k = (SK_CONST > 0) ? SK_CONST : p.split_k;
  const float* row_p = p.partials + static_cast<int64_t>(m) * split_k * E;

  const float* row_bias = p.bias;
  if (p.has_vl) {
    const int64_t tok_id =
        p.ids_are_64bit
            ? __ldg(reinterpret_cast<const int64_t*>(p.input_ids) + m)
            : static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(p.input_ids) + m));
    if (tok_id >= p.image_sentinel_lo && tok_id < p.image_sentinel_lo + 5) {
      row_bias = p.bias_vl;
    }
  }

  // 1 thread per expert: overlap bias load with deterministic split-K sum + sqrt(softplus).
  if (tid < E) {
    const float b = (row_bias != nullptr) ? __ldg(row_bias + tid) : 0.0f;
    float sum = 0.0f;
    if constexpr (SK_CONST > 0) {
#pragma unroll
      for (int s = 0; s < SK_CONST; ++s) {
        sum += __ldg(row_p + static_cast<int64_t>(s) * E + tid);
      }
    } else {
      for (int s = 0; s < split_k; ++s) {
        sum += __ldg(row_p + static_cast<int64_t>(s) * E + tid);
      }
    }
    const float sc = sqrt_softplus_f32(sum);
    s_sc[tid] = sc;
    // Store transposed into s_key[di * 32 + dl] so Warp 0 loads k[0..MAX_CE-1] with 0 bank conflicts
    // AND contiguous expert IDs [lane * MAX_CE, (lane + 1) * MAX_CE) per lane!
    const int dl = tid / MAX_CE;
    const int di = tid - dl * MAX_CE;
    s_key[di * 32 + dl] = f32_to_mono(sc + b);
  } else {
    s_sc[tid] = 0.0f;
    const int dl = tid / MAX_CE;
    const int di = tid - dl * MAX_CE;
    s_key[di * 32 + dl] = 0u;
  }
  __syncthreads();

  // Warp 0: Single-stage exact top-K via SM80 hardware REDUX.SYNC.MAX.U32.
  if (tid < 32) {
    const int lane = tid;
    if (p.is_padding != nullptr && __ldg(p.is_padding + m) != 0) {
      if (lane < top_k) {
        p.out_weights[out_off + lane] = 0.0f;
        if (p.out_int64) {
          reinterpret_cast<int64_t*>(p.out_ids)[out_off + lane] = -1LL;
        } else {
          reinterpret_cast<int32_t*>(p.out_ids)[out_off + lane] = -1;
        }
      }
      return;
    }

    uint32_t k[MAX_CE];
#pragma unroll
    for (int i = 0; i < MAX_CE; ++i) {
      k[i] = s_key[i * 32 + lane];
    }
    const int base = lane * MAX_CE;
    int my_id = 0;

    auto run_slot = [&](int slot) {
      uint32_t bm = k[0];
      int bi = 0;
#pragma unroll
      for (int i = 1; i < MAX_CE; ++i) {
        if (k[i] > bm) {
          bm = k[i];
          bi = i;
        }
      }
      const uint32_t wmax = __reduce_max_sync(0xffffffffu, bm);
      const unsigned mask = __ballot_sync(0xffffffffu, bm == wmax);
      const int wlane = __ffs(mask) - 1;
      const int wid = __shfl_sync(0xffffffffu, base + bi, wlane);
      if (lane == slot) my_id = wid;
      if (lane == wlane) {
#pragma unroll
        for (int i = 0; i < MAX_CE; ++i) {
          if (i == bi) k[i] = 0u;
        }
      }
    };

    if constexpr (TOP_K_CONST > 0) {
#pragma unroll
      for (int slot = 0; slot < TOP_K_CONST; ++slot) run_slot(slot);
    } else {
      for (int slot = 0; slot < top_k; ++slot) run_slot(slot);
    }

    const float my_w = (lane < top_k) ? s_sc[my_id] : 0.0f;
    float wsum = my_w;
    // Butterfly sum across lanes 0..7 (top_k <= 8; lanes top_k..7 hold 0.0f).
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      wsum += __shfl_xor_sync(0xffffffffu, wsum, d);
    }
    const float scale = p.renormalize
                            ? (p.routed_scaling_factor / ((wsum > 0.0f) ? wsum : 1.0f))
                            : p.routed_scaling_factor;
    if (lane < top_k) {
      p.out_weights[out_off + lane] = my_w * scale;
      if (p.out_int64) {
        reinterpret_cast<int64_t*>(p.out_ids)[out_off + lane] = static_cast<int64_t>(my_id);
      } else {
        reinterpret_cast<int32_t*>(p.out_ids)[out_off + lane] = my_id;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Host helpers (split-K heuristic, workspace sizing, dispatch)
// ---------------------------------------------------------------------------

int64_t select_split_k_host(int64_t K, int64_t E, int64_t sm_count) {
  const int64_t n_tiles = (E + kBN - 1) / kBN;
  const int64_t total_k_chunks = K / kBK;
  if (n_tiles <= 0 || total_k_chunks <= 0) return 1;
  const int64_t cap_sm = std::max<int64_t>(1, sm_count / n_tiles);
  // Keep at least 4 K-chunks (256 K-elements) per CTA so the async pipeline amortizes cleanly.
  const int64_t cap_k = std::max<int64_t>(1, total_k_chunks / 4);
  int64_t sk = std::min<int64_t>(std::min<int64_t>(cap_sm, cap_k), kMaxSplitK);
  sk = std::min<int64_t>(sk, total_k_chunks);
  return std::max<int64_t>(1, sk);
}

int64_t workspace_bytes_host(int64_t max_m, int64_t max_e, int64_t max_split_k) {
  const int64_t m = std::max<int64_t>(1, max_m);
  const int64_t e = std::max<int64_t>(1, max_e);
  const int64_t sk = std::max<int64_t>(1, std::min<int64_t>(max_split_k, kMaxSplitK));
  return align_up(sk * m * e * static_cast<int64_t>(sizeof(float)), kAlignBytes);
}

template <bool E_ALIGNED>
void launch_gemm_aligned(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* partials,
    int M,
    int K,
    int E,
    int split_k,
    cudaStream_t stream) {
  const int n_tiles = (E + kBN - 1) / kBN;
  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(split_k), 1u);
  const dim3 block(kGemmThreads, 1u, 1u);
  if (M <= 8) {
    sm80_router_gemm_splitk_kernel<1, 4, E_ALIGNED><<<grid, block, 0, stream>>>(
        x, w, partials, M, K, E, split_k);
  } else if (M <= 16) {
    sm80_router_gemm_splitk_kernel<2, 4, E_ALIGNED><<<grid, block, 0, stream>>>(
        x, w, partials, M, K, E, split_k);
  } else if (M <= 24) {
    sm80_router_gemm_splitk_kernel<3, 4, E_ALIGNED><<<grid, block, 0, stream>>>(
        x, w, partials, M, K, E, split_k);
  } else if (M <= 32) {
    sm80_router_gemm_splitk_kernel<4, 4, E_ALIGNED><<<grid, block, 0, stream>>>(
        x, w, partials, M, K, E, split_k);
  } else {
    sm80_router_gemm_splitk_kernel<8, 3, E_ALIGNED><<<grid, block, 0, stream>>>(
        x, w, partials, M, K, E, split_k);
  }
}

void launch_gemm_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* partials,
    int M,
    int K,
    int E,
    int split_k,
    cudaStream_t stream) {
  if ((E & (kBN - 1)) == 0) {
    launch_gemm_aligned<true>(x, w, partials, M, K, E, split_k, stream);
  } else {
    launch_gemm_aligned<false>(x, w, partials, M, K, E, split_k, stream);
  }
}

void launch_topk_kernel(const TopKParams& p, int M, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(M), 1u, 1u);
  if (p.E <= 128) {
    const dim3 block(128u, 1u, 1u);
    if (p.top_k == 3) {
      if (p.split_k == 20) {
        sm80_router_reduce_topk_kernel<4, 3, 20><<<grid, block, 0, stream>>>(p);
      } else if (p.split_k == 10) {
        sm80_router_reduce_topk_kernel<4, 3, 10><<<grid, block, 0, stream>>>(p);
      } else {
        sm80_router_reduce_topk_kernel<4, 3, 0><<<grid, block, 0, stream>>>(p);
      }
    } else {
      sm80_router_reduce_topk_kernel<4, 0, 0><<<grid, block, 0, stream>>>(p);
    }
  } else if (p.E <= 384) {
    const dim3 block(384u, 1u, 1u);
    if (p.top_k == 6) {
      if (p.split_k == 10) {
        sm80_router_reduce_topk_kernel<12, 6, 10><<<grid, block, 0, stream>>>(p);
      } else if (p.split_k == 9) {
        sm80_router_reduce_topk_kernel<12, 6, 9><<<grid, block, 0, stream>>>(p);
      } else if (p.split_k == 8) {
        sm80_router_reduce_topk_kernel<12, 6, 8><<<grid, block, 0, stream>>>(p);
      } else if (p.split_k == 16) {
        sm80_router_reduce_topk_kernel<12, 6, 16><<<grid, block, 0, stream>>>(p);
      } else if (p.split_k == 20) {
        sm80_router_reduce_topk_kernel<12, 6, 20><<<grid, block, 0, stream>>>(p);
      } else {
        sm80_router_reduce_topk_kernel<12, 6, 0><<<grid, block, 0, stream>>>(p);
      }
    } else {
      sm80_router_reduce_topk_kernel<12, 0, 0><<<grid, block, 0, stream>>>(p);
    }
  } else {
    const dim3 block(512u, 1u, 1u);
    sm80_router_reduce_topk_kernel<16, 0, 0><<<grid, block, 0, stream>>>(p);
  }
}

#ifndef SM80_ROUTER_NO_TORCH

int cached_sm_count(int dev) {
  static int sm_counts[64] = {0};
  if (dev >= 0 && dev < 64 && sm_counts[dev] > 0) {
    return sm_counts[dev];
  }
  int count = 108;
  cudaError_t err = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev);
  if (err != cudaSuccess || count <= 0) count = 108;
  if (dev >= 0 && dev < 64) {
    sm_counts[dev] = count;
  }
  return count;
}

void sm80_fused_router_mma_out(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& bias_vl,
    const c10::optional<torch::Tensor>& input_ids,
    const c10::optional<torch::Tensor>& is_padding,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    int64_t image_sentinel_lo,
    torch::Tensor& workspace,
    int64_t split_k_override,
    torch::Tensor& out_weights,
    torch::Tensor& out_ids) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "sm80_fused_router_mma: x and w must be CUDA tensors");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16,
              "sm80_fused_router_mma: x and w must be bfloat16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "sm80_fused_router_mma: x and w must be 2D");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "sm80_fused_router_mma: x and w must be contiguous");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t E = w.size(0);
  TORCH_CHECK(w.size(1) == K, "sm80_fused_router_mma: K mismatch between x and w");
  TORCH_CHECK(K > 0 && (K % kBK) == 0, "sm80_fused_router_mma: K must be a positive multiple of 64");
  TORCH_CHECK(E >= 1 && E <= kMaxE, "sm80_fused_router_mma: E must be in [1, 512]");
  TORCH_CHECK(M >= 0 && M <= kMaxM, "sm80_fused_router_mma: M must be in [0, 64]");
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK && top_k <= E,
              "sm80_fused_router_mma: top_k must be in [1, min(8, E)]");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 &&
                  (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) == 0,
              "sm80_fused_router_mma: x and w must be 16-byte aligned");

  TORCH_CHECK(out_weights.is_cuda() && out_weights.is_contiguous() &&
                  out_weights.dtype() == torch::kFloat32 &&
                  out_weights.sizes() == torch::IntArrayRef({M, top_k}),
              "sm80_fused_router_mma: out_weights must be contiguous float32 [M, top_k]");
  TORCH_CHECK(out_ids.is_cuda() && out_ids.is_contiguous() &&
                  (out_ids.dtype() == torch::kInt32 || out_ids.dtype() == torch::kInt64) &&
                  out_ids.sizes() == torch::IntArrayRef({M, top_k}),
              "sm80_fused_router_mma: out_ids must be contiguous int32/int64 [M, top_k]");

  if (M == 0) return;

  const float* bias_ptr = nullptr;
  if (bias.has_value() && bias.value().defined()) {
    const auto& b = bias.value();
    TORCH_CHECK(b.is_cuda() && b.is_contiguous() && b.dtype() == torch::kFloat32 &&
                    b.dim() == 1 && b.size(0) == E,
                "sm80_fused_router_mma: bias must be contiguous float32 [E]");
    bias_ptr = b.data_ptr<float>();
  }

  const float* bias_vl_ptr = nullptr;
  const void* input_ids_ptr = nullptr;
  int ids_are_64bit = 0;
  int has_vl = 0;
  if (bias_vl.has_value() && bias_vl.value().defined() && image_sentinel_lo > 0) {
    const auto& bvl = bias_vl.value();
    TORCH_CHECK(bvl.is_cuda() && bvl.is_contiguous() && bvl.dtype() == torch::kFloat32 &&
                    bvl.dim() == 1 && bvl.size(0) == E,
                "sm80_fused_router_mma: bias_vl must be contiguous float32 [E]");
    TORCH_CHECK(input_ids.has_value() && input_ids.value().defined(),
                "sm80_fused_router_mma: bias_vl routing requires input_ids");
    const auto& ids = input_ids.value();
    TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.numel() >= M &&
                    (ids.dtype() == torch::kInt32 || ids.dtype() == torch::kInt64),
                "sm80_fused_router_mma: input_ids must be contiguous int32/int64 with numel >= M");
    bias_vl_ptr = bvl.data_ptr<float>();
    input_ids_ptr = ids.data_ptr();
    ids_are_64bit = (ids.dtype() == torch::kInt64) ? 1 : 0;
    has_vl = 1;
  }

  const uint8_t* pad_ptr = nullptr;
  if (is_padding.has_value() && is_padding.value().defined()) {
    const auto& pad = is_padding.value();
    TORCH_CHECK(pad.is_cuda() && pad.is_contiguous() && pad.dtype() == torch::kBool &&
                    pad.dim() == 1 && pad.size(0) >= M,
                "sm80_fused_router_mma: is_padding must be contiguous bool [>= M]");
    pad_ptr = reinterpret_cast<const uint8_t*>(pad.data_ptr<bool>());
  }

  const int dev = x.get_device();
  const c10::cuda::CUDAGuard device_guard(dev);
  const int sm_count = cached_sm_count(dev);

  const int64_t total_k_chunks = K / kBK;
  int64_t split_k =
      (split_k_override > 0)
          ? std::min<int64_t>(std::min<int64_t>(split_k_override, kMaxSplitK), total_k_chunks)
          : select_split_k_host(K, E, sm_count);
  split_k = std::max<int64_t>(1, split_k);

  const int64_t req_bytes = workspace_bytes_host(M, E, split_k);
  const int64_t ws_bytes = workspace.numel() * workspace.element_size();
  TORCH_CHECK(workspace.is_cuda() && workspace.is_contiguous() && ws_bytes >= req_bytes,
              "sm80_fused_router_mma: workspace too small (have ", ws_bytes, ", need ", req_bytes,
              ")");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(workspace.data_ptr()) & 255) == 0,
              "sm80_fused_router_mma: workspace must be 256-byte aligned");

  float* ws_partials = reinterpret_cast<float*>(workspace.data_ptr());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

  launch_gemm_kernel(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
      ws_partials,
      static_cast<int>(M),
      static_cast<int>(K),
      static_cast<int>(E),
      static_cast<int>(split_k),
      stream);

  TopKParams tp{};
  tp.partials = ws_partials;
  tp.bias = bias_ptr;
  tp.bias_vl = bias_vl_ptr;
  tp.input_ids = input_ids_ptr;
  tp.is_padding = pad_ptr;
  tp.out_weights = out_weights.data_ptr<float>();
  tp.out_ids = out_ids.data_ptr();
  tp.E = static_cast<int>(E);
  tp.split_k = static_cast<int>(split_k);
  tp.top_k = static_cast<int>(top_k);
  tp.image_sentinel_lo = image_sentinel_lo;
  tp.routed_scaling_factor = static_cast<float>(routed_scaling_factor);
  tp.has_vl = has_vl;
  tp.ids_are_64bit = ids_are_64bit;
  tp.out_int64 = (out_ids.dtype() == torch::kInt64) ? 1 : 0;
  tp.renormalize = renormalize ? 1 : 0;

  launch_topk_kernel(tp, static_cast<int>(M), stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> sm80_fused_router_mma(
    const torch::Tensor& x,
    const torch::Tensor& w,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& bias_vl,
    const c10::optional<torch::Tensor>& input_ids,
    const c10::optional<torch::Tensor>& is_padding,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor,
    int64_t image_sentinel_lo,
    bool out_int64,
    torch::Tensor workspace,
    int64_t split_k_override) {
  const int64_t M = x.size(0);
  auto out_weights = torch::empty({M, top_k}, x.options().dtype(torch::kFloat32));
  auto out_ids = torch::empty(
      {M, top_k}, x.options().dtype(out_int64 ? torch::kInt64 : torch::kInt32));
  sm80_fused_router_mma_out(
      x,
      w,
      bias,
      bias_vl,
      input_ids,
      is_padding,
      top_k,
      renormalize,
      routed_scaling_factor,
      image_sentinel_lo,
      workspace,
      split_k_override,
      out_weights,
      out_ids);
  return std::make_tuple(out_weights, out_ids);
}

#endif  // SM80_ROUTER_NO_TORCH

}  // namespace
}  // namespace sm80_router

#ifndef SM80_ROUTER_NO_TORCH

TORCH_LIBRARY(_sm80_router_C, m) {
  m.def(
      "sm80_router_workspace_bytes(int max_m, int max_e, int max_split_k=20) -> int",
      &sm80_router::workspace_bytes_host);
  m.def(
      "sm80_router_select_split_k(int K, int E, int sm_count=124) -> int",
      &sm80_router::select_split_k_host);
  m.def(
      "sm80_fused_router_mma("
      "Tensor x, Tensor w, Tensor? bias, Tensor? bias_vl, "
      "Tensor? input_ids, Tensor? is_padding, "
      "int top_k, bool renormalize, float routed_scaling_factor, "
      "int image_sentinel_lo, bool out_int64, "
      "Tensor(a!) workspace, int split_k_override=0"
      ") -> (Tensor, Tensor)",
      &sm80_router::sm80_fused_router_mma);
  m.def(
      "sm80_fused_router_mma_out("
      "Tensor x, Tensor w, Tensor? bias, Tensor? bias_vl, "
      "Tensor? input_ids, Tensor? is_padding, "
      "int top_k, bool renormalize, float routed_scaling_factor, "
      "int image_sentinel_lo, Tensor(a!) workspace, int split_k_override, "
      "Tensor(b!) out_weights, Tensor(c!) out_ids"
      ") -> ()",
      &sm80_router::sm80_fused_router_mma_out);
}

#endif
