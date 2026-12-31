// SPDX-License-Identifier: Apache-2.0
// _fitq2_C SM80 fast path: FITQ 2.0 quantized linear (fitq2_linear_a8) for sm_80 (A100).
//
// Supports ALL 15 packed codes (fq0p5..fq6, input_major [K/16, N/16, W]) AND plain8 (code_id=15,
// row-major uint8 [N, K]) using native sm_80 mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32,
// SM80 MUL/INT-balanced SWAR IMAD(-15) + fused ROTL Vernier fine scaling, bit-exact zero-I2F
// magic float bias (0x4B400000), warp-register rot_in/rot_out FWHT (<= 128), and two-kernel
// deterministic Split-K when M/N tiles underfill the GPU.
//
// Strict IEEE RNE arithmetic (compiled WITHOUT --use_fast_math), 0 spills at OCC=3.

#include "fitq2_codec.h"
#include "fitq2_common.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace fitq2 {
namespace {

constexpr int kThreads = 256;
constexpr int kZsTok = 132;  // 128 output rows + 4 float skew for bank-conflict-free epilogue
constexpr int kNstDecode = 4;
constexpr int kNstPrefill = 3;
constexpr int kMaxSplitK = 16;
constexpr int64_t kMaxPartialBytes = 32LL << 20;  // 32 MiB cap on Split-K FP32 partials
constexpr int kOneLaunchMaxUnits = 4096;          // supports N up to 524,288
constexpr int kOneLaunchMaxSlots = 512;           // supports base_u * split_k up to 512 (2x 128-SM A100 = 256)
constexpr int64_t kOneLaunchSlotFloats = 4096;    // G_TOK <= 4 -> 4 * 1024 floats = 16 KiB/slot (8 MiB total)

// Exact reciprocal multipliers ceil(65536 / (W/2)) for wv / (2*W) = ((wv >> 2) * kDivHalfW[code]) >> 16.
__device__ constexpr uint32_t kDivHalfW[kNumPackedCodes] = {
    32768u, 21846u, 16384u, 13108u, 10923u,
    9363u,  8192u,  6554u,  5462u,  4682u,
    4096u,  3641u,  3277u,  2979u,  2731u,
};

// ---------------------------------------------------------------- PTX helpers
template <uint32_t OFF>
__device__ __forceinline__ uint32_t lds32_imm(uint32_t base) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(v) : "r"(base), "n"(OFF));
  return v;
}

__device__ __forceinline__ void cp16_full(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ void cp16_evict_first(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol));
}

__device__ __forceinline__ void cp4_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_u8s8_init(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                              uint32_t cA, uint32_t cB) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%10, %11, %10, %11};"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(cA), "r"(cB));
}

__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* addr, int val) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ float4 ldg_cg_f4(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void ldm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

// ---------------------------------------------------------------- compile-time FITQ 2.0 code traits (N_tile = 128)
template <int CODE>
struct LinCodeTraits {
  static constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10 : (CODE == 4) ? 12
                         : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20 : (CODE == 8) ? 24 : (CODE == 9) ? 28
                         : (CODE == 10) ? 32 : (CODE == 11) ? 36 : (CODE == 12) ? 40 : (CODE == 13) ? 44 : 48;
  static constexpr int V = (CODE <= 1) ? 16 : (CODE <= 4) ? 8 : 4;
  static constexpr int L = (CODE == 9 || CODE == 13) ? 24 : 32;
  static constexpr int kSc = (CODE == 0 || CODE == 2 || CODE == 6 || CODE == 8 || CODE == 10 || CODE == 12 || CODE == 14) ? 8
                           : (CODE == 1 || CODE == 4) ? 12
                           : (CODE == 3 || CODE == 7 || CODE == 11) ? 10
                           : (CODE == 5) ? 7 : 6;
  static constexpr int fb = (CODE <= 7) ? 0 : (CODE == 8) ? 1 : (CODE <= 11) ? 2 : (CODE == 12) ? 3 : 4;
  static constexpr int mode() {
    return (CODE == 0) ? kModeV16Lin
         : (CODE == 1) ? kModeV16Tern
         : (CODE == 2) ? kModeU4V8
         : (CODE == 3 || CODE == 4 || CODE == 5 || CODE == 8 || CODE == 9) ? kModeQ2
         : (CODE == 14) ? kModeQ4 : kModeQ3;
  }
  static constexpr int Wc = ((256 / V) * kSc) / 32;
  static constexpr int c2 = (CODE == 0) ? 3 : (CODE == 1) ? 2 : (CODE == 2) ? 15
                          : (CODE <= 5) ? 30 : (CODE <= 7) ? 45 : (CODE == 8) ? 38
                          : (CODE == 9) ? 42 : (CODE <= 11) ? 57 : (CODE == 12) ? 229
                          : (CODE == 13) ? 195 : 240;
  // 8 N-tiles (128 output rows) x 4 K-tiles (64 K-elements) per stage = 32 tiles = 8 * W 16B vectors.
  static constexpr int WVEC = 8 * W;
  static constexpr uint32_t WBYTES = uint32_t(W) * 128u;
  static constexpr uint32_t kt_stride = uint32_t(8 * 4 * W);
  static constexpr uint32_t fhalf() { return uint32_t(16 * fb); }
  static constexpr uint32_t fmask_scaled() {
    return (fb == 1) ? 0x08080808u : (fb == 2) ? 0x0C0C0C0Cu : 0x3C3C3C3Cu;
  }

  static_assert(W % 2 == 0 && Wc % 2 == 0 && WVEC <= 512, "FITQ 2.0 linear tile invariant");
};

// ---------------------------------------------------------------- small math & FWHT helpers
__host__ __device__ __forceinline__ bool is_pow2_int(int v) { return v > 0 && (v & (v - 1)) == 0; }

__device__ __forceinline__ float flip_sign(float v, uint32_t bit) {
  return __uint_as_float(__float_as_uint(v) ^ ((bit & 1u) << 31));
}

__host__ __device__ __forceinline__ float dscale(int b) {
  float s = 1.0f;
  while (b >= 4) {
    s *= 0.5f;
    b >>= 2;
  }
  if (b == 2) s *= 0.70710678118654752440f;
  return s;
}

__device__ __forceinline__ uint32_t sign_nib(const uint32_t* bits, int idx) {
  return (__ldg(bits + (idx >> 5)) >> (idx & 31)) & 15u;
}

__device__ __forceinline__ void fwht4x32(float (&v)[4], int lane, int b) {
  if (b > 1) {
    const float t0 = v[0] + v[1], t1 = v[0] - v[1], t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = t0;
    v[1] = t1;
    v[2] = t2;
    v[3] = t3;
  }
  if (b > 2) {
    const float t0 = v[0] + v[2], t2 = v[0] - v[2], t1 = v[1] + v[3], t3 = v[1] - v[3];
    v[0] = t0;
    v[1] = t1;
    v[2] = t2;
    v[3] = t3;
  }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    if (b > 4 * d) {
      const bool up = (lane & d) != 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[i], d);
        v[i] = up ? o - v[i] : v[i] + o;
      }
    }
  }
}

__device__ __forceinline__ void warp_quant_block128_pack(const float (&v)[4], int lane, uint32_t& q4_out,
                                                         float& sc_out, int& sum_out) {
  float pk = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  float nf = (v[0] * 0.f + v[1] * 0.f) + (v[2] * 0.f + v[3] * 0.f);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    pk = fmaxf(pk, __shfl_xor_sync(0xffffffffu, pk, d));
    nf += __shfl_xor_sync(0xffffffffu, nf, d);
  }
  const float amax = fmaxf(pk, 1e-8f);
  const float s_inv = 127.0f / amax;
  const int q0 = max(-127, min(127, __float2int_rn(v[0] * s_inv)));
  const int q1 = max(-127, min(127, __float2int_rn(v[1] * s_inv)));
  const int q2 = max(-127, min(127, __float2int_rn(v[2] * s_inv)));
  const int q3 = max(-127, min(127, __float2int_rn(v[3] * s_inv)));
  q4_out = (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) | ((uint32_t(q2) & 0xFFu) << 16) |
           (uint32_t(q3) << 24);
  int bsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
  sc_out = amax / 127.0f + nf;
  sum_out = bsum;
}

__device__ __forceinline__ void warp_quant_block128(const float (&v)[4], int lane, int8_t* q_blk, float* sc_out,
                                                    int* sum_out) {
  uint32_t q4 = 0u;
  float sc = 0.0f;
  int bsum = 0;
  warp_quant_block128_pack(v, lane, q4, sc, bsum);
  *reinterpret_cast<uint32_t*>(q_blk + 4 * lane) = q4;
  if (lane == 0) {
    *sc_out = sc;
    *sum_out = bsum;
  }
}

__device__ __forceinline__ void load_in4_signed(const void* row_base, int col, const uint32_t* sign_in, int rot_in,
                                                bool x_bf16, bool x_vec, float (&v)[4]) {
  const uint32_t sb = rot_in > 1 ? sign_nib(sign_in, col) : 0u;
  if (x_bf16) {
    const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(row_base);
    uint32_t h0, h1;
    if (x_vec) {
      const uint2 u = *reinterpret_cast<const uint2*>(row + col);
      h0 = u.x;
      h1 = u.y;
    } else {
      h0 = uint32_t(__bfloat16_as_ushort(row[col + 0])) | (uint32_t(__bfloat16_as_ushort(row[col + 1])) << 16);
      h1 = uint32_t(__bfloat16_as_ushort(row[col + 2])) | (uint32_t(__bfloat16_as_ushort(row[col + 3])) << 16);
    }
    v[0] = __uint_as_float((h0 << 16) ^ ((sb & 1u) << 31));
    v[1] = __uint_as_float((h0 & 0xFFFF0000u) ^ (((sb >> 1) & 1u) << 31));
    v[2] = __uint_as_float((h1 << 16) ^ (((sb >> 2) & 1u) << 31));
    v[3] = __uint_as_float((h1 & 0xFFFF0000u) ^ (((sb >> 3) & 1u) << 31));
  } else {
    const float* row = reinterpret_cast<const float*>(row_base);
    if (x_vec) {
      const float4 f = *reinterpret_cast<const float4*>(row + col);
      v[0] = flip_sign(f.x, sb);
      v[1] = flip_sign(f.y, sb >> 1);
      v[2] = flip_sign(f.z, sb >> 2);
      v[3] = flip_sign(f.w, sb >> 3);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = flip_sign(row[col + i], sb >> i);
    }
  }
}

template <int C2>
__device__ __forceinline__ void flush_block128_vec(int (&iacc)[4], float (&facc)[4], float sA, float sB, int sumA,
                                                   int sumB) {
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;
  if constexpr ((C2 & 1) == 0) {
    constexpr uint32_t c_int = uint32_t(C2 >> 1);
    const uint32_t mbA = kBiasBits - c_int * uint32_t(sumA);
    const uint32_t mbB = kBiasBits - c_int * uint32_t(sumB);
    facc[0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[0]) + mbA), kBiasF), sA, facc[0]);
    facc[1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[1]) + mbB), kBiasF), sB, facc[1]);
    facc[2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[2]) + mbA), kBiasF), sA, facc[2]);
    facc[3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[3]) + mbB), kBiasF), sB, facc[3]);
  } else {
    const uint32_t mbA = kBiasBits - uint32_t(C2) * uint32_t(sumA);
    const uint32_t mbB = kBiasBits - uint32_t(C2) * uint32_t(sumB);
    const float hsA = 0.5f * sA, hsB = 0.5f * sB;
    const uint32_t u0 = uint32_t(iacc[0]), u1 = uint32_t(iacc[1]);
    const uint32_t u2 = uint32_t(iacc[2]), u3 = uint32_t(iacc[3]);
    facc[0] = fmaf(__fsub_rn(__uint_as_float(u0 + u0 + mbA), kBiasF), hsA, facc[0]);
    facc[1] = fmaf(__fsub_rn(__uint_as_float(u1 + u1 + mbB), kBiasF), hsB, facc[1]);
    facc[2] = fmaf(__fsub_rn(__uint_as_float(u2 + u2 + mbA), kBiasF), hsA, facc[2]);
    facc[3] = fmaf(__fsub_rn(__uint_as_float(u3 + u3 + mbB), kBiasF), hsB, facc[3]);
  }
  iacc[0] = iacc[1] = iacc[2] = iacc[3] = 0;
}

__device__ __forceinline__ void store_out4(void* out_base, int64_t off, const float (&v)[4], bool out_bf16,
                                           bool out_vec) {
  if (out_bf16) {
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out_base) + off;
    if (out_vec) {
      const uint32_t lo = uint32_t(__bfloat16_as_ushort(__float2bfloat16(v[0]))) |
                          (uint32_t(__bfloat16_as_ushort(__float2bfloat16(v[1]))) << 16);
      const uint32_t hi = uint32_t(__bfloat16_as_ushort(__float2bfloat16(v[2]))) |
                          (uint32_t(__bfloat16_as_ushort(__float2bfloat16(v[3]))) << 16);
      *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[i] = __float2bfloat16(v[i]);
    }
  } else {
    float* dst = reinterpret_cast<float*>(out_base) + off;
    if (out_vec) {
      *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[i] = v[i];
    }
  }
}

// ================================================================ 1. Fast warp-register input prep (rot_in <= 128)
template <typename IN_T>
__global__ void __launch_bounds__(1024) linear_prep_a8_kernel(const IN_T* __restrict__ x, int K,
                                                              const uint32_t* __restrict__ sign_in, int rot_in,
                                                              float rscale, int vec, int8_t* __restrict__ xq,
                                                              float* __restrict__ xs, int* __restrict__ xsum) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
  const int tok = blockIdx.x, nb = K >> 7;
  const IN_T* row = x + int64_t(tok) * K;
  int8_t* xq_tok = xq + int64_t(tok) * K;
  float* xs_tok = xs + int64_t(tok) * nb;
  int* xsum_tok = xsum + int64_t(tok) * nb;

  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    const uint32_t sb = rot_in > 1 ? sign_nib(sign_in, col) : 0u;
    float v[4];
    if constexpr (sizeof(IN_T) == 2) {
      uint32_t h0, h1;
      if (vec) {
        const uint2 u = *reinterpret_cast<const uint2*>(row + col);
        h0 = u.x;
        h1 = u.y;
      } else {
        h0 = uint32_t(__bfloat16_as_ushort(row[col + 0])) | (uint32_t(__bfloat16_as_ushort(row[col + 1])) << 16);
        h1 = uint32_t(__bfloat16_as_ushort(row[col + 2])) | (uint32_t(__bfloat16_as_ushort(row[col + 3])) << 16);
      }
      v[0] = __uint_as_float((h0 << 16) ^ ((sb & 1u) << 31));
      v[1] = __uint_as_float((h0 & 0xFFFF0000u) ^ (((sb >> 1) & 1u) << 31));
      v[2] = __uint_as_float((h1 << 16) ^ (((sb >> 2) & 1u) << 31));
      v[3] = __uint_as_float((h1 & 0xFFFF0000u) ^ (((sb >> 3) & 1u) << 31));
    } else {
      if (vec) {
        const float4 f = *reinterpret_cast<const float4*>(row + col);
        v[0] = flip_sign(f.x, sb);
        v[1] = flip_sign(f.y, sb >> 1);
        v[2] = flip_sign(f.z, sb >> 2);
        v[3] = flip_sign(f.w, sb >> 3);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = flip_sign(row[col + i], sb >> i);
      }
    }
    if (rot_in > 1) {
      fwht4x32(v, lane, rot_in);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= rscale;
    }
    warp_quant_block128(v, lane, xq_tok + 128 * blk, xs_tok + blk, xsum_tok + blk);
  }
}

// ================================================================ 2. Common GEMM params & epilogue
struct LinearGemmParams {
  const void* streams;
  const float* s_row;
  const uint32_t* out_signs;
  const int8_t* xq;
  const float* xs;
  const int* xsum;
  float* partials;  // nullptr when split_k == 1; [split_k, M, N] when split_k > 1
  void* out;
  int code_id;
  int M, N, K;
  int rot_out;
  int split_k;
  float unit;
  int out_bf16;
  int out_vec;
};

template <int G>
__device__ __forceinline__ void linear_epilogue(const LinearGemmParams& p, float* zs, int m0, int nrows_m, int r0,
                                                int s, float (&facc)[G][4]) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int zrow = 16 * warp + rq;
  const bool split = (p.partials != nullptr);

  float usr0 = 1.0f, usr1 = 1.0f;
  if (!split) {
    usr0 = p.unit * __ldg(p.s_row + r0 + zrow);
    usr1 = p.unit * __ldg(p.s_row + r0 + zrow + 8);
  }
  const float rso = dscale(p.rot_out);
  const uint32_t sb = (!split && p.rot_out > 1) ? sign_nib(p.out_signs, r0 + 4 * lane) : 0u;

#pragma unroll
  for (int g = 0; g < G; ++g) {
    {
      float* zA = zs + (2 * c2_lane) * kZsTok;
      float* zB = zA + kZsTok;
      zA[zrow] = facc[g][0] * usr0;
      zB[zrow] = facc[g][1] * usr0;
      zA[zrow + 8] = facc[g][2] * usr1;
      zB[zrow + 8] = facc[g][3] * usr1;
    }
    __syncthreads();
    if (8 * g + warp < nrows_m) {
      const int m = m0 + 8 * g + warp;
      const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsTok + 4 * lane);
      if (split) {
        const int64_t poff = (int64_t(s) * p.M + m) * p.N + r0 + 4 * lane;
        *reinterpret_cast<float4*>(p.partials + poff) = q4;
      } else {
        float v[4] = {q4.x, q4.y, q4.z, q4.w};
        if (p.rot_out > 1) {
          fwht4x32(v, lane, p.rot_out);
#pragma unroll
          for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * rso, sb >> i);
        }
        store_out4(p.out, int64_t(m) * p.N + r0 + 4 * lane, v, p.out_bf16 != 0, p.out_vec != 0);
      }
    }
    __syncthreads();
  }
}

// ================================================================ 3. Packed fq0p5..fq6 SM80 IMMA GEMM (N_tile = 128)
template <int TR, int NST>
struct LinPackedSmem {
  static constexpr uint32_t AST = TR * 64;
  static constexpr uint32_t WMAX_BYTES = 48u * 128u;  // fq6 (W=48): 6,144 B/stage
  static constexpr uint32_t STG_MAX = AST + WMAX_BYTES;
  static constexpr uint32_t RING_MAX = NST * STG_MAX;
  static constexpr uint32_t ZS_BYTES = 8u * kZsTok * 4u;  // 4,224 B (unioned with RING)
  static constexpr int SMEM = int(RING_MAX > ZS_BYTES ? RING_MAX : ZS_BYTES);
};

struct LinKSetup {
  const char* a_src;
  const char* w_src0;
  const char* w_src1;
  int64_t w_adv;
  uint32_t offA_g0;
  uint32_t offB_g0;
  uint32_t a_dst;
  uint32_t q00, q01, q10, q11;
  uint32_t sh, K0_lane, K1_lane, vsh;
  uint32_t fa0, fshA, fshB, fmaskA, fmaskB;
};

template <int CODE>
__device__ __forceinline__ uint32_t lin_decode_quad(uint32_t s, uint32_t fa, uint32_t fb_w, const LinKSetup& st) {
  using CT = LinCodeTraits<CODE>;
  if constexpr (CT::L == 24) s &= 0x00FFFFFFu;
  if constexpr (CT::fb == 0) {
    if constexpr (CT::mode() == kModeQ3) {
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if constexpr (CT::mode() == kModeQ2) {
      const uint32_t A = s * st.K0_lane;
      return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (CT::mode() == kModeU4V8) {
      return ((s * st.K0_lane) >> st.vsh) & 0x0F0F0F0Fu;
    } else if constexpr (CT::mode() == kModeV16Tern) {
      const uint32_t A = s * st.K0_lane;
      return ((A - ((A >> 1) & 0x55555555u)) >> st.vsh) & 0x03030303u;
    } else {
      return ((s * st.K0_lane) >> st.vsh) & 0x03030303u;
    }
  } else if constexpr (CT::fb == 3) {
    const uint32_t A = s * st.K0_lane;
    const uint32_t B = s * st.K1_lane;
    const uint32_t c = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    const uint32_t f = ((fa >> st.fshA) & st.fmaskA) | ((fb_w >> st.fshB) & st.fmaskB);
    return (c << 2) + 7u * f;
  } else {
    const uint32_t f_sc = __funnelshift_l(fa, fa, st.fshA) & CT::fmask_scaled();
    if constexpr (CT::mode() == kModeQ2) {
      const uint32_t A = s * st.K0_lane;
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + f_sc;
    } else if constexpr (CODE == 10 || CODE == 11) {
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      const uint32_t cA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      return cA + (B & 0x0F0F0F0Fu) + f_sc;
    } else if constexpr (CODE == 13) {
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      const uint32_t c = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
      return 3u * c + f_sc;
    } else {  // fq6
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      const uint32_t cA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t cB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
      return 3u * (cA + cB) + f_sc;
    }
  }
}

template <int CODE, uint32_t OFF>
__device__ __forceinline__ void lin_decode_tile(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11, uint32_t pfa,
                                                const LinKSetup& st, uint32_t& a0, uint32_t& a1) {
  using CT = LinCodeTraits<CODE>;
  const uint32_t w00 = lds32_imm<OFF>(p00);
  const uint32_t w01 = lds32_imm<OFF>(p01);
  const uint32_t w10 = lds32_imm<OFF>(p10);
  const uint32_t w11 = lds32_imm<OFF>(p11);

  if constexpr (CT::fb == 0) {
    a0 = lin_decode_quad<CODE>(__funnelshift_l(w01, w00, st.sh), 0u, 0u, st);
    a1 = lin_decode_quad<CODE>(__funnelshift_l(w11, w10, st.sh), 0u, 0u, st);
  } else if constexpr (CT::fb == 3) {
    // Unpredicated fq5 (fb=3): sub=2,3 hold u1 in fa; sub=6 (u0) and sub=7 (u2) pull u1 via xor-4 shuffle.
    const uint32_t fa_0 = lds32_imm<OFF>(pfa);
    const uint32_t fa_1 = lds32_imm<OFF + CT::fhalf()>(pfa);
    const uint32_t fb_0 = __shfl_xor_sync(0xffffffffu, fa_0, 4);
    const uint32_t fb_1 = __shfl_xor_sync(0xffffffffu, fa_1, 4);
    a0 = lin_decode_quad<CODE>(__funnelshift_l(w01, w00, st.sh), fa_0, fb_0, st);
    a1 = lin_decode_quad<CODE>(__funnelshift_l(w11, w10, st.sh), fa_1, fb_1, st);
  } else {
    const uint32_t fa_0 = lds32_imm<OFF>(pfa);
    const uint32_t fa_1 = lds32_imm<OFF + CT::fhalf()>(pfa);
    a0 = lin_decode_quad<CODE>(__funnelshift_l(w01, w00, st.sh), fa_0, 0u, st);
    a1 = lin_decode_quad<CODE>(__funnelshift_l(w11, w10, st.sh), fa_1, 0u, st);
  }
}

template <int CODE, int TR, int NST, int G>
__device__ __forceinline__ void run_lin_kloop(const LinearGemmParams& p, const uint32_t sm, LinKSetup st, int m0,
                                              int nrows_m, int nb_K, int b_lo, int b_cnt, float (&facc)[G][4]) {
  static_assert(G == 1 || (G % 2) == 0, "run_lin_kloop requires G == 1 or even G");
  using Sm = LinPackedSmem<TR, NST>;
  using CT = LinCodeTraits<CODE>;
  constexpr uint32_t AST = Sm::AST;
  constexpr int OVEC_G = 8 * G * 4;
  constexpr int WVEC = CT::WVEC;
  constexpr uint32_t STG = AST + CT::WBYTES;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t KT_STRIDE = CT::kt_stride;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31;
  const int nchunk = b_cnt * 2;
  const uint32_t w_dst0 = sm + AST + uint32_t(tid * 16);
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  auto load = [&]() {
    if (tid < OVEC_G) {
      cp16_full(st.a_dst + ld_off, st.a_src);
      st.a_src += 64;
    }
    if constexpr (WVEC >= 256) {
      cp16_evict_first(w_dst0 + ld_off, st.w_src0, w_pol);
      st.w_src0 += st.w_adv;
    } else {
      if (tid < WVEC) {
        cp16_evict_first(w_dst0 + ld_off, st.w_src0, w_pol);
        st.w_src0 += st.w_adv;
      }
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) {
        cp16_evict_first(w_dst0 + 4096u + ld_off, st.w_src1, w_pol);
        st.w_src1 += st.w_adv;
      }
    }
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3;
  const int c2_lane = lane & 3;

  int iacc[G][4];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&](uint32_t rd) {
    const uint32_t srd = sm + rd;
    const uint32_t p00 = st.q00 + rd, p01 = st.q01 + rd, p10 = st.q10 + rd, p11 = st.q11 + rd;
    const uint32_t pfa = st.fa0 + rd;
    if constexpr (G == 1) {
      uint32_t b1[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      uint32_t a[4];
      lin_decode_tile<CODE, 0u>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      lin_decode_tile<CODE, KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[0], b1[1]);
      lin_decode_tile<CODE, 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      lin_decode_tile<CODE, 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        constexpr uint32_t K0 = uint32_t(2 * HF) * KT_STRIDE;
        constexpr uint32_t K1 = uint32_t(2 * HF + 1) * KT_STRIDE;
        uint32_t a[4];
        lin_decode_tile<CODE, K0>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
        lin_decode_tile<CODE, K1>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G; g += 2) {
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          mma_u8s8(iacc[g], a, b[0], b[1]);
          mma_u8s8(iacc[g + 1], a, b[2], b[3]);
        }
      };
      run_hf.template operator()<0>();
      run_hf.template operator()<1>();
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load();
    cp_commit();
  }

  uint32_t rd = 0;
  for (int b = 0; b < b_cnt; ++b) {
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load();
    cp_commit();
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();

    float sA_0 = 0.0f, sB_0 = 0.0f;
    int sumA_0 = 0, sumB_0 = 0;
    if constexpr (G == 1) {
      const uint32_t iA = st.offA_g0 + uint32_t(b);
      const uint32_t iB = st.offB_g0 + uint32_t(b);
      sA_0 = __ldg(p.xs + iA);
      sB_0 = __ldg(p.xs + iB);
      sumA_0 = __ldg(p.xsum + iA);
      sumB_0 = __ldg(p.xsum + iB);
    }

    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    const int blk_k = b_lo + b;
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float sA_v, sB_v;
      int sumA_v, sumB_v;
      if constexpr (G == 1) {
        sA_v = sA_0;
        sB_v = sB_0;
        sumA_v = sumA_0;
        sumB_v = sumB_0;
      } else {
        const int rA = 8 * g + 2 * c2_lane;
        const int rB = rA + 1;
        const int idxA = m0 + (rA < nrows_m ? rA : 0);
        const int idxB = m0 + (rB < nrows_m ? rB : 0);
        const int64_t oA = int64_t(idxA) * nb_K + blk_k;
        const int64_t oB = int64_t(idxB) * nb_K + blk_k;
        sA_v = __ldg(p.xs + oA);
        sB_v = __ldg(p.xs + oB);
        sumA_v = __ldg(p.xsum + oA);
        sumB_v = __ldg(p.xsum + oB);
      }

      if constexpr ((CT::c2 & 1) == 0) {
        constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
        const uint32_t mbA = kBiasBits - c_int * uint32_t(sumA_v);
        const uint32_t mbB = kBiasBits - c_int * uint32_t(sumB_v);
        const float v0 = __fsub_rn(__uint_as_float(uint32_t(iacc[g][0]) + mbA), kBiasF);
        const float v1 = __fsub_rn(__uint_as_float(uint32_t(iacc[g][1]) + mbB), kBiasF);
        const float v2 = __fsub_rn(__uint_as_float(uint32_t(iacc[g][2]) + mbA), kBiasF);
        const float v3 = __fsub_rn(__uint_as_float(uint32_t(iacc[g][3]) + mbB), kBiasF);
        facc[g][0] = fmaf(v0, sA_v, facc[g][0]);
        facc[g][1] = fmaf(v1, sB_v, facc[g][1]);
        facc[g][2] = fmaf(v2, sA_v, facc[g][2]);
        facc[g][3] = fmaf(v3, sB_v, facc[g][3]);
      } else {
        const uint32_t mbA = kBiasBits - uint32_t(CT::c2) * uint32_t(sumA_v);
        const uint32_t mbB = kBiasBits - uint32_t(CT::c2) * uint32_t(sumB_v);
        const float hsA = 0.5f * sA_v, hsB = 0.5f * sB_v;
        const uint32_t u0 = uint32_t(iacc[g][0]);
        const uint32_t u1 = uint32_t(iacc[g][1]);
        const uint32_t u2 = uint32_t(iacc[g][2]);
        const uint32_t u3 = uint32_t(iacc[g][3]);
        const float v0 = __fsub_rn(__uint_as_float(u0 + u0 + mbA), kBiasF);
        const float v1 = __fsub_rn(__uint_as_float(u1 + u1 + mbB), kBiasF);
        const float v2 = __fsub_rn(__uint_as_float(u2 + u2 + mbA), kBiasF);
        const float v3 = __fsub_rn(__uint_as_float(u3 + u3 + mbB), kBiasF);
        facc[g][0] = fmaf(v0, hsA, facc[g][0]);
        facc[g][1] = fmaf(v1, hsB, facc[g][1]);
        facc[g][2] = fmaf(v2, hsA, facc[g][2]);
        facc[g][3] = fmaf(v3, hsB, facc[g][3]);
      }
      iacc[g][0] = 0;
      iacc[g][1] = 0;
      iacc[g][2] = 0;
      iacc[g][3] = 0;
    }
  }
}

// Grid: (N / 128, (M + TR - 1) / TR, split_k)
template <int TR, int NST, int G, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) linear_packed_kernel(const LinearGemmParams p) {
  using Sm = LinPackedSmem<TR, NST>;
  constexpr int OVEC_G = 8 * G * 4;
  constexpr uint32_t AST = Sm::AST;

  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));

  const int nblk = int(blockIdx.x);
  const int m0 = int(blockIdx.y) * TR;
  const int s = int(blockIdx.z);
  const int r0 = 128 * nblk;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int code = p.code_id;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NT_mat = p.N >> 4;
  const int nb_K = p.K >> 7;
  const int S = p.split_k;
  const int b_lo = (s * nb_K) / S;
  const int b_hi = ((s + 1) * nb_K) / S;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;
  const int kt0 = b_lo * 8;

  LinKSetup st{};
  st.a_src = reinterpret_cast<const char*>(p.xq);
  st.a_dst = sm;
  if (tid < OVEC_G) {
    const int r = tid >> 2, c = tid & 3;
    const int rs = r < nrows_m ? r : 0;
    const int64_t idx = int64_t(m0 + rs);
    st.a_src = reinterpret_cast<const char*>(p.xq) + idx * p.K + int64_t(kt0) * 16 + c * 16;
    st.a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  const int W = code_words(code);
  const int V = code_v(code);
  const int Wc = code_wc(code);
  const int kSc = code_ksc(code);
  const int fb = code_fbits(code);
  const int mode = code_mode(code);

  const int WVEC = 8 * W;
  const uint32_t* streams_u32 = reinterpret_cast<const uint32_t*>(p.streams);
  const char* wbase = reinterpret_cast<const char*>(streams_u32 + int64_t(kt0) * NT_mat * W);
  st.w_adv = int64_t(4) * NT_mat * W * 4;
  const uint32_t div_hw = kDivHalfW[code];
  const int nt0 = 8 * nblk;
  auto make_wsrc = [&](int wv) -> const char* {
    const int v_kt = 2 * W;
    const int kt_loc = int((uint32_t(wv >> 2) * div_hw) >> 16);
    const int iv = wv - kt_loc * v_kt;
    return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
  };
  st.w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
  st.w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;

  const int q_shift = (V == 16) ? 2 : (V == 8) ? 1 : 0;
  const int t0 = lane >> q_shift;
  const int qi = lane & ((1 << q_shift) - 1);
  const int ph = t0 & 3;
  int b0 = (t0 + 1) * kSc - 32;
  if (b0 < 0) b0 += 32 * Wc;
  const int w0 = b0 >> 5;
  const int w1 = (w0 + 1 == Wc) ? 0 : (w0 + 1);
  const int whalf = Wc >> 1;
  const int w0h = (w0 + whalf >= Wc) ? (w0 + whalf - Wc) : (w0 + whalf);
  const int w1h = (w1 + whalf >= Wc) ? (w1 + whalf - Wc) : (w1 + whalf);
  st.sh = uint32_t(b0 & 31);
  st.K0_lane = (mode == kModeQ2 && V == 8 && qi == 1) ? codec_k1(ph) : codec_k0(ph);
  st.K1_lane = codec_k1(ph);
  st.vsh = uint32_t((V == 16) ? (2 * qi) : (4 * qi));

  const uint32_t wb = sm + AST + uint32_t(warp * 4 * W);
  st.q00 = wb + uint32_t(4 * w0);
  st.q01 = wb + uint32_t(4 * w1);
  st.q10 = wb + uint32_t(4 * w0h);
  st.q11 = wb + uint32_t(4 * w1h);

  st.fa0 = wb + uint32_t(4 * Wc);
  st.fshA = 0u;
  st.fshB = 0u;
  st.fmaskA = 0u;
  st.fmaskB = 0u;
  if (fb == 1) {
    st.fa0 += uint32_t(4 * (lane >> 3));
    st.fshA = uint32_t((3 - (lane & 7)) & 31);
  } else if (fb == 2) {
    st.fa0 += uint32_t(4 * (lane >> 2));
    st.fshA = uint32_t((2 - 2 * (lane & 3)) & 31);
  } else if (fb == 3) {
    const int g0 = 3 * (lane >> 3);
    const int sub = lane & 7;
    if (sub < 6) {
      st.fa0 += uint32_t(4 * (g0 + (sub >> 1)));
      st.fshA = uint32_t(3 * (sub & 1));
      st.fmaskA = 0x07070707u;
    } else if (sub == 6) {
      st.fa0 += uint32_t(4 * g0);
      st.fshA = 6u;
      st.fmaskA = 0x03030303u;
      st.fshB = 4u;
      st.fmaskB = 0x04040404u;
    } else {
      // sub == 7 loads u2 (g0 + 2) as fa and pulls u1 from lane sub=3 (7 ^ 4) via __shfl_xor_sync(fa, 4).
      st.fa0 += uint32_t(4 * (g0 + 2));
      st.fshA = 5u;
      st.fmaskA = 0x06060606u;
      st.fshB = 7u;
      st.fmaskB = 0x01010101u;
    }
  } else if (fb == 4) {
    st.fa0 += uint32_t(4 * (lane >> 1));
    st.fshA = uint32_t((2 - 4 * (lane & 1)) & 31);
  }

  if constexpr (G == 1) {
    const int c2_lane = lane & 3;
    const int rA = 2 * c2_lane, rB = rA + 1;
    const int idxA = m0 + (rA < nrows_m ? rA : 0);
    const int idxB = m0 + (rB < nrows_m ? rB : 0);
    st.offA_g0 = uint32_t(idxA * nb_K + b_lo);
    st.offB_g0 = uint32_t(idxB * nb_K + b_lo);
  }

  float facc[G][4];
  switch (code) {
    case 0:  run_lin_kloop<0,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 1:  run_lin_kloop<1,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 2:  run_lin_kloop<2,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 3:  run_lin_kloop<3,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 4:  run_lin_kloop<4,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 5:  run_lin_kloop<5,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 6:  run_lin_kloop<6,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 7:  run_lin_kloop<7,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 8:  run_lin_kloop<8,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 9:  run_lin_kloop<9,  TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 10: run_lin_kloop<10, TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 11: run_lin_kloop<11, TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 12: run_lin_kloop<12, TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 13: run_lin_kloop<13, TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    default: run_lin_kloop<14, TR, NST, G>(p, sm, st, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
  }

  cp_wait<0>();
  __syncthreads();
  linear_epilogue<G>(p, reinterpret_cast<float*>(smraw), m0, nrows_m, r0, s, facc);
}

// ================================================================ 4. Dedicated plain8 (code_id = 15) SM80 IMMA GEMM
// Unpacked [N, K] row-major uint8 -> cp.async.cg.L2::evict_first -> XOR-swizzled SMEM -> ldmatrix.x4 -> mma.m16n8k32.u8.s8.
// Uses SMEM-staged xs/xsum, mma_u8s8_init, non-overlapping a[4], and g < g_req -> OCC=3 (REG<=80, STACK=0) even at TR=32!
template <int TR, int NST>
struct LinPlain8Smem {
  static constexpr uint32_t AST = TR * 64;
  static constexpr uint32_t META_STG = (uint32_t(TR * 4) + 127u) & ~127u;  // 128 B/stage (xsum on even, xs on odd)
  static constexpr uint32_t W_OFF = AST + META_STG;
  static constexpr uint32_t WBYTES = 128u * 64u;  // 8,192 B/stage (128 output rows x 64 K-bytes)
  static constexpr uint32_t STG = W_OFF + WBYTES;
  static constexpr uint32_t RING = NST * STG;
  static constexpr uint32_t ZS_BYTES = 8u * kZsTok * 4u;
  static constexpr int SMEM = int(RING > ZS_BYTES ? RING : ZS_BYTES);
};

template <int TR, int NST, int G, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) linear_plain8_kernel(const LinearGemmParams p) {
  static_assert(G == 1 || (G % 2) == 0, "linear_plain8_kernel requires G == 1 or even G");
  using Sm = LinPlain8Smem<TR, NST>;
  constexpr int OVEC_G = 8 * G * 4;
  constexpr uint32_t META_OFF = Sm::AST;
  constexpr uint32_t W_OFF = Sm::W_OFF;
  constexpr uint32_t STG = Sm::STG;
  constexpr uint32_t RING = Sm::RING;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));

  const int nblk = int(blockIdx.x);
  const int m0 = int(blockIdx.y) * TR;
  const int s = int(blockIdx.z);
  const int r0 = 128 * nblk;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nb_K = p.K >> 7;
  const int S = p.split_k;
  const int b_lo = (s * nb_K) / S;
  const int b_hi = ((s + 1) * nb_K) / S;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;
  const int nchunk = b_cnt * 2;
  const int k0 = b_lo * 128;
  const int g_req = (nrows_m + 7) >> 3;

  const char* a_src = reinterpret_cast<const char*>(p.xq);
  uint32_t a_dst = sm;
  if (tid < OVEC_G) {
    const int r = tid >> 2, c = tid & 3;
    const int rs = r < nrows_m ? r : 0;
    a_src = reinterpret_cast<const char*>(p.xq) + int64_t(m0 + rs) * p.K + k0 + c * 16;
    a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  const int m_meta = m0 + (tid < nrows_m ? tid : 0);
  const int64_t meta_off = int64_t(m_meta) * nb_K + b_lo;
  const float* xs_src = p.xs + meta_off;
  const int* xsum_src = p.xsum + meta_off;

  // 128 weight rows x 64 B = 512 16B vectors = 2 vectors/thread (rows 0..63 and rows 64..127).
  const int wr0 = tid >> 2, wc = tid & 3;
  const char* w_base = reinterpret_cast<const char*>(p.streams);
  const int64_t r64_stride = int64_t(64) * p.K;
  const char* w_src0 = w_base + int64_t(r0 + wr0) * p.K + k0 + wc * 16;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm + W_OFF + uint32_t((wr0 + 64) * 64 + ((wc ^ (((wr0 + 64) >> 1) & 3)) * 16));
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if (tid < OVEC_G) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    cp16_evict_first(w_dst1 + ld_off, w_src0 + r64_stride, w_pol);
    w_src0 += 64;
    if (tid < TR) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm + META_OFF + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
      else cp4_ca(mdst, xs_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  // Precompute XOR-swizzled ldmatrix addresses for weight warp tile (16 rows x 32 B per hf in {0, 1}).
  const int wr_loc = lane & 15;
  const int w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3;
  const int c2_lane = lane & 3;

  int iacc[G][4];
  float facc[G][4];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    const int* s_xsum = reinterpret_cast<const int*>(smraw + META_OFF + rd);
    if constexpr (G == 1) {
      uint32_t a0[4], a1[4], b1[4];
      ldm4(wa_off0 + rd, a0);
      ldm4(wa_off1 + rd, a1);
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      if constexpr (IS_FIRST) {
        const int r0A = 2 * c2_lane;
        mma_u8s8_init(iacc[0], a0, b1[0], b1[1], kBiasBits - (uint32_t(s_xsum[r0A]) << 7),
                      kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7));
      } else {
        mma_u8s8(iacc[0], a0, b1[0], b1[1]);
      }
      mma_u8s8(iacc[0], a1, b1[2], b1[3]);
    } else {
      const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
      const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);
      uint32_t a[4];
      ldm4(wa_off0 + rd, a);
#pragma unroll
      for (int g = 0; g + 1 < G; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        if constexpr (IS_FIRST) {
          const int r0A = 8 * g + 2 * c2_lane;
          const int r1A = r0A + 8;
          mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - (uint32_t(s_xsum[r0A]) << 7),
                        kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7));
          if (g + 1 < g_req) {
            mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - (uint32_t(s_xsum[r1A]) << 7),
                          kBiasBits - (uint32_t(s_xsum[r1A + 1]) << 7));
          }
        } else {
          mma_u8s8(iacc[g], a, b[0], b[1]);
          if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
        }
      }
      ldm4(wa_off1 + rd, a);
#pragma unroll
      for (int g = 0; g + 1 < G; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec1, b);
        mma_u8s8(iacc[g], a, b[0], b[1]);
        if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
      }
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load();
    cp_commit();
  }

  uint32_t rd = 0;
  for (int b = 0; b < b_cnt; ++b) {
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load();
    cp_commit();
    compute_stage.template operator()<true>(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();
    compute_stage.template operator()<false>(rd);

    const float* s_xs = reinterpret_cast<const float*>(smraw + META_OFF + rd);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      if (G > 1 && g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_xs + rA);
      facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
      facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
      facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
      facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }

  cp_wait<0>();
  __syncthreads();
  linear_epilogue<G>(p, reinterpret_cast<float*>(smraw), m0, nrows_m, r0, s, facc);
}

// ================================================================ 4b. Wave A: 1-Launch Self-Resetting Linear & Dual-sign_in Fused Plain8
// Eliminates separate prep + split_epi launches (3->1 for wo_b/wq_b/idx.wq_b; 7->1 for fused_wqa_wkv).
struct OneLaunchWsDev {
  std::atomic<bool> init{false};
  int* kcnt = nullptr;     // [kOneLaunchMaxUnits], pre-zeroed, self-resetting (0 -> S -> 0)
  float* parts = nullptr;  // [kOneLaunchMaxSlots * kOneLaunchSlotFloats] (8 MiB)
};

OneLaunchWsDev g_onelaunch_ws[64];
std::mutex g_onelaunch_mu;

inline int current_dev_idx() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  return dev;
}

inline bool has_onelaunch_ws(int dev) {
  if (dev < 0 || dev >= 64) dev = 0;
  return g_onelaunch_ws[dev].init.load(std::memory_order_acquire);
}

OneLaunchWsDev* get_or_init_onelaunch_ws(int dev, cudaStream_t st) {
  if (dev < 0 || dev >= 64) dev = 0;
  OneLaunchWsDev& slot = g_onelaunch_ws[dev];
  if (slot.init.load(std::memory_order_acquire)) return &slot;

  // Never call cudaMalloc during CUDA graph stream capture; wait for eager warmup.
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lk(g_onelaunch_mu);
  if (slot.init.load(std::memory_order_relaxed)) return &slot;
  int* kcnt = nullptr;
  float* parts = nullptr;
  const size_t kcnt_bytes = size_t(kOneLaunchMaxUnits) * sizeof(int);
  const size_t parts_bytes = size_t(kOneLaunchMaxSlots) * size_t(kOneLaunchSlotFloats) * sizeof(float);
  C10_CUDA_CHECK(cudaMalloc(&kcnt, kcnt_bytes));
  C10_CUDA_CHECK(cudaMalloc(&parts, parts_bytes));
  C10_CUDA_CHECK(cudaMemsetAsync(kcnt, 0, kcnt_bytes, st));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  slot.kcnt = kcnt;
  slot.parts = parts;
  slot.init.store(true, std::memory_order_release);
  return &slot;
}

inline bool onelaunch_env_enabled() {
  const char* env = std::getenv("VLLM_FITQ2_LINEAR_ONELAUNCH");
  return !(env != nullptr && env[0] == '0' && env[1] == '\0');
}

int choose_onelaunch_split_k(int base_u, int nb_K, int sms) {
  if (base_u <= 0 || base_u >= sms || nb_K < 4) return 1;
  const int min_blks = (nb_K <= 12) ? 2 : 3;
  const int max_s_k = nb_K / min_blks;
  const int max_s_mem = kOneLaunchMaxSlots / base_u;
  const int max_s = std::min({max_s_k, max_s_mem, kMaxSplitK});
  if (max_s <= 1) return 1;

  // Prefer an exact 1-wave split (grid <= sms, nb_K % s == 0, >= 80% SM fill, e.g. fused_wqa_wkv 14*8=112).
  const int s1 = std::min(sms / base_u, max_s);
  if (s1 >= 2 && base_u * s1 >= (sms * 4) / 5 && (nb_K % s1) == 0) return s1;

  int s = std::min((2 * sms) / base_u, max_s);
  while (s > 1 && ((nb_K + s - 1) / s) == ((nb_K + s - 2) / (s - 1))) --s;
  return std::max(1, s);
}

struct LinearOneLaunchParams {
  const void* x;
  const void* streams;
  const float* s_row;
  const uint32_t* sign_in;
  const uint32_t* out_signs;
  int* kcnt;
  float* parts;
  void* out;
  int code_id;
  int M, N, K;
  int rot_in, rot_out;
  int split_k;
  float unit, rscale_in;
  int x_bf16, x_vec, out_bf16, out_vec;
};

struct FusedDualPlain8Params {
  const void* x;
  const void* streams_a;
  const float* s_row_a;
  const uint32_t* sign_in_a;
  const uint32_t* out_signs_a;
  const void* streams_b;
  const float* s_row_b;
  const uint32_t* sign_in_b;
  const uint32_t* out_signs_b;
  int* kcnt;
  float* parts;
  void* out;
  int M, N_a, N_b, K;
  int n_tiles_a;
  int rot_in_a, rot_out_a;
  int rot_in_b, rot_out_b;
  int split_k;
  float unit_a, rscale_in_a;
  float unit_b, rscale_in_b;
  int x_bf16, x_vec, out_bf16, out_vec;
};

template <int TR, int NST, bool IS_PLAIN8>
struct OneLaunchSmem {
  static constexpr uint32_t HDR_BYTES = 128u;
  static constexpr uint32_t A_HALF_BYTES = uint32_t(TR * 64);
  static constexpr uint32_t A_BLK_BYTES = uint32_t(TR * 128);
  static constexpr uint32_t SC_BLK_BYTES = uint32_t(TR * 8);
  static constexpr uint32_t A_SLOT_BYTES = ((A_BLK_BYTES + SC_BLK_BYTES + 127u) & ~127u);
  static constexpr uint32_t A_TOTAL_BYTES = 2u * A_SLOT_BYTES;
  static constexpr uint32_t ZS_BYTES = 8u * kZsTok * 4u;

  static constexpr int smem_bytes(int W) {
    const uint32_t w_stg = IS_PLAIN8 ? (128u * 64u) : (uint32_t(W) * 128u);
    const uint32_t u = A_TOTAL_BYTES + uint32_t(NST) * w_stg;
    return int(HDR_BYTES + (u > ZS_BYTES ? u : ZS_BYTES));
  }
};

template <int TR>
__device__ __forceinline__ void onelaunch_quant_block128_smem(const void* x, int K, int x_bf16, int x_vec,
                                                              const uint32_t* sign_in, int rot_in, float rscale_in,
                                                              unsigned char* slot_base, int m0, int nrows_m,
                                                              int blk_k) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr uint32_t HALF_BYTES = uint32_t(TR * 64);
  constexpr uint32_t A_BYTES = uint32_t(TR * 128);
  float* s_xs = reinterpret_cast<float*>(slot_base + A_BYTES);
  int* s_xsum = reinterpret_cast<int*>(slot_base + A_BYTES + TR * 4);

  const int col0 = blk_k * 128;
  const int c_full = lane >> 2;
  const int half = c_full >> 2;
  const int c = c_full & 3;
  const int sub = lane & 3;

#pragma unroll
  for (int rp = 0; rp < TR / 8; ++rp) {
    const int r = 8 * rp + warp;
    const int m_idx = m0 + (r < nrows_m ? r : 0);
    const void* x_row = x_bf16
                            ? static_cast<const void*>(reinterpret_cast<const __nv_bfloat16*>(x) + int64_t(m_idx) * K)
                            : static_cast<const void*>(reinterpret_cast<const float*>(x) + int64_t(m_idx) * K);
    float v[4];
    load_in4_signed(x_row, col0 + 4 * lane, sign_in, rot_in, x_bf16 != 0, x_vec != 0, v);
    if (rot_in > 1) {
      fwht4x32(v, lane, rot_in);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= rscale_in;
    }
    uint32_t q4 = 0u;
    float sc = 0.0f;
    int bsum = 0;
    warp_quant_block128_pack(v, lane, q4, sc, bsum);
    const uint32_t dst_off = uint32_t(half) * HALF_BYTES + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16) + sub * 4);
    *reinterpret_cast<uint32_t*>(slot_base + dst_off) = q4;
    if (lane == 0) {
      s_xs[r] = sc;
      s_xsum[r] = bsum;
    }
  }
}

template <int G_TOK>
__device__ __forceinline__ void onelaunch_epilogue(unsigned char* smraw, int* kcnt, float* parts, void* out,
                                                   const float* sr_local, const uint32_t* os_local, int r0_local,
                                                   int out_col0, int out_stride, int m0, int nrows_m, int s,
                                                   int split_k, int ub, int rot_out, float unit, int out_bf16,
                                                   int out_vec, float (&facc)[G_TOK][4]) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int zrow = 16 * warp + rq;
  const int g_req = (nrows_m + 7) >> 3;

  if (split_k > 1) {
    const int64_t split_stride = int64_t(1024) * G_TOK;
    float4* mine = reinterpret_cast<float4*>(parts + (int64_t(ub) * split_k + s) * split_stride);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      mine[g * kThreads + tid] = make_float4(facc[g][0], facc[g][1], facc[g][2], facc[g][3]);
    }
    __threadfence();
    __syncthreads();
    int* s_flag = reinterpret_cast<int*>(smraw);
    if (tid == 0) {
      const bool last = (atomic_add_acq_rel_gpu(kcnt + ub, 1) == split_k - 1);
      if (last) atomicExch(kcnt + ub, 0);
      s_flag[0] = last ? 1 : 0;
    }
    __syncthreads();
    if (!s_flag[0]) return;
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) facc[g][0] = facc[g][1] = facc[g][2] = facc[g][3] = 0.0f;
    for (int o = 0; o < split_k; ++o) {
      const float4* oth = reinterpret_cast<const float4*>(parts + (int64_t(ub) * split_k + o) * split_stride);
#pragma unroll
      for (int g = 0; g < G_TOK; ++g) {
        if (G_TOK > 1 && g >= g_req) break;
        const float4 x4 = ldg_cg_f4(oth + g * kThreads + tid);
        facc[g][0] += x4.x;
        facc[g][1] += x4.y;
        facc[g][2] += x4.z;
        facc[g][3] += x4.w;
      }
    }
  }

  const float usr0 = unit * __ldg(sr_local + r0_local + zrow);
  const float usr1 = unit * __ldg(sr_local + r0_local + zrow + 8);
  const float rso = dscale(rot_out);
  const uint32_t sb = (rot_out > 1) ? sign_nib(os_local, r0_local + 4 * lane) : 0u;
  float* zs = reinterpret_cast<float*>(smraw + 128u);

#pragma unroll
  for (int g = 0; g < G_TOK; ++g) {
    if (G_TOK > 1 && g >= g_req) break;
    {
      float* zA = zs + (2 * c2_lane) * kZsTok;
      float* zB = zA + kZsTok;
      zA[zrow] = facc[g][0] * usr0;
      zB[zrow] = facc[g][1] * usr0;
      zA[zrow + 8] = facc[g][2] * usr1;
      zB[zrow + 8] = facc[g][3] * usr1;
    }
    __syncthreads();
    if (8 * g + warp < nrows_m) {
      const int m = m0 + 8 * g + warp;
      const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsTok + 4 * lane);
      float v[4] = {q4.x, q4.y, q4.z, q4.w};
      if (rot_out > 1) {
        fwht4x32(v, lane, rot_out);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * rso, sb >> i);
      }
      store_out4(out, int64_t(m) * out_stride + out_col0 + 4 * lane, v, out_bf16 != 0, out_vec != 0);
    }
    __syncthreads();
  }
}

// 1-launch plain8 GEMM core shared by linear_onelaunch_plain8_kernel and fused_dual_plain8_kernel.
template <int TR, int NST, int G_TOK>
__device__ __forceinline__ void run_onelaunch_plain8_core(
    const void* x, const char* w_base, int K, int x_bf16, int x_vec, const uint32_t* sign_in, int rot_in,
    float rscale_in, int r0_local, int m0, int nrows_m, int b_lo, int b_cnt, unsigned char* smraw, uint32_t sm_base,
    float (&facc)[G_TOK][4]) {
  using Sm = OneLaunchSmem<TR, NST, true>;
  constexpr uint32_t A_HALF = Sm::A_HALF_BYTES;
  constexpr uint32_t A_SLOT = Sm::A_SLOT_BYTES;
  constexpr uint32_t A_TOT = Sm::A_TOTAL_BYTES;
  constexpr uint32_t W_STG = 128u * 64u;
  constexpr uint32_t W_RING = uint32_t(NST) * W_STG;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nchunk = b_cnt * 2;
  const int k0 = b_lo * 128;
  const int g_req = (nrows_m + 7) >> 3;

  const int wr0 = tid >> 2, wc = tid & 3;
  const int64_t r64_stride = int64_t(64) * K;
  const char* w_src0 = w_base + int64_t(r0_local + wr0) * K + k0 + wc * 16;
  const uint32_t w_dst0 = sm_base + A_TOT + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm_base + A_TOT + uint32_t((wr0 + 64) * 64 + ((wc ^ (((wr0 + 64) >> 1) & 3)) * 16));
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  auto load_w = [&]() {
    cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    cp16_evict_first(w_dst1 + ld_off, w_src0 + r64_stride, w_pol);
    w_src0 += 64;
    ld_off = (ld_off + W_STG == W_RING) ? 0u : ld_off + W_STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm_base + A_TOT + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm_base + A_TOT + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;

  int iacc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t w_rd, uint32_t sA_half, const int* s_xsum) {
    if constexpr (G_TOK == 1) {
      uint32_t a0[4], a1[4], b1[4];
      ldm4(wa_off0 + w_rd, a0);
      ldm4(wa_off1 + w_rd, a1);
      ldm4(sA_half + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      if constexpr (IS_FIRST) {
        const int r0A = 2 * c2_lane;
        mma_u8s8_init(iacc[0], a0, b1[0], b1[1], kBiasBits - (uint32_t(s_xsum[r0A]) << 7),
                      kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7));
      } else {
        mma_u8s8(iacc[0], a0, b1[0], b1[1]);
      }
      mma_u8s8(iacc[0], a1, b1[2], b1[3]);
    } else {
      const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
      const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);
      uint32_t a[4];
      ldm4(wa_off0 + w_rd, a);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(sA_half + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        if constexpr (IS_FIRST) {
          const int r0A = 8 * g + 2 * c2_lane;
          const int r1A = r0A + 8;
          mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - (uint32_t(s_xsum[r0A]) << 7),
                        kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7));
          if (g + 1 < g_req) {
            mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - (uint32_t(s_xsum[r1A]) << 7),
                          kBiasBits - (uint32_t(s_xsum[r1A + 1]) << 7));
          }
        } else {
          mma_u8s8(iacc[g], a, b[0], b[1]);
          if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
        }
      }
      ldm4(wa_off1 + w_rd, a);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(sA_half + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec1, b);
        mma_u8s8(iacc[g], a, b[0], b[1]);
        if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
      }
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load_w();
    cp_commit();
  }

  uint32_t w_rd = 0;
  for (int b = 0; b < b_cnt; ++b) {
    unsigned char* a_slot_ptr = smraw + Sm::HDR_BYTES + uint32_t(b & 1) * A_SLOT;
    const uint32_t a_slot_sm = sm_base + uint32_t(b & 1) * A_SLOT;
    onelaunch_quant_block128_smem<TR>(x, K, x_bf16, x_vec, sign_in, rot_in, rscale_in, a_slot_ptr, m0, nrows_m,
                                      b_lo + b);

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load_w();
    cp_commit();
    const int* s_xsum = reinterpret_cast<const int*>(a_slot_ptr + Sm::A_BLK_BYTES + TR * 4);
    compute_stage.template operator()<true>(w_rd, a_slot_sm, s_xsum);
    w_rd = (w_rd + W_STG == W_RING) ? 0u : w_rd + W_STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load_w();
    cp_commit();
    compute_stage.template operator()<false>(w_rd, a_slot_sm + A_HALF, s_xsum);
    w_rd = (w_rd + W_STG == W_RING) ? 0u : w_rd + W_STG;

    const float* s_xs = reinterpret_cast<const float*>(a_slot_ptr + Sm::A_BLK_BYTES);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_xs + rA);
      facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
      facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
      facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
      facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
    }
  }
}

template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) linear_onelaunch_plain8_kernel(const LinearOneLaunchParams p) {
  using Sm = OneLaunchSmem<TR, NST, true>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int s = int(blockIdx.z);
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;

  float facc[G_TOK][4];
  run_onelaunch_plain8_core<TR, NST, G_TOK>(p.x, reinterpret_cast<const char*>(p.streams), p.K, p.x_bf16, p.x_vec,
                                            p.sign_in, p.rot_in, p.rscale_in, 128 * nblk, m0, nrows_m, b_lo, b_cnt,
                                            smraw, sm_base, facc);
  cp_wait<0>();
  __syncthreads();
  const int n_tiles = p.N >> 7;
  const int ub = mblk * n_tiles + nblk;
  onelaunch_epilogue<G_TOK>(smraw, p.kcnt, p.parts, p.out, p.s_row, p.out_signs, 128 * nblk, 128 * nblk, p.N, m0,
                            nrows_m, s, p.split_k, ub, p.rot_out, p.unit, p.out_bf16, p.out_vec, facc);
}

// 1-launch dual-sign_in fused plain8 kernel (e.g. L*.attn.wq_a [1280,5120] + L*.attn.wkv [512,5120]).
// Reads X once from L2, quantizes with sign_in_a for nblk < n_tiles_a and sign_in_b for nblk >= n_tiles_a,
// runs self-resetting Split-K, and writes directly to [M, N_a + N_b] (1 launch vs 7!).
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) fused_dual_plain8_kernel(const FusedDualPlain8Params p) {
  using Sm = OneLaunchSmem<TR, NST, true>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int s = int(blockIdx.z);
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;

  const bool is_b = (nblk >= p.n_tiles_a);
  const int loc_nblk = is_b ? (nblk - p.n_tiles_a) : nblk;
  const char* w_base = reinterpret_cast<const char*>(is_b ? p.streams_b : p.streams_a);
  const float* sr_ptr = is_b ? p.s_row_b : p.s_row_a;
  const uint32_t* sin_ptr = is_b ? p.sign_in_b : p.sign_in_a;
  const uint32_t* os_ptr = is_b ? p.out_signs_b : p.out_signs_a;
  const int rot_in = is_b ? p.rot_in_b : p.rot_in_a;
  const int rot_out = is_b ? p.rot_out_b : p.rot_out_a;
  const float unit = is_b ? p.unit_b : p.unit_a;
  const float rscale_in = is_b ? p.rscale_in_b : p.rscale_in_a;

  float facc[G_TOK][4];
  run_onelaunch_plain8_core<TR, NST, G_TOK>(p.x, w_base, p.K, p.x_bf16, p.x_vec, sin_ptr, rot_in, rscale_in,
                                            128 * loc_nblk, m0, nrows_m, b_lo, b_cnt, smraw, sm_base, facc);
  cp_wait<0>();
  __syncthreads();
  const int n_tiles_tot = (p.N_a + p.N_b) >> 7;
  const int ub = mblk * n_tiles_tot + nblk;
  onelaunch_epilogue<G_TOK>(smraw, p.kcnt, p.parts, p.out, sr_ptr, os_ptr, 128 * loc_nblk, 128 * nblk, p.N_a + p.N_b,
                            m0, nrows_m, s, p.split_k, ub, rot_out, unit, p.out_bf16, p.out_vec, facc);
}

// 1-launch packed (fq0p5..fq6) inner K-loop with in-CTA double-buffered A8 + L2::evict_first.
template <int CODE, int TR, int NST, int G_TOK>
__device__ __forceinline__ void run_lin_onelaunch_packed_kloop(const LinearOneLaunchParams& p, unsigned char* smraw,
                                                               uint32_t sm_base, const LinKSetup& st, int m0,
                                                               int nrows_m, int b_lo, int b_cnt,
                                                               float (&facc)[G_TOK][4]) {
  using Sm = OneLaunchSmem<TR, NST, false>;
  using CT = LinCodeTraits<CODE>;
  constexpr uint32_t A_HALF = Sm::A_HALF_BYTES;
  constexpr uint32_t A_SLOT = Sm::A_SLOT_BYTES;
  constexpr uint32_t A_TOT = Sm::A_TOTAL_BYTES;
  constexpr uint32_t W_STG = CT::WBYTES;
  constexpr uint32_t W_RING = uint32_t(NST) * W_STG;
  constexpr uint32_t KT_STRIDE = CT::kt_stride;
  constexpr int WVEC = CT::WVEC;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int g_req = (nrows_m + 7) >> 3;
  const uint32_t w_dst0 = sm_base + A_TOT + uint32_t(tid * 16);
  const uint64_t w_pol = make_evict_first_policy();

  const char* w_src0 = st.w_src0;
  const char* w_src1 = st.w_src1;
  uint32_t ld_off = 0;
  auto load_w = [&]() {
    if constexpr (WVEC >= 256) {
      cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
      w_src0 += st.w_adv;
    } else if (tid < WVEC) {
      cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
      w_src0 += st.w_adv;
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) {
        cp16_evict_first(w_dst0 + 4096u + ld_off, w_src1, w_pol);
        w_src1 += st.w_adv;
      }
    }
    ld_off = (ld_off + W_STG == W_RING) ? 0u : ld_off + W_STG;
  };

  int iacc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&](uint32_t w_rd, uint32_t sA_half) {
    const uint32_t p00 = st.q00 + w_rd, p01 = st.q01 + w_rd, p10 = st.q10 + w_rd, p11 = st.q11 + w_rd;
    const uint32_t pfa = st.fa0 + w_rd;
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(sA_half + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      lin_decode_tile<CODE, 0u>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      lin_decode_tile<CODE, KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[0], b1[1]);
      lin_decode_tile<CODE, 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      lin_decode_tile<CODE, 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a[4];
        lin_decode_tile<CODE, uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
        lin_decode_tile<CODE, uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
          if (g >= g_req) break;
          uint32_t b[4];
          ldm4(sA_half + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          mma_u8s8(iacc[g], a, b[0], b[1]);
          if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
        }
      };
      run_hf.template operator()<0>();
      run_hf.template operator()<1>();
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load_w();
    cp_commit();
  }

  uint32_t w_rd = 0;
  for (int b = 0; b < b_cnt; ++b) {
    unsigned char* a_slot_ptr = smraw + Sm::HDR_BYTES + uint32_t(b & 1) * A_SLOT;
    const uint32_t a_slot_sm = sm_base + uint32_t(b & 1) * A_SLOT;
    onelaunch_quant_block128_smem<TR>(p.x, p.K, p.x_bf16, p.x_vec, p.sign_in, p.rot_in, p.rscale_in, a_slot_ptr, m0,
                                      nrows_m, b_lo + b);

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load_w();
    cp_commit();
    compute_stage(w_rd, a_slot_sm);
    w_rd = (w_rd + W_STG == W_RING) ? 0u : w_rd + W_STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load_w();
    cp_commit();
    compute_stage(w_rd, a_slot_sm + A_HALF);
    w_rd = (w_rd + W_STG == W_RING) ? 0u : w_rd + W_STG;

    const float* s_xs = reinterpret_cast<const float*>(a_slot_ptr + Sm::A_BLK_BYTES);
    const int* s_xsum = reinterpret_cast<const int*>(a_slot_ptr + Sm::A_BLK_BYTES + TR * 4);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const int rB = rA + 1;
      flush_block128_vec<CT::c2>(iacc[g], facc[g], s_xs[rA], s_xs[rB], s_xsum[rA], s_xsum[rB]);
    }
  }
}

template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) linear_onelaunch_packed_kernel(const LinearOneLaunchParams p) {
  using Sm = OneLaunchSmem<TR, NST, false>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int s = int(blockIdx.z);
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int code = p.code_id;
  const int W = code_words(code);
  const int V = code_v(code);
  const int Wc = code_wc(code);
  const int kSc = code_ksc(code);
  const int fb = code_fbits(code);
  const int mode = code_mode(code);

  const int NT_mat = p.N >> 4;
  const int kt0 = b_lo * 8;
  const int WVEC = 8 * W;
  const uint32_t* streams_u32 = reinterpret_cast<const uint32_t*>(p.streams);
  const char* wbase = reinterpret_cast<const char*>(streams_u32 + int64_t(kt0) * NT_mat * W);
  LinKSetup st{};
  st.w_adv = int64_t(4) * NT_mat * W * 4;
  const uint32_t div_hw = kDivHalfW[code];
  const int nt0 = 8 * nblk;
  auto make_wsrc = [&](int wv) -> const char* {
    const int kt_loc = int((uint32_t(wv >> 2) * div_hw) >> 16);
    const int iv = wv - kt_loc * (2 * W);
    return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
  };
  st.w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
  st.w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;

  const int q_shift = (V == 16) ? 2 : (V == 8) ? 1 : 0;
  const int t0 = lane >> q_shift;
  const int qi = lane & ((1 << q_shift) - 1);
  const int ph = t0 & 3;
  int b0 = (t0 + 1) * kSc - 32;
  if (b0 < 0) b0 += 32 * Wc;
  const int w0 = b0 >> 5;
  const int w1 = (w0 + 1 == Wc) ? 0 : (w0 + 1);
  const int whalf = Wc >> 1;
  const int w0h = (w0 + whalf >= Wc) ? (w0 + whalf - Wc) : (w0 + whalf);
  const int w1h = (w1 + whalf >= Wc) ? (w1 + whalf - Wc) : (w1 + whalf);
  st.sh = uint32_t(b0 & 31);
  st.K0_lane = (mode == kModeQ2 && V == 8 && qi == 1) ? codec_k1(ph) : codec_k0(ph);
  st.K1_lane = codec_k1(ph);
  st.vsh = uint32_t((V == 16) ? (2 * qi) : (4 * qi));

  const uint32_t wb = sm_base + Sm::A_TOTAL_BYTES + uint32_t(warp * 4 * W);
  st.q00 = wb + uint32_t(4 * w0);
  st.q01 = wb + uint32_t(4 * w1);
  st.q10 = wb + uint32_t(4 * w0h);
  st.q11 = wb + uint32_t(4 * w1h);
  st.fa0 = wb + uint32_t(4 * Wc);
  st.fshA = 0u;
  st.fshB = 0u;
  st.fmaskA = 0u;
  st.fmaskB = 0u;
  if (fb == 1) {
    st.fa0 += uint32_t(4 * (lane >> 3));
    st.fshA = uint32_t((3 - (lane & 7)) & 31);
  } else if (fb == 2) {
    st.fa0 += uint32_t(4 * (lane >> 2));
    st.fshA = uint32_t((2 - 2 * (lane & 3)) & 31);
  } else if (fb == 3) {
    const int g0 = 3 * (lane >> 3);
    const int sub = lane & 7;
    if (sub < 6) {
      st.fa0 += uint32_t(4 * (g0 + (sub >> 1)));
      st.fshA = uint32_t(3 * (sub & 1));
      st.fmaskA = 0x07070707u;
    } else if (sub == 6) {
      st.fa0 += uint32_t(4 * g0);
      st.fshA = 6u;
      st.fmaskA = 0x03030303u;
      st.fshB = 4u;
      st.fmaskB = 0x04040404u;
    } else {
      st.fa0 += uint32_t(4 * (g0 + 2));
      st.fshA = 5u;
      st.fmaskA = 0x06060606u;
      st.fshB = 7u;
      st.fmaskB = 0x01010101u;
    }
  } else if (fb == 4) {
    st.fa0 += uint32_t(4 * (lane >> 1));
    st.fshA = uint32_t((2 - 4 * (lane & 1)) & 31);
  }

  float facc[G_TOK][4];
  switch (code) {
    case 0:  run_lin_onelaunch_packed_kloop<0,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 1:  run_lin_onelaunch_packed_kloop<1,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 2:  run_lin_onelaunch_packed_kloop<2,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 3:  run_lin_onelaunch_packed_kloop<3,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 4:  run_lin_onelaunch_packed_kloop<4,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 5:  run_lin_onelaunch_packed_kloop<5,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 6:  run_lin_onelaunch_packed_kloop<6,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 7:  run_lin_onelaunch_packed_kloop<7,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 8:  run_lin_onelaunch_packed_kloop<8,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 9:  run_lin_onelaunch_packed_kloop<9,  TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 10: run_lin_onelaunch_packed_kloop<10, TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 11: run_lin_onelaunch_packed_kloop<11, TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 12: run_lin_onelaunch_packed_kloop<12, TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    case 13: run_lin_onelaunch_packed_kloop<13, TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
    default: run_lin_onelaunch_packed_kloop<14, TR, NST, G_TOK>(p, smraw, sm_base, st, m0, nrows_m, b_lo, b_cnt, facc); break;
  }

  cp_wait<0>();
  __syncthreads();
  const int n_tiles = p.N >> 7;
  const int ub = mblk * n_tiles + nblk;
  onelaunch_epilogue<G_TOK>(smraw, p.kcnt, p.parts, p.out, p.s_row, p.out_signs, 128 * nblk, 128 * nblk, p.N, m0,
                            nrows_m, s, p.split_k, ub, p.rot_out, p.unit, p.out_bf16, p.out_vec, facc);
}

// ================================================================ 5. Deterministic Split-K reduce + epilogue
// Grid: (N / 128, (M + 7) / 8), 256 threads (8 warps, 1 warp = 1 token x 128 output rows).
__global__ void __launch_bounds__(256) linear_split_epilogue_kernel(
    const float* __restrict__ partials, const float* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    void* __restrict__ out, int M, int N, int S, int rot_out, float unit, int out_bf16, int out_vec) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int m = int(blockIdx.y) * 8 + warp;
  if (m >= M) return;
  const int col = int(blockIdx.x) * 128 + 4 * lane;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int64_t stride = int64_t(M) * N;
  const float* src = partials + int64_t(m) * N + col;
  for (int s = 0; s < S; ++s) {
    const float4 p4 = *reinterpret_cast<const float4*>(src + int64_t(s) * stride);
    acc[0] += p4.x;
    acc[1] += p4.y;
    acc[2] += p4.z;
    acc[3] += p4.w;
  }

  acc[0] *= unit * __ldg(s_row + col + 0);
  acc[1] *= unit * __ldg(s_row + col + 1);
  acc[2] *= unit * __ldg(s_row + col + 2);
  acc[3] *= unit * __ldg(s_row + col + 3);

  if (rot_out > 1) {
    fwht4x32(acc, lane, rot_out);
    const float rso = dscale(rot_out);
    const uint32_t sb = sign_nib(out_signs, col);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = flip_sign(acc[i] * rso, sb >> i);
  }
  store_out4(out, int64_t(m) * N + col, acc, out_bf16 != 0, out_vec != 0);
}

int choose_tr(int M) {
  if (M <= 8) return 8;
  if (M <= 16) return 16;
  return 32;
}

template <auto KernelFn>
void set_smem_once(int smem) {
  if (smem <= 48 * 1024) return;
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  static int cached[64] = {0};
  const int idx = (dev >= 0 && dev < 64) ? dev : 0;
  if (cached[idx] >= smem) return;
  C10_CUDA_CHECK(cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cached[idx] = smem;
}

template <int TR, int NST, int G, int OCC>
void launch_packed(const LinearGemmParams& gp, dim3 grid, cudaStream_t st) {
  constexpr int smem = LinPackedSmem<TR, NST>::SMEM;
  set_smem_once<linear_packed_kernel<TR, NST, G, OCC>>(smem);
  linear_packed_kernel<TR, NST, G, OCC><<<grid, kThreads, smem, st>>>(gp);
}

template <int TR, int NST, int G, int OCC>
void launch_plain8(const LinearGemmParams& gp, dim3 grid, cudaStream_t st) {
  constexpr int smem = LinPlain8Smem<TR, NST>::SMEM;
  set_smem_once<linear_plain8_kernel<TR, NST, G, OCC>>(smem);
  linear_plain8_kernel<TR, NST, G, OCC><<<grid, kThreads, smem, st>>>(gp);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_onelaunch_plain8(const LinearOneLaunchParams& lp, dim3 grid, cudaStream_t st) {
  constexpr int smem = OneLaunchSmem<TR, NST, true>::smem_bytes(0);
  set_smem_once<linear_onelaunch_plain8_kernel<TR, NST, G_TOK, OCC>>(smem);
  linear_onelaunch_plain8_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(lp);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_onelaunch_packed(const LinearOneLaunchParams& lp, dim3 grid, cudaStream_t st) {
  const int smem = OneLaunchSmem<TR, NST, false>::smem_bytes(code_words(lp.code_id));
  set_smem_once<linear_onelaunch_packed_kernel<TR, NST, G_TOK, OCC>>(smem);
  linear_onelaunch_packed_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(lp);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_fused_dual_plain8(const FusedDualPlain8Params& dp, dim3 grid, cudaStream_t st) {
  constexpr int smem = OneLaunchSmem<TR, NST, true>::smem_bytes(0);
  set_smem_once<fused_dual_plain8_kernel<TR, NST, G_TOK, OCC>>(smem);
  fused_dual_plain8_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(dp);
}

bool wants_linear_onelaunch(const LinearCallV2& c, int& out_split_k) {
  if (!onelaunch_env_enabled()) return false;
  // Empirically tuned on dual A100 80GB PCIe (2133 MHz HBM):
  // 1-launch in-CTA A8 wins 1.18-1.25x on narrow plain8 linears at M <= 8 (wq_b N=1536, idx.wq_b N=512).
  // For wide linears (wo_b N=5120, lm_head N=64640), packed codes (fq5/fq6), or M > 8, the upgraded
  // 3-launch prep (~4us) + OCC=3 linear_plain8_kernel (1,465 GB/s on lm_head M=24) avoids redundant
  // per-CTA FWHT work and is strictly faster.
  if (c.code_id != 15 || c.M <= 0 || c.M > 8 || c.N > 2048 || c.rot_in > 128 || c.b_a8 != 128) {
    return false;
  }
  const int n_tiles = c.N >> 7;
  const int nb_K = c.K >> 7;
  const int sms = std::max(1, c.sms);
  if (n_tiles <= 0 || n_tiles > kOneLaunchMaxUnits) return false;
  out_split_k = choose_onelaunch_split_k(n_tiles, nb_K, sms);
  return true;
}

int device_sms_lin(int dev) {
  static int cache[64] = {0};
  if (dev < 0 || dev >= 64) dev = 0;
  if (cache[dev] == 0) {
    int n = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    cache[dev] = n > 0 ? n : 108;
  }
  return cache[dev];
}

bool is_u32_or_i32_lin(at::ScalarType dt) { return dt == at::kInt || dt == at::kUInt32; }

}  // namespace

bool linear_fast2_supported(const LinearCallV2& c) {
  if (c.code_id < 0 || c.code_id >= kNumCodes) return false;
  if (c.M <= 0 || c.N < 128 || (c.N % 128) != 0) return false;
  if ((c.M + 31) / 32 > 65535) return false;  // gridDim.y hardware limit (P1-9)
  if (c.K < 128 || (c.K % 128) != 0) return false;
  if (c.b_a8 != 128) return false;
  if (!is_pow2_int(c.rot_in) || c.rot_in > 4096 || (c.K % c.rot_in) != 0) return false;
  if (!is_pow2_int(c.rot_out) || c.rot_out > 128 || (c.N % c.rot_out) != 0) return false;
  if (c.rot_in > 1 && c.sign_in == nullptr) return false;
  if (c.rot_out > 1 && c.out_signs == nullptr) return false;
  if (c.streams == nullptr || c.s_row == nullptr) return false;
  if ((reinterpret_cast<uintptr_t>(c.streams) & 15u) != 0u) return false;
  if (c.xq != nullptr && (reinterpret_cast<uintptr_t>(c.xq) & 15u) != 0u) return false;
  // Exact canonical centre required for compile-time integer-centered zero-I2F accumulation.
  if (c.centre != code_centre(c.code_id)) return false;
  return true;
}

int linear_fast2_split_k(const LinearCallV2& c) {
  int ol_s = 1;
  if (wants_linear_onelaunch(c, ol_s)) {
    if (ol_s == 1 || has_onelaunch_ws(current_dev_idx())) {
      // Suppress external partials allocation in fitq2_ref_ops.cu; 1-launch uses internal self-resetting ws.
      return 1;
    }
  }
  const int tr = choose_tr(c.M);
  const int m_tiles = (c.M + tr - 1) / tr;
  const int n_tiles = c.N / 128;
  const int base_u = m_tiles * n_tiles;
  const int nb_K = c.K / 128;
  const int sms = std::max(1, c.sms);
  if (base_u >= sms || nb_K < 4) return 1;

  // Fill at most two CTAs per SM when the GPU is underfilled; keep >= 3 block-128 iterations per split for
  // clean pipelining. Round down: rounding up left a few CTAs over for a third turn on their SMs (o_proj,
  // N = 3072: 24 x 11 = 264 CTAs for 2 x 124 = 248 places; now 24 x 10 = 240). base_u < sms, so want_s >= 2.
  const int max_s_k = (nb_K >= 6) ? (nb_K / 3) : 2;
  const int64_t row_bytes = int64_t(c.M) * c.N * 4;
  const int max_s_mem = row_bytes > 0 ? int(std::min<int64_t>(kMaxSplitK, kMaxPartialBytes / row_bytes)) : 1;
  const int want_s = (2 * sms) / base_u;
  const int s = std::min({want_s, max_s_k, max_s_mem, kMaxSplitK});
  return std::max(1, s);
}

void run_linear_fast2_prep(const LinearCallV2& c, cudaStream_t st) {
  int ol_s = 1;
  if (wants_linear_onelaunch(c, ol_s)) {
    if (ol_s == 1 || get_or_init_onelaunch_ws(current_dev_idx(), st) != nullptr) {
      return;  // 1-launch performs in-CTA A8 quantization directly into double-buffered SMEM.
    }
  }
  const int nb_k = c.K >> 7;
  const int warps = (nb_k <= 32) ? std::max(4, nb_k) : ((nb_k == 40) ? 20 : 32);
  const int threads = warps * 32;
  const float rscale = dscale(c.rot_in);
  if (c.x_bf16) {
    const int vec = ((reinterpret_cast<uintptr_t>(c.x) & 7u) == 0u) ? 1 : 0;
    linear_prep_a8_kernel<__nv_bfloat16><<<static_cast<unsigned>(c.M), threads, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(c.x), c.K, c.sign_in, c.rot_in, rscale, vec, c.xq, c.xs, c.xsum);
  } else {
    const int vec = ((reinterpret_cast<uintptr_t>(c.x) & 15u) == 0u) ? 1 : 0;
    linear_prep_a8_kernel<float><<<static_cast<unsigned>(c.M), threads, 0, st>>>(
        reinterpret_cast<const float*>(c.x), c.K, c.sign_in, c.rot_in, rscale, vec, c.xq, c.xs, c.xsum);
  }
}

void run_linear_fast2_gemm(const LinearCallV2& c, cudaStream_t st) {
  int ol_s = 1;
  const int dev = current_dev_idx();
  if (wants_linear_onelaunch(c, ol_s) && (ol_s == 1 || has_onelaunch_ws(dev))) {
    const int tr = choose_tr(c.M);
    const int m_tiles = (c.M + tr - 1) / tr;
    const int n_tiles = c.N >> 7;
    OneLaunchWsDev* ws = (ol_s > 1) ? &g_onelaunch_ws[dev] : nullptr;

    LinearOneLaunchParams lp{};
    lp.x = c.x;
    lp.streams = c.streams;
    lp.s_row = c.s_row;
    lp.sign_in = c.sign_in;
    lp.out_signs = c.out_signs;
    lp.kcnt = ws ? ws->kcnt : nullptr;
    lp.parts = ws ? ws->parts : nullptr;
    lp.out = c.out;
    lp.code_id = c.code_id;
    lp.M = c.M;
    lp.N = c.N;
    lp.K = c.K;
    lp.rot_in = c.rot_in;
    lp.rot_out = c.rot_out;
    lp.split_k = ol_s;
    lp.unit = c.unit;
    lp.rscale_in = dscale(c.rot_in);
    lp.x_bf16 = c.x_bf16 ? 1 : 0;
    lp.x_vec = c.x_bf16 ? (((reinterpret_cast<uintptr_t>(c.x) & 7u) == 0u) ? 1 : 0)
                        : (((reinterpret_cast<uintptr_t>(c.x) & 15u) == 0u) ? 1 : 0);
    lp.out_bf16 = c.out_bf16 ? 1 : 0;
    lp.out_vec = c.out_bf16 ? (((reinterpret_cast<uintptr_t>(c.out) & 7u) == 0u) ? 1 : 0)
                            : (((reinterpret_cast<uintptr_t>(c.out) & 15u) == 0u) ? 1 : 0);

    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(ol_s));
    if (c.code_id == kPlain8CodeId) {
      if (tr == 8) launch_onelaunch_plain8<8, kNstPrefill, 1, 4>(lp, grid, st);
      else if (tr == 16) launch_onelaunch_plain8<16, kNstPrefill, 2, 3>(lp, grid, st);
      else launch_onelaunch_plain8<32, kNstPrefill, 4, 3>(lp, grid, st);
    } else {
      if (tr == 8) launch_onelaunch_packed<8, kNstDecode, 1, 3>(lp, grid, st);
      else if (tr == 16) launch_onelaunch_packed<16, kNstPrefill, 2, 2>(lp, grid, st);
      else launch_onelaunch_packed<32, kNstPrefill, 4, 2>(lp, grid, st);
    }
    return;
  }

  const int tr = choose_tr(c.M);
  const int m_tiles = (c.M + tr - 1) / tr;
  const int n_tiles = c.N / 128;
  const int nb_K = c.K / 128;
  const int S = std::max(1, std::min(c.split_k, nb_K));

  LinearGemmParams gp{};
  gp.streams = c.streams;
  gp.s_row = c.s_row;
  gp.out_signs = c.out_signs;
  gp.xq = c.xq;
  gp.xs = c.xs;
  gp.xsum = c.xsum;
  gp.partials = (S > 1) ? c.partials : nullptr;
  gp.out = c.out;
  gp.code_id = c.code_id;
  gp.M = c.M;
  gp.N = c.N;
  gp.K = c.K;
  gp.rot_out = c.rot_out;
  gp.split_k = S;
  gp.unit = c.unit;
  gp.out_bf16 = c.out_bf16 ? 1 : 0;
  gp.out_vec = c.out_bf16 ? (((reinterpret_cast<uintptr_t>(c.out) & 7u) == 0u) ? 1 : 0)
                          : (((reinterpret_cast<uintptr_t>(c.out) & 15u) == 0u) ? 1 : 0);

  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(S));
  if (c.code_id == kPlain8CodeId) {
    if (tr == 8) launch_plain8<8, kNstDecode, 1, 3>(gp, grid, st);
    else if (tr == 16) launch_plain8<16, kNstPrefill, 2, 3>(gp, grid, st);
    else launch_plain8<32, kNstPrefill, 4, 3>(gp, grid, st);
  } else {
    if (tr == 8) launch_packed<8, kNstDecode, 1, 3>(gp, grid, st);
    else if (tr == 16) launch_packed<16, kNstPrefill, 2, 2>(gp, grid, st);
    else launch_packed<32, kNstPrefill, 4, 2>(gp, grid, st);
  }

  if (S > 1) {
    const dim3 egrid(static_cast<unsigned>(n_tiles), static_cast<unsigned>((c.M + 7) / 8));
    linear_split_epilogue_kernel<<<egrid, 256, 0, st>>>(
        c.partials, c.s_row, c.out_signs, c.out, c.M, c.N, S, c.rot_out, c.unit, gp.out_bf16, gp.out_vec);
  }
}

}  // namespace fitq2

// Exported Torch op: 1-launch dual-sign_in fused plain8 linear (e.g. L*.attn.wq_a + L*.attn.wkv).
void fitq2_fused_dual_plain8_a8(const at::Tensor& x, const at::Tensor& streams_a, const at::Tensor& s_row_a,
                                const at::Tensor& sign_in_a, const at::Tensor& out_signs_a, int64_t rot_in_a,
                                int64_t rot_out_a, double unit_a, double centre_a, const at::Tensor& streams_b,
                                const at::Tensor& s_row_b, const at::Tensor& sign_in_b, const at::Tensor& out_signs_b,
                                int64_t rot_in_b, int64_t rot_out_b, double unit_b, double centre_b,
                                int64_t a8_block_size, at::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() >= 2 &&
                  (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat),
              "_fitq2_C: fused_dual_plain8 x must be contiguous CUDA bf16/fp32 [..., K]");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == x.dim() &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "_fitq2_C: fused_dual_plain8 out must be contiguous CUDA bf16/fp32 [..., N_a + N_b]");
  TORCH_CHECK(out.device() == x.device(), "_fitq2_C: fused_dual_plain8 out must be on same device as x");
  for (int64_t d = 0; d < x.dim() - 1; ++d) {
    TORCH_CHECK(out.size(d) == x.size(d), "_fitq2_C: fused_dual_plain8 batch dims mismatch");
  }
  const int64_t K = x.size(x.dim() - 1);
  const int64_t N_tot = out.size(out.dim() - 1);
  const int64_t M = x.numel() / K;
  TORCH_CHECK(M <= INT_MAX && K >= 128 && (K % 128) == 0 && K <= INT_MAX,
              "_fitq2_C: fused_dual_plain8 K must be positive multiple of 128");
  TORCH_CHECK(a8_block_size == 128, "_fitq2_C: fused_dual_plain8 requires a8_block_size=128");
  TORCH_CHECK(s_row_a.is_cuda() && s_row_a.is_contiguous() && s_row_a.scalar_type() == at::kFloat &&
                  s_row_a.device() == x.device(),
              "_fitq2_C: fused_dual_plain8 s_row_a must be contiguous CUDA fp32");
  TORCH_CHECK(s_row_b.is_cuda() && s_row_b.is_contiguous() && s_row_b.scalar_type() == at::kFloat &&
                  s_row_b.device() == x.device(),
              "_fitq2_C: fused_dual_plain8 s_row_b must be contiguous CUDA fp32");
  const int64_t N_a = s_row_a.numel();
  const int64_t N_b = s_row_b.numel();
  TORCH_CHECK(N_a >= 128 && (N_a % 128) == 0 && N_b >= 128 && (N_b % 128) == 0 && N_a + N_b == N_tot &&
                  N_tot <= INT_MAX,
              "_fitq2_C: fused_dual_plain8 N_a, N_b must be positive multiples of 128 summing to out.size(-1)");
  TORCH_CHECK(streams_a.is_cuda() && streams_a.is_contiguous() && streams_a.scalar_type() == at::kByte &&
                  streams_a.device() == x.device() && streams_a.numel() == N_a * K &&
                  (reinterpret_cast<uintptr_t>(streams_a.data_ptr()) & 15u) == 0u,
              "_fitq2_C: fused_dual_plain8 streams_a must be 16B-aligned contiguous CUDA uint8 [N_a, K]");
  TORCH_CHECK(streams_b.is_cuda() && streams_b.is_contiguous() && streams_b.scalar_type() == at::kByte &&
                  streams_b.device() == x.device() && streams_b.numel() == N_b * K &&
                  (reinterpret_cast<uintptr_t>(streams_b.data_ptr()) & 15u) == 0u,
              "_fitq2_C: fused_dual_plain8 streams_b must be 16B-aligned contiguous CUDA uint8 [N_b, K]");
  TORCH_CHECK(fitq2::is_pow2_int(static_cast<int>(rot_in_a)) && rot_in_a <= 128 && (K % rot_in_a) == 0 &&
                  fitq2::is_pow2_int(static_cast<int>(rot_out_a)) && rot_out_a <= 128 && (N_a % rot_out_a) == 0,
              "_fitq2_C: fused_dual_plain8 bad rot_a");
  TORCH_CHECK(fitq2::is_pow2_int(static_cast<int>(rot_in_b)) && rot_in_b <= 128 && (K % rot_in_b) == 0 &&
                  fitq2::is_pow2_int(static_cast<int>(rot_out_b)) && rot_out_b <= 128 && (N_b % rot_out_b) == 0,
              "_fitq2_C: fused_dual_plain8 bad rot_b");
  TORCH_CHECK(static_cast<float>(centre_a) == 128.0f && static_cast<float>(centre_b) == 128.0f,
              "_fitq2_C: fused_dual_plain8 requires canonical plain8 centre=128.0");

  auto opt_signs = [&](const at::Tensor& t, int64_t rot, int64_t bits, const char* name) -> const uint32_t* {
    if (rot <= 1) return nullptr;
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && fitq2::is_u32_or_i32_lin(t.scalar_type()) &&
                    t.device() == x.device() && static_cast<int64_t>(t.nbytes()) * 8 >= bits,
                "_fitq2_C: fused_dual_plain8 bad ", name);
    return reinterpret_cast<const uint32_t*>(t.data_ptr());
  };
  const uint32_t* sin_a = opt_signs(sign_in_a, rot_in_a, K, "sign_in_a");
  const uint32_t* os_a = opt_signs(out_signs_a, rot_out_a, N_a, "out_signs_a");
  const uint32_t* sin_b = opt_signs(sign_in_b, rot_in_b, K, "sign_in_b");
  const uint32_t* os_b = opt_signs(out_signs_b, rot_out_b, N_b, "out_signs_b");

  if (M == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();
  const int dev = x.get_device();
  const int sms = fitq2::device_sms_lin(dev);
  const int tr = fitq2::choose_tr(static_cast<int>(M));
  const int m_tiles = static_cast<int>((M + tr - 1) / tr);
  const int n_tiles_a = static_cast<int>(N_a >> 7);
  const int n_tiles_tot = static_cast<int>(N_tot >> 7);
  const int base_u = m_tiles * n_tiles_tot;
  const int nb_K = static_cast<int>(K >> 7);

  int split_k = (base_u <= fitq2::kOneLaunchMaxUnits) ? fitq2::choose_onelaunch_split_k(base_u, nb_K, sms) : 1;
  fitq2::OneLaunchWsDev* ws = nullptr;
  if (split_k > 1) {
    ws = fitq2::get_or_init_onelaunch_ws(dev, st);
    if (ws == nullptr) split_k = 1;  // capture-safe fallback if cold-captured without eager warmup
  }

  const bool x_bf16 = (x.scalar_type() == at::kBFloat16);
  const bool out_bf16 = (out.scalar_type() == at::kBFloat16);
  fitq2::FusedDualPlain8Params dp{};
  dp.x = x.data_ptr();
  dp.streams_a = streams_a.data_ptr();
  dp.s_row_a = s_row_a.data_ptr<float>();
  dp.sign_in_a = sin_a;
  dp.out_signs_a = os_a;
  dp.streams_b = streams_b.data_ptr();
  dp.s_row_b = s_row_b.data_ptr<float>();
  dp.sign_in_b = sin_b;
  dp.out_signs_b = os_b;
  dp.kcnt = ws ? ws->kcnt : nullptr;
  dp.parts = ws ? ws->parts : nullptr;
  dp.out = out.data_ptr();
  dp.M = static_cast<int>(M);
  dp.N_a = static_cast<int>(N_a);
  dp.N_b = static_cast<int>(N_b);
  dp.K = static_cast<int>(K);
  dp.n_tiles_a = n_tiles_a;
  dp.rot_in_a = static_cast<int>(rot_in_a);
  dp.rot_out_a = static_cast<int>(rot_out_a);
  dp.rot_in_b = static_cast<int>(rot_in_b);
  dp.rot_out_b = static_cast<int>(rot_out_b);
  dp.split_k = split_k;
  dp.unit_a = static_cast<float>(unit_a);
  dp.rscale_in_a = fitq2::dscale(static_cast<int>(rot_in_a));
  dp.unit_b = static_cast<float>(unit_b);
  dp.rscale_in_b = fitq2::dscale(static_cast<int>(rot_in_b));
  dp.x_bf16 = x_bf16 ? 1 : 0;
  dp.x_vec = x_bf16 ? (((reinterpret_cast<uintptr_t>(x.data_ptr()) & 7u) == 0u) ? 1 : 0)
                    : (((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u) ? 1 : 0);
  dp.out_bf16 = out_bf16 ? 1 : 0;
  dp.out_vec = out_bf16 ? (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 7u) == 0u) ? 1 : 0)
                        : (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) ? 1 : 0);

  const dim3 grid(static_cast<unsigned>(n_tiles_tot), static_cast<unsigned>(m_tiles), static_cast<unsigned>(split_k));
  if (tr == 8) fitq2::launch_fused_dual_plain8<8, fitq2::kNstPrefill, 1, 4>(dp, grid, st);
  else if (tr == 16) fitq2::launch_fused_dual_plain8<16, fitq2::kNstPrefill, 2, 3>(dp, grid, st);
  else fitq2::launch_fused_dual_plain8<32, fitq2::kNstPrefill, 4, 3>(dp, grid, st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
