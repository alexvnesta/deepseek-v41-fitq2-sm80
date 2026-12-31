// SPDX-License-Identifier: Apache-2.0
// _fitq2_C Track 3 SM80 CUDA Kernels for DeepSeek-V4.1-Flash FITQ 2.0 on 2x A100 80GB PCIe (TP=2, sm_80).
//
// Implements three targeted SM80 upgrades adhering strictly to csrc_v2/ FORMAT.md conventions
// (15 packed codes fq0p5..fq6 in input_major [K/16, N/16, W] + plain8 code_id=15, block-128 dynamic INT8 A8,
// bit-exact zero-I2F magic float bias 0x4B400000, warp-register FWHT <= 128, strict IEEE RNE without --use_fast_math):
//
//   Kernel A (fitq2_grouped_woa_a8):
//     Single-launch batched grouped wo_a projection taking contiguous x [M, G, K] (no input transpose)
//     and writing contiguous out [M, G, N_g] (no output transpose). Decode (M <= 16, rot_in <= 128) fuses
//     on-the-fly rot_in + block-128 A8 quantization directly into double-buffered SMEM with zero xq HBM round-trip
//     and self-resetting PTX-coherent Split-K when workspace is supplied. Prefill (M > 16) runs TR=64 (128x64)
//     with SMEM-staged scales/sums. Eliminates 129+ extra kernel launches + 86 transposes per step across 43 layers.
//
//   Kernel B (fitq2_shared_mlp_a8):
//     Fused shared-expert SwiGLU MLP generalizing TensorFold's fitq2_dec_fused_mlp.cuh cleanly to arbitrary
//     H_local multiples of 128 (including DeepSeek-V4.1 TP=2 H_local=1152, D=5120). For decode (M <= 32), runs
//     ONE cooperative-grid launch (cudaLaunchCooperativeKernel + this_grid().sync()) fusing input A8 prep,
//     Split-K gate_up IMMA (256 rows/CTA), inline gu_rot_out + clamped SwiGLU + dn_rot_in + block-128 A8 into
//     L2-resident int8 aq (zero BF16 intermediate global round-trip), and uneven Split-K down IMMA (128 rows/CTA).
//     For prefill (M > 32), dispatches fused TR=64 (j=0-then-j=1) gate_up+SwiGLU+A8 -> TR=64/128x96 down.
//
//   Kernel C (fitq2_linear_prefill_a8 & fitq2_moe_prefill_a8):
//     High-occupancy SM80 Tensor-Core prefill paths for M = 32..4096+:
//       - C1 Dense Linear Prefill:
//           * Engine C1-Direct: TR=64 (128x64, G=8, 8x1 warps, OCC=2), SMEM-staged xs/xsum, 2D L2 rasterization,
//             mma_u8s8_init zero-MOV accumulator initialization, all 15 packed codes + plain8.
//           * Engine C1-PreDec + 128x96: 6-warp (192t, 2x3 warp-tile, 4x4 IMMA/warp, 168-reg OCC=2, 43.1 KiB SMEM)
//             pure-u8 Tensor-Core engine running directly on plain8 (M >= 96) and via single-pass pre-swizzled
//             pre-decode on packed codes 0..14 (M >= 256, N*K <= 64 MiB).
//       - C2 MoE Prefill (TR=64):
//           * GU: TR=64 (G_MAX in {1,4,8} with uniform g < g_req) via j=0-then-j=1 scheduling over NST=3 stages
//             (96 acc regs -> OCC=2, 0 K-loop spills), SMEM-staged oscale/osum, fused SwiGLU + block-128 A8.
//           * DN: 128-output by_block (eliminating j loop -> 64 acc regs, 2x fewer LDSMs, 2x smaller W ring),
//             bit-compatible with fitq2_moe_fused workspace & combine_kernel.

#include "fitq2_codec.h"
#include "fitq2_common.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace fitq2 {
namespace {

constexpr int kThreads = 256;
constexpr int kPre96Threads = 192;
constexpr int kZsLin = 132;     // 128 rows + 4 float skew for conflict-free epilogue
constexpr int kZsGu = 260;      // 256 rows + 4 float skew for conflict-free GU epilogue
constexpr int kMaxTopK = 64;
constexpr int kCombineSplitM = 64;
constexpr int kNstDecode = 4;
constexpr int kNstPrefill = 3;
constexpr int kMaxWoaSplitK = 16;
constexpr int kSharedMaxSplitGu = 16;
constexpr int kSharedMaxSplitDn = 4;
constexpr int64_t kMaxPredecBytes = 64LL << 20;   // 64 MiB cap on transient pre-decoded u8 table
constexpr int64_t kMaxWoaPartialBytes = 32LL << 20;

__device__ constexpr uint32_t kUnitBits[kNumCodes] = {
    0x3F40BFF2u, 0x3FA43882u, 0x3E56958Au, 0x3E18AD25u, 0x3E19EED5u,
    0x3E24ED9Bu, 0x3E004030u, 0x3E05617Au, 0x3E18A01Cu, 0x3E14F4B8u,
    0x3DF62ACFu, 0x3DFCE181u, 0x3D073D59u, 0x3D1DDC2Bu, 0x3D116618u,
    0x3F800000u,
};

// Exact reciprocal multipliers ceil(65536 / (W/2)) for wv / (2*W) = ((wv >> 2) * kDivHalfW[code]) >> 16.
__device__ constexpr uint32_t kDivHalfW[kNumPackedCodes] = {
    32768u, 21846u, 16384u, 13108u, 10923u,
    9363u,  8192u,  6554u,  5462u,  4682u,
    4096u,  3641u,  3277u,  2979u,  2731u,
};

// ---------------------------------------------------------------- PTX & Hardware Helpers
template <uint32_t OFF>
__device__ __forceinline__ uint32_t lds32_imm(uint32_t base) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1+%2];" : "=r"(v) : "r"(base), "n"(OFF));
  return v;
}

template <uint32_t OFF>
__device__ __forceinline__ uint2 lds64_imm(uint32_t base) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2+%3];" : "=r"(v.x), "=r"(v.y) : "r"(base), "n"(OFF));
  return v;
}

template <uint32_t OFF>
__device__ __forceinline__ uint4 lds128_imm(uint32_t base) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4+%5];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(base), "n"(OFF));
  return v;
}

__device__ __forceinline__ uint32_t add2_iadd3(uint32_t u, uint32_t mb) {
  uint32_t out;
  asm("{\n\t.reg .u32 t;\n\tadd.u32 t, %1, %1;\n\tadd.u32 %0, t, %2;\n\t}" : "=r"(out) : "r"(u), "r"(mb));
  return out;
}

__device__ __forceinline__ int perm_wc20(int wi) {
  if (wi >= 10 && wi <= 13) return wi + 6;
  if (wi >= 16 && wi <= 19) return wi - 6;
  return wi;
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

__device__ __forceinline__ void ldm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void ldm2(uint32_t a, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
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

// ---------------------------------------------------------------- Compile-Time FITQ 2.0 Code Traits
template <int CODE>
struct T3CodeTraits {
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
  // 128-row linear / down tile: 8 N-tiles x 4 K-tiles = 8 * W 16B vectors
  static constexpr int WVEC_128 = 8 * W;
  static constexpr uint32_t WBYTES_128 = uint32_t(W) * 128u;
  static constexpr uint32_t kt_stride_128 = uint32_t(8 * 4 * W);
  // 256-row gate_up tile: 16 N-tiles (8 gate + 8 up) x 4 K-tiles = 16 * W 16B vectors
  static constexpr int WVEC_256 = 16 * W;
  static constexpr uint32_t WBYTES_256 = uint32_t(W) * 256u;
  static constexpr uint32_t j_stride_gu = uint32_t(8 * 4 * W);
  static constexpr uint32_t kt_stride_256 = uint32_t(16 * 4 * W);

  static constexpr uint32_t fhalf() { return uint32_t(16 * fb); }
  static constexpr uint32_t fmask_scaled() {
    return (fb == 1) ? 0x08080808u : (fb == 2) ? 0x0C0C0C0Cu : 0x3C3C3C3Cu;
  }

  static_assert(W % 2 == 0 && Wc % 2 == 0 && WVEC_128 <= 512 && WVEC_256 <= 768,
                "FITQ 2.0 Track 3 tile invariants");
};

// ---------------------------------------------------------------- Math, FWHT & Quantization Helpers
__host__ __device__ __forceinline__ bool is_pow2_i64(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }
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

// L2-friendly 2D group-GRP CTA rasterization (keeps both weight tiles & activation stripes resident in A100 L2).
template <int GRP = 8>
__device__ __forceinline__ void raster2_2d(int bid, int n_tiles, int m_tiles, int& nblk, int& mblk) {
  const int grp_tiles = GRP * m_tiles;
  const int gid = bid / grp_tiles;
  const int g0 = gid * GRP;
  const int gsz = min(GRP, n_tiles - g0);
  const int rem = bid - gid * grp_tiles;
  mblk = rem / gsz;
  nblk = g0 + (rem - mblk * gsz);
}

// ---------------------------------------------------------------- Unified Packed Tile Setup & Decode
struct PackedSetup {
  uint32_t q00, q01, q10, q11;
  uint32_t sh, K0_lane, K1_lane, vsh;
  uint32_t fa0, fshA, fshB, fmaskA, fmaskB;
};

__device__ __forceinline__ void init_packed_setup(PackedSetup& st, int code, int lane, uint32_t wb) {
  const int V = code_v(code);
  const int Wc = code_wc(code);
  const int kSc = code_ksc(code);
  const int fb = code_fbits(code);
  const int mode = code_mode(code);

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
      // Unpredicated fq5 (fb=3): sub=7 loads u2 (g0+2) and pulls u1 from sub=3 via xor-4 shuffle.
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
}

template <int CODE>
__device__ __forceinline__ uint32_t decode_quad_t3(uint32_t s, uint32_t fa, uint32_t fb_w, const PackedSetup& st) {
  using CT = T3CodeTraits<CODE>;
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
    } else {
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      const uint32_t cA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t cB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
      return 3u * (cA + cB) + f_sc;
    }
  }
}

template <int CODE, uint32_t OFF>
__device__ __forceinline__ void decode_tile_t3(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11, uint32_t pfa,
                                               const PackedSetup& st, uint32_t& a0, uint32_t& a1) {
  using CT = T3CodeTraits<CODE>;
  const uint32_t w00 = lds32_imm<OFF>(p00);
  const uint32_t w01 = lds32_imm<OFF>(p01);
  const uint32_t w10 = lds32_imm<OFF>(p10);
  const uint32_t w11 = lds32_imm<OFF>(p11);
  if constexpr (CT::fb == 0) {
    a0 = decode_quad_t3<CODE>(__funnelshift_l(w01, w00, st.sh), 0u, 0u, st);
    a1 = decode_quad_t3<CODE>(__funnelshift_l(w11, w10, st.sh), 0u, 0u, st);
  } else if constexpr (CT::fb == 3) {
    const uint32_t fa_0 = lds32_imm<OFF>(pfa);
    const uint32_t fa_1 = lds32_imm<OFF + CT::fhalf()>(pfa);
    const uint32_t fb_0 = __shfl_xor_sync(0xffffffffu, fa_0, 4);
    const uint32_t fb_1 = __shfl_xor_sync(0xffffffffu, fa_1, 4);
    a0 = decode_quad_t3<CODE>(__funnelshift_l(w01, w00, st.sh), fa_0, fb_0, st);
    a1 = decode_quad_t3<CODE>(__funnelshift_l(w11, w10, st.sh), fa_1, fb_1, st);
  } else {
    const uint32_t fa_0 = lds32_imm<OFF>(pfa);
    const uint32_t fa_1 = lds32_imm<OFF + CT::fhalf()>(pfa);
    a0 = decode_quad_t3<CODE>(__funnelshift_l(w01, w00, st.sh), fa_0, 0u, st);
    a1 = decode_quad_t3<CODE>(__funnelshift_l(w11, w10, st.sh), fa_1, 0u, st);
  }
}

// Wave E1: stage_major packed setup & decode (LDS.64 coarse + LDS.128 fine for fb in {1,2,4} + xor-4 fq5).
template <int CODE>
__device__ __forceinline__ void init_packed_setup_sm(PackedSetup& st, int lane, uint32_t wb) {
  using CT = T3CodeTraits<CODE>;
  constexpr int V = CT::V;
  constexpr int Wc = CT::Wc;
  constexpr int kSc = CT::kSc;
  constexpr int fb = CT::fb;
  constexpr int mode = CT::mode();

  constexpr int q_shift = (V == 16) ? 2 : (V == 8) ? 1 : 0;
  const int t0 = lane >> q_shift;
  const int qi = lane & ((1 << q_shift) - 1);
  const int ph = t0 & 3;
  int b0 = (t0 + 1) * kSc - 32;
  if (b0 < 0) b0 += 32 * Wc;
  const int w0 = b0 >> 5;
  const int w1 = (w0 + 1 == Wc) ? 0 : (w0 + 1);
  constexpr int whalf = Wc >> 1;
  const int w0h = (w0 + whalf >= Wc) ? (w0 + whalf - Wc) : (w0 + whalf);
  const int w1h = (w1 + whalf >= Wc) ? (w1 + whalf - Wc) : (w1 + whalf);
  st.sh = uint32_t(b0 & 31);
  st.K0_lane = (mode == kModeQ2 && V == 8 && qi == 1) ? codec_k1(ph) : codec_k0(ph);
  st.K1_lane = codec_k1(ph);
  st.vsh = uint32_t((V == 16) ? (2 * qi) : (4 * qi));

  int pw0 = w0, pw1 = w1, pw0h = w0h, pw1h = w1h;
  if constexpr (Wc == 20) {
    pw0 = perm_wc20(w0);
    pw1 = perm_wc20(w1);
    pw0h = perm_wc20(w0h);
    pw1h = perm_wc20(w1h);
  }
  st.q00 = wb + uint32_t(8 * pw0);
  st.q01 = wb + uint32_t(8 * pw1);
  st.q10 = wb + uint32_t(8 * pw0h);
  st.q11 = wb + uint32_t(8 * pw1h);

  st.fa0 = wb + uint32_t(8 * Wc);
  st.fshA = 0u;
  st.fshB = 0u;
  st.fmaskA = 0u;
  st.fmaskB = 0u;
  if constexpr (fb == 1) {
    st.fa0 += 16u * uint32_t(lane >> 3);
    st.fshA = uint32_t((3 - (lane & 7)) & 31);
  } else if constexpr (fb == 2) {
    st.fa0 += 16u * uint32_t(lane >> 2);
    st.fshA = uint32_t((2 - 2 * (lane & 3)) & 31);
  } else if constexpr (fb == 3) {
    const int g0 = 3 * (lane >> 3);
    const int sub = lane & 7;
    if (sub < 6) {
      st.fa0 += 16u * uint32_t(g0 + (sub >> 1));
      st.fshA = uint32_t(3 * (sub & 1));
      st.fmaskA = 0x07070707u;
    } else if (sub == 6) {
      st.fa0 += 16u * uint32_t(g0);
      st.fshA = 6u;
      st.fmaskA = 0x03030303u;
      st.fshB = 4u;
      st.fmaskB = 0x04040404u;
    } else {
      st.fa0 += 16u * uint32_t(g0 + 2);
      st.fshA = 5u;
      st.fmaskA = 0x06060606u;
      st.fshB = 7u;
      st.fmaskB = 0x01010101u;
    }
  } else if constexpr (fb == 4) {
    st.fa0 += 16u * uint32_t(lane >> 1);
    st.fshA = uint32_t((2 - 4 * (lane & 1)) & 31);
  }
}

__device__ __forceinline__ void init_packed_setup_sm_rt(PackedSetup& st, int code, int lane, uint32_t wb) {
  const int V = code_v(code);
  const int Wc = code_wc(code);
  const int kSc = code_ksc(code);
  const int fb = code_fbits(code);
  const int mode = code_mode(code);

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

  int pw0 = w0, pw1 = w1, pw0h = w0h, pw1h = w1h;
  if (Wc == 20) {
    pw0 = perm_wc20(w0);
    pw1 = perm_wc20(w1);
    pw0h = perm_wc20(w0h);
    pw1h = perm_wc20(w1h);
  }
  st.q00 = wb + uint32_t(8 * pw0);
  st.q01 = wb + uint32_t(8 * pw1);
  st.q10 = wb + uint32_t(8 * pw0h);
  st.q11 = wb + uint32_t(8 * pw1h);

  st.fa0 = wb + uint32_t(8 * Wc);
  st.fshA = 0u;
  st.fshB = 0u;
  st.fmaskA = 0u;
  st.fmaskB = 0u;
  if (fb == 1) {
    st.fa0 += 16u * uint32_t(lane >> 3);
    st.fshA = uint32_t((3 - (lane & 7)) & 31);
  } else if (fb == 2) {
    st.fa0 += 16u * uint32_t(lane >> 2);
    st.fshA = uint32_t((2 - 2 * (lane & 3)) & 31);
  } else if (fb == 3) {
    const int g0 = 3 * (lane >> 3);
    const int sub = lane & 7;
    if (sub < 6) {
      st.fa0 += 16u * uint32_t(g0 + (sub >> 1));
      st.fshA = uint32_t(3 * (sub & 1));
      st.fmaskA = 0x07070707u;
    } else if (sub == 6) {
      st.fa0 += 16u * uint32_t(g0);
      st.fshA = 6u;
      st.fmaskA = 0x03030303u;
      st.fshB = 4u;
      st.fmaskB = 0x04040404u;
    } else {
      st.fa0 += 16u * uint32_t(g0 + 2);
      st.fshA = 5u;
      st.fmaskA = 0x06060606u;
      st.fshB = 7u;
      st.fmaskB = 0x01010101u;
    }
  } else if (fb == 4) {
    st.fa0 += 16u * uint32_t(lane >> 1);
    st.fshA = uint32_t((2 - 4 * (lane & 1)) & 31);
  }
}

template <int CODE, uint32_t OFF>
__device__ __forceinline__ void decode_kt_pair_sm_t3(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11,
                                                     uint32_t pfa, const PackedSetup& st, uint32_t (&a)[4]) {
  using CT = T3CodeTraits<CODE>;
  const uint2 w00 = lds64_imm<OFF>(p00);
  const uint2 w01 = lds64_imm<OFF>(p01);
  const uint2 w10 = lds64_imm<OFF>(p10);
  const uint2 w11 = lds64_imm<OFF>(p11);

  if constexpr (CT::fb == 0) {
    a[0] = decode_quad_t3<CODE>(__funnelshift_l(w01.x, w00.x, st.sh), 0u, 0u, st);
    a[1] = decode_quad_t3<CODE>(__funnelshift_l(w11.x, w10.x, st.sh), 0u, 0u, st);
    a[2] = decode_quad_t3<CODE>(__funnelshift_l(w01.y, w00.y, st.sh), 0u, 0u, st);
    a[3] = decode_quad_t3<CODE>(__funnelshift_l(w11.y, w10.y, st.sh), 0u, 0u, st);
  } else if constexpr (CT::fb == 3) {
    const uint4 fa = lds128_imm<OFF>(pfa);
    const uint32_t fb0_x = __shfl_xor_sync(0xffffffffu, fa.x, 4);
    const uint32_t fb0_y = __shfl_xor_sync(0xffffffffu, fa.y, 4);
    const uint32_t fb1_x = __shfl_xor_sync(0xffffffffu, fa.z, 4);
    const uint32_t fb1_y = __shfl_xor_sync(0xffffffffu, fa.w, 4);
    a[0] = decode_quad_t3<CODE>(__funnelshift_l(w01.x, w00.x, st.sh), fa.x, fb0_x, st);
    a[1] = decode_quad_t3<CODE>(__funnelshift_l(w11.x, w10.x, st.sh), fa.z, fb1_x, st);
    a[2] = decode_quad_t3<CODE>(__funnelshift_l(w01.y, w00.y, st.sh), fa.y, fb0_y, st);
    a[3] = decode_quad_t3<CODE>(__funnelshift_l(w11.y, w10.y, st.sh), fa.w, fb1_y, st);
  } else {
    const uint4 fa = lds128_imm<OFF>(pfa);
    a[0] = decode_quad_t3<CODE>(__funnelshift_l(w01.x, w00.x, st.sh), fa.x, 0u, st);
    a[1] = decode_quad_t3<CODE>(__funnelshift_l(w11.x, w10.x, st.sh), fa.z, 0u, st);
    a[2] = decode_quad_t3<CODE>(__funnelshift_l(w01.y, w00.y, st.sh), fa.y, 0u, st);
    a[3] = decode_quad_t3<CODE>(__funnelshift_l(w11.y, w10.y, st.sh), fa.w, 0u, st);
  }
}

// Exact zero-I2F block-128 flush helper (handles even c2, odd c2, and plain8 c2=256).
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

// Host utilities
bool is_u32_or_i32_t3(at::ScalarType dt) { return dt == at::kInt || dt == at::kUInt32; }

void check_same_dev_t3(const at::Tensor& ref, const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.device() == ref.device(), "_fitq2_C: ", name, " must be on the same CUDA device as x");
}

int device_sms_t3(int dev) {
  static int cache[64] = {0};
  if (dev < 0 || dev >= 64) dev = 0;
  if (cache[dev] == 0) {
    int n = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    cache[dev] = n > 0 ? n : 108;
  }
  return cache[dev];
}

int device_coop_supported_t3(int dev) {
  static int cache[64] = {-1};
  if (dev < 0 || dev >= 64) dev = 0;
  if (cache[dev] < 0) {
    int v = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrCooperativeLaunch, dev));
    cache[dev] = v;
  }
  return cache[dev];
}

template <auto KernelFn>
void set_smem_once_t3(int smem) {
  if (smem <= 48 * 1024) return;
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  const int idx = (dev >= 0 && dev < 64) ? dev : 0;
  static int cached[64] = {0};
  if (cached[idx] >= smem) return;
  C10_CUDA_CHECK(cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cached[idx] = smem;
}

template <auto KernelFn>
int coop_max_bps_t3(int threads, int smem) {
  set_smem_once_t3<KernelFn>(smem);
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int bps = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, KernelFn, threads, smem));
  return bps;
}

// Generic shared-memory wide FWHT (for rot_in > 128 in prep kernels).
__device__ __forceinline__ void fwht_shared_wide(float* v, int n, int b) {
  for (int h = 1; h < b; h <<= 1) {
    for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
      const int j = (i / h) * 2 * h + (i % h);
      const float a = v[j], c = v[j + h];
      v[j] = a + c;
      v[j + h] = a - c;
    }
    __syncthreads();
  }
}

// Common fast warp-register prep kernel (rot_in <= 128) for arbitrary row count R (handles grouped M*G or linear M).
// Supports per-group sign_in when sign_in_stride > 0 (g = row % G).
__global__ void __launch_bounds__(1024) t3_prep_a8_reg_kernel(const void* __restrict__ x, int R, int G_mod, int K,
                                                              const uint32_t* __restrict__ sign_in,
                                                              int sign_in_stride, int rot_in, float rscale,
                                                              int x_bf16, int x_vec, int8_t* __restrict__ xq,
                                                              float* __restrict__ xs, int* __restrict__ xsum) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
  const int row = int(blockIdx.x);
  if (row >= R) return;
  const int nb = K >> 7;
  const int g = (G_mod > 1) ? (row % G_mod) : 0;
  const uint32_t* sin_ptr = (rot_in > 1) ? (sign_in + int64_t(g) * sign_in_stride) : nullptr;
  const void* x_row = x_bf16 ? static_cast<const void*>(reinterpret_cast<const __nv_bfloat16*>(x) + int64_t(row) * K)
                             : static_cast<const void*>(reinterpret_cast<const float*>(x) + int64_t(row) * K);
  int8_t* xq_row = xq + int64_t(row) * K;
  float* xs_row = xs + int64_t(row) * nb;
  int* xsum_row = xsum + int64_t(row) * nb;

  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    float v[4];
    load_in4_signed(x_row, col, sin_ptr, rot_in, x_bf16 != 0, x_vec != 0, v);
    if (rot_in > 1) {
      fwht4x32(v, lane, rot_in);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= rscale;
    }
    warp_quant_block128(v, lane, xq_row + 128 * blk, xs_row + blk, xsum_row + blk);
  }
}

// Wide rot_in > 128 prep kernel (Grid: (R, K / rot_in)).
__global__ void __launch_bounds__(1024) t3_prep_a8_wide_kernel(const void* __restrict__ x, int R, int G_mod, int K,
                                                               const uint32_t* __restrict__ sign_in,
                                                               int sign_in_stride, int rot_in, float rscale,
                                                               int x_bf16, int8_t* __restrict__ xq,
                                                               float* __restrict__ xs, int* __restrict__ xsum) {
  extern __shared__ __align__(16) float sv[];
  const int row = int(blockIdx.x);
  if (row >= R) return;
  const int chunk = rot_in;
  const int col0 = int(blockIdx.y) * chunk;
  const int g = (G_mod > 1) ? (row % G_mod) : 0;
  const uint32_t* sin_ptr = sign_in + int64_t(g) * sign_in_stride;
  const int nb_k = K >> 7;
  const int blk0 = col0 >> 7;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;

  for (int i = tid; i < chunk; i += blockDim.x) {
    float val = x_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x)[int64_t(row) * K + col0 + i])
                       : reinterpret_cast<const float*>(x)[int64_t(row) * K + col0 + i];
    const uint32_t bit = (__ldg(sin_ptr + ((col0 + i) >> 5)) >> ((col0 + i) & 31)) & 1u;
    sv[i] = flip_sign(val, bit);
  }
  __syncthreads();
  fwht_shared_wide(sv, chunk, rot_in);
  const int n_sub = chunk >> 7;
  for (int sb = warp; sb < n_sub; sb += warps) {
    const int c = 128 * sb + 4 * lane;
    const float4 f = *reinterpret_cast<const float4*>(sv + c);
    float v[4] = {f.x * rscale, f.y * rscale, f.z * rscale, f.w * rscale};
    warp_quant_block128(v, lane, xq + int64_t(row) * K + col0 + 128 * sb, xs + int64_t(row) * nb_k + blk0 + sb,
                        xsum + int64_t(row) * nb_k + blk0 + sb);
  }
}

void launch_t3_prep_a8(const void* x, int R, int G_mod, int K, const uint32_t* sign_in, int sign_in_stride,
                       int rot_in, bool x_bf16, int8_t* xq, float* xs, int* xsum, cudaStream_t st) {
  const float rscale = dscale(rot_in);
  if (rot_in <= 128) {
    const int nb_k = K >> 7;
    const int warps = (nb_k <= 32) ? std::max(4, nb_k) : ((nb_k == 40) ? 20 : 32);
    const int x_vec = x_bf16 ? (((reinterpret_cast<uintptr_t>(x) & 7u) == 0u) ? 1 : 0)
                             : (((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) ? 1 : 0);
    t3_prep_a8_reg_kernel<<<static_cast<unsigned>(R), warps * 32, 0, st>>>(
        x, R, G_mod, K, sign_in, sign_in_stride, rot_in, rscale, x_bf16 ? 1 : 0, x_vec, xq, xs, xsum);
  } else {
    const int chunk = rot_in;
    const size_t smem = static_cast<size_t>(chunk) * sizeof(float);
    const int thr = (chunk <= 256) ? 256 : (chunk <= 1024 ? 256 : 512);
    set_smem_once_t3<t3_prep_a8_wide_kernel>(static_cast<int>(smem));
    t3_prep_a8_wide_kernel<<<dim3(static_cast<unsigned>(R), static_cast<unsigned>(K / chunk)), thr, smem, st>>>(
        x, R, G_mod, K, sign_in, sign_in_stride, rot_in, rscale, x_bf16 ? 1 : 0, xq, xs, xsum);
  }
}

// ============================================================================
// KERNEL A: Batched Grouped wo_a (fitq2_grouped_woa_a8)
// ============================================================================
// Input x: [M, G, K] contiguous (no transpose!). Output out: [M, G, N_g] contiguous (no transpose!).
// Streams: packed [G, K/16, N_g/16, W] int32/uint32 OR plain8 [G, N_g, K] uint8.
// Decode (M <= 16, rot_in <= 128): single-launch fused in-CTA A8 quantization (double-buffered SMEM sA[2],
// zero xq HBM traffic) + self-resetting PTX-coherent Split-K when pre-zeroed ws is provided.

struct WoaLayout {
  int64_t kcnt;
  int64_t parts;
  int64_t words;
};

inline WoaLayout make_woa_layout(int64_t max_rows, int64_t groups, int64_t n_group, int64_t k) {
  WoaLayout L{};
  const int64_t R = std::max<int64_t>(1, max_rows);
  const int64_t G = std::max<int64_t>(1, groups);
  const int64_t Ng = std::max<int64_t>(128, n_group);
  const int64_t K = std::max<int64_t>(128, k);
  const int64_t n_tiles = Ng / 128;
  // Decode path runs for M <= 32 with TR = (M <= 8 ? 8 : (M <= 16 ? 16 : 32)), so m_tiles is always 1.
  // Keeping units = G * n_tiles (independent of M) guarantees L.kcnt and L.parts never shift
  // or overlap when one pre-zeroed ws is reused across mixed decode batch sizes M in 1..32.
  const int64_t units = G * n_tiles;
  const int64_t max_s = std::min<int64_t>(kMaxWoaSplitK, std::max<int64_t>(1, K / 256));
  const int64_t g_max = (R <= 8) ? 1 : (R <= 16 ? 2 : 4);
  int64_t o = 0;
  L.kcnt = o;   o += al4(units + 16);
  L.parts = o;  o += al4(units * max_s * 1024 * g_max);
  L.words = o;
  return L;
}

struct WoaDecodeParams {
  const void* x;          // bf16 or fp32 [M, G, K]
  const void* streams;    // packed [G, K/16, N_g/16, W] or stage_major or plain8 [G, N_g, K]
  const float* s_row;     // [G, N_g]
  const uint32_t* sign_in;
  const uint32_t* out_signs;
  const int8_t* xq;       // pre-quantized [M, G, K] for Wave E1 preq decode
  const float* xs;        // pre-quantized [M, G, K/128]
  const int* xsum;        // pre-quantized [M, G, K/128]
  int* kcnt;              // non-null when single-launch ws split-K merge is active
  float* parts;           // non-null when split_k > 1
  void* out;              // bf16 or fp32 [M, G, N_g]
  int code_id;
  int M, G_grp, N_g, K;
  int rot_in, rot_out;
  int sign_in_stride;     // 0 = shared across groups; K/32 = per-group
  int split_k;
  int fused_merge;        // 1 = self-resetting in-kernel merge via kcnt/parts; 0 = write [S,M,G,N_g] partials
  float unit;
  float rscale_in;
  int x_bf16, x_vec, out_bf16, out_vec;
};

// Persistent capture-safe L2-resident scratch for Wave E1 pre-quantized grouped wo_a decode (zero at::empty!).
constexpr int64_t kWoaScratchMaxMGK = 32LL * 4 * 4096;        // 512 KiB xq (covers M<=32, G<=4, K<=4096)
constexpr int64_t kWoaScratchMaxMGBlk = 32LL * 4 * 32;        // 4096 floats/ints (16 KiB each)
constexpr int64_t kWoaScratchMaxExtFloats = 16LL * 32 * 4096; // 8 MiB external Split-K partials

struct WoaScratchDev {
  std::atomic<bool> init{false};
  int8_t* xq = nullptr;
  float* xs = nullptr;
  int* xsum = nullptr;
  float* ext_parts = nullptr;
};

WoaScratchDev g_woa_scratch[64];
std::mutex g_woa_scratch_mu;

WoaScratchDev* get_or_init_woa_scratch(int dev, cudaStream_t st) {
  if (dev < 0 || dev >= 64) dev = 0;
  WoaScratchDev& slot = g_woa_scratch[dev];
  if (slot.init.load(std::memory_order_acquire)) return &slot;
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_woa_scratch_mu);
  if (slot.init.load(std::memory_order_relaxed)) return &slot;
  int8_t* xq = nullptr;
  float* xs = nullptr;
  int* xsum = nullptr;
  float* ext_parts = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&xq, size_t(kWoaScratchMaxMGK)));
  C10_CUDA_CHECK(cudaMalloc(&xs, size_t(kWoaScratchMaxMGBlk) * sizeof(float)));
  C10_CUDA_CHECK(cudaMalloc(&xsum, size_t(kWoaScratchMaxMGBlk) * sizeof(int)));
  C10_CUDA_CHECK(cudaMalloc(&ext_parts, size_t(kWoaScratchMaxExtFloats) * sizeof(float)));
  slot.xq = xq;
  slot.xs = xs;
  slot.xsum = xsum;
  slot.ext_parts = ext_parts;
  slot.init.store(true, std::memory_order_release);
  return &slot;
}

template <int TR, int NST, bool IS_PLAIN8>
struct WoaPreqSmem {
  static constexpr uint32_t HDR_BYTES = 128u;
  static constexpr uint32_t AST = uint32_t(TR * 64);
  static constexpr uint32_t META_STG = IS_PLAIN8 ? 128u : 256u;
  static constexpr uint32_t W_OFF = AST + META_STG;
  static constexpr uint32_t ZS_BYTES = 8u * kZsLin * 4u;

  static constexpr int smem_bytes(int W) {
    const uint32_t w_stg = IS_PLAIN8 ? (128u * 64u) : (uint32_t(W) * 128u);
    const uint32_t ring = uint32_t(NST) * (W_OFF + w_stg);
    return int(HDR_BYTES + (ring > ZS_BYTES ? ring : ZS_BYTES));
  }
};

template <int TR, int NST, bool IS_PLAIN8>
struct WoaDecSmem {
  // Double-buffered activation block-128: 2 * (TR * 128 B q + TR * 4 B xs + TR * 4 B xsum) + 128B header
  static constexpr uint32_t HDR_BYTES = 128u;  // flag + padding
  static constexpr uint32_t A_HALF_BYTES = uint32_t(TR * 64);
  static constexpr uint32_t A_BLK_BYTES = uint32_t(TR * 128);
  static constexpr uint32_t SC_BLK_BYTES = uint32_t(TR * 8);  // xs[TR] + xsum[TR]
  static constexpr uint32_t A_SLOT_BYTES = ((A_BLK_BYTES + SC_BLK_BYTES + 127u) & ~127u);
  static constexpr uint32_t A_TOTAL_BYTES = 2u * A_SLOT_BYTES;
  static constexpr uint32_t ZS_BYTES = 8u * kZsLin * 4u;

  static constexpr int smem_bytes(int W) {
    const uint32_t w_stg = IS_PLAIN8 ? (128u * 64u) : (uint32_t(W) * 128u);
    const uint32_t u = A_TOTAL_BYTES + uint32_t(NST) * w_stg;
    return int(HDR_BYTES + (u > ZS_BYTES ? u : ZS_BYTES));
  }
};

// On-the-fly block-128 quantization of TR rows of x[m0..m0+nrows_m, g, blk_k*128..] directly into
// double-buffered XOR-swizzled SMEM slot (zero HBM xq traffic, zero bank conflicts).
template <int TR>
__device__ __forceinline__ void woa_quant_block128_smem(const WoaDecodeParams& p, unsigned char* slot_base, int g,
                                                        int m0, int nrows_m, int blk_k, const uint32_t* sin_g) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr uint32_t HALF_BYTES = uint32_t(TR * 64);
  constexpr uint32_t A_BYTES = uint32_t(TR * 128);
  float* s_xs = reinterpret_cast<float*>(slot_base + A_BYTES);
  int* s_xsum = reinterpret_cast<int*>(slot_base + A_BYTES + TR * 4);

  const int col0 = blk_k * 128;
  const int c_full = lane >> 2;
  const int half = c_full >> 2;  // 0 = K[0..63], 1 = K[64..127]
  const int c = c_full & 3;
  const int sub = lane & 3;
  const float rsc = p.rscale_in;

#pragma unroll
  for (int rp = 0; rp < TR / 8; ++rp) {
    if (TR > 8 && 8 * rp >= nrows_m) break;
    const int r = 8 * rp + warp;
    const int m_idx = m0 + (r < nrows_m ? r : 0);
    const int64_t row_off = int64_t(m_idx) * p.G_grp + g;
    const void* x_row = p.x_bf16
                            ? static_cast<const void*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + row_off * p.K)
                            : static_cast<const void*>(reinterpret_cast<const float*>(p.x) + row_off * p.K);
    float v[4];
    load_in4_signed(x_row, col0 + 4 * lane, sin_g, p.rot_in, p.x_bf16 != 0, p.x_vec != 0, v);
    if (p.rot_in > 1) {
      fwht4x32(v, lane, p.rot_in);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= rsc;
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
__device__ __forceinline__ void woa_decode_epilogue(const WoaDecodeParams& p, unsigned char* smraw, int g_grp,
                                                    int nblk, int m0, int nrows_m, int s, int ub,
                                                    float (&facc)[G_TOK][4], bool odd_c2 = false) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int r0 = 128 * nblk;
  const int zrow = 16 * warp + rq;
  const int g_req = (nrows_m + 7) >> 3;

  // Deterministic self-resetting Split-K merge inside the single launch when fused_merge == 1.
  // Coalesced float4 layout [g * kThreads + tid] avoids 4x-8x cache-sector amplification at G_TOK > 1.
  if (p.split_k > 1 && p.fused_merge) {
    const int64_t split_stride = int64_t(1024) * G_TOK;
    float4* mine = reinterpret_cast<float4*>(p.parts + (int64_t(ub) * p.split_k + s) * split_stride);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      mine[g * kThreads + tid] = make_float4(facc[g][0], facc[g][1], facc[g][2], facc[g][3]);
    }
    __threadfence();
    __syncthreads();
    int* s_flag = reinterpret_cast<int*>(smraw);
    if (tid == 0) {
      const bool last = (atomic_add_acq_rel_gpu(p.kcnt + ub, 1) == p.split_k - 1);
      if (last) atomicExch(p.kcnt + ub, 0);
      s_flag[0] = last ? 1 : 0;
    }
    __syncthreads();
    if (!s_flag[0]) return;
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) facc[g][0] = facc[g][1] = facc[g][2] = facc[g][3] = 0.0f;
    for (int o = 0; o < p.split_k; ++o) {
      const float4* oth = reinterpret_cast<const float4*>(p.parts + (int64_t(ub) * p.split_k + o) * split_stride);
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

  const bool split_ext = (p.split_k > 1 && !p.fused_merge);
  const float* sr_g = p.s_row + int64_t(g_grp) * p.N_g;
  const uint32_t* os_g = (p.rot_out > 1) ? (p.out_signs + int64_t(g_grp) * (p.N_g >> 5)) : nullptr;

  const float scale_p = odd_c2 ? 0.5f : 1.0f;
  float usr0 = scale_p, usr1 = scale_p;
  if (!split_ext) {
    const float eff_unit = odd_c2 ? (0.5f * p.unit) : p.unit;
    usr0 = eff_unit * __ldg(sr_g + r0 + zrow);
    usr1 = eff_unit * __ldg(sr_g + r0 + zrow + 8);
  }
  const float rso = dscale(p.rot_out);
  const uint32_t sb = (!split_ext && p.rot_out > 1) ? sign_nib(os_g, r0 + 4 * lane) : 0u;
  float* zs = reinterpret_cast<float*>(smraw + 128u);

#pragma unroll
  for (int g = 0; g < G_TOK; ++g) {
    if (G_TOK > 1 && g >= g_req) break;
    {
      float* zA = zs + (2 * c2_lane) * kZsLin;
      float* zB = zA + kZsLin;
      zA[zrow] = facc[g][0] * usr0;
      zB[zrow] = facc[g][1] * usr0;
      zA[zrow + 8] = facc[g][2] * usr1;
      zB[zrow + 8] = facc[g][3] * usr1;
    }
    __syncthreads();
    if (8 * g + warp < nrows_m) {
      const int m = m0 + 8 * g + warp;
      const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsLin + 4 * lane);
      const int64_t out_row = int64_t(m) * p.G_grp + g_grp;
      if (split_ext) {
        const int64_t poff = (int64_t(s) * p.M * p.G_grp + out_row) * p.N_g + r0 + 4 * lane;
        *reinterpret_cast<float4*>(p.parts + poff) = q4;
      } else {
        float v[4] = {q4.x, q4.y, q4.z, q4.w};
        if (p.rot_out > 1) {
          fwht4x32(v, lane, p.rot_out);
#pragma unroll
          for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * rso, sb >> i);
        }
        store_out4(p.out, out_row * p.N_g + r0 + 4 * lane, v, p.out_bf16 != 0, p.out_vec != 0);
      }
    }
    __syncthreads();
  }
}

template <int CODE, int TR, int NST, int G_TOK>
__device__ __forceinline__ void run_woa_dec_packed_kloop(const WoaDecodeParams& p, unsigned char* smraw,
                                                         uint32_t sm_base, const PackedSetup& pst, const char* w_src0,
                                                         const char* w_src1, int64_t w_adv, int g_grp, int m0,
                                                         int nrows_m, int b_lo, int b_cnt, const uint32_t* sin_g,
                                                         float (&facc)[G_TOK][4]) {
  using Sm = WoaDecSmem<TR, NST, false>;
  using CT = T3CodeTraits<CODE>;
  constexpr uint32_t A_HALF = Sm::A_HALF_BYTES;
  constexpr uint32_t A_SLOT = Sm::A_SLOT_BYTES;
  constexpr uint32_t A_TOT = Sm::A_TOTAL_BYTES;
  constexpr uint32_t W_STG = CT::WBYTES_128;
  constexpr uint32_t W_RING = uint32_t(NST) * W_STG;
  constexpr uint32_t KT_STRIDE = CT::kt_stride_128;
  constexpr int WVEC = CT::WVEC_128;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int g_req = (nrows_m + 7) >> 3;
  const uint32_t w_dst0 = sm_base + A_TOT + uint32_t(tid * 16);
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  auto load_w = [&]() {
    if constexpr (WVEC >= 256) {
      cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
      w_src0 += w_adv;
    } else {
      if (tid < WVEC) {
        cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
        w_src0 += w_adv;
      }
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) {
        cp16_evict_first(w_dst0 + 4096u + ld_off, w_src1, w_pol);
        w_src1 += w_adv;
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
    const uint32_t p00 = pst.q00 + w_rd, p01 = pst.q01 + w_rd, p10 = pst.q10 + w_rd, p11 = pst.q11 + w_rd;
    const uint32_t pfa = pst.fa0 + w_rd;
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(sA_half + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      decode_tile_t3<CODE, 0u>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[0], b1[1]);
      decode_tile_t3<CODE, 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a[4];
        decode_tile_t3<CODE, uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
        decode_tile_t3<CODE, uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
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
    // Quantize block b directly into double-buffered sA[b & 1] while weight cp.async is in flight!
    unsigned char* a_slot_ptr = smraw + Sm::HDR_BYTES + uint32_t(b & 1) * A_SLOT;
    const uint32_t a_slot_sm = sm_base + uint32_t(b & 1) * A_SLOT;
    woa_quant_block128_smem<TR>(p, a_slot_ptr, g_grp, m0, nrows_m, b_lo + b, sin_g);

    // Stage 0 (K[0..63])
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load_w();
    cp_commit();
    compute_stage(w_rd, a_slot_sm);
    w_rd = (w_rd + W_STG == W_RING) ? 0u : w_rd + W_STG;

    // Stage 1 (K[64..127])
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load_w();
    cp_commit();
    compute_stage(w_rd, a_slot_sm + A_HALF);
    w_rd = (w_rd + W_STG == W_RING) ? 0u : w_rd + W_STG;

    // Flush block-128 directly from SMEM s_xs / s_xsum (zero global __ldg!).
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

// Wave E1: stage_major grouped wo_a decode K-loop (linear stage cp.async, LDS.64 coarse + LDS.128 fine,
// mma_u8s8_init, g < g_req trimming, odd-c2 0.5f epilogue fold).
template <int CODE, int TR, int NST, int G_TOK>
__device__ __forceinline__ void run_woa_dec_packed_sm_kloop(const WoaDecodeParams& p, unsigned char* smraw,
                                                            uint32_t sm_base, const PackedSetup& pst,
                                                            const char* w_src0, int g_grp, int m0, int nrows_m,
                                                            int b_lo, int b_cnt, const uint32_t* sin_g,
                                                            float (&facc)[G_TOK][4]) {
  using Sm = WoaDecSmem<TR, NST, false>;
  using CT = T3CodeTraits<CODE>;
  constexpr uint32_t A_HALF = Sm::A_HALF_BYTES;
  constexpr uint32_t A_SLOT = Sm::A_SLOT_BYTES;
  constexpr uint32_t A_TOT = Sm::A_TOTAL_BYTES;
  constexpr uint32_t W_STG = CT::WBYTES_128;
  constexpr uint32_t W_RING = uint32_t(NST) * W_STG;
  constexpr uint32_t HF_STRIDE_SM = 2u * CT::kt_stride_128;
  constexpr int WVEC = CT::WVEC_128;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int g_req = (nrows_m + 7) >> 3;
  const uint32_t w_dst0 = sm_base + A_TOT + uint32_t(tid * 16);
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  auto load_w = [&]() {
    if constexpr (WVEC >= 256) {
      cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    } else if (tid < WVEC) {
      cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) cp16_evict_first(w_dst0 + 4096u + ld_off, w_src0 + 4096, w_pol);
    }
    w_src0 += W_STG;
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

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t w_rd, uint32_t sA_half, const int* s_xsum) {
    const uint32_t p00 = pst.q00 + w_rd, p01 = pst.q01 + w_rd, p10 = pst.q10 + w_rd, p11 = pst.q11 + w_rd;
    const uint32_t pfa = pst.fa0 + w_rd;
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(sA_half + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      decode_kt_pair_sm_t3<CODE, 0u>(p00, p01, p10, p11, pfa, pst, a);
      if constexpr (IS_FIRST) {
        if constexpr ((CT::c2 & 1) == 0) {
          constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
          const int2 xsm = *reinterpret_cast<const int2*>(s_xsum + 2 * c2_lane);
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], kBiasBits - c_int * uint32_t(xsm.x),
                        kBiasBits - c_int * uint32_t(xsm.y));
        } else {
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], 0u, 0u);
        }
      } else {
        mma_u8s8(iacc[0], a, b1[0], b1[1]);
      }
      decode_kt_pair_sm_t3<CODE, HF_STRIDE_SM>(p00, p01, p10, p11, pfa, pst, a);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a[4];
        decode_kt_pair_sm_t3<CODE, uint32_t(HF) * HF_STRIDE_SM>(p00, p01, p10, p11, pfa, pst, a);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
          if (g >= g_req) break;
          uint32_t b[4];
          ldm4(sA_half + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          if constexpr (IS_FIRST && HF == 0) {
            if constexpr ((CT::c2 & 1) == 0) {
              constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
              const int r0A = 8 * g + 2 * c2_lane;
              const int2 x0 = *reinterpret_cast<const int2*>(s_xsum + r0A);
              mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - c_int * uint32_t(x0.x),
                            kBiasBits - c_int * uint32_t(x0.y));
              if (g + 1 < g_req) {
                const int2 x1 = *reinterpret_cast<const int2*>(s_xsum + r0A + 8);
                mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - c_int * uint32_t(x1.x),
                              kBiasBits - c_int * uint32_t(x1.y));
              }
            } else {
              mma_u8s8_init(iacc[g], a, b[0], b[1], 0u, 0u);
              if (g + 1 < g_req) mma_u8s8_init(iacc[g + 1], a, b[2], b[3], 0u, 0u);
            }
          } else {
            mma_u8s8(iacc[g], a, b[0], b[1]);
            if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
          }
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
    woa_quant_block128_smem<TR>(p, a_slot_ptr, g_grp, m0, nrows_m, b_lo + b, sin_g);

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
      if constexpr ((CT::c2 & 1) == 0) {
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
      } else {
        const int2 xsm = *reinterpret_cast<const int2*>(s_xsum + rA);
        const uint32_t mbA = kBiasBits - uint32_t(CT::c2) * uint32_t(xsm.x);
        const uint32_t mbB = kBiasBits - uint32_t(CT::c2) * uint32_t(xsm.y);
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][0]), mbA)), kBiasF), sc.x, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][1]), mbB)), kBiasF), sc.y, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][2]), mbA)), kBiasF), sc.x, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][3]), mbB)), kBiasF), sc.y, facc[g][3]);
      }
    }
  }
}

// Single-code stage_major grouped wo_a decode (codes 11..14, notably 100% of DSv4.1 packed wo_a = fq6 CODE=14!).
template <int CODE, int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) grouped_woa_decode_packed_sm_single_kernel(const WoaDecodeParams p) {
  using Sm = WoaDecSmem<TR, NST, false>;
  using CT = T3CodeTraits<CODE>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int z = int(blockIdx.z);
  const int g_grp = z / p.split_k;
  const int s = z - g_grp * p.split_k;
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NB_g = p.N_g >> 7;
  const int NS = p.K >> 6;
  const int64_t stage_off = (int64_t(g_grp) * NB_g + nblk) * NS + int64_t(b_lo) * 2;
  const char* w_src0 =
      reinterpret_cast<const char*>(reinterpret_cast<const uint32_t*>(p.streams) + stage_off * 32 * CT::W) + tid * 16;

  PackedSetup pst{};
  init_packed_setup_sm<CODE>(pst, lane, sm_base + Sm::A_TOTAL_BYTES + uint32_t(warp * 8 * CT::W));
  const uint32_t* sin_g = (p.rot_in > 1) ? (p.sign_in + int64_t(g_grp) * p.sign_in_stride) : nullptr;

  float facc[G_TOK][4];
  run_woa_dec_packed_sm_kloop<CODE, TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt,
                                                    sin_g, facc);

  cp_wait<0>();
  __syncthreads();
  const int n_tiles = p.N_g >> 7;
  const int ub = (g_grp * int(gridDim.y) + mblk) * n_tiles + nblk;
  woa_decode_epilogue<G_TOK>(p, smraw, g_grp, nblk, m0, nrows_m, s, ub, facc, (CT::c2 & 1) != 0);
}

// Generic stage_major grouped wo_a decode fallback for codes 0..10.
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) grouped_woa_decode_packed_sm_generic_kernel(const WoaDecodeParams p) {
  using Sm = WoaDecSmem<TR, NST, false>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int z = int(blockIdx.z);
  const int g_grp = z / p.split_k;
  const int s = z - g_grp * p.split_k;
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
  const int NB_g = p.N_g >> 7;
  const int NS = p.K >> 6;
  const int64_t stage_off = (int64_t(g_grp) * NB_g + nblk) * NS + int64_t(b_lo) * 2;
  const char* w_src0 =
      reinterpret_cast<const char*>(reinterpret_cast<const uint32_t*>(p.streams) + stage_off * 32 * W) + tid * 16;

  PackedSetup pst{};
  init_packed_setup_sm_rt(pst, code, lane, sm_base + Sm::A_TOTAL_BYTES + uint32_t(warp * 8 * W));
  const uint32_t* sin_g = (p.rot_in > 1) ? (p.sign_in + int64_t(g_grp) * p.sign_in_stride) : nullptr;

  float facc[G_TOK][4];
  bool odd_c2 = false;
  switch (code) {
    case 0:  run_woa_dec_packed_sm_kloop<0,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); odd_c2 = true; break;
    case 1:  run_woa_dec_packed_sm_kloop<1,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 2:  run_woa_dec_packed_sm_kloop<2,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); odd_c2 = true; break;
    case 3:  run_woa_dec_packed_sm_kloop<3,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 4:  run_woa_dec_packed_sm_kloop<4,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 5:  run_woa_dec_packed_sm_kloop<5,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 6:  run_woa_dec_packed_sm_kloop<6,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); odd_c2 = true; break;
    case 7:  run_woa_dec_packed_sm_kloop<7,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); odd_c2 = true; break;
    case 8:  run_woa_dec_packed_sm_kloop<8,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 9:  run_woa_dec_packed_sm_kloop<9,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    default: run_woa_dec_packed_sm_kloop<10, TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); odd_c2 = true; break;
  }

  cp_wait<0>();
  __syncthreads();
  const int n_tiles = p.N_g >> 7;
  const int ub = (g_grp * int(gridDim.y) + mblk) * n_tiles + nblk;
  woa_decode_epilogue<G_TOK>(p, smraw, g_grp, nblk, m0, nrows_m, s, ub, facc, odd_c2);
}

// Wave E1: Pre-quantized stage_major grouped wo_a decode (eliminates 8x redundant per-CTA FWHT at M>8!).
template <int CODE, int TR, int NST, int G_TOK>
__device__ __forceinline__ void run_woa_preq_packed_sm_kloop(const WoaDecodeParams& p, unsigned char* sm_body,
                                                             uint32_t sm_base, const PackedSetup& pst,
                                                             const char* a_src, uint32_t a_dst, const char* w_src0,
                                                             int g_grp, int m0, int nrows_m, int nb_K, int b_lo,
                                                             int b_cnt, float (&facc)[G_TOK][4]) {
  static_assert(G_TOK == 1 || (G_TOK % 2) == 0, "run_woa_preq_packed_sm_kloop requires G_TOK == 1 or even");
  using Sm = WoaPreqSmem<TR, NST, false>;
  using CT = T3CodeTraits<CODE>;
  constexpr uint32_t META_OFF = Sm::AST;
  constexpr uint32_t W_OFF = Sm::W_OFF;
  constexpr int OVEC_G = 8 * G_TOK * 4;
  constexpr int WVEC = CT::WVEC_128;
  constexpr uint32_t STG = W_OFF + CT::WBYTES_128;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t HF_STRIDE_SM = 2u * CT::kt_stride_128;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int g_req = (nrows_m + 7) >> 3;
  const uint32_t w_dst0 = sm_base + W_OFF + uint32_t(tid * 16);
  const uint64_t w_pol = make_evict_first_policy();

  const bool load_a = (tid < nrows_m * 4);
  const bool load_meta = ((CT::c2 & 1) == 0) ? (tid < nrows_m) : ((tid < nrows_m) || (tid >= TR && tid < TR + nrows_m));
  const float* xs_src = nullptr;
  const int* xsum_src = nullptr;
  const uint32_t* meta_src_u32 = nullptr;
  uint32_t meta_dst_base = 0u;
  if constexpr ((CT::c2 & 1) == 0) {
    const int m_meta = m0 + (load_meta ? tid : 0);
    const int64_t moff = (int64_t(m_meta) * p.G_grp + g_grp) * nb_K + b_lo;
    xs_src = p.xs + moff;
    xsum_src = p.xsum + moff;
    if (tid >= nrows_m && tid < TR) {
#pragma unroll
      for (int stg = 0; stg < NST; ++stg) {
        *reinterpret_cast<uint32_t*>(sm_body + META_OFF + uint32_t(stg) * STG + uint32_t(tid * 4)) = 0u;
      }
    }
  } else {
    if (tid < TR) {
      if (tid < nrows_m) {
        meta_src_u32 = reinterpret_cast<const uint32_t*>(p.xs + (int64_t(m0 + tid) * p.G_grp + g_grp) * nb_K + b_lo);
        meta_dst_base = sm_base + META_OFF + uint32_t(tid * 4);
      } else {
#pragma unroll
        for (int stg = 0; stg < NST; ++stg) {
          *reinterpret_cast<uint32_t*>(sm_body + META_OFF + uint32_t(stg) * STG + uint32_t(tid * 4)) = 0u;
        }
      }
    } else if (tid < 2 * TR) {
      const int r2 = tid - TR;
      if (r2 < nrows_m) {
        meta_src_u32 = reinterpret_cast<const uint32_t*>(p.xsum + (int64_t(m0 + r2) * p.G_grp + g_grp) * nb_K + b_lo);
        meta_dst_base = sm_base + META_OFF + 128u + uint32_t(r2 * 4);
      } else {
#pragma unroll
        for (int stg = 0; stg < NST; ++stg) {
          *reinterpret_cast<uint32_t*>(sm_body + META_OFF + 128u + uint32_t(stg) * STG + uint32_t(r2 * 4)) = 0u;
        }
      }
    }
  }

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if (load_a) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    if constexpr (WVEC >= 256) {
      cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    } else if (tid < WVEC) {
      cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) cp16_evict_first(w_dst0 + 4096u + ld_off, w_src0 + 4096, w_pol);
    }
    w_src0 += CT::WBYTES_128;

    const int b_cur = stg_idx >> 1;
    if constexpr ((CT::c2 & 1) == 0) {
      if (load_meta) {
        const uint32_t mdst = sm_base + META_OFF + ld_off + uint32_t(tid * 4);
        if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
        else cp4_ca(mdst, xs_src + b_cur);
      }
    } else {
      if ((stg_idx & 1) != 0 && load_meta) {
        cp4_ca(meta_dst_base + ld_off, meta_src_u32 + b_cur);
      }
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  int iacc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm_base + rd;
    const uint32_t p00 = pst.q00 + rd, p01 = pst.q01 + rd, p10 = pst.q10 + rd, p11 = pst.q11 + rd;
    const uint32_t pfa = pst.fa0 + rd;
    const int* s_xsum = reinterpret_cast<const int*>(sm_body + META_OFF + rd);
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      decode_kt_pair_sm_t3<CODE, 0u>(p00, p01, p10, p11, pfa, pst, a);
      if constexpr (IS_FIRST) {
        if constexpr ((CT::c2 & 1) == 0) {
          constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
          const int2 xsm = *reinterpret_cast<const int2*>(s_xsum + 2 * c2_lane);
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], kBiasBits - c_int * uint32_t(xsm.x),
                        kBiasBits - c_int * uint32_t(xsm.y));
        } else {
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], 0u, 0u);
        }
      } else {
        mma_u8s8(iacc[0], a, b1[0], b1[1]);
      }
      decode_kt_pair_sm_t3<CODE, HF_STRIDE_SM>(p00, p01, p10, p11, pfa, pst, a);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a[4];
        decode_kt_pair_sm_t3<CODE, uint32_t(HF) * HF_STRIDE_SM>(p00, p01, p10, p11, pfa, pst, a);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
          if (g >= g_req) break;
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          if constexpr (IS_FIRST && HF == 0) {
            if constexpr ((CT::c2 & 1) == 0) {
              constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
              const int r0A = 8 * g + 2 * c2_lane;
              const int2 x0 = *reinterpret_cast<const int2*>(s_xsum + r0A);
              mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - c_int * uint32_t(x0.x),
                            kBiasBits - c_int * uint32_t(x0.y));
              if (g + 1 < g_req) {
                const int2 x1 = *reinterpret_cast<const int2*>(s_xsum + r0A + 8);
                mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - c_int * uint32_t(x1.x),
                              kBiasBits - c_int * uint32_t(x1.y));
              }
            } else {
              mma_u8s8_init(iacc[g], a, b[0], b[1], 0u, 0u);
              if (g + 1 < g_req) mma_u8s8_init(iacc[g + 1], a, b[2], b[3], 0u, 0u);
            }
          } else {
            mma_u8s8(iacc[g], a, b[0], b[1]);
            if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
          }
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
    compute_stage.template operator()<true>(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();
    compute_stage.template operator()<false>(rd);

    const float* s_xs = reinterpret_cast<const float*>(sm_body + META_OFF + rd);
    const int* s_xsum_odd = reinterpret_cast<const int*>(sm_body + META_OFF + 128u + rd);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_xs + rA);
      if constexpr ((CT::c2 & 1) == 0) {
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
      } else {
        const int2 xsm = *reinterpret_cast<const int2*>(s_xsum_odd + rA);
        const uint32_t mbA = kBiasBits - uint32_t(CT::c2) * uint32_t(xsm.x);
        const uint32_t mbB = kBiasBits - uint32_t(CT::c2) * uint32_t(xsm.y);
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][0]), mbA)), kBiasF), sc.x, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][1]), mbB)), kBiasF), sc.y, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][2]), mbA)), kBiasF), sc.x, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(add2_iadd3(uint32_t(iacc[g][3]), mbB)), kBiasF), sc.y, facc[g][3]);
      }
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }
}

template <int CODE, int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) grouped_woa_preq_packed_sm_single_kernel(const WoaDecodeParams p) {
  using Sm = WoaPreqSmem<TR, NST, false>;
  using CT = T3CodeTraits<CODE>;
  constexpr int OVEC_G = 8 * G_TOK * 4;
  extern __shared__ __align__(16) unsigned char smraw[];
  unsigned char* sm_body = smraw + Sm::HDR_BYTES;
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm_body));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int z = int(blockIdx.z);
  const int g_grp = z / p.split_k;
  const int s = z - g_grp * p.split_k;
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const char* a_src = reinterpret_cast<const char*>(p.xq);
  uint32_t a_dst = sm_base;
  if (tid < OVEC_G) {
    const int r = tid >> 2, c = tid & 3;
    const int rs = r < nrows_m ? r : 0;
    const int64_t a_row = int64_t(m0 + rs) * p.G_grp + g_grp;
    a_src = reinterpret_cast<const char*>(p.xq) + a_row * p.K + int64_t(b_lo) * 128 + c * 16;
    a_dst = sm_base + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  const int NB_g = p.N_g >> 7;
  const int NS = p.K >> 6;
  const int64_t stage_off = (int64_t(g_grp) * NB_g + nblk) * NS + int64_t(b_lo) * 2;
  const char* w_src0 =
      reinterpret_cast<const char*>(reinterpret_cast<const uint32_t*>(p.streams) + stage_off * 32 * CT::W) + tid * 16;

  PackedSetup pst{};
  init_packed_setup_sm<CODE>(pst, lane, sm_base + Sm::W_OFF + uint32_t(warp * 8 * CT::W));

  float facc[G_TOK][4];
  run_woa_preq_packed_sm_kloop<CODE, TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m,
                                                     nb_K, b_lo, b_cnt, facc);
  cp_wait<0>();
  __syncthreads();
  const int ub = (g_grp * int(gridDim.y) + mblk) * NB_g + nblk;
  woa_decode_epilogue<G_TOK>(p, smraw, g_grp, nblk, m0, nrows_m, s, ub, facc, (CT::c2 & 1) != 0);
}

template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) grouped_woa_preq_packed_sm_generic_kernel(const WoaDecodeParams p) {
  using Sm = WoaPreqSmem<TR, NST, false>;
  constexpr int OVEC_G = 8 * G_TOK * 4;
  extern __shared__ __align__(16) unsigned char smraw[];
  unsigned char* sm_body = smraw + Sm::HDR_BYTES;
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm_body));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int z = int(blockIdx.z);
  const int g_grp = z / p.split_k;
  const int s = z - g_grp * p.split_k;
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const char* a_src = reinterpret_cast<const char*>(p.xq);
  uint32_t a_dst = sm_base;
  if (tid < OVEC_G) {
    const int r = tid >> 2, c = tid & 3;
    const int rs = r < nrows_m ? r : 0;
    const int64_t a_row = int64_t(m0 + rs) * p.G_grp + g_grp;
    a_src = reinterpret_cast<const char*>(p.xq) + a_row * p.K + int64_t(b_lo) * 128 + c * 16;
    a_dst = sm_base + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  const int code = p.code_id;
  const int W = code_words(code);
  const int NB_g = p.N_g >> 7;
  const int NS = p.K >> 6;
  const int64_t stage_off = (int64_t(g_grp) * NB_g + nblk) * NS + int64_t(b_lo) * 2;
  const char* w_src0 =
      reinterpret_cast<const char*>(reinterpret_cast<const uint32_t*>(p.streams) + stage_off * 32 * W) + tid * 16;

  PackedSetup pst{};
  init_packed_setup_sm_rt(pst, code, lane, sm_base + Sm::W_OFF + uint32_t(warp * 8 * W));

  float facc[G_TOK][4];
  bool odd_c2 = false;
  switch (code) {
    case 0:  run_woa_preq_packed_sm_kloop<0,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); odd_c2 = true; break;
    case 1:  run_woa_preq_packed_sm_kloop<1,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 2:  run_woa_preq_packed_sm_kloop<2,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); odd_c2 = true; break;
    case 3:  run_woa_preq_packed_sm_kloop<3,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 4:  run_woa_preq_packed_sm_kloop<4,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 5:  run_woa_preq_packed_sm_kloop<5,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 6:  run_woa_preq_packed_sm_kloop<6,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); odd_c2 = true; break;
    case 7:  run_woa_preq_packed_sm_kloop<7,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); odd_c2 = true; break;
    case 8:  run_woa_preq_packed_sm_kloop<8,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    case 9:  run_woa_preq_packed_sm_kloop<9,  TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); break;
    default: run_woa_preq_packed_sm_kloop<10, TR, NST, G_TOK>(p, sm_body, sm_base, pst, a_src, a_dst, w_src0, g_grp, m0, nrows_m, nb_K, b_lo, b_cnt, facc); odd_c2 = true; break;
  }
  cp_wait<0>();
  __syncthreads();
  const int ub = (g_grp * int(gridDim.y) + mblk) * NB_g + nblk;
  woa_decode_epilogue<G_TOK>(p, smraw, g_grp, nblk, m0, nrows_m, s, ub, facc, odd_c2);
}

// Pre-quantized plain8 grouped wo_a decode (saves ~13.5 us/call x 17L = -0.23 ms/step at M=24!).
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) grouped_woa_preq_plain8_kernel(const WoaDecodeParams p) {
  static_assert(G_TOK == 1 || (G_TOK % 2) == 0, "grouped_woa_preq_plain8_kernel requires G_TOK == 1 or even");
  using Sm = WoaPreqSmem<TR, NST, true>;
  constexpr uint32_t META_OFF = Sm::AST;
  constexpr uint32_t W_OFF = Sm::W_OFF;
  constexpr int OVEC_G = 8 * G_TOK * 4;
  constexpr uint32_t STG = W_OFF + 128u * 64u;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  extern __shared__ __align__(16) unsigned char smraw[];
  unsigned char* sm_body = smraw + Sm::HDR_BYTES;
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm_body));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int z = int(blockIdx.z);
  const int g_grp = z / p.split_k;
  const int s = z - g_grp * p.split_k;
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;
  const int nchunk = b_cnt * 2;
  const int r0 = 128 * nblk;
  const int k0 = b_lo * 128;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool load_a = (tid < nrows_m * 4);
  const bool load_meta = (tid < nrows_m);
  const char* a_src = reinterpret_cast<const char*>(p.xq);
  uint32_t a_dst = sm_base;
  if (load_a) {
    const int r = tid >> 2, c = tid & 3;
    const int64_t a_row = int64_t(m0 + r) * p.G_grp + g_grp;
    a_src = reinterpret_cast<const char*>(p.xq) + a_row * p.K + k0 + c * 16;
    a_dst = sm_base + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  const int m_meta = m0 + (load_meta ? tid : 0);
  const int64_t moff = (int64_t(m_meta) * p.G_grp + g_grp) * nb_K + b_lo;
  const float* xs_src = p.xs + moff;
  const int* xsum_src = p.xsum + moff;
  if (tid >= nrows_m && tid < TR) {
#pragma unroll
    for (int stg = 0; stg < NST; ++stg) {
      *reinterpret_cast<uint32_t*>(sm_body + META_OFF + uint32_t(stg) * STG + uint32_t(tid * 4)) = 0u;
    }
  }

  const int wr0 = tid >> 2, wc = tid & 3, wr1 = wr0 + 64;
  const char* w_base = reinterpret_cast<const char*>(p.streams) + int64_t(g_grp) * p.N_g * p.K;
  const char* w_src0 = w_base + int64_t(r0 + wr0) * p.K + k0 + wc * 16;
  const char* w_src1 = w_base + int64_t(r0 + wr1) * p.K + k0 + wc * 16;
  const uint32_t w_dst0 = sm_base + W_OFF + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm_base + W_OFF + uint32_t(wr1 * 64 + ((wc ^ ((wr1 >> 1) & 3)) * 16));
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if (load_a) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    cp16_evict_first(w_dst1 + ld_off, w_src1, w_pol);
    w_src0 += 64;
    w_src1 += 64;
    if (load_meta) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm_base + META_OFF + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
      else cp4_ca(mdst, xs_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm_base + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm_base + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int g_req = (nrows_m + 7) >> 3;

  int iacc[G_TOK][4];
  float facc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm_base + rd;
    const int* s_xsum = reinterpret_cast<const int*>(sm_body + META_OFF + rd);
    if constexpr (G_TOK == 1) {
      uint32_t a0[4], a1[4], b1[4];
      ldm4(wa_off0 + rd, a0);
      ldm4(wa_off1 + rd, a1);
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      if constexpr (IS_FIRST) {
        const int2 xsm = *reinterpret_cast<const int2*>(s_xsum + 2 * c2_lane);
        mma_u8s8_init(iacc[0], a0, b1[0], b1[1], kBiasBits - (uint32_t(xsm.x) << 7),
                      kBiasBits - (uint32_t(xsm.y) << 7));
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
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        if constexpr (IS_FIRST) {
          const int r0A = 8 * g + 2 * c2_lane;
          const int2 x0 = *reinterpret_cast<const int2*>(s_xsum + r0A);
          mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - (uint32_t(x0.x) << 7),
                        kBiasBits - (uint32_t(x0.y) << 7));
          if (g + 1 < g_req) {
            const int2 x1 = *reinterpret_cast<const int2*>(s_xsum + r0A + 8);
            mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - (uint32_t(x1.x) << 7),
                          kBiasBits - (uint32_t(x1.y) << 7));
          }
        } else {
          mma_u8s8(iacc[g], a, b[0], b[1]);
          if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
        }
      }
      ldm4(wa_off1 + rd, a);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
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

    const float* s_xs = reinterpret_cast<const float*>(sm_body + META_OFF + rd);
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
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }

  cp_wait<0>();
  __syncthreads();
  const int n_tiles = p.N_g >> 7;
  const int ub = (g_grp * int(gridDim.y) + mblk) * n_tiles + nblk;
  woa_decode_epilogue<G_TOK>(p, smraw, g_grp, nblk, m0, nrows_m, s, ub, facc, false);
}

// Grid: (N_g / 128, (M + TR - 1) / TR, G * split_k)
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) grouped_woa_decode_packed_kernel(const WoaDecodeParams p) {
  using Sm = WoaDecSmem<TR, NST, false>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int z = int(blockIdx.z);
  const int g_grp = z / p.split_k;
  const int s = z - g_grp * p.split_k;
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
  const int NT_g = p.N_g >> 4;
  const int KT_tot = p.K >> 4;
  const int kt0 = b_lo * 8;
  const int WVEC = 8 * W;
  const uint32_t* st_g = reinterpret_cast<const uint32_t*>(p.streams) + int64_t(g_grp) * KT_tot * NT_g * W;
  const char* wbase = reinterpret_cast<const char*>(st_g + int64_t(kt0) * NT_g * W);
  const int64_t w_adv = int64_t(4) * NT_g * W * 4;
  const uint32_t div_hw = kDivHalfW[code];
  const int nt0 = 8 * nblk;
  auto make_wsrc = [&](int wv) -> const char* {
    const int kt_loc = int((uint32_t(wv >> 2) * div_hw) >> 16);
    const int iv = wv - kt_loc * (2 * W);
    return wbase + (int64_t(kt_loc) * NT_g + nt0) * W * 4 + iv * 16;
  };
  const char* w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
  const char* w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;

  PackedSetup pst{};
  init_packed_setup(pst, code, lane, sm_base + Sm::A_TOTAL_BYTES + uint32_t(warp * 4 * W));
  const uint32_t* sin_g = (p.rot_in > 1) ? (p.sign_in + int64_t(g_grp) * p.sign_in_stride) : nullptr;

  float facc[G_TOK][4];
  switch (code) {
    case 0:  run_woa_dec_packed_kloop<0,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 1:  run_woa_dec_packed_kloop<1,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 2:  run_woa_dec_packed_kloop<2,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 3:  run_woa_dec_packed_kloop<3,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 4:  run_woa_dec_packed_kloop<4,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 5:  run_woa_dec_packed_kloop<5,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 6:  run_woa_dec_packed_kloop<6,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 7:  run_woa_dec_packed_kloop<7,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 8:  run_woa_dec_packed_kloop<8,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 9:  run_woa_dec_packed_kloop<9,  TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 10: run_woa_dec_packed_kloop<10, TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 11: run_woa_dec_packed_kloop<11, TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 12: run_woa_dec_packed_kloop<12, TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    case 13: run_woa_dec_packed_kloop<13, TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
    default: run_woa_dec_packed_kloop<14, TR, NST, G_TOK>(p, smraw, sm_base, pst, w_src0, w_src1, w_adv, g_grp, m0, nrows_m, b_lo, b_cnt, sin_g, facc); break;
  }

  cp_wait<0>();
  __syncthreads();
  const int n_tiles = p.N_g >> 7;
  const int ub = (g_grp * int(gridDim.y) + mblk) * n_tiles + nblk;
  woa_decode_epilogue<G_TOK>(p, smraw, g_grp, nblk, m0, nrows_m, s, ub, facc);
}

// Plain8 (code_id=15) single-launch grouped decode kernel with in-CTA fused quantization.
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) grouped_woa_decode_plain8_kernel(const WoaDecodeParams p) {
  using Sm = WoaDecSmem<TR, NST, true>;
  constexpr uint32_t A_HALF = Sm::A_HALF_BYTES;
  constexpr uint32_t A_SLOT = Sm::A_SLOT_BYTES;
  constexpr uint32_t A_TOT = Sm::A_TOTAL_BYTES;
  constexpr uint32_t W_STG = 128u * 64u;
  constexpr uint32_t W_RING = uint32_t(NST) * W_STG;

  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));

  const int nblk = int(blockIdx.x);
  const int mblk = int(blockIdx.y);
  const int z = int(blockIdx.z);
  const int g_grp = z / p.split_k;
  const int s = z - g_grp * p.split_k;
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.split_k;
  const int b_hi = ((s + 1) * nb_K) / p.split_k;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;
  const int nchunk = b_cnt * 2;
  const int r0 = 128 * nblk;
  const int k0 = b_lo * 128;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wr0 = tid >> 2, wc = tid & 3, wr1 = wr0 + 64;
  const char* w_base = reinterpret_cast<const char*>(p.streams) + int64_t(g_grp) * p.N_g * p.K;
  const char* w_src0 = w_base + int64_t(r0 + wr0) * p.K + k0 + wc * 16;
  const char* w_src1 = w_base + int64_t(r0 + wr1) * p.K + k0 + wc * 16;
  const uint32_t w_dst0 = sm_base + A_TOT + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm_base + A_TOT + uint32_t(wr1 * 64 + ((wc ^ ((wr1 >> 1) & 3)) * 16));

  const uint64_t w_pol = make_evict_first_policy();
  uint32_t ld_off = 0;
  auto load_w = [&]() {
    cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    cp16_evict_first(w_dst1 + ld_off, w_src1, w_pol);
    w_src0 += 64;
    w_src1 += 64;
    ld_off = (ld_off + W_STG == W_RING) ? 0u : ld_off + W_STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm_base + A_TOT + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm_base + A_TOT + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int g_req = (nrows_m + 7) >> 3;
  const uint32_t* sin_g = (p.rot_in > 1) ? (p.sign_in + int64_t(g_grp) * p.sign_in_stride) : nullptr;

  int iacc[G_TOK][4];
  float facc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t w_rd, uint32_t sA_half, const int* s_xsum) {
    constexpr uint32_t kBiasBits = 0x4B400000u;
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

  constexpr float kBiasF = 12582912.0f;
  uint32_t w_rd = 0;
  for (int b = 0; b < b_cnt; ++b) {
    unsigned char* a_slot_ptr = smraw + Sm::HDR_BYTES + uint32_t(b & 1) * A_SLOT;
    const uint32_t a_slot_sm = sm_base + uint32_t(b & 1) * A_SLOT;
    woa_quant_block128_smem<TR>(p, a_slot_ptr, g_grp, m0, nrows_m, b_lo + b, sin_g);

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

  cp_wait<0>();
  __syncthreads();
  const int n_tiles = p.N_g >> 7;
  const int ub = (g_grp * int(gridDim.y) + mblk) * n_tiles + nblk;
  woa_decode_epilogue<G_TOK>(p, smraw, g_grp, nblk, m0, nrows_m, s, ub, facc);
}

// Fallback Split-K reduce kernel when caller passes empty ws and split_k > 1.
// Grid: (N_g / 128, (M * G + 7) / 8), 256 threads.
__global__ void __launch_bounds__(256) grouped_woa_split_epilogue_kernel(
    const float* __restrict__ partials, const float* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    void* __restrict__ out, int M, int G_grp, int N_g, int S, int rot_out, float unit, int out_bf16, int out_vec) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = int(blockIdx.y) * 8 + warp;
  const int total_rows = M * G_grp;
  if (row >= total_rows) return;
  const int g_grp = row % G_grp;
  const int col = int(blockIdx.x) * 128 + 4 * lane;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int64_t stride = int64_t(total_rows) * N_g;
  const float* src = partials + int64_t(row) * N_g + col;
  for (int s = 0; s < S; ++s) {
    const float4 p4 = *reinterpret_cast<const float4*>(src + int64_t(s) * stride);
    acc[0] += p4.x;
    acc[1] += p4.y;
    acc[2] += p4.z;
    acc[3] += p4.w;
  }

  const float* sr_g = s_row + int64_t(g_grp) * N_g;
  acc[0] *= unit * __ldg(sr_g + col + 0);
  acc[1] *= unit * __ldg(sr_g + col + 1);
  acc[2] *= unit * __ldg(sr_g + col + 2);
  acc[3] *= unit * __ldg(sr_g + col + 3);

  if (rot_out > 1) {
    const uint32_t* os_g = out_signs + int64_t(g_grp) * (N_g >> 5);
    fwht4x32(acc, lane, rot_out);
    const float rso = dscale(rot_out);
    const uint32_t sb = sign_nib(os_g, col);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = flip_sign(acc[i] * rso, sb >> i);
  }
  store_out4(out, int64_t(row) * N_g + col, acc, out_bf16 != 0, out_vec != 0);
}

// ============================================================================
// KERNEL C1: High-Occupancy Tiled IMMA Dense Prefill (128x64 Direct + PreDec 128x96)
// Also serves grouped wo_a prefill (G_grp >= 1, strided xq/out rows m*G_grp + g_grp)!
// ============================================================================
struct PrefillLinParams {
  const void* streams;    // packed [G, K/16, N/16, W] or stage_major [G, N/128, K/64, 2, 8, W, 2] or plain8 [G, N, K] or predec u8
  const float* s_row;     // [G, N]
  const uint32_t* out_signs;  // [G, N/32]
  const int8_t* xq;       // [M, G, K] (row = m * G + g)
  const float* xs;        // [M, G, K/128]
  const int* xsum;        // [M, G, K/128]
  void* out;              // [M, G, N]
  int code_id;
  int M, G_grp, N, K;
  int rot_out;
  float unit;
  int out_bf16, out_vec;
  int c2;                 // 2 * centre (for predec 128x96 code-agnostic engine)
  int layout;             // 0 = input_major, 1 = stage_major
};

// ---- Engine C1-Direct: TR=64 (128x64, G=8, 8x1 warps, NST=3, OCC=2) with SMEM-staged xs/xsum & 2D L2 rasterization
template <int TR, int NST, bool IS_PLAIN8>
struct Pre64Smem {
  static constexpr uint32_t AST = uint32_t(TR * 64);          // 4,096 B
  static constexpr uint32_t META_STG = uint32_t(TR * 4);      // 256 B (even stage: xsum, odd stage: xs)
  static constexpr uint32_t W_MAX = IS_PLAIN8 ? (128u * 64u) : (48u * 128u);
  static constexpr uint32_t STG_MAX = AST + META_STG + W_MAX;
  static constexpr uint32_t RING_MAX = uint32_t(NST) * STG_MAX;
  static constexpr uint32_t ZS_BYTES = 8u * kZsLin * 4u;
  static constexpr int SMEM_MAX = int(RING_MAX > ZS_BYTES ? RING_MAX : ZS_BYTES);

  static constexpr int smem_bytes(int W) {
    const uint32_t w_b = IS_PLAIN8 ? (128u * 64u) : (uint32_t(W) * 128u);
    const uint32_t ring = uint32_t(NST) * (AST + META_STG + w_b);
    return int(ring > ZS_BYTES ? ring : ZS_BYTES);
  }
};

template <int G_TOK>
__device__ __forceinline__ void prefill_lin_epilogue(const PrefillLinParams& p, float* zs, int g_grp, int m0,
                                                     int nrows_m, int r0, float (&facc)[G_TOK][4]) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int zrow = 16 * warp + rq;
  const float* sr_g = p.s_row + int64_t(g_grp) * p.N;
  const uint32_t* os_g = (p.rot_out > 1) ? (p.out_signs + int64_t(g_grp) * (p.N >> 5)) : nullptr;

  const float usr0 = p.unit * __ldg(sr_g + r0 + zrow);
  const float usr1 = p.unit * __ldg(sr_g + r0 + zrow + 8);
  const float rso = dscale(p.rot_out);
  const uint32_t sb = (p.rot_out > 1) ? sign_nib(os_g, r0 + 4 * lane) : 0u;

#pragma unroll
  for (int g = 0; g < G_TOK; ++g) {
    if (8 * g >= nrows_m) break;
    {
      float* zA = zs + (2 * c2_lane) * kZsLin;
      float* zB = zA + kZsLin;
      zA[zrow] = facc[g][0] * usr0;
      zB[zrow] = facc[g][1] * usr0;
      zA[zrow + 8] = facc[g][2] * usr1;
      zB[zrow + 8] = facc[g][3] * usr1;
    }
    __syncthreads();
    if (8 * g + warp < nrows_m) {
      const int m = m0 + 8 * g + warp;
      const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsLin + 4 * lane);
      float v[4] = {q4.x, q4.y, q4.z, q4.w};
      if (p.rot_out > 1) {
        fwht4x32(v, lane, p.rot_out);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * rso, sb >> i);
      }
      store_out4(p.out, (int64_t(m) * p.G_grp + g_grp) * p.N + r0 + 4 * lane, v, p.out_bf16 != 0, p.out_vec != 0);
    }
    __syncthreads();
  }
}

template <int CODE, int TR, int NST, int G_TOK, bool STAGE_MAJOR = false>
__device__ __forceinline__ void run_pre64_packed_kloop(const PrefillLinParams& p, unsigned char* smraw, uint32_t sm,
                                                       const PackedSetup& pst, const char* a_src, uint32_t a_dst,
                                                       const char* w_src0, const char* w_src1, int64_t w_adv,
                                                       const float* xs_src, const int* xsum_src, int nb_K,
                                                       int g_req, float (&facc)[G_TOK][4]) {
  static_assert(G_TOK % 2 == 0, "run_pre64_packed_kloop requires even G_TOK");
  using Sm = Pre64Smem<TR, NST, false>;
  using CT = T3CodeTraits<CODE>;
  constexpr uint32_t AST = Sm::AST;
  constexpr uint32_t META_OFF = AST;
  constexpr uint32_t W_OFF = AST + Sm::META_STG;
  constexpr uint32_t STG = W_OFF + CT::WBYTES_128;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t KT_STRIDE = CT::kt_stride_128;
  constexpr uint32_t HF_STRIDE_SM = 2u * CT::kt_stride_128;
  constexpr int OVEC = TR * 4;  // 256 for TR=64, 128 for TR=32
  constexpr int WVEC = CT::WVEC_128;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = nb_K * 2;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(tid * 16);

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if constexpr (OVEC >= 256) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    } else {
      if (tid < OVEC) {
        cp16_full(a_dst + ld_off, a_src);
        a_src += 64;
      }
    }
    if constexpr (STAGE_MAJOR) {
      if constexpr (WVEC >= 256) {
        cp16_full(w_dst0 + ld_off, w_src0);
      } else if (tid < WVEC) {
        cp16_full(w_dst0 + ld_off, w_src0);
      }
      if constexpr (WVEC > 256) {
        if (tid + 256 < WVEC) cp16_full(w_dst0 + 4096u + ld_off, w_src0 + 4096);
      }
      w_src0 += CT::WBYTES_128;
    } else {
      if constexpr (WVEC >= 256) {
        cp16_full(w_dst0 + ld_off, w_src0);
        w_src0 += w_adv;
      } else {
        if (tid < WVEC) {
          cp16_full(w_dst0 + ld_off, w_src0);
          w_src0 += w_adv;
        }
      }
      if constexpr (WVEC > 256) {
        if (tid + 256 < WVEC) {
          cp16_full(w_dst0 + 4096u + ld_off, w_src1);
          w_src1 += w_adv;
        }
      }
    }
    // Even stage (2*b): stage xsum[0..TR-1]; Odd stage (2*b+1): stage xs[0..TR-1].
    if (tid < TR) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm + META_OFF + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
      else cp4_ca(mdst, xs_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  int iacc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    const uint32_t p00 = pst.q00 + rd, p01 = pst.q01 + rd, p10 = pst.q10 + rd, p11 = pst.q11 + rd;
    const uint32_t pfa = pst.fa0 + rd;
    const int* s_xsum = reinterpret_cast<const int*>(smraw + META_OFF + rd);
    auto run_hf = [&]<int HF>() {
      uint32_t a[4];
      if constexpr (STAGE_MAJOR) {
        decode_kt_pair_sm_t3<CODE, uint32_t(HF) * HF_STRIDE_SM>(p00, p01, p10, p11, pfa, pst, a);
      } else {
        decode_tile_t3<CODE, uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
        decode_tile_t3<CODE, uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      }
      const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
        if constexpr (IS_FIRST && HF == 0) {
          if constexpr ((CT::c2 & 1) == 0) {
            constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
            const int r0A = 8 * g + 2 * c2_lane;
            const int r1A = r0A + 8;
            mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - c_int * uint32_t(s_xsum[r0A]),
                          kBiasBits - c_int * uint32_t(s_xsum[r0A + 1]));
            mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - c_int * uint32_t(s_xsum[r1A]),
                          kBiasBits - c_int * uint32_t(s_xsum[r1A + 1]));
          } else {
            mma_u8s8_init(iacc[g], a, b[0], b[1], 0u, 0u);
            mma_u8s8_init(iacc[g + 1], a, b[2], b[3], 0u, 0u);
          }
        } else {
          mma_u8s8(iacc[g], a, b[0], b[1]);
          mma_u8s8(iacc[g + 1], a, b[2], b[3]);
        }
      }
    };
    run_hf.template operator()<0>();
    run_hf.template operator()<1>();
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load();
    cp_commit();
  }

  uint32_t rd = 0;
  for (int b = 0; b < nb_K; ++b) {
    // Stage 0 (even): holds xsum
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load();
    cp_commit();
    int sumA_odd[G_TOK], sumB_odd[G_TOK];
    if constexpr ((CT::c2 & 1) == 1) {
      const int* s_xsum = reinterpret_cast<const int*>(smraw + META_OFF + rd);
#pragma unroll
      for (int g = 0; g < G_TOK; ++g) {
        const int rA = 8 * g + 2 * c2_lane;
        sumA_odd[g] = s_xsum[rA];
        sumB_odd[g] = s_xsum[rA + 1];
      }
    }
    compute_stage.template operator()<true>(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    // Stage 1 (odd): holds xs
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();
    compute_stage.template operator()<false>(rd);

    const float* s_xs = reinterpret_cast<const float*>(smraw + META_OFF + rd);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_xs + rA);
      if constexpr ((CT::c2 & 1) == 0) {
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
      } else {
        const uint32_t mbA = kBiasBits - uint32_t(CT::c2) * uint32_t(sumA_odd[g]);
        const uint32_t mbB = kBiasBits - uint32_t(CT::c2) * uint32_t(sumB_odd[g]);
        const float hsA = 0.5f * sc.x, hsB = 0.5f * sc.y;
        const uint32_t u0 = uint32_t(iacc[g][0]), u1 = uint32_t(iacc[g][1]);
        const uint32_t u2 = uint32_t(iacc[g][2]), u3 = uint32_t(iacc[g][3]);
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(u0 + u0 + mbA), kBiasF), hsA, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(u1 + u1 + mbB), kBiasF), hsB, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(u2 + u2 + mbA), kBiasF), hsA, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(u3 + u3 + mbB), kBiasF), hsB, facc[g][3]);
      }
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }
}

// Grid: (n_tiles * m_tiles, G_grp)
template <int TR, int NST, int G_TOK, int OCC, bool STAGE_MAJOR = false>
__global__ void __launch_bounds__(kThreads, OCC) linear_prefill_tr64_packed_kernel(const PrefillLinParams p) {
  using Sm = Pre64Smem<TR, NST, false>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));

  const int n_tiles = p.N >> 7;
  const int m_tiles = (p.M + TR - 1) / TR;
  if (int(blockIdx.x) >= n_tiles * m_tiles) return;
  int nblk = 0, mblk = 0;
  raster2_2d<8>(int(blockIdx.x), n_tiles, m_tiles, nblk, mblk);
  const int g_grp = int(blockIdx.y);
  const int r0 = 128 * nblk;
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nb_K = p.K >> 7;
  const int g_req = (nrows_m + 7) >> 3;

  const int r_a = tid >> 2, c_a = tid & 3;
  const int rs_a = r_a < nrows_m ? r_a : 0;
  const int64_t a_row = int64_t(m0 + rs_a) * p.G_grp + g_grp;
  const char* a_src = reinterpret_cast<const char*>(p.xq) + a_row * p.K + c_a * 16;
  const uint32_t a_dst = sm + uint32_t(r_a * 64 + ((c_a ^ ((r_a >> 1) & 3)) * 16));

  const int m_meta = m0 + (tid < nrows_m ? tid : 0);
  const int64_t meta_off = (int64_t(m_meta) * p.G_grp + g_grp) * nb_K;
  const float* xs_src = p.xs + meta_off;
  const int* xsum_src = p.xsum + meta_off;

  const int code = p.code_id;
  const int W = code_words(code);
  const char* w_src0 = nullptr;
  const char* w_src1 = nullptr;
  int64_t w_adv = 0;
  PackedSetup pst{};
  if constexpr (STAGE_MAJOR) {
    const int NS = p.K >> 6;
    const int64_t stage_off = (int64_t(g_grp) * n_tiles + nblk) * NS;
    w_src0 = reinterpret_cast<const char*>(reinterpret_cast<const uint32_t*>(p.streams) + stage_off * 32 * W) + tid * 16;
    init_packed_setup_sm_rt(pst, code, lane, sm + Sm::AST + Sm::META_STG + uint32_t(warp * 8 * W));
  } else {
    const int NT_mat = p.N >> 4;
    const int KT_tot = p.K >> 4;
    const int WVEC = 8 * W;
    const uint32_t* st_g = reinterpret_cast<const uint32_t*>(p.streams) + int64_t(g_grp) * KT_tot * NT_mat * W;
    const char* wbase = reinterpret_cast<const char*>(st_g);
    w_adv = int64_t(4) * NT_mat * W * 4;
    const uint32_t div_hw = kDivHalfW[code];
    const int nt0 = 8 * nblk;
    auto make_wsrc = [&](int wv) -> const char* {
      const int kt_loc = int((uint32_t(wv >> 2) * div_hw) >> 16);
      const int iv = wv - kt_loc * (2 * W);
      return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
    };
    w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
    w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;
    init_packed_setup(pst, code, lane, sm + Sm::AST + Sm::META_STG + uint32_t(warp * 4 * W));
  }

  float facc[G_TOK][4];
  switch (code) {
    case 0:  run_pre64_packed_kloop<0,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 1:  run_pre64_packed_kloop<1,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 2:  run_pre64_packed_kloop<2,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 3:  run_pre64_packed_kloop<3,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 4:  run_pre64_packed_kloop<4,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 5:  run_pre64_packed_kloop<5,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 6:  run_pre64_packed_kloop<6,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 7:  run_pre64_packed_kloop<7,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 8:  run_pre64_packed_kloop<8,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 9:  run_pre64_packed_kloop<9,  TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 10: run_pre64_packed_kloop<10, TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 11: run_pre64_packed_kloop<11, TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 12: run_pre64_packed_kloop<12, TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    case 13: run_pre64_packed_kloop<13, TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
    default: run_pre64_packed_kloop<14, TR, NST, G_TOK, STAGE_MAJOR>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, xs_src, xsum_src, nb_K, g_req, facc); break;
  }

  cp_wait<0>();
  __syncthreads();
  prefill_lin_epilogue<G_TOK>(p, reinterpret_cast<float*>(smraw), g_grp, m0, nrows_m, r0, facc);
}

// Engine C1-Direct for plain8 TR=64 (128x64, G=8, NST=3, OCC=2) with SMEM-staged xs/xsum.
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) linear_prefill_tr64_plain8_kernel(const PrefillLinParams p) {
  using Sm = Pre64Smem<TR, NST, true>;
  constexpr uint32_t AST = Sm::AST;
  constexpr uint32_t META_OFF = AST;
  constexpr uint32_t W_OFF = AST + Sm::META_STG;
  constexpr uint32_t STG = W_OFF + 128u * 64u;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr int OVEC = TR * 4;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));

  const int n_tiles = p.N >> 7;
  const int m_tiles = (p.M + TR - 1) / TR;
  if (int(blockIdx.x) >= n_tiles * m_tiles) return;
  int nblk = 0, mblk = 0;
  raster2_2d<8>(int(blockIdx.x), n_tiles, m_tiles, nblk, mblk);
  const int g_grp = int(blockIdx.y);
  const int r0 = 128 * nblk;
  const int m0 = mblk * TR;
  const int nrows_m = min(TR, p.M - m0);
  if (nrows_m <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nb_K = p.K >> 7;
  const int nchunk = nb_K * 2;
  const int g_req = (nrows_m + 7) >> 3;

  const int r_a = tid >> 2, c_a = tid & 3;
  const int rs_a = r_a < nrows_m ? r_a : 0;
  const char* a_src = reinterpret_cast<const char*>(p.xq) + (int64_t(m0 + rs_a) * p.G_grp + g_grp) * p.K + c_a * 16;
  const uint32_t a_dst = sm + uint32_t(r_a * 64 + ((c_a ^ ((r_a >> 1) & 3)) * 16));

  const int m_meta = m0 + (tid < nrows_m ? tid : 0);
  const int64_t meta_off = (int64_t(m_meta) * p.G_grp + g_grp) * nb_K;
  const float* xs_src = p.xs + meta_off;
  const int* xsum_src = p.xsum + meta_off;

  const int wr0 = tid >> 2, wc = tid & 3, wr1 = wr0 + 64;
  const char* w_base = reinterpret_cast<const char*>(p.streams) + int64_t(g_grp) * p.N * p.K;
  const char* w_src0 = w_base + int64_t(r0 + wr0) * p.K + wc * 16;
  const char* w_src1 = w_base + int64_t(r0 + wr1) * p.K + wc * 16;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm + W_OFF + uint32_t(wr1 * 64 + ((wc ^ ((wr1 >> 1) & 3)) * 16));

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if constexpr (OVEC >= 256) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    } else if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_full(w_dst0 + ld_off, w_src0);
    cp16_full(w_dst1 + ld_off, w_src1);
    w_src0 += 64;
    w_src1 += 64;
    if (tid < TR) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm + META_OFF + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
      else cp4_ca(mdst, xs_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
  const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);

  int iacc[G_TOK][4];
  float facc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    uint32_t a0[4], a1[4];
    ldm4(wa_off0 + rd, a0);
    ldm4(wa_off1 + rd, a1);
    const int* s_xsum = reinterpret_cast<const int*>(smraw + META_OFF + rd);
#pragma unroll
    for (int g = 0; g + 1 < G_TOK; g += 2) {
      if (g >= g_req) break;
      uint32_t b[4];
      ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
      if constexpr (IS_FIRST) {
        const int r0A = 8 * g + 2 * c2_lane;
        const int r1A = r0A + 8;
        mma_u8s8_init(iacc[g], a0, b[0], b[1], kBiasBits - (uint32_t(s_xsum[r0A]) << 7),
                      kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7));
        mma_u8s8_init(iacc[g + 1], a0, b[2], b[3], kBiasBits - (uint32_t(s_xsum[r1A]) << 7),
                      kBiasBits - (uint32_t(s_xsum[r1A + 1]) << 7));
      } else {
        mma_u8s8(iacc[g], a0, b[0], b[1]);
        mma_u8s8(iacc[g + 1], a0, b[2], b[3]);
      }
    }
#pragma unroll
    for (int g = 0; g + 1 < G_TOK; g += 2) {
      if (g >= g_req) break;
      uint32_t b[4];
      ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec1, b);
      mma_u8s8(iacc[g], a1, b[0], b[1]);
      mma_u8s8(iacc[g + 1], a1, b[2], b[3]);
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load();
    cp_commit();
  }

  uint32_t rd = 0;
  for (int b = 0; b < nb_K; ++b) {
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
    for (int g = 0; g < G_TOK; ++g) {
      if (g >= g_req) break;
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
  prefill_lin_epilogue<G_TOK>(p, reinterpret_cast<float*>(smraw), g_grp, m0, nrows_m, r0, facc);
}

// ---- Engine C1-PreDec: Single-pass packed (input_major or stage_major, G_grp >= 1) -> pre-swizzled [G, N/128, K/64, 128, 64] uint8
template <int CODE, bool STAGE_MAJOR = false>
__device__ __forceinline__ void predec_stage_body(const uint32_t* __restrict__ streams, uint8_t* __restrict__ out_u8,
                                                  int N, int K, uint8_t* sm_tile, uint32_t sm_w_base) {
  using CT = T3CodeTraits<CODE>;
  constexpr int W = CT::W;
  constexpr int WVEC = CT::WVEC_128;
  constexpr uint32_t KT_STRIDE = CT::kt_stride_128;
  constexpr uint32_t HF_STRIDE_SM = 2u * CT::kt_stride_128;

  const int nblk = int(blockIdx.x);
  const int kblk = int(blockIdx.y);
  const int g_grp = int(blockIdx.z);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n_tiles = N >> 7;
  const int n_k64 = K >> 6;
  const int NT = N >> 4;
  const int KT = K >> 4;
  const uint32_t* streams_g = streams + int64_t(g_grp) * KT * NT * W;

  if constexpr (STAGE_MAJOR) {
    const int64_t stage_off = int64_t(nblk) * n_k64 + kblk;
    const char* w_src = reinterpret_cast<const char*>(streams_g + stage_off * 32 * W) + tid * 16;
    if constexpr (WVEC >= 256) {
      cp16_full(sm_w_base + uint32_t(tid * 16), w_src);
    } else if (tid < WVEC) {
      cp16_full(sm_w_base + uint32_t(tid * 16), w_src);
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) cp16_full(sm_w_base + uint32_t((tid + 256) * 16), w_src + 4096);
    }
  } else {
    const int kt0 = 4 * kblk;
    const int nt0 = 8 * nblk;
    const char* wbase = reinterpret_cast<const char*>(streams_g + int64_t(kt0) * NT * W);
    const uint32_t div_hw = kDivHalfW[CODE];
    auto cp_wv = [&](int wv, uint32_t dst_off) {
      const int kt_loc = int((uint32_t(wv >> 2) * div_hw) >> 16);
      const int iv = wv - kt_loc * (2 * W);
      const char* src = wbase + (int64_t(kt_loc) * NT + nt0) * W * 4 + iv * 16;
      cp16_full(sm_w_base + dst_off, src);
    };
    if constexpr (WVEC >= 256) {
      cp_wv(tid, uint32_t(tid * 16));
    } else if (tid < WVEC) {
      cp_wv(tid, uint32_t(tid * 16));
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) cp_wv(tid + 256, uint32_t((tid + 256) * 16));
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  PackedSetup pst{};
  const int rq = lane >> 2, c2 = lane & 3;
  const int r_lo = 16 * warp + rq;
  const int r_hi = r_lo + 8;
  const int swz_r = (rq >> 1) & 3;  // (r_lo >> 1) & 3 == (r_hi >> 1) & 3 == (rq >> 1) & 3

  uint32_t q_lo[4], q_hi[4];
  if constexpr (STAGE_MAJOR) {
    init_packed_setup_sm<CODE>(pst, lane, sm_w_base + uint32_t(warp * 8 * W));
    uint32_t a0[4], a1[4];
    decode_kt_pair_sm_t3<CODE, 0u>(pst.q00, pst.q01, pst.q10, pst.q11, pst.fa0, pst, a0);
    decode_kt_pair_sm_t3<CODE, HF_STRIDE_SM>(pst.q00, pst.q01, pst.q10, pst.q11, pst.fa0, pst, a1);
    q_lo[0] = a0[0]; q_hi[0] = a0[1];
    q_lo[1] = a0[2]; q_hi[1] = a0[3];
    q_lo[2] = a1[0]; q_hi[2] = a1[1];
    q_lo[3] = a1[2]; q_hi[3] = a1[3];
  } else {
    init_packed_setup(pst, CODE, lane, sm_w_base + uint32_t(warp * 4 * W));
    decode_tile_t3<CODE, 0u>(pst.q00, pst.q01, pst.q10, pst.q11, pst.fa0, pst, q_lo[0], q_hi[0]);
    decode_tile_t3<CODE, KT_STRIDE>(pst.q00, pst.q01, pst.q10, pst.q11, pst.fa0, pst, q_lo[1], q_hi[1]);
    decode_tile_t3<CODE, 2u * KT_STRIDE>(pst.q00, pst.q01, pst.q10, pst.q11, pst.fa0, pst, q_lo[2], q_hi[2]);
    decode_tile_t3<CODE, 3u * KT_STRIDE>(pst.q00, pst.q01, pst.q10, pst.q11, pst.fa0, pst, q_lo[3], q_hi[3]);
  }
  __syncthreads();

#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int c_swz = ks ^ swz_r;
    *reinterpret_cast<uint32_t*>(sm_tile + r_lo * 64 + c_swz * 16 + c2 * 4) = q_lo[ks];
    *reinterpret_cast<uint32_t*>(sm_tile + r_hi * 64 + c_swz * 16 + c2 * 4) = q_hi[ks];
  }
  __syncthreads();

  uint4* dst4 = reinterpret_cast<uint4*>(out_u8 + ((int64_t(g_grp) * n_tiles + nblk) * n_k64 + kblk) * 8192);
  const uint4* src4 = reinterpret_cast<const uint4*>(sm_tile);
  dst4[tid] = src4[tid];
  dst4[tid + 256] = src4[tid + 256];
}

// Grid: (N / 128, K / 64, G_grp), 256 threads, 8,192 B SMEM (unions w_stage <= 6,144 B with out tile 8,192 B).
template <bool STAGE_MAJOR = false>
__global__ void __launch_bounds__(256, 4) fitq2_predec_to_u8_kernel(const uint32_t* __restrict__ streams,
                                                                    uint8_t* __restrict__ out_u8, int code_id,
                                                                    int N, int K) {
  __shared__ __align__(16) uint8_t sm_tile[8192];
  const uint32_t sm_w = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tile));
  switch (code_id) {
    case 0:  predec_stage_body<0,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 1:  predec_stage_body<1,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 2:  predec_stage_body<2,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 3:  predec_stage_body<3,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 4:  predec_stage_body<4,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 5:  predec_stage_body<5,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 6:  predec_stage_body<6,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 7:  predec_stage_body<7,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 8:  predec_stage_body<8,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 9:  predec_stage_body<9,  STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 10: predec_stage_body<10, STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 11: predec_stage_body<11, STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 12: predec_stage_body<12, STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    case 13: predec_stage_body<13, STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
    default: predec_stage_body<14, STAGE_MAJOR>(streams, out_u8, N, K, sm_tile, sm_w); break;
  }
}

// ---- Engine C1-128x96: 6-warp (192t, 2x3 warp-tile, 4x4 IMMA/warp, 168-reg OCC=2, 43.1 KiB SMEM)
// Runs directly on plain8 (TILED_U8=false) AND on pre-decoded tiled u8 (TILED_U8=true) for all 15 packed codes!
template <bool TILED_U8, bool EVEN_C2>
__global__ void __launch_bounds__(kPre96Threads, 2) linear_prefill_128x96_kernel(const PrefillLinParams p) {
  constexpr int TT = 96;
  constexpr int NST = 3;
  constexpr uint32_t W_BYTES = 8192u;
  constexpr uint32_t A_BYTES = uint32_t(TT * 64);   // 6,144 B
  constexpr uint32_t META_BYTES = uint32_t(TT * 4); // 384 B (even stage: xsum, odd stage: xs)
  constexpr uint32_t STG = W_BYTES + A_BYTES + META_BYTES;  // 14,720 B (128B aligned!)
  constexpr uint32_t RING = uint32_t(NST) * STG;            // 44,160 B (43.125 KiB < 48 KiB!)
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  __shared__ __align__(16) unsigned char smraw[RING];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));

  const int n_tiles = p.N >> 7;
  const int m_tiles = (p.M + TT - 1) / TT;
  if (int(blockIdx.x) >= n_tiles * m_tiles) return;
  int nblk = 0, mblk = 0;
  raster2_2d<8>(int(blockIdx.x), n_tiles, m_tiles, nblk, mblk);
  const int g_grp = int(blockIdx.y);
  const int r0 = 128 * nblk;
  const int m0 = mblk * TT;
  const int nrows_m = min(TT, p.M - m0);
  if (nrows_m <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int wr = w & 1;   // 0..1 (each owns 64 output rows = 4 x 16)
  const int wc = w >> 1;  // 0..2 (each owns 32 tokens = 4 x 8)
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3;
  const int nb_K = p.K >> 7;
  const int nchunk = nb_K * 2;
  const int n_k64 = p.K >> 6;

  // Activation cp.async setup: 192 threads = 48 rows x 4 (16B); 2 passes -> 96 rows.
  const int r_sub = tid >> 2, c_sub = tid & 3;
  const int rs0 = r_sub < nrows_m ? r_sub : 0;
  const int rs1 = (r_sub + 48) < nrows_m ? (r_sub + 48) : 0;
  const char* a_src0 = reinterpret_cast<const char*>(p.xq) + (int64_t(m0 + rs0) * p.G_grp + g_grp) * p.K + c_sub * 16;
  const char* a_src1 = reinterpret_cast<const char*>(p.xq) + (int64_t(m0 + rs1) * p.G_grp + g_grp) * p.K + c_sub * 16;
  const uint32_t a_dst0 = sm + W_BYTES + uint32_t(r_sub * 64 + ((c_sub ^ ((r_sub >> 1) & 3)) * 16));
  const uint32_t a_dst1 = sm + W_BYTES + uint32_t((r_sub + 48) * 64 + ((c_sub ^ (((r_sub + 48) >> 1) & 3)) * 16));

  const int m_meta = m0 + (tid < nrows_m ? tid : 0);
  const int64_t meta_off = (int64_t(m_meta) * p.G_grp + g_grp) * nb_K;
  const float* xs_src = p.xs + meta_off;
  const int* xsum_src = p.xsum + meta_off;

  // Weight cp.async setup
  const char* wt_src = nullptr;
  const char* wp_src0 = nullptr;
  const char* wp_src1 = nullptr;
  const char* wp_src2 = nullptr;
  uint32_t wp_dst0 = 0u, wp_dst1 = 0u, wp_dst2 = 0u;
  if constexpr (TILED_U8) {
    wt_src = reinterpret_cast<const char*>(p.streams) + (int64_t(g_grp) * n_tiles + nblk) * n_k64 * 8192 + tid * 16;
  } else {
    const char* w_base = reinterpret_cast<const char*>(p.streams) + int64_t(g_grp) * p.N * p.K;
    wp_src0 = w_base + int64_t(r0 + r_sub) * p.K + c_sub * 16;
    wp_src1 = w_base + int64_t(r0 + r_sub + 48) * p.K + c_sub * 16;
    wp_src2 = w_base + int64_t(r0 + min(127, r_sub + 96)) * p.K + c_sub * 16;
    wp_dst0 = sm + uint32_t(r_sub * 64 + ((c_sub ^ ((r_sub >> 1) & 3)) * 16));
    wp_dst1 = sm + uint32_t((r_sub + 48) * 64 + ((c_sub ^ (((r_sub + 48) >> 1) & 3)) * 16));
    wp_dst2 = sm + uint32_t((r_sub + 96) * 64 + ((c_sub ^ (((r_sub + 96) >> 1) & 3)) * 16));
  }

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if constexpr (TILED_U8) {
      cp16_full(sm + ld_off + uint32_t(tid * 16), wt_src);
      cp16_full(sm + ld_off + uint32_t((tid + 192) * 16), wt_src + 192 * 16);
      if (tid < 128) cp16_full(sm + ld_off + uint32_t((tid + 384) * 16), wt_src + 384 * 16);
      wt_src += 8192;
    } else {
      cp16_full(wp_dst0 + ld_off, wp_src0);
      cp16_full(wp_dst1 + ld_off, wp_src1);
      if (r_sub < 32) cp16_full(wp_dst2 + ld_off, wp_src2);
      wp_src0 += 64;
      wp_src1 += 64;
      wp_src2 += 64;
    }
    cp16_full(a_dst0 + ld_off, a_src0);
    cp16_full(a_dst1 + ld_off, a_src1);
    a_src0 += 64;
    a_src1 += 64;
    if (tid < TT) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm + W_BYTES + A_BYTES + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
      else cp4_ca(mdst, xs_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_base0 = sm + uint32_t((64 * wr + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_base1 = sm + uint32_t((64 * wr + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));
  const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
  const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);
  const uint32_t c_int_u = uint32_t(p.c2 >> 1);
  const uint32_t c2_u = uint32_t(p.c2);

  int iacc[4][4][4];
  float facc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        iacc[i][n][q] = 0;
        facc[i][n][q] = 0.0f;
      }

  auto mma_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t sA = sm + W_BYTES + rd;
    const int* s_xsum = reinterpret_cast<const int*>(smraw + W_BYTES + A_BYTES + rd);
    uint32_t b01[4], b23[4];
    // HF = 0 (K[0..31])
    ldm4(sA + uint32_t((32 * wc + 8 * (lane >> 4) + lr) * 64) + vec0, b01);
    ldm4(sA + uint32_t((32 * wc + 16 + 8 * (lane >> 4) + lr) * 64) + vec0, b23);
    uint32_t mbA[4], mbB[4];
    if constexpr (IS_FIRST && EVEN_C2) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int rA = 32 * wc + 8 * n + 2 * c2_lane;
        mbA[n] = kBiasBits - c_int_u * uint32_t(s_xsum[rA]);
        mbB[n] = kBiasBits - c_int_u * uint32_t(s_xsum[rA + 1]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[4];
      ldm4(wa_base0 + uint32_t(i * 16 * 64) + rd, a);
      if constexpr (IS_FIRST) {
        if constexpr (EVEN_C2) {
          mma_u8s8_init(iacc[i][0], a, b01[0], b01[1], mbA[0], mbB[0]);
          mma_u8s8_init(iacc[i][1], a, b01[2], b01[3], mbA[1], mbB[1]);
          mma_u8s8_init(iacc[i][2], a, b23[0], b23[1], mbA[2], mbB[2]);
          mma_u8s8_init(iacc[i][3], a, b23[2], b23[3], mbA[3], mbB[3]);
        } else {
          mma_u8s8_init(iacc[i][0], a, b01[0], b01[1], 0u, 0u);
          mma_u8s8_init(iacc[i][1], a, b01[2], b01[3], 0u, 0u);
          mma_u8s8_init(iacc[i][2], a, b23[0], b23[1], 0u, 0u);
          mma_u8s8_init(iacc[i][3], a, b23[2], b23[3], 0u, 0u);
        }
      } else {
        mma_u8s8(iacc[i][0], a, b01[0], b01[1]);
        mma_u8s8(iacc[i][1], a, b01[2], b01[3]);
        mma_u8s8(iacc[i][2], a, b23[0], b23[1]);
        mma_u8s8(iacc[i][3], a, b23[2], b23[3]);
      }
    }
    // HF = 1 (K[32..63])
    ldm4(sA + uint32_t((32 * wc + 8 * (lane >> 4) + lr) * 64) + vec1, b01);
    ldm4(sA + uint32_t((32 * wc + 16 + 8 * (lane >> 4) + lr) * 64) + vec1, b23);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[4];
      ldm4(wa_base1 + uint32_t(i * 16 * 64) + rd, a);
      mma_u8s8(iacc[i][0], a, b01[0], b01[1]);
      mma_u8s8(iacc[i][1], a, b01[2], b01[3]);
      mma_u8s8(iacc[i][2], a, b23[0], b23[1]);
      mma_u8s8(iacc[i][3], a, b23[2], b23[3]);
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load();
    cp_commit();
  }

  uint32_t rd = 0;
  for (int b = 0; b < nb_K; ++b) {
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load();
    cp_commit();
    int sumA_odd[4], sumB_odd[4];
    if constexpr (!EVEN_C2) {
      const int* s_xsum = reinterpret_cast<const int*>(smraw + W_BYTES + A_BYTES + rd);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int rA = 32 * wc + 8 * n + 2 * c2_lane;
        sumA_odd[n] = s_xsum[rA];
        sumB_odd[n] = s_xsum[rA + 1];
      }
    }
    mma_stage.template operator()<true>(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();
    mma_stage.template operator()<false>(rd);

    const float* s_xs = reinterpret_cast<const float*>(smraw + W_BYTES + A_BYTES + rd);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const float2 sc = *reinterpret_cast<const float2*>(s_xs + 32 * wc + 8 * n + 2 * c2_lane);
      if constexpr (EVEN_C2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          facc[i][n][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[i][n][0])), kBiasF), sc.x, facc[i][n][0]);
          facc[i][n][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[i][n][1])), kBiasF), sc.y, facc[i][n][1]);
          facc[i][n][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[i][n][2])), kBiasF), sc.x, facc[i][n][2]);
          facc[i][n][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[i][n][3])), kBiasF), sc.y, facc[i][n][3]);
        }
      } else {
        const uint32_t mbA = kBiasBits - c2_u * uint32_t(sumA_odd[n]);
        const uint32_t mbB = kBiasBits - c2_u * uint32_t(sumB_odd[n]);
        const float hsA = 0.5f * sc.x, hsB = 0.5f * sc.y;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t u0 = uint32_t(iacc[i][n][0]), u1 = uint32_t(iacc[i][n][1]);
          const uint32_t u2 = uint32_t(iacc[i][n][2]), u3 = uint32_t(iacc[i][n][3]);
          facc[i][n][0] = fmaf(__fsub_rn(__uint_as_float(u0 + u0 + mbA), kBiasF), hsA, facc[i][n][0]);
          facc[i][n][1] = fmaf(__fsub_rn(__uint_as_float(u1 + u1 + mbB), kBiasF), hsB, facc[i][n][1]);
          facc[i][n][2] = fmaf(__fsub_rn(__uint_as_float(u2 + u2 + mbA), kBiasF), hsA, facc[i][n][2]);
          facc[i][n][3] = fmaf(__fsub_rn(__uint_as_float(u3 + u3 + mbB), kBiasF), hsB, facc[i][n][3]);
        }
      }
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }

  cp_wait<0>();
  __syncthreads();

  // 3-pass conflict-free transpose & epilogue (32 tokens/pass -> 32 * 132 * 4 = 16,896 B <= RING).
  float* zs = reinterpret_cast<float*>(smraw);
  const float* sr_g = p.s_row + int64_t(g_grp) * p.N;
  const uint32_t* os_g = (p.rot_out > 1) ? (p.out_signs + int64_t(g_grp) * (p.N >> 5)) : nullptr;
  float usr0[4], usr1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row_loc = 64 * wr + 16 * i + rq;
    usr0[i] = p.unit * __ldg(sr_g + r0 + row_loc);
    usr1[i] = p.unit * __ldg(sr_g + r0 + row_loc + 8);
  }
  const float rso = dscale(p.rot_out);
  const uint32_t sb = (p.rot_out > 1) ? sign_nib(os_g, r0 + 4 * lane) : 0u;

#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int tok0 = pass * 32;
    if (tok0 >= nrows_m) break;
    const int pass_toks = min(32, nrows_m - tok0);
    if (wc == pass) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int tA = 8 * n + 2 * c2_lane;
        const int tB = tA + 1;
        float* zA = zs + tA * kZsLin;
        float* zB = zs + tB * kZsLin;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int row_loc = 64 * wr + 16 * i + rq;
          zA[row_loc] = facc[i][n][0] * usr0[i];
          zB[row_loc] = facc[i][n][1] * usr0[i];
          zA[row_loc + 8] = facc[i][n][2] * usr1[i];
          zB[row_loc + 8] = facc[i][n][3] * usr1[i];
        }
      }
    }
    __syncthreads();
    for (int lt = w; lt < pass_toks; lt += 6) {
      const float4 q4 = *reinterpret_cast<const float4*>(zs + lt * kZsLin + 4 * lane);
      float v[4] = {q4.x, q4.y, q4.z, q4.w};
      if (p.rot_out > 1) {
        fwht4x32(v, lane, p.rot_out);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * rso, sb >> i);
      }
      const int m = m0 + tok0 + lt;
      store_out4(p.out, (int64_t(m) * p.G_grp + g_grp) * p.N + r0 + 4 * lane, v, p.out_bf16 != 0, p.out_vec != 0);
    }
    __syncthreads();
  }
}

void launch_prefill_lin_gemm(const PrefillLinParams& pp, const c10::Device& dev, cudaStream_t st) {
  const bool is_p8 = (pp.code_id == kPlain8CodeId);
  const bool stage_major = (!is_p8) && (pp.layout == 1);
  const bool use_128x96_p8 = is_p8 && (pp.M >= 96);
  const bool use_predec = (!is_p8) && (pp.M >= 256) &&
                          (int64_t(pp.G_grp) * pp.N * pp.K <= kMaxPredecBytes);

  if (use_128x96_p8) {
    const int n_tiles = pp.N >> 7;
    const int m_tiles = (pp.M + 95) / 96;
    const dim3 grid(static_cast<unsigned>(n_tiles * m_tiles), static_cast<unsigned>(pp.G_grp));
    linear_prefill_128x96_kernel<false, true><<<grid, kPre96Threads, 0, st>>>(pp);
    return;
  }

  if (use_predec) {
    auto opts_u8 = at::TensorOptions().dtype(at::kByte).device(dev);
    at::Tensor u8_buf = at::empty({int64_t(pp.G_grp) * pp.N * pp.K}, opts_u8);
    const dim3 pgrid(static_cast<unsigned>(pp.N >> 7), static_cast<unsigned>(pp.K >> 6),
                     static_cast<unsigned>(pp.G_grp));
    if (stage_major) {
      fitq2_predec_to_u8_kernel<true><<<pgrid, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(pp.streams),
                                                             u8_buf.data_ptr<uint8_t>(), pp.code_id, pp.N, pp.K);
    } else {
      fitq2_predec_to_u8_kernel<false><<<pgrid, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(pp.streams),
                                                              u8_buf.data_ptr<uint8_t>(), pp.code_id, pp.N, pp.K);
    }
    PrefillLinParams p2 = pp;
    p2.streams = u8_buf.data_ptr<uint8_t>();
    const int n_tiles = pp.N >> 7;
    const int m_tiles = (pp.M + 95) / 96;
    const dim3 grid(static_cast<unsigned>(n_tiles * m_tiles), static_cast<unsigned>(pp.G_grp));
    if ((pp.c2 & 1) == 0) {
      linear_prefill_128x96_kernel<true, true><<<grid, kPre96Threads, 0, st>>>(p2);
    } else {
      linear_prefill_128x96_kernel<true, false><<<grid, kPre96Threads, 0, st>>>(p2);
    }
    return;
  }

  // Engine C1-Direct: TR=64 (M > 32) or TR=32 (M <= 32)
  const int n_tiles = pp.N >> 7;
  if (pp.M > 32) {
    const int m_tiles = (pp.M + 63) / 64;
    const dim3 grid(static_cast<unsigned>(n_tiles * m_tiles), static_cast<unsigned>(pp.G_grp));
    if (is_p8) {
      constexpr int smem = Pre64Smem<64, kNstPrefill, true>::SMEM_MAX;
      set_smem_once_t3<linear_prefill_tr64_plain8_kernel<64, kNstPrefill, 8, 2>>(smem);
      linear_prefill_tr64_plain8_kernel<64, kNstPrefill, 8, 2><<<grid, kThreads, smem, st>>>(pp);
    } else if (stage_major) {
      const int smem = Pre64Smem<64, kNstPrefill, false>::smem_bytes(code_words(pp.code_id));
      set_smem_once_t3<linear_prefill_tr64_packed_kernel<64, kNstPrefill, 8, 2, true>>(smem);
      linear_prefill_tr64_packed_kernel<64, kNstPrefill, 8, 2, true><<<grid, kThreads, smem, st>>>(pp);
    } else {
      const int smem = Pre64Smem<64, kNstPrefill, false>::smem_bytes(code_words(pp.code_id));
      set_smem_once_t3<linear_prefill_tr64_packed_kernel<64, kNstPrefill, 8, 2, false>>(smem);
      linear_prefill_tr64_packed_kernel<64, kNstPrefill, 8, 2, false><<<grid, kThreads, smem, st>>>(pp);
    }
  } else {
    const int m_tiles = (pp.M + 31) / 32;
    const dim3 grid(static_cast<unsigned>(n_tiles * m_tiles), static_cast<unsigned>(pp.G_grp));
    if (is_p8) {
      constexpr int smem = Pre64Smem<32, kNstPrefill, true>::SMEM_MAX;
      set_smem_once_t3<linear_prefill_tr64_plain8_kernel<32, kNstPrefill, 4, 2>>(smem);
      linear_prefill_tr64_plain8_kernel<32, kNstPrefill, 4, 2><<<grid, kThreads, smem, st>>>(pp);
    } else if (stage_major) {
      const int smem = Pre64Smem<32, kNstPrefill, false>::smem_bytes(code_words(pp.code_id));
      set_smem_once_t3<linear_prefill_tr64_packed_kernel<32, kNstPrefill, 4, 2, true>>(smem);
      linear_prefill_tr64_packed_kernel<32, kNstPrefill, 4, 2, true><<<grid, kThreads, smem, st>>>(pp);
    } else {
      const int smem = Pre64Smem<32, kNstPrefill, false>::smem_bytes(code_words(pp.code_id));
      set_smem_once_t3<linear_prefill_tr64_packed_kernel<32, kNstPrefill, 4, 2, false>>(smem);
      linear_prefill_tr64_packed_kernel<32, kNstPrefill, 4, 2, false><<<grid, kThreads, smem, st>>>(pp);
    }
  }
}

// ============================================================================
// KERNEL B: Fused Shared-Expert SwiGLU MLP (fitq2_shared_mlp_a8)
// Generalizes TensorFold's fitq2_dec_fused_mlp.cuh to arbitrary H_local % 128 == 0
// (including DeepSeek-V4.1 TP=2 H_local=1152, D=5120) with ZERO BF16 intermediate round-trip!
// ============================================================================
struct SharedMlpLayout {
  int64_t kcnt_gu, kcnt_dn;
  int64_t xq, xs, xsum;
  int64_t aq, as, asum;
  int64_t parts;
  int64_t words;
};

inline SharedMlpLayout make_shared_mlp_layout(int64_t max_rows, int64_t D, int64_t H) {
  SharedMlpLayout L{};
  const int64_t R = std::max<int64_t>(1, max_rows);
  const int64_t nb_D = std::max<int64_t>(1, D / 128);
  const int64_t nb_H = std::max<int64_t>(1, H / 128);
  const int64_t g_max = (R <= 8) ? 1 : (R <= 16 ? 2 : 4);
  const int64_t gu_parts = nb_H * kSharedMaxSplitGu * 2048 * g_max;
  const int64_t dn_parts = nb_D * kSharedMaxSplitDn * 1024 * g_max;

  int64_t o = 0;
  L.kcnt_gu = o;  o += al4(nb_H + 16);
  L.kcnt_dn = o;  o += al4(nb_D + 16);
  L.xq = o;       o += al4((R * D + 3) / 4);
  L.xs = o;       o += al4(R * nb_D);
  L.xsum = o;     o += al4(R * nb_D);
  L.aq = o;       o += al4((R * H + 3) / 4);
  L.as = o;       o += al4(R * nb_H);
  L.asum = o;     o += al4(R * nb_H);
  L.parts = o;    o += al4(std::max(gu_parts, dn_parts));
  L.words = o;
  return L;
}

struct SharedMlpParams {
  const void* x;
  const void* gu_streams;
  const float* gu_srow;
  const uint32_t* gu_sign_in;
  const uint32_t* gu_out_signs;
  const void* dn_streams;
  const float* dn_srow;
  const uint32_t* dn_sign_in;
  const uint32_t* dn_out_signs;
  void* out;
  int* kcnt_gu;
  int* kcnt_dn;
  int8_t* xq;
  float* xs;
  int* xsum;
  int8_t* aq;
  float* as;
  int* asum;
  float* parts;
  int M, D, H;
  int gu_code, dn_code;
  int gu_rot_in, gu_rot_out, dn_rot_in, dn_rot_out;
  int S_gu, S_dn;
  float gu_unit, dn_unit, limit;
  float rscale_gu_in, rscale_gu_out, rscale_dn_in, rscale_dn_out;
  int x_bf16, x_vec, out_bf16, out_vec;
};

template <int TR, int NST>
struct SharedCoopSmem {
  static constexpr uint32_t HDR_BYTES = 128u;
  static constexpr uint32_t AST = uint32_t(TR * 64);
  static constexpr uint32_t ZS_BYTES = 8u * kZsGu * 4u;  // 8,320 B

  static constexpr int smem_bytes(int max_w, bool has_plain8_gu) {
    const uint32_t w_packed = uint32_t(max_w) * 256u;
    const uint32_t r_packed = uint32_t(NST) * (AST + w_packed);
    const uint32_t r_p8 = has_plain8_gu ? (2u * (AST + 256u * 64u)) : 0u;
    uint32_t u = r_packed > r_p8 ? r_packed : r_p8;
    if (ZS_BYTES > u) u = ZS_BYTES;
    return int(HDR_BYTES + u);
  }
};

// Shared-MLP Phase 1 inner K-loop (256 output rows = 128 gate + 128 up, packed code 0..14).
template <int CODE, int TR, int NST, int G_TOK>
__device__ __forceinline__ void shared_gu_packed_kloop(const SharedMlpParams& p, uint32_t sm, const PackedSetup& pst,
                                                       const char* a_src, uint32_t a_dst, const char* w_src0,
                                                       const char* w_src1, const char* w_src2, int64_t w_adv,
                                                       int nrows_m, int nb_D, int b_lo, int b_cnt,
                                                       float (&facc)[2][G_TOK][4]) {
  using CT = T3CodeTraits<CODE>;
  constexpr uint32_t AST = uint32_t(TR * 64);
  constexpr int OVEC = TR * 4;
  constexpr int WVEC = CT::WVEC_256;
  constexpr uint32_t STG = AST + CT::WBYTES_256;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t J_STRIDE = CT::j_stride_gu;
  constexpr uint32_t KT_STRIDE = CT::kt_stride_256;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const uint32_t w_dst0 = sm + AST + uint32_t(tid * 16);

  uint32_t ld_off = 0;
  auto load = [&]() {
    if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    if constexpr (WVEC >= 256) {
      cp16_full(w_dst0 + ld_off, w_src0);
      w_src0 += w_adv;
    } else if (tid < WVEC) {
      cp16_full(w_dst0 + ld_off, w_src0);
      w_src0 += w_adv;
    }
    if constexpr (WVEC > 256) {
      if constexpr (WVEC >= 512) {
        cp16_full(w_dst0 + 4096u + ld_off, w_src1);
        w_src1 += w_adv;
      } else if (tid + 256 < WVEC) {
        cp16_full(w_dst0 + 4096u + ld_off, w_src1);
        w_src1 += w_adv;
      }
    }
    if constexpr (WVEC > 512) {
      if constexpr (WVEC >= 768) {
        cp16_full(w_dst0 + 8192u + ld_off, w_src2);
        w_src2 += w_adv;
      } else if (tid + 512 < WVEC) {
        cp16_full(w_dst0 + 8192u + ld_off, w_src2);
        w_src2 += w_adv;
      }
    }
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  int iacc[2][G_TOK][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G_TOK; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        iacc[j][g][i] = 0;
        facc[j][g][i] = 0.0f;
      }

  auto compute_stage = [&](uint32_t rd) {
    const uint32_t srd = sm + rd;
    const uint32_t p00 = pst.q00 + rd, p01 = pst.q01 + rd, p10 = pst.q10 + rd, p11 = pst.q11 + rd;
    const uint32_t pfa = pst.fa0 + rd;
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      decode_tile_t3<CODE, 0u>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0][0], a, b1[0], b1[1]);
      decode_tile_t3<CODE, J_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, J_STRIDE + KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[1][0], a, b1[0], b1[1]);
      decode_tile_t3<CODE, 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0][0], a, b1[2], b1[3]);
      decode_tile_t3<CODE, J_STRIDE + 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, J_STRIDE + 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[1][0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a0[4], a1[4];
        decode_tile_t3<CODE, uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a0[0], a0[1]);
        decode_tile_t3<CODE, uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a0[2], a0[3]);
        decode_tile_t3<CODE, J_STRIDE + uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a1[0], a1[1]);
        decode_tile_t3<CODE, J_STRIDE + uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a1[2], a1[3]);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          mma_u8s8(iacc[0][g], a0, b[0], b[1]);
          mma_u8s8(iacc[1][g], a1, b[0], b[1]);
          mma_u8s8(iacc[0][g + 1], a0, b[2], b[3]);
          mma_u8s8(iacc[1][g + 1], a1, b[2], b[3]);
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
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    const int blk_k = b_lo + b;
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      const int rA = 8 * g + 2 * c2_lane;
      const int rB = rA + 1;
      const int idxA = rA < nrows_m ? rA : 0;
      const int idxB = rB < nrows_m ? rB : 0;
      const float sA = __ldg(p.xs + int64_t(idxA) * nb_D + blk_k);
      const float sB = __ldg(p.xs + int64_t(idxB) * nb_D + blk_k);
      const int sumA = __ldg(p.xsum + int64_t(idxA) * nb_D + blk_k);
      const int sumB = __ldg(p.xsum + int64_t(idxB) * nb_D + blk_k);
      flush_block128_vec<CT::c2>(iacc[0][g], facc[0][g], sA, sB, sumA, sumB);
      flush_block128_vec<CT::c2>(iacc[1][g], facc[1][g], sA, sB, sumA, sumB);
    }
  }
}

// Shared-MLP Phase 1 plain8 row-major [2*H, D] K-loop (NST_P8 = 2 -> <= 36.9 KiB SMEM).
template <int TR, int G_TOK>
__device__ __forceinline__ void shared_gu_plain8_kloop(const SharedMlpParams& p, uint32_t sm, const char* a_src,
                                                       uint32_t a_dst, int hblk, int nrows_m, int nb_D, int b_lo,
                                                       int b_cnt, float (&facc)[2][G_TOK][4]) {
  constexpr int NST_P8 = 2;
  constexpr uint32_t AST = uint32_t(TR * 64);
  constexpr int OVEC = TR * 4;
  constexpr uint32_t WBYTES_P8 = 256u * 64u;  // 16,384 B (128 gate rows + 128 up rows)
  constexpr uint32_t STG = AST + WBYTES_P8;
  constexpr uint32_t RING = uint32_t(NST_P8) * STG;
  constexpr uint32_t J_OFF = 8192u;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int k0 = b_lo * 128;

  const int r_sub = tid >> 2, c = tid & 3;
  const char* wb = reinterpret_cast<const char*>(p.gu_streams);
  const char* w_g0 = wb + int64_t(128 * hblk + r_sub) * p.D + k0 + c * 16;
  const char* w_g1 = wb + int64_t(128 * hblk + r_sub + 64) * p.D + k0 + c * 16;
  const char* w_u0 = wb + int64_t(p.H + 128 * hblk + r_sub) * p.D + k0 + c * 16;
  const char* w_u1 = wb + int64_t(p.H + 128 * hblk + r_sub + 64) * p.D + k0 + c * 16;
  const uint32_t wd0 = sm + AST + uint32_t(r_sub * 64 + ((c ^ ((r_sub >> 1) & 3)) * 16));
  const uint32_t wd1 = sm + AST + uint32_t((r_sub + 64) * 64 + ((c ^ (((r_sub + 64) >> 1) & 3)) * 16));

  uint32_t ld_off = 0;
  auto load = [&]() {
    if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_full(wd0 + ld_off, w_g0);
    cp16_full(wd1 + ld_off, w_g1);
    cp16_full(wd0 + J_OFF + ld_off, w_u0);
    cp16_full(wd1 + J_OFF + ld_off, w_u1);
    w_g0 += 64;
    w_g1 += 64;
    w_u0 += 64;
    w_u1 += 64;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa0 = sm + AST + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa1 = sm + AST + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  int iacc[2][G_TOK][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G_TOK; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        iacc[j][g][i] = 0;
        facc[j][g][i] = 0.0f;
      }

  auto compute_stage = [&](uint32_t rd) {
    const uint32_t srd = sm + rd;
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      ldm4(wa0 + rd, a);
      mma_u8s8(iacc[0][0], a, b1[0], b1[1]);
      ldm4(wa0 + J_OFF + rd, a);
      mma_u8s8(iacc[1][0], a, b1[0], b1[1]);
      ldm4(wa1 + rd, a);
      mma_u8s8(iacc[0][0], a, b1[2], b1[3]);
      ldm4(wa1 + J_OFF + rd, a);
      mma_u8s8(iacc[1][0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        const uint32_t wa = (HF == 0 ? wa0 : wa1) + rd;
        uint32_t a0[4], a1[4];
        ldm4(wa, a0);
        ldm4(wa + J_OFF, a1);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          mma_u8s8(iacc[0][g], a0, b[0], b[1]);
          mma_u8s8(iacc[1][g], a1, b[0], b[1]);
          mma_u8s8(iacc[0][g + 1], a0, b[2], b[3]);
          mma_u8s8(iacc[1][g + 1], a1, b[2], b[3]);
        }
      };
      run_hf.template operator()<0>();
      run_hf.template operator()<1>();
    }
  };

  if (0 < nchunk) load();
  cp_commit();
  uint32_t rd = 0;
  for (int b = 0; b < b_cnt; ++b) {
    cp_wait<0>();
    __syncthreads();
    if (2 * b + 1 < nchunk) load();
    cp_commit();
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<0>();
    __syncthreads();
    if (2 * b + 2 < nchunk) load();
    cp_commit();
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    const int blk_k = b_lo + b;
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      const int rA = 8 * g + 2 * c2_lane;
      const int rB = rA + 1;
      const int idxA = rA < nrows_m ? rA : 0;
      const int idxB = rB < nrows_m ? rB : 0;
      const float sA = __ldg(p.xs + int64_t(idxA) * nb_D + blk_k);
      const float sB = __ldg(p.xs + int64_t(idxB) * nb_D + blk_k);
      const int sumA = __ldg(p.xsum + int64_t(idxA) * nb_D + blk_k);
      const int sumB = __ldg(p.xsum + int64_t(idxB) * nb_D + blk_k);
      flush_block128_vec<256>(iacc[0][g], facc[0][g], sA, sB, sumA, sumB);
      flush_block128_vec<256>(iacc[1][g], facc[1][g], sA, sB, sumA, sumB);
    }
  }
}

// Shared-MLP Phase 2 inner K-loop (128 output rows of down_proj, packed code 0..14).
template <int CODE, int TR, int NST, int G_TOK>
__device__ __forceinline__ void shared_dn_packed_kloop(const SharedMlpParams& p, uint32_t sm, const PackedSetup& pst,
                                                       const char* a_src, uint32_t a_dst, const char* w_src0,
                                                       const char* w_src1, int64_t w_adv, int nrows_m, int nb_H,
                                                       int b_lo, int b_cnt, float (&facc)[G_TOK][4]) {
  using CT = T3CodeTraits<CODE>;
  constexpr uint32_t AST = uint32_t(TR * 64);
  constexpr int OVEC = TR * 4;
  constexpr int WVEC = CT::WVEC_128;
  constexpr uint32_t STG = AST + CT::WBYTES_128;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t KT_STRIDE = CT::kt_stride_128;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const uint32_t w_dst0 = sm + AST + uint32_t(tid * 16);

  uint32_t ld_off = 0;
  auto load = [&]() {
    if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    if constexpr (WVEC >= 256) {
      cp16_full(w_dst0 + ld_off, w_src0);
      w_src0 += w_adv;
    } else if (tid < WVEC) {
      cp16_full(w_dst0 + ld_off, w_src0);
      w_src0 += w_adv;
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) {
        cp16_full(w_dst0 + 4096u + ld_off, w_src1);
        w_src1 += w_adv;
      }
    }
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  int iacc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&](uint32_t rd) {
    const uint32_t srd = sm + rd;
    const uint32_t p00 = pst.q00 + rd, p01 = pst.q01 + rd, p10 = pst.q10 + rd, p11 = pst.q11 + rd;
    const uint32_t pfa = pst.fa0 + rd;
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      decode_tile_t3<CODE, 0u>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[0], b1[1]);
      decode_tile_t3<CODE, 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a[4];
        decode_tile_t3<CODE, uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
        decode_tile_t3<CODE, uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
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
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    const int blk_k = b_lo + b;
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      const int rA = 8 * g + 2 * c2_lane;
      const int rB = rA + 1;
      const int idxA = rA < nrows_m ? rA : 0;
      const int idxB = rB < nrows_m ? rB : 0;
      const float sA = __ldg(p.as + int64_t(idxA) * nb_H + blk_k);
      const float sB = __ldg(p.as + int64_t(idxB) * nb_H + blk_k);
      const int sumA = __ldg(p.asum + int64_t(idxA) * nb_H + blk_k);
      const int sumB = __ldg(p.asum + int64_t(idxB) * nb_H + blk_k);
      flush_block128_vec<CT::c2>(iacc[g], facc[g], sA, sB, sumA, sumB);
    }
  }
}

// Shared-MLP Phase 2 plain8 row-major [D, H] K-loop (128 output rows, NST = 3).
template <int TR, int NST, int G_TOK>
__device__ __forceinline__ void shared_dn_plain8_kloop(const SharedMlpParams& p, uint32_t sm, const char* a_src,
                                                       uint32_t a_dst, int dblk, int nrows_m, int nb_H, int b_lo,
                                                       int b_cnt, float (&facc)[G_TOK][4]) {
  constexpr uint32_t AST = uint32_t(TR * 64);
  constexpr int OVEC = TR * 4;
  constexpr uint32_t WBYTES_P8 = 128u * 64u;
  constexpr uint32_t STG = AST + WBYTES_P8;
  constexpr uint32_t RING = uint32_t(NST) * STG;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int r0 = 128 * dblk;
  const int k0 = b_lo * 128;

  const int wr0 = tid >> 2, wc = tid & 3, wr1 = wr0 + 64;
  const char* wb = reinterpret_cast<const char*>(p.dn_streams);
  const char* w_src0 = wb + int64_t(r0 + wr0) * p.H + k0 + wc * 16;
  const char* w_src1 = wb + int64_t(r0 + wr1) * p.H + k0 + wc * 16;
  const uint32_t w_dst0 = sm + AST + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm + AST + uint32_t(wr1 * 64 + ((wc ^ ((wr1 >> 1) & 3)) * 16));

  uint32_t ld_off = 0;
  auto load = [&]() {
    if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_full(w_dst0 + ld_off, w_src0);
    cp16_full(w_dst1 + ld_off, w_src1);
    w_src0 += 64;
    w_src1 += 64;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm + AST + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm + AST + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  int iacc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&](uint32_t rd) {
    const uint32_t srd = sm + rd;
    uint32_t a0[4], a1[4];
    ldm4(wa_off0 + rd, a0);
    ldm4(wa_off1 + rd, a1);
    if constexpr (G_TOK == 1) {
      uint32_t b1[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      mma_u8s8(iacc[0], a0, b1[0], b1[1]);
      mma_u8s8(iacc[0], a1, b1[2], b1[3]);
    } else {
      const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
      const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        mma_u8s8(iacc[g], a0, b[0], b[1]);
        mma_u8s8(iacc[g + 1], a0, b[2], b[3]);
      }
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec1, b);
        mma_u8s8(iacc[g], a1, b[0], b[1]);
        mma_u8s8(iacc[g + 1], a1, b[2], b[3]);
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
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    const int blk_k = b_lo + b;
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      const int rA = 8 * g + 2 * c2_lane;
      const int rB = rA + 1;
      const int idxA = rA < nrows_m ? rA : 0;
      const int idxB = rB < nrows_m ? rB : 0;
      const float sA = __ldg(p.as + int64_t(idxA) * nb_H + blk_k);
      const float sB = __ldg(p.as + int64_t(idxB) * nb_H + blk_k);
      const int sumA = __ldg(p.asum + int64_t(idxA) * nb_H + blk_k);
      const int sumB = __ldg(p.asum + int64_t(idxB) * nb_H + blk_k);
      flush_block128_vec<256>(iacc[g], facc[g], sA, sB, sumA, sumB);
    }
  }
}

// Dedicated plain8-only (code_id=15) cooperative Shared-Expert SwiGLU MLP kernel (M <= 32, D%128==0, H%128==0).
// Eliminates all 15 packed-code switch branches (-> low REG, STACK=0), pipelines NST=4 with cp_wait<2>()
// and L2::evict_first streaming weight loads, uses warp-coalesced Split-K partials, and caps grid <= sms
// (1 CTA/SM -> zero straggler tail wave before grid.sync()).
template <int TR, int NST>
struct SharedCoopPlain8Smem {
  static constexpr uint32_t HDR_BYTES = 128u;
  static constexpr uint32_t AST = uint32_t(TR * 64);
  static constexpr uint32_t META_STG = (uint32_t(TR * 4) + 127u) & ~127u;  // 128 B/stage (xsum/asum even, xs/as odd)
  static constexpr uint32_t W_OFF = AST + META_STG;
  static constexpr uint32_t WBYTES_GU = 256u * 64u;  // 16,384 B (128 gate + 128 up)
  static constexpr uint32_t WBYTES_DN = 128u * 64u;  // 8,192 B (128 down)
  static constexpr uint32_t STG_GU = W_OFF + WBYTES_GU;
  static constexpr uint32_t STG_DN = W_OFF + WBYTES_DN;
  static constexpr uint32_t RING_GU = uint32_t(NST) * STG_GU;
  static constexpr uint32_t RING_DN = uint32_t(NST) * STG_DN;
  static constexpr uint32_t ZS_BYTES = 8u * kZsGu * 4u;  // 8,320 B
  static constexpr uint32_t MAX_BODY =
      (RING_GU > RING_DN ? (RING_GU > ZS_BYTES ? RING_GU : ZS_BYTES) : (RING_DN > ZS_BYTES ? RING_DN : ZS_BYTES));
  static constexpr int SMEM = int(HDR_BYTES + MAX_BODY);
};

template <int TR, int NST, int G_TOK>
__device__ __forceinline__ void shared_gu_plain8_pipelined_kloop(const SharedMlpParams& p, unsigned char* sm_body,
                                                                 uint32_t sm, const char* a_src, uint32_t a_dst,
                                                                 int hblk, int nrows_m, int nb_D, int b_lo, int b_cnt,
                                                                 float (&facc)[2][G_TOK][4]) {
  static_assert(NST >= 3, "shared_gu_plain8_pipelined_kloop requires NST >= 3");
  using Sm = SharedCoopPlain8Smem<TR, NST>;
  constexpr uint32_t META_OFF = Sm::AST;
  constexpr uint32_t W_OFF = Sm::W_OFF;
  constexpr int OVEC = TR * 4;
  constexpr uint32_t STG = Sm::STG_GU;
  constexpr uint32_t RING = Sm::RING_GU;
  constexpr uint32_t J_OFF = 8192u;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int k0 = b_lo * 128;
  const int g_req = (nrows_m + 7) >> 3;

  const int m_meta = (tid < nrows_m) ? tid : 0;
  const float* xs_src = p.xs + int64_t(m_meta) * nb_D + b_lo;
  const int* xsum_src = p.xsum + int64_t(m_meta) * nb_D + b_lo;

  const int r_sub = tid >> 2, c = tid & 3;
  const char* wb = reinterpret_cast<const char*>(p.gu_streams);
  const int64_t r64_stride = int64_t(64) * p.D;
  const char* w_g0 = wb + int64_t(128 * hblk + r_sub) * p.D + k0 + c * 16;
  const char* w_u0 = wb + int64_t(p.H + 128 * hblk + r_sub) * p.D + k0 + c * 16;
  const uint32_t wd0 = sm + W_OFF + uint32_t(r_sub * 64 + ((c ^ ((r_sub >> 1) & 3)) * 16));
  const uint32_t wd1 = sm + W_OFF + uint32_t((r_sub + 64) * 64 + ((c ^ (((r_sub + 64) >> 1) & 3)) * 16));
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_evict_first(wd0 + ld_off, w_g0, w_pol);
    cp16_evict_first(wd1 + ld_off, w_g0 + r64_stride, w_pol);
    cp16_evict_first(wd0 + J_OFF + ld_off, w_u0, w_pol);
    cp16_evict_first(wd1 + J_OFF + ld_off, w_u0 + r64_stride, w_pol);
    w_g0 += 64;
    w_u0 += 64;
    if (tid < TR) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm + META_OFF + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
      else cp4_ca(mdst, xs_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  int iacc[2][G_TOK][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G_TOK; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        iacc[j][g][i] = 0;
        facc[j][g][i] = 0.0f;
      }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    const int* s_xsum = reinterpret_cast<const int*>(sm_body + META_OFF + rd);
    if constexpr (G_TOK == 1) {
      uint32_t b1[4], a[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      if constexpr (IS_FIRST) {
        const int r0A = 2 * c2_lane;
        const uint32_t mbA = kBiasBits - (uint32_t(s_xsum[r0A]) << 7);
        const uint32_t mbB = kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7);
        ldm4(wa0 + rd, a);
        mma_u8s8_init(iacc[0][0], a, b1[0], b1[1], mbA, mbB);
        ldm4(wa0 + J_OFF + rd, a);
        mma_u8s8_init(iacc[1][0], a, b1[0], b1[1], mbA, mbB);
      } else {
        ldm4(wa0 + rd, a);
        mma_u8s8(iacc[0][0], a, b1[0], b1[1]);
        ldm4(wa0 + J_OFF + rd, a);
        mma_u8s8(iacc[1][0], a, b1[0], b1[1]);
      }
      ldm4(wa1 + rd, a);
      mma_u8s8(iacc[0][0], a, b1[2], b1[3]);
      ldm4(wa1 + J_OFF + rd, a);
      mma_u8s8(iacc[1][0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        const uint32_t wa = (HF == 0 ? wa0 : wa1) + rd;
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
        uint32_t a[4];
        ldm4(wa, a);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
          if (g >= g_req) break;
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          if constexpr (IS_FIRST && HF == 0) {
            const int r0A = 8 * g + 2 * c2_lane;
            const int r1A = r0A + 8;
            mma_u8s8_init(iacc[0][g], a, b[0], b[1], kBiasBits - (uint32_t(s_xsum[r0A]) << 7),
                          kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7));
            if (g + 1 < g_req) {
              mma_u8s8_init(iacc[0][g + 1], a, b[2], b[3], kBiasBits - (uint32_t(s_xsum[r1A]) << 7),
                            kBiasBits - (uint32_t(s_xsum[r1A + 1]) << 7));
            }
          } else {
            mma_u8s8(iacc[0][g], a, b[0], b[1]);
            if (g + 1 < g_req) mma_u8s8(iacc[0][g + 1], a, b[2], b[3]);
          }
        }
        ldm4(wa + J_OFF, a);
#pragma unroll
        for (int g = 0; g + 1 < G_TOK; g += 2) {
          if (g >= g_req) break;
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          if constexpr (IS_FIRST && HF == 0) {
            const int r0A = 8 * g + 2 * c2_lane;
            const int r1A = r0A + 8;
            mma_u8s8_init(iacc[1][g], a, b[0], b[1], kBiasBits - (uint32_t(s_xsum[r0A]) << 7),
                          kBiasBits - (uint32_t(s_xsum[r0A + 1]) << 7));
            if (g + 1 < g_req) {
              mma_u8s8_init(iacc[1][g + 1], a, b[2], b[3], kBiasBits - (uint32_t(s_xsum[r1A]) << 7),
                            kBiasBits - (uint32_t(s_xsum[r1A + 1]) << 7));
            }
          } else {
            mma_u8s8(iacc[1][g], a, b[0], b[1]);
            if (g + 1 < g_req) mma_u8s8(iacc[1][g + 1], a, b[2], b[3]);
          }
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
    compute_stage.template operator()<true>(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();
    compute_stage.template operator()<false>(rd);

    const float* s_xs = reinterpret_cast<const float*>(sm_body + META_OFF + rd);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_xs + rA);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        facc[j][g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[j][g][0])), kBiasF), sc.x, facc[j][g][0]);
        facc[j][g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[j][g][1])), kBiasF), sc.y, facc[j][g][1]);
        facc[j][g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[j][g][2])), kBiasF), sc.x, facc[j][g][2]);
        facc[j][g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[j][g][3])), kBiasF), sc.y, facc[j][g][3]);
      }
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }
}

template <int TR, int NST, int G_TOK>
__device__ __forceinline__ void shared_dn_plain8_pipelined_kloop(const SharedMlpParams& p, unsigned char* sm_body,
                                                                 uint32_t sm, const char* a_src, uint32_t a_dst,
                                                                 int dblk, int nrows_m, int nb_H, int b_lo, int b_cnt,
                                                                 float (&facc)[G_TOK][4]) {
  static_assert(NST >= 3, "shared_dn_plain8_pipelined_kloop requires NST >= 3");
  using Sm = SharedCoopPlain8Smem<TR, NST>;
  constexpr uint32_t META_OFF = Sm::AST;
  constexpr uint32_t W_OFF = Sm::W_OFF;
  constexpr int OVEC = TR * 4;
  constexpr uint32_t STG = Sm::STG_DN;
  constexpr uint32_t RING = Sm::RING_DN;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int r0 = 128 * dblk;
  const int k0 = b_lo * 128;
  const int g_req = (nrows_m + 7) >> 3;

  const int m_meta = (tid < nrows_m) ? tid : 0;
  const float* as_src = p.as + int64_t(m_meta) * nb_H + b_lo;
  const int* asum_src = p.asum + int64_t(m_meta) * nb_H + b_lo;

  const int wr0 = tid >> 2, wc = tid & 3;
  const char* wb = reinterpret_cast<const char*>(p.dn_streams);
  const int64_t r64_stride = int64_t(64) * p.H;
  const char* w_src0 = wb + int64_t(r0 + wr0) * p.H + k0 + wc * 16;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm + W_OFF + uint32_t((wr0 + 64) * 64 + ((wc ^ (((wr0 + 64) >> 1) & 3)) * 16));
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    cp16_evict_first(w_dst1 + ld_off, w_src0 + r64_stride, w_pol);
    w_src0 += 64;
    if (tid < TR) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm + META_OFF + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, asum_src + b_cur);
      else cp4_ca(mdst, as_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  int iacc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    const int* s_asum = reinterpret_cast<const int*>(sm_body + META_OFF + rd);
    if constexpr (G_TOK == 1) {
      uint32_t a0[4], a1[4], b1[4];
      ldm4(wa_off0 + rd, a0);
      ldm4(wa_off1 + rd, a1);
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      if constexpr (IS_FIRST) {
        const int r0A = 2 * c2_lane;
        mma_u8s8_init(iacc[0], a0, b1[0], b1[1], kBiasBits - (uint32_t(s_asum[r0A]) << 7),
                      kBiasBits - (uint32_t(s_asum[r0A + 1]) << 7));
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
      for (int g = 0; g + 1 < G_TOK; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        if constexpr (IS_FIRST) {
          const int r0A = 8 * g + 2 * c2_lane;
          const int r1A = r0A + 8;
          mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - (uint32_t(s_asum[r0A]) << 7),
                        kBiasBits - (uint32_t(s_asum[r0A + 1]) << 7));
          if (g + 1 < g_req) {
            mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - (uint32_t(s_asum[r1A]) << 7),
                          kBiasBits - (uint32_t(s_asum[r1A + 1]) << 7));
          }
        } else {
          mma_u8s8(iacc[g], a, b[0], b[1]);
          if (g + 1 < g_req) mma_u8s8(iacc[g + 1], a, b[2], b[3]);
        }
      }
      ldm4(wa_off1 + rd, a);
#pragma unroll
      for (int g = 0; g + 1 < G_TOK; g += 2) {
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

    const float* s_as = reinterpret_cast<const float*>(sm_body + META_OFF + rd);
#pragma unroll
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_as + rA);
      facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
      facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
      facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
      facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }
}

template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) shared_mlp_coop_plain8_kernel(const SharedMlpParams p) {
  using Sm = SharedCoopPlain8Smem<TR, NST>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int bid = int(blockIdx.x), Gx = int(gridDim.x);
  const int nb_D = p.D >> 7, nb_H = p.H >> 7;
  const int nrows_m = p.M;
  const int g_req = (nrows_m + 7) >> 3;

  // ---- Phase 0: Warp-distributed input rotation + block-128 A8 into L2-resident ws + kcnt reset
  {
    const int global_warp = bid * 8 + warp;
    const int total_warps = Gx * 8;
    const int total_blks = nrows_m * nb_D;
    for (int idx = global_warp; idx < total_blks; idx += total_warps) {
      const int m = idx / nb_D;
      const int blk = idx - m * nb_D;
      const int col = 128 * blk + 4 * lane;
      const void* x_row = p.x_bf16
                              ? static_cast<const void*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + int64_t(m) * p.D)
                              : static_cast<const void*>(reinterpret_cast<const float*>(p.x) + int64_t(m) * p.D);
      float v[4];
      load_in4_signed(x_row, col, p.gu_sign_in, p.gu_rot_in, p.x_bf16 != 0, p.x_vec != 0, v);
      if (p.gu_rot_in > 1) {
        fwht4x32(v, lane, p.gu_rot_in);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= p.rscale_gu_in;
      }
      warp_quant_block128(v, lane, p.xq + int64_t(m) * p.D + 128 * blk, p.xs + int64_t(m) * nb_D + blk,
                          p.xsum + int64_t(m) * nb_D + blk);
    }
    if (bid == 0) {
      for (int i = tid; i < nb_H; i += kThreads) p.kcnt_gu[i] = 0;
      for (int i = tid; i < nb_D; i += kThreads) p.kcnt_dn[i] = 0;
    }
  }
  __threadfence();
  grid.sync();

  // ---- Phase 1: Plain8 gate_up + coalesced Split-K merge + SwiGLU + dn_rot_in + A8 -> aq
  {
    constexpr int OVEC = TR * 4;
    const int U_gu = nb_H * p.S_gu;
    const int rq = lane >> 2, c2_lane = lane & 3;
    for (int u = bid; u < U_gu; u += Gx) {
      const int hblk = u / p.S_gu;
      const int s = u - hblk * p.S_gu;
      const int b_lo = (s * nb_D) / p.S_gu;
      const int b_hi = ((s + 1) * nb_D) / p.S_gu;
      const int b_cnt = b_hi - b_lo;
      if (b_cnt <= 0) continue;
      const int kt0 = b_lo * 8;

      const char* a_src = reinterpret_cast<const char*>(p.xq);
      uint32_t a_dst = sm;
      if (tid < OVEC) {
        const int r = tid >> 2, c = tid & 3;
        const int rs = r < nrows_m ? r : 0;
        a_src = reinterpret_cast<const char*>(p.xq) + int64_t(rs) * p.D + int64_t(kt0) * 16 + c * 16;
        a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
      }

      float facc[2][G_TOK][4];
      shared_gu_plain8_pipelined_kloop<TR, NST, G_TOK>(p, smraw + Sm::HDR_BYTES, sm, a_src, a_dst, hblk, nrows_m, nb_D,
                                                       b_lo, b_cnt, facc);
      cp_wait<0>();
      __syncthreads();

      bool do_epi = true;
      if (p.S_gu > 1) {
        // Coalesced float4 layout [(2*g + j) * kThreads + tid] -> 100% warp-coalesced L2 traffic.
        const int64_t split_stride = int64_t(2048) * G_TOK;
        float4* mine = reinterpret_cast<float4*>(p.parts + (int64_t(hblk) * p.S_gu + s) * split_stride);
#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          if (G_TOK > 1 && g >= g_req) break;
          mine[(2 * g + 0) * kThreads + tid] = make_float4(facc[0][g][0], facc[0][g][1], facc[0][g][2], facc[0][g][3]);
          mine[(2 * g + 1) * kThreads + tid] = make_float4(facc[1][g][0], facc[1][g][1], facc[1][g][2], facc[1][g][3]);
        }
        __threadfence();
        __syncthreads();
        int* s_flag = reinterpret_cast<int*>(smraw);
        if (tid == 0) {
          const bool last = (atomic_add_acq_rel_gpu(p.kcnt_gu + hblk, 1) == p.S_gu - 1);
          if (last) atomicExch(p.kcnt_gu + hblk, 0);
          s_flag[0] = last ? 1 : 0;
        }
        __syncthreads();
        do_epi = (s_flag[0] != 0);
        if (do_epi) {
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int g = 0; g < G_TOK; ++g) facc[j][g][0] = facc[j][g][1] = facc[j][g][2] = facc[j][g][3] = 0.0f;
          for (int o = 0; o < p.S_gu; ++o) {
            const float4* oth = reinterpret_cast<const float4*>(p.parts + (int64_t(hblk) * p.S_gu + o) * split_stride);
#pragma unroll
            for (int g = 0; g < G_TOK; ++g) {
              if (G_TOK > 1 && g >= g_req) break;
              const float4 x0 = ldg_cg_f4(oth + (2 * g + 0) * kThreads + tid);
              const float4 x1 = ldg_cg_f4(oth + (2 * g + 1) * kThreads + tid);
              facc[0][g][0] += x0.x; facc[0][g][1] += x0.y; facc[0][g][2] += x0.z; facc[0][g][3] += x0.w;
              facc[1][g][0] += x1.x; facc[1][g][1] += x1.y; facc[1][g][2] += x1.z; facc[1][g][3] += x1.w;
            }
          }
        }
      }

      if (do_epi) {
        float* zs = reinterpret_cast<float*>(smraw + Sm::HDR_BYTES);
        float usr[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int g0 = (j ? p.H : 0) + 128 * hblk + 16 * warp + rq;
          usr[j][0] = p.gu_unit * __ldg(p.gu_srow + g0);
          usr[j][1] = p.gu_unit * __ldg(p.gu_srow + g0 + 8);
        }
        const uint32_t ng = (p.gu_rot_out > 1) ? sign_nib(p.gu_out_signs, 128 * hblk + 4 * lane) : 0u;
        const uint32_t nu = (p.gu_rot_out > 1) ? sign_nib(p.gu_out_signs, p.H + 128 * hblk + 4 * lane) : 0u;
        const uint32_t nd = (p.dn_rot_in > 1) ? sign_nib(p.dn_sign_in, 128 * hblk + 4 * lane) : 0u;

#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          if (G_TOK > 1 && g >= g_req) break;
          {
            float* zA = zs + (2 * c2_lane) * kZsGu;
            float* zB = zA + kZsGu;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int zr = 128 * j + 16 * warp + rq;
              zA[zr] = facc[j][g][0] * usr[j][0];
              zB[zr] = facc[j][g][1] * usr[j][0];
              zA[zr + 8] = facc[j][g][2] * usr[j][1];
              zB[zr + 8] = facc[j][g][3] * usr[j][1];
            }
          }
          __syncthreads();
          if (8 * g + warp < nrows_m) {
            const int m = 8 * g + warp;
            const float* zt = zs + warp * kZsGu + 4 * lane;
            const float4 gq = *reinterpret_cast<const float4*>(zt);
            const float4 uq = *reinterpret_cast<const float4*>(zt + 128);
            float gv[4] = {gq.x, gq.y, gq.z, gq.w}, uv[4] = {uq.x, uq.y, uq.z, uq.w};
            if (p.gu_rot_out > 1) {
              fwht4x32(gv, lane, p.gu_rot_out);
              fwht4x32(uv, lane, p.gu_rot_out);
            }
            float av[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              float gg = (p.gu_rot_out > 1) ? flip_sign(gv[i] * p.rscale_gu_out, ng >> i) : gv[i];
              float uu = (p.gu_rot_out > 1) ? flip_sign(uv[i] * p.rscale_gu_out, nu >> i) : uv[i];
              if (p.limit > 0.0f) {
                if (gg > p.limit) gg = p.limit;
                if (uu < -p.limit) uu = -p.limit;
                if (uu > p.limit) uu = p.limit;
              }
              float act = (gg / (1.0f + expf(-gg))) * uu;
              av[i] = (p.dn_rot_in > 1) ? flip_sign(act, nd >> i) : act;
            }
            if (p.dn_rot_in > 1) {
              fwht4x32(av, lane, p.dn_rot_in);
#pragma unroll
              for (int i = 0; i < 4; ++i) av[i] *= p.rscale_dn_in;
            }
            warp_quant_block128(av, lane, p.aq + int64_t(m) * p.H + 128 * hblk, p.as + int64_t(m) * nb_H + hblk,
                                p.asum + int64_t(m) * nb_H + hblk);
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }
  }

  __threadfence();
  grid.sync();

  // ---- Phase 2: Plain8 down GEMM + coalesced Split-K merge + dn_rot_out -> out
  {
    constexpr int OVEC = TR * 4;
    const int U_dn = nb_D * p.S_dn;
    const int rq = lane >> 2, c2_lane = lane & 3;
    for (int u = bid; u < U_dn; u += Gx) {
      const int dblk = u / p.S_dn;
      const int s = u - dblk * p.S_dn;
      const int b_lo = (s * nb_H) / p.S_dn;
      const int b_hi = ((s + 1) * nb_H) / p.S_dn;
      const int b_cnt = b_hi - b_lo;
      if (b_cnt <= 0) continue;
      const int kt0 = b_lo * 8;

      const char* a_src = reinterpret_cast<const char*>(p.aq);
      uint32_t a_dst = sm;
      if (tid < OVEC) {
        const int r = tid >> 2, c = tid & 3;
        const int rs = r < nrows_m ? r : 0;
        a_src = reinterpret_cast<const char*>(p.aq) + int64_t(rs) * p.H + int64_t(kt0) * 16 + c * 16;
        a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
      }

      float facc[G_TOK][4];
      shared_dn_plain8_pipelined_kloop<TR, NST, G_TOK>(p, smraw + Sm::HDR_BYTES, sm, a_src, a_dst, dblk, nrows_m, nb_H,
                                                       b_lo, b_cnt, facc);
      cp_wait<0>();
      __syncthreads();

      bool do_epi = true;
      if (p.S_dn > 1) {
        const int64_t split_stride = int64_t(1024) * G_TOK;
        float4* mine = reinterpret_cast<float4*>(p.parts + (int64_t(dblk) * p.S_dn + s) * split_stride);
#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          if (G_TOK > 1 && g >= g_req) break;
          mine[g * kThreads + tid] = make_float4(facc[g][0], facc[g][1], facc[g][2], facc[g][3]);
        }
        __threadfence();
        __syncthreads();
        int* s_flag = reinterpret_cast<int*>(smraw);
        if (tid == 0) {
          const bool last = (atomic_add_acq_rel_gpu(p.kcnt_dn + dblk, 1) == p.S_dn - 1);
          if (last) atomicExch(p.kcnt_dn + dblk, 0);
          s_flag[0] = last ? 1 : 0;
        }
        __syncthreads();
        do_epi = (s_flag[0] != 0);
        if (do_epi) {
#pragma unroll
          for (int g = 0; g < G_TOK; ++g) facc[g][0] = facc[g][1] = facc[g][2] = facc[g][3] = 0.0f;
          for (int o = 0; o < p.S_dn; ++o) {
            const float4* oth = reinterpret_cast<const float4*>(p.parts + (int64_t(dblk) * p.S_dn + o) * split_stride);
#pragma unroll
            for (int g = 0; g < G_TOK; ++g) {
              if (G_TOK > 1 && g >= g_req) break;
              const float4 x4 = ldg_cg_f4(oth + g * kThreads + tid);
              facc[g][0] += x4.x; facc[g][1] += x4.y; facc[g][2] += x4.z; facc[g][3] += x4.w;
            }
          }
        }
      }

      if (do_epi) {
        const int r0 = 128 * dblk;
        const int zrow = 16 * warp + rq;
        const float usr0 = p.dn_unit * __ldg(p.dn_srow + r0 + zrow);
        const float usr1 = p.dn_unit * __ldg(p.dn_srow + r0 + zrow + 8);
        const uint32_t sb = (p.dn_rot_out > 1) ? sign_nib(p.dn_out_signs, r0 + 4 * lane) : 0u;
        float* zs = reinterpret_cast<float*>(smraw + Sm::HDR_BYTES);
#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          if (G_TOK > 1 && g >= g_req) break;
          {
            float* zA = zs + (2 * c2_lane) * kZsLin;
            float* zB = zA + kZsLin;
            zA[zrow] = facc[g][0] * usr0;
            zB[zrow] = facc[g][1] * usr0;
            zA[zrow + 8] = facc[g][2] * usr1;
            zB[zrow + 8] = facc[g][3] * usr1;
          }
          __syncthreads();
          if (8 * g + warp < nrows_m) {
            const int m = 8 * g + warp;
            const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsLin + 4 * lane);
            float v[4] = {q4.x, q4.y, q4.z, q4.w};
            if (p.dn_rot_out > 1) {
              fwht4x32(v, lane, p.dn_rot_out);
#pragma unroll
              for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * p.rscale_dn_out, sb >> i);
            }
            store_out4(p.out, int64_t(m) * p.D + r0 + 4 * lane, v, p.out_bf16 != 0, p.out_vec != 0);
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// Wave E1: Non-Cooperative OCC=3/4 Fused Plain8 Shared-Expert SwiGLU MLP (M <= 32)
// ============================================================================
// Eliminates the cooperative kernel's OCC=1 (grid<=sms) & 9-CTA 13-way serial merge
// bottleneck at M=9..32 (c=2..4) while preserving ZERO BF16 intermediate round-trip,
// ZERO dn_prep_a8 launch, and ZERO workspace size increase (reuses SharedMlpLayout!).
struct SharedPlain8ExtParams {
  const void* streams;
  const int8_t* xq;
  const float* xs;
  const int* xsum;
  float* parts;
  int M, N, K, S;
};

template <int TR, int NST>
struct SharedPlain8ExtSmem {
  static constexpr uint32_t AST = uint32_t(TR * 64);
  static constexpr uint32_t META_STG = (uint32_t(TR * 4) + 127u) & ~127u;
  static constexpr uint32_t W_OFF = AST + META_STG;
  static constexpr uint32_t WBYTES = 128u * 64u;  // 8,192 B (128 rows/CTA -> OCC=3 at TR=32!)
  static constexpr uint32_t STG = W_OFF + WBYTES;
  static constexpr uint32_t RING = uint32_t(NST) * STG;
  static constexpr int SMEM = int(RING);
};

// 128-row/CTA OCC=3/4 plain8 Split-K GEMM writing coalesced float4 partials [nblk, s, g, tid].
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) shared_plain8_ext_kernel(const SharedPlain8ExtParams p) {
  static_assert(NST >= 3, "shared_plain8_ext_kernel requires NST >= 3");
  using Sm = SharedPlain8ExtSmem<TR, NST>;
  constexpr uint32_t META_OFF = Sm::AST;
  constexpr uint32_t W_OFF = Sm::W_OFF;
  constexpr int OVEC = TR * 4;
  constexpr uint32_t STG = Sm::STG;
  constexpr uint32_t RING = Sm::RING;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw));

  const int nblk = int(blockIdx.x);
  const int s = int(blockIdx.z);
  const int nrows_m = p.M;
  const int nb_K = p.K >> 7;
  const int b_lo = (s * nb_K) / p.S;
  const int b_hi = ((s + 1) * nb_K) / p.S;
  const int b_cnt = b_hi - b_lo;
  if (b_cnt <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = b_cnt * 2;
  const int r0 = 128 * nblk;
  const int k0 = b_lo * 128;
  const int g_req = (nrows_m + 7) >> 3;

  const bool load_a = (tid < nrows_m * 4);
  const bool load_meta = (tid < nrows_m);
  const char* a_src = reinterpret_cast<const char*>(p.xq);
  uint32_t a_dst = sm;
  if (load_a) {
    const int r = tid >> 2, c = tid & 3;
    a_src = reinterpret_cast<const char*>(p.xq) + int64_t(r) * p.K + k0 + c * 16;
    a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  const int m_meta = load_meta ? tid : 0;
  const float* xs_src = p.xs + int64_t(m_meta) * nb_K + b_lo;
  const int* xsum_src = p.xsum + int64_t(m_meta) * nb_K + b_lo;
  if (tid >= nrows_m && tid < TR) {
#pragma unroll
    for (int stg = 0; stg < NST; ++stg) {
      *reinterpret_cast<uint32_t*>(smraw + META_OFF + uint32_t(stg) * STG + uint32_t(tid * 4)) = 0u;
    }
  }

  const int wr0 = tid >> 2, wc = tid & 3;
  const char* wb = reinterpret_cast<const char*>(p.streams);
  const int64_t r64_stride = int64_t(64) * p.K;
  const char* w_src0 = wb + int64_t(r0 + wr0) * p.K + k0 + wc * 16;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(wr0 * 64 + ((wc ^ ((wr0 >> 1) & 3)) * 16));
  const uint32_t w_dst1 = sm + W_OFF + uint32_t((wr0 + 64) * 64 + ((wc ^ (((wr0 + 64) >> 1) & 3)) * 16));
  const uint64_t w_pol = make_evict_first_policy();

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if (load_a) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_evict_first(w_dst0 + ld_off, w_src0, w_pol);
    cp16_evict_first(w_dst1 + ld_off, w_src0 + r64_stride, w_pol);
    w_src0 += 64;
    if (load_meta) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mdst = sm + META_OFF + ld_off + uint32_t(tid * 4);
      if ((stg_idx & 1) == 0) cp4_ca(mdst, xsum_src + b_cur);
      else cp4_ca(mdst, xs_src + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa_off0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa_off1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  int iacc[G_TOK][4];
  float facc[G_TOK][4];
#pragma unroll
  for (int g = 0; g < G_TOK; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    const int* s_xsum = reinterpret_cast<const int*>(smraw + META_OFF + rd);
    if constexpr (G_TOK == 1) {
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
      for (int g = 0; g + 1 < G_TOK; g += 2) {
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
      for (int g = 0; g + 1 < G_TOK; g += 2) {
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
    for (int g = 0; g < G_TOK; ++g) {
      if (G_TOK > 1 && g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_xs + rA);
      facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
      facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
      facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
      facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }

  const int64_t split_stride = int64_t(1024) * G_TOK;
  float4* dst = reinterpret_cast<float4*>(p.parts + (int64_t(nblk) * p.S + s) * split_stride);
#pragma unroll
  for (int g = 0; g < G_TOK; ++g) {
    if (G_TOK > 1 && g >= g_req) break;
    dst[g * kThreads + tid] = make_float4(facc[g][0], facc[g][1], facc[g][2], facc[g][3]);
  }
}

// Parallel Gate+Up Split-K reduce + gu_rot_out FWHT + Clamped SwiGLU + dn_rot_in FWHT + block-128 A8 -> aq/as/asum.
// Grid: (nb_H, g_req), 256 threads/CTA -> 27 parallel CTAs at M=24 (3x parallelism vs coop, L1+L2 cached, 0 atomics).
template <int G_TOK>
__global__ void __launch_bounds__(kThreads, 4) shared_gu_split_swiglu_a8_kernel(const SharedMlpParams p) {
  __shared__ __align__(16) float zs[8 * kZsGu];
  const int hblk = int(blockIdx.x);
  const int g = int(blockIdx.y);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int nb_H = p.H >> 7;
  const int64_t split_stride = int64_t(1024) * G_TOK;

  float fg0 = 0.0f, fg1 = 0.0f, fg2 = 0.0f, fg3 = 0.0f;
  float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f;
  const int64_t base_g = int64_t(hblk) * p.S_gu;
  const int64_t base_u = int64_t(nb_H + hblk) * p.S_gu;
  for (int o = 0; o < p.S_gu; ++o) {
    const float4 xg = __ldg(reinterpret_cast<const float4*>(p.parts + (base_g + o) * split_stride) + g * kThreads + tid);
    const float4 xu = __ldg(reinterpret_cast<const float4*>(p.parts + (base_u + o) * split_stride) + g * kThreads + tid);
    fg0 += xg.x; fg1 += xg.y; fg2 += xg.z; fg3 += xg.w;
    fu0 += xu.x; fu1 += xu.y; fu2 += xu.z; fu3 += xu.w;
  }

  const int g0_g = 128 * hblk + 16 * warp + rq;
  const int g0_u = p.H + g0_g;
  const float usrg0 = p.gu_unit * __ldg(p.gu_srow + g0_g);
  const float usrg1 = p.gu_unit * __ldg(p.gu_srow + g0_g + 8);
  const float usru0 = p.gu_unit * __ldg(p.gu_srow + g0_u);
  const float usru1 = p.gu_unit * __ldg(p.gu_srow + g0_u + 8);

  float* zA = zs + (2 * c2_lane) * kZsGu;
  float* zB = zA + kZsGu;
  const int zr = 16 * warp + rq;
  zA[zr]           = fg0 * usrg0;
  zB[zr]           = fg1 * usrg0;
  zA[zr + 8]       = fg2 * usrg1;
  zB[zr + 8]       = fg3 * usrg1;
  zA[128 + zr]     = fu0 * usru0;
  zB[128 + zr]     = fu1 * usru0;
  zA[128 + zr + 8] = fu2 * usru1;
  zB[128 + zr + 8] = fu3 * usru1;
  __syncthreads();

  if (8 * g + warp < p.M) {
    const int m = 8 * g + warp;
    const uint32_t ng = (p.gu_rot_out > 1) ? sign_nib(p.gu_out_signs, 128 * hblk + 4 * lane) : 0u;
    const uint32_t nu = (p.gu_rot_out > 1) ? sign_nib(p.gu_out_signs, p.H + 128 * hblk + 4 * lane) : 0u;
    const uint32_t nd = (p.dn_rot_in > 1) ? sign_nib(p.dn_sign_in, 128 * hblk + 4 * lane) : 0u;
    const float* zt = zs + warp * kZsGu + 4 * lane;
    const float4 gq = *reinterpret_cast<const float4*>(zt);
    const float4 uq = *reinterpret_cast<const float4*>(zt + 128);
    float gv[4] = {gq.x, gq.y, gq.z, gq.w}, uv[4] = {uq.x, uq.y, uq.z, uq.w};
    if (p.gu_rot_out > 1) {
      fwht4x32(gv, lane, p.gu_rot_out);
      fwht4x32(uv, lane, p.gu_rot_out);
    }
    float av[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float gg = (p.gu_rot_out > 1) ? flip_sign(gv[i] * p.rscale_gu_out, ng >> i) : gv[i];
      float uu = (p.gu_rot_out > 1) ? flip_sign(uv[i] * p.rscale_gu_out, nu >> i) : uv[i];
      if (p.limit > 0.0f) {
        if (gg > p.limit) gg = p.limit;
        if (uu < -p.limit) uu = -p.limit;
        if (uu > p.limit) uu = p.limit;
      }
      float act = (gg / (1.0f + expf(-gg))) * uu;
      av[i] = (p.dn_rot_in > 1) ? flip_sign(act, nd >> i) : act;
    }
    if (p.dn_rot_in > 1) {
      fwht4x32(av, lane, p.dn_rot_in);
#pragma unroll
      for (int i = 0; i < 4; ++i) av[i] *= p.rscale_dn_in;
    }
    warp_quant_block128(av, lane, p.aq + int64_t(m) * p.H + 128 * hblk, p.as + int64_t(m) * nb_H + hblk,
                        p.asum + int64_t(m) * nb_H + hblk);
  }
}

// Parallel Down Split-K reduce + dn_rot_out FWHT -> BF16/FP32 output.
// Grid: (nb_D, g_req), 256 threads/CTA -> 120 parallel CTAs at M=24 (L1+L2 cached, 0 atomics).
template <int G_TOK>
__global__ void __launch_bounds__(kThreads, 4) shared_dn_split_epilogue_kernel(const SharedMlpParams p) {
  __shared__ __align__(16) float zs[8 * kZsLin];
  const int dblk = int(blockIdx.x);
  const int g = int(blockIdx.y);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int64_t split_stride = int64_t(1024) * G_TOK;

  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
  const int64_t base_d = int64_t(dblk) * p.S_dn;
  for (int o = 0; o < p.S_dn; ++o) {
    const float4 xd = __ldg(reinterpret_cast<const float4*>(p.parts + (base_d + o) * split_stride) + g * kThreads + tid);
    f0 += xd.x; f1 += xd.y; f2 += xd.z; f3 += xd.w;
  }

  const int r0 = 128 * dblk;
  const int zrow = 16 * warp + rq;
  const float usr0 = p.dn_unit * __ldg(p.dn_srow + r0 + zrow);
  const float usr1 = p.dn_unit * __ldg(p.dn_srow + r0 + zrow + 8);
  float* zA = zs + (2 * c2_lane) * kZsLin;
  float* zB = zA + kZsLin;
  zA[zrow]     = f0 * usr0;
  zB[zrow]     = f1 * usr0;
  zA[zrow + 8] = f2 * usr1;
  zB[zrow + 8] = f3 * usr1;
  __syncthreads();

  if (8 * g + warp < p.M) {
    const int m = 8 * g + warp;
    const uint32_t sb = (p.dn_rot_out > 1) ? sign_nib(p.dn_out_signs, r0 + 4 * lane) : 0u;
    const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsLin + 4 * lane);
    float v[4] = {q4.x, q4.y, q4.z, q4.w};
    if (p.dn_rot_out > 1) {
      fwht4x32(v, lane, p.dn_rot_out);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * p.rscale_dn_out, sb >> i);
    }
    store_out4(p.out, int64_t(m) * p.D + r0 + 4 * lane, v, p.out_bf16 != 0, p.out_vec != 0);
  }
}

// Single-launch Cooperative Fused Shared-Expert SwiGLU MLP kernel (M <= 32, arbitrary H % 128 == 0, D % 128 == 0).
template <int TR, int NST, int G_TOK, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) shared_mlp_coop_kernel(const SharedMlpParams p) {
  using Sm = SharedCoopSmem<TR, NST>;
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + Sm::HDR_BYTES));
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int bid = int(blockIdx.x), Gx = int(gridDim.x);
  const int nb_D = p.D >> 7, nb_H = p.H >> 7;
  const int nrows_m = p.M;  // Guaranteed 1 <= M <= TR

  // ---- Phase 0: Warp-distributed input rotation + block-128 A8 into L2-resident ws + kcnt reset
  {
    const int global_warp = bid * 8 + warp;
    const int total_warps = Gx * 8;
    const int total_blks = nrows_m * nb_D;
    for (int idx = global_warp; idx < total_blks; idx += total_warps) {
      const int m = idx / nb_D;
      const int blk = idx - m * nb_D;
      const int col = 128 * blk + 4 * lane;
      const void* x_row = p.x_bf16
                              ? static_cast<const void*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + int64_t(m) * p.D)
                              : static_cast<const void*>(reinterpret_cast<const float*>(p.x) + int64_t(m) * p.D);
      float v[4];
      load_in4_signed(x_row, col, p.gu_sign_in, p.gu_rot_in, p.x_bf16 != 0, p.x_vec != 0, v);
      if (p.gu_rot_in > 1) {
        fwht4x32(v, lane, p.gu_rot_in);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= p.rscale_gu_in;
      }
      warp_quant_block128(v, lane, p.xq + int64_t(m) * p.D + 128 * blk, p.xs + int64_t(m) * nb_D + blk,
                          p.xsum + int64_t(m) * nb_D + blk);
    }
    if (bid == 0) {
      for (int i = tid; i < nb_H; i += kThreads) p.kcnt_gu[i] = 0;
      for (int i = tid; i < nb_D; i += kThreads) p.kcnt_dn[i] = 0;
    }
  }
  __threadfence();
  grid.sync();

  // ---- Phase 1: Fused gate_up (256 rows/tile = 128 gate + 128 up) + Split-K merge + SwiGLU + dn_rot_in + A8 -> aq
  {
    constexpr int OVEC = TR * 4;
    const int U_gu = nb_H * p.S_gu;
    const int rq = lane >> 2, c2_lane = lane & 3;
    for (int u = bid; u < U_gu; u += Gx) {
      const int hblk = u / p.S_gu;
      const int s = u - hblk * p.S_gu;
      const int b_lo = (s * nb_D) / p.S_gu;
      const int b_hi = ((s + 1) * nb_D) / p.S_gu;
      const int b_cnt = b_hi - b_lo;
      if (b_cnt <= 0) continue;
      const int kt0 = b_lo * 8;

      const char* a_src = reinterpret_cast<const char*>(p.xq);
      uint32_t a_dst = sm;
      if (tid < OVEC) {
        const int r = tid >> 2, c = tid & 3;
        const int rs = r < nrows_m ? r : 0;
        a_src = reinterpret_cast<const char*>(p.xq) + int64_t(rs) * p.D + int64_t(kt0) * 16 + c * 16;
        a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
      }

      float facc[2][G_TOK][4];
      if (p.gu_code == kPlain8CodeId) {
        shared_gu_plain8_kloop<TR, G_TOK>(p, sm, a_src, a_dst, hblk, nrows_m, nb_D, b_lo, b_cnt, facc);
      } else {
        const int code = p.gu_code;
        const int W = code_words(code);
        const int NT_mat = (2 * p.H) >> 4;
        const int i_tiles = p.H >> 4;
        const int WVEC = 16 * W;
        const char* wbase = reinterpret_cast<const char*>(
            reinterpret_cast<const uint32_t*>(p.gu_streams) + int64_t(kt0) * NT_mat * W);
        const int64_t w_adv = int64_t(4) * NT_mat * W * 4;
        const uint32_t div_hw = kDivHalfW[code];
        auto make_wsrc = [&](int wv) -> const char* {
          const int kh = int((uint32_t(wv >> 2) * div_hw) >> 16);
          const int kt_loc = kh >> 1;
          const int half = kh & 1;
          const int iv = wv - kh * (2 * W);
          const int nt0 = half * i_tiles + 8 * hblk;
          return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
        };
        const char* w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
        const char* w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;
        const char* w_src2 = (tid + 512 < WVEC) ? make_wsrc(tid + 512) : wbase;

        PackedSetup pst{};
        init_packed_setup(pst, code, lane, sm + Sm::AST + uint32_t(warp * 4 * W));
        switch (code) {
          case 0:  shared_gu_packed_kloop<0,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 1:  shared_gu_packed_kloop<1,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 2:  shared_gu_packed_kloop<2,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 3:  shared_gu_packed_kloop<3,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 4:  shared_gu_packed_kloop<4,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 5:  shared_gu_packed_kloop<5,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 6:  shared_gu_packed_kloop<6,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 7:  shared_gu_packed_kloop<7,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 8:  shared_gu_packed_kloop<8,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 9:  shared_gu_packed_kloop<9,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 10: shared_gu_packed_kloop<10, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 11: shared_gu_packed_kloop<11, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 12: shared_gu_packed_kloop<12, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          case 13: shared_gu_packed_kloop<13, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
          default: shared_gu_packed_kloop<14, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, nrows_m, nb_D, b_lo, b_cnt, facc); break;
        }
      }
      cp_wait<0>();
      __syncthreads();

      bool do_epi = true;
      if (p.S_gu > 1) {
        const int64_t split_stride = int64_t(2048) * G_TOK;
        float4* mine =
            reinterpret_cast<float4*>(p.parts + (int64_t(hblk) * p.S_gu + s) * split_stride + tid * 8 * G_TOK);
#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          mine[2 * g + 0] = make_float4(facc[0][g][0], facc[0][g][1], facc[0][g][2], facc[0][g][3]);
          mine[2 * g + 1] = make_float4(facc[1][g][0], facc[1][g][1], facc[1][g][2], facc[1][g][3]);
        }
        __threadfence();
        __syncthreads();
        int* s_flag = reinterpret_cast<int*>(smraw);
        if (tid == 0) {
          const bool last = (atomic_add_acq_rel_gpu(p.kcnt_gu + hblk, 1) == p.S_gu - 1);
          if (last) atomicExch(p.kcnt_gu + hblk, 0);
          s_flag[0] = last ? 1 : 0;
        }
        __syncthreads();
        do_epi = (s_flag[0] != 0);
        if (do_epi) {
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int g = 0; g < G_TOK; ++g) facc[j][g][0] = facc[j][g][1] = facc[j][g][2] = facc[j][g][3] = 0.0f;
          for (int o = 0; o < p.S_gu; ++o) {
            const float4* oth = reinterpret_cast<const float4*>(
                p.parts + (int64_t(hblk) * p.S_gu + o) * split_stride + tid * 8 * G_TOK);
#pragma unroll
            for (int g = 0; g < G_TOK; ++g) {
              const float4 x0 = ldg_cg_f4(oth + 2 * g + 0);
              const float4 x1 = ldg_cg_f4(oth + 2 * g + 1);
              facc[0][g][0] += x0.x; facc[0][g][1] += x0.y; facc[0][g][2] += x0.z; facc[0][g][3] += x0.w;
              facc[1][g][0] += x1.x; facc[1][g][1] += x1.y; facc[1][g][2] += x1.z; facc[1][g][3] += x1.w;
            }
          }
        }
      }

      if (do_epi) {
        float* zs = reinterpret_cast<float*>(smraw + Sm::HDR_BYTES);
        float usr[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int g0 = (j ? p.H : 0) + 128 * hblk + 16 * warp + rq;
          usr[j][0] = p.gu_unit * __ldg(p.gu_srow + g0);
          usr[j][1] = p.gu_unit * __ldg(p.gu_srow + g0 + 8);
        }
        const uint32_t ng = (p.gu_rot_out > 1) ? sign_nib(p.gu_out_signs, 128 * hblk + 4 * lane) : 0u;
        const uint32_t nu = (p.gu_rot_out > 1) ? sign_nib(p.gu_out_signs, p.H + 128 * hblk + 4 * lane) : 0u;
        const uint32_t nd = (p.dn_rot_in > 1) ? sign_nib(p.dn_sign_in, 128 * hblk + 4 * lane) : 0u;

#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          {
            float* zA = zs + (2 * c2_lane) * kZsGu;
            float* zB = zA + kZsGu;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const int zr = 128 * j + 16 * warp + rq;
              zA[zr] = facc[j][g][0] * usr[j][0];
              zB[zr] = facc[j][g][1] * usr[j][0];
              zA[zr + 8] = facc[j][g][2] * usr[j][1];
              zB[zr + 8] = facc[j][g][3] * usr[j][1];
            }
          }
          __syncthreads();
          if (8 * g + warp < nrows_m) {
            const int m = 8 * g + warp;
            const float* zt = zs + warp * kZsGu + 4 * lane;
            const float4 gq = *reinterpret_cast<const float4*>(zt);
            const float4 uq = *reinterpret_cast<const float4*>(zt + 128);
            float gv[4] = {gq.x, gq.y, gq.z, gq.w}, uv[4] = {uq.x, uq.y, uq.z, uq.w};
            if (p.gu_rot_out > 1) {
              fwht4x32(gv, lane, p.gu_rot_out);
              fwht4x32(uv, lane, p.gu_rot_out);
            }
            float av[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              float gg = (p.gu_rot_out > 1) ? flip_sign(gv[i] * p.rscale_gu_out, ng >> i) : gv[i];
              float uu = (p.gu_rot_out > 1) ? flip_sign(uv[i] * p.rscale_gu_out, nu >> i) : uv[i];
              if (p.limit > 0.0f) {
                if (gg > p.limit) gg = p.limit;
                if (uu < -p.limit) uu = -p.limit;
                if (uu > p.limit) uu = p.limit;
              }
              float act = (gg / (1.0f + expf(-gg))) * uu;
              av[i] = (p.dn_rot_in > 1) ? flip_sign(act, nd >> i) : act;
            }
            if (p.dn_rot_in > 1) {
              fwht4x32(av, lane, p.dn_rot_in);
#pragma unroll
              for (int i = 0; i < 4; ++i) av[i] *= p.rscale_dn_in;
            }
            warp_quant_block128(av, lane, p.aq + int64_t(m) * p.H + 128 * hblk, p.as + int64_t(m) * nb_H + hblk,
                                p.asum + int64_t(m) * nb_H + hblk);
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }
  }

  __threadfence();
  grid.sync();

  // ---- Phase 2: Fused down GEMM (128 output rows/tile, arbitrary nb_H = H/128, e.g. 9 for H=1152) -> out
  {
    constexpr int OVEC = TR * 4;
    const int U_dn = nb_D * p.S_dn;
    const int rq = lane >> 2, c2_lane = lane & 3;
    for (int u = bid; u < U_dn; u += Gx) {
      const int dblk = u / p.S_dn;
      const int s = u - dblk * p.S_dn;
      const int b_lo = (s * nb_H) / p.S_dn;
      const int b_hi = ((s + 1) * nb_H) / p.S_dn;
      const int b_cnt = b_hi - b_lo;
      if (b_cnt <= 0) continue;
      const int kt0 = b_lo * 8;

      const char* a_src = reinterpret_cast<const char*>(p.aq);
      uint32_t a_dst = sm;
      if (tid < OVEC) {
        const int r = tid >> 2, c = tid & 3;
        const int rs = r < nrows_m ? r : 0;
        a_src = reinterpret_cast<const char*>(p.aq) + int64_t(rs) * p.H + int64_t(kt0) * 16 + c * 16;
        a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
      }

      float facc[G_TOK][4];
      if (p.dn_code == kPlain8CodeId) {
        shared_dn_plain8_kloop<TR, NST, G_TOK>(p, sm, a_src, a_dst, dblk, nrows_m, nb_H, b_lo, b_cnt, facc);
      } else {
        const int code = p.dn_code;
        const int W = code_words(code);
        const int NT_mat = p.D >> 4;
        const int WVEC = 8 * W;
        const char* wbase = reinterpret_cast<const char*>(
            reinterpret_cast<const uint32_t*>(p.dn_streams) + int64_t(kt0) * NT_mat * W);
        const int64_t w_adv = int64_t(4) * NT_mat * W * 4;
        const uint32_t div_hw = kDivHalfW[code];
        const int nt0 = 8 * dblk;
        auto make_wsrc = [&](int wv) -> const char* {
          const int kt_loc = int((uint32_t(wv >> 2) * div_hw) >> 16);
          const int iv = wv - kt_loc * (2 * W);
          return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
        };
        const char* w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
        const char* w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;

        PackedSetup pst{};
        init_packed_setup(pst, code, lane, sm + Sm::AST + uint32_t(warp * 4 * W));
        switch (code) {
          case 0:  shared_dn_packed_kloop<0,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 1:  shared_dn_packed_kloop<1,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 2:  shared_dn_packed_kloop<2,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 3:  shared_dn_packed_kloop<3,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 4:  shared_dn_packed_kloop<4,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 5:  shared_dn_packed_kloop<5,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 6:  shared_dn_packed_kloop<6,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 7:  shared_dn_packed_kloop<7,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 8:  shared_dn_packed_kloop<8,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 9:  shared_dn_packed_kloop<9,  TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 10: shared_dn_packed_kloop<10, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 11: shared_dn_packed_kloop<11, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 12: shared_dn_packed_kloop<12, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          case 13: shared_dn_packed_kloop<13, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
          default: shared_dn_packed_kloop<14, TR, NST, G_TOK>(p, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, nrows_m, nb_H, b_lo, b_cnt, facc); break;
        }
      }
      cp_wait<0>();
      __syncthreads();

      bool do_epi = true;
      if (p.S_dn > 1) {
        const int64_t split_stride = int64_t(1024) * G_TOK;
        float4* mine =
            reinterpret_cast<float4*>(p.parts + (int64_t(dblk) * p.S_dn + s) * split_stride + tid * 4 * G_TOK);
#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          mine[g] = make_float4(facc[g][0], facc[g][1], facc[g][2], facc[g][3]);
        }
        __threadfence();
        __syncthreads();
        int* s_flag = reinterpret_cast<int*>(smraw);
        if (tid == 0) {
          const bool last = (atomic_add_acq_rel_gpu(p.kcnt_dn + dblk, 1) == p.S_dn - 1);
          if (last) atomicExch(p.kcnt_dn + dblk, 0);
          s_flag[0] = last ? 1 : 0;
        }
        __syncthreads();
        do_epi = (s_flag[0] != 0);
        if (do_epi) {
#pragma unroll
          for (int g = 0; g < G_TOK; ++g) facc[g][0] = facc[g][1] = facc[g][2] = facc[g][3] = 0.0f;
          for (int o = 0; o < p.S_dn; ++o) {
            const float4* oth = reinterpret_cast<const float4*>(
                p.parts + (int64_t(dblk) * p.S_dn + o) * split_stride + tid * 4 * G_TOK);
#pragma unroll
            for (int g = 0; g < G_TOK; ++g) {
              const float4 x4 = ldg_cg_f4(oth + g);
              facc[g][0] += x4.x; facc[g][1] += x4.y; facc[g][2] += x4.z; facc[g][3] += x4.w;
            }
          }
        }
      }

      if (do_epi) {
        const int r0 = 128 * dblk;
        const int zrow = 16 * warp + rq;
        const float usr0 = p.dn_unit * __ldg(p.dn_srow + r0 + zrow);
        const float usr1 = p.dn_unit * __ldg(p.dn_srow + r0 + zrow + 8);
        const uint32_t sb = (p.dn_rot_out > 1) ? sign_nib(p.dn_out_signs, r0 + 4 * lane) : 0u;
        float* zs = reinterpret_cast<float*>(smraw + Sm::HDR_BYTES);
#pragma unroll
        for (int g = 0; g < G_TOK; ++g) {
          {
            float* zA = zs + (2 * c2_lane) * kZsLin;
            float* zB = zA + kZsLin;
            zA[zrow] = facc[g][0] * usr0;
            zB[zrow] = facc[g][1] * usr0;
            zA[zrow + 8] = facc[g][2] * usr1;
            zB[zrow + 8] = facc[g][3] * usr1;
          }
          __syncthreads();
          if (8 * g + warp < nrows_m) {
            const int m = 8 * g + warp;
            const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsLin + 4 * lane);
            float v[4] = {q4.x, q4.y, q4.z, q4.w};
            if (p.dn_rot_out > 1) {
              fwht4x32(v, lane, p.dn_rot_out);
#pragma unroll
              for (int i = 0; i < 4; ++i) v[i] = flip_sign(v[i] * p.rscale_dn_out, sb >> i);
            }
            store_out4(p.out, int64_t(m) * p.D + r0 + 4 * lane, v, p.out_bf16 != 0, p.out_vec != 0);
          }
          __syncthreads();
        }
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// KERNEL C2: High-Occupancy MoE Prefill (TR=64 GU j=0-then-j=1 + 128-out DN)
// Also provides standalone fused TR=64 GU+SwiGLU+A8 kernel for shared-MLP prefill (M > 32)!
// ============================================================================
struct MoePreParams {
  const int* hdr;
  const int4* tiles;
  const int* sorted;
  const int64_t* expert_meta;
  const uint32_t* gu_streams;
  const uint32_t* dn_streams;
  const float* gu_srow;
  const float* dn_srow;
  const uint32_t* gu_out_signs;
  const uint32_t* dn_out_signs;
  const uint32_t* dn_sign_in;
  int dn_sign_per_expert;
  const int8_t* opnd;
  const float* oscale;
  const int* osum;
  float* ar;
  int8_t* aq_out;
  float* as_out;
  int* asum_out;
  int16_t* y;
  float* yscale;
  int* qcnt;
  int T, D, I, fuse_quant;
  int gu_rot_out, dn_rot_in, dn_rot_out;
  int blk0_128, nblk_128, yrows;
  float limit;
};

// Dynamic SMEM for TR=64 GU (j=0-then-j=1, NST=3, 51,072 B max <= 100 KiB / 2 CTAs on SM80!).
struct MoePreGuSmem {
  static constexpr uint32_t HDR_BYTES = 384u;  // row_idx[64] (256B) + s_u + align
  static constexpr uint32_t AST = 64u * 64u;   // 4,096 B
  static constexpr uint32_t META = 64u * 8u;   // 512 B (s_oscale[64] + s_osum[64])
  static constexpr uint32_t ZS_BYTES = 8u * kZsGu * 4u;  // 8,320 B

  static constexpr int smem_bytes(int max_w) {
    const int w = (max_w <= 0 || max_w > 48) ? 48 : max_w;
    const uint32_t ring = 3u * (AST + META + uint32_t(w) * 256u);
    const uint32_t u = ring > ZS_BYTES ? ring : ZS_BYTES;
    return int(HDR_BYTES + u);
  }
};

// Dynamic SMEM for TR=64 DN (128-output by_block, NST=3, <= 39.2 KiB even for plain8!).
struct MoePreDnSmem {
  static constexpr uint32_t HDR_BYTES = 384u;
  static constexpr uint32_t AST = 64u * 64u;   // 4,096 B
  static constexpr uint32_t META = 64u * 8u;   // 512 B
  static constexpr uint32_t ZS_BYTES = 8u * kZsLin * 4u;

  static constexpr int smem_bytes(int max_w, bool allow_p8) {
    const int w = (max_w <= 0 || max_w > 48) ? 48 : max_w;
    const uint32_t w_b = allow_p8 ? (128u * 64u) : (uint32_t(w) * 128u);
    const uint32_t ring = 3u * (AST + META + w_b);
    const uint32_t u = ring > ZS_BYTES ? ring : ZS_BYTES;
    return int(HDR_BYTES + u);
  }
};

// GU TR=64 packed inner loop using j=0-then-j=1 scheduling over NST=3 stages:
// Keeps only iacc[G_MAX][4] (32 regs at G=8) + facc[2][G_MAX][4] (64 regs) = 96 acc regs -> OCC=2, 0 spills!
template <int CODE, int G_MAX>
__device__ __forceinline__ void moe_pre_gu_packed_j01_kloop(const MoePreParams& p, unsigned char* smraw, uint32_t sm,
                                                            const PackedSetup& pst, const char* a_src, uint32_t a_dst,
                                                            const char* w_src0, const char* w_src1, const char* w_src2,
                                                            int64_t w_adv, const int* row_idx, int nb_K, int g_req,
                                                            float (&facc)[2][G_MAX][4]) {
  using CT = T3CodeTraits<CODE>;
  constexpr uint32_t AST = MoePreGuSmem::AST;
  constexpr uint32_t META_OFF = AST;
  constexpr uint32_t W_OFF = AST + MoePreGuSmem::META;
  constexpr uint32_t STG = W_OFF + CT::WBYTES_256;
  constexpr uint32_t J_STRIDE = CT::j_stride_gu;
  constexpr uint32_t KT_STRIDE = CT::kt_stride_256;
  constexpr int OVEC = 8 * G_MAX * 4;
  constexpr int WVEC = CT::WVEC_256;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = nb_K * 2;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(tid * 16);
  const int meta_row = (tid < 8 * G_MAX) ? row_idx[tid] : 0;
  const float* os_row = p.oscale + int64_t(meta_row) * nb_K;
  const int* om_row = p.osum + int64_t(meta_row) * nb_K;

  auto load_slot = [&](int stg_abs, int slot) {
    const uint32_t off = uint32_t(slot) * STG;
    if constexpr (OVEC >= 256) {
      cp16_full(a_dst + off, a_src);
      a_src += 64;
    } else if (tid < OVEC) {
      cp16_full(a_dst + off, a_src);
      a_src += 64;
    }
    if constexpr (WVEC >= 256) {
      cp16_full(w_dst0 + off, w_src0);
      w_src0 += w_adv;
    } else if (tid < WVEC) {
      cp16_full(w_dst0 + off, w_src0);
      w_src0 += w_adv;
    }
    if constexpr (WVEC > 256) {
      if constexpr (WVEC >= 512) {
        cp16_full(w_dst0 + 4096u + off, w_src1);
        w_src1 += w_adv;
      } else if (tid + 256 < WVEC) {
        cp16_full(w_dst0 + 4096u + off, w_src1);
        w_src1 += w_adv;
      }
    }
    if constexpr (WVEC > 512) {
      if constexpr (WVEC >= 768) {
        cp16_full(w_dst0 + 8192u + off, w_src2);
        w_src2 += w_adv;
      } else if (tid + 512 < WVEC) {
        cp16_full(w_dst0 + 8192u + off, w_src2);
        w_src2 += w_adv;
      }
    }
    // Load s_osum into BOTH even (for Step 3/7 init) and odd (for Step 6/10 odd-c2 flush) slots,
    // and s_oscale into odd slot (for Step 6/10 flush) — 100% race-free across slot handoff!
    if (tid < 8 * G_MAX) {
      const int b_cur = stg_abs >> 1;
      const uint32_t mbase = sm + META_OFF + off;
      cp4_ca(mbase + uint32_t(tid * 4), om_row + b_cur);
      if ((stg_abs & 1) == 1) cp4_ca(mbase + 256u + uint32_t(tid * 4), os_row + b_cur);
    }
  };

  int iacc[G_MAX][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G_MAX; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.0f;

  auto compute_j = [&]<int J, bool IS_FIRST>(int slot) {
    const uint32_t rd = uint32_t(slot) * STG;
    const uint32_t srd = sm + rd;
    const uint32_t p00 = pst.q00 + rd, p01 = pst.q01 + rd, p10 = pst.q10 + rd, p11 = pst.q11 + rd;
    const uint32_t pfa = pst.fa0 + rd;
    const int* s_osum = reinterpret_cast<const int*>(smraw + MoePreGuSmem::HDR_BYTES + META_OFF + rd);
    constexpr uint32_t JOFF = (J == 0) ? 0u : J_STRIDE;

    if constexpr (G_MAX == 1) {
      uint32_t b1[4], a[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      decode_tile_t3<CODE, JOFF>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, JOFF + KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      if constexpr (IS_FIRST) {
        if constexpr ((CT::c2 & 1) == 0) {
          constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], kBiasBits - c_int * uint32_t(s_osum[2 * c2_lane]),
                        kBiasBits - c_int * uint32_t(s_osum[2 * c2_lane + 1]));
        } else {
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], 0u, 0u);
        }
      } else {
        mma_u8s8(iacc[0], a, b1[0], b1[1]);
      }
      decode_tile_t3<CODE, JOFF + 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, JOFF + 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a[4];
        decode_tile_t3<CODE, JOFF + uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
        decode_tile_t3<CODE, JOFF + uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_MAX; g += 2) {
          if (g >= g_req) break;
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          if constexpr (IS_FIRST && HF == 0) {
            if constexpr ((CT::c2 & 1) == 0) {
              constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
              const int r0A = 8 * g + 2 * c2_lane;
              const int r1A = r0A + 8;
              mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - c_int * uint32_t(s_osum[r0A]),
                            kBiasBits - c_int * uint32_t(s_osum[r0A + 1]));
              mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - c_int * uint32_t(s_osum[r1A]),
                            kBiasBits - c_int * uint32_t(s_osum[r1A + 1]));
            } else {
              mma_u8s8_init(iacc[g], a, b[0], b[1], 0u, 0u);
              mma_u8s8_init(iacc[g + 1], a, b[2], b[3], 0u, 0u);
            }
          } else {
            mma_u8s8(iacc[g], a, b[0], b[1]);
            mma_u8s8(iacc[g + 1], a, b[2], b[3]);
          }
        }
      };
      run_hf.template operator()<0>();
      run_hf.template operator()<1>();
    }
  };

  auto flush_j = [&]<int J>(int slot_odd) {
    const unsigned char* mbase = smraw + MoePreGuSmem::HDR_BYTES + META_OFF + uint32_t(slot_odd) * STG;
    const int* s_osum = reinterpret_cast<const int*>(mbase);
    const float* s_oscale = reinterpret_cast<const float*>(mbase + 256u);
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
      if (g >= g_req) break;
      const int rA = 8 * g + 2 * c2_lane;
      const float2 sc = *reinterpret_cast<const float2*>(s_oscale + rA);
      if constexpr ((CT::c2 & 1) == 0) {
        facc[J][g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[J][g][0]);
        facc[J][g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[J][g][1]);
        facc[J][g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[J][g][2]);
        facc[J][g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[J][g][3]);
      } else {
        const uint32_t mbA = kBiasBits - uint32_t(CT::c2) * uint32_t(s_osum[rA]);
        const uint32_t mbB = kBiasBits - uint32_t(CT::c2) * uint32_t(s_osum[rA + 1]);
        const float hsA = 0.5f * sc.x, hsB = 0.5f * sc.y;
        const uint32_t u0 = uint32_t(iacc[g][0]), u1 = uint32_t(iacc[g][1]);
        const uint32_t u2 = uint32_t(iacc[g][2]), u3 = uint32_t(iacc[g][3]);
        facc[J][g][0] = fmaf(__fsub_rn(__uint_as_float(u0 + u0 + mbA), kBiasF), hsA, facc[J][g][0]);
        facc[J][g][1] = fmaf(__fsub_rn(__uint_as_float(u1 + u1 + mbB), kBiasF), hsB, facc[J][g][1]);
        facc[J][g][2] = fmaf(__fsub_rn(__uint_as_float(u2 + u2 + mbA), kBiasF), hsA, facc[J][g][2]);
        facc[J][g][3] = fmaf(__fsub_rn(__uint_as_float(u3 + u3 + mbB), kBiasF), hsB, facc[J][g][3]);
      }
    }
  };

  // Prologue: preload stages 0 (slot 0) and 1 (slot 1).
  if (0 < nchunk) load_slot(0, 0);
  cp_commit();
  if (1 < nchunk) load_slot(1, 1);
  cp_commit();

  int s0 = 0, s1 = 1, s2 = 2;
  for (int b = 0; b < nb_K; ++b) {
    // Wait for s0 (stage 2*b); prefetch 2*b+2 into s2.
    cp_wait<1>();
    __syncthreads();
    if (2 * b + 2 < nchunk) load_slot(2 * b + 2, s2);
    cp_commit();
    compute_j.template operator()<0, true>(s0);

    // Wait for s1 (stage 2*b+1); finish j=0 on s1 and flush -> facc[0].
    cp_wait<1>();
    __syncthreads();
    compute_j.template operator()<0, false>(s1);
    flush_j.template operator()<0>(s1);

    // Compute j=1 on s0; now s0 is completely done -> barrier & prefetch 2*b+3 into s0!
    compute_j.template operator()<1, true>(s0);
    __syncthreads();
    if (2 * b + 3 < nchunk) load_slot(2 * b + 3, s0);
    cp_commit();

    // Finish j=1 on s1 and flush -> facc[1] (s1 stays untouched until next iter's Step 1 barrier).
    compute_j.template operator()<1, false>(s1);
    flush_j.template operator()<1>(s1);

    const int next_s0 = s2, next_s1 = s0, next_s2 = s1;
    s0 = next_s0;
    s1 = next_s1;
    s2 = next_s2;
  }
}

// GU TR=64 plain8 tiled [N/16][K/64][16][64] (NST_P8=2, j=0-then-j=1, fits inside 42 KiB <= 51 KiB!).
template <int G_MAX>
__device__ __forceinline__ void moe_pre_gu_plain8_j01_kloop(const MoePreParams& p, unsigned char* smraw, uint32_t sm,
                                                            const uint32_t* streams_e, const char* a_src,
                                                            uint32_t a_dst, const int* row_idx, int blk, int nb_K,
                                                            int g_req, float (&facc)[2][G_MAX][4]) {
  constexpr uint32_t AST = MoePreGuSmem::AST;
  constexpr uint32_t META_OFF = AST;
  constexpr uint32_t W_OFF = AST + MoePreGuSmem::META;
  constexpr uint32_t WBYTES_P8 = 256u * 64u;
  constexpr uint32_t STG = W_OFF + WBYTES_P8;  // 20,992 B -> 2 * STG = 41,984 B <= 50,688 B!
  constexpr uint32_t J_OFF = 8192u;
  constexpr int OVEC = 8 * G_MAX * 4;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int K = p.D;
  const int r_sub = tid >> 2, c = tid & 3;
  const int64_t band_bytes = int64_t(16) * K;
  const int64_t r64_bytes = 4 * band_bytes;
  const char* wbase = reinterpret_cast<const char*>(streams_e) + (r_sub >> 4) * band_bytes + (r_sub & 15) * 64 + c * 16;
  const char* w_src0 = wbase + int64_t(8 * blk) * band_bytes;
  const char* w_src2 = wbase + int64_t((p.I >> 4) + 8 * blk) * band_bytes;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(r_sub * 64 + ((c ^ ((r_sub >> 1) & 3)) * 16));

  const int meta_row = (tid < 8 * G_MAX) ? row_idx[tid] : 0;
  const float* os_row = p.oscale + int64_t(meta_row) * nb_K;
  const int* om_row = p.osum + int64_t(meta_row) * nb_K;

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  int iacc[G_MAX][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G_MAX; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.0f;

  auto load_half = [&](int b_cur, int slot) {
    const uint32_t off = uint32_t(slot) * STG;
    if constexpr (OVEC >= 256) {
      cp16_full(a_dst + off, a_src);
      a_src += 64;
    } else if (tid < OVEC) {
      cp16_full(a_dst + off, a_src);
      a_src += 64;
    }
    cp16_full(w_dst0 + off, w_src0);
    cp16_full(w_dst0 + 4096u + off, w_src0 + r64_bytes);
    cp16_full(w_dst0 + 8192u + off, w_src2);
    cp16_full(w_dst0 + 12288u + off, w_src2 + r64_bytes);
    w_src0 += 1024;
    w_src2 += 1024;
    if (slot == 0 && tid < 8 * G_MAX) {
      const uint32_t mbase = sm + META_OFF;
      cp4_ca(mbase + uint32_t(tid * 4), om_row + b_cur);
      cp4_ca(mbase + 256u + uint32_t(tid * 4), os_row + b_cur);
    }
  };

  auto compute_j = [&]<int J, bool IS_FIRST>(int slot) {
    const uint32_t rd = uint32_t(slot) * STG;
    const uint32_t srd = sm + rd;
    const int* s_osum = reinterpret_cast<const int*>(smraw + MoePreGuSmem::HDR_BYTES + META_OFF);
    constexpr uint32_t JOFF = (J == 0) ? 0u : J_OFF;
    uint32_t a0[4], a1[4];
    ldm4(wa0 + JOFF + rd, a0);
    ldm4(wa1 + JOFF + rd, a1);
    if constexpr (G_MAX == 1) {
      uint32_t b1[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      if constexpr (IS_FIRST) {
        mma_u8s8_init(iacc[0], a0, b1[0], b1[1], kBiasBits - (uint32_t(s_osum[2 * c2_lane]) << 7),
                      kBiasBits - (uint32_t(s_osum[2 * c2_lane + 1]) << 7));
      } else {
        mma_u8s8(iacc[0], a0, b1[0], b1[1]);
      }
      mma_u8s8(iacc[0], a1, b1[2], b1[3]);
    } else {
      const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
      const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);
#pragma unroll
      for (int g = 0; g + 1 < G_MAX; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        if constexpr (IS_FIRST) {
          const int r0A = 8 * g + 2 * c2_lane;
          const int r1A = r0A + 8;
          mma_u8s8_init(iacc[g], a0, b[0], b[1], kBiasBits - (uint32_t(s_osum[r0A]) << 7),
                        kBiasBits - (uint32_t(s_osum[r0A + 1]) << 7));
          mma_u8s8_init(iacc[g + 1], a0, b[2], b[3], kBiasBits - (uint32_t(s_osum[r1A]) << 7),
                        kBiasBits - (uint32_t(s_osum[r1A + 1]) << 7));
        } else {
          mma_u8s8(iacc[g], a0, b[0], b[1]);
          mma_u8s8(iacc[g + 1], a0, b[2], b[3]);
        }
      }
#pragma unroll
      for (int g = 0; g + 1 < G_MAX; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec1, b);
        mma_u8s8(iacc[g], a1, b[0], b[1]);
        mma_u8s8(iacc[g + 1], a1, b[2], b[3]);
      }
    }
  };

  auto flush_j = [&]<int J>() {
    const float* s_oscale = reinterpret_cast<const float*>(smraw + MoePreGuSmem::HDR_BYTES + META_OFF + 256u);
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
      if (g >= g_req) break;
      const float2 sc = *reinterpret_cast<const float2*>(s_oscale + 8 * g + 2 * c2_lane);
      facc[J][g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[J][g][0]);
      facc[J][g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[J][g][1]);
      facc[J][g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[J][g][2]);
      facc[J][g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[J][g][3]);
    }
  };

  for (int b = 0; b < nb_K; ++b) {
    load_half(b, 0);
    load_half(b, 1);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    compute_j.template operator()<0, true>(0);
    compute_j.template operator()<0, false>(1);
    flush_j.template operator()<0>();
    compute_j.template operator()<1, true>(0);
    compute_j.template operator()<1, false>(1);
    flush_j.template operator()<1>();
    __syncthreads();
  }
}

template <int G_MAX>
__device__ __forceinline__ void moe_pre_gu_unit(const MoePreParams& p, unsigned char* smraw, uint32_t sm,
                                                const int4 tile, int blk) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e = tile.x, first = tile.y, rows = tile.z;
  const int64_t* em = p.expert_meta + int64_t(e) * 6;
  const int code = int(em[0]);
  if (code < 0 || code >= kNumCodes) __trap();

  const uint32_t* streams_e = p.gu_streams + em[2];
  const float* srow_e = p.gu_srow + em[4];
  const int K = p.D;
  const int nb_K = K >> 7;
  const int g_req = (rows + 7) >> 3;

  int* row_idx = reinterpret_cast<int*>(smraw);
  if (tid < 8 * G_MAX) {
    const int rs = tid < rows ? tid : 0;
    row_idx[tid] = p.sorted[first + rs] / p.T;
  }
  __syncthreads();

  constexpr int OVEC = 8 * G_MAX * 4;
  const char* a_src = reinterpret_cast<const char*>(p.opnd);
  uint32_t a_dst = sm;
  if (tid < OVEC) {
    const int r = tid >> 2, c = tid & 3;
    a_src = reinterpret_cast<const char*>(p.opnd) + int64_t(row_idx[r]) * K + c * 16;
    a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  float facc[2][G_MAX][4];
  if (code == kPlain8CodeId) {
    moe_pre_gu_plain8_j01_kloop<G_MAX>(p, smraw, sm, streams_e, a_src, a_dst, row_idx, blk, nb_K, g_req, facc);
  } else {
    const int W = code_words(code);
    const int NT_mat = (2 * p.I) >> 4;
    const int i_tiles = p.I >> 4;
    const int WVEC = 16 * W;
    const char* wbase = reinterpret_cast<const char*>(streams_e);
    const int64_t w_adv = int64_t(4) * NT_mat * W * 4;
    const uint32_t div_hw = kDivHalfW[code];
    auto make_wsrc = [&](int wv) -> const char* {
      const int kh = int((uint32_t(wv >> 2) * div_hw) >> 16);
      const int kt_loc = kh >> 1;
      const int half = kh & 1;
      const int iv = wv - kh * (2 * W);
      const int nt0 = half * i_tiles + 8 * blk;
      return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
    };
    const char* w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
    const char* w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;
    const char* w_src2 = (tid + 512 < WVEC) ? make_wsrc(tid + 512) : wbase;

    PackedSetup pst{};
    init_packed_setup(pst, code, lane, sm + MoePreGuSmem::AST + MoePreGuSmem::META + uint32_t(warp * 4 * W));
    switch (code) {
      case 0:  moe_pre_gu_packed_j01_kloop<0,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 1:  moe_pre_gu_packed_j01_kloop<1,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 2:  moe_pre_gu_packed_j01_kloop<2,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 3:  moe_pre_gu_packed_j01_kloop<3,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 4:  moe_pre_gu_packed_j01_kloop<4,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 5:  moe_pre_gu_packed_j01_kloop<5,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 6:  moe_pre_gu_packed_j01_kloop<6,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 7:  moe_pre_gu_packed_j01_kloop<7,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 8:  moe_pre_gu_packed_j01_kloop<8,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 9:  moe_pre_gu_packed_j01_kloop<9,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 10: moe_pre_gu_packed_j01_kloop<10, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 11: moe_pre_gu_packed_j01_kloop<11, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 12: moe_pre_gu_packed_j01_kloop<12, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 13: moe_pre_gu_packed_j01_kloop<13, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      default: moe_pre_gu_packed_j01_kloop<14, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
    }
  }
  cp_wait<0>();
  __syncthreads();

  // Fused GU epilogue: unit * s_row -> R_out^-1 -> clamped SwiGLU -> down R_in -> fused block-128 A8!
  const float unit = __uint_as_float(kUnitBits[code]);
  const int rot_out = p.gu_rot_out;
  const uint32_t* osign = (rot_out > 1) ? (p.gu_out_signs + int64_t(e) * ((2 * p.I) >> 5)) : nullptr;
  const int rq = lane >> 2, c2_lane = lane & 3;
  float usr[2][2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int g0 = (j ? p.I : 0) + 128 * blk + 16 * warp + rq;
    usr[j][0] = unit * __ldg(srow_e + g0);
    usr[j][1] = unit * __ldg(srow_e + g0 + 8);
  }
  const float rso = dscale(rot_out);
  const int rin = min(128, p.dn_rot_in);
  const float rsi = (p.dn_rot_in <= 128) ? dscale(rin) : 1.0f;
  const uint32_t* dsign = nullptr;
  if (p.dn_rot_in > 1) {
    dsign = p.dn_sign_per_expert ? (p.dn_sign_in + int64_t(e) * (p.I >> 5)) : p.dn_sign_in;
  }
  const uint32_t ng = (rot_out > 1) ? sign_nib(osign, 128 * blk + 4 * lane) : 0u;
  const uint32_t nu = (rot_out > 1) ? sign_nib(osign, p.I + 128 * blk + 4 * lane) : 0u;
  const uint32_t nd = (p.dn_rot_in > 1) ? sign_nib(dsign, 128 * blk + 4 * lane) : 0u;
  float* zs = reinterpret_cast<float*>(smraw + MoePreGuSmem::HDR_BYTES);

#pragma unroll
  for (int g = 0; g < G_MAX; ++g) {
    if (8 * g >= rows) break;
    {
      float* zA = zs + (2 * c2_lane) * kZsGu;
      float* zB = zA + kZsGu;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int zr = 128 * j + 16 * warp + rq;
        zA[zr] = facc[j][g][0] * usr[j][0];
        zB[zr] = facc[j][g][1] * usr[j][0];
        zA[zr + 8] = facc[j][g][2] * usr[j][1];
        zB[zr + 8] = facc[j][g][3] * usr[j][1];
      }
    }
    __syncthreads();
    if (8 * g + warp < rows) {
      const int64_t pos = int64_t(first) + 8 * g + warp;
      const float* zt = zs + warp * kZsGu + 4 * lane;
      const float4 gq = *reinterpret_cast<const float4*>(zt);
      const float4 uq = *reinterpret_cast<const float4*>(zt + 128);
      float gv[4] = {gq.x, gq.y, gq.z, gq.w}, uv[4] = {uq.x, uq.y, uq.z, uq.w};
      if (rot_out > 1) {
        fwht4x32(gv, lane, rot_out);
        fwht4x32(uv, lane, rot_out);
      }
      float av[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float gg = (rot_out > 1) ? flip_sign(gv[i] * rso, ng >> i) : gv[i];
        float uu = (rot_out > 1) ? flip_sign(uv[i] * rso, nu >> i) : uv[i];
        if (p.limit > 0.0f) {
          if (gg > p.limit) gg = p.limit;
          if (uu < -p.limit) uu = -p.limit;
          if (uu > p.limit) uu = p.limit;
        }
        av[i] = flip_sign((gg / (1.0f + expf(-gg))) * uu, nd >> i);
      }
      if (rin > 1) fwht4x32(av, lane, rin);
#pragma unroll
      for (int i = 0; i < 4; ++i) av[i] *= rsi;
      if (p.fuse_quant) {
        const int nb_i = p.I >> 7;
        warp_quant_block128(av, lane, p.aq_out + pos * p.I + 128 * blk, p.as_out + pos * nb_i + blk,
                            p.asum_out + pos * nb_i + blk);
      } else {
        *reinterpret_cast<float4*>(p.ar + pos * p.I + 128 * blk + 4 * lane) =
            make_float4(av[0], av[1], av[2], av[3]);
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kThreads, 2) moe_pre_gu_tr64_kernel(const MoePreParams p) {
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + MoePreGuSmem::HDR_BYTES));
  const int NB = p.I >> 7;
  const int NT = p.hdr[1];
  const int U = NT * NB;
  if (U <= 0) return;

  const int Gx = int(gridDim.x);
  int u = (Gx % 2 == 0) ? ((int(blockIdx.x) & 1) * (Gx >> 1) + (int(blockIdx.x) >> 1)) : int(blockIdx.x);
  int* s_u = reinterpret_cast<int*>(smraw) + 64;
  for (bool first_iter = true;; first_iter = false) {
    if (!first_iter) {
      if (U <= Gx) break;
      __syncthreads();
      if (threadIdx.x == 0) *s_u = Gx + atomicAdd(p.qcnt, 1);
      __syncthreads();
      u = *s_u;
    }
    if (u >= U) break;
    const int blk = u % NB;
    const int4 tile = p.tiles[u / NB];
    const int g_req = (tile.z + 7) >> 3;
    if (g_req <= 1) moe_pre_gu_unit<1>(p, smraw, sm, tile, blk);
    else if (g_req <= 4) moe_pre_gu_unit<4>(p, smraw, sm, tile, blk);
    else moe_pre_gu_unit<8>(p, smraw, sm, tile, blk);
  }
}

// ---- MoE Prefill DN: 128-output by_block (TR=64, G_MAX in {1,4,8}, NO j loop -> 64 acc regs, 2x smaller W ring!)
template <int CODE, int G_MAX>
__device__ __forceinline__ void moe_pre_dn_packed_kloop(const MoePreParams& p, unsigned char* smraw, uint32_t sm,
                                                        const PackedSetup& pst, const char* a_src, uint32_t a_dst,
                                                        const char* w_src0, const char* w_src1, int64_t w_adv,
                                                        const int* row_idx, int nb_K, int g_req,
                                                        float (&facc)[G_MAX][4]) {
  using CT = T3CodeTraits<CODE>;
  constexpr int NST = 3;
  constexpr uint32_t AST = MoePreDnSmem::AST;
  constexpr uint32_t META_OFF = AST;
  constexpr uint32_t W_OFF = AST + MoePreDnSmem::META;
  constexpr uint32_t STG = W_OFF + CT::WBYTES_128;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t KT_STRIDE = CT::kt_stride_128;
  constexpr int OVEC = 8 * G_MAX * 4;
  constexpr int WVEC = CT::WVEC_128;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = nb_K * 2;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(tid * 16);
  const int meta_row = (tid < 8 * G_MAX) ? row_idx[tid] : 0;
  const float* os_row = p.oscale + int64_t(meta_row) * nb_K;
  const int* om_row = p.osum + int64_t(meta_row) * nb_K;

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if constexpr (OVEC >= 256) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    } else if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    if constexpr (WVEC >= 256) {
      cp16_full(w_dst0 + ld_off, w_src0);
      w_src0 += w_adv;
    } else if (tid < WVEC) {
      cp16_full(w_dst0 + ld_off, w_src0);
      w_src0 += w_adv;
    }
    if constexpr (WVEC > 256) {
      if (tid + 256 < WVEC) {
        cp16_full(w_dst0 + 4096u + ld_off, w_src1);
        w_src1 += w_adv;
      }
    }
    if (tid < 8 * G_MAX) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mbase = sm + META_OFF + ld_off;
      if ((stg_idx & 1) == 0) cp4_ca(mbase + uint32_t(tid * 4), om_row + b_cur);
      else cp4_ca(mbase + 256u + uint32_t(tid * 4), os_row + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  int iacc[G_MAX][4];
#pragma unroll
  for (int g = 0; g < G_MAX; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    const uint32_t p00 = pst.q00 + rd, p01 = pst.q01 + rd, p10 = pst.q10 + rd, p11 = pst.q11 + rd;
    const uint32_t pfa = pst.fa0 + rd;
    const int* s_osum = reinterpret_cast<const int*>(smraw + MoePreDnSmem::HDR_BYTES + META_OFF + rd);
    if constexpr (G_MAX == 1) {
      uint32_t b1[4], a[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      decode_tile_t3<CODE, 0u>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      if constexpr (IS_FIRST) {
        if constexpr ((CT::c2 & 1) == 0) {
          constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], kBiasBits - c_int * uint32_t(s_osum[2 * c2_lane]),
                        kBiasBits - c_int * uint32_t(s_osum[2 * c2_lane + 1]));
        } else {
          mma_u8s8_init(iacc[0], a, b1[0], b1[1], 0u, 0u);
        }
      } else {
        mma_u8s8(iacc[0], a, b1[0], b1[1]);
      }
      decode_tile_t3<CODE, 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
      decode_tile_t3<CODE, 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
      mma_u8s8(iacc[0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        uint32_t a[4];
        decode_tile_t3<CODE, uint32_t(2 * HF) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[0], a[1]);
        decode_tile_t3<CODE, uint32_t(2 * HF + 1) * KT_STRIDE>(p00, p01, p10, p11, pfa, pst, a[2], a[3]);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G_MAX; g += 2) {
          if (g >= g_req) break;
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          if constexpr (IS_FIRST && HF == 0) {
            if constexpr ((CT::c2 & 1) == 0) {
              constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
              const int r0A = 8 * g + 2 * c2_lane;
              const int r1A = r0A + 8;
              mma_u8s8_init(iacc[g], a, b[0], b[1], kBiasBits - c_int * uint32_t(s_osum[r0A]),
                            kBiasBits - c_int * uint32_t(s_osum[r0A + 1]));
              mma_u8s8_init(iacc[g + 1], a, b[2], b[3], kBiasBits - c_int * uint32_t(s_osum[r1A]),
                            kBiasBits - c_int * uint32_t(s_osum[r1A + 1]));
            } else {
              mma_u8s8_init(iacc[g], a, b[0], b[1], 0u, 0u);
              mma_u8s8_init(iacc[g + 1], a, b[2], b[3], 0u, 0u);
            }
          } else {
            mma_u8s8(iacc[g], a, b[0], b[1]);
            mma_u8s8(iacc[g + 1], a, b[2], b[3]);
          }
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
  for (int b = 0; b < nb_K; ++b) {
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load();
    cp_commit();
    int sumA_odd[G_MAX], sumB_odd[G_MAX];
    if constexpr ((CT::c2 & 1) == 1) {
      const int* s_osum = reinterpret_cast<const int*>(smraw + MoePreDnSmem::HDR_BYTES + META_OFF + rd);
#pragma unroll
      for (int g = 0; g < G_MAX; ++g) {
        const int rA = 8 * g + 2 * c2_lane;
        sumA_odd[g] = s_osum[rA];
        sumB_odd[g] = s_osum[rA + 1];
      }
    }
    compute_stage.template operator()<true>(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();
    compute_stage.template operator()<false>(rd);

    const float* s_oscale = reinterpret_cast<const float*>(smraw + MoePreDnSmem::HDR_BYTES + META_OFF + rd + 256u);
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
      if (g >= g_req) break;
      const float2 sc = *reinterpret_cast<const float2*>(s_oscale + 8 * g + 2 * c2_lane);
      if constexpr ((CT::c2 & 1) == 0) {
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
      } else {
        const uint32_t mbA = kBiasBits - uint32_t(CT::c2) * uint32_t(sumA_odd[g]);
        const uint32_t mbB = kBiasBits - uint32_t(CT::c2) * uint32_t(sumB_odd[g]);
        const float hsA = 0.5f * sc.x, hsB = 0.5f * sc.y;
        const uint32_t u0 = uint32_t(iacc[g][0]), u1 = uint32_t(iacc[g][1]);
        const uint32_t u2 = uint32_t(iacc[g][2]), u3 = uint32_t(iacc[g][3]);
        facc[g][0] = fmaf(__fsub_rn(__uint_as_float(u0 + u0 + mbA), kBiasF), hsA, facc[g][0]);
        facc[g][1] = fmaf(__fsub_rn(__uint_as_float(u1 + u1 + mbB), kBiasF), hsB, facc[g][1]);
        facc[g][2] = fmaf(__fsub_rn(__uint_as_float(u2 + u2 + mbA), kBiasF), hsA, facc[g][2]);
        facc[g][3] = fmaf(__fsub_rn(__uint_as_float(u3 + u3 + mbB), kBiasF), hsB, facc[g][3]);
      }
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }
}

// MoE Prefill DN 128-output plain8 tiled [D/16][I/64][16][64] (full NST=3 pipelining!).
template <int G_MAX>
__device__ __forceinline__ void moe_pre_dn_plain8_kloop(const MoePreParams& p, unsigned char* smraw, uint32_t sm,
                                                        const uint32_t* streams_e, const char* a_src, uint32_t a_dst,
                                                        const int* row_idx, int blk128, int nb_K, int g_req,
                                                        float (&facc)[G_MAX][4]) {
  constexpr int NST = 3;
  constexpr uint32_t AST = MoePreDnSmem::AST;
  constexpr uint32_t META_OFF = AST;
  constexpr uint32_t W_OFF = AST + MoePreDnSmem::META;
  constexpr uint32_t WBYTES_P8 = 128u * 64u;
  constexpr uint32_t STG = W_OFF + WBYTES_P8;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr int OVEC = 8 * G_MAX * 4;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
  const int nchunk = nb_K * 2;
  const int K = p.I;
  const int r_sub = tid >> 2, c = tid & 3;
  const int64_t band_bytes = int64_t(16) * K;
  const int64_t r64_bytes = 4 * band_bytes;
  const char* w_src0 = reinterpret_cast<const char*>(streams_e) + int64_t(8 * blk128 + (r_sub >> 4)) * band_bytes +
                       (r_sub & 15) * 64 + c * 16;
  const uint32_t w_dst0 = sm + W_OFF + uint32_t(r_sub * 64 + ((c ^ ((r_sub >> 1) & 3)) * 16));

  const int meta_row = (tid < 8 * G_MAX) ? row_idx[tid] : 0;
  const float* os_row = p.oscale + int64_t(meta_row) * nb_K;
  const int* om_row = p.osum + int64_t(meta_row) * nb_K;

  uint32_t ld_off = 0;
  int stg_idx = 0;
  auto load = [&]() {
    if constexpr (OVEC >= 256) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    } else if (tid < OVEC) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_full(w_dst0 + ld_off, w_src0);
    cp16_full(w_dst0 + 4096u + ld_off, w_src0 + r64_bytes);
    w_src0 += 1024;
    if (tid < 8 * G_MAX) {
      const int b_cur = stg_idx >> 1;
      const uint32_t mbase = sm + META_OFF + ld_off;
      if ((stg_idx & 1) == 0) cp4_ca(mbase + uint32_t(tid * 4), om_row + b_cur);
      else cp4_ca(mbase + 256u + uint32_t(tid * 4), os_row + b_cur);
    }
    ++stg_idx;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const uint32_t wa0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
  const uint32_t wa1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));

  int iacc[G_MAX][4];
#pragma unroll
  for (int g = 0; g < G_MAX; ++g)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      iacc[g][i] = 0;
      facc[g][i] = 0.0f;
    }

  auto compute_stage = [&]<bool IS_FIRST>(uint32_t rd) {
    const uint32_t srd = sm + rd;
    const int* s_osum = reinterpret_cast<const int*>(smraw + MoePreDnSmem::HDR_BYTES + META_OFF + rd);
    uint32_t a0[4], a1[4];
    ldm4(wa0 + rd, a0);
    ldm4(wa1 + rd, a1);
    if constexpr (G_MAX == 1) {
      uint32_t b1[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      if constexpr (IS_FIRST) {
        mma_u8s8_init(iacc[0], a0, b1[0], b1[1], kBiasBits - (uint32_t(s_osum[2 * c2_lane]) << 7),
                      kBiasBits - (uint32_t(s_osum[2 * c2_lane + 1]) << 7));
      } else {
        mma_u8s8(iacc[0], a0, b1[0], b1[1]);
      }
      mma_u8s8(iacc[0], a1, b1[2], b1[3]);
    } else {
      const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
      const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);
#pragma unroll
      for (int g = 0; g + 1 < G_MAX; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        if constexpr (IS_FIRST) {
          const int r0A = 8 * g + 2 * c2_lane;
          const int r1A = r0A + 8;
          mma_u8s8_init(iacc[g], a0, b[0], b[1], kBiasBits - (uint32_t(s_osum[r0A]) << 7),
                        kBiasBits - (uint32_t(s_osum[r0A + 1]) << 7));
          mma_u8s8_init(iacc[g + 1], a0, b[2], b[3], kBiasBits - (uint32_t(s_osum[r1A]) << 7),
                        kBiasBits - (uint32_t(s_osum[r1A + 1]) << 7));
        } else {
          mma_u8s8(iacc[g], a0, b[0], b[1]);
          mma_u8s8(iacc[g + 1], a0, b[2], b[3]);
        }
      }
#pragma unroll
      for (int g = 0; g + 1 < G_MAX; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec1, b);
        mma_u8s8(iacc[g], a1, b[0], b[1]);
        mma_u8s8(iacc[g + 1], a1, b[2], b[3]);
      }
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST - 1; ++stg) {
    if (stg < nchunk) load();
    cp_commit();
  }

  uint32_t rd = 0;
  for (int b = 0; b < nb_K; ++b) {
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

    const float* s_oscale = reinterpret_cast<const float*>(smraw + MoePreDnSmem::HDR_BYTES + META_OFF + rd + 256u);
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
      if (g >= g_req) break;
      const float2 sc = *reinterpret_cast<const float2*>(s_oscale + 8 * g + 2 * c2_lane);
      facc[g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[g][0]);
      facc[g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[g][1]);
      facc[g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[g][2]);
      facc[g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[g][3]);
    }
    rd = (rd + STG == RING) ? 0u : rd + STG;
  }
}

template <int G_MAX>
__device__ __forceinline__ void moe_pre_dn_unit(const MoePreParams& p, unsigned char* smraw, uint32_t sm,
                                                const int4 tile, int blk128) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e = tile.x, first = tile.y, rows = tile.z;
  const int64_t* em = p.expert_meta + int64_t(e) * 6;
  const int code = int(em[1]);
  if (code < 0 || code >= kNumCodes) __trap();

  const uint32_t* streams_e = p.dn_streams + em[3];
  const float* srow_e = p.dn_srow + em[5];
  const int K = p.I;
  const int nb_K = K >> 7;
  const int g_req = (rows + 7) >> 3;

  int* row_idx = reinterpret_cast<int*>(smraw);
  if (tid < 8 * G_MAX) {
    const int rs = tid < rows ? tid : 0;
    row_idx[tid] = first + rs;
  }
  __syncthreads();

  constexpr int OVEC = 8 * G_MAX * 4;
  const char* a_src = reinterpret_cast<const char*>(p.opnd);
  uint32_t a_dst = sm;
  if (tid < OVEC) {
    const int r = tid >> 2, c = tid & 3;
    a_src = reinterpret_cast<const char*>(p.opnd) + int64_t(row_idx[r]) * K + c * 16;
    a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  float facc[G_MAX][4];
  if (code == kPlain8CodeId) {
    moe_pre_dn_plain8_kloop<G_MAX>(p, smraw, sm, streams_e, a_src, a_dst, row_idx, blk128, nb_K, g_req, facc);
  } else {
    const int W = code_words(code);
    const int NT_mat = p.D >> 4;
    const int WVEC = 8 * W;
    const char* wbase = reinterpret_cast<const char*>(streams_e);
    const int64_t w_adv = int64_t(4) * NT_mat * W * 4;
    const uint32_t div_hw = kDivHalfW[code];
    const int nt0 = 8 * blk128;
    auto make_wsrc = [&](int wv) -> const char* {
      const int kt_loc = int((uint32_t(wv >> 2) * div_hw) >> 16);
      const int iv = wv - kt_loc * (2 * W);
      return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
    };
    const char* w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
    const char* w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;

    PackedSetup pst{};
    init_packed_setup(pst, code, lane, sm + MoePreDnSmem::AST + MoePreDnSmem::META + uint32_t(warp * 4 * W));
    switch (code) {
      case 0:  moe_pre_dn_packed_kloop<0,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 1:  moe_pre_dn_packed_kloop<1,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 2:  moe_pre_dn_packed_kloop<2,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 3:  moe_pre_dn_packed_kloop<3,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 4:  moe_pre_dn_packed_kloop<4,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 5:  moe_pre_dn_packed_kloop<5,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 6:  moe_pre_dn_packed_kloop<6,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 7:  moe_pre_dn_packed_kloop<7,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 8:  moe_pre_dn_packed_kloop<8,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 9:  moe_pre_dn_packed_kloop<9,  G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 10: moe_pre_dn_packed_kloop<10, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 11: moe_pre_dn_packed_kloop<11, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 12: moe_pre_dn_packed_kloop<12, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      case 13: moe_pre_dn_packed_kloop<13, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
      default: moe_pre_dn_packed_kloop<14, G_MAX>(p, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_adv, row_idx, nb_K, g_req, facc); break;
    }
  }
  cp_wait<0>();
  __syncthreads();

  // 128-row DN epilogue: unit * s_row -> R_out^-1 -> int16 y + fp32 yscale (100% compatible with combine_kernel!).
  const float unit = __uint_as_float(kUnitBits[code]);
  const int rot_out = p.dn_rot_out;
  const uint32_t* osign = (rot_out > 1) ? (p.dn_out_signs + int64_t(e) * (p.D >> 5)) : nullptr;
  const int rq = lane >> 2, c2_lane = lane & 3;
  const int zrow = 16 * warp + rq;
  const int r0_blk = 128 * blk128;
  const float usr0 = unit * __ldg(srow_e + r0_blk + zrow);
  const float usr1 = unit * __ldg(srow_e + r0_blk + zrow + 8);
  const float rso = dscale(rot_out);
  const uint32_t nb_s = (rot_out > 1) ? sign_nib(osign, r0_blk + 4 * lane) : 0u;
  float* zs = reinterpret_cast<float*>(smraw + MoePreDnSmem::HDR_BYTES);

#pragma unroll
  for (int g = 0; g < G_MAX; ++g) {
    if (8 * g >= rows) break;
    {
      float* zA = zs + (2 * c2_lane) * kZsLin;
      float* zB = zA + kZsLin;
      zA[zrow] = facc[g][0] * usr0;
      zB[zrow] = facc[g][1] * usr0;
      zA[zrow + 8] = facc[g][2] * usr1;
      zB[zrow + 8] = facc[g][3] * usr1;
    }
    __syncthreads();
    if (8 * g + warp < rows) {
      const int64_t yp = int64_t(first) + 8 * g + warp;
      const float4 q4 = *reinterpret_cast<const float4*>(zs + warp * kZsLin + 4 * lane);
      float v[4] = {q4.x, q4.y, q4.z, q4.w};
      if (rot_out > 1) fwht4x32(v, lane, rot_out);
      float m = 0.0f, nf = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = (rot_out > 1) ? flip_sign(v[i] * rso, nb_s >> i) : v[i];
        m = fmaxf(m, fabsf(v[i]));
        nf += v[i] * 0.0f;
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        nf += __shfl_xor_sync(0xffffffffu, nf, d);
      }
      const float qs = m > 1e-33f ? 32767.0f / m : 0.0f;
      int q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) q[i] = max(-32767, min(32767, __float2int_rn(v[i] * qs)));
      const int col_rel = 128 * (blk128 - p.blk0_128) + 4 * lane;
      *reinterpret_cast<uint2*>(p.y + yp * p.yrows + col_rel) =
          make_uint2((uint32_t(q[0]) & 0xFFFFu) | (uint32_t(q[1]) << 16),
                     (uint32_t(q[2]) & 0xFFFFu) | (uint32_t(q[3]) << 16));
      if (lane == 0) p.yscale[yp * (p.D >> 7) + blk128] = m / 32767.0f + nf;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kThreads, 2) moe_pre_dn_tr64_128_kernel(const MoePreParams p) {
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + MoePreDnSmem::HDR_BYTES));
  const int NB = p.nblk_128;
  const int NT = p.hdr[1];
  const int U = NT * NB;
  if (U <= 0) return;

  const int Gx = int(gridDim.x);
  int u = (Gx % 2 == 0) ? ((int(blockIdx.x) & 1) * (Gx >> 1) + (int(blockIdx.x) >> 1)) : int(blockIdx.x);
  int* s_u = reinterpret_cast<int*>(smraw) + 64;
  for (bool first_iter = true;; first_iter = false) {
    if (!first_iter) {
      if (U <= Gx) break;
      __syncthreads();
      if (threadIdx.x == 0) *s_u = Gx + atomicAdd(p.qcnt, 1);
      __syncthreads();
      u = *s_u;
    }
    if (u >= U) break;
    const int blk128 = p.blk0_128 + (u % NB);
    const int4 tile = p.tiles[u / NB];
    const int g_req = (tile.z + 7) >> 3;
    if (g_req <= 1) moe_pre_dn_unit<1>(p, smraw, sm, tile, blk128);
    else if (g_req <= 4) moe_pre_dn_unit<4>(p, smraw, sm, tile, blk128);
    else moe_pre_dn_unit<8>(p, smraw, sm, tile, blk128);
  }
}

// ---- MoE Prefill Prep (TR=64 routing + input rotation + block-128 A8), Wide Quant, & Combine
struct MoePrePrepParams {
  const __nv_bfloat16* x;
  const int* ids;
  const int* emap;
  const uint32_t* gsign;
  int* hdr;
  int4* tiles;
  int* sorted;
  int* slot_of;
  float* xs;
  int* xsum;
  int8_t* xq;
  int M, T, D, E, Kl, rot, vec;
  float rscale;
};

__device__ __forceinline__ void block_scan_t3(int v, int& before, int& total, int* wsum) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  int x = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += u;
  }
  if (lane == 31) wsum[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int wx = lane < warps ? wsum[lane] : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, wx, d);
      if (lane >= d) wx += u;
    }
    wsum[lane] = wx;
  }
  __syncthreads();
  before = x - v + (warp > 0 ? wsum[warp - 1] : 0);
  total = wsum[warps - 1];
  __syncthreads();
}

__global__ void __launch_bounds__(1024) moe_pre_prep_tr64_kernel(const MoePrePrepParams p) {
  extern __shared__ __align__(16) int sm[];
  if (int(blockIdx.x) == p.M) {
    constexpr int TR = 64;
    const int Kl = p.Kl, E = p.E, MT = p.M * p.T, BD = blockDim.x, tid = threadIdx.x;
    int* cnt = sm;
    int* rbeg = sm + Kl;
    int* wsum = sm + 2 * Kl;
    for (int e = tid; e < Kl; e += BD) cnt[e] = 0;
    for (int i = tid; i < kHdrWords - kHdrQueueBase; i += BD) p.hdr[kHdrQueueBase + i] = 0;
    __syncthreads();
    for (int a = tid; a < MT; a += BD) {
      const int id = p.ids[a];
      const int e = (id >= 0 && id < E) ? p.emap[id] : -1;
      if (e >= 0 && e < Kl) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    const int per = (Kl + BD - 1) / BD;
    const int e0 = min(Kl, tid * per), e1 = min(Kl, e0 + per);
    int rows = 0;
    for (int e = e0; e < e1; ++e) rows += cnt[e];
    int rbefore, rtotal;
    block_scan_t3(rows, rbefore, rtotal, wsum);
    int r = rbefore, nt = 0;
    for (int e = e0; e < e1; ++e) {
      rbeg[e] = r;
      int n = cnt[e];
      while (n > 0) {
        const int take = min(n, TR);
        ++nt;
        r += take;
        n -= take;
      }
    }
    int tbefore, ttotal;
    block_scan_t3(nt, tbefore, ttotal, wsum);
    if (tid == 0) {
      p.hdr[0] = rtotal;
      p.hdr[1] = ttotal;
    }
    int t = tbefore;
    for (int e = e0; e < e1; ++e) {
      int n = cnt[e], rr = rbeg[e];
      while (n > 0) {
        const int take = min(n, TR);
        p.tiles[t] = make_int4(e, rr, take, 0);
        ++t;
        rr += take;
        n -= take;
      }
      cnt[e] = rbeg[e];
    }
    __syncthreads();
    for (int a = tid; a < MT; a += BD) {
      const int id = p.ids[a];
      const int e = (id >= 0 && id < E) ? p.emap[id] : -1;
      int pos = -1;
      if (e >= 0 && e < Kl) {
        pos = atomicAdd(&cnt[e], 1);
        p.sorted[pos] = a;
      }
      p.slot_of[a] = pos;
    }
    return;
  }

  // Input rotation + block-128 A8 for token blockIdx.x
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
  const int tok = int(blockIdx.x), D = p.D, nb = D >> 7, b_rot = p.rot;
  const __nv_bfloat16* row = p.x + int64_t(tok) * D;
  int8_t* xq_tok = p.xq + int64_t(tok) * D;
  float* xs_tok = p.xs + int64_t(tok) * nb;
  int* xsum_tok = p.xsum + int64_t(tok) * nb;

  if (b_rot <= 128) {
    for (int blk = warp; blk < nb; blk += warps) {
      const int col = 128 * blk + 4 * lane;
      float v[4];
      load_in4_signed(row, col, p.gsign, b_rot, true, p.vec != 0, v);
      if (b_rot > 1) {
        fwht4x32(v, lane, b_rot);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= p.rscale;
      }
      warp_quant_block128(v, lane, xq_tok + 128 * blk, xs_tok + blk, xsum_tok + blk);
    }
    return;
  }

  float* fsm = reinterpret_cast<float*>(sm);
  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    float v[4];
    load_in4_signed(row, col, p.gsign, b_rot, true, p.vec != 0, v);
    fwht4x32(v, lane, 128);
    *reinterpret_cast<float4*>(fsm + col) = make_float4(v[0], v[1], v[2], v[3]);
  }
  __syncthreads();
  const int BD = blockDim.x;
  for (int h = 128; h < b_rot; h <<= 1) {
    for (int i = tid; i < D / 2; i += BD) {
      const int j = (i / h) * 2 * h + (i % h);
      const float a = fsm[j], c = fsm[j + h];
      fsm[j] = a + c;
      fsm[j + h] = a - c;
    }
    __syncthreads();
  }
  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    const float4 f = *reinterpret_cast<const float4*>(fsm + col);
    float v[4] = {f.x * p.rscale, f.y * p.rscale, f.z * p.rscale, f.w * p.rscale};
    warp_quant_block128(v, lane, xq_tok + 128 * blk, xs_tok + blk, xsum_tok + blk);
  }
}

__global__ void __launch_bounds__(1024) moe_pre_quant_wide_kernel(const int* __restrict__ hdr,
                                                                  const float* __restrict__ ar,
                                                                  int8_t* __restrict__ aq, float* __restrict__ as,
                                                                  int* __restrict__ asum, int I, int dn_rot_in) {
  extern __shared__ __align__(16) float qav[];
  const int pos = int(blockIdx.x);
  if (pos >= hdr[0]) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5, BD = blockDim.x;
  const int nb = I >> 7;
  const float* row = ar + int64_t(pos) * I;
  const bool wide = dn_rot_in > 128;
  float pre = 1.0f;
  if (wide) {
    for (int i = tid; i < I; i += BD) qav[i] = row[i];
    __syncthreads();
    for (int h = 128; h < dn_rot_in; h <<= 1) {
      for (int i = tid; i < I / 2; i += BD) {
        const int j = (i / h) * 2 * h + (i % h);
        const float a = qav[j], c = qav[j + h];
        qav[j] = a + c;
        qav[j + h] = a - c;
      }
      __syncthreads();
    }
    pre = dscale(dn_rot_in);
  }
  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    const float4 f = wide ? *reinterpret_cast<const float4*>(qav + col) : *reinterpret_cast<const float4*>(row + col);
    float v[4] = {f.x * pre, f.y * pre, f.z * pre, f.w * pre};
    warp_quant_block128(v, lane, aq + int64_t(pos) * I + 128 * blk, as + int64_t(pos) * nb + blk,
                        asum + int64_t(pos) * nb + blk);
  }
}

__global__ void __launch_bounds__(256) moe_pre_combine_kernel(const int16_t* __restrict__ y,
                                                              const float* __restrict__ yscale,
                                                              const int* __restrict__ slot_of,
                                                              const float* __restrict__ w, int T, int D, int row0,
                                                              int rows, int ystride, __nv_bfloat16* __restrict__ out,
                                                              int vec) {
  __shared__ int sslot[kMaxTopK];
  __shared__ float sw[kMaxTopK];
  const int m = int(blockIdx.x), tid = threadIdx.x;
  if (tid < T) {
    sslot[tid] = slot_of[m * T + tid];
    sw[tid] = w[m * T + tid];
  }
  __syncthreads();
  const int nb = D >> 7, b0 = row0 >> 7;
  const int vper = (rows / 8 + int(gridDim.y) - 1) / int(gridDim.y);
  const int v1 = min(rows / 8, (int(blockIdx.y) + 1) * vper);
  for (int v = int(blockIdx.y) * vper + tid; v < v1; v += blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < T; ++k) {
      const int s = sslot[k];
      if (s < 0) continue;
      const uint4 q = *reinterpret_cast<const uint4*>(y + int64_t(s) * ystride + 8 * v);
      const float sc = sw[k] * yscale[int64_t(s) * nb + b0 + (v >> 4)];
      const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] = fmaf(sc, float(int(u[i] << 16) >> 16), acc[2 * i]);
        acc[2 * i + 1] = fmaf(sc, float(int(u[i]) >> 16), acc[2 * i + 1]);
      }
    }
    __nv_bfloat16* o = out + int64_t(m) * D + row0 + 8 * v;
    if (vec) {
      uint32_t r[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        r[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16(acc[2 * i]))) |
               (uint32_t(__bfloat16_as_ushort(__float2bfloat16(acc[2 * i + 1]))) << 16);
      *reinterpret_cast<uint4*>(o) = make_uint4(r[0], r[1], r[2], r[3]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16(acc[i]);
    }
  }
}

// Standalone fused TR=64 GU + SwiGLU + block-128 A8 for shared-MLP prefill (M > 32, zero BF16 intermediate!).
// Grid: (H / 128) * ceil(M / 64), 256 threads, OCC=2.
__global__ void __launch_bounds__(kThreads, 2) shared_gu_prefill_tr64_kernel(
    const void* __restrict__ gu_streams, const float* __restrict__ gu_srow, const uint32_t* __restrict__ gu_out_signs,
    const uint32_t* __restrict__ dn_sign_in, const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const int* __restrict__ xsum, int8_t* __restrict__ aq_out, float* __restrict__ as_out, int* __restrict__ asum_out,
    float* __restrict__ ar_out, int M, int D, int H, int gu_code, int gu_rot_out, int dn_rot_in, int fuse_quant,
    float gu_unit, float limit) {
  extern __shared__ __align__(16) unsigned char smraw[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smraw + MoePreGuSmem::HDR_BYTES));
  const int n_tiles = H >> 7;
  const int m_tiles = (M + 63) / 64;
  if (int(blockIdx.x) >= n_tiles * m_tiles) return;
  int hblk = 0, mblk = 0;
  raster2_2d<8>(int(blockIdx.x), n_tiles, m_tiles, hblk, mblk);
  const int m0 = mblk * 64;
  const int rows = min(64, M - m0);
  if (rows <= 0) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nb_K = D >> 7;
  const int g_req = (rows + 7) >> 3;
  int* row_idx = reinterpret_cast<int*>(smraw);
  if (tid < 64) row_idx[tid] = m0 + (tid < rows ? tid : 0);
  __syncthreads();

  const int r_a = tid >> 2, c_a = tid & 3;
  const char* a_src = reinterpret_cast<const char*>(xq) + int64_t(row_idx[r_a]) * D + c_a * 16;
  const uint32_t a_dst = sm + uint32_t(r_a * 64 + ((c_a ^ ((r_a >> 1) & 3)) * 16));

  // Reuse MoePreParams adapter so packed j=0-then-j=1 K-loop is shared with zero code duplication!
  MoePreParams mp{};
  mp.oscale = xs;
  mp.osum = xsum;
  mp.D = D;
  mp.I = H;

  float facc[2][8][4];
  if (gu_code == kPlain8CodeId) {
    // Row-major plain8 [2*H, D] j=0-then-j=1 (NST_P8=2, fits inside 42 KiB SMEM).
    constexpr uint32_t AST = MoePreGuSmem::AST;
    constexpr uint32_t META_OFF = AST;
    constexpr uint32_t W_OFF = AST + MoePreGuSmem::META;
    constexpr uint32_t STG = W_OFF + 256u * 64u;
    constexpr uint32_t J_OFF = 8192u;
    constexpr uint32_t kBiasBits = 0x4B400000u;
    constexpr float kBiasF = 12582912.0f;

    const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3, c2_lane = lane & 3;
    const int r_sub = tid >> 2, c = tid & 3;
    const char* wb = reinterpret_cast<const char*>(gu_streams);
    const char* w_g0 = wb + int64_t(128 * hblk + r_sub) * D + c * 16;
    const char* w_g1 = wb + int64_t(128 * hblk + r_sub + 64) * D + c * 16;
    const char* w_u0 = wb + int64_t(H + 128 * hblk + r_sub) * D + c * 16;
    const char* w_u1 = wb + int64_t(H + 128 * hblk + r_sub + 64) * D + c * 16;
    const uint32_t wd0 = sm + W_OFF + uint32_t(r_sub * 64 + ((c ^ ((r_sub >> 1) & 3)) * 16));
    const uint32_t wd1 = sm + W_OFF + uint32_t((r_sub + 64) * 64 + ((c ^ (((r_sub + 64) >> 1) & 3)) * 16));
    const int meta_row = (tid < 64) ? row_idx[tid] : 0;
    const float* os_row = xs + int64_t(meta_row) * nb_K;
    const int* om_row = xsum + int64_t(meta_row) * nb_K;

    const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
    const uint32_t wa0 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((lane >> 4) ^ w_swz) * 16));
    const uint32_t wa1 = sm + W_OFF + uint32_t((16 * warp + wr_loc) * 64 + (((2 + (lane >> 4)) ^ w_swz) * 16));
    const uint32_t vec0 = uint32_t((lv ^ swz) * 16);
    const uint32_t vec1 = uint32_t(((2 + lv) ^ swz) * 16);

    int iacc[8][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) facc[j][g][i] = 0.0f;

    auto load_half = [&](int b_cur, int slot) {
      const uint32_t off = uint32_t(slot) * STG;
      cp16_full(a_dst + off, a_src);
      a_src += 64;
      cp16_full(wd0 + off, w_g0);
      cp16_full(wd1 + off, w_g1);
      cp16_full(wd0 + J_OFF + off, w_u0);
      cp16_full(wd1 + J_OFF + off, w_u1);
      w_g0 += 64; w_g1 += 64; w_u0 += 64; w_u1 += 64;
      if (slot == 0 && tid < 64) {
        cp4_ca(sm + META_OFF + uint32_t(tid * 4), om_row + b_cur);
        cp4_ca(sm + META_OFF + 256u + uint32_t(tid * 4), os_row + b_cur);
      }
    };

    auto comp_j = [&]<int J, bool IS_FIRST>(int slot) {
      const uint32_t rd = uint32_t(slot) * STG;
      const uint32_t srd = sm + rd;
      const int* s_osum = reinterpret_cast<const int*>(smraw + MoePreGuSmem::HDR_BYTES + META_OFF);
      constexpr uint32_t JOFF = (J == 0) ? 0u : J_OFF;
      uint32_t a0[4], a1[4];
      ldm4(wa0 + JOFF + rd, a0);
      ldm4(wa1 + JOFF + rd, a1);
#pragma unroll
      for (int g = 0; g < 8; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec0, b);
        if constexpr (IS_FIRST) {
          const int r0A = 8 * g + 2 * c2_lane;
          const int r1A = r0A + 8;
          mma_u8s8_init(iacc[g], a0, b[0], b[1], kBiasBits - (uint32_t(s_osum[r0A]) << 7),
                        kBiasBits - (uint32_t(s_osum[r0A + 1]) << 7));
          mma_u8s8_init(iacc[g + 1], a0, b[2], b[3], kBiasBits - (uint32_t(s_osum[r1A]) << 7),
                        kBiasBits - (uint32_t(s_osum[r1A + 1]) << 7));
        } else {
          mma_u8s8(iacc[g], a0, b[0], b[1]);
          mma_u8s8(iacc[g + 1], a0, b[2], b[3]);
        }
      }
#pragma unroll
      for (int g = 0; g < 8; g += 2) {
        if (g >= g_req) break;
        uint32_t b[4];
        ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec1, b);
        mma_u8s8(iacc[g], a1, b[0], b[1]);
        mma_u8s8(iacc[g + 1], a1, b[2], b[3]);
      }
    };

    for (int b = 0; b < nb_K; ++b) {
      load_half(b, 0);
      load_half(b, 1);
      cp_commit();
      cp_wait<0>();
      __syncthreads();
      const float* s_oscale = reinterpret_cast<const float*>(smraw + MoePreGuSmem::HDR_BYTES + META_OFF + 256u);
      comp_j.template operator()<0, true>(0);
      comp_j.template operator()<0, false>(1);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g >= g_req) break;
        const float2 sc = *reinterpret_cast<const float2*>(s_oscale + 8 * g + 2 * c2_lane);
        facc[0][g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[0][g][0]);
        facc[0][g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[0][g][1]);
        facc[0][g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[0][g][2]);
        facc[0][g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[0][g][3]);
      }
      comp_j.template operator()<1, true>(0);
      comp_j.template operator()<1, false>(1);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        if (g >= g_req) break;
        const float2 sc = *reinterpret_cast<const float2*>(s_oscale + 8 * g + 2 * c2_lane);
        facc[1][g][0] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][0])), kBiasF), sc.x, facc[1][g][0]);
        facc[1][g][1] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][1])), kBiasF), sc.y, facc[1][g][1]);
        facc[1][g][2] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][2])), kBiasF), sc.x, facc[1][g][2]);
        facc[1][g][3] = fmaf(__fsub_rn(__uint_as_float(uint32_t(iacc[g][3])), kBiasF), sc.y, facc[1][g][3]);
      }
      __syncthreads();
    }
  } else {
    const int W = code_words(gu_code);
    const int NT_mat = (2 * H) >> 4;
    const int i_tiles = H >> 4;
    const int WVEC = 16 * W;
    const char* wbase = reinterpret_cast<const char*>(gu_streams);
    const int64_t w_adv = int64_t(4) * NT_mat * W * 4;
    const uint32_t div_hw = kDivHalfW[gu_code];
    auto make_wsrc = [&](int wv) -> const char* {
      const int kh = int((uint32_t(wv >> 2) * div_hw) >> 16);
      const int kt_loc = kh >> 1;
      const int half = kh & 1;
      const int iv = wv - kh * (2 * W);
      const int nt0 = half * i_tiles + 8 * hblk;
      return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
    };
    const char* w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
    const char* w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;
    const char* w_src2 = (tid + 512 < WVEC) ? make_wsrc(tid + 512) : wbase;

    PackedSetup pst{};
    init_packed_setup(pst, gu_code, lane, sm + MoePreGuSmem::AST + MoePreGuSmem::META + uint32_t(warp * 4 * W));
    switch (gu_code) {
      case 0:  moe_pre_gu_packed_j01_kloop<0,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 1:  moe_pre_gu_packed_j01_kloop<1,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 2:  moe_pre_gu_packed_j01_kloop<2,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 3:  moe_pre_gu_packed_j01_kloop<3,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 4:  moe_pre_gu_packed_j01_kloop<4,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 5:  moe_pre_gu_packed_j01_kloop<5,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 6:  moe_pre_gu_packed_j01_kloop<6,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 7:  moe_pre_gu_packed_j01_kloop<7,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 8:  moe_pre_gu_packed_j01_kloop<8,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 9:  moe_pre_gu_packed_j01_kloop<9,  8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 10: moe_pre_gu_packed_j01_kloop<10, 8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 11: moe_pre_gu_packed_j01_kloop<11, 8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 12: moe_pre_gu_packed_j01_kloop<12, 8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      case 13: moe_pre_gu_packed_j01_kloop<13, 8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
      default: moe_pre_gu_packed_j01_kloop<14, 8>(mp, smraw, sm, pst, a_src, a_dst, w_src0, w_src1, w_src2, w_adv, row_idx, nb_K, g_req, facc); break;
    }
  }
  cp_wait<0>();
  __syncthreads();

  const int rq = lane >> 2, c2_lane = lane & 3;
  float usr[2][2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int g0 = (j ? H : 0) + 128 * hblk + 16 * warp + rq;
    usr[j][0] = gu_unit * __ldg(gu_srow + g0);
    usr[j][1] = gu_unit * __ldg(gu_srow + g0 + 8);
  }
  const float rso = dscale(gu_rot_out);
  const int rin = min(128, dn_rot_in);
  const float rsi = (dn_rot_in <= 128) ? dscale(rin) : 1.0f;
  const uint32_t ng = (gu_rot_out > 1) ? sign_nib(gu_out_signs, 128 * hblk + 4 * lane) : 0u;
  const uint32_t nu = (gu_rot_out > 1) ? sign_nib(gu_out_signs, H + 128 * hblk + 4 * lane) : 0u;
  const uint32_t nd = (dn_rot_in > 1) ? sign_nib(dn_sign_in, 128 * hblk + 4 * lane) : 0u;
  float* zs = reinterpret_cast<float*>(smraw + MoePreGuSmem::HDR_BYTES);

#pragma unroll
  for (int g = 0; g < 8; ++g) {
    if (8 * g >= rows) break;
    {
      float* zA = zs + (2 * c2_lane) * kZsGu;
      float* zB = zA + kZsGu;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int zr = 128 * j + 16 * warp + rq;
        zA[zr] = facc[j][g][0] * usr[j][0];
        zB[zr] = facc[j][g][1] * usr[j][0];
        zA[zr + 8] = facc[j][g][2] * usr[j][1];
        zB[zr + 8] = facc[j][g][3] * usr[j][1];
      }
    }
    __syncthreads();
    if (8 * g + warp < rows) {
      const int64_t m = int64_t(m0) + 8 * g + warp;
      const float* zt = zs + warp * kZsGu + 4 * lane;
      const float4 gq = *reinterpret_cast<const float4*>(zt);
      const float4 uq = *reinterpret_cast<const float4*>(zt + 128);
      float gv[4] = {gq.x, gq.y, gq.z, gq.w}, uv[4] = {uq.x, uq.y, uq.z, uq.w};
      if (gu_rot_out > 1) {
        fwht4x32(gv, lane, gu_rot_out);
        fwht4x32(uv, lane, gu_rot_out);
      }
      float av[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float gg = (gu_rot_out > 1) ? flip_sign(gv[i] * rso, ng >> i) : gv[i];
        float uu = (gu_rot_out > 1) ? flip_sign(uv[i] * rso, nu >> i) : uv[i];
        if (limit > 0.0f) {
          if (gg > limit) gg = limit;
          if (uu < -limit) uu = -limit;
          if (uu > limit) uu = limit;
        }
        av[i] = (dn_rot_in > 1) ? flip_sign((gg / (1.0f + expf(-gg))) * uu, nd >> i)
                                : ((gg / (1.0f + expf(-gg))) * uu);
      }
      if (rin > 1) fwht4x32(av, lane, rin);
#pragma unroll
      for (int i = 0; i < 4; ++i) av[i] *= rsi;
      if (fuse_quant) {
        const int nb_h = H >> 7;
        warp_quant_block128(av, lane, aq_out + m * H + 128 * hblk, as_out + m * nb_h + hblk,
                            asum_out + m * nb_h + hblk);
      } else {
        *reinterpret_cast<float4*>(ar_out + m * H + 128 * hblk + 4 * lane) =
            make_float4(av[0], av[1], av[2], av[3]);
      }
    }
    __syncthreads();
  }
}

// Helper: choose balanced split_k maximizing SM fill without redundant splits.
int choose_balanced_split(int base_units, int nb_K, int target_ctas, int max_s, int min_blks_per_split) {
  if (base_units >= target_ctas || nb_K < 2 * min_blks_per_split) return 1;
  const int max_s_k = nb_K / min_blks_per_split;
  const int want_s = std::max(1, target_ctas / std::max(1, base_units));
  int s = std::min({want_s, max_s_k, max_s});
  // Avoid increasing split count if ceil(nb_K / s) does not decrease (saves split-K traffic).
  while (s > 1 && ((nb_K + s - 1) / s) == ((nb_K + s - 2) / (s - 1))) --s;
  return std::max(1, s);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_woa_dec_packed(const WoaDecodeParams& p, dim3 grid, cudaStream_t st) {
  const int smem = WoaDecSmem<TR, NST, false>::smem_bytes(code_words(p.code_id));
  set_smem_once_t3<grouped_woa_decode_packed_kernel<TR, NST, G_TOK, OCC>>(smem);
  grouped_woa_decode_packed_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(p);
}

template <int CODE, int TR, int NST, int G_TOK, int OCC>
void launch_woa_dec_packed_sm_single(const WoaDecodeParams& p, dim3 grid, cudaStream_t st) {
  constexpr int smem = WoaDecSmem<TR, NST, false>::smem_bytes(T3CodeTraits<CODE>::W);
  set_smem_once_t3<grouped_woa_decode_packed_sm_single_kernel<CODE, TR, NST, G_TOK, OCC>>(smem);
  grouped_woa_decode_packed_sm_single_kernel<CODE, TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(p);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_woa_dec_packed_sm_generic(const WoaDecodeParams& p, dim3 grid, cudaStream_t st) {
  const int smem = WoaDecSmem<TR, NST, false>::smem_bytes(code_words(p.code_id));
  set_smem_once_t3<grouped_woa_decode_packed_sm_generic_kernel<TR, NST, G_TOK, OCC>>(smem);
  grouped_woa_decode_packed_sm_generic_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(p);
}

void dispatch_woa_dec_packed_sm(const WoaDecodeParams& wp, int tr, dim3 grid, cudaStream_t st) {
  const int code = wp.code_id;
  if (code == 11) {
    if (tr == 8) launch_woa_dec_packed_sm_single<11, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_dec_packed_sm_single<11, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_dec_packed_sm_single<11, 32, kNstPrefill, 4, 2>(wp, grid, st);
  } else if (code == 12) {
    if (tr == 8) launch_woa_dec_packed_sm_single<12, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_dec_packed_sm_single<12, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_dec_packed_sm_single<12, 32, kNstPrefill, 4, 2>(wp, grid, st);
  } else if (code == 13) {
    if (tr == 8) launch_woa_dec_packed_sm_single<13, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_dec_packed_sm_single<13, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_dec_packed_sm_single<13, 32, kNstPrefill, 4, 2>(wp, grid, st);
  } else if (code == 14) {
    if (tr == 8) launch_woa_dec_packed_sm_single<14, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_dec_packed_sm_single<14, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_dec_packed_sm_single<14, 32, kNstPrefill, 4, 2>(wp, grid, st);
  } else {
    if (tr == 8) launch_woa_dec_packed_sm_generic<8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_dec_packed_sm_generic<16, kNstPrefill, 2, 2>(wp, grid, st);
    else launch_woa_dec_packed_sm_generic<32, kNstPrefill, 4, 2>(wp, grid, st);
  }
}

template <int CODE, int TR, int NST, int G_TOK, int OCC>
void launch_woa_preq_packed_sm_single(const WoaDecodeParams& p, dim3 grid, cudaStream_t st) {
  constexpr int smem = WoaPreqSmem<TR, NST, false>::smem_bytes(T3CodeTraits<CODE>::W);
  set_smem_once_t3<grouped_woa_preq_packed_sm_single_kernel<CODE, TR, NST, G_TOK, OCC>>(smem);
  grouped_woa_preq_packed_sm_single_kernel<CODE, TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(p);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_woa_preq_packed_sm_generic(const WoaDecodeParams& p, dim3 grid, cudaStream_t st) {
  const int smem = WoaPreqSmem<TR, NST, false>::smem_bytes(code_words(p.code_id));
  set_smem_once_t3<grouped_woa_preq_packed_sm_generic_kernel<TR, NST, G_TOK, OCC>>(smem);
  grouped_woa_preq_packed_sm_generic_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(p);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_woa_preq_plain8(const WoaDecodeParams& p, dim3 grid, cudaStream_t st) {
  constexpr int smem = WoaPreqSmem<TR, NST, true>::smem_bytes(0);
  set_smem_once_t3<grouped_woa_preq_plain8_kernel<TR, NST, G_TOK, OCC>>(smem);
  grouped_woa_preq_plain8_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(p);
}

void dispatch_woa_preq_packed_sm(const WoaDecodeParams& wp, int tr, dim3 grid, cudaStream_t st) {
  const int code = wp.code_id;
  if (code == 11) {
    if (tr == 8) launch_woa_preq_packed_sm_single<11, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_preq_packed_sm_single<11, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_preq_packed_sm_single<11, 32, kNstPrefill, 4, 3>(wp, grid, st);
  } else if (code == 12) {
    if (tr == 8) launch_woa_preq_packed_sm_single<12, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_preq_packed_sm_single<12, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_preq_packed_sm_single<12, 32, kNstPrefill, 4, 3>(wp, grid, st);
  } else if (code == 13) {
    if (tr == 8) launch_woa_preq_packed_sm_single<13, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_preq_packed_sm_single<13, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_preq_packed_sm_single<13, 32, kNstPrefill, 4, 3>(wp, grid, st);
  } else if (code == 14) {
    if (tr == 8) launch_woa_preq_packed_sm_single<14, 8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_preq_packed_sm_single<14, 16, kNstPrefill, 2, 3>(wp, grid, st);
    else launch_woa_preq_packed_sm_single<14, 32, kNstPrefill, 4, 3>(wp, grid, st);
  } else {
    if (tr == 8) launch_woa_preq_packed_sm_generic<8, kNstDecode, 1, 3>(wp, grid, st);
    else if (tr == 16) launch_woa_preq_packed_sm_generic<16, kNstPrefill, 2, 2>(wp, grid, st);
    else launch_woa_preq_packed_sm_generic<32, kNstPrefill, 4, 2>(wp, grid, st);
  }
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_woa_dec_plain8(const WoaDecodeParams& p, dim3 grid, cudaStream_t st) {
  constexpr int smem = WoaDecSmem<TR, NST, true>::smem_bytes(0);
  set_smem_once_t3<grouped_woa_decode_plain8_kernel<TR, NST, G_TOK, OCC>>(smem);
  grouped_woa_decode_plain8_kernel<TR, NST, G_TOK, OCC><<<grid, kThreads, smem, st>>>(p);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_shared_noncoop_plain8(SharedMlpParams& sp, int sms, cudaStream_t st) {
  constexpr int smem = SharedPlain8ExtSmem<TR, NST>::SMEM;
  set_smem_once_t3<shared_plain8_ext_kernel<TR, NST, G_TOK, OCC>>(smem);
  const int nb_D = sp.D >> 7;
  const int nb_H = sp.H >> 7;
  const int nb_gu = 2 * nb_H;
  const int g_req = (sp.M + 7) >> 3;

  // Strict 1-wave dispatch (<= sms CTAs -> zero 2nd-CTA wave imbalance) + prefer exact K-divisor (S_gu=5 for nb_D=40).
  const int max_s_gu_1w = std::max(1, std::min({sms / std::max(1, nb_gu), std::max(1, nb_D / 4), kSharedMaxSplitGu}));
  int s_gu = max_s_gu_1w;
  if (s_gu > 1 && (nb_D % s_gu) != 0 && (nb_D % (s_gu - 1)) == 0 && nb_gu * (s_gu - 1) >= (sms * 2) / 3) {
    s_gu = max_s_gu_1w - 1;
  }
  if (const char* env_sgu = std::getenv("VLLM_FITQ2_SHARED_MLP_SGU"); env_sgu != nullptr && env_sgu[0] != '\0') {
    const int v = std::atoi(env_sgu);
    if (v >= 1) s_gu = std::min({v, nb_D, kSharedMaxSplitGu});
  }
  int s_dn = std::max(1, std::min({sms / std::max(1, nb_D), std::max(1, nb_H / 3), kSharedMaxSplitDn}));
  if (const char* env_sdn = std::getenv("VLLM_FITQ2_SHARED_MLP_SDN"); env_sdn != nullptr && env_sdn[0] != '\0') {
    const int v = std::atoi(env_sdn);
    if (v >= 1) s_dn = std::min({v, nb_H, kSharedMaxSplitDn});
  }
  sp.S_gu = s_gu;
  sp.S_dn = s_dn;

  // 1. Input rotation + block-128 A8 -> L2-resident ws.xq/xs/xsum
  launch_t3_prep_a8(sp.x, sp.M, 1, sp.D, sp.gu_sign_in, 0, sp.gu_rot_in, sp.x_bf16 != 0, sp.xq, sp.xs, sp.xsum, st);

  // 2. 128-row/CTA OCC=3/4 plain8 Gate+Up Split-K GEMM -> ws.parts
  SharedPlain8ExtParams gp{};
  gp.streams = sp.gu_streams;
  gp.xq = sp.xq;
  gp.xs = sp.xs;
  gp.xsum = sp.xsum;
  gp.parts = sp.parts;
  gp.M = sp.M;
  gp.N = 2 * sp.H;
  gp.K = sp.D;
  gp.S = s_gu;
  shared_plain8_ext_kernel<TR, NST, G_TOK, OCC>
      <<<dim3(static_cast<unsigned>(nb_gu), 1u, static_cast<unsigned>(s_gu)), kThreads, smem, st>>>(gp);

  // 3. Parallel Split-K reduce + gu_rot_out + Clamped SwiGLU + dn_rot_in + A8 -> ws.aq/as/asum
  shared_gu_split_swiglu_a8_kernel<G_TOK>
      <<<dim3(static_cast<unsigned>(nb_H), static_cast<unsigned>(g_req)), kThreads, 0, st>>>(sp);

  // 4. 128-row/CTA OCC=3/4 plain8 Down Split-K GEMM -> ws.parts
  SharedPlain8ExtParams dp{};
  dp.streams = sp.dn_streams;
  dp.xq = sp.aq;
  dp.xs = sp.as;
  dp.xsum = sp.asum;
  dp.parts = sp.parts;
  dp.M = sp.M;
  dp.N = sp.D;
  dp.K = sp.H;
  dp.S = s_dn;
  shared_plain8_ext_kernel<TR, NST, G_TOK, OCC>
      <<<dim3(static_cast<unsigned>(nb_D), 1u, static_cast<unsigned>(s_dn)), kThreads, smem, st>>>(dp);

  // 5. Parallel Split-K reduce + dn_rot_out -> out
  shared_dn_split_epilogue_kernel<G_TOK>
      <<<dim3(static_cast<unsigned>(nb_D), static_cast<unsigned>(g_req)), kThreads, 0, st>>>(sp);
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_shared_coop_plain8(SharedMlpParams& sp, int sms, cudaStream_t st) {
  constexpr int smem = SharedCoopPlain8Smem<TR, NST>::SMEM;
  auto* fn = shared_mlp_coop_plain8_kernel<TR, NST, G_TOK, OCC>;
  const int bps = std::max(1, coop_max_bps_t3<shared_mlp_coop_plain8_kernel<TR, NST, G_TOK, OCC>>(kThreads, smem));
  const int max_coop = bps * sms;
  const int nb_D = sp.D >> 7;
  const int nb_H = sp.H >> 7;
  // Cap strictly to <= sms (1 CTA/SM, e.g. D=5120, H=1152 on 124-SM GPU 0 -> S_gu=13 (117 CTAs),
  // S_dn=3 (120 CTAs), grid=120 <= 124) eliminating the 126-CTA / 124-SM straggler tail wave before grid.sync().
  const int max_s_gu_sms = std::max(1, sms / std::max(1, nb_H));
  const int min_blks_gu = (nb_D >= 6) ? 3 : 2;
  const int max_s_gu_k = std::max(1, nb_D / min_blks_gu);
  sp.S_gu = std::max(1, std::min({max_s_gu_sms, max_s_gu_k, kSharedMaxSplitGu}));

  const int max_s_dn_sms = std::max(1, sms / std::max(1, nb_D));
  const int min_blks_dn = (nb_H >= 6) ? 3 : 2;
  const int max_s_dn_k = std::max(1, nb_H / min_blks_dn);
  sp.S_dn = std::max(1, std::min({max_s_dn_sms, max_s_dn_k, kSharedMaxSplitDn}));

  const int grid = std::max(1, std::min({sms, max_coop, std::max(nb_H * sp.S_gu, nb_D * sp.S_dn)}));
  void* kargs[] = {&sp};
  C10_CUDA_CHECK(
      cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(fn), dim3(static_cast<unsigned>(grid)),
                                  dim3(static_cast<unsigned>(kThreads)), kargs, static_cast<size_t>(smem), st));
}

template <int TR, int NST, int G_TOK, int OCC>
void launch_shared_coop(SharedMlpParams& sp, int sms, int max_w, bool has_p8_gu, cudaStream_t st) {
  const int smem = SharedCoopSmem<TR, NST>::smem_bytes(max_w, has_p8_gu);
  auto* fn = shared_mlp_coop_kernel<TR, NST, G_TOK, OCC>;
  const int bps = std::max(1, coop_max_bps_t3<shared_mlp_coop_kernel<TR, NST, G_TOK, OCC>>(kThreads, smem));
  const int max_coop = bps * sms;
  const int nb_D = sp.D >> 7;
  const int nb_H = sp.H >> 7;
  sp.S_gu = choose_balanced_split(nb_H, nb_D, max_coop, kSharedMaxSplitGu, 2);
  sp.S_dn = choose_balanced_split(nb_D, nb_H, max_coop, kSharedMaxSplitDn, 2);
  const int grid = std::max(1, std::min(max_coop, std::max(nb_H * sp.S_gu, nb_D * sp.S_dn)));
  void* kargs[] = {&sp};
  C10_CUDA_CHECK(
      cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(fn), dim3(static_cast<unsigned>(grid)),
                                  dim3(static_cast<unsigned>(kThreads)), kargs, static_cast<size_t>(smem), st));
}

}  // namespace
}  // namespace fitq2

// ============================================================================
// EXPORTED TORCH OPS (extern linkage for csrc_v2/module_v2.cpp)
// ============================================================================

int64_t fitq2_grouped_woa_workspace_size(int64_t max_rows, int64_t groups, int64_t n_group, int64_t k) {
  return fitq2::make_woa_layout(max_rows, groups, n_group, k).words + 4;
}

void fitq2_grouped_woa_a8_ex(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                             const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                             int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out,
                             at::Tensor& ws, int64_t layout) {
  TORCH_CHECK(layout == 0 || layout == 1, "_fitq2_C: grouped_woa bad layout ", layout);
  TORCH_CHECK(code_id >= 0 && code_id < fitq2::kNumCodes, "_fitq2_C: bad code_id ", code_id);
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() &&
                  (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat) &&
                  (x.dim() == 2 || x.dim() == 3),
              "_fitq2_C: grouped_woa x must be contiguous CUDA bf16/fp32 [M, G, K] or [M, G*K]");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat) &&
                  (out.dim() == 2 || out.dim() == 3),
              "_fitq2_C: grouped_woa out must be contiguous CUDA bf16/fp32 [M, G, N_g] or [M, G*N_g]");
  TORCH_CHECK(s_row.is_cuda() && s_row.is_contiguous() && s_row.scalar_type() == at::kFloat && s_row.dim() == 2,
              "_fitq2_C: grouped_woa s_row must be contiguous CUDA fp32 [G, N_g]");
  fitq2::check_same_dev_t3(x, out, "out");
  fitq2::check_same_dev_t3(x, s_row, "s_row");

  const int64_t M = x.size(0);
  const int64_t G = s_row.size(0);
  const int64_t N_g = s_row.size(1);
  const int64_t K = (x.dim() == 3) ? x.size(2) : (x.size(1) / G);
  if (x.dim() == 3) {
    TORCH_CHECK(x.size(1) == G, "_fitq2_C: grouped_woa x.size(1) != G");
  } else {
    TORCH_CHECK(x.size(1) == G * K, "_fitq2_C: grouped_woa x.size(1) must be divisible by G");
  }
  TORCH_CHECK(out.size(0) == M && out.numel() == M * G * N_g, "_fitq2_C: grouped_woa out shape mismatch");
  TORCH_CHECK(G >= 1 && N_g >= 128 && (N_g % 128) == 0 && K >= 128 && (K % 128) == 0,
              "_fitq2_C: grouped_woa requires G>=1 and N_g, K positive multiples of 128");
  TORCH_CHECK(a8_block_size == 128, "_fitq2_C: grouped_woa fast SM80 kernel requires a8_block_size=128");
  TORCH_CHECK(fitq2::is_pow2_i64(rot_in) && rot_in <= 4096 && (K % rot_in) == 0,
              "_fitq2_C: bad rot_in=", rot_in);
  TORCH_CHECK(fitq2::is_pow2_i64(rot_out) && rot_out <= 128 && (N_g % rot_out) == 0,
              "_fitq2_C: bad rot_out=", rot_out);
  TORCH_CHECK(static_cast<float>(centre) == fitq2::code_centre(static_cast<int>(code_id)),
              "_fitq2_C: grouped_woa requires canonical code_centre for code_id=", code_id);

  const bool is_plain8 = (code_id == fitq2::kPlain8CodeId);
  if (!is_plain8) {
    const int W = fitq2::code_words(static_cast<int>(code_id));
    TORCH_CHECK(streams.is_cuda() && streams.is_contiguous() && fitq2::is_u32_or_i32_t3(streams.scalar_type()),
                "_fitq2_C: grouped_woa packed streams must be contiguous CUDA int32/uint32");
    TORCH_CHECK(streams.numel() == G * (K / 16) * (N_g / 16) * W,
                "_fitq2_C: grouped_woa packed streams numel mismatch");
  } else {
    TORCH_CHECK(streams.is_cuda() && streams.is_contiguous() && streams.scalar_type() == at::kByte &&
                    streams.numel() == G * N_g * K,
                "_fitq2_C: grouped_woa plain8 streams must be contiguous CUDA uint8 [G, N_g, K]");
  }
  fitq2::check_same_dev_t3(x, streams, "streams");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(streams.data_ptr()) & 15u) == 0u,
              "_fitq2_C: grouped_woa streams must be 16-byte aligned");

  const uint32_t* sign_in_ptr = nullptr;
  int sign_in_stride = 0;
  if (rot_in > 1) {
    TORCH_CHECK(sign_in.is_cuda() && sign_in.is_contiguous() && fitq2::is_u32_or_i32_t3(sign_in.scalar_type()),
                "_fitq2_C: grouped_woa sign_in must be contiguous CUDA int32/uint32");
    fitq2::check_same_dev_t3(x, sign_in, "sign_in");
    const int64_t k_words = K / 32;
    if (sign_in.dim() == 2 && sign_in.size(0) == G) {
      TORCH_CHECK(sign_in.size(1) == k_words, "_fitq2_C: per-group sign_in must be [G, K/32]");
      sign_in_stride = static_cast<int>(k_words);
    } else {
      TORCH_CHECK(sign_in.numel() >= k_words, "_fitq2_C: shared sign_in must hold at least K/32 words");
      sign_in_stride = 0;
    }
    sign_in_ptr = reinterpret_cast<const uint32_t*>(sign_in.data_ptr());
  }

  const uint32_t* out_signs_ptr = nullptr;
  if (rot_out > 1) {
    TORCH_CHECK(out_signs.is_cuda() && out_signs.is_contiguous() && fitq2::is_u32_or_i32_t3(out_signs.scalar_type()) &&
                    out_signs.numel() >= G * (N_g / 32),
                "_fitq2_C: grouped_woa out_signs must hold [G, N_g/32] words");
    fitq2::check_same_dev_t3(x, out_signs, "out_signs");
    out_signs_ptr = reinterpret_cast<const uint32_t*>(out_signs.data_ptr());
  }

  if (M == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();
  const int sms = fitq2::device_sms_t3(x.get_device());
  const bool x_bf16 = (x.scalar_type() == at::kBFloat16);
  const bool out_bf16 = (out.scalar_type() == at::kBFloat16);
  const int x_vec = x_bf16 ? (((reinterpret_cast<uintptr_t>(x.data_ptr()) & 7u) == 0u) ? 1 : 0)
                           : (((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u) ? 1 : 0);
  const int out_vec = out_bf16 ? (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 7u) == 0u) ? 1 : 0)
                               : (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) ? 1 : 0);

  // Decode fast path (M <= VLLM_FITQ2_WO_A_DECODE_MAX_M [default 32], rot_in <= 128):
  // single-launch fused in-CTA A8 quant + IMMA + optional self-resetting Split-K!
  int woa_dec_max_m = 32;
  if (const char* env_max_m = std::getenv("VLLM_FITQ2_WO_A_DECODE_MAX_M"); env_max_m != nullptr && *env_max_m != '\0') {
    woa_dec_max_m = std::max(0, std::min(32, std::atoi(env_max_m)));
  }
  if (M <= woa_dec_max_m && rot_in <= 128) {
    const int tr = (M <= 8) ? 8 : (M <= 16 ? 16 : 32);
    const int n_tiles = static_cast<int>(N_g >> 7);
    const int m_tiles = static_cast<int>((M + tr - 1) / tr);
    const int base_u = static_cast<int>(G) * n_tiles * m_tiles;
    const int nb_K = static_cast<int>(K >> 7);

    // Wave E1: pre-quantized wo_a decode (t3_prep_a8 ONCE -> GEMM without 8x redundant per-CTA FWHT).
    // Eligible for plain8 AND stage_major packed (layout == 1). Active across M=1..32 (wins in CUDA-Graph
    // at M=6 [-0.063 ms/40L] and delivers 1.75x speedup at M=24 [-0.675 ms/40L]); override via VLLM_FITQ2_WOA_PREQ=0/1.
    const bool preq_eligible = (is_plain8 || layout == 1);
    bool want_preq = preq_eligible;
    if (preq_eligible) {
      if (const char* env_p = std::getenv("VLLM_FITQ2_WOA_PREQ"); env_p != nullptr && *env_p != '\0') {
        if (env_p[0] == '0' && env_p[1] == '\0') want_preq = false;
        else if (env_p[0] == '1' && env_p[1] == '\0') want_preq = true;
      }
    }
    fitq2::WoaScratchDev* wsc = preq_eligible ? fitq2::get_or_init_woa_scratch(x.get_device(), st) : nullptr;
    const bool can_scratch_a8 =
        (wsc != nullptr && (M * G * K <= fitq2::kWoaScratchMaxMGK) && (M * G * nb_K <= fitq2::kWoaScratchMaxMGBlk));
    bool use_preq = want_preq && can_scratch_a8;

    int split_k = 1;
    if (const char* env_s = std::getenv("VLLM_FITQ2_WOA_SPLIT_K"); env_s != nullptr && *env_s != '\0') {
      const int forced = std::atoi(env_s);
      if (forced >= 1) split_k = std::min({forced, nb_K, fitq2::kMaxWoaSplitK});
    } else {
      int target = 2 * sms;
      if (const char* env_t = std::getenv("VLLM_FITQ2_WOA_SPLIT_TARGET"); env_t != nullptr && *env_t != '\0') {
        target = std::max(1, std::atoi(env_t));
      }
      split_k = fitq2::choose_balanced_split(base_u, nb_K, target, fitq2::kMaxWoaSplitK, 3);
    }

    // Auto policy: parallel grouped_woa_split_epilogue_kernel (zero-alloc via wsc->ext_parts) beats
    // serial fused_merge inside 32 CTAs when M > 8 (G_TOK > 1); fused_merge stays fastest at M <= 8.
    bool want_fused_merge = !(use_preq && M > 8);
    if (const char* env_f = std::getenv("VLLM_FITQ2_WOA_FUSED_SPLITK"); env_f != nullptr && *env_f != '\0') {
      if (env_f[0] == '0' && env_f[1] == '\0') want_fused_merge = false;
      else if (env_f[0] == '1' && env_f[1] == '\0') want_fused_merge = true;
    }

    bool has_ws = false;
    int* kcnt_ptr = nullptr;
    float* parts_ptr = nullptr;
    at::Tensor ext_partials;

    if (split_k > 1 && want_fused_merge && ws.defined() && ws.numel() > 0) {
      TORCH_CHECK(ws.is_cuda() && ws.is_contiguous() && ws.scalar_type() == at::kInt,
                  "_fitq2_C: grouped_woa ws must be contiguous CUDA int32");
      fitq2::check_same_dev_t3(x, ws, "ws");
      const fitq2::WoaLayout L = fitq2::make_woa_layout(M, G, N_g, K);
      const uintptr_t raw = reinterpret_cast<uintptr_t>(ws.data_ptr<int32_t>());
      const uintptr_t base = (raw + 15) & ~uintptr_t(15);
      const int64_t skew = static_cast<int64_t>(base - raw) / 4;
      if (L.words + skew <= ws.numel()) {
        has_ws = true;
        int32_t* w32 = reinterpret_cast<int32_t*>(base);
        kcnt_ptr = w32 + L.kcnt;
        parts_ptr = reinterpret_cast<float*>(w32 + L.parts);
      }
    }
    if (split_k > 1 && !has_ws) {
      const int64_t need_floats = int64_t(split_k) * M * G * N_g;
      if (wsc != nullptr && need_floats <= fitq2::kWoaScratchMaxExtFloats) {
        parts_ptr = wsc->ext_parts;
      } else {
        const int64_t row_bytes = M * G * N_g * 4;
        const int max_s_mem =
            row_bytes > 0 ? static_cast<int>(std::min<int64_t>(fitq2::kMaxWoaSplitK, fitq2::kMaxWoaPartialBytes / row_bytes))
                          : 1;
        split_k = std::max(1, std::min(split_k, max_s_mem));
        if (split_k > 1) {
          ext_partials = at::empty({split_k, M, G, N_g}, x.options().dtype(at::kFloat));
          parts_ptr = ext_partials.data_ptr<float>();
        }
      }
    }

    int8_t* xq_ptr = nullptr;
    float* xs_ptr = nullptr;
    int* xsum_ptr = nullptr;
    at::Tensor xq_t, xs_t, xsum_t;
    if (use_preq) {
      if (can_scratch_a8) {
        xq_ptr = wsc->xq;
        xs_ptr = wsc->xs;
        xsum_ptr = wsc->xsum;
      } else {
        xq_t = at::empty({M * G, K}, x.options().dtype(at::kChar));
        xs_t = at::empty({M * G, nb_K}, x.options().dtype(at::kFloat));
        xsum_t = at::empty({M * G, nb_K}, x.options().dtype(at::kInt));
        xq_ptr = xq_t.data_ptr<int8_t>();
        xs_ptr = xs_t.data_ptr<float>();
        xsum_ptr = xsum_t.data_ptr<int>();
      }
      fitq2::launch_t3_prep_a8(x.data_ptr(), static_cast<int>(M * G), static_cast<int>(G), static_cast<int>(K),
                               sign_in_ptr, sign_in_stride, static_cast<int>(rot_in), x_bf16, xq_ptr, xs_ptr,
                               xsum_ptr, st);
    }

    fitq2::WoaDecodeParams wp{};
    wp.x = x.data_ptr();
    wp.streams = streams.data_ptr();
    wp.s_row = s_row.data_ptr<float>();
    wp.sign_in = sign_in_ptr;
    wp.out_signs = out_signs_ptr;
    wp.xq = xq_ptr;
    wp.xs = xs_ptr;
    wp.xsum = xsum_ptr;
    wp.kcnt = kcnt_ptr;
    wp.parts = parts_ptr;
    wp.out = out.data_ptr();
    wp.code_id = static_cast<int>(code_id);
    wp.M = static_cast<int>(M);
    wp.G_grp = static_cast<int>(G);
    wp.N_g = static_cast<int>(N_g);
    wp.K = static_cast<int>(K);
    wp.rot_in = static_cast<int>(rot_in);
    wp.rot_out = static_cast<int>(rot_out);
    wp.sign_in_stride = sign_in_stride;
    wp.split_k = split_k;
    wp.fused_merge = has_ws ? 1 : 0;
    wp.unit = static_cast<float>(unit);
    wp.rscale_in = fitq2::dscale(static_cast<int>(rot_in));
    wp.x_bf16 = x_bf16 ? 1 : 0;
    wp.x_vec = x_vec;
    wp.out_bf16 = out_bf16 ? 1 : 0;
    wp.out_vec = out_vec;

    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles),
                    static_cast<unsigned>(G * split_k));
    if (use_preq) {
      if (is_plain8) {
        if (tr == 8) fitq2::launch_woa_preq_plain8<8, fitq2::kNstPrefill, 1, 4>(wp, grid, st);
        else if (tr == 16) fitq2::launch_woa_preq_plain8<16, fitq2::kNstPrefill, 2, 3>(wp, grid, st);
        else fitq2::launch_woa_preq_plain8<32, fitq2::kNstPrefill, 4, 3>(wp, grid, st);
      } else {
        fitq2::dispatch_woa_preq_packed_sm(wp, tr, grid, st);
      }
    } else if (is_plain8) {
      if (tr == 8) fitq2::launch_woa_dec_plain8<8, fitq2::kNstPrefill, 1, 4>(wp, grid, st);
      else if (tr == 16) fitq2::launch_woa_dec_plain8<16, fitq2::kNstPrefill, 2, 3>(wp, grid, st);
      else fitq2::launch_woa_dec_plain8<32, fitq2::kNstPrefill, 4, 3>(wp, grid, st);
    } else if (layout == 1) {
      fitq2::dispatch_woa_dec_packed_sm(wp, tr, grid, st);
    } else {
      if (tr == 8) fitq2::launch_woa_dec_packed<8, fitq2::kNstDecode, 1, 3>(wp, grid, st);
      else if (tr == 16) fitq2::launch_woa_dec_packed<16, fitq2::kNstPrefill, 2, 2>(wp, grid, st);
      else fitq2::launch_woa_dec_packed<32, fitq2::kNstPrefill, 4, 2>(wp, grid, st);
    }
    if (split_k > 1 && !has_ws) {
      const dim3 egrid(static_cast<unsigned>(n_tiles), static_cast<unsigned>((M * G + 7) / 8));
      fitq2::grouped_woa_split_epilogue_kernel<<<egrid, 256, 0, st>>>(
          parts_ptr, wp.s_row, wp.out_signs, wp.out, wp.M, wp.G_grp, wp.N_g, split_k, wp.rot_out, wp.unit,
          wp.out_bf16, wp.out_vec);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Prefill (M > 16) or wide rot_in > 128: zero-transpose grouped prep + TR=64 / 128x96 prefill GEMM!
  const int64_t nb_k = K >> 7;
  at::Tensor xq = at::empty({M * G, K}, x.options().dtype(at::kChar));
  at::Tensor xs = at::empty({M * G, nb_k}, x.options().dtype(at::kFloat));
  at::Tensor xsum = at::empty({M * G, nb_k}, x.options().dtype(at::kInt));
  fitq2::launch_t3_prep_a8(x.data_ptr(), static_cast<int>(M * G), static_cast<int>(G), static_cast<int>(K),
                           sign_in_ptr, sign_in_stride, static_cast<int>(rot_in), x_bf16, xq.data_ptr<int8_t>(),
                           xs.data_ptr<float>(), xsum.data_ptr<int>(), st);

  fitq2::PrefillLinParams pp{};
  pp.streams = streams.data_ptr();
  pp.s_row = s_row.data_ptr<float>();
  pp.out_signs = out_signs_ptr;
  pp.xq = xq.data_ptr<int8_t>();
  pp.xs = xs.data_ptr<float>();
  pp.xsum = xsum.data_ptr<int>();
  pp.out = out.data_ptr();
  pp.code_id = static_cast<int>(code_id);
  pp.M = static_cast<int>(M);
  pp.G_grp = static_cast<int>(G);
  pp.N = static_cast<int>(N_g);
  pp.K = static_cast<int>(K);
  pp.rot_out = static_cast<int>(rot_out);
  pp.unit = static_cast<float>(unit);
  pp.out_bf16 = out_bf16 ? 1 : 0;
  pp.out_vec = out_vec;
  pp.c2 = static_cast<int>(std::llround(2.0 * centre));
  pp.layout = static_cast<int>(layout);
  fitq2::launch_prefill_lin_gemm(pp, x.device(), st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_grouped_woa_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                          const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                          int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out,
                          at::Tensor& ws) {
  fitq2_grouped_woa_a8_ex(x, streams, s_row, sign_in, out_signs, code_id, rot_in, rot_out, a8_block_size, unit, centre,
                          out, ws, 0);
}

int64_t fitq2_shared_mlp_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter) {
  return fitq2::make_shared_mlp_layout(max_rows, hidden, inter).words + 4;
}

void fitq2_shared_mlp_a8(const at::Tensor& x, const at::Tensor& gu_streams, const at::Tensor& gu_srow,
                         const at::Tensor& gu_sign_in, const at::Tensor& gu_out_signs, const at::Tensor& dn_streams,
                         const at::Tensor& dn_srow, const at::Tensor& dn_sign_in, const at::Tensor& dn_out_signs,
                         int64_t gu_code_id, int64_t dn_code_id, int64_t gu_rot_in, int64_t gu_rot_out,
                         int64_t dn_rot_in, int64_t dn_rot_out, int64_t a8_block_size, double gu_unit,
                         double gu_centre, double dn_unit, double dn_centre, double swiglu_limit, at::Tensor& out,
                         at::Tensor& ws) {
  TORCH_CHECK(gu_code_id >= 0 && gu_code_id < fitq2::kNumCodes, "_fitq2_C: bad gu_code_id ", gu_code_id);
  TORCH_CHECK(dn_code_id >= 0 && dn_code_id < fitq2::kNumCodes, "_fitq2_C: bad dn_code_id ", dn_code_id);
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
                  (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat),
              "_fitq2_C: shared_mlp x must be contiguous CUDA bf16/fp32 [M, D]");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 && out.sizes() == x.sizes() &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "_fitq2_C: shared_mlp out must be contiguous CUDA bf16/fp32 [M, D]");
  fitq2::check_same_dev_t3(x, out, "out");
  TORCH_CHECK(gu_srow.is_cuda() && gu_srow.is_contiguous() && gu_srow.scalar_type() == at::kFloat,
              "_fitq2_C: gu_srow must be contiguous CUDA fp32 [2*H]");
  TORCH_CHECK(dn_srow.is_cuda() && dn_srow.is_contiguous() && dn_srow.scalar_type() == at::kFloat,
              "_fitq2_C: dn_srow must be contiguous CUDA fp32 [D]");
  fitq2::check_same_dev_t3(x, gu_srow, "gu_srow");
  fitq2::check_same_dev_t3(x, dn_srow, "dn_srow");

  const int64_t M = x.size(0);
  const int64_t D = x.size(1);
  const int64_t H = gu_srow.numel() / 2;
  TORCH_CHECK(gu_srow.numel() == 2 * H && dn_srow.numel() == D, "_fitq2_C: shared_mlp s_row size mismatch");
  TORCH_CHECK(D >= 128 && (D % 128) == 0 && H >= 128 && (H % 128) == 0,
              "_fitq2_C: shared_mlp requires D and H positive multiples of 128");
  TORCH_CHECK(a8_block_size == 128, "_fitq2_C: shared_mlp requires a8_block_size=128");
  TORCH_CHECK(fitq2::is_pow2_i64(gu_rot_in) && gu_rot_in <= 4096 && (D % gu_rot_in) == 0,
              "_fitq2_C: bad gu_rot_in");
  TORCH_CHECK(fitq2::is_pow2_i64(gu_rot_out) && gu_rot_out <= 128 && (H % gu_rot_out) == 0,
              "_fitq2_C: bad gu_rot_out");
  TORCH_CHECK(fitq2::is_pow2_i64(dn_rot_in) && dn_rot_in <= 4096 && (H % dn_rot_in) == 0,
              "_fitq2_C: bad dn_rot_in");
  TORCH_CHECK(fitq2::is_pow2_i64(dn_rot_out) && dn_rot_out <= 128 && (D % dn_rot_out) == 0,
              "_fitq2_C: bad dn_rot_out");
  TORCH_CHECK(static_cast<float>(gu_centre) == fitq2::code_centre(static_cast<int>(gu_code_id)) &&
                  static_cast<float>(dn_centre) == fitq2::code_centre(static_cast<int>(dn_code_id)),
              "_fitq2_C: shared_mlp requires canonical code_centre");
  TORCH_CHECK(std::isfinite(swiglu_limit), "_fitq2_C: swiglu_limit must be finite");

  const bool gu_p8 = (gu_code_id == fitq2::kPlain8CodeId);
  const bool dn_p8 = (dn_code_id == fitq2::kPlain8CodeId);
  if (!gu_p8) {
    const int W = fitq2::code_words(static_cast<int>(gu_code_id));
    TORCH_CHECK(gu_streams.is_cuda() && gu_streams.is_contiguous() && fitq2::is_u32_or_i32_t3(gu_streams.scalar_type()) &&
                    gu_streams.numel() == (D / 16) * ((2 * H) / 16) * W,
                "_fitq2_C: shared_mlp gu_streams mismatch");
  } else {
    TORCH_CHECK(gu_streams.is_cuda() && gu_streams.is_contiguous() && gu_streams.scalar_type() == at::kByte &&
                    gu_streams.numel() == 2 * H * D,
                "_fitq2_C: shared_mlp plain8 gu_streams mismatch");
  }
  if (!dn_p8) {
    const int W = fitq2::code_words(static_cast<int>(dn_code_id));
    TORCH_CHECK(dn_streams.is_cuda() && dn_streams.is_contiguous() && fitq2::is_u32_or_i32_t3(dn_streams.scalar_type()) &&
                    dn_streams.numel() == (H / 16) * (D / 16) * W,
                "_fitq2_C: shared_mlp dn_streams mismatch");
  } else {
    TORCH_CHECK(dn_streams.is_cuda() && dn_streams.is_contiguous() && dn_streams.scalar_type() == at::kByte &&
                    dn_streams.numel() == D * H,
                "_fitq2_C: shared_mlp plain8 dn_streams mismatch");
  }
  fitq2::check_same_dev_t3(x, gu_streams, "gu_streams");
  fitq2::check_same_dev_t3(x, dn_streams, "dn_streams");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(gu_streams.data_ptr()) & 15u) == 0u &&
                  (reinterpret_cast<uintptr_t>(dn_streams.data_ptr()) & 15u) == 0u,
              "_fitq2_C: shared_mlp streams must be 16-byte aligned");

  auto opt_signs = [&](const at::Tensor& t, int64_t rot, int64_t need_bits, const char* name) -> const uint32_t* {
    if (rot <= 1) return nullptr;
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && fitq2::is_u32_or_i32_t3(t.scalar_type()) &&
                    static_cast<int64_t>(t.nbytes()) * 8 >= need_bits,
                "_fitq2_C: ", name, " must hold at least ", need_bits, " bits");
    fitq2::check_same_dev_t3(x, t, name);
    return reinterpret_cast<const uint32_t*>(t.data_ptr());
  };
  const uint32_t* gu_sin_ptr = opt_signs(gu_sign_in, gu_rot_in, D, "gu_sign_in");
  const uint32_t* gu_os_ptr = opt_signs(gu_out_signs, gu_rot_out, 2 * H, "gu_out_signs");
  const uint32_t* dn_sin_ptr = opt_signs(dn_sign_in, dn_rot_in, H, "dn_sign_in");
  const uint32_t* dn_os_ptr = opt_signs(dn_out_signs, dn_rot_out, D, "dn_out_signs");

  if (M == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();
  const int dev = x.get_device();
  const int sms = fitq2::device_sms_t3(dev);
  const bool x_bf16 = (x.scalar_type() == at::kBFloat16);
  const bool out_bf16 = (out.scalar_type() == at::kBFloat16);
  const int x_vec = x_bf16 ? (((reinterpret_cast<uintptr_t>(x.data_ptr()) & 7u) == 0u) ? 1 : 0)
                           : (((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u) ? 1 : 0);
  const int out_vec = out_bf16 ? (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 7u) == 0u) ? 1 : 0)
                               : (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) ? 1 : 0);

  // Decode single-launch cooperative path (M <= 32, rot_in <= 128, cooperative launch supported).
  if (M <= 32 && gu_rot_in <= 128 && dn_rot_in <= 128 && fitq2::device_coop_supported_t3(dev) != 0) {
    const fitq2::SharedMlpLayout L = fitq2::make_shared_mlp_layout(M, D, H);
    at::Tensor ws_local;
    int32_t* w32 = nullptr;
    if (ws.defined() && ws.numel() > 0) {
      TORCH_CHECK(ws.is_cuda() && ws.is_contiguous() && ws.scalar_type() == at::kInt,
                  "_fitq2_C: shared_mlp ws must be contiguous CUDA int32");
      fitq2::check_same_dev_t3(x, ws, "ws");
      const uintptr_t raw = reinterpret_cast<uintptr_t>(ws.data_ptr<int32_t>());
      const uintptr_t base = (raw + 15) & ~uintptr_t(15);
      const int64_t skew = static_cast<int64_t>(base - raw) / 4;
      TORCH_CHECK(L.words + skew <= ws.numel(), "_fitq2_C: shared_mlp ws too small (", ws.numel(), " < ",
                  L.words + skew, ")");
      w32 = reinterpret_cast<int32_t*>(base);
    } else {
      ws_local = at::empty({L.words + 4}, x.options().dtype(at::kInt));
      const uintptr_t raw = reinterpret_cast<uintptr_t>(ws_local.data_ptr<int32_t>());
      w32 = reinterpret_cast<int32_t*>((raw + 15) & ~uintptr_t(15));
    }

    fitq2::SharedMlpParams sp{};
    sp.x = x.data_ptr();
    sp.gu_streams = gu_streams.data_ptr();
    sp.gu_srow = gu_srow.data_ptr<float>();
    sp.gu_sign_in = gu_sin_ptr;
    sp.gu_out_signs = gu_os_ptr;
    sp.dn_streams = dn_streams.data_ptr();
    sp.dn_srow = dn_srow.data_ptr<float>();
    sp.dn_sign_in = dn_sin_ptr;
    sp.dn_out_signs = dn_os_ptr;
    sp.out = out.data_ptr();
    sp.kcnt_gu = w32 + L.kcnt_gu;
    sp.kcnt_dn = w32 + L.kcnt_dn;
    sp.xq = reinterpret_cast<int8_t*>(w32 + L.xq);
    sp.xs = reinterpret_cast<float*>(w32 + L.xs);
    sp.xsum = w32 + L.xsum;
    sp.aq = reinterpret_cast<int8_t*>(w32 + L.aq);
    sp.as = reinterpret_cast<float*>(w32 + L.as);
    sp.asum = w32 + L.asum;
    sp.parts = reinterpret_cast<float*>(w32 + L.parts);
    sp.M = static_cast<int>(M);
    sp.D = static_cast<int>(D);
    sp.H = static_cast<int>(H);
    sp.gu_code = static_cast<int>(gu_code_id);
    sp.dn_code = static_cast<int>(dn_code_id);
    sp.gu_rot_in = static_cast<int>(gu_rot_in);
    sp.gu_rot_out = static_cast<int>(gu_rot_out);
    sp.dn_rot_in = static_cast<int>(dn_rot_in);
    sp.dn_rot_out = static_cast<int>(dn_rot_out);
    sp.gu_unit = static_cast<float>(gu_unit);
    sp.dn_unit = static_cast<float>(dn_unit);
    sp.limit = static_cast<float>(swiglu_limit);
    sp.rscale_gu_in = fitq2::dscale(static_cast<int>(gu_rot_in));
    sp.rscale_gu_out = fitq2::dscale(static_cast<int>(gu_rot_out));
    sp.rscale_dn_in = fitq2::dscale(static_cast<int>(dn_rot_in));
    sp.rscale_dn_out = fitq2::dscale(static_cast<int>(dn_rot_out));
    sp.x_bf16 = x_bf16 ? 1 : 0;
    sp.x_vec = x_vec;
    sp.out_bf16 = out_bf16 ? 1 : 0;
    sp.out_vec = out_vec;

    bool use_plain8_coop = (gu_p8 && dn_p8);
    if (use_plain8_coop) {
      if (const char* env_p8 = std::getenv("VLLM_FITQ2_SHARED_MLP_PLAIN8");
          env_p8 != nullptr && env_p8[0] == '0' && env_p8[1] == '\0') {
        use_plain8_coop = false;
      }
    }

    if (use_plain8_coop) {
      bool use_noncoop = (M > 8);
      if (const char* env_nc = std::getenv("VLLM_FITQ2_SHARED_MLP_NONCOOP"); env_nc != nullptr && env_nc[0] != '\0') {
        use_noncoop = (env_nc[0] != '0');
      }
      if (use_noncoop) {
        if (M <= 8) {
          fitq2::launch_shared_noncoop_plain8<8, 4, 1, 4>(sp, sms, st);
        } else if (M <= 16) {
          fitq2::launch_shared_noncoop_plain8<16, 4, 2, 3>(sp, sms, st);
        } else {
          fitq2::launch_shared_noncoop_plain8<32, 4, 4, 3>(sp, sms, st);
        }
      } else {
        if (M <= 8) {
          fitq2::launch_shared_coop_plain8<8, 4, 1, 4>(sp, sms, st);
        } else if (M <= 16) {
          fitq2::launch_shared_coop_plain8<16, 4, 2, 3>(sp, sms, st);
        } else {
          fitq2::launch_shared_coop_plain8<32, 4, 4, 2>(sp, sms, st);
        }
      }
    } else {
      const int w_gu = gu_p8 ? 0 : fitq2::code_words(static_cast<int>(gu_code_id));
      const int w_dn = dn_p8 ? 32 : (fitq2::code_words(static_cast<int>(dn_code_id)) + 1) / 2;
      const int max_w = std::max(4, std::max(w_gu, w_dn));

      if (M <= 8) {
        fitq2::launch_shared_coop<8, fitq2::kNstPrefill, 1, 2>(sp, sms, max_w, gu_p8, st);
      } else if (M <= 16) {
        fitq2::launch_shared_coop<16, fitq2::kNstPrefill, 2, 2>(sp, sms, max_w, gu_p8, st);
      } else {
        fitq2::launch_shared_coop<32, fitq2::kNstPrefill, 4, 2>(sp, sms, max_w, gu_p8, st);
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Prefill (M > 32) or wide rot_in > 128: fused TR=64 GU+SwiGLU+A8 -> TR=64/128x96 DN (zero BF16 round-trip!).
  const int64_t nb_d = D >> 7, nb_h = H >> 7;
  at::Tensor xq = at::empty({M, D}, x.options().dtype(at::kChar));
  at::Tensor xs = at::empty({M, nb_d}, x.options().dtype(at::kFloat));
  at::Tensor xsum = at::empty({M, nb_d}, x.options().dtype(at::kInt));
  fitq2::launch_t3_prep_a8(x.data_ptr(), static_cast<int>(M), 1, static_cast<int>(D), gu_sin_ptr, 0,
                           static_cast<int>(gu_rot_in), x_bf16, xq.data_ptr<int8_t>(), xs.data_ptr<float>(),
                           xsum.data_ptr<int>(), st);

  at::Tensor aq = at::empty({M, H}, x.options().dtype(at::kChar));
  at::Tensor as = at::empty({M, nb_h}, x.options().dtype(at::kFloat));
  at::Tensor asum = at::empty({M, nb_h}, x.options().dtype(at::kInt));
  at::Tensor ar;
  const bool fuse_q = (dn_rot_in <= 128);
  if (!fuse_q) ar = at::empty({M, H}, x.options().dtype(at::kFloat));

  const int gu_w = gu_p8 ? 48 : fitq2::code_words(static_cast<int>(gu_code_id));
  const int gu_smem = fitq2::MoePreGuSmem::smem_bytes(gu_w);
  fitq2::set_smem_once_t3<fitq2::shared_gu_prefill_tr64_kernel>(gu_smem);
  const int gu_grid = static_cast<int>((H >> 7) * ((M + 63) / 64));
  fitq2::shared_gu_prefill_tr64_kernel<<<static_cast<unsigned>(gu_grid), fitq2::kThreads, gu_smem, st>>>(
      gu_streams.data_ptr(), gu_srow.data_ptr<float>(), gu_os_ptr, dn_sin_ptr, xq.data_ptr<int8_t>(),
      xs.data_ptr<float>(), xsum.data_ptr<int>(), aq.data_ptr<int8_t>(), as.data_ptr<float>(), asum.data_ptr<int>(),
      fuse_q ? nullptr : ar.data_ptr<float>(), static_cast<int>(M), static_cast<int>(D), static_cast<int>(H),
      static_cast<int>(gu_code_id), static_cast<int>(gu_rot_out), static_cast<int>(dn_rot_in), fuse_q ? 1 : 0,
      static_cast<float>(gu_unit), static_cast<float>(swiglu_limit));

  if (!fuse_q) {
    // Wide dn_rot_in > 128 finish: FWHT from h=128..dn_rot_in + block-128 A8
    at::Tensor hdr_m = at::full({1}, static_cast<int32_t>(M), x.options().dtype(at::kInt));
    const int qthreads = std::min(32, std::max(1, static_cast<int>(nb_h))) * 32;
    const size_t qsmem = static_cast<size_t>(H) * sizeof(float);
    fitq2::set_smem_once_t3<fitq2::moe_pre_quant_wide_kernel>(static_cast<int>(qsmem));
    fitq2::moe_pre_quant_wide_kernel<<<static_cast<unsigned>(M), qthreads, qsmem, st>>>(
        hdr_m.data_ptr<int>(), ar.data_ptr<float>(), aq.data_ptr<int8_t>(), as.data_ptr<float>(),
        asum.data_ptr<int>(), static_cast<int>(H), static_cast<int>(dn_rot_in));
  }

  fitq2::PrefillLinParams dp{};
  dp.streams = dn_streams.data_ptr();
  dp.s_row = dn_srow.data_ptr<float>();
  dp.out_signs = dn_os_ptr;
  dp.xq = aq.data_ptr<int8_t>();
  dp.xs = as.data_ptr<float>();
  dp.xsum = asum.data_ptr<int>();
  dp.out = out.data_ptr();
  dp.code_id = static_cast<int>(dn_code_id);
  dp.M = static_cast<int>(M);
  dp.G_grp = 1;
  dp.N = static_cast<int>(D);
  dp.K = static_cast<int>(H);
  dp.rot_out = static_cast<int>(dn_rot_out);
  dp.unit = static_cast<float>(dn_unit);
  dp.out_bf16 = out_bf16 ? 1 : 0;
  dp.out_vec = out_vec;
  dp.c2 = static_cast<int>(std::llround(2.0 * dn_centre));
  dp.layout = 0;
  fitq2::launch_prefill_lin_gemm(dp, x.device(), st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_linear_prefill_a8_ex(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                                const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                                int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out,
                                int64_t layout) {
  TORCH_CHECK(layout == 0 || layout == 1, "_fitq2_C: linear_prefill bad layout ", layout);
  TORCH_CHECK(code_id >= 0 && code_id < fitq2::kNumCodes, "_fitq2_C: bad code_id ", code_id);
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() >= 2 &&
                  (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat),
              "_fitq2_C: linear_prefill x must be contiguous CUDA bf16/fp32 [..., K]");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == x.dim() &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "_fitq2_C: linear_prefill out must be contiguous CUDA bf16/fp32 [..., N]");
  fitq2::check_same_dev_t3(x, out, "out");
  for (int64_t d = 0; d < x.dim() - 1; ++d) {
    TORCH_CHECK(out.size(d) == x.size(d), "_fitq2_C: x and out batch dims must match");
  }
  const int64_t K = x.size(x.dim() - 1);
  const int64_t N = out.size(out.dim() - 1);
  const int64_t M = x.numel() / K;
  TORCH_CHECK(N >= 128 && (N % 128) == 0 && K >= 128 && (K % 128) == 0,
              "_fitq2_C: linear_prefill requires N, K positive multiples of 128");
  TORCH_CHECK(a8_block_size == 128, "_fitq2_C: linear_prefill requires a8_block_size=128");
  TORCH_CHECK(fitq2::is_pow2_i64(rot_in) && rot_in <= 4096 && (K % rot_in) == 0, "_fitq2_C: bad rot_in");
  TORCH_CHECK(fitq2::is_pow2_i64(rot_out) && rot_out <= 128 && (N % rot_out) == 0, "_fitq2_C: bad rot_out");
  TORCH_CHECK(s_row.is_cuda() && s_row.is_contiguous() && s_row.scalar_type() == at::kFloat && s_row.numel() == N,
              "_fitq2_C: s_row must be contiguous CUDA fp32 [N]");
  fitq2::check_same_dev_t3(x, s_row, "s_row");
  TORCH_CHECK(static_cast<float>(centre) == fitq2::code_centre(static_cast<int>(code_id)),
              "_fitq2_C: linear_prefill requires canonical code_centre");

  const bool is_plain8 = (code_id == fitq2::kPlain8CodeId);
  if (!is_plain8) {
    const int W = fitq2::code_words(static_cast<int>(code_id));
    TORCH_CHECK(streams.is_cuda() && streams.is_contiguous() && fitq2::is_u32_or_i32_t3(streams.scalar_type()) &&
                    streams.numel() == (K / 16) * (N / 16) * W,
                "_fitq2_C: linear_prefill packed streams mismatch");
  } else {
    TORCH_CHECK(streams.is_cuda() && streams.is_contiguous() && streams.scalar_type() == at::kByte &&
                    streams.numel() == N * K,
                "_fitq2_C: linear_prefill plain8 streams mismatch");
  }
  fitq2::check_same_dev_t3(x, streams, "streams");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(streams.data_ptr()) & 15u) == 0u,
              "_fitq2_C: linear_prefill streams must be 16-byte aligned");

  const uint32_t* sin_ptr = nullptr;
  if (rot_in > 1) {
    TORCH_CHECK(sign_in.is_cuda() && sign_in.is_contiguous() && fitq2::is_u32_or_i32_t3(sign_in.scalar_type()) &&
                    static_cast<int64_t>(sign_in.nbytes()) * 8 >= K,
                "_fitq2_C: bad sign_in");
    fitq2::check_same_dev_t3(x, sign_in, "sign_in");
    sin_ptr = reinterpret_cast<const uint32_t*>(sign_in.data_ptr());
  }
  const uint32_t* os_ptr = nullptr;
  if (rot_out > 1) {
    TORCH_CHECK(out_signs.is_cuda() && out_signs.is_contiguous() && fitq2::is_u32_or_i32_t3(out_signs.scalar_type()) &&
                    static_cast<int64_t>(out_signs.nbytes()) * 8 >= N,
                "_fitq2_C: bad out_signs");
    fitq2::check_same_dev_t3(x, out_signs, "out_signs");
    os_ptr = reinterpret_cast<const uint32_t*>(out_signs.data_ptr());
  }

  if (M == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();
  const int64_t nb_k = K >> 7;
  const bool x_bf16 = (x.scalar_type() == at::kBFloat16);
  const bool out_bf16 = (out.scalar_type() == at::kBFloat16);
  const int out_vec = out_bf16 ? (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 7u) == 0u) ? 1 : 0)
                               : (((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) ? 1 : 0);

  at::Tensor xq = at::empty({M, K}, x.options().dtype(at::kChar));
  at::Tensor xs = at::empty({M, nb_k}, x.options().dtype(at::kFloat));
  at::Tensor xsum = at::empty({M, nb_k}, x.options().dtype(at::kInt));
  fitq2::launch_t3_prep_a8(x.data_ptr(), static_cast<int>(M), 1, static_cast<int>(K), sin_ptr, 0,
                           static_cast<int>(rot_in), x_bf16, xq.data_ptr<int8_t>(), xs.data_ptr<float>(),
                           xsum.data_ptr<int>(), st);

  fitq2::PrefillLinParams pp{};
  pp.streams = streams.data_ptr();
  pp.s_row = s_row.data_ptr<float>();
  pp.out_signs = os_ptr;
  pp.xq = xq.data_ptr<int8_t>();
  pp.xs = xs.data_ptr<float>();
  pp.xsum = xsum.data_ptr<int>();
  pp.out = out.data_ptr();
  pp.code_id = static_cast<int>(code_id);
  pp.M = static_cast<int>(M);
  pp.G_grp = 1;
  pp.N = static_cast<int>(N);
  pp.K = static_cast<int>(K);
  pp.rot_out = static_cast<int>(rot_out);
  pp.unit = static_cast<float>(unit);
  pp.out_bf16 = out_bf16 ? 1 : 0;
  pp.out_vec = out_vec;
  pp.c2 = static_cast<int>(std::llround(2.0 * centre));
  pp.layout = static_cast<int>(layout);
  fitq2::launch_prefill_lin_gemm(pp, x.device(), st);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fitq2_linear_prefill_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                             const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                             int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out) {
  fitq2_linear_prefill_a8_ex(x, streams, s_row, sign_in, out_signs, code_id, rot_in, rot_out, a8_block_size, unit,
                             centre, out, 0);
}

void fitq2_moe_prefill_a8(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
                          const at::Tensor& gu_streams, const at::Tensor& dn_streams, const at::Tensor& gu_srow,
                          const at::Tensor& dn_srow, const at::Tensor& gu_out_signs, const at::Tensor& dn_out_signs,
                          const at::Tensor& gu_sign_in, const at::Tensor& dn_sign_in, const at::Tensor& expert_meta,
                          const at::Tensor& expert_map, int64_t gu_rot_in, int64_t gu_rot_out, int64_t dn_rot_in,
                          int64_t dn_rot_out, int64_t a8_block_size, int64_t inter, double swiglu_limit,
                          at::Tensor& out, at::Tensor& ws, int64_t max_w) {
  TORCH_CHECK(max_w >= 0 && max_w <= 48, "_fitq2_C: max_w must be in [0, 48]");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2,
              "_fitq2_C: moe_prefill x must be contiguous CUDA bf16 [M, D]");
  const int64_t M = x.size(0), D = x.size(1), I = inter;
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.sizes() == x.sizes(),
              "_fitq2_C: moe_prefill out must be contiguous CUDA bf16 [M, D]");
  fitq2::check_same_dev_t3(x, out, "out");
  if (M == 0) return;

  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous() &&
                  topk_ids.dim() == 2 && topk_ids.size(0) == M,
              "_fitq2_C: bad topk_ids");
  const int64_t T = topk_ids.size(1);
  TORCH_CHECK(topk_w.is_cuda() && topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous() &&
                  topk_w.dim() == 2 && topk_w.size(0) == M && topk_w.size(1) == T,
              "_fitq2_C: bad topk_w");
  TORCH_CHECK(expert_meta.is_cuda() && expert_meta.scalar_type() == at::kLong && expert_meta.is_contiguous() &&
                  expert_meta.dim() == 2 && expert_meta.size(1) == 6,
              "_fitq2_C: bad expert_meta");
  const int64_t Kl = expert_meta.size(0);
  TORCH_CHECK(expert_map.is_cuda() && expert_map.scalar_type() == at::kInt && expert_map.is_contiguous() &&
                  expert_map.dim() == 1,
              "_fitq2_C: bad expert_map");
  const int64_t E = expert_map.size(0);
  if (Kl == 0 || T == 0) {
    out.zero_();
    return;
  }

  TORCH_CHECK(D >= 256 && (D % 256) == 0 && I >= 128 && (I % 128) == 0 && a8_block_size == 128,
              "_fitq2_C: moe_prefill requires D%256==0, I%128==0, a8_block_size=128");
  TORCH_CHECK(T >= 1 && T <= fitq2::kMaxTopK && Kl >= 1 && Kl <= 4096, "_fitq2_C: unsupported T or Kl");
  TORCH_CHECK(fitq2::is_pow2_i64(gu_rot_in) && gu_rot_in <= 4096 && (D % gu_rot_in) == 0 &&
                  fitq2::is_pow2_i64(gu_rot_out) && gu_rot_out <= 128 && (I % gu_rot_out) == 0 &&
                  fitq2::is_pow2_i64(dn_rot_in) && dn_rot_in <= 4096 && (I % dn_rot_in) == 0 &&
                  fitq2::is_pow2_i64(dn_rot_out) && dn_rot_out <= 128 && (D % dn_rot_out) == 0,
              "_fitq2_C: unsupported rotations in moe_prefill");
  TORCH_CHECK(gu_streams.is_cuda() && gu_streams.is_contiguous() && fitq2::is_u32_or_i32_t3(gu_streams.scalar_type()) &&
                  dn_streams.is_cuda() && dn_streams.is_contiguous() && fitq2::is_u32_or_i32_t3(dn_streams.scalar_type()),
              "_fitq2_C: bad streams");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(gu_streams.data_ptr()) & 15u) == 0u &&
                  (reinterpret_cast<uintptr_t>(dn_streams.data_ptr()) & 15u) == 0u,
              "_fitq2_C: streams must be 16B aligned");
  TORCH_CHECK(gu_srow.is_cuda() && gu_srow.is_contiguous() && gu_srow.scalar_type() == at::kFloat &&
                  dn_srow.is_cuda() && dn_srow.is_contiguous() && dn_srow.scalar_type() == at::kFloat,
              "_fitq2_C: bad srow");
  TORCH_CHECK(ws.is_cuda() && ws.is_contiguous() && ws.scalar_type() == at::kInt, "_fitq2_C: bad ws");
  fitq2::check_same_dev_t3(x, topk_ids, "topk_ids");
  fitq2::check_same_dev_t3(x, topk_w, "topk_w");
  fitq2::check_same_dev_t3(x, expert_meta, "expert_meta");
  fitq2::check_same_dev_t3(x, expert_map, "expert_map");
  fitq2::check_same_dev_t3(x, gu_streams, "gu_streams");
  fitq2::check_same_dev_t3(x, dn_streams, "dn_streams");
  fitq2::check_same_dev_t3(x, gu_srow, "gu_srow");
  fitq2::check_same_dev_t3(x, dn_srow, "dn_srow");
  fitq2::check_same_dev_t3(x, ws, "ws");

  const uint32_t* gu_sin_ptr = nullptr;
  if (gu_rot_in > 1) {
    TORCH_CHECK(gu_sign_in.is_cuda() && gu_sign_in.is_contiguous() && fitq2::is_u32_or_i32_t3(gu_sign_in.scalar_type()) &&
                    static_cast<int64_t>(gu_sign_in.nbytes()) * 8 >= D,
                "_fitq2_C: bad gu_sign_in");
    fitq2::check_same_dev_t3(x, gu_sign_in, "gu_sign_in");
    gu_sin_ptr = reinterpret_cast<const uint32_t*>(gu_sign_in.data_ptr());
  }
  const uint32_t* gu_os_ptr = nullptr;
  if (gu_rot_out > 1) {
    const int64_t gu_owords = (2 * I + 31) / 32;
    TORCH_CHECK(gu_out_signs.is_cuda() && gu_out_signs.is_contiguous() &&
                    fitq2::is_u32_or_i32_t3(gu_out_signs.scalar_type()) && gu_out_signs.numel() >= Kl * gu_owords,
                "_fitq2_C: bad gu_out_signs");
    fitq2::check_same_dev_t3(x, gu_out_signs, "gu_out_signs");
    gu_os_ptr = reinterpret_cast<const uint32_t*>(gu_out_signs.data_ptr());
  }
  const uint32_t* dn_os_ptr = nullptr;
  if (dn_rot_out > 1) {
    const int64_t dn_owords = (D + 31) / 32;
    TORCH_CHECK(dn_out_signs.is_cuda() && dn_out_signs.is_contiguous() &&
                    fitq2::is_u32_or_i32_t3(dn_out_signs.scalar_type()) && dn_out_signs.numel() >= Kl * dn_owords,
                "_fitq2_C: bad dn_out_signs");
    fitq2::check_same_dev_t3(x, dn_out_signs, "dn_out_signs");
    dn_os_ptr = reinterpret_cast<const uint32_t*>(dn_out_signs.data_ptr());
  }
  const uint32_t* dn_sin_ptr = nullptr;
  bool dn_sign_per_expert = false;
  if (dn_rot_in > 1) {
    TORCH_CHECK(dn_sign_in.is_cuda() && dn_sign_in.is_contiguous() && fitq2::is_u32_or_i32_t3(dn_sign_in.scalar_type()),
                "_fitq2_C: bad dn_sign_in");
    fitq2::check_same_dev_t3(x, dn_sign_in, "dn_sign_in");
    const int64_t i_words = (I + 31) / 32;
    if (dn_sign_in.dim() == 2 && dn_sign_in.size(0) == Kl) {
      TORCH_CHECK(dn_sign_in.size(1) == i_words, "_fitq2_C: per-expert dn_sign_in must be [Kl, I/32]");
      dn_sign_per_expert = true;
    } else {
      TORCH_CHECK(static_cast<int64_t>(dn_sign_in.nbytes()) * 8 >= I, "_fitq2_C: shared dn_sign_in too small");
    }
    dn_sin_ptr = reinterpret_cast<const uint32_t*>(dn_sign_in.data_ptr());
  }

  const fitq2::LayoutV2 L = fitq2::make_layout_v2(M, D, I, T, Kl, a8_block_size);
  const uintptr_t raw = reinterpret_cast<uintptr_t>(ws.data_ptr<int32_t>());
  const uintptr_t base = (raw + 15) & ~uintptr_t(15);
  const int64_t skew = static_cast<int64_t>(base - raw) / 4;
  TORCH_CHECK(L.words + skew <= ws.numel(), "_fitq2_C: moe_prefill ws too small");

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();
  const int sms = fitq2::device_sms_t3(x.get_device());

  int32_t* w = reinterpret_cast<int32_t*>(base);
  const int64_t A = M * T;
  int* hdr = w + L.hdr;
  int4* tiles = reinterpret_cast<int4*>(w + L.tiles);
  int8_t* r1 = reinterpret_cast<int8_t*>(w + L.r1);
  float* xs = reinterpret_cast<float*>(w + L.xs);
  float* as = reinterpret_cast<float*>(w + L.as);
  int* asum = w + L.asum;
  float* ar = reinterpret_cast<float*>(w + L.r2);
  float* yscale = reinterpret_cast<float*>(w + L.yscale);

  const int64_t r2_bytes = (L.words - L.r2) * 4;
  const int64_t aq_words = fitq2::al4((A * I + 3) / 4);
  const int64_t aq_bytes = aq_words * 4;
  const bool fuse_quant = (dn_rot_in <= 128) && (aq_bytes + A * 512 <= r2_bytes);
  int8_t* aq_buf = fuse_quant ? reinterpret_cast<int8_t*>(w + L.r2) : r1;
  int16_t* y = fuse_quant ? reinterpret_cast<int16_t*>(w + L.r2 + aq_words) : reinterpret_cast<int16_t*>(w + L.r2);

  // Stage 1: TR=64 route plan + input rotation + block-128 A8
  fitq2::MoePrePrepParams pp{};
  pp.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  pp.ids = topk_ids.data_ptr<int>();
  pp.emap = expert_map.data_ptr<int>();
  pp.gsign = gu_sin_ptr;
  pp.hdr = hdr;
  pp.tiles = tiles;
  pp.sorted = w + L.sorted;
  pp.slot_of = w + L.slot_of;
  pp.xs = xs;
  pp.xsum = w + L.xsum;
  pp.xq = r1;
  pp.M = static_cast<int>(M);
  pp.T = static_cast<int>(T);
  pp.D = static_cast<int>(D);
  pp.E = static_cast<int>(E);
  pp.Kl = static_cast<int>(Kl);
  pp.rot = static_cast<int>(gu_rot_in);
  pp.vec = ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 7u) == 0u) ? 1 : 0;
  pp.rscale = fitq2::dscale(static_cast<int>(gu_rot_in));

  const int nb_d = static_cast<int>(D >> 7);
  const int prep_warps = (nb_d <= 32) ? std::max(8, nb_d) : ((nb_d == 40) ? 20 : 32);
  const size_t prep_smem = std::max(size_t(2 * Kl + 64) * sizeof(int),
                                    (gu_rot_in > 128) ? size_t(D) * sizeof(float) : size_t(0));
  fitq2::set_smem_once_t3<fitq2::moe_pre_prep_tr64_kernel>(static_cast<int>(prep_smem));
  fitq2::moe_pre_prep_tr64_kernel<<<static_cast<unsigned>(M + 1), prep_warps * 32, prep_smem, st>>>(pp);

  // Stage 2: TR=64 GU (j=0-then-j=1) + fused SwiGLU + block-128 A8
  const int grid = std::max(1, 2 * sms);
  fitq2::MoePreParams gp{};
  gp.hdr = hdr;
  gp.tiles = tiles;
  gp.sorted = w + L.sorted;
  gp.expert_meta = expert_meta.data_ptr<int64_t>();
  gp.gu_streams = reinterpret_cast<const uint32_t*>(gu_streams.data_ptr());
  gp.dn_streams = reinterpret_cast<const uint32_t*>(dn_streams.data_ptr());
  gp.gu_srow = gu_srow.data_ptr<float>();
  gp.dn_srow = dn_srow.data_ptr<float>();
  gp.gu_out_signs = gu_os_ptr;
  gp.dn_out_signs = dn_os_ptr;
  gp.dn_sign_in = dn_sin_ptr;
  gp.dn_sign_per_expert = dn_sign_per_expert ? 1 : 0;
  gp.opnd = r1;
  gp.oscale = xs;
  gp.osum = w + L.xsum;
  gp.ar = ar;
  gp.aq_out = aq_buf;
  gp.as_out = as;
  gp.asum_out = asum;
  gp.y = y;
  gp.yscale = yscale;
  gp.qcnt = hdr + fitq2::kHdrQueueBase;
  gp.T = static_cast<int>(T);
  gp.D = static_cast<int>(D);
  gp.I = static_cast<int>(I);
  gp.fuse_quant = fuse_quant ? 1 : 0;
  gp.gu_rot_out = static_cast<int>(gu_rot_out);
  gp.dn_rot_in = static_cast<int>(dn_rot_in);
  gp.dn_rot_out = static_cast<int>(dn_rot_out);
  gp.limit = static_cast<float>(swiglu_limit);

  const int gu_smem = fitq2::MoePreGuSmem::smem_bytes(static_cast<int>(max_w));
  fitq2::set_smem_once_t3<fitq2::moe_pre_gu_tr64_kernel>(gu_smem);
  fitq2::moe_pre_gu_tr64_kernel<<<static_cast<unsigned>(grid), fitq2::kThreads, gu_smem, st>>>(gp);

  // Stage 3 (only if dn_rot_in > 128)
  if (!fuse_quant) {
    const int nb_i = static_cast<int>(I >> 7);
    const int qthreads = std::min(32, std::max(1, nb_i)) * 32;
    const size_t qsmem = (dn_rot_in > 128) ? size_t(I) * sizeof(float) : size_t(0);
    fitq2::set_smem_once_t3<fitq2::moe_pre_quant_wide_kernel>(static_cast<int>(qsmem));
    fitq2::moe_pre_quant_wide_kernel<<<static_cast<unsigned>(A), qthreads, qsmem, st>>>(
        hdr, ar, r1, as, asum, static_cast<int>(I), static_cast<int>(dn_rot_in));
  }

  // Stage 4 + 5: TR=64 DN (128-output by_block) + combine over 256-row-aligned passes
  gp.opnd = aq_buf;
  gp.oscale = as;
  gp.osum = asum;
  gp.fuse_quant = 0;
  const int NB256 = static_cast<int>(D / 256);
  const int64_t y_budget = fuse_quant ? (r2_bytes - aq_bytes) : fitq2::kPassBytesV2;
  const int nbp256 = (A * D * 2 <= y_budget)
                         ? NB256
                         : std::max(1, std::min(NB256, static_cast<int>((y_budget / (A * 2)) / 256)));
  gp.yrows = nbp256 * 256;
  const bool dn_allow_p8 = (max_w == 0 || max_w >= 48);
  const int dn_smem = fitq2::MoePreDnSmem::smem_bytes(static_cast<int>(max_w), dn_allow_p8);
  fitq2::set_smem_once_t3<fitq2::moe_pre_dn_tr64_128_kernel>(dn_smem);

  const int ovec = ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u) ? 1 : 0;
  int pass_idx = 0;
  for (int b0 = 0; b0 < NB256; b0 += nbp256, ++pass_idx) {
    const int cur_nb256 = std::min(nbp256, NB256 - b0);
    gp.blk0_128 = 2 * b0;
    gp.nblk_128 = 2 * cur_nb256;
    const int qoff = fitq2::kHdrQueueBase + 2 + pass_idx;
    if (qoff < fitq2::kHdrWords) {
      gp.qcnt = hdr + qoff;
    } else {
      gp.qcnt = hdr + fitq2::kHdrWords - 1;
      C10_CUDA_CHECK(cudaMemsetAsync(gp.qcnt, 0, sizeof(int), st));
    }
    fitq2::moe_pre_dn_tr64_128_kernel<<<static_cast<unsigned>(grid), fitq2::kThreads, dn_smem, st>>>(gp);

    const int row0 = b0 * 256;
    const int rows = cur_nb256 * 256;
    const int ny = (M <= fitq2::kCombineSplitM) ? std::max(1, std::min(8, rows / 1024)) : 1;
    fitq2::moe_pre_combine_kernel<<<dim3(static_cast<unsigned>(M), static_cast<unsigned>(ny)), 256, 0, st>>>(
        y, yscale, w + L.slot_of, topk_w.data_ptr<float>(), static_cast<int>(T), static_cast<int>(D), row0, rows,
        gp.yrows, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ovec);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
