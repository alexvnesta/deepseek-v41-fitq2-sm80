// SPDX-License-Identifier: Apache-2.0
// _fitq2_C SM80 fast path: FITQ 2.0 routed-expert MoE for sm_80 (A100).
//
// Supports all 15 packed FITQ 2.0 codes (fq0p5..fq6, heterogeneous per expert via expert_meta),
// input_major [K/16, N/16, W] tile streams, FP32 s_row, and normative block-128 dynamic INT8 A8.
//
// High-throughput SM80 architecture:
//   - Single-copy per-unit setup (`KLoopSetup`) computed once before `switch (code)` prevents NVCC LICM
//     from hoisting 15x per-code constants across the persistent unit loop (keeping REG <= 80, STACK = 0).
//   - Compile-time specialized inner K-loop per CODE (`run_kloop<CODE, GU, TR, NST, G>`) hoisted
//     outside the block-128 loop: zero runtime mode/fine/copy branches, immediate-offset LDS,
//     batched LDS before ALU, SM80 MUL/INT-balanced SWAR IMAD(-15), fused ROTL Vernier fine scaling,
//     and bit-exact zero-I2F magic float bias (0x4B400000) block-128 flush.
//   - Direct block-128 outer loop (2 stages = 4 MMAs = 128 K-elements) with prefetched __ldg scales/sums
//     hidden behind stage 1, plus uneven block-128 split-K (`b_lo=(s*nb_K)/S`) for M=1 wave fill.
//   - Strict IEEE RNE arithmetic (compiled WITHOUT --use_fast_math), bit-reproducible determinism.

#include "fitq2_codec.h"
#include "fitq2_common.h"

#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace fitq2 {
namespace {

constexpr int kThreads = 256;
constexpr int kZsTok = 260;  // 256 rows + 4 float skew for bank-conflict-free epilogue stores
constexpr int kMaxTopK = 64;
constexpr int kDecodeMaxA = 384;
constexpr int kCombineSplitM = 64;
constexpr int kNstDecode = 4;
constexpr int kNstPrefill = 3;

__device__ constexpr uint32_t kUnitBits[kNumCodes] = {
    0x3F40BFF2u, 0x3FA43882u, 0x3E56958Au, 0x3E18AD25u, 0x3E19EED5u,
    0x3E24ED9Bu, 0x3E004030u, 0x3E05617Au, 0x3E18A01Cu, 0x3E14F4B8u,
    0x3DF62ACFu, 0x3DFCE181u, 0x3D073D59u, 0x3D1DDC2Bu, 0x3D116618u,
    0x3F800000u,  // code_id 15: plain8 (unit = 1.0f)
};

// Exact reciprocal multipliers ceil(65536 / (W/2)) for make_wsrc (zero runtime IDIV for wv < 768).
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

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

// A = weights (u8, row-major 16x32), B = activations (s8, col-major 32x8).
// Native u8 x s8 supports q in [0, 240] directly (fq0p5..fq6) without signed-i8 XOR lowering.
__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void ldm2(uint32_t a, uint32_t (&r)[2]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

// Acquire-release GPU-scope atomic add + L1-bypassing global float4 load for coherent SM80 split-K merge (P0-1).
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

// ---------------------------------------------------------------- compile-time FITQ 2.0 code traits
template <int CODE>
struct CodeTraits {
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
  static constexpr int WVEC = 16 * W;
  static constexpr uint32_t WBYTES = uint32_t(W) * 256u;
  static constexpr uint32_t j_stride_gu = uint32_t(8 * 4 * W);
  static constexpr uint32_t j_stride_dn = uint32_t(1 * 4 * W);
  static constexpr uint32_t kt_stride = uint32_t(16 * 4 * W);
  static constexpr uint32_t fhalf() { return uint32_t(16 * fb); }
  // Scaled mask after ROTL32(fw, frot) for fb in {1, 2, 4}:
  //   fb=1 (fq3, delta=8):         0x08080808u  (frot = (3 - fshA) & 31)
  //   fb=2 (fq3p5..4p5, delta=4):  0x0C0C0C0Cu  (frot = (2 - fshA) & 31)
  //   fb=4 (fq5p5, fq6, delta=4):  0x3C3C3C3Cu  (frot = (2 - fshA) & 31)
  static constexpr uint32_t fmask_scaled() {
    return (fb == 1) ? 0x08080808u : (fb == 2) ? 0x0C0C0C0Cu : 0x3C3C3C3Cu;
  }

  static_assert(W % 2 == 0 && Wc % 2 == 0 && ((256 / V) * kSc) % 32 == 0, "FITQ 2.0 tile ring invariant");
};

// ---------------------------------------------------------------- small math helpers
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

__device__ __forceinline__ void warp_quant_block128(const float (&v)[4], int lane, int8_t* q_blk, float* sc_out,
                                                    int* sum_out) {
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
  *reinterpret_cast<uint32_t*>(q_blk + 4 * lane) = (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                                                   ((uint32_t(q2) & 0xFFu) << 16) | (uint32_t(q3) << 24);
  int bsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
  if (lane == 0) {
    *sc_out = amax / 127.0f + nf;
    *sum_out = bsum;
  }
}

// ================================================================ 1. prep: route plan + input rotation + block-128 A8
struct PrepParams {
  const __nv_bfloat16* x;
  const int* ids;
  const int* emap;
  const int64_t* emeta;  // expert_meta [Kl, 6] for heaviest-first tile order, nullptr = expert order
  const uint32_t* gsign;
  int* hdr;
  int* kcnt;
  int4* tiles;
  int* sorted;
  int* slot_of;
  float* xs;
  int* xsum;
  int8_t* xq;
  int M, T, D, E, Kl, rot, TR, ycap, vec;
  float rscale;
};

__device__ __forceinline__ void block_scan(int v, int& before, int& total, int* wsum) {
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

__device__ __forceinline__ int tile_take(int r, int n, int TR, int ycap) { return min(n, min(TR, ycap - r % ycap)); }

// Weight class of expert e's tiles, 0 = heaviest. Code ids rise with the tile width W, and gate_up and down share
// one tile list, so the class is taken from the sum of both codes (0..30, fits 32 counters).
__device__ __forceinline__ int tile_class(const int64_t* emeta, int e) {
  static_assert(2 * kPlain8CodeId < 32, "tile classes must fit 32 counters");
  const int gu = min(kPlain8CodeId, max(0, int(emeta[int64_t(e) * 6 + 0])));
  const int dn = min(kPlain8CodeId, max(0, int(emeta[int64_t(e) * 6 + 1])));
  return 2 * kPlain8CodeId - (gu + dn);
}

__device__ __forceinline__ void route_block(const PrepParams& p, int* sm) {
  const int Kl = p.Kl, E = p.E, MT = p.M * p.T, BD = blockDim.x, tid = threadIdx.x;
  int* cnt = sm;
  int* rbeg = sm + Kl;
  int* wsum = sm + 2 * Kl;
  int* cls = wsum + 32;  // route_smem reserves 64 words from wsum on; block_scan uses the first 32
  for (int e = tid; e < Kl; e += BD) cnt[e] = 0;
  for (int i = tid; i < 2 * kSplitUnits; i += BD) p.kcnt[i] = 0;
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
  block_scan(rows, rbefore, rtotal, wsum);
  int r = rbefore, nt = 0;
  for (int e = e0; e < e1; ++e) {
    rbeg[e] = r;
    int n = cnt[e];
    while (n > 0) {
      const int take = tile_take(r, n, p.TR, p.ycap);
      ++nt;
      r += take;
      n -= take;
    }
  }
  int tbefore, ttotal;
  block_scan(nt, tbefore, ttotal, wsum);
  if (tid == 0) {
    p.hdr[0] = rtotal;
    p.hdr[1] = ttotal;
  }
  for (int i = tid; i <= kMaxPasses; i += BD)
    if (int64_t(i) * p.ycap >= rtotal) p.hdr[kPassBase + i] = ttotal;

  // Optional heaviest-first order: a counting sort of the experts' tiles by weight class, so the GEMM work queue
  // starts on the widest tiles and ends on the lightest (shorter tail for mixed codes). Results cannot change:
  // outputs are addressed by the tile's expert and rows, and split-K partials merge per unit in split order,
  // whatever index the tile has. Pass offsets assume row order, so this needs a single pass (ycap is INT_MAX / 2
  // today). With one pass every tile but an expert's last holds TR rows: ceil(n / TR) tiles per expert.
  const bool heavy_first = p.emeta != nullptr && rtotal <= p.ycap;
  if (heavy_first) {
    for (int i = tid; i < 32; i += BD) cls[i] = 0;
    __syncthreads();
    for (int e = e0; e < e1; ++e)
      if (cnt[e] > 0) atomicAdd(&cls[tile_class(p.emeta, e)], (cnt[e] + p.TR - 1) / p.TR);
    __syncthreads();
    if (tid < 32) {  // tiles per class -> first tile index of the class (exclusive scan, one class per lane)
      const int own = cls[tid];
      int x = own;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, x, d);
        if (tid >= d) x += u;
      }
      cls[tid] = x - own;
    }
    __syncthreads();
  }

  int t = tbefore;
  for (int e = e0; e < e1; ++e) {
    int n = cnt[e], rr = rbeg[e];
    if (heavy_first && n > 0) t = atomicAdd(&cls[tile_class(p.emeta, e)], (n + p.TR - 1) / p.TR);
    while (n > 0) {
      const int take = tile_take(rr, n, p.TR, p.ycap);
      p.tiles[t] = make_int4(e, rr, take, 0);
      // Pass 0 starts at tile 0; heaviest-first moves the tile that holds row 0 elsewhere.
      if (rr % p.ycap == 0) p.hdr[kPassBase + rr / p.ycap] = heavy_first ? 0 : t;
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
}

__device__ __forceinline__ void load_bf16x4_signed(const __nv_bfloat16* row, int col, const uint32_t* gsign, int rot,
                                                   int vec, float (&v)[4]) {
  uint32_t h0, h1;
  if (vec) {
    const uint2 u = *reinterpret_cast<const uint2*>(row + col);
    h0 = u.x;
    h1 = u.y;
  } else {
    h0 = uint32_t(__bfloat16_as_ushort(row[col + 0])) | (uint32_t(__bfloat16_as_ushort(row[col + 1])) << 16);
    h1 = uint32_t(__bfloat16_as_ushort(row[col + 2])) | (uint32_t(__bfloat16_as_ushort(row[col + 3])) << 16);
  }
  const uint32_t sb = rot > 1 ? sign_nib(gsign, col) : 0u;
  v[0] = __uint_as_float((h0 << 16) ^ ((sb & 1u) << 31));
  v[1] = __uint_as_float((h0 & 0xFFFF0000u) ^ (((sb >> 1) & 1u) << 31));
  v[2] = __uint_as_float((h1 << 16) ^ (((sb >> 2) & 1u) << 31));
  v[3] = __uint_as_float((h1 & 0xFFFF0000u) ^ (((sb >> 3) & 1u) << 31));
}

__device__ __forceinline__ void rot_a8_block(const PrepParams& p, float* sm) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;
  const int tok = blockIdx.x, D = p.D, nb = D >> 7, b_rot = p.rot;
  const __nv_bfloat16* row = p.x + int64_t(tok) * D;
  int8_t* xq_tok = p.xq + int64_t(tok) * D;
  float* xs_tok = p.xs + int64_t(tok) * nb;
  int* xsum_tok = p.xsum + int64_t(tok) * nb;

  if (b_rot <= 128) {
    for (int blk = warp; blk < nb; blk += warps) {
      const int col = 128 * blk + 4 * lane;
      float v[4];
      load_bf16x4_signed(row, col, p.gsign, b_rot, p.vec, v);
      fwht4x32(v, lane, b_rot);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] *= p.rscale;
      warp_quant_block128(v, lane, xq_tok + 128 * blk, xs_tok + blk, xsum_tok + blk);
    }
    return;
  }

  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    float v[4];
    load_bf16x4_signed(row, col, p.gsign, b_rot, p.vec, v);
    fwht4x32(v, lane, 128);
    *reinterpret_cast<float4*>(sm + col) = make_float4(v[0], v[1], v[2], v[3]);
  }
  __syncthreads();
  const int BD = blockDim.x;
  for (int h = 128; h < b_rot; h <<= 1) {
    for (int i = tid; i < D / 2; i += BD) {
      const int j = (i / h) * 2 * h + (i % h);
      const float a = sm[j], c = sm[j + h];
      sm[j] = a + c;
      sm[j + h] = a - c;
    }
    __syncthreads();
  }
  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    const float4 f = *reinterpret_cast<const float4*>(sm + col);
    float v[4] = {f.x * p.rscale, f.y * p.rscale, f.z * p.rscale, f.w * p.rscale};
    warp_quant_block128(v, lane, xq_tok + 128 * blk, xs_tok + blk, xsum_tok + blk);
  }
}

__global__ void __launch_bounds__(1024) prep_kernel(const PrepParams p) {
  extern __shared__ __align__(16) int prep_sm[];
  if (int(blockIdx.x) == p.M) {
    route_block(p, prep_sm);
    return;
  }
  rot_a8_block(p, reinterpret_cast<float*>(prep_sm));
}

// ================================================================ 2/4. specialized heterogeneous decode + IMMA GEMM
struct GemmParams {
  const int* hdr;
  const int4* tiles;
  const int* sorted;
  const int64_t* expert_meta;  // [Kl, 6]: gu_code, dn_code, gu_st_off, dn_st_off, gu_sr_off, dn_sr_off
  const uint32_t* gu_streams;
  const uint32_t* dn_streams;
  const float* gu_srow;
  const float* dn_srow;
  const uint32_t* gu_out_signs;
  const uint32_t* dn_out_signs;
  const uint32_t* dn_sign_in;
  int dn_sign_per_expert;
  const int8_t* opnd;   // gate_up: xq [M, D]; down: aq [A, I]
  const float* oscale;  // block-128 scales: [M, D/128] or [A, I/128]
  const int* osum;      // block-128 sums:   [M, D/128] or [A, I/128]
  float* ar;            // gate_up out (dn_rot_in > 128): rotated down input fp32 [A, I]
  int8_t* aq_out;       // gate_up fused A8 out (dn_rot_in <= 128): int8 [A, I] in r2
  float* as_out;        // gate_up fused A8 scales: fp32 [A, I/128]
  int* asum_out;        // gate_up fused A8 sums:   int32 [A, I/128]
  int16_t* y;           // down out: int16 [A, yrows]
  float* yscale;        //           fp32 [A, D/128]
  int* kcnt;
  int* parts;
  int* qcnt;            // dynamic 1-word atomic work queue counter in hdr
  int T, D, I, pass, ycap, smax, fuse_quant;
  int gu_rot_out, dn_rot_in, dn_rot_out;
  int blk0, nblk, yrows;
  float limit;
};

template <int TR, int NST>
struct GemmSmem {
  static constexpr int KSTEP = 4;                     // 4 K-tiles = 64 K-elements = 2 MMAs per stage
  // Fixed 128B-aligned header at offset 0: row_idx[TR] (TR*4 B), flag (4 B), s_u (4 B).
  // TR=8 -> 128 B (40 B used); TR=32 -> 256 B (136 B used). Preserves 128B bank alignment for payload.
  static constexpr uint32_t HDR_BYTES = (TR == 8) ? 128u : 256u;
  static constexpr uint32_t AST = TR * 64;            // operand bytes per stage
  static constexpr uint32_t WMAX_BYTES = 48u * 256u;  // worst-case fq6 (W=48): 12288 B/stage
  static constexpr uint32_t STG_MAX = AST + WMAX_BYTES;
  static constexpr uint32_t RING_MAX = NST * STG_MAX;
  static constexpr uint32_t ZS_BYTES = 8u * kZsTok * 4u;  // 8320 B (unioned with RING)
  static constexpr uint32_t UNION_BYTES = RING_MAX > ZS_BYTES ? RING_MAX : ZS_BYTES;
  static constexpr int SMEM = int(HDR_BYTES + UNION_BYTES);

  static_assert(HDR_BYTES >= uint32_t(TR * 4 + 8) && (HDR_BYTES % 16u) == 0u,
                "GemmSmem header must hold row_idx[TR]+flag+s_u and be 16B-aligned");

  // Dynamic shared memory size for a layer whose widest code uses `max_w` u32 words per 16x16 tile.
  // max_w <= 0 (or > 48) defaults to 48 (fq6 / plain8 max).
  // For decode (TR=8, NST=4): 128 + max(4 * (512 + 256 * max_w), 8320).
  static constexpr int smem_bytes(int max_w) {
    const int w = (max_w <= 0 || max_w > 48) ? 48 : max_w;
    const uint32_t ring = uint32_t(NST) * (AST + uint32_t(w) * 256u);
    const uint32_t u = ring > ZS_BYTES ? ring : ZS_BYTES;
    return int(HDR_BYTES + u);
  }
};

// Single per-unit setup computed ONCE before `switch (code)` so NVCC LICM never hoists 15x code constants.
struct KLoopSetup {
  const char* a_src;
  const char* w_src0;
  const char* w_src1;
  const char* w_src2;
  int64_t w_adv;
  uint32_t offA_g0;
  uint32_t offB_g0;
  uint32_t a_dst;
  uint32_t q00, q01, q10, q11;
  uint32_t sh, K0_lane, K1_lane, vsh;
  uint32_t fa0, fshA, fshB, fmaskA, fmaskB;
};

// Compile-time branchless coarse + fused Vernier fine ALU for one 4-byte quad (wrapping u32, FORMAT.md §2.1).
// Keeps SM80 MUL/INT pipe balance via SWAR IMAD(-15) (`A - 15*hiA`, carry-free <= 30/byte) + fused ROTL fine scaling.
template <int CODE>
__device__ __forceinline__ uint32_t decode_quad_alu(uint32_t s, uint32_t fa, uint32_t fb_w, const KLoopSetup& st) {
  using CT = CodeTraits<CODE>;
  if constexpr (CT::L == 24) s &= 0x00FFFFFFu;
  if constexpr (CT::fb == 0) {
    if constexpr (CT::mode() == kModeQ3) {  // fq2, fq2p5
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else if constexpr (CT::mode() == kModeQ2) {  // fq1p25, fq1p5, fq1p75
      const uint32_t A = s * st.K0_lane;
      return A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (CT::mode() == kModeU4V8) {  // fq1
      return ((s * st.K0_lane) >> st.vsh) & 0x0F0F0F0Fu;
    } else if constexpr (CT::mode() == kModeV16Tern) {  // fq0p75
      const uint32_t A = s * st.K0_lane;
      return ((A - ((A >> 1) & 0x55555555u)) >> st.vsh) & 0x03030303u;
    } else {  // kModeV16Lin (fq0p5)
      return ((s * st.K0_lane) >> st.vsh) & 0x03030303u;
    }
  } else if constexpr (CT::fb == 3) {  // fq5: 4*Q3 + 7*f3
    const uint32_t A = s * st.K0_lane;
    const uint32_t B = s * st.K1_lane;
    const uint32_t c = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    const uint32_t f = ((fa >> st.fshA) & st.fmaskA) | ((fb_w >> st.fshB) & st.fmaskB);
    return (c << 2) + 7u * f;
  } else {
    // Fused ROTL fine-bit scaling (2 ops, zero <<2 / <<3 shift, 0-bit exact across all 4 byte lanes).
    const uint32_t f_sc = __funnelshift_l(fa, fa, st.fshA) & CT::fmask_scaled();
    if constexpr (CT::mode() == kModeQ2) {  // fq3 (delta=8), fq3p5 (delta=4): carry-free cA<=30 + f_sc<=12
      const uint32_t A = s * st.K0_lane;
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + f_sc;
    } else if constexpr (CODE == 10 || CODE == 11) {  // fq4, fq4p5: carry-free cA<=30 + loB<=15 + f_sc<=12 via IADD3
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      const uint32_t cA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      return cA + (B & 0x0F0F0F0Fu) + f_sc;
    } else if constexpr (CODE == 13) {  // fq5p5: 3*Q3 + f4
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      const uint32_t c = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
      return 3u * c + f_sc;
    } else {  // CODE == 14 (fq6): carry-free cA<=30, cB<=30 -> 3*(cA+cB) + f_sc <= 240
      const uint32_t A = s * st.K0_lane;
      const uint32_t B = s * st.K1_lane;
      const uint32_t cA = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t cB = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
      return 3u * (cA + cB) + f_sc;
    }
  }
}

// Decode one tile (two quads -> a0, a1) at immediate offset OFF from stage base.
// Issues all 4 coarse + 2..4 fine LDS up front before ALU (keeps peak temp regs ultra-lean for OCC=3).
template <int CODE, uint32_t OFF>
__device__ __forceinline__ void decode_tile_imm(uint32_t p00, uint32_t p01, uint32_t p10, uint32_t p11, uint32_t pfa,
                                                const KLoopSetup& st, uint32_t& a0, uint32_t& a1) {
  using CT = CodeTraits<CODE>;
  const uint32_t w00 = lds32_imm<OFF>(p00);
  const uint32_t w01 = lds32_imm<OFF>(p01);
  const uint32_t w10 = lds32_imm<OFF>(p10);
  const uint32_t w11 = lds32_imm<OFF>(p11);

  if constexpr (CT::fb == 0) {
    a0 = decode_quad_alu<CODE>(__funnelshift_l(w01, w00, st.sh), 0u, 0u, st);
    a1 = decode_quad_alu<CODE>(__funnelshift_l(w11, w10, st.sh), 0u, 0u, st);
  } else if constexpr (CT::fb == 3) {
    // Unpredicated fq5 (fb=3): sub=2,3 hold u1 in fa; sub=6 (u0) and sub=7 (u2) pull u1 via xor-4 shuffle.
    const uint32_t fa_0 = lds32_imm<OFF>(pfa);
    const uint32_t fa_1 = lds32_imm<OFF + CT::fhalf()>(pfa);
    const uint32_t fb_0 = __shfl_xor_sync(0xffffffffu, fa_0, 4);
    const uint32_t fb_1 = __shfl_xor_sync(0xffffffffu, fa_1, 4);
    a0 = decode_quad_alu<CODE>(__funnelshift_l(w01, w00, st.sh), fa_0, fb_0, st);
    a1 = decode_quad_alu<CODE>(__funnelshift_l(w11, w10, st.sh), fa_1, fb_1, st);
  } else {
    const uint32_t fa_0 = lds32_imm<OFF>(pfa);
    const uint32_t fa_1 = lds32_imm<OFF + CT::fhalf()>(pfa);
    a0 = decode_quad_alu<CODE>(__funnelshift_l(w01, w00, st.sh), fa_0, 0u, st);
    a1 = decode_quad_alu<CODE>(__funnelshift_l(w11, w10, st.sh), fa_1, 0u, st);
  }
}

// Compile-time specialized block-128 inner K-loop for one FITQ 2.0 CODE (0..14).
template <int CODE, bool GU, int TR, int NST, int G>
__device__ __forceinline__ void run_kloop(const GemmParams& p, const uint32_t sm, KLoopSetup st, const int* row_idx,
                                          int nb_K, int b_lo, int b_cnt, float (&facc)[2][G][4]) {
  using Sm = GemmSmem<TR, NST>;
  using CT = CodeTraits<CODE>;
  constexpr uint32_t AST = Sm::AST;
  constexpr int OVEC_G = 8 * G * 4;  // exact multiple of 32 (32, 64, 128) -> warp-uniform full 16B cp.async
  constexpr int WVEC = CT::WVEC;
  constexpr uint32_t STG = AST + CT::WBYTES;
  constexpr uint32_t RING = uint32_t(NST) * STG;
  constexpr uint32_t J_STRIDE = GU ? CT::j_stride_gu : CT::j_stride_dn;
  constexpr uint32_t KT_STRIDE = CT::kt_stride;
  constexpr uint32_t kBiasBits = 0x4B400000u;  // 12582912.0f = 1.5 * 2^23 (ULP=1.0 for |v| <= 2^22-1)
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31;
  const int nchunk = b_cnt * 2;
  const uint32_t w_dst0 = sm + AST + uint32_t(tid * 16);

  uint32_t ld_off = 0;
  auto load = [&]() {
    if (tid < OVEC_G) {
      cp16_full(st.a_dst + ld_off, st.a_src);
      st.a_src += 64;
    }
    if constexpr (WVEC >= 256) {
      cp16_full(w_dst0 + ld_off, st.w_src0);
      st.w_src0 += st.w_adv;
    } else {
      if (tid < WVEC) {
        cp16_full(w_dst0 + ld_off, st.w_src0);
        st.w_src0 += st.w_adv;
      }
    }
    if constexpr (WVEC > 256) {
      if constexpr (WVEC >= 512) {
        cp16_full(w_dst0 + 4096u + ld_off, st.w_src1);
        st.w_src1 += st.w_adv;
      } else {
        if (tid + 256 < WVEC) {
          cp16_full(w_dst0 + 4096u + ld_off, st.w_src1);
          st.w_src1 += st.w_adv;
        }
      }
    }
    if constexpr (WVEC > 512) {
      if constexpr (WVEC >= 768) {
        cp16_full(w_dst0 + 8192u + ld_off, st.w_src2);
        st.w_src2 += st.w_adv;
      } else {
        if (tid + 512 < WVEC) {
          cp16_full(w_dst0 + 8192u + ld_off, st.w_src2);
          st.w_src2 += st.w_adv;
        }
      }
    }
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3;
  const int c2_lane = lane & 3;

  int iacc[2][G][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        iacc[j][g][i] = 0;
        facc[j][g][i] = 0.0f;
      }

  auto compute_stage = [&](uint32_t rd) {
    const uint32_t srd = sm + rd;
    const uint32_t p00 = st.q00 + rd, p01 = st.q01 + rd, p10 = st.q10 + rd, p11 = st.q11 + rd;
    const uint32_t pfa = st.fa0 + rd;
    if constexpr (G == 1) {
      uint32_t b1[4];
      ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
      uint32_t a[4];
      // hf = 0, j = 0
      decode_tile_imm<CODE, 0u>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      decode_tile_imm<CODE, KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[0][0], a, b1[0], b1[1]);
      // hf = 0, j = 1
      decode_tile_imm<CODE, J_STRIDE>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      decode_tile_imm<CODE, J_STRIDE + KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[1][0], a, b1[0], b1[1]);
      // hf = 1, j = 0
      decode_tile_imm<CODE, 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      decode_tile_imm<CODE, 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[0][0], a, b1[2], b1[3]);
      // hf = 1, j = 1
      decode_tile_imm<CODE, J_STRIDE + 2u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[0], a[1]);
      decode_tile_imm<CODE, J_STRIDE + 3u * KT_STRIDE>(p00, p01, p10, p11, pfa, st, a[2], a[3]);
      mma_u8s8(iacc[1][0], a, b1[2], b1[3]);
    } else {
      auto run_hf = [&]<int HF>() {
        constexpr uint32_t K0 = uint32_t(2 * HF) * KT_STRIDE;
        constexpr uint32_t K1 = uint32_t(2 * HF + 1) * KT_STRIDE;
        uint32_t a0[4], a1[4];
        decode_tile_imm<CODE, K0>(p00, p01, p10, p11, pfa, st, a0[0], a0[1]);
        decode_tile_imm<CODE, K1>(p00, p01, p10, p11, pfa, st, a0[2], a0[3]);
        decode_tile_imm<CODE, J_STRIDE + K0>(p00, p01, p10, p11, pfa, st, a1[0], a1[1]);
        decode_tile_imm<CODE, J_STRIDE + K1>(p00, p01, p10, p11, pfa, st, a1[2], a1[3]);
        const uint32_t vec = uint32_t(((2 * HF + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G; g += 2) {
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          mma_u8s8(iacc[0][g], a0, b[0], b[1]);
          mma_u8s8(iacc[1][g], a1, b[0], b[1]);
          mma_u8s8(iacc[0][g + 1], a0, b[2], b[3]);
          mma_u8s8(iacc[1][g + 1], a1, b[2], b[3]);
        }
        if constexpr (G % 2 == 1) {
          uint32_t b[2];
          ldm2(srd + uint32_t((8 * (G - 1) + lr) * 64) + vec, b);
          mma_u8s8(iacc[0][G - 1], a0, b[0], b[1]);
          mma_u8s8(iacc[1][G - 1], a1, b[0], b[1]);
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
    // ---- Stage 0 of block b (K-elements 0..63)
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST - 1 < nchunk) load();
    cp_commit();
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    // ---- Stage 1 of block b (K-elements 64..127)
    cp_wait<NST - 2>();
    __syncthreads();
    if (2 * b + NST < nchunk) load();
    cp_commit();

    // For G==1 (decode), issue block-b __ldg scale/sum prefetches BEFORE stage 1 compute so latency hides 100%.
    float sA_0 = 0.0f, sB_0 = 0.0f;
    int sumA_0 = 0, sumB_0 = 0;
    if constexpr (G == 1) {
      const uint32_t iA = st.offA_g0 + uint32_t(b);
      const uint32_t iB = st.offB_g0 + uint32_t(b);
      sA_0 = __ldg(p.oscale + iA);
      sB_0 = __ldg(p.oscale + iB);
      sumA_0 = __ldg(p.osum + iA);
      sumB_0 = __ldg(p.osum + iB);
    }

    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    // ---- Bit-exact zero-I2F block-128 integer-centered flush into FP32 facc
    // Max |v| <= 128 * 229 * 127 = 3,722,624 < 2^22 = 4,194,304 across all 15 codes:
    // __uint_as_float(0x4B400000u + v) - 12582912.0f is 0-bit identical to float(v) with zero I2F stalls.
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
        const int idxA = row_idx[8 * g + 2 * c2_lane];
        const int idxB = row_idx[8 * g + 2 * c2_lane + 1];
        sA_v = __ldg(p.oscale + int64_t(idxA) * nb_K + blk_k);
        sB_v = __ldg(p.oscale + int64_t(idxB) * nb_K + blk_k);
        sumA_v = __ldg(p.osum + int64_t(idxA) * nb_K + blk_k);
        sumB_v = __ldg(p.osum + int64_t(idxB) * nb_K + blk_k);
      }

      if constexpr ((CT::c2 & 1) == 0) {
        constexpr uint32_t c_int = uint32_t(CT::c2 >> 1);
        const uint32_t mbA = kBiasBits - c_int * uint32_t(sumA_v);
        const uint32_t mbB = kBiasBits - c_int * uint32_t(sumB_v);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float v0 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][0]) + mbA), kBiasF);
          const float v1 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][1]) + mbB), kBiasF);
          const float v2 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][2]) + mbA), kBiasF);
          const float v3 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][3]) + mbB), kBiasF);
          facc[j][g][0] = fmaf(v0, sA_v, facc[j][g][0]);
          facc[j][g][1] = fmaf(v1, sB_v, facc[j][g][1]);
          facc[j][g][2] = fmaf(v2, sA_v, facc[j][g][2]);
          facc[j][g][3] = fmaf(v3, sB_v, facc[j][g][3]);
          iacc[j][g][0] = 0;
          iacc[j][g][1] = 0;
          iacc[j][g][2] = 0;
          iacc[j][g][3] = 0;
        }
      } else {
        const uint32_t mbA = kBiasBits - uint32_t(CT::c2) * uint32_t(sumA_v);
        const uint32_t mbB = kBiasBits - uint32_t(CT::c2) * uint32_t(sumB_v);
        const float hsA = 0.5f * sA_v, hsB = 0.5f * sB_v;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t u0 = uint32_t(iacc[j][g][0]);
          const uint32_t u1 = uint32_t(iacc[j][g][1]);
          const uint32_t u2 = uint32_t(iacc[j][g][2]);
          const uint32_t u3 = uint32_t(iacc[j][g][3]);
          const float v0 = __fsub_rn(__uint_as_float(u0 + u0 + mbA), kBiasF);
          const float v1 = __fsub_rn(__uint_as_float(u1 + u1 + mbB), kBiasF);
          const float v2 = __fsub_rn(__uint_as_float(u2 + u2 + mbA), kBiasF);
          const float v3 = __fsub_rn(__uint_as_float(u3 + u3 + mbB), kBiasF);
          facc[j][g][0] = fmaf(v0, hsA, facc[j][g][0]);
          facc[j][g][1] = fmaf(v1, hsB, facc[j][g][1]);
          facc[j][g][2] = fmaf(v2, hsA, facc[j][g][2]);
          facc[j][g][3] = fmaf(v3, hsB, facc[j][g][3]);
          iacc[j][g][0] = 0;
          iacc[j][g][1] = 0;
          iacc[j][g][2] = 0;
          iacc[j][g][3] = 0;
        }
      }
    }
  }
}

// Native SM80 Tensor-Core plain8 (code_id == 15, tiled uint8 [N/16][K/64][16][64]) inner K-loop (P0-2).
// Uses NST_P8=3 (TR=8: 50,688 B <= 51,200 B) / NST_P8=2 (TR=32: 36,864 B <= 43,008 B) inside existing SMEM!
// Layout: byte(n, k) = (n / 16) * 16 * K + (k / 64) * 1024 + (n % 16) * 64 + (k % 64), so one ring stage (64 K-bytes)
// of 16 output rows is a single contiguous 1 KiB run. fast2_supported() guarantees K % 64 == 0 (D % 256, I % 128).
template <bool GU, int TR, int NST, int G>
__device__ __forceinline__ void run_kloop_plain8(const GemmParams& p, const uint32_t sm, const uint32_t* streams_e,
                                                 const char* a_src, uint32_t a_dst, uint32_t offA_g0, uint32_t offB_g0,
                                                 const int* row_idx, int blk, int K, int nb_K, int b_lo, int b_cnt,
                                                 float (&facc)[2][G][4]) {
  using Sm = GemmSmem<TR, NST>;
  constexpr int NST_P8 = (TR == 8) ? 3 : 2;
  constexpr uint32_t AST = Sm::AST;
  constexpr int OVEC_G = 8 * G * 4;
  constexpr uint32_t WBYTES_P8 = 256u * 64u;  // 256 output rows x 64 K-bytes = 16,384 B/stage
  constexpr uint32_t STG = AST + WBYTES_P8;
  constexpr uint32_t RING = uint32_t(NST_P8) * STG;
  static_assert(RING <= Sm::UNION_BYTES, "plain8 ring must fit within existing GemmSmem");
  constexpr uint32_t J_OFF = GU ? 8192u : 1024u;
  constexpr uint32_t kBiasBits = 0x4B400000u;
  constexpr float kBiasF = 12582912.0f;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nchunk = b_cnt * 2;
  const int k0 = b_lo * 128;

  // Every row base below is a multiple of 128 rows, so only r_sub (0..63) selects the row inside a 16-row band.
  const int r_sub = tid >> 2, c = tid & 3;
  const int64_t band_bytes = int64_t(16) * K;  // one 16-row band: K/64 tiles x 1024 B
  const int64_t r64_bytes = 4 * band_bytes;    // +64 output rows = +4 bands
  const char* wbase = reinterpret_cast<const char*>(streams_e) + (r_sub >> 4) * band_bytes +
                      int64_t(k0 >> 6) * 1024 + (r_sub & 15) * 64 + c * 16;
  const char* w_src0 = wbase + int64_t((GU ? 8 : 16) * blk) * band_bytes;
  const char* w_src2 = wbase + int64_t(GU ? ((p.I >> 4) + 8 * blk) : (16 * blk + 8)) * band_bytes;
  const uint32_t w_dst0 = sm + AST + uint32_t(r_sub * 64 + ((c ^ ((r_sub >> 1) & 3)) * 16));

  uint32_t ld_off = 0;
  auto load = [&]() {
    if (tid < OVEC_G) {
      cp16_full(a_dst + ld_off, a_src);
      a_src += 64;
    }
    cp16_full(w_dst0 + ld_off, w_src0);
    cp16_full(w_dst0 + 4096u + ld_off, w_src0 + r64_bytes);
    cp16_full(w_dst0 + 8192u + ld_off, w_src2);
    cp16_full(w_dst0 + 12288u + ld_off, w_src2 + r64_bytes);
    w_src0 += 1024;  // next 64 K-elements = next tile of the same band
    w_src2 += 1024;
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  const int wr_loc = lane & 15, w_swz = (wr_loc >> 1) & 3;
  const int wc0 = lane >> 4, wc1 = 2 + (lane >> 4);
  const uint32_t wa0 = sm + AST + uint32_t(((GU ? 16 : 32) * warp + wr_loc) * 64 + ((wc0 ^ w_swz) * 16));
  const uint32_t wa1 = sm + AST + uint32_t(((GU ? 16 : 32) * warp + wr_loc) * 64 + ((wc1 ^ w_swz) * 16));
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3;
  const int c2_lane = lane & 3;

  int iacc[2][G][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        iacc[j][g][i] = 0;
        facc[j][g][i] = 0.0f;
      }

  auto compute_stage = [&](uint32_t rd) {
    const uint32_t srd = sm + rd;
    if constexpr (G == 1) {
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
        for (int g = 0; g + 1 < G; g += 2) {
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
          mma_u8s8(iacc[0][g], a0, b[0], b[1]);
          mma_u8s8(iacc[1][g], a1, b[0], b[1]);
          mma_u8s8(iacc[0][g + 1], a0, b[2], b[3]);
          mma_u8s8(iacc[1][g + 1], a1, b[2], b[3]);
        }
        if constexpr (G % 2 == 1) {
          uint32_t b[2];
          ldm2(srd + uint32_t((8 * (G - 1) + lr) * 64) + vec, b);
          mma_u8s8(iacc[0][G - 1], a0, b[0], b[1]);
          mma_u8s8(iacc[1][G - 1], a1, b[0], b[1]);
        }
      };
      run_hf.template operator()<0>();
      run_hf.template operator()<1>();
    }
  };

#pragma unroll
  for (int stg = 0; stg < NST_P8 - 1; ++stg) {
    if (stg < nchunk) load();
    cp_commit();
  }

  uint32_t rd = 0;
  for (int b = 0; b < b_cnt; ++b) {
    cp_wait<NST_P8 - 2>();
    __syncthreads();
    if (2 * b + NST_P8 - 1 < nchunk) load();
    cp_commit();
    compute_stage(rd);
    rd = (rd + STG == RING) ? 0u : rd + STG;

    cp_wait<NST_P8 - 2>();
    __syncthreads();
    if (2 * b + NST_P8 < nchunk) load();
    cp_commit();

    float sA_0 = 0.0f, sB_0 = 0.0f;
    int sumA_0 = 0, sumB_0 = 0;
    if constexpr (G == 1) {
      const uint32_t iA = offA_g0 + uint32_t(b);
      const uint32_t iB = offB_g0 + uint32_t(b);
      sA_0 = __ldg(p.oscale + iA);
      sB_0 = __ldg(p.oscale + iB);
      sumA_0 = __ldg(p.osum + iA);
      sumB_0 = __ldg(p.osum + iB);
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
        const int idxA = row_idx[8 * g + 2 * c2_lane];
        const int idxB = row_idx[8 * g + 2 * c2_lane + 1];
        sA_v = __ldg(p.oscale + int64_t(idxA) * nb_K + blk_k);
        sB_v = __ldg(p.oscale + int64_t(idxB) * nb_K + blk_k);
        sumA_v = __ldg(p.osum + int64_t(idxA) * nb_K + blk_k);
        sumB_v = __ldg(p.osum + int64_t(idxB) * nb_K + blk_k);
      }
      const uint32_t mbA = kBiasBits - (uint32_t(sumA_v) << 7);
      const uint32_t mbB = kBiasBits - (uint32_t(sumB_v) << 7);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float v0 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][0]) + mbA), kBiasF);
        const float v1 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][1]) + mbB), kBiasF);
        const float v2 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][2]) + mbA), kBiasF);
        const float v3 = __fsub_rn(__uint_as_float(uint32_t(iacc[j][g][3]) + mbB), kBiasF);
        facc[j][g][0] = fmaf(v0, sA_v, facc[j][g][0]);
        facc[j][g][1] = fmaf(v1, sB_v, facc[j][g][1]);
        facc[j][g][2] = fmaf(v2, sA_v, facc[j][g][2]);
        facc[j][g][3] = fmaf(v3, sB_v, facc[j][g][3]);
        iacc[j][g][0] = 0;
        iacc[j][g][1] = 0;
        iacc[j][g][2] = 0;
        iacc[j][g][3] = 0;
      }
    }
  }
}

// One persistent work unit = one row tile (<= 8*G operand rows of one expert) x 256 output rows x one K-split.
template <bool GU, int TR, int NST, int G>
__device__ __forceinline__ void run_unit(const GemmParams& p, unsigned char* smraw, const uint32_t sm,
                                         const int4 tile, const int blk, const int S, const int s, const int ub) {
  using Sm = GemmSmem<TR, NST>;
  constexpr int KSTEP = Sm::KSTEP;
  constexpr int OVEC_G = 8 * G * 4;
  constexpr uint32_t AST = Sm::AST;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e = tile.x, first = tile.y, rows = tile.z;
  const int64_t* em = p.expert_meta + int64_t(e) * 6;
  const int code = int(em[GU ? 0 : 1]);
  if (code < 0 || code >= kNumCodes) __trap();  // P0-2: never silently skip writing outputs!

  const uint32_t* streams_e = (GU ? p.gu_streams : p.dn_streams) + em[GU ? 2 : 3];
  const float* srow_e = (GU ? p.gu_srow : p.dn_srow) + em[GU ? 4 : 5];

  const int K = GU ? p.D : p.I;
  const int NT_mat = (GU ? (2 * p.I) : p.D) >> 4;
  const int nb_K = K >> 7;
  // Uneven block-128 split-K: supports any nb_K >= 2*S (e.g., I=1152 -> nb_K=9 splits 4+5 for S=2).
  const int b_lo = (s * nb_K) / S;
  const int b_hi = ((s + 1) * nb_K) / S;
  const int b_cnt = b_hi - b_lo;
  const int kt0 = b_lo * 8;

  int* row_idx = reinterpret_cast<int*>(smraw);
  int* flag = row_idx + TR;
  float* zs = reinterpret_cast<float*>(smraw + Sm::HDR_BYTES);

  if constexpr (G > 1) {
    if (tid < 8 * G) {
      const int rs = tid < rows ? tid : 0;
      row_idx[tid] = GU ? (p.sorted[first + rs] / p.T) : (first + rs);
    }
  }

  // ---- Build single shared KLoopSetup ONCE before `switch (code)` (zero 15x LICM hoisting!).
  KLoopSetup st{};
  st.a_src = reinterpret_cast<const char*>(p.opnd);
  st.a_dst = sm;
  if (tid < OVEC_G) {
    const int r = tid >> 2, c = tid & 3;
    const int rs = r < rows ? r : 0;
    const int64_t idx = GU ? int64_t(p.sorted[first + rs] / p.T) : int64_t(first + rs);
    st.a_src = reinterpret_cast<const char*>(p.opnd) + idx * K + int64_t(kt0) * 16 + c * 16;
    st.a_dst = sm + uint32_t(r * 64 + ((c ^ ((r >> 1) & 3)) * 16));
  }

  if constexpr (G == 1) {
    const int c2_lane = lane & 3;
    const int rA = 2 * c2_lane, rB = rA + 1;
    const int rsA = rA < rows ? rA : 0;
    const int rsB = rB < rows ? rB : 0;
    const int idxA = GU ? (p.sorted[first + rsA] / p.T) : (first + rsA);
    const int idxB = GU ? (p.sorted[first + rsB] / p.T) : (first + rsB);
    st.offA_g0 = static_cast<uint32_t>(int64_t(idxA) * nb_K + b_lo);
    st.offB_g0 = static_cast<uint32_t>(int64_t(idxB) * nb_K + b_lo);
  }

  float facc[2][G][4];
  if (code == kPlain8CodeId) {
    run_kloop_plain8<GU, TR, NST, G>(p, sm, streams_e, st.a_src, st.a_dst, st.offA_g0, st.offB_g0, row_idx, blk, K,
                                     nb_K, b_lo, b_cnt, facc);
  } else {
    const int W = code_words(code);
    const int V = code_v(code);
    const int Wc = code_wc(code);
    const int kSc = code_ksc(code);
    const int fb = code_fbits(code);
    const int mode = code_mode(code);

    const int WVEC = 16 * W;
    const char* wbase = reinterpret_cast<const char*>(streams_e + int64_t(kt0) * NT_mat * W);
    st.w_adv = int64_t(KSTEP) * NT_mat * W * 4;
    const int i_tiles = p.I >> 4;
    const uint32_t div_hw = kDivHalfW[code];
    auto make_wsrc = [&](int wv) -> const char* {
      if constexpr (GU) {
        const int v_half = 2 * W;
        const int kh = int((uint32_t(wv >> 2) * div_hw) >> 16);
        const int kt_loc = kh >> 1;
        const int half = kh & 1;
        const int iv = wv - kh * v_half;
        const int nt0 = half * i_tiles + 8 * blk;
        return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
      } else {
        const int v_kt = 4 * W;
        const int kt_loc = int((uint32_t(wv >> 3) * div_hw) >> 16);
        const int iv = wv - kt_loc * v_kt;
        const int nt0 = 16 * blk;
        return wbase + (int64_t(kt_loc) * NT_mat + nt0) * W * 4 + iv * 16;
      }
    };
    st.w_src0 = (tid < WVEC) ? make_wsrc(tid) : wbase;
    st.w_src1 = (tid + 256 < WVEC) ? make_wsrc(tid + 256) : wbase;
    st.w_src2 = (tid + 512 < WVEC) ? make_wsrc(tid + 512) : wbase;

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

    const uint32_t wb = sm + AST + uint32_t((GU ? warp : 2 * warp) * 4 * W);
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
      st.fshA = uint32_t((3 - (lane & 7)) & 31);  // ROTL for delta=8 (<< 3)
    } else if (fb == 2) {
      st.fa0 += uint32_t(4 * (lane >> 2));
      st.fshA = uint32_t((2 - 2 * (lane & 3)) & 31);  // ROTL for delta=4 (<< 2)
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
      st.fshA = uint32_t((2 - 4 * (lane & 1)) & 31);  // ROTL for delta=4 (<< 2)
    }

    switch (code) {
      case 0:  run_kloop<0,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 1:  run_kloop<1,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 2:  run_kloop<2,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 3:  run_kloop<3,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 4:  run_kloop<4,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 5:  run_kloop<5,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 6:  run_kloop<6,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 7:  run_kloop<7,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 8:  run_kloop<8,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 9:  run_kloop<9,  GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 10: run_kloop<10, GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 11: run_kloop<11, GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 12: run_kloop<12, GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      case 13: run_kloop<13, GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
      default: run_kloop<14, GU, TR, NST, G>(p, sm, st, row_idx, nb_K, b_lo, b_cnt, facc); break;
    }
  }

  cp_wait<0>();
  __syncthreads();

  // ---- Deterministic, PTX-coherent, self-resetting split-K merge (fixed split order 0..S-1, P0-1).
  if constexpr (G == 1) {
    if (S > 1) {
      float4* mine = reinterpret_cast<float4*>(p.parts + (int64_t(ub) * S + s) * kPartInts + tid * 8);
      mine[0] = make_float4(facc[0][0][0], facc[0][0][1], facc[0][0][2], facc[0][0][3]);
      mine[1] = make_float4(facc[1][0][0], facc[1][0][1], facc[1][0][2], facc[1][0][3]);
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        const bool last = (atomic_add_acq_rel_gpu(p.kcnt + ub, 1) == S - 1);
        if (last) atomicExch(p.kcnt + ub, 0);
        flag[0] = last ? 1 : 0;
      }
      __syncthreads();
      if (!flag[0]) return;
      facc[0][0][0] = facc[0][0][1] = facc[0][0][2] = facc[0][0][3] = 0.0f;
      facc[1][0][0] = facc[1][0][1] = facc[1][0][2] = facc[1][0][3] = 0.0f;
      for (int o = 0; o < S; ++o) {
        const float4* oth = reinterpret_cast<const float4*>(p.parts + (int64_t(ub) * S + o) * kPartInts + tid * 8);
        const float4 x0 = ldg_cg_f4(oth + 0), x1 = ldg_cg_f4(oth + 1);
        facc[0][0][0] += x0.x;
        facc[0][0][1] += x0.y;
        facc[0][0][2] += x0.z;
        facc[0][0][3] += x0.w;
        facc[1][0][0] += x1.x;
        facc[1][0][1] += x1.y;
        facc[1][0][2] += x1.z;
        facc[1][0][3] += x1.w;
      }
    }
  }

  // ---- Shared epilogue: unit * s_row (FP32) -> R_out^-1 -> (GU: SwiGLU + down R_in | DN: int16 + yscale).
  const float unit = __uint_as_float(kUnitBits[code]);
  const int rot_out = GU ? p.gu_rot_out : p.dn_rot_out;
  const uint32_t* osign = nullptr;
  if (rot_out > 1) {
    osign = GU ? (p.gu_out_signs + int64_t(e) * ((2 * p.I) >> 5)) : (p.dn_out_signs + int64_t(e) * (p.D >> 5));
  }

  const int rq = lane >> 2, c2_lane = lane & 3;
  float usr[2][2];
  int zrow[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int g0 = GU ? (j ? p.I : 0) + 128 * blk + 16 * warp + rq : 256 * blk + 32 * warp + 16 * j + rq;
    zrow[j] = GU ? 128 * j + 16 * warp + rq : 32 * warp + 16 * j + rq;
    usr[j][0] = unit * __ldg(srow_e + g0);
    usr[j][1] = unit * __ldg(srow_e + g0 + 8);
  }
  const float rso = dscale(rot_out);

  int rin = 1;
  float rsi = 1.0f;
  const uint32_t* dsign = nullptr;
  if constexpr (GU) {
    rin = min(128, p.dn_rot_in);
    // Defer dscale when dn_rot_in > 128 so quant_kernel applies dscale(dn_rot_in) once (P1-7: zero double-rounding).
    rsi = (p.dn_rot_in <= 128) ? dscale(rin) : 1.0f;
    if (p.dn_rot_in > 1) {
      dsign = p.dn_sign_per_expert ? (p.dn_sign_in + int64_t(e) * (p.I >> 5)) : p.dn_sign_in;
    }
  }

#pragma unroll
  for (int g = 0; g < G; ++g) {
    {
      float* zA = zs + (2 * c2_lane) * kZsTok;
      float* zB = zA + kZsTok;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        zA[zrow[j]] = facc[j][g][0] * usr[j][0];
        zB[zrow[j]] = facc[j][g][1] * usr[j][0];
        zA[zrow[j] + 8] = facc[j][g][2] * usr[j][1];
        zB[zrow[j] + 8] = facc[j][g][3] * usr[j][1];
      }
    }
    __syncthreads();
    if (8 * g + warp < rows) {
      const int64_t pos = int64_t(first) + 8 * g + warp;
      const float* zt = zs + warp * kZsTok + 4 * lane;
      if constexpr (GU) {
        const float4 gq = *reinterpret_cast<const float4*>(zt);
        const float4 uq = *reinterpret_cast<const float4*>(zt + 128);
        float gv[4] = {gq.x, gq.y, gq.z, gq.w}, uv[4] = {uq.x, uq.y, uq.z, uq.w};
        fwht4x32(gv, lane, rot_out);
        fwht4x32(uv, lane, rot_out);
        uint32_t ng = 0u, nu = 0u, nd = 0u;
        if (rot_out > 1) {
          ng = sign_nib(osign, 128 * blk + 4 * lane);
          nu = sign_nib(osign, p.I + 128 * blk + 4 * lane);
        }
        if (p.dn_rot_in > 1) nd = sign_nib(dsign, 128 * blk + 4 * lane);
        float av[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float gg = flip_sign(gv[i] * rso, ng >> i);
          float uu = flip_sign(uv[i] * rso, nu >> i);
          if (p.limit > 0.f) {
            if (gg > p.limit) gg = p.limit;
            if (uu < -p.limit) uu = -p.limit;
            if (uu > p.limit) uu = p.limit;
          }
          av[i] = flip_sign((gg / (1.0f + expf(-gg))) * uu, nd >> i);
        }
        fwht4x32(av, lane, rin);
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
      } else {
        const int64_t yp = pos - int64_t(p.pass) * p.ycap;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const float4 q4 = *reinterpret_cast<const float4*>(zt + 128 * hf);
          float v[4] = {q4.x, q4.y, q4.z, q4.w};
          fwht4x32(v, lane, rot_out);
          const int r0 = 256 * blk + 128 * hf + 4 * lane;
          const uint32_t nb_s = rot_out > 1 ? sign_nib(osign, r0) : 0u;
          float m = 0.f, nf = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            v[i] = flip_sign(v[i] * rso, nb_s >> i);
            m = fmaxf(m, fabsf(v[i]));
            nf += v[i] * 0.f;
          }
#pragma unroll
          for (int d = 16; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
            nf += __shfl_xor_sync(0xffffffffu, nf, d);
          }
          const float qs = m > 1e-33f ? 32767.0f / m : 0.0f;  // P1-2: avoid +Inf overflow on tiny subnormal/normal m
          int q[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) q[i] = max(-32767, min(32767, __float2int_rn(v[i] * qs)));
          *reinterpret_cast<uint2*>(p.y + yp * p.yrows + (r0 - 256 * p.blk0)) =
              make_uint2((uint32_t(q[0]) & 0xFFFFu) | (uint32_t(q[1]) << 16),
                         (uint32_t(q[2]) & 0xFFFFu) | (uint32_t(q[3]) << 16));
          if (lane == 0) p.yscale[yp * (p.D >> 7) + 2 * blk + hf] = m / 32767.0f + nf;
        }
      }
    }
    __syncthreads();
  }
}

template <bool GU, int TR, int NST, int OCC>
__global__ void __launch_bounds__(kThreads, OCC) gemm_kernel(const GemmParams p) {
  using Sm = GemmSmem<TR, NST>;
  extern __shared__ __align__(16) unsigned char gemm_sm[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(gemm_sm + Sm::HDR_BYTES));
  const int NB = GU ? (p.I >> 7) : p.nblk;
  const int nb_K = (GU ? p.D : p.I) >> 7;
  int t0 = 0, t1 = p.hdr[1];
  if constexpr (!GU) {
    t0 = p.hdr[kPassBase + p.pass];
    t1 = p.hdr[kPassBase + p.pass + 1];
  }
  const int NT = t1 - t0;
  int S = 1;
  if constexpr (TR == 8) {
    const int cap = min(int(gridDim.x), kSplitUnits);
    if (p.smax >= 4 && nb_K >= 8 && NT * NB * 4 <= cap) S = 4;
    else if (p.smax >= 2 && nb_K >= 4 && NT * NB * 2 <= cap) S = 2;
  }
  const int U = NT * NB * S;
  if (U <= 0) return;

  // Round 3b: Static SM-interleaved bijection for Wave 1 (0..Gx-1, zero atomics & 100% SM spread at M=1),
  // falling back to 1-word atomic work stealing for Wave 2+ (u >= Gx) to eliminate heterogeneous mix stragglers.
  const int Gx = int(gridDim.x);
  int u = (Gx % OCC == 0) ? ((int(blockIdx.x) % OCC) * (Gx / OCC) + (int(blockIdx.x) / OCC))
                          : int(blockIdx.x);
  int* s_u = reinterpret_cast<int*>(gemm_sm) + TR + 1;
  for (bool first_iter = true;; first_iter = false) {
    if (!first_iter) {
      if (U <= Gx) break;
      __syncthreads();
      if (threadIdx.x == 0) *s_u = Gx + atomicAdd(p.qcnt, 1);
      __syncthreads();
      u = *s_u;
    }
    if (u >= U) break;
    const int s = u % S, ub = u / S;
    const int blk = (GU ? 0 : p.blk0) + ub % NB;
    const int4 tile = p.tiles[t0 + ub / NB];
    if constexpr (TR == 8) {
      run_unit<GU, TR, NST, 1>(p, gemm_sm, sm, tile, blk, S, s, ub);
    } else {
      const int g_req = (tile.z + 7) >> 3;
      if (g_req <= 1) run_unit<GU, TR, NST, 1>(p, gemm_sm, sm, tile, blk, 1, 0, ub);
      else if (g_req <= 2) run_unit<GU, TR, NST, 2>(p, gemm_sm, sm, tile, blk, 1, 0, ub);
      else run_unit<GU, TR, NST, 4>(p, gemm_sm, sm, tile, blk, 1, 0, ub);
    }
  }
}

// ================================================================ 3. quant: block-128 A8 of rotated down input
struct QuantParams {
  const int* hdr;
  const float* ar;
  int8_t* aq;
  float* as;
  int* asum;
  int I, dn_rot_in;
};

__global__ void __launch_bounds__(1024) quant_kernel(const QuantParams p) {
  extern __shared__ __align__(16) float qav[];
  const int pos = blockIdx.x;
  if (pos >= p.hdr[0]) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5, BD = blockDim.x;
  const int I = p.I, nb = I >> 7;
  const float* row = p.ar + int64_t(pos) * I;
  int8_t* aq_row = p.aq + int64_t(pos) * I;
  float* as_row = p.as + int64_t(pos) * nb;
  int* asum_row = p.asum + int64_t(pos) * nb;

  const bool wide = p.dn_rot_in > 128;
  float pre = 1.0f;
  if (wide) {
    for (int i = tid; i < I; i += BD) qav[i] = row[i];
    __syncthreads();
    for (int h = 128; h < p.dn_rot_in; h <<= 1) {
      for (int i = tid; i < I / 2; i += BD) {
        const int j = (i / h) * 2 * h + (i % h);
        const float a = qav[j], c = qav[j + h];
        qav[j] = a + c;
        qav[j + h] = a - c;
      }
      __syncthreads();
    }
    pre = dscale(p.dn_rot_in);  // P1-7: full dscale applied once (gu epilogue deferred rsi=1.0f when dn_rot_in > 128)
  }

  for (int blk = warp; blk < nb; blk += warps) {
    const int col = 128 * blk + 4 * lane;
    const float4 f = wide ? *reinterpret_cast<const float4*>(qav + col)
                          : *reinterpret_cast<const float4*>(row + col);
    float v[4] = {f.x * pre, f.y * pre, f.z * pre, f.w * pre};
    warp_quant_block128(v, lane, aq_row + 128 * blk, as_row + blk, asum_row + blk);
  }
}

// ================================================================ 5. combine: out[m] = sum_k w[m,k] * y[slot(m,k)]
__global__ void __launch_bounds__(256) combine_kernel(const int16_t* __restrict__ y, const float* __restrict__ yscale,
                                                      const int* __restrict__ slot_of, const float* __restrict__ w,
                                                      int T, int D, int row0, int rows, int ystride,
                                                      __nv_bfloat16* __restrict__ out, int vec) {
  __shared__ int sslot[kMaxTopK];
  __shared__ float sw[kMaxTopK];
  const int m = blockIdx.x, tid = threadIdx.x;
  if (tid < T) {
    sslot[tid] = slot_of[m * T + tid];
    sw[tid] = w[m * T + tid];
  }
  __syncthreads();
  const int nb = D >> 7, b0 = row0 >> 7;
  const int vper = (rows / 8 + int(gridDim.y) - 1) / int(gridDim.y);
  const int v1 = min(rows / 8, (int(blockIdx.y) + 1) * vper);
  for (int v = int(blockIdx.y) * vper + tid; v < v1; v += blockDim.x) {
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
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

template <auto KernelFn>
void set_smem_once(int smem) {
  if (smem <= 48 * 1024) return;
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  const int idx = (dev >= 0 && dev < 64) ? dev : 0;
  static int cached[64] = {0};
  if (cached[idx] >= smem) return;
  C10_CUDA_CHECK(cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cached[idx] = smem;
}

template <bool GU, int TR, int NST, int OCC>
void launch_gemm(const GemmParams& gp, int grid, int max_w, cudaStream_t st) {
  const int smem = GemmSmem<TR, NST>::smem_bytes(max_w);
  set_smem_once<gemm_kernel<GU, TR, NST, OCC>>(smem);
  gemm_kernel<GU, TR, NST, OCC><<<grid, kThreads, smem, st>>>(gp);
}

template <bool GU>
void launch_gemm_class(bool decode, int ctas, const GemmParams& gp, int grid, int max_w, cudaStream_t st) {
  if (!decode) launch_gemm<GU, 32, kNstPrefill, 2>(gp, grid, max_w, st);
  else if (ctas >= 3) launch_gemm<GU, 8, kNstDecode, 3>(gp, grid, max_w, st);
  else launch_gemm<GU, 8, kNstDecode, 2>(gp, grid, max_w, st);
}

template <bool GU, int TR, int NST, int OCC>
int64_t query_gemm_info(int what, int max_w) {
  const int smem = GemmSmem<TR, NST>::smem_bytes(max_w);
  cudaFuncAttributes at{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, gemm_kernel<GU, TR, NST, OCC>));
  if (what == 1) return at.numRegs;
  if (what == 2) return smem;
  if (what == 3) return static_cast<int64_t>(at.sharedSizeBytes);
  set_smem_once<gemm_kernel<GU, TR, NST, OCC>>(smem);
  int nb = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, gemm_kernel<GU, TR, NST, OCC>, kThreads, smem));
  return nb;
}

}  // namespace

int64_t fast2_kernel_info(bool gu, bool decode, int ctas, int what, int max_w) {
  if (!decode) {
    return gu ? query_gemm_info<true, 32, kNstPrefill, 2>(what, max_w)
              : query_gemm_info<false, 32, kNstPrefill, 2>(what, max_w);
  }
  if (ctas >= 3) {
    return gu ? query_gemm_info<true, 8, kNstDecode, 3>(what, max_w)
              : query_gemm_info<false, 8, kNstDecode, 3>(what, max_w);
  }
  return gu ? query_gemm_info<true, 8, kNstDecode, 2>(what, max_w)
            : query_gemm_info<false, 8, kNstDecode, 2>(what, max_w);
}

bool fast2_supported(const CallV2& c) {
  if (c.D < 256 || (c.D % 256) != 0) return false;
  if (c.I < 128 || (c.I % 128) != 0) return false;
  if (c.a8_block_size != 128) return false;
  if (c.T < 1 || c.T > kMaxTopK) return false;
  if (c.Kl < 1 || c.Kl > 4096 || c.E < 1) return false;
  if (int64_t(c.M) * c.T * (std::max(c.D, c.I) >> 7) >= (int64_t(1) << 31)) return false;  // P1-1: uint32 offA/B guard
  if (!is_pow2_int(c.gu_rot_in) || c.gu_rot_in > 4096 || (c.D % c.gu_rot_in) != 0) return false;
  if (!is_pow2_int(c.gu_rot_out) || c.gu_rot_out > 128 || (c.I % c.gu_rot_out) != 0) return false;
  if (!is_pow2_int(c.dn_rot_in) || c.dn_rot_in > 4096 || (c.I % c.dn_rot_in) != 0) return false;
  if (!is_pow2_int(c.dn_rot_out) || c.dn_rot_out > 128 || (c.D % c.dn_rot_out) != 0) return false;
  if (c.gu_rot_in > 128 && c.D * 4 > 48 * 1024) return false;
  if (c.dn_rot_in > 128 && c.I * 4 > 48 * 1024) return false;
  if (c.gu_rot_in > 1 && c.gu_sign_in == nullptr) return false;
  if (c.gu_rot_out > 1 && c.gu_out_signs == nullptr) return false;
  if (c.dn_rot_in > 1 && c.dn_sign_in == nullptr) return false;
  if (c.dn_rot_out > 1 && c.dn_out_signs == nullptr) return false;
  if (c.gu_streams == nullptr || c.dn_streams == nullptr) return false;
  if ((reinterpret_cast<uintptr_t>(c.gu_streams) & 15u) != 0u) return false;
  if ((reinterpret_cast<uintptr_t>(c.dn_streams) & 15u) != 0u) return false;
  return true;
}

void run_fast2(const CallV2& c, cudaStream_t st) {
  if (c.M <= 0) return;

  const LayoutV2 L = make_layout_v2(c.M, c.D, c.I, c.T, c.Kl, c.a8_block_size);
  int32_t* w = c.ws;
  const int M = c.M, T = c.T, D = c.D, I = c.I, A = M * T;
  const int* kn = knobs_v2();
  const int stages = (kn[kKnobStages] <= 0) ? 5 : kn[kKnobStages];
  const int dup = kn[kKnobDup];
  const bool decode = A <= std::max(kDecodeMaxA, 3 * c.Kl);
  const int TR = decode ? 8 : 32;
  const int ycap = INT_MAX / 2;

  int* hdr = w + L.hdr;
  int4* tiles = reinterpret_cast<int4*>(w + L.tiles);
  int8_t* r1 = reinterpret_cast<int8_t*>(w + L.r1);
  float* xs = reinterpret_cast<float*>(w + L.xs);
  float* as = reinterpret_cast<float*>(w + L.as);
  int* asum = w + L.asum;
  float* ar = reinterpret_cast<float*>(w + L.r2);
  float* yscale = reinterpret_cast<float*>(w + L.yscale);

  // Round 3 Win 2: Fuse Stage 3 (quant_kernel) into gemm_gu Phase-B epilogue when dn_rot_in <= 128.
  // Places fused int8 aq at r2 + 0 and down int16 y at r2 + aq_words (100% disjoint from xq in r1 and y in r2).
  const int64_t r2_bytes = (L.words - L.r2) * 4;
  const int64_t aq_words = al4((int64_t(A) * I + 3) / 4);
  const int64_t aq_bytes = aq_words * 4;
  const bool fuse_quant = (c.dn_rot_in <= 128) && (aq_bytes + int64_t(A) * 512 <= r2_bytes);
  int8_t* aq_buf = fuse_quant ? reinterpret_cast<int8_t*>(w + L.r2) : r1;
  int16_t* y = fuse_quant ? reinterpret_cast<int16_t*>(w + L.r2 + aq_words) : reinterpret_cast<int16_t*>(w + L.r2);

  // Stage 1: prep (input rotation + block-128 A8 + single-CTA route plan + queue counter zeroing)
  PrepParams pp{};
  pp.x = c.x;
  pp.ids = c.ids;
  pp.emap = c.emap;
  pp.emeta = kn[kKnobHeavyFirst] != 0 ? c.expert_meta : nullptr;  // baked into a CUDA graph at capture
  pp.gsign = c.gu_sign_in;
  pp.hdr = hdr;
  pp.kcnt = w + L.kcnt;
  pp.tiles = tiles;
  pp.sorted = w + L.sorted;
  pp.slot_of = w + L.slot_of;
  pp.xs = xs;
  pp.xsum = w + L.xsum;
  pp.xq = r1;
  pp.M = M;
  pp.T = T;
  pp.D = D;
  pp.E = c.E;
  pp.Kl = c.Kl;
  pp.rot = c.gu_rot_in;
  pp.TR = TR;
  pp.ycap = ycap;
  pp.vec = ((reinterpret_cast<uintptr_t>(c.x) & 7u) == 0u) ? 1 : 0;
  pp.rscale = dscale(c.gu_rot_in);

  const int nb_d = D >> 7;
  const int prep_warps = (nb_d <= 32) ? std::max(8, nb_d) : ((nb_d == 40) ? 20 : 32);
  const int prep_threads = prep_warps * 32;
  const size_t route_smem = size_t(2 * c.Kl + 64) * sizeof(int);
  const size_t rot_smem = (c.gu_rot_in > 128) ? size_t(D) * sizeof(float) : 0u;
  const size_t prep_smem = std::max(route_smem, rot_smem);
  set_smem_once<prep_kernel>(static_cast<int>(prep_smem));
  for (int r = 0; r < (dup == 1 ? 2 : 1); ++r) prep_kernel<<<M + 1, prep_threads, prep_smem, st>>>(pp);
  if (stages < 2) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Stage 2: persistent gate_up GEMM + fused SwiGLU + down input rotation (+ fused block-128 A8 when dn_rot_in <= 128)
  const int ctas = (decode && kn[kKnobDecodeCtas] >= 3) ? 3 : 2;
  const int grid = std::max(1, ctas * c.sms);
  GemmParams gp{};
  gp.hdr = hdr;
  gp.tiles = tiles;
  gp.sorted = w + L.sorted;
  gp.expert_meta = c.expert_meta;
  gp.gu_streams = c.gu_streams;
  gp.dn_streams = c.dn_streams;
  gp.gu_srow = c.gu_srow;
  gp.dn_srow = c.dn_srow;
  gp.gu_out_signs = c.gu_out_signs;
  gp.dn_out_signs = c.dn_out_signs;
  gp.dn_sign_in = c.dn_sign_in;
  gp.dn_sign_per_expert = c.dn_sign_per_expert ? 1 : 0;
  gp.opnd = r1;
  gp.oscale = xs;
  gp.osum = w + L.xsum;
  gp.ar = ar;
  gp.aq_out = aq_buf;
  gp.as_out = as;
  gp.asum_out = asum;
  gp.y = y;
  gp.yscale = yscale;
  gp.kcnt = w + L.kcnt;
  gp.parts = w + L.parts;
  gp.qcnt = hdr + kHdrQueueBase;
  gp.T = T;
  gp.D = D;
  gp.I = I;
  gp.pass = 0;
  gp.ycap = ycap;
  gp.smax = kn[kKnobSplitMaxGu];
  gp.fuse_quant = fuse_quant ? 1 : 0;
  gp.gu_rot_out = c.gu_rot_out;
  gp.dn_rot_in = c.dn_rot_in;
  gp.dn_rot_out = c.dn_rot_out;
  gp.limit = c.limit;

  for (int r = 0; r < (dup == 2 ? 2 : 1); ++r) {
    gp.qcnt = hdr + kHdrQueueBase + r;
    launch_gemm_class<true>(decode, ctas, gp, grid, c.max_w, st);
  }
  if (stages < 3) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Stage 3: standalone quant_kernel (skipped when fused into gemm_gu epilogue!)
  if (!fuse_quant) {
    QuantParams qp{};
    qp.hdr = hdr;
    qp.ar = ar;
    qp.aq = r1;
    qp.as = as;
    qp.asum = asum;
    qp.I = I;
    qp.dn_rot_in = c.dn_rot_in;
    const int nb_i = I >> 7;
    const int qthreads = std::min(32, std::max(1, nb_i)) * 32;
    const size_t quant_smem = (c.dn_rot_in > 128) ? size_t(I) * sizeof(float) : 0u;
    set_smem_once<quant_kernel>(static_cast<int>(quant_smem));
    for (int r = 0; r < (dup == 3 ? 2 : 1); ++r) quant_kernel<<<A, qthreads, quant_smem, st>>>(qp);
  }
  if (stages < 4) {
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Stage 4 + 5: persistent down GEMM + top-k combine over output-row passes
  gp.opnd = aq_buf;
  gp.oscale = as;
  gp.osum = asum;
  gp.kcnt = w + L.kcnt + kSplitUnits;
  gp.fuse_quant = 0;
  const int NB = D / 256;
  const int64_t y_budget = fuse_quant ? (r2_bytes - aq_bytes) : kPassBytesV2;
  const int nbp = (int64_t(A) * D * 2 <= y_budget)
                      ? NB
                      : std::max(1, std::min(NB, int((y_budget / (int64_t(A) * 2)) / 256)));
  gp.smax = (nbp < NB) ? 1 : kn[kKnobSplitMaxDn];
  gp.yrows = nbp * 256;

  const int ovec = ((reinterpret_cast<uintptr_t>(c.out) & 15u) == 0u) ? 1 : 0;
  int dn_pass_idx = 0;
  for (int b0 = 0; b0 < NB; b0 += nbp, ++dn_pass_idx) {
    gp.blk0 = b0;
    gp.nblk = std::min(nbp, NB - b0);
    for (int r = 0; r < (dup == 4 ? 2 : 1); ++r) {
      const int qoff = kHdrQueueBase + 2 + 2 * dn_pass_idx + r;
      if (qoff < kHdrWords) {
        gp.qcnt = hdr + qoff;
      } else {
        gp.qcnt = hdr + kHdrWords - 1;
        C10_CUDA_CHECK(cudaMemsetAsync(gp.qcnt, 0, sizeof(int), st));
      }
      launch_gemm_class<false>(decode, ctas, gp, grid, c.max_w, st);
    }
    if (stages < 5) continue;

    const int row0 = b0 * 256;
    const int rows = gp.nblk * 256;
    const int ny = M <= kCombineSplitM ? std::max(1, std::min(8, rows / 1024)) : 1;
    for (int r = 0; r < (dup == 5 ? 2 : 1); ++r) {
      combine_kernel<<<dim3(M, ny), 256, 0, st>>>(y, yscale, w + L.slot_of, c.topk_w, T, D, row0, rows, gp.yrows,
                                                  c.out, ovec);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitq2
