// SPDX-License-Identifier: Apache-2.0
// _fitq_C v3 fast path: FITQ 1.0 SyAv routed-expert MoE for sm_80 (A100), raw 16x16 tile streams, A8 activations.
//
// Pipeline (5 launches; every grid is fixed by tensor shapes -> CUDA-graph safe, no host sync, no allocation):
//   1 prep     block m < M : x[m] -> R_in (register/shuffle FWHT) -> int8 xq[m], whole-vector amax (FORMAT 9.2)
//              block M     : single-CTA route plan (counts, prefix scans, row tiles, sorted / slot_of)
//   2 gemm_gu  persistent CTAs; raw tiles staged with cp.async, decoded from shared memory straight into
//              mma.m16n8k32 u8 x s8 A fragments. Gate block b and up block b share a CTA, so the epilogue does
//              centre + scales + R_out^-1 + SwiGLU + down R_in in registers and writes the rotated down input (fp32).
//   3 quant    A8 of the rotated down input over this rank's intermediate share (FORMAT 9.4 per-card segment amax)
//   4 gemm_dn  same GEMM; epilogue R_out^-1 -> y (int16 with one fp32 scale per 128-row block)
//   5 combine  top-k weighted sum in route order -> bf16
//
// Math: Morrowmake/fitq FORMAT.md (CC BY 4.0) 6.1/6.2 decode, 7 rotation, 9.2-9.4 A8 integer form.
// Technique references (Apache-2.0, see NOTICE): mattbelli/ds41-flash-3x80gb csrc_ext/fitq (cp.async stage ring,
// lane -> MMA fragment map, ldmatrix swizzle), ashhart/TensorFold (integer split-K merge by arrival counter).
// No --use_fast_math: integer sums are exact, the centre is removed in int64, float steps are plain IEEE RNE.
#include "fitq_common.h"

#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <climits>

namespace fitq {
namespace {

constexpr int kThreads = 256;
constexpr int kZsTok = 260;  // floats per token in the epilogue staging area (256 rows + 4 skew: conflict-free stores)

// ---------------------------------------------------------------- PTX helpers
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void lds64(uint32_t a, uint32_t& lo, uint32_t& hi) {
  unsigned long long v;
  asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(a));
  lo = uint32_t(v);
  hi = uint32_t(v >> 32);
}
__device__ __forceinline__ void lds128(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void sts128(uint32_t a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}
// A = weights (u8, row-major 16x32), B = activations (s8, col-major 32x8). Operand order fixes the signedness.
__device__ __forceinline__ void mma_u8s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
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

// ---------------------------------------------------------------- small math helpers
__device__ __forceinline__ uint32_t syav_k(int ph) {
  return ph == 0 ? 0x229C08B7u : ph == 1 ? 0x1721C301u : ph == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}
__device__ __forceinline__ uint32_t syav(uint32_t x, uint32_t k) {
  const uint32_t r1 = x * k;
  return (r1 & 0x87878787u) * 0x11u + r1;
}
__device__ __forceinline__ float flip(float v, uint32_t bit) {
  return __uint_as_float(__float_as_uint(v) ^ ((bit & 1u) << 31));
}
__device__ __forceinline__ float dscale(int b) {  // fl32(1 / sqrt(b)), b a power of two
  float s = 1.0f;
  while (b >= 4) { s *= 0.5f; b >>= 2; }
  if (b == 2) s *= 0.70710678118654752440f;
  return s;
}
// Sign bits idx .. idx+3 (idx % 4 == 0); bit i of word idx / 32 is sign idx (FORMAT 5.5), 1 = negate.
__device__ __forceinline__ uint32_t sign_nib(const uint32_t* bits, int idx) {
  return (bits[idx >> 5] >> (idx & 31)) & 15u;
}

// Unscaled Sylvester FWHT of block size b <= 128 over 128 values held by one warp, lane l holding 4l .. 4l+3.
__device__ __forceinline__ void fwht4x32(float (&v)[4], int lane, int b) {
  if (b > 1) {
    const float t0 = v[0] + v[1], t1 = v[0] - v[1], t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;
  }
  if (b > 2) {
    const float t0 = v[0] + v[2], t2 = v[0] - v[2], t1 = v[1] + v[3], t3 = v[1] - v[3];
    v[0] = t0; v[1] = t1; v[2] = t2; v[3] = t3;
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

// ================================================================ 1. prep: route plan + gate_up input rotation / A8
struct PrepParams {
  const __nv_bfloat16* x;
  const int* ids;
  const int* emap;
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

// Exclusive prefix sum over the block's threads (blockDim a multiple of 32, <= 1024). wsum: 32 ints of scratch.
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

// Row tiles never straddle a multiple of ycap (down-pass boundary).
__device__ __forceinline__ int tile_take(int r, int n, int TR, int ycap) { return min(n, min(TR, ycap - r % ycap)); }

__device__ __forceinline__ void route_block(const PrepParams& p, int* sm) {
  const int E = p.E, MT = p.M * p.T, BD = blockDim.x, tid = threadIdx.x;
  int* cnt = sm;
  int* rbeg = sm + E;
  int* wsum = sm + 2 * E;
  for (int e = tid; e < E; e += BD) cnt[e] = 0;
  for (int i = tid; i < kSplitUnits; i += BD) p.kcnt[i] = 0;
  __syncthreads();
  for (int a = tid; a < MT; a += BD) {
    const int id = p.ids[a];
    const int e = (id >= 0 && id < p.Kl) ? p.emap[id] : -1;
    if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  const int per = (E + BD - 1) / BD;
  const int e0 = min(E, tid * per), e1 = min(E, e0 + per);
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
      ++nt; r += take; n -= take;
    }
  }
  int tbefore, ttotal;
  block_scan(nt, tbefore, ttotal, wsum);
  if (tid == 0) { p.hdr[0] = rtotal; p.hdr[1] = ttotal; }
  for (int i = tid; i <= kMaxPasses; i += BD)
    if (int64_t(i) * p.ycap >= rtotal) p.hdr[kPassBase + i] = ttotal;
  int t = tbefore;
  for (int e = e0; e < e1; ++e) {
    int n = cnt[e], rr = rbeg[e];
    while (n > 0) {
      const int take = tile_take(rr, n, p.TR, p.ycap);
      p.tiles[t] = make_int4(e, rr, take, 0);
      if (rr % p.ycap == 0) p.hdr[kPassBase + rr / p.ycap] = t;
      ++t; rr += take; n -= take;
    }
    cnt[e] = rbeg[e];  // becomes the scatter cursor
  }
  __syncthreads();
  for (int a = tid; a < MT; a += BD) {
    const int id = p.ids[a];
    const int e = (id >= 0 && id < p.Kl) ? p.emap[id] : -1;
    int pos = -1;
    if (e >= 0 && e < E) {
      pos = atomicAdd(&cnt[e], 1);
      p.sorted[pos] = a;
    }
    p.slot_of[a] = pos;
  }
}

__device__ __forceinline__ void rstage16(float (&v)[16], int dist) {
  float n[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) n[i] = (i & dist) ? v[i ^ dist] - v[i] : v[i] + v[i ^ dist];
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = n[i];
}
__device__ __forceinline__ void sstage16(float (&v)[16], int lane, int d) {
  const bool up = (lane & d) != 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float o = __shfl_xor_sync(0xffffffffu, v[i], d);
    v[i] = up ? o - v[i] : v[i] + o;
  }
}

// One token: warp `it` holds columns 512*it .. +511, lane holds two runs of 8 at 64*h + 128*(lane>>3) + 8*(lane&7).
// FWHT distances 1,2,4 and 64 are register stages, 8..32 and 128,256 are shuffles, >= 512 are warp exchanges.
__device__ __forceinline__ void rot_block(const PrepParams& p, float* sm) {
  const int tid = threadIdx.x, lane = tid & 31, it = tid >> 5, warps = blockDim.x >> 5;
  const int tok = blockIdx.x, b = p.rot, D = p.D;
  float* xch = sm;
  float* redf = sm + D;
  float* redn = redf + 32;
  int* redi = reinterpret_cast<int*>(redn + 32);
  const int lane_col = 128 * (lane >> 3) + 8 * (lane & 7);
  const __nv_bfloat16* row = p.x + int64_t(tok) * D;
  float v[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int col = 512 * it + 64 * h + lane_col;
    uint32_t wd[4];
    if (p.vec) {
      const uint4 u = *reinterpret_cast<const uint4*>(row + col);
      wd[0] = u.x; wd[1] = u.y; wd[2] = u.z; wd[3] = u.w;
    } else {
#pragma unroll
      for (int q = 0; q < 4; ++q)
        wd[q] = uint32_t(__bfloat16_as_ushort(row[col + 2 * q])) |
                (uint32_t(__bfloat16_as_ushort(row[col + 2 * q + 1])) << 16);
    }
    const uint32_t sb = b > 1 ? (p.gsign[col >> 5] >> (col & 31)) & 0xFFu : 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t h16 = (wd[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
      v[8 * h + j] = __uint_as_float((h16 << 16) ^ (((sb >> j) & 1u) << 31));
    }
  }
  if (b > 1) rstage16(v, 1);
  if (b > 2) rstage16(v, 2);
  if (b > 4) rstage16(v, 4);
  if (b > 8) sstage16(v, lane, 1);
  if (b > 16) sstage16(v, lane, 2);
  if (b > 32) sstage16(v, lane, 4);
  if (b > 64) rstage16(v, 8);
  if (b > 128) sstage16(v, lane, 8);
  if (b > 256) sstage16(v, lane, 16);
  for (int wd = 1; 512 * wd < b; wd <<= 1) {
#pragma unroll
    for (int i = 0; i < 16; ++i) xch[(it * 16 + i) * 32 + lane] = v[i];
    __syncthreads();
    const int peer = it ^ wd;
    const bool up = (it & wd) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float o = xch[(peer * 16 + i) * 32 + lane];
      v[i] = up ? o - v[i] : v[i] + o;
    }
    __syncthreads();
  }
  float pk = 0.f, nf = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] *= p.rscale;
    pk = fmaxf(pk, fabsf(v[i]));
    nf += v[i] * 0.f;  // NaN when any input is non-finite
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    pk = fmaxf(pk, __shfl_xor_sync(0xffffffffu, pk, d));
    nf += __shfl_xor_sync(0xffffffffu, nf, d);
  }
  if (lane == 0) { redf[it] = pk; redn[it] = nf; }
  __syncthreads();
  float amax = 0.f, nan = 0.f;
  for (int w = 0; w < warps; ++w) { amax = fmaxf(amax, redf[w]); nan += redn[w]; }
  amax = fmaxf(amax, 1e-8f);
  const float qs = 127.f / amax;
  int sum = 0;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t pk8[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q = max(-127, min(127, __float2int_rn(v[8 * h + j] * qs)));
      sum += q;
      pk8[j >> 2] |= (uint32_t(q) & 0xFFu) << (8 * (j & 3));
    }
    *reinterpret_cast<uint2*>(p.xq + int64_t(tok) * D + 512 * it + 64 * h + lane_col) = make_uint2(pk8[0], pk8[1]);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
  if (lane == 0) redi[it] = sum;
  __syncthreads();
  if (tid == 0) {
    int s = 0;
    for (int w = 0; w < warps; ++w) s += redi[w];
    p.xs[tok] = amax / 127.f + nan;
    p.xsum[tok] = s;
  }
}

__global__ void __launch_bounds__(1024) prep_kernel(const PrepParams p) {
  extern __shared__ __align__(16) int prep_sm[];
  if (int(blockIdx.x) == p.M) {
    route_block(p, prep_sm);
    return;
  }
  rot_block(p, reinterpret_cast<float*>(prep_sm));
}

// ================================================================ 2/4. decode + IMMA GEMM with fused epilogues
struct GemmParams {
  const int* hdr;
  const int4* tiles;
  const int* sorted;
  const int64_t* ptrs;
  const int64_t* meta;
  const float* units;
  const int8_t* opnd;   // gate_up: xq [token, D]; down: aq [position, I]
  const float* oscale;  // amax / 127 per operand row
  const int* osum;      // sum of the int8 operand row
  float* ar;            // gate_up out: rotated down input, fp32 [position, I]
  int16_t* y;           // down out: int16 [position in pass, D]
  float* yscale;        //           fp32 [position in pass, D / 128]
  int* kcnt;
  int* parts;
  int T, D, I, pass, ycap, smax, dbg;
  float limit;
};

template <int KS, int TR, int NST>
struct GemmShape {
  static constexpr int W = 2 * KS;            // u32 words per tile
  static constexpr int TB = 8 * KS;           // bytes per tile
  static constexpr int KSTEP = 4;             // k-tiles per stage (2 MMAs)
  static constexpr int BT = 16;               // tile rows per CTA (2 per warp)
  static constexpr int RV = KSTEP * (TB / 16);  // 16 B vectors per tile row per stage
  static constexpr int WVEC = BT * RV;
  static constexpr int OVEC = TR * 4;
  static constexpr int SVEC = OVEC + WVEC;
  static constexpr int NCOPY = (SVEC + kThreads - 1) / kThreads;
  static constexpr uint32_t AST = TR * 64;
  static constexpr uint32_t STG = AST + WVEC * 16;
  static constexpr uint32_t RING = NST * STG;
  static constexpr int SMEM = int(RING) + 8 * kZsTok * 4 + TR * 8 + 16;
  static_assert(TB % 16 == 0 && W % 2 == 0, "tile bytes / half-ring invariance");
};

// One unit = one row tile (<= 8*G operand rows of one expert) x 256 output rows x one K range.
//   gate_up: warp w decodes gate tile row 8*blk + w (j = 0) and up tile row I/16 + 8*blk + w (j = 1)
//   down:    warp w decodes tile rows 16*blk + 2w + j
// Lane l decodes steps l and l+32 of each tile = MMA A registers (rows l/4 and 8 + l/4, columns 4*(l%4)..+3).
template <int KS, bool GU, int TR, int NST, int G, int V = 0>
__device__ __forceinline__ void run_unit(const GemmParams& p, unsigned char* smraw, const uint32_t sm,
                                         const int4 tile, const int blk, const int S, const int s, const int ub) {
  using Sh = GemmShape<KS, TR, NST>;
  constexpr int W = Sh::W, TB = Sh::TB, KSTEP = Sh::KSTEP, RV = Sh::RV, OVEC = Sh::OVEC, SVEC = Sh::SVEC;
  constexpr int NCOPY = Sh::NCOPY;
  constexpr uint32_t AST = Sh::AST, STG = Sh::STG, RING = Sh::RING;
  constexpr int ST = GU ? 0 : 1;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int e = tile.x, first = tile.y, rows = tile.z;
  const int64_t* P = p.ptrs + (int64_t(e) * 2 + ST) * 4;
  const int64_t* Mt = p.meta + (int64_t(e) * 2 + ST) * 6;
  const char* streams = reinterpret_cast<const char*>(P[0]);
  const int K = GU ? p.D : p.I, KT = K / 16;
  const int nchunk = KT / (KSTEP * S), kt0 = s * nchunk * KSTEP;

  float* zs = reinterpret_cast<float*>(smraw + RING);
  float* tsc = zs + 8 * kZsTok;
  int* tsm = reinterpret_cast<int*>(tsc + TR);
  int* flag = tsm + TR;

  if (tid < 8 * G) {  // per operand row: scale and integer sum (centre removal)
    float sc = 0.f;
    int su = 0;
    if (tid < rows) {
      const int idx = GU ? p.sorted[first + tid] / p.T : first + tid;
      sc = p.oscale[idx];
      su = p.osum[idx];
    }
    tsc[tid] = sc;
    tsm[tid] = su;
  }

  // ---- cp.async descriptors: stage = [operand rows: 64 B each, XOR-swizzled][16 tile rows x KSTEP tiles]
  const char* src[NCOPY];
  uint32_t dst[NCOPY];
  int sz[NCOPY], adv[NCOPY];
#pragma unroll
  for (int j = 0; j < NCOPY; ++j) {
    const int v = tid + j * kThreads;
    if (v < OVEC) {
      const int r = v >> 2, c = v & 3;
      const int rs = r < rows ? r : 0;
      const int64_t idx = GU ? int64_t(p.sorted[first + rs] / p.T) : int64_t(first + rs);
      src[j] = reinterpret_cast<const char*>(p.opnd) + idx * K + kt0 * 16 + c * 16;
      dst[j] = sm + r * 64 + ((c ^ ((r >> 1) & 3)) * 16);
      sz[j] = r < 8 * G ? (r < rows ? 16 : 0) : -1;
      adv[j] = KSTEP * 16;
    } else if (v < SVEC) {
      const int wv = v - OVEC, r = wv / RV, i = wv % RV;
      const int trow = GU ? ((r & 1) ? p.I / 16 : 0) + 8 * blk + (r >> 1) : 16 * blk + r;
      src[j] = streams + (int64_t(trow) * KT + kt0) * TB + i * 16;
      dst[j] = sm + AST + wv * 16;
      sz[j] = 16;
      adv[j] = KSTEP * TB;
    } else {
      src[j] = streams;
      dst[j] = sm;
      sz[j] = -1;
      adv[j] = 0;
    }
  }
  if (p.dbg & 1) {  // profiling: re-read the first K-step (served from cache)
#pragma unroll
    for (int j = 0; j < NCOPY; ++j) adv[j] = 0;
  }
  uint32_t ld_off = 0;
  auto load = [&]() {
#pragma unroll
    for (int j = 0; j < NCOPY; ++j) {
      if (sz[j] >= 0) {
        cp16(dst[j] + ld_off, src[j], sz[j]);
        src[j] += adv[j];
      }
    }
    ld_off = (ld_off + STG == RING) ? 0u : ld_off + STG;
  };

  // ---- per-lane decode constants (FORMAT 6.1/6.2): window of step t starts at bit (t+1)*kS - 32 (tail-biting)
  int b0 = (lane + 1) * KS - 32;
  if (b0 < 0) b0 += 64 * KS;
  const int w0 = b0 >> 5, w1 = (w0 + 1 == W) ? 0 : w0 + 1;
  const int w0h = (w0 + W / 2) % W, w1h = (w1 + W / 2) % W;  // step t+32 starts W/2 words later, same shift
  const int sh = b0 & 31;
  const uint32_t kc = syav_k(lane & 3);
  const uint32_t wb = sm + AST + uint32_t(2 * warp * KSTEP * TB);
  const uint32_t q00 = wb + 4 * w0, q01 = wb + 4 * w1, q10 = wb + 4 * w0h, q11 = wb + 4 * w1h;
  auto decode = [&](uint32_t off, uint32_t& a0, uint32_t& a1) {
    if constexpr (V == 1) {  // profiling: one u32 load per window, funnel shift kept
      const uint32_t x0 = lds32(q00 + off), x1 = lds32(q10 + off);
      a0 = syav(__funnelshift_l(x0, x0, sh), kc);
      a1 = syav(__funnelshift_l(x1, x1, sh), kc);
    } else if constexpr (V == 2) {  // profiling: two loads, xor instead of the funnel shift
      a0 = syav(lds32(q01 + off) ^ lds32(q00 + off), kc);
      a1 = syav(lds32(q11 + off) ^ lds32(q10 + off), kc);
    } else if constexpr (V == 3) {  // profiling: one aligned u64 load per window
      uint32_t l0, h0, l1, h1;
      lds64((q00 + off) & ~7u, l0, h0);
      lds64((q10 + off) & ~7u, l1, h1);
      a0 = syav(__funnelshift_l(h0, l0, sh), kc);
      a1 = syav(__funnelshift_l(h1, l1, sh), kc);
    } else if constexpr (V == 4) {  // profiling: one aligned 16 B load per window
      uint32_t v0[4], v1[4];
      lds128((q00 + off) & ~15u, v0);
      lds128((q10 + off) & ~15u, v1);
      a0 = syav(__funnelshift_l(v0[1], v0[0], sh), kc);
      a1 = syav(__funnelshift_l(v1[1], v1[0], sh), kc);
    } else if constexpr (V == 5) {  // profiling: second word through a shuffle
      const uint32_t x0 = lds32(q00 + off), x1 = lds32(q10 + off);
      a0 = syav(__funnelshift_l(__shfl_xor_sync(0xffffffffu, x0, 1), x0, sh), kc);
      a1 = syav(__funnelshift_l(__shfl_xor_sync(0xffffffffu, x1, 1), x1, sh), kc);
    } else {
      a0 = syav(__funnelshift_l(lds32(q01 + off), lds32(q00 + off), sh), kc);
      a1 = syav(__funnelshift_l(lds32(q11 + off), lds32(q10 + off), sh), kc);
    }
  };
  const int lr = lane & 7, lv = (lane >> 3) & 1, swz = (lr >> 1) & 3;

  int acc[2][G][4];
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[j][g][i] = 0;

  // Register-staged alternative (V 7/8): global -> registers at the top of a K-step, registers -> smem at its end.
  uint4 stg[NCOPY];
  auto fetch = [&]() {
#pragma unroll
    for (int j = 0; j < NCOPY; ++j) {
      stg[j] = make_uint4(0u, 0u, 0u, 0u);
      if (sz[j] > 0) {
        stg[j] = *reinterpret_cast<const uint4*>(src[j]);
        src[j] += adv[j];
      }
    }
  };
  auto stash = [&](uint32_t off) {
#pragma unroll
    for (int j = 0; j < NCOPY; ++j)
      if (sz[j] >= 0) sts128(dst[j] + off, stg[j]);
  };
  constexpr bool REGST = (V == 7 || V == 8);
  if constexpr (REGST) {
    fetch();
    stash(0);
    if (nchunk > 1) {
      fetch();
      stash(STG);
    }
  } else {
#pragma unroll
    for (int st = 0; st < NST - 1; ++st) {
      if (st < nchunk) load();
      cp_commit();
    }
  }
  uint32_t rd = 0, wr = 2 * STG;
  for (int ch = 0; ch < nchunk; ++ch) {
    if constexpr (REGST) {
      __syncthreads();
      if (ch + 2 < nchunk) fetch();
    } else {
      cp_wait<NST - 2>();
      __syncthreads();
      if (ch + NST - 1 < nchunk) load();
      cp_commit();
    }
    auto tail = [&]() {
      if constexpr (REGST) {
        if (ch + 2 < nchunk) stash(wr);
        wr = (wr + STG == RING) ? 0u : wr + STG;
      }
      rd = (rd + STG == RING) ? 0u : rd + STG;
    };
    if constexpr (V == 6 || V == 7) {  // profiling: staging only
      tail();
      continue;
    }
    const uint32_t srd = sm + rd;
    uint32_t b1[4];
    if constexpr (G == 1) ldm4(srd + lr * 64 + (((lane >> 3) ^ swz) * 16), b1);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      uint32_t a[2][4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        decode(rd + uint32_t((j * KSTEP + 2 * hf) * TB), a[j][0], a[j][1]);
        decode(rd + uint32_t((j * KSTEP + 2 * hf + 1) * TB), a[j][2], a[j][3]);
      }
      if constexpr (G == 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j) mma_u8s8(acc[j][0], a[j], b1[2 * hf], b1[2 * hf + 1]);
      } else {
        const uint32_t vec = uint32_t(((2 * hf + lv) ^ swz) * 16);
#pragma unroll
        for (int g = 0; g + 1 < G; g += 2) {
          uint32_t b[4];
          ldm4(srd + uint32_t((8 * (g + (lane >> 4)) + lr) * 64) + vec, b);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            mma_u8s8(acc[j][g], a[j], b[0], b[1]);
            mma_u8s8(acc[j][g + 1], a[j], b[2], b[3]);
          }
        }
        if constexpr (G % 2 == 1) {
          uint32_t b[2];
          ldm2(srd + uint32_t((8 * (G - 1) + lr) * 64) + vec, b);
#pragma unroll
          for (int j = 0; j < 2; ++j) mma_u8s8(acc[j][G - 1], a[j], b[0], b[1]);
        }
      }
    }
    tail();
  }

  // ---- integer split-K merge: every part parks its partial sums; the last arriver adds them and runs the epilogue
  if constexpr (G == 1) {
    if (S > 1) {
      int4* mine = reinterpret_cast<int4*>(p.parts + (int64_t(ub) * S + s) * kPartInts + tid * 8);
      mine[0] = make_int4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3]);
      mine[1] = make_int4(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3]);
      __threadfence();
      __syncthreads();
      if (tid == 0) flag[0] = (atomicAdd(p.kcnt + ub, 1) == S - 1) ? 1 : 0;
      __syncthreads();
      if (!flag[0]) return;
      for (int o = 0; o < S; ++o) {
        if (o == s) continue;
        const int4* oth = reinterpret_cast<const int4*>(p.parts + (int64_t(ub) * S + o) * kPartInts + tid * 8);
        const int4 x0 = oth[0], x1 = oth[1];
        acc[0][0][0] += x0.x; acc[0][0][1] += x0.y; acc[0][0][2] += x0.z; acc[0][0][3] += x0.w;
        acc[1][0][0] += x1.x; acc[1][0][1] += x1.y; acc[1][0][2] += x1.z; acc[1][0][3] += x1.w;
      }
    }
  }

  // ---- epilogue. FORMAT 9.3: y~_r = (256 acc_r - c256 sum(a)) * (amax/127) * unit * s_row[r] / 256 (centre in int64)
  const __half* srow = reinterpret_cast<const __half*>(P[1]);
  const uint32_t* osign = reinterpret_cast<const uint32_t*>(P[3]);
  const int rot_out = int(Mt[4]);
  const long long c256 = Mt[5];
  const float unit = p.units[e * 2 + ST] * (1.0f / 256.0f);
  const int rq = lane >> 2, c2 = lane & 3;
  float usr[2][2];
  int zrow[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int g0 = GU ? (j ? p.I : 0) + 128 * blk + 16 * warp + rq : 256 * blk + 32 * warp + 16 * j + rq;
    zrow[j] = GU ? 128 * j + 16 * warp + rq : 32 * warp + 16 * j + rq;
    usr[j][0] = unit * __half2float(srow[g0]);
    usr[j][1] = unit * __half2float(srow[g0 + 8]);
  }
  const float rso = rot_out <= 128 ? dscale(rot_out) : __uint_as_float(0x7fc00000u);
  int rin = 1;
  float rsi = 1.f;
  const uint32_t* dsign = nullptr;
  if constexpr (GU) {
    rin = min(128, int(p.meta[(int64_t(e) * 2 + 1) * 6 + 3]));  // blocks above 128 are finished by quant_kernel
    rsi = dscale(rin);
    dsign = reinterpret_cast<const uint32_t*>(p.ptrs[(int64_t(e) * 2 + 1) * 4 + 2]);
  }

#pragma unroll
  for (int g = 0; g < G; ++g) {
    {  // phase A: C fragments -> zs[token][row] fp32 (stores are bank-conflict free: row + 8 * (lane & 3))
      const float sA = tsc[8 * g + 2 * c2], sB = tsc[8 * g + 2 * c2 + 1];
      const long long mA = c256 * tsm[8 * g + 2 * c2], mB = c256 * tsm[8 * g + 2 * c2 + 1];
      float* zA = zs + (2 * c2) * kZsTok;
      float* zB = zA + kZsTok;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        zA[zrow[j]] = float(256LL * acc[j][g][0] - mA) * (sA * usr[j][0]);
        zB[zrow[j]] = float(256LL * acc[j][g][1] - mB) * (sB * usr[j][0]);
        zA[zrow[j] + 8] = float(256LL * acc[j][g][2] - mA) * (sA * usr[j][1]);
        zB[zrow[j] + 8] = float(256LL * acc[j][g][3] - mB) * (sB * usr[j][1]);
      }
    }
    __syncthreads();
    if (8 * g + warp < rows) {  // phase B: warp w owns token 8g + w; lane holds rows 4*lane .. +3 of each 128-block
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
        if (rin > 1) nd = sign_nib(dsign, 128 * blk + 4 * lane);
        float av[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float gg = flip(gv[i] * rso, ng >> i), uu = flip(uv[i] * rso, nu >> i);
          if (p.limit > 0.f) {
            gg = fminf(gg, p.limit);
            uu = fminf(fmaxf(uu, -p.limit), p.limit);
          }
          av[i] = flip(gg / (1.f + expf(-gg)) * uu, nd >> i);
        }
        fwht4x32(av, lane, rin);
        *reinterpret_cast<float4*>(p.ar + pos * p.I + 128 * blk + 4 * lane) =
            make_float4(av[0] * rsi, av[1] * rsi, av[2] * rsi, av[3] * rsi);
      } else {
        const int64_t yp = pos - int64_t(p.pass) * p.ycap;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const float4 q4 = *reinterpret_cast<const float4*>(zt + 128 * hf);
          float v[4] = {q4.x, q4.y, q4.z, q4.w};
          fwht4x32(v, lane, rot_out);
          const int r0 = 256 * blk + 128 * hf + 4 * lane;
          const uint32_t nb = rot_out > 1 ? sign_nib(osign, r0) : 0u;
          float m = 0.f, nf = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            v[i] = flip(v[i] * rso, nb >> i);
            m = fmaxf(m, fabsf(v[i]));
            nf += v[i] * 0.f;
          }
#pragma unroll
          for (int d = 16; d > 0; d >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
            nf += __shfl_xor_sync(0xffffffffu, nf, d);
          }
          const float qs = m > 0.f ? 32767.f / m : 0.f;
          int q[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) q[i] = max(-32767, min(32767, __float2int_rn(v[i] * qs)));
          *reinterpret_cast<uint2*>(p.y + yp * p.D + r0) =
              make_uint2((uint32_t(q[0]) & 0xFFFFu) | (uint32_t(q[1]) << 16),
                         (uint32_t(q[2]) & 0xFFFFu) | (uint32_t(q[3]) << 16));
          if (lane == 0) p.yscale[yp * (p.D / 128) + 2 * blk + hf] = m / 32767.f + nf;
        }
      }
    }
    __syncthreads();
  }
}

template <int KS, bool GU, int TR, int NST, int V = 0>
__global__ void __launch_bounds__(kThreads, 2) gemm_kernel(const GemmParams p) {
  extern __shared__ __align__(16) unsigned char gemm_sm[];
  const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(gemm_sm));
  const int NB = GU ? p.I / 128 : p.D / 256;
  const int KT = (GU ? p.D : p.I) / 16;
  int t0 = 0, t1 = p.hdr[1];
  if constexpr (!GU) {
    t0 = p.hdr[kPassBase + p.pass];
    t1 = p.hdr[kPassBase + p.pass + 1];
  }
  const int NT = t1 - t0;
  int S = 1;
  if constexpr (GU && TR == 8) {
    const int cap = min(int(gridDim.x), kSplitUnits);
    if (p.smax >= 4 && KT % 16 == 0 && KT >= 64 && NT * NB * 4 <= cap) S = 4;
    else if (p.smax >= 2 && KT % 8 == 0 && KT >= 32 && NT * NB * 2 <= cap) S = 2;
  }
  const int U = NT * NB * S;
  for (int u = blockIdx.x; u < U; u += gridDim.x) {
    const int s = u % S, ub = u / S;
    const int blk = ub % NB;
    const int4 tile = p.tiles[t0 + ub / NB];
    if constexpr (TR == 8) {
      run_unit<KS, GU, TR, NST, 1, V>(p, gemm_sm, sm, tile, blk, S, s, ub);
    } else {
      switch ((tile.z + 7) >> 3) {
        case 1: run_unit<KS, GU, TR, NST, 1>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
        case 2: run_unit<KS, GU, TR, NST, 2>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
        case 3: run_unit<KS, GU, TR, NST, 3>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
        case 4: run_unit<KS, GU, TR, NST, 4>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
        case 5: run_unit<KS, GU, TR, NST, 5>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
        case 6: run_unit<KS, GU, TR, NST, 6>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
        case 7: run_unit<KS, GU, TR, NST, 7>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
        default: run_unit<KS, GU, TR, NST, 8>(p, gemm_sm, sm, tile, blk, 1, 0, ub); break;
      }
    }
  }
}

// ================================================================ 3. quant: A8 of the rotated down input
struct QuantParams {
  const int* hdr;
  const int* sorted;
  const int* ids;
  const int* emap;
  const int64_t* meta;
  const float* ar;
  int8_t* aq;
  float* as;
  int* asum;
  int I;
};

__global__ void __launch_bounds__(1024) quant_kernel(const QuantParams p) {
  extern __shared__ __align__(16) float qav[];
  __shared__ float redf[32], redn[32];
  __shared__ int redi[32];
  const int pos = blockIdx.x;
  if (pos >= p.hdr[0]) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5, BD = blockDim.x;
  const int I = p.I, nv = I / 4;
  const float* row = p.ar + int64_t(pos) * I;
  const int e = p.emap[p.ids[p.sorted[pos]]];
  const int rin = int(p.meta[(int64_t(e) * 2 + 1) * 6 + 3]);
  const bool wide = rin > 128;  // gate_up epilogue did the 128-blocks; finish the larger Hadamard here
  float pre = 1.f;
  if (wide) {
    for (int i = tid; i < I; i += BD) qav[i] = row[i];
    __syncthreads();
    for (int h = 128; h < rin; h <<= 1) {
      for (int i = tid; i < I / 2; i += BD) {
        const int j = (i / h) * 2 * h + (i % h);
        const float a = qav[j], c = qav[j + h];
        qav[j] = a + c;
        qav[j + h] = a - c;
      }
      __syncthreads();
    }
    pre = dscale(rin / 128);
  }
  float m = 0.f, nf = 0.f;
  for (int v = tid; v < nv; v += BD) {
    const float4 f = wide ? *reinterpret_cast<const float4*>(qav + 4 * v) : *reinterpret_cast<const float4*>(row + 4 * v);
    m = fmaxf(fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y))), fmaxf(fabsf(f.z), fabsf(f.w)));
    nf += (f.x * 0.f + f.y * 0.f) + (f.z * 0.f + f.w * 0.f);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    nf += __shfl_xor_sync(0xffffffffu, nf, d);
  }
  if (lane == 0) { redf[warp] = m; redn[warp] = nf; }
  __syncthreads();
  float amax = 0.f, nan = 0.f;
  for (int w = 0; w < warps; ++w) { amax = fmaxf(amax, redf[w]); nan += redn[w]; }
  amax = fmaxf(amax * pre, 1e-8f);
  const float qs = 127.f / amax;
  int sum = 0;
  for (int v = tid; v < nv; v += BD) {
    const float4 f = wide ? *reinterpret_cast<const float4*>(qav + 4 * v) : *reinterpret_cast<const float4*>(row + 4 * v);
    const int q0 = max(-127, min(127, __float2int_rn(f.x * pre * qs)));
    const int q1 = max(-127, min(127, __float2int_rn(f.y * pre * qs)));
    const int q2 = max(-127, min(127, __float2int_rn(f.z * pre * qs)));
    const int q3 = max(-127, min(127, __float2int_rn(f.w * pre * qs)));
    sum += q0 + q1 + q2 + q3;
    *reinterpret_cast<uint32_t*>(p.aq + int64_t(pos) * I + 4 * v) =
        (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) | ((uint32_t(q2) & 0xFFu) << 16) | (uint32_t(q3) << 24);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
  if (lane == 0) redi[warp] = sum;
  __syncthreads();
  if (tid == 0) {
    int s = 0;
    for (int w = 0; w < warps; ++w) s += redi[w];
    p.as[pos] = amax / 127.f + nan;
    p.asum[pos] = s;
  }
}

// ================================================================ 5. combine: out[m] = sum_k w[m,k] * y[slot(m,k)]
__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename WT>
__global__ void __launch_bounds__(256) combine_kernel(const int16_t* __restrict__ y, const float* __restrict__ yscale,
                                                      const int* __restrict__ slot_of, const WT* __restrict__ w,
                                                      int T, int D, __nv_bfloat16* __restrict__ out, int vec) {
  __shared__ int sslot[32];
  __shared__ float sw[32];
  const int m = blockIdx.x, tid = threadIdx.x;
  if (tid < T) {
    sslot[tid] = slot_of[m * T + tid];
    sw[tid] = to_f(w[m * T + tid]);
  }
  __syncthreads();
  const int nb = D / 128;
  for (int v = tid; v < D / 8; v += blockDim.x) {
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int k = 0; k < T; ++k) {
      const int s = sslot[k];
      if (s < 0) continue;
      const uint4 q = *reinterpret_cast<const uint4*>(y + int64_t(s) * D + 8 * v);
      const float sc = sw[k] * yscale[int64_t(s) * nb + (v >> 4)];
      const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] = fmaf(sc, float(int(u[i] << 16) >> 16), acc[2 * i]);
        acc[2 * i + 1] = fmaf(sc, float(int(u[i]) >> 16), acc[2 * i + 1]);
      }
    }
    __nv_bfloat16* o = out + int64_t(m) * D + 8 * v;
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

template <int KS, bool GU, int TR, int NST, int V = 0>
void launch_gemm(const GemmParams& gp, int grid, cudaStream_t st) {
  constexpr int smem = GemmShape<KS, TR, NST>::SMEM;
  if (smem > 48 * 1024)
    C10_CUDA_CHECK(
        cudaFuncSetAttribute(gemm_kernel<KS, GU, TR, NST, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  gemm_kernel<KS, GU, TR, NST, V><<<grid, kThreads, smem, st>>>(gp);
}

constexpr int kNstDecode = 4, kNstPrefill = 3;

template <int KS, bool GU>
void launch_gemm_class(bool decode, const GemmParams& gp, int grid, cudaStream_t st) {
  if (decode) {
    switch (knobs()[kKnobVariant]) {
      case 1: launch_gemm<KS, GU, 8, kNstDecode, 1>(gp, grid, st); break;
      case 2: launch_gemm<KS, GU, 8, kNstDecode, 2>(gp, grid, st); break;
      case 3: launch_gemm<KS, GU, 8, kNstDecode, 3>(gp, grid, st); break;
      case 4: launch_gemm<KS, GU, 8, kNstDecode, 4>(gp, grid, st); break;
      case 5: launch_gemm<KS, GU, 8, kNstDecode, 5>(gp, grid, st); break;
      case 6: launch_gemm<KS, GU, 8, kNstDecode, 6>(gp, grid, st); break;
      case 7: launch_gemm<KS, GU, 8, kNstDecode, 7>(gp, grid, st); break;
      case 8: launch_gemm<KS, GU, 8, kNstDecode, 8>(gp, grid, st); break;
      default: launch_gemm<KS, GU, 8, kNstDecode>(gp, grid, st); break;
    }
  } else {
    launch_gemm<KS, GU, 64, kNstPrefill>(gp, grid, st);
  }
}

}  // namespace

bool fast_supported(const Call& c) {
  return c.gu_code == 2 && c.dn_code == 2 && c.D % 512 == 0 && c.D / 512 <= 32 && c.D % c.gu_rot_in == 0 &&
         c.gu_rot_in <= 4096 && c.I % 128 == 0 && c.I >= 256 && c.E <= 4000 && c.T <= 32;
}

void run_fast(const Call& c, cudaStream_t st) {
  const Layout L = make_layout(c.M, c.D, c.I, c.T, c.E);
  int32_t* w = c.ws;
  const int M = c.M, T = c.T, D = c.D, I = c.I, A = M * T;
  const int* kn = knobs();
  const bool decode = A <= kn[kKnobDecodeMaxA];
  const int ycap = INT_MAX / 2;  // single down pass
  int* hdr = w + L.hdr;
  int4* tiles = reinterpret_cast<int4*>(w + L.tiles);
  int8_t* r1 = reinterpret_cast<int8_t*>(w + L.r1);
  float* xs = reinterpret_cast<float*>(w + L.xs);
  float* as = reinterpret_cast<float*>(w + L.as);
  float* ar = reinterpret_cast<float*>(w + L.r2);
  int16_t* y = reinterpret_cast<int16_t*>(w + L.r2);
  float* yscale = reinterpret_cast<float*>(w + L.yscale);

  PrepParams pp{};
  pp.x = c.x; pp.ids = c.ids; pp.emap = c.emap; pp.gsign = c.gsign;
  pp.hdr = hdr; pp.kcnt = w + L.kcnt; pp.tiles = tiles; pp.sorted = w + L.sorted; pp.slot_of = w + L.slot_of;
  pp.xs = xs; pp.xsum = w + L.xsum; pp.xq = r1;
  pp.M = M; pp.T = T; pp.D = D; pp.E = c.E; pp.Kl = c.Kl; pp.rot = c.gu_rot_in; pp.TR = decode ? 8 : 64;
  pp.ycap = ycap; pp.vec = (reinterpret_cast<uintptr_t>(c.x) % 16 == 0) ? 1 : 0;
  pp.rscale = had_scale(c.gu_rot_in);
  const size_t prep_smem = std::max<size_t>(size_t(2 * c.E + 64) * 4, size_t(D) * 4 + 384);
  const int dup = kn[kKnobDup];
  for (int r = 0; r < (dup == 1 ? 2 : 1); ++r) prep_kernel<<<M + 1, (D / 512) * 32, prep_smem, st>>>(pp);
  if (c.stages < 2) return;

  const int grid = std::max(1, 2 * c.sms);
  const int grid_gu = kn[kKnobGridGu] > 0 ? kn[kKnobGridGu] : grid;
  const int grid_dn = kn[kKnobGridDn] > 0 ? kn[kKnobGridDn] : grid;
  GemmParams gp{};
  gp.hdr = hdr; gp.tiles = tiles; gp.sorted = w + L.sorted; gp.ptrs = c.ptrs; gp.meta = c.meta; gp.units = c.units;
  gp.opnd = r1; gp.oscale = xs; gp.osum = w + L.xsum; gp.ar = ar; gp.y = y; gp.yscale = yscale;
  gp.kcnt = w + L.kcnt; gp.parts = w + L.parts;
  gp.T = T; gp.D = D; gp.I = I; gp.pass = 0; gp.ycap = ycap; gp.limit = c.limit;
  gp.smax = kn[kKnobSplitMax]; gp.dbg = kn[kKnobDbg];
  for (int r = 0; r < (dup == 2 ? 2 : 1); ++r) launch_gemm_class<12, true>(decode, gp, grid_gu, st);
  if (c.stages < 3) return;

  QuantParams qp{};
  qp.hdr = hdr; qp.sorted = w + L.sorted; qp.ids = c.ids; qp.emap = c.emap; qp.meta = c.meta; qp.ar = ar; qp.aq = r1;
  qp.as = as; qp.asum = w + L.asum; qp.I = I;
  const int qthreads = std::min(1024, ((I / 4 + 31) / 32) * 32);
  for (int r = 0; r < (dup == 3 ? 2 : 1); ++r) quant_kernel<<<A, qthreads, size_t(I) * 4, st>>>(qp);
  if (c.stages < 4) return;

  gp.oscale = as; gp.osum = w + L.asum;
  for (int r = 0; r < (dup == 4 ? 2 : 1); ++r) launch_gemm_class<12, false>(decode, gp, grid_dn, st);
  if (c.stages < 5) return;

  const int ovec = (reinterpret_cast<uintptr_t>(c.out) % 16 == 0) ? 1 : 0;
  for (int r = 0; r < (dup == 5 ? 2 : 1); ++r) {
    if (c.w_is_f32)
      combine_kernel<float><<<M, 256, 0, st>>>(y, yscale, w + L.slot_of, static_cast<const float*>(c.w), T, D, c.out,
                                               ovec);
    else
      combine_kernel<__nv_bfloat16><<<M, 256, 0, st>>>(y, yscale, w + L.slot_of,
                                                       static_cast<const __nv_bfloat16*>(c.w), T, D, c.out, ovec);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace fitq
