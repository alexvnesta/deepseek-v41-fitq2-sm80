// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 SyAv (t2 / t2p5 / t3) routed-expert MoE kernels, correctness-first v1 (fp32 CUDA-core math).
//
// Math (Morrowmake/fitq FORMAT.md):
//   decode   §6.1/§6.2: tile (i,j) = W u32 words, 64 steps, state = 32-bit MSB-first window ending before bit (t+1)*kS
//                       (tail-biting), r1 = x*K[t&3], r = (r1 & 0x87878787)*0x11 + r1, 4 bytes = q of row p/16, cols p%16..
//   value    §6.7:      w~ = ((q - c) * unit) * s_row[r]          (unit*s_row folded into the epilogue, §9.4 allows it)
//   rotation §7.2:      W x = R_out^-1( W~ · R_in(x) ),  R(x) = had_b(sigma ⊙ x),  R^-1(y) = sigma ⊙ had_b(y)
//   expert   vLLM:      h = W_gu x;  a = silu(min(g, L)) * clamp(u, -L, L);  y = W_dn a;  out = sum_k w_k * y_k
//
// Activations stay fp32 (A16-style) end to end; Modcall's reference build uses A8 (FORMAT §9.2/§9.4 allow either).
// Determinism: every (token, expert) pair gets its own slot and is reduced in top-k order -> bit-reproducible.
// CUDA-graph safe: no host syncs, no allocations, fixed grids derived from tensor shapes only.
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <string>

namespace {

constexpr int ROWS = 128;  // output rows per GEMM block (>= every legal rot_out)
constexpr int TT = 16;     // tokens per chunk
constexpr int THREADS = 256;

__constant__ uint32_t kSyavK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

struct WsLayout {
  int64_t counts, fill, total, offsets, slot_token, slot_expert, slot_of, xrot, h, y;
  int64_t active, xq, xs, xsum, aq, as, asum, words;
};

inline int64_t al64(int64_t n) { return (n + 63) / 64 * 64; }

WsLayout ws_layout(int64_t R, int64_t D, int64_t I, int64_t T, int64_t E) {
  WsLayout L{};
  int64_t o = 0;
  L.counts = o;      o += al64(E);
  L.fill = o;        o += al64(E);
  L.total = o;       o += 64;                       // [0] = total slots, [1] = number of active experts
  L.offsets = o;     o += al64(E + 1);
  L.slot_token = o;  o += al64(R * T);
  L.slot_expert = o; o += al64(R * T);
  L.slot_of = o;     o += al64(R * T);
  L.xrot = o;        o += al64(R * D);              // v1: fp32 rotated gate_up input per token
  L.h = o;           o += al64(R * T * 2 * I);      // fp32 gate_up output per slot; gate half reused for rotated act
  L.y = o;           o += al64((R * T * D + 1) / 2); // bf16 down output per slot
  L.active = o;      o += al64(E);                  // v2: compacted list of experts with tokens
  L.xq = o;          o += al64((R * D + 3) / 4);    // v2: int8 A8 gate_up input per token
  L.xs = o;          o += al64(R);                  //     fp32 amax/127 per token
  L.xsum = o;        o += al64(R);                  //     int32 sum of int8 activations per token
  L.aq = o;          o += al64((R * T * I + 3) / 4); // v2: int8 A8 down input per slot
  L.as = o;          o += al64(R * T);
  L.asum = o;        o += al64(R * T);
  L.words = o;
  return L;
}

// ---------------------------------------------------------------- routing
__global__ void count_kernel(const int* __restrict__ ids, int MT, int Kl, const int* __restrict__ emap,
                             int* __restrict__ counts) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= MT) return;
  int id = ids[i];
  if (id < 0 || id >= Kl) return;
  int e = emap[id];
  if (e >= 0) atomicAdd(counts + e, 1);
}

__global__ void scan_kernel(const int* __restrict__ counts, int E, int* __restrict__ offsets, int* __restrict__ total,
                            int* __restrict__ active) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int s = 0, na = 0;
  for (int e = 0; e < E; ++e) {
    offsets[e] = s;
    const int c = counts[e];
    s += c;
    if (c > 0) active[na++] = e;
  }
  offsets[E] = s;
  total[0] = s;
  total[1] = na;
}

__global__ void scatter_kernel(const int* __restrict__ ids, int MT, int T, int Kl, const int* __restrict__ emap,
                               const int* __restrict__ offsets, int* __restrict__ fill, int* __restrict__ slot_token,
                               int* __restrict__ slot_expert, int* __restrict__ slot_of) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= MT) return;
  int id = ids[i];
  int e = (id >= 0 && id < Kl) ? emap[id] : -1;
  if (e < 0) { slot_of[i] = -1; return; }
  int s = offsets[e] + atomicAdd(fill + e, 1);
  slot_token[s] = i / T;
  slot_expert[s] = e;
  slot_of[i] = s;
}

// ---------------------------------------------------------------- shared helpers
__device__ __forceinline__ bool sign_bit(const uint32_t* __restrict__ bits, int i) {
  return (__ldg(bits + (i >> 5)) >> (i & 31)) & 1u;
}

// In-place orthonormal-less FWHT over blocks of size b in a shared vector of length n (caller scales by 1/sqrt(b)).
__device__ __forceinline__ void fwht_shared(float* v, int n, int b) {
  for (int h = 1; h < b; h <<= 1) {
    for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
      int j = (i / h) * 2 * h + (i % h);
      float a = v[j], c = v[j + h];
      v[j] = a + c;
      v[j + h] = a - c;
    }
    __syncthreads();
  }
}

// xrot[m, blk] = had_b(sigma ⊙ x[m, blk]) / sqrt(b)
__global__ void rot_in_kernel(const __nv_bfloat16* __restrict__ x, int D, const uint32_t* __restrict__ sign, int b,
                              float* __restrict__ xrot) {
  extern __shared__ float sv[];
  const int m = blockIdx.y, base = blockIdx.x * b;
  const __nv_bfloat16* xr = x + (int64_t)m * D + base;
  for (int i = threadIdx.x; i < b; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    if (b > 1 && sign_bit(sign, base + i)) v = -v;
    sv[i] = v;
  }
  __syncthreads();
  fwht_shared(sv, b, b);
  const float s = rsqrtf((float)b);
  float* out = xrot + (int64_t)m * D + base;
  for (int i = threadIdx.x; i < b; i += blockDim.x) out[i] = sv[i] * s;
}

// ---------------------------------------------------------------- fused decode + GEMM (one expert x 128 rows)
template <int KS, int W, bool GU>
__global__ void __launch_bounds__(THREADS) expert_gemm_kernel(
    const int64_t* __restrict__ ptrs, const int64_t* __restrict__ meta, const float* __restrict__ units,
    const int* __restrict__ counts, const int* __restrict__ offsets, const int* __restrict__ slot_token,
    const float* __restrict__ xsrc, int64_t xstride, float* __restrict__ hout, int64_t hstride,
    __nv_bfloat16* __restrict__ yout, int64_t ystride) {
  const int e = blockIdx.y;
  const int cnt = counts[e];
  if (cnt == 0) return;
  constexpr int ST = GU ? 0 : 1;
  const int64_t* P = ptrs + ((int64_t)e * 2 + ST) * 4;
  const int64_t* Mt = meta + ((int64_t)e * 2 + ST) * 6;
  const uint32_t* __restrict__ streams = reinterpret_cast<const uint32_t*>(P[0]);
  const __half* __restrict__ srow = reinterpret_cast<const __half*>(P[1]);
  const uint32_t* __restrict__ osign = reinterpret_cast<const uint32_t*>(P[3]);
  const int K = (int)Mt[1], N = (int)Mt[2], rot_out = (int)Mt[4];
  const float centre = (float)Mt[5] * (1.0f / 256.0f);
  const float unit = units[e * 2 + ST];
  const int r0 = blockIdx.x * ROWS;
  if (r0 >= N) return;
  const int base = offsets[e];
  const int KT = K / 16;
  constexpr int B = 32 * W;  // = 64 * KS bits per tile stream

  __shared__ float Wq[ROWS][17];
  __shared__ float Xs[TT][16];
  __shared__ float Ys[TT][ROWS];

  const int tid = threadIdx.x;
  const int r = tid & (ROWS - 1);
  const int half = tid >> 7;  // tokens half*8 .. half*8+7

  for (int c0 = 0; c0 < cnt; c0 += TT) {
    const int nt = min(TT, cnt - c0);
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.f;

    for (int j = 0; j < KT; ++j) {
      // decode 8 tiles (128 rows x 16 cols): 512 steps, 2 per thread
#pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int sidx = tid + rep * THREADS;
        const int ti = sidx >> 6, t = sidx & 63;
        const uint32_t* tw = streams + ((int64_t)((r0 >> 4) + ti) * KT + j) * W;
        int s = (t + 1) * KS - 32;
        if (s < 0) s += B;
        const int wi = s >> 5, sh = s & 31;
        const uint32_t w0 = __ldg(tw + wi);
        const uint32_t w1 = __ldg(tw + (wi + 1 == W ? 0 : wi + 1));
        const uint32_t xs = sh ? ((w0 << sh) | (w1 >> (32 - sh))) : w0;
        const uint32_t r1 = xs * kSyavK[t & 3];
        const uint32_t rr = (r1 & 0x87878787u) * 0x11u + r1;
        const int p = 4 * t;
        float* dst = &Wq[ti * 16 + (p >> 4)][p & 15];
        dst[0] = (float)(rr & 255u) - centre;
        dst[1] = (float)((rr >> 8) & 255u) - centre;
        dst[2] = (float)((rr >> 16) & 255u) - centre;
        dst[3] = (float)(rr >> 24) - centre;
      }
      {
        const int tt = tid >> 4, col = tid & 15;
        float v = 0.f;
        if (tt < nt) {
          const int slot = base + c0 + tt;
          const int64_t src = GU ? (int64_t)slot_token[slot] : (int64_t)slot;
          v = xsrc[src * xstride + j * 16 + col];
        }
        Xs[tt][col] = v;
      }
      __syncthreads();
#pragma unroll
      for (int col = 0; col < 16; ++col) {
        const float wv = Wq[r][col];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(wv, Xs[half * 8 + k][col], acc[k]);
      }
      __syncthreads();
    }

    // epilogue: row scale, inverse output rotation (signs after Hadamard), store
    const float sc = unit * __half2float(srow[r0 + r]);
#pragma unroll
    for (int k = 0; k < 8; ++k) Ys[half * 8 + k][r] = acc[k] * sc;
    __syncthreads();
    for (int hh = 1; hh < rot_out; hh <<= 1) {
      for (int bidx = tid; bidx < TT * (ROWS / 2); bidx += THREADS) {
        const int tt = bidx / (ROWS / 2), i = bidx % (ROWS / 2);
        const int jj = (i / hh) * 2 * hh + (i % hh);
        const float a = Ys[tt][jj], c = Ys[tt][jj + hh];
        Ys[tt][jj] = a + c;
        Ys[tt][jj + hh] = a - c;
      }
      __syncthreads();
    }
    const int grow = r0 + r;
    float sg = 1.f;
    if (rot_out > 1) sg = (sign_bit(osign, grow) ? -1.f : 1.f) * rsqrtf((float)rot_out);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int tt = half * 8 + k;
      if (tt < nt) {
        const int64_t slot = base + c0 + tt;
        const float v = Ys[tt][r] * sg;
        if (GU) hout[slot * hstride + grow] = v;
        else yout[slot * ystride + grow] = __float2bfloat16(v);
      }
    }
    __syncthreads();
  }
}

// a = silu(min(g, L)) * clamp(u, -L, L); then down input rotation R_in(a) = had_b(sigma_in ⊙ a) into the gate half.
__global__ void act_rot_kernel(float* __restrict__ h, int64_t hstride, int I, const int* __restrict__ total,
                               const int* __restrict__ slot_expert, const int64_t* __restrict__ ptrs,
                               const int64_t* __restrict__ meta, float limit) {
  extern __shared__ float av[];
  const int s = blockIdx.x;
  if (s >= *total) return;
  const int e = slot_expert[s];
  const uint32_t* sin = reinterpret_cast<const uint32_t*>(ptrs[((int64_t)e * 2 + 1) * 4 + 2]);
  const int b = (int)meta[((int64_t)e * 2 + 1) * 6 + 3];
  float* row = h + (int64_t)s * hstride;
  for (int i = threadIdx.x; i < I; i += blockDim.x) {
    float g = row[i], u = row[I + i];
    if (limit > 0.f) {
      g = fminf(g, limit);
      u = fminf(fmaxf(u, -limit), limit);
    }
    float v = g / (1.f + expf(-g)) * u;
    if (b > 1 && sign_bit(sin, i)) v = -v;
    av[i] = v;
  }
  __syncthreads();
  fwht_shared(av, I, b);
  const float sc = rsqrtf((float)b);
  for (int i = threadIdx.x; i < I; i += blockDim.x) row[i] = av[i] * sc;
}

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }

// ================================================================ v2: A8 integer route (FORMAT §9.2 / §9.3)
// Block reductions (blockDim multiple of 32, <= 1024).
__device__ __forceinline__ float block_max(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  v = (l < nw) ? red[l] : 0.f;
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ int block_sum(int v, int* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  v = (l < nw) ? red[l] : 0;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Quantize a rotated fp32 vector held in shared memory to int8 (whole-vector amax, §9.2 step 2).
__device__ __forceinline__ void quantize_shared(const float* sv, int n, float pre, int8_t* __restrict__ q,
                                                float* __restrict__ qs, int* __restrict__ qsum, float* redf, int* redi) {
  float m = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, fabsf(sv[i] * pre));
  const float amax = fmaxf(block_max(m, redf), 1e-8f);
  const float s = 127.f / amax;
  int sum = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    int a = __float2int_rn(sv[i] * pre * s);
    a = max(-127, min(127, a));
    q[i] = (int8_t)a;
    sum += a;
  }
  sum = block_sum(sum, redi);
  if (threadIdx.x == 0) { *qs = amax / 127.f; *qsum = sum; }
}

// xq[m] = A8( had_b(sigma ⊙ x[m]) / sqrt(b) ) over the whole hidden vector.
__global__ void __launch_bounds__(1024) quant_rot_in_kernel(const __nv_bfloat16* __restrict__ x, int D,
                                                            const uint32_t* __restrict__ sign, int b,
                                                            int8_t* __restrict__ xq, float* __restrict__ xs,
                                                            int* __restrict__ xsum) {
  extern __shared__ float sv[];
  __shared__ float redf[32];
  __shared__ int redi[32];
  const int m = blockIdx.x;
  const __nv_bfloat16* xr = x + (int64_t)m * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    if (b > 1 && sign_bit(sign, i)) v = -v;
    sv[i] = v;
  }
  __syncthreads();
  fwht_shared(sv, D, b);
  quantize_shared(sv, D, rsqrtf((float)b), xq + (int64_t)m * D, xs + m, xsum + m, redf, redi);
}

// a = swiglu_limit(h); down input rotation; A8 per slot over this rank's share (§9.4 per-card segment amax).
__global__ void act_rot_q_kernel(const float* __restrict__ h, int64_t hstride, int I, const int* __restrict__ total,
                                 const int* __restrict__ slot_expert, const int64_t* __restrict__ ptrs,
                                 const int64_t* __restrict__ meta, float limit, int8_t* __restrict__ aq,
                                 float* __restrict__ as, int* __restrict__ asum) {
  extern __shared__ float av[];
  __shared__ float redf[32];
  __shared__ int redi[32];
  const int s = blockIdx.x;
  if (s >= total[0]) return;
  const int e = slot_expert[s];
  const uint32_t* sin = reinterpret_cast<const uint32_t*>(ptrs[((int64_t)e * 2 + 1) * 4 + 2]);
  const int b = (int)meta[((int64_t)e * 2 + 1) * 6 + 3];
  const float* row = h + (int64_t)s * hstride;
  for (int i = threadIdx.x; i < I; i += blockDim.x) {
    float g = row[i], u = row[I + i];
    if (limit > 0.f) {
      g = fminf(g, limit);
      u = fminf(fmaxf(u, -limit), limit);
    }
    float v = g / (1.f + expf(-g)) * u;
    if (b > 1 && sign_bit(sin, i)) v = -v;
    av[i] = v;
  }
  __syncthreads();
  fwht_shared(av, I, b);
  quantize_shared(av, I, rsqrtf((float)b), aq + (int64_t)s * I, as + s, asum + s, redf, redi);
}

// One block = one active expert x 128 output rows; 8 row-strip warps x NWK split-K warps.
// Lane l decodes steps l and l+32 of every tile in its strip: rows l/4 and 8+l/4, columns 4*(l%4)..+3.
// Integer inner product with signed q_s8 = q ^ 0x80 and c256' = c256 - 32768 (§9.3 implementer note).
constexpr int TOKP = 8;
template <int KS, int W, bool GU, int NWK>
__global__ void __launch_bounds__(256 * NWK) expert_gemv_a8_kernel(
    const int* __restrict__ active, const int* __restrict__ total, const int64_t* __restrict__ ptrs,
    const int64_t* __restrict__ meta, const float* __restrict__ units, const int* __restrict__ counts,
    const int* __restrict__ offsets, const int* __restrict__ slot_token, const int8_t* __restrict__ aq,
    int64_t astride, const float* __restrict__ ascale, const int* __restrict__ asum, float* __restrict__ hout,
    int64_t hstride, __nv_bfloat16* __restrict__ yout, int64_t ystride) {
  if ((int)blockIdx.y >= total[1]) return;
  const int e = active[blockIdx.y];
  const int cnt = counts[e];
  constexpr int ST = GU ? 0 : 1;
  const int64_t* P = ptrs + ((int64_t)e * 2 + ST) * 4;
  const int64_t* Mt = meta + ((int64_t)e * 2 + ST) * 6;
  const uint32_t* __restrict__ streams = reinterpret_cast<const uint32_t*>(P[0]);
  const __half* __restrict__ srow = reinterpret_cast<const __half*>(P[1]);
  const uint32_t* __restrict__ osign = reinterpret_cast<const uint32_t*>(P[3]);
  const int K = (int)Mt[1], N = (int)Mt[2], rot_out = (int)Mt[4];
  const float cprime = ((float)Mt[5] - 32768.f) * (1.0f / 256.0f);  // centre - 128
  const float unit = units[e * 2 + ST];
  const int r0 = blockIdx.x * ROWS;
  if (r0 >= N) return;
  const int base = offsets[e];
  const int KT = K / 16;
  constexpr int B = 32 * W;

  __shared__ int red[NWK][ROWS][TOKP];
  __shared__ float Ys[TOKP][ROWS];
  __shared__ int srcrow[TOKP];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wr = warp & 7, ws = warp >> 3;
  const int cg = lane & 3, ra = lane >> 2, rb = 8 + (lane >> 2);
  int sA = (lane + 1) * KS - 32;
  if (sA < 0) sA += B;
  int sB = (lane + 33) * KS - 32;
  const int wiA = sA >> 5, shA = sA & 31, wiA1 = (wiA + 1 == W) ? 0 : wiA + 1;
  const int wiB = sB >> 5, shB = sB & 31, wiB1 = (wiB + 1 == W) ? 0 : wiB + 1;
  const uint32_t kc = kSyavK[lane & 3];
  const uint32_t* __restrict__ tw = streams + (int64_t)((r0 >> 4) + wr) * KT * W;

  for (int c0 = 0; c0 < cnt; c0 += TOKP) {
    const int nt = min(TOKP, cnt - c0);
    if (tid < TOKP) srcrow[tid] = (tid < nt) ? (GU ? slot_token[base + c0 + tid] : base + c0 + tid) : 0;
    __syncthreads();
    const int8_t* arow[TOKP];
#pragma unroll
    for (int t = 0; t < TOKP; ++t) arow[t] = aq + (int64_t)srcrow[t] * astride + 4 * cg;
    int accA[TOKP], accB[TOKP];
#pragma unroll
    for (int t = 0; t < TOKP; ++t) { accA[t] = 0; accB[t] = 0; }

    for (int j = ws; j < KT; j += NWK) {
      const uint32_t* tj = tw + j * W;
      const uint32_t a0 = __ldg(tj + wiA), a1 = __ldg(tj + wiA1);
      const uint32_t b0 = __ldg(tj + wiB), b1 = __ldg(tj + wiB1);
      const uint32_t xA = __funnelshift_l(a1, a0, shA), xB = __funnelshift_l(b1, b0, shB);
      uint32_t r1 = xA * kc;
      const int qa = (int)(((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u);
      r1 = xB * kc;
      const int qb = (int)(((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u);
#pragma unroll
      for (int t = 0; t < TOKP; ++t) {
        if (t < nt) {
          const int a4 = __ldg(reinterpret_cast<const int*>(arow[t] + j * 16));
          accA[t] = __dp4a(qa, a4, accA[t]);
          accB[t] = __dp4a(qb, a4, accB[t]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < TOKP; ++t) {
      accA[t] += __shfl_xor_sync(0xffffffffu, accA[t], 1);
      accA[t] += __shfl_xor_sync(0xffffffffu, accA[t], 2);
      accB[t] += __shfl_xor_sync(0xffffffffu, accB[t], 1);
      accB[t] += __shfl_xor_sync(0xffffffffu, accB[t], 2);
    }
    if (cg == 0) {
#pragma unroll
      for (int t = 0; t < TOKP; ++t) {
        red[ws][wr * 16 + ra][t] = accA[t];
        red[ws][wr * 16 + rb][t] = accB[t];
      }
    }
    __syncthreads();
    if (tid < ROWS) {
      const float sr = unit * __half2float(srow[r0 + tid]);
#pragma unroll
      for (int t = 0; t < TOKP; ++t) {
        float v = 0.f;
        if (t < nt) {
          int acc = 0;
#pragma unroll
          for (int w = 0; w < NWK; ++w) acc += red[w][tid][t];
          const int src = srcrow[t];
          v = ((float)acc - cprime * (float)asum[src]) * ascale[src] * sr;
        }
        Ys[t][tid] = v;
      }
    }
    __syncthreads();
    for (int hh = 1; hh < rot_out; hh <<= 1) {
      for (int bidx = tid; bidx < TOKP * (ROWS / 2); bidx += blockDim.x) {
        const int tt = bidx / (ROWS / 2), i = bidx % (ROWS / 2);
        const int jj = (i / hh) * 2 * hh + (i % hh);
        const float a = Ys[tt][jj], c = Ys[tt][jj + hh];
        Ys[tt][jj] = a + c;
        Ys[tt][jj + hh] = a - c;
      }
      __syncthreads();
    }
    if (tid < ROWS) {
      const int grow = r0 + tid;
      float sg = 1.f;
      if (rot_out > 1) sg = (sign_bit(osign, grow) ? -1.f : 1.f) * rsqrtf((float)rot_out);
#pragma unroll
      for (int t = 0; t < TOKP; ++t) {
        if (t < nt) {
          const int64_t slot = base + c0 + t;
          const float v = Ys[t][tid] * sg;
          if (GU) hout[slot * hstride + grow] = v;
          else yout[slot * ystride + grow] = __float2bfloat16(v);
        }
      }
    }
    __syncthreads();
  }
}

template <bool GU>
void launch_gemv_a8(int64_t code, dim3 grid, cudaStream_t st, const int* active, const int* total,
                    const int64_t* ptrs, const int64_t* meta, const float* units, const int* counts,
                    const int* offsets, const int* slot_token, const int8_t* aq, int64_t astride,
                    const float* ascale, const int* asum, float* hout, int64_t hstride, __nv_bfloat16* yout,
                    int64_t ystride) {
  constexpr int NWK = 2;
#define FITQ_LAUNCH_A8(KS_, W_)                                                                               \
  expert_gemv_a8_kernel<KS_, W_, GU, NWK><<<grid, 256 * NWK, 0, st>>>(active, total, ptrs, meta, units,      \
                                                                      counts, offsets, slot_token, aq,       \
                                                                      astride, ascale, asum, hout, hstride,  \
                                                                      yout, ystride)
  switch (code) {
    case 0: FITQ_LAUNCH_A8(8, 16); break;
    case 1: FITQ_LAUNCH_A8(10, 20); break;
    case 2: FITQ_LAUNCH_A8(12, 24); break;
    default: TORCH_CHECK(false, "_fitq_C v2: unsupported code id ", code);
  }
#undef FITQ_LAUNCH_A8
}

template <typename WT>
__global__ void reduce_kernel(const __nv_bfloat16* __restrict__ y, const int* __restrict__ slot_of,
                              const WT* __restrict__ w, int T, int D, __nv_bfloat16* __restrict__ out) {
  const int m = blockIdx.x;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.f;
    for (int k = 0; k < T; ++k) {
      const int s = slot_of[m * T + k];
      if (s >= 0) acc = fmaf(to_f(w[m * T + k]), __bfloat162float(y[(int64_t)s * D + d]), acc);
    }
    out[(int64_t)m * D + d] = __float2bfloat16(acc);
  }
}

template <bool GU>
void launch_gemm(int64_t code, dim3 grid, cudaStream_t st, const int64_t* ptrs, const int64_t* meta,
                 const float* units, const int* counts, const int* offsets, const int* slot_token, const float* xsrc,
                 int64_t xstride, float* hout, int64_t hstride, __nv_bfloat16* yout, int64_t ystride) {
#define FITQ_LAUNCH(KS_, W_)                                                                                    \
  expert_gemm_kernel<KS_, W_, GU><<<grid, THREADS, 0, st>>>(ptrs, meta, units, counts, offsets, slot_token, xsrc, \
                                                           xstride, hout, hstride, yout, ystride)
  switch (code) {
    case 0: FITQ_LAUNCH(8, 16); break;
    case 1: FITQ_LAUNCH(10, 20); break;
    case 2: FITQ_LAUNCH(12, 24); break;
    default: TORCH_CHECK(false, "_fitq_C v1: unsupported code id ", code);
  }
#undef FITQ_LAUNCH
}

bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

// FITQ_KERNEL=v1 selects the fp32 reference-style path; default is the v2 A8/dp4a path.
bool use_v1() {
  static const bool v = [] {
    const char* s = std::getenv("FITQ_KERNEL");
    return s != nullptr && std::string(s) == "v1";
  }();
  return v;
}

}  // namespace

int64_t fitq_moe_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter, int64_t topk,
                                int64_t local_experts) {
  return ws_layout(max_rows, hidden, inter, topk, local_experts).words;
}

void fitq_moe_fused(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
                    const at::Tensor& ptrs, const at::Tensor& meta, const at::Tensor& units,
                    const at::Tensor& expert_map, const at::Tensor& shared_gu_sign, int64_t gu_rot_in,
                    int64_t inter, double swiglu_limit, at::Tensor& out, at::Tensor& ws, int64_t gu_code_id,
                    int64_t dn_code_id) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2,
              "_fitq_C: x must be contiguous CUDA bf16 [M, D]");
  const int64_t M = x.size(0), D = x.size(1), I = inter;
  if (M == 0) return;
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous() && topk_ids.size(0) == M,
              "_fitq_C: topk_ids must be contiguous int32 [M, topk]");
  const int64_t T = topk_ids.size(1);
  TORCH_CHECK(topk_w.is_contiguous() && topk_w.size(0) == M && topk_w.size(1) == T &&
                  (topk_w.scalar_type() == at::kFloat || topk_w.scalar_type() == at::kBFloat16),
              "_fitq_C: topk_w must be contiguous f32/bf16 [M, topk]");
  TORCH_CHECK(ptrs.scalar_type() == at::kLong && ptrs.dim() == 3 && ptrs.size(1) == 2 && ptrs.size(2) == 4,
              "_fitq_C: ptrs must be int64 [E, 2, 4]");
  const int64_t E = ptrs.size(0);
  TORCH_CHECK(meta.scalar_type() == at::kLong && meta.size(0) == E && meta.size(1) == 2 && meta.size(2) == 6,
              "_fitq_C: meta must be int64 [E, 2, 6]");
  TORCH_CHECK(units.scalar_type() == at::kFloat && units.numel() == E * 2, "_fitq_C: units must be f32 [E, 2]");
  TORCH_CHECK(expert_map.scalar_type() == at::kInt && expert_map.is_contiguous(), "_fitq_C: expert_map int32");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == M && out.size(1) == D,
              "_fitq_C: out must be contiguous bf16 [M, D]");
  TORCH_CHECK(ws.scalar_type() == at::kInt && ws.is_contiguous(), "_fitq_C: ws must be int32");
  TORCH_CHECK((gu_code_id >= 0 && gu_code_id <= 2) && (dn_code_id >= 0 && dn_code_id <= 2),
              "_fitq_C v1 supports uniform SyAv codes (t2/t2p5/t3) per layer; got gu=", gu_code_id,
              " dn=", dn_code_id);
  TORCH_CHECK(D % 128 == 0 && (2 * I) % 128 == 0 && I % 16 == 0, "_fitq_C: need D%128==0 and (2I)%128==0");
  TORCH_CHECK(is_pow2(gu_rot_in) && gu_rot_in <= 4096 && D % gu_rot_in == 0, "_fitq_C: bad gate_up rot_in ",
              gu_rot_in);
  TORCH_CHECK(I * 4 <= 96 * 1024, "_fitq_C: intermediate too large for act_rot shared memory");

  const WsLayout L = ws_layout(M, D, I, T, E);
  TORCH_CHECK(L.words <= ws.numel(), "_fitq_C: workspace too small (", ws.numel(), " < ", L.words, " words)");

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();
  int32_t* w32 = ws.data_ptr<int32_t>();
  int* counts = w32 + L.counts;
  int* fill = w32 + L.fill;
  int* total = w32 + L.total;
  int* offsets = w32 + L.offsets;
  int* slot_token = w32 + L.slot_token;
  int* slot_expert = w32 + L.slot_expert;
  int* slot_of = w32 + L.slot_of;
  float* xrot = reinterpret_cast<float*>(w32 + L.xrot);
  float* hbuf = reinterpret_cast<float*>(w32 + L.h);
  __nv_bfloat16* ybuf = reinterpret_cast<__nv_bfloat16*>(w32 + L.y);

  const int MT = (int)(M * T), Kl = (int)expert_map.size(0);
  const int* ids = topk_ids.data_ptr<int>();
  const int* emap = expert_map.data_ptr<int>();
  const int64_t* P = ptrs.data_ptr<int64_t>();
  const int64_t* Mt = meta.data_ptr<int64_t>();
  const float* U = units.data_ptr<float>();

  C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, (size_t)(L.offsets - L.counts) * 4, st));
  const int rb = (MT + 255) / 256;
  int* active = w32 + L.active;
  count_kernel<<<rb, 256, 0, st>>>(ids, MT, Kl, emap, counts);
  scan_kernel<<<1, 32, 0, st>>>(counts, (int)E, offsets, total, active);
  scatter_kernel<<<rb, 256, 0, st>>>(ids, MT, (int)T, Kl, emap, offsets, fill, slot_token, slot_expert, slot_of);

  const int b = (int)gu_rot_in;
  const uint32_t* gsign = reinterpret_cast<const uint32_t*>(shared_gu_sign.data_ptr());
  const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  if (use_v1()) {
    rot_in_kernel<<<dim3((unsigned)(D / b), (unsigned)M), (unsigned)std::min(b, 1024), (size_t)b * 4, st>>>(
        xb, (int)D, gsign, b, xrot);
    launch_gemm<true>(gu_code_id, dim3((unsigned)(2 * I / ROWS), (unsigned)E), st, P, Mt, U, counts, offsets,
                      slot_token, xrot, D, hbuf, 2 * I, nullptr, 0);
    act_rot_kernel<<<MT, 256, (size_t)I * 4, st>>>(hbuf, 2 * I, (int)I, total, slot_expert, P, Mt,
                                                   (float)swiglu_limit);
    launch_gemm<false>(dn_code_id, dim3((unsigned)(D / ROWS), (unsigned)E), st, P, Mt, U, counts, offsets,
                       slot_token, hbuf, 2 * I, nullptr, 0, ybuf, D);
  } else {
    int8_t* xq = reinterpret_cast<int8_t*>(w32 + L.xq);
    float* xs = reinterpret_cast<float*>(w32 + L.xs);
    int* xsum = w32 + L.xsum;
    int8_t* aq = reinterpret_cast<int8_t*>(w32 + L.aq);
    float* as = reinterpret_cast<float*>(w32 + L.as);
    int* asum = w32 + L.asum;
    const unsigned ny = (unsigned)std::min<int64_t>(E, MT);  // upper bound on active experts
    TORCH_CHECK(D * 4 <= 96 * 1024, "_fitq_C v2: hidden too large for quant_rot_in shared memory");
    quant_rot_in_kernel<<<(unsigned)M, 1024, (size_t)D * 4, st>>>(xb, (int)D, gsign, b, xq, xs, xsum);
    launch_gemv_a8<true>(gu_code_id, dim3((unsigned)(2 * I / ROWS), ny), st, active, total, P, Mt, U, counts,
                         offsets, slot_token, xq, D, xs, xsum, hbuf, 2 * I, nullptr, 0);
    act_rot_q_kernel<<<MT, 256, (size_t)I * 4, st>>>(hbuf, 2 * I, (int)I, total, slot_expert, P, Mt,
                                                     (float)swiglu_limit, aq, as, asum);
    launch_gemv_a8<false>(dn_code_id, dim3((unsigned)(D / ROWS), ny), st, active, total, P, Mt, U, counts,
                          offsets, slot_token, aq, I, as, asum, nullptr, 0, ybuf, D);
  }

  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (topk_w.scalar_type() == at::kFloat)
    reduce_kernel<float><<<(unsigned)M, 256, 0, st>>>(ybuf, slot_of, topk_w.data_ptr<float>(), (int)T, (int)D, o);
  else
    reduce_kernel<__nv_bfloat16><<<(unsigned)M, 256, 0, st>>>(
        ybuf, slot_of, reinterpret_cast<const __nv_bfloat16*>(topk_w.data_ptr()), (int)T, (int)D, o);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
