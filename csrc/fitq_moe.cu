// SPDX-License-Identifier: Apache-2.0
// _fitq_C host entry: argument checks, workspace layout, dispatch between the v3 fast path (fitq_fast.cu) and the
// general A8/dp4a path (kernels below: all seven FITQ code types, per-expert mixed codes read from meta,
// rot_in in {1 .. 4096}, rot_out in {1 .. 128}; sign pointers are never read when the rotation block is 1).
//
// Math (Morrowmake/fitq FORMAT.md):
//   decode   6.1/6.2: tile (i,j) = W u32 words, 64 steps, state = 32-bit MSB-first window ending before bit (t+1)*kS
//                     (tail-biting), r1 = x*K[t&3], r = (r1 & 0x87878787)*0x11 + r1, 4 bytes = q of row p/16, cols p%16..
//   value    6.7:     w~ = ((q - c) * unit) * s_row[r]          (unit*s_row folded into the epilogue, 9.4 allows it)
//   rotation 7.2:     W x = R_out^-1( W~ . R_in(x) ),  R(x) = had_b(sigma * x),  R^-1(y) = sigma * had_b(y)
//   expert   vLLM:    h = W_gu x;  a = silu(min(g, L)) * clamp(u, -L, L);  y = W_dn a;  out = sum_k w_k * y_k
//
// Activation route (declared, FORMAT 9.4): A8 everywhere. gate_up input: amax over the whole rotated hidden vector.
// down input: amax over this rank's share of the intermediate (per-card segment of whole rotation blocks).
// Determinism: every (token, expert) pair gets its own slot and is reduced in top-k order -> bit-reproducible.
// CUDA-graph safe: no host syncs, no allocations, fixed grids derived from tensor shapes only.
#include "fitq_codec.h"
#include "fitq_common.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int ROWS = 128;  // output rows per GEMM block (>= every legal rot_out)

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
                                 float* __restrict__ as, int* __restrict__ asum, int slot_lo) {
  extern __shared__ float av[];
  __shared__ float redf[32];
  __shared__ int redi[32];
  const int s = slot_lo + blockIdx.x;  // h holds the slots of this chunk only
  if (s >= total[0]) return;
  const int e = slot_expert[s];
  const uint32_t* sin = reinterpret_cast<const uint32_t*>(ptrs[((int64_t)e * 2 + 1) * 4 + 2]);
  const int b = (int)meta[((int64_t)e * 2 + 1) * 6 + 3];
  const float* row = h + (int64_t)blockIdx.x * hstride;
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
// The code type is read per expert from meta[e, stage, 0], so a layer may mix code types freely.
constexpr int TOKP = 8;
template <bool GU, int NWK>
__global__ void __launch_bounds__(256 * NWK) expert_gemv_a8_kernel(
    const int* __restrict__ active, const int* __restrict__ total, const int64_t* __restrict__ ptrs,
    const int64_t* __restrict__ meta, const float* __restrict__ units, const int* __restrict__ counts,
    const int* __restrict__ offsets, const int* __restrict__ slot_token, const int8_t* __restrict__ aq,
    int64_t astride, const float* __restrict__ ascale, const int* __restrict__ asum, float* __restrict__ hout,
    int64_t hstride, int16_t* __restrict__ yout, int64_t ystride, float* __restrict__ yscale, int slot_lo,
    int slot_hi, int blk0) {
  if ((int)blockIdx.y >= total[1]) return;
  const int e = active[blockIdx.y];
  const int cnt = counts[e];
  constexpr int ST = GU ? 0 : 1;
  const int64_t* P = ptrs + ((int64_t)e * 2 + ST) * 4;
  const int64_t* Mt = meta + ((int64_t)e * 2 + ST) * 6;
  const uint32_t* __restrict__ streams = reinterpret_cast<const uint32_t*>(P[0]);
  const __half* __restrict__ srow = reinterpret_cast<const __half*>(P[1]);
  const uint32_t* __restrict__ osign = reinterpret_cast<const uint32_t*>(P[3]);
  const int code = (int)Mt[0], W = fitq::code_words(code);
  if (W == 0) return;  // unknown code id: nothing sensible to compute
  const int K = (int)Mt[1], N = (int)Mt[2], rot_out = (int)Mt[4];
  const long long c256s = (long long)Mt[5] - 32768;  // 256 * (centre - 128)
  const float unit = units[e * 2 + ST] * (1.0f / 256.0f);
  const int r0 = (blk0 + (int)blockIdx.x) * ROWS;  // down runs in passes over row blocks blk0 ..
  if (r0 >= N) return;
  const int base = offsets[e];
  const int KT = K / 16;

  __shared__ int red[NWK][ROWS][TOKP];
  __shared__ float Ys[TOKP][ROWS];
  __shared__ int srcrow[TOKP];
  __shared__ float tmax[TOKP];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wr = warp & 7, ws = warp >> 3;
  const int cg = lane & 3, ra = lane >> 2, rb = 8 + (lane >> 2);
  const uint32_t* __restrict__ tw = streams + (int64_t)((r0 >> 4) + wr) * KT * W;

  for (int c0 = 0; c0 < cnt; c0 += TOKP) {
    const int nt = min(TOKP, cnt - c0);
    if (base + c0 >= slot_hi || base + c0 + nt <= slot_lo) continue;  // gate_up runs in chunks of slots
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
      const int qa = (int)(fitq::step_word(tj, code, lane) ^ 0x80808080u);
      const int qb = (int)(fitq::step_word(tj, code, lane + 32) ^ 0x80808080u);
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
          v = (float)(256LL * acc - c256s * asum[src]) * (ascale[src] * sr);  // exact integer centre removal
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
          if (GU) {
            if (slot >= slot_lo && slot < slot_hi) hout[(slot - slot_lo) * hstride + grow] = v;
          } else {
            Ys[t][tid] = v;
          }
        }
      }
    }
    __syncthreads();
    if constexpr (!GU) {  // y as int16 with one fp32 scale per (slot, 128-row block): same format as the fast path
      if (tid < nt) {
        float m = 0.f, nf = 0.f;
        for (int r = 0; r < ROWS; ++r) {
          const float v = Ys[tid][r];
          m = fmaxf(m, fabsf(v));
          nf += v * 0.f;  // NaN / Inf anywhere in the block poisons its scale
        }
        tmax[tid] = m;
        yscale[(int64_t)(base + c0 + tid) * (N / ROWS) + blk0 + blockIdx.x] = m / 32767.f + nf;
      }
      __syncthreads();
      if (tid < ROWS) {
#pragma unroll
        for (int t = 0; t < TOKP; ++t) {
          if (t < nt) {
            const float qs = tmax[t] > 0.f ? 32767.f / tmax[t] : 0.f;
            const int q = max(-32767, min(32767, __float2int_rn(Ys[t][tid] * qs)));
            yout[(int64_t)(base + c0 + t) * ystride + (r0 - blk0 * ROWS) + tid] = (int16_t)q;
          }
        }
      }
      __syncthreads();
    }
  }
}

template <bool GU>
void launch_gemv_a8(dim3 grid, cudaStream_t st, const int* active, const int* total, const int64_t* ptrs,
                    const int64_t* meta, const float* units, const int* counts, const int* offsets,
                    const int* slot_token, const int8_t* aq, int64_t astride, const float* ascale, const int* asum,
                    float* hout, int64_t hstride, int16_t* yout, int64_t ystride, float* yscale, int slot_lo,
                    int slot_hi, int blk0) {
  constexpr int NWK = 2;
  expert_gemv_a8_kernel<GU, NWK><<<grid, 256 * NWK, 0, st>>>(active, total, ptrs, meta, units, counts, offsets,
                                                             slot_token, aq, astride, ascale, asum, hout, hstride,
                                                             yout, ystride, yscale, slot_lo, slot_hi, blk0);
}

// Decode conformance op: one block per tile, thread t decodes step t.
__global__ void decode_tiles_kernel(const uint32_t* __restrict__ words, int code, int W, uint8_t* __restrict__ q) {
  const uint32_t r = fitq::step_word(words + (int64_t)blockIdx.x * W, code, threadIdx.x);
  *reinterpret_cast<uint32_t*>(q + (int64_t)blockIdx.x * 256 + 4 * threadIdx.x) = r;
}

bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

// FITQ_KERNEL=v2 (or knob kKnobForceGeneral) forces the general path; FITQ_STAGES=n stops the fast path after n
// launches (debug).
bool force_general() {
  static const bool v = [] {
    const char* s = std::getenv("FITQ_KERNEL");
    return s != nullptr && std::string(s) == "v2";
  }();
  return v || fitq::knobs()[fitq::kKnobForceGeneral] != 0;
}
int device_sms(int dev) {
  static int cache[64] = {0};
  if (dev < 0 || dev >= 64) dev = 0;
  if (cache[dev] == 0) {
    int n = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    cache[dev] = n > 0 ? n : 108;
  }
  return cache[dev];
}

void run_general(const fitq::Call& c, cudaStream_t st) {
  const fitq::Layout L = fitq::make_layout(c.M, c.D, c.I, c.T, c.E);
  const int64_t M = c.M, D = c.D, I = c.I, T = c.T, E = c.E;
  int32_t* w32 = c.ws;
  int* counts = w32 + L.gtab;
  int* fill = counts + E;
  int* total = counts + 2 * E;
  int* offsets = counts + 2 * E + 32;
  int* active = counts + 3 * E + 64;
  int* slot_token = w32 + L.sorted;
  int* slot_expert = w32 + L.gslot_expert;
  int* slot_of = w32 + L.slot_of;
  // x~ int8 sits in r2 in front of the h chunk: aq (r1) of an earlier chunk must not overwrite it.
  float* hbuf = reinterpret_cast<float*>(w32 + L.r2 + fitq::al4((M * D + 3) / 4));
  int16_t* ybuf = reinterpret_cast<int16_t*>(w32 + L.r2);
  float* yscale = reinterpret_cast<float*>(w32 + L.yscale);
  int8_t* xq = reinterpret_cast<int8_t*>(w32 + L.r2);
  int8_t* aq = reinterpret_cast<int8_t*>(w32 + L.r1);
  float* xs = reinterpret_cast<float*>(w32 + L.xs);
  int* xsum = w32 + L.xsum;
  float* as = reinterpret_cast<float*>(w32 + L.as);
  int* asum = w32 + L.asum;
  const int MT = (int)(M * T);

  C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, (size_t)(2 * E + 32) * 4, st));
  const int rb = (MT + 255) / 256;
  count_kernel<<<rb, 256, 0, st>>>(c.ids, MT, c.Kl, c.emap, counts);
  scan_kernel<<<1, 32, 0, st>>>(counts, (int)E, offsets, total, active);
  scatter_kernel<<<rb, 256, 0, st>>>(c.ids, MT, (int)T, c.Kl, c.emap, offsets, fill, slot_token, slot_expert, slot_of);

  const unsigned ny = (unsigned)std::min<int64_t>(E, MT);  // upper bound on active experts
  TORCH_CHECK(D * 4 <= 48 * 1024, "_fitq_C general path: hidden too large for quant_rot_in shared memory");
  TORCH_CHECK(I * 4 <= 48 * 1024, "_fitq_C general path: intermediate too large for act_rot shared memory");
  quant_rot_in_kernel<<<(unsigned)M, 1024, (size_t)D * 4, st>>>(c.x, (int)D, c.gsign, c.gu_rot_in, xq, xs, xsum);
  // gate_up + activation in chunks of slots (h is fp32 [slots per chunk, 2I]); aq / as / asum cover every slot.
  const int hslots = (int)fitq::general_h_slots(M, MT, D, I);
  for (int lo = 0; lo < MT; lo += hslots) {
    const int hi = std::min(MT, lo + hslots);
    launch_gemv_a8<true>(dim3((unsigned)(2 * I / ROWS), ny), st, active, total, c.ptrs, c.meta, c.units, counts,
                         offsets, slot_token, xq, D, xs, xsum, hbuf, 2 * I, nullptr, 0, nullptr, lo, hi, 0);
    act_rot_q_kernel<<<(unsigned)(hi - lo), 256, (size_t)I * 4, st>>>(hbuf, 2 * I, (int)I, total, slot_expert, c.ptrs,
                                                                      c.meta, c.limit, aq, as, asum, lo);
  }
  // down + combine in passes over output rows (y is int16 [slots, rows per pass]).
  const int prow = (int)fitq::down_rows_per_pass(MT, D);
  for (int row0 = 0; row0 < D; row0 += prow) {
    const int rows = std::min(prow, (int)D - row0);
    launch_gemv_a8<false>(dim3((unsigned)(rows / ROWS), ny), st, active, total, c.ptrs, c.meta, c.units, counts,
                          offsets, slot_token, aq, I, as, asum, nullptr, 0, ybuf, prow, yscale, 0, INT32_MAX,
                          row0 / ROWS);
    fitq::launch_combine(c, ybuf, yscale, slot_of, row0, rows, prow, st);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

namespace fitq {
int* knobs() {
  static int k[kKnobCount] = {0};
  static const bool init = [] {
    const char* s = std::getenv("FITQ_STAGES");
    k[kKnobStages] = s != nullptr ? std::atoi(s) : 99;
    k[kKnobGridGu] = 0;        // 0 = 2 CTAs per SM
    k[kKnobGridDn] = 0;
    k[kKnobDecodeMaxA] = 384;  // routed rows up to which the 8-row decode tiles are used
    k[kKnobSplitMax] = 4;      // largest gate_up K-split
    k[kKnobSplitMaxDn] = 1;    // largest down K-split
    k[kKnobPassKiB] = 65536;   // 64 MiB
    k[kKnobCombineSplitM] = 64;
    const char* dc = std::getenv("FITQ_DECODE_CTAS");
    k[kKnobDecodeCtas] = dc != nullptr && std::atoi(dc) >= 3 ? 3 : 2;  // default: the shipped 2 CTAs per SM
    return true;
  }();
  (void)init;
  return k;
}
}  // namespace fitq

int64_t fitq_moe_debug_knob(int64_t idx, int64_t value) {
  TORCH_CHECK(idx >= 0 && idx < fitq::kKnobCount, "_fitq_C: bad knob index");
  if (idx == fitq::kKnobKernelInfo)
    return fitq::gemm_kernel_info(int(value & 3), (value & 4) != 0, (value & 8) != 0, (value & 64) ? 3 : 2,
                                  int((value >> 4) & 3));
  const int old = fitq::knobs()[idx];
  if (idx == fitq::kKnobPassKiB) TORCH_CHECK(value >= 64, "_fitq_C: pass budget must be at least 64 KiB");
  fitq::knobs()[idx] = (int)value;
  return old;
}

int64_t fitq_moe_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter, int64_t topk,
                                int64_t local_experts) {
  return fitq::make_layout(max_rows, hidden, inter, topk, local_experts).words + 4;  // + 16 B alignment slack
}

// Debug: workspace offsets (int32 words from the 16 B aligned base) for stage-wise inspection.
std::vector<int64_t> fitq_moe_debug_layout(int64_t rows, int64_t hidden, int64_t inter, int64_t topk,
                                           int64_t local_experts) {
  const fitq::Layout L = fitq::make_layout(rows, hidden, inter, topk, local_experts);
  return {L.hdr, L.kcnt, L.tiles, L.sorted, L.slot_of, L.xs, L.xsum, L.as, L.asum, L.yscale, L.parts, L.r1, L.r2,
          L.words};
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
  TORCH_CHECK(D % 128 == 0 && (2 * I) % 128 == 0 && I % 16 == 0, "_fitq_C: need D%128==0 and (2I)%128==0");
  TORCH_CHECK(is_pow2(gu_rot_in) && gu_rot_in <= 4096 && D % gu_rot_in == 0, "_fitq_C: bad gate_up rot_in ",
              gu_rot_in);
  TORCH_CHECK(M * T < (int64_t(1) << 30), "_fitq_C: too many routed rows");

  const fitq::Layout L = fitq::make_layout(M, D, I, T, E);
  const uintptr_t raw = reinterpret_cast<uintptr_t>(ws.data_ptr<int32_t>());
  const uintptr_t base = (raw + 15) & ~uintptr_t(15);
  const int64_t skew = int64_t(base - raw) / 4;
  TORCH_CHECK(L.words + skew <= ws.numel(), "_fitq_C: workspace too small (", ws.numel(), " < ", L.words + skew,
              " words)");

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();

  fitq::Call c{};
  c.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  c.ids = topk_ids.data_ptr<int>();
  c.w = topk_w.data_ptr();
  c.w_is_f32 = topk_w.scalar_type() == at::kFloat;
  c.ptrs = ptrs.data_ptr<int64_t>();
  c.meta = meta.data_ptr<int64_t>();
  c.units = units.data_ptr<float>();
  c.emap = expert_map.data_ptr<int>();
  TORCH_CHECK(gu_rot_in == 1 || (shared_gu_sign.is_cuda() && shared_gu_sign.is_contiguous() &&
                                 (int64_t)shared_gu_sign.nbytes() * 8 >= D),
              "_fitq_C: shared_gu_sign must hold one sign bit per hidden column");
  c.gsign = gu_rot_in == 1 ? nullptr : reinterpret_cast<const uint32_t*>(shared_gu_sign.data_ptr());
  c.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  c.ws = reinterpret_cast<int32_t*>(base);
  c.M = (int)M; c.T = (int)T; c.D = (int)D; c.I = (int)I; c.E = (int)E; c.Kl = (int)expert_map.size(0);
  c.gu_rot_in = (int)gu_rot_in; c.gu_code = (int)gu_code_id; c.dn_code = (int)dn_code_id;
  c.limit = (float)swiglu_limit;
  c.sms = device_sms(x.get_device());
  c.stages = fitq::knobs()[fitq::kKnobStages];

  // Layer-uniform code ids select the fast path; -1 (mixed) or a split-trellis code takes the general path, which
  // reads every expert's code type from meta on the device.
  TORCH_CHECK(gu_code_id >= -1 && gu_code_id < fitq::kNumCodes && dn_code_id >= -1 && dn_code_id < fitq::kNumCodes,
              "_fitq_C: bad code ids gu=", gu_code_id, " dn=", dn_code_id);
  if (!force_general() && fitq::fast_supported(c)) {
    fitq::knobs()[fitq::kKnobLastPath] = 1;
    fitq::run_fast(c, st);
    return;
  }
  fitq::knobs()[fitq::kKnobLastPath] = 2;
  run_general(c, st);
}

at::Tensor fitq_debug_decode(const at::Tensor& words, int64_t code_id) {
  const int W = fitq::code_words((int)code_id);
  TORCH_CHECK(W > 0, "_fitq_C: unknown code id ", code_id);
  TORCH_CHECK(words.is_cuda() && words.scalar_type() == at::kInt && words.is_contiguous() && words.dim() == 2 &&
                  words.size(1) == W,
              "_fitq_C: words must be contiguous CUDA int32 [n, ", W, "]");
  at::Tensor q = at::empty({words.size(0), 256}, words.options().dtype(at::kByte));
  if (words.size(0) == 0) return q;
  const c10::cuda::OptionalCUDAGuard guard(words.device());
  decode_tiles_kernel<<<(unsigned)words.size(0), 64, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint32_t*>(words.data_ptr<int32_t>()), (int)code_id, W, q.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q;
}
