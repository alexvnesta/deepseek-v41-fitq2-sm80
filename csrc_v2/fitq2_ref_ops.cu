// SPDX-License-Identifier: Apache-2.0
// _fitq2_C reference & general CUDA kernels + host dispatch for FITQ 2.0 (FORMAT.md).
//
// Implements:
//   - fitq2_debug_decode       : exact 256-value tile decoder for all 15 fq codes (fq0p5..fq6)
//   - fitq2_linear_a8          : exact FITQ 2.0 linear forward (packed 0..14 input_major + plain8 15,
//                                input sign+FWHT, block-b_a8 RNE A8 with 1e-8 floor, factored-centre dot,
//                                s_row * unit, inverse output FWHT+sign)
//   - fitq2_moe_workspace_size : monotonic workspace sizing for both fast and general MoE paths
//   - fitq2_moe_debug_knob     : runtime path/tuning knobs
//   - fitq2_moe_fused          : dispatches to run_fast2 when enabled & supported, else exact general path
//
// Strict IEEE RNE arithmetic: compiled WITHOUT --use_fast_math; CUDA-graph safe (no host sync or alloc in MoE).
#include "fitq2_codec.h"
#include "fitq2_common.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace {

constexpr int kRows = 128;  // output rows per GEMM block (8 row-strip warps x 16 rows)
constexpr int kTokP = 8;    // tokens processed per K-sweep in general GEMM

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ bool sign_bit(const uint32_t* __restrict__ bits, int i) {
  return (__ldg(bits + (i >> 5)) >> (i & 31)) & 1u;
}

__device__ __forceinline__ float had_scale_dev(int b) {
  float s = 1.0f;
  while (b >= 4) {
    s *= 0.5f;
    b >>= 2;
  }
  if (b == 2) s *= 0.70710678118654752440f;
  return s;
}

__device__ __forceinline__ float load_elem(const __nv_bfloat16* p, int64_t idx) {
  return __bfloat162float(p[idx]);
}
__device__ __forceinline__ float load_elem(const float* p, int64_t idx) {
  return p[idx];
}

__device__ __forceinline__ void store_elem(__nv_bfloat16* p, int64_t idx, float v) {
  p[idx] = __float2bfloat16(v);
}
__device__ __forceinline__ void store_elem(float* p, int64_t idx, float v) {
  p[idx] = v;
}

// In-place unscaled Sylvester FWHT over blocks of size b within shared vector v[0..n-1].
__device__ __forceinline__ void fwht_shared(float* v, int n, int b) {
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

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float block_max(float v, float* red) {
  v = warp_max(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  v = (l < nw) ? red[l] : 0.0f;
  return warp_max(v);
}

__device__ __forceinline__ float block_sum_f(float v, float* red) {
  v = warp_sum_f(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  v = (l < nw) ? red[l] : 0.0f;
  return warp_sum_f(v);
}

__device__ __forceinline__ int block_sum_i(int v, int* red) {
  v = warp_sum_i(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  v = (l < nw) ? red[l] : 0;
  return warp_sum_i(v);
}

// Quantize shared fp32 chunk sv[0..chunk-1] (already rotated and scaled to fp32 x_rot) into block-b_a8 A8.
// Normative FORMAT.md Section 4 FP32 op order:
//   amax  = max(max_i |x_rot|, 1e-8)
//   s_inv = 127.0f / amax
//   a     = clamp(round_nearest_even(x_rot * s_inv), -127, 127)
//   scale = amax / 127.0f  (with NaN/Inf propagation)
__device__ __forceinline__ void quantize_chunk_a8(const float* sv, int chunk, int b_a8, int8_t* __restrict__ q_dst,
                                                  float* __restrict__ s_dst, int* __restrict__ sum_dst, float* redf,
                                                  float* redn, int* redi) {
  const int n_sub = chunk / b_a8;
  if (n_sub == 1) {
    float m = 0.0f, nf = 0.0f;
    for (int i = threadIdx.x; i < b_a8; i += blockDim.x) {
      const float v = sv[i];
      m = fmaxf(m, fabsf(v));
      nf += v * 0.0f;
    }
    const float amax = fmaxf(block_max(m, redf), 1e-8f);
    const float nan_p = block_sum_f(nf, redn);
    const float s_inv = 127.0f / amax;
    int sum = 0;
    for (int i = threadIdx.x; i < b_a8; i += blockDim.x) {
      int a = __float2int_rn(sv[i] * s_inv);
      a = max(-127, min(127, a));
      q_dst[i] = static_cast<int8_t>(a);
      sum += a;
    }
    sum = block_sum_i(sum, redi);
    if (threadIdx.x == 0) {
      s_dst[0] = amax / 127.0f + nan_p;
      sum_dst[0] = sum;
    }
  } else {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    for (int sb = warp; sb < n_sub; sb += n_warps) {
      const float* src = sv + sb * b_a8;
      int8_t* dst = q_dst + sb * b_a8;
      float m = 0.0f, nf = 0.0f;
      for (int i = lane; i < b_a8; i += 32) {
        const float v = src[i];
        m = fmaxf(m, fabsf(v));
        nf += v * 0.0f;
      }
      const float amax = fmaxf(warp_max(m), 1e-8f);
      const float nan_p = warp_sum_f(nf);
      const float s_inv = 127.0f / amax;
      int sum = 0;
      for (int i = lane; i < b_a8; i += 32) {
        int a = __float2int_rn(src[i] * s_inv);
        a = max(-127, min(127, a));
        dst[i] = static_cast<int8_t>(a);
        sum += a;
      }
      sum = warp_sum_i(sum);
      if (lane == 0) {
        s_dst[sb] = amax / 127.0f + nan_p;
        sum_dst[sb] = sum;
      }
    }
  }
}

// ---------------------------------------------------------------- 1. debug tile decode kernel
__global__ void decode_tiles_v2_kernel(const uint32_t* __restrict__ words, int code_id, int W,
                                       uint8_t* __restrict__ q) {
  const uint32_t qw = fitq2::decode_quad(words + int64_t(blockIdx.x) * W, code_id, threadIdx.x);
  *reinterpret_cast<uint32_t*>(q + int64_t(blockIdx.x) * 256 + 4 * threadIdx.x) = qw;
}

// ---------------------------------------------------------------- 2. input sign + FWHT + block-b_a8 A8 kernel
// Grid: (M, K / chunk), where chunk = max(rot_in, b_a8).
template <typename IN_T>
__global__ void __launch_bounds__(1024) quant_rot_in_a8_kernel(const IN_T* __restrict__ x, int K,
                                                               const uint32_t* __restrict__ sign_in, int rot_in,
                                                               int b_a8, int chunk, int8_t* __restrict__ xq,
                                                               float* __restrict__ xs, int* __restrict__ xsum) {
  extern __shared__ float sv[];
  __shared__ float redf[32];
  __shared__ float redn[32];
  __shared__ int redi[32];

  const int m = blockIdx.x;
  const int c = blockIdx.y;
  const int col0 = c * chunk;
  const int nb_k = K / b_a8;
  const int blk0 = col0 / b_a8;
  const IN_T* xr = x + int64_t(m) * K + col0;

  for (int i = threadIdx.x; i < chunk; i += blockDim.x) {
    float v = load_elem(xr, i);
    if (rot_in > 1 && sign_bit(sign_in, col0 + i)) v = -v;
    sv[i] = v;
  }
  __syncthreads();
  if (rot_in > 1) {
    fwht_shared(sv, chunk, rot_in);
    const float rscale = had_scale_dev(rot_in);
    for (int i = threadIdx.x; i < chunk; i += blockDim.x) sv[i] *= rscale;
    __syncthreads();
  }
  quantize_chunk_a8(sv, chunk, b_a8, xq + int64_t(m) * K + col0, xs + int64_t(m) * nb_k + blk0,
                    xsum + int64_t(m) * nb_k + blk0, redf, redn, redi);
}

// ---------------------------------------------------------------- 3. standalone output inverse rotation (rot_out > 128)
// Grid: (M, N / rot_out)
template <typename OUT_T>
__global__ void __launch_bounds__(1024) inv_rot_out_kernel(const float* __restrict__ y_rot, int N,
                                                           const uint32_t* __restrict__ out_signs, int rot_out,
                                                           OUT_T* __restrict__ out) {
  extern __shared__ float sv[];
  const int m = blockIdx.x;
  const int row0 = blockIdx.y * rot_out;
  const float* src = y_rot + int64_t(m) * N + row0;
  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) sv[i] = src[i];
  __syncthreads();
  fwht_shared(sv, rot_out, rot_out);
  const float rscale = had_scale_dev(rot_out);
  OUT_T* dst = out + int64_t(m) * N + row0;
  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) {
    float v = sv[i] * rscale;
    if (sign_bit(out_signs, row0 + i)) v = -v;
    store_elem(dst, i, v);
  }
}

// ---------------------------------------------------------------- 4. linear A8 GEMM kernel (packed 0..14 & plain8 15)
// Grid: ((N + 127) / 128), 256 threads (8 warps x 16 rows).
// When rot_out <= 128, applies inverse output FWHT + out_signs in epilogue and writes directly to OUT_T out.
// When rot_out > 128, writes raw y_rot into float* out (caller follows with inv_rot_out_kernel).
template <typename OUT_T>
__global__ void __launch_bounds__(256) linear_gemm_a8_kernel(
    const void* __restrict__ streams_ptr, const float* __restrict__ s_row, const uint32_t* __restrict__ out_signs,
    int code_id, int M, int N, int K, int rot_out, int b_a8, float unit, float centre, const int8_t* __restrict__ xq,
    const float* __restrict__ xs, const int* __restrict__ xsum, OUT_T* __restrict__ out, bool apply_rot_out) {
  const int r0 = int(blockIdx.x) * kRows;
  if (r0 >= N) return;
  const int nrows = min(kRows, N - r0);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wr = tid >> 5;  // 0..7, each warp owns 16 output rows
  const int cg = lane & 3;
  const int ra = lane >> 2;
  const int rb = 8 + (lane >> 2);

  const int NT = N >> 4;
  const int nb_k = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int W = fitq2::code_words(code_id);
  const bool is_plain8 = (code_id == fitq2::kPlain8CodeId);
  const bool needs_xor = fitq2::code_needs_s8_xor(code_id);
  const uint32_t xor_mask = needs_xor ? 0x80808080u : 0u;
  const double centre_eff = static_cast<double>(needs_xor ? (centre - 128.0f) : centre);
  const double unit_d = static_cast<double>(unit);

  const uint32_t* __restrict__ streams_u32 = reinterpret_cast<const uint32_t*>(streams_ptr);
  const uint8_t* __restrict__ streams_u8 = reinterpret_cast<const uint8_t*>(streams_ptr);
  const int ni = (r0 >> 4) + wr;
  const bool warp_active = (wr * 16 < nrows);

  const double scale_a = warp_active ? (static_cast<double>(s_row[r0 + wr * 16 + ra]) * unit_d) : 0.0;
  const double scale_b = warp_active ? (static_cast<double>(s_row[r0 + wr * 16 + rb]) * unit_d) : 0.0;

  __shared__ float Ys[kTokP][kRows];

  for (int m0 = 0; m0 < M; m0 += kTokP) {
    const int nt = min(kTokP, M - m0);
    double sumA[kTokP], sumB[kTokP];
#pragma unroll
    for (int t = 0; t < kTokP; ++t) {
      sumA[t] = 0.0;
      sumB[t] = 0.0;
    }

    if (warp_active) {
      const int8_t* arow[kTokP];
#pragma unroll
      for (int t = 0; t < kTokP; ++t) {
        arow[t] = (t < nt) ? (xq + int64_t(m0 + t) * K + 4 * cg) : nullptr;
      }

      for (int b = 0; b < nb_k; ++b) {
        int accA[kTokP], accB[kTokP];
#pragma unroll
        for (int t = 0; t < kTokP; ++t) {
          accA[t] = 0;
          accB[t] = 0;
        }
        const int ki0 = b * kt_per_blk;
        for (int ks = 0; ks < kt_per_blk; ++ks) {
          const int ki = ki0 + ks;
          int qa, qb;
          if (!is_plain8) {
            const uint32_t* tj = streams_u32 + (int64_t(ki) * NT + ni) * W;
            qa = static_cast<int>(fitq2::decode_quad(tj, code_id, lane) ^ xor_mask);
            qb = static_cast<int>(fitq2::decode_quad(tj, code_id, lane + 32) ^ xor_mask);
          } else {
            const int64_t off_a = int64_t(r0 + wr * 16 + ra) * K + int64_t(ki) * 16 + 4 * cg;
            const int64_t off_b = int64_t(r0 + wr * 16 + rb) * K + int64_t(ki) * 16 + 4 * cg;
            qa = static_cast<int>(*reinterpret_cast<const uint32_t*>(streams_u8 + off_a) ^ 0x80808080u);
            qb = static_cast<int>(*reinterpret_cast<const uint32_t*>(streams_u8 + off_b) ^ 0x80808080u);
          }
#pragma unroll
          for (int t = 0; t < kTokP; ++t) {
            if (t < nt) {
              const int a4 = __ldg(reinterpret_cast<const int*>(arow[t] + int64_t(ki) * 16));
              accA[t] = __dp4a(qa, a4, accA[t]);
              accB[t] = __dp4a(qb, a4, accB[t]);
            }
          }
        }
#pragma unroll
        for (int t = 0; t < kTokP; ++t) {
          if (t < nt) {
            accA[t] += __shfl_xor_sync(0xffffffffu, accA[t], 1);
            accA[t] += __shfl_xor_sync(0xffffffffu, accA[t], 2);
            accB[t] += __shfl_xor_sync(0xffffffffu, accB[t], 1);
            accB[t] += __shfl_xor_sync(0xffffffffu, accB[t], 2);
            if (cg == 0) {
              const int64_t bi = int64_t(m0 + t) * nb_k + b;
              const double sc = static_cast<double>(xs[bi]);
              const double corr = centre_eff * static_cast<double>(xsum[bi]);
              sumA[t] += (static_cast<double>(accA[t]) - corr) * sc;
              sumB[t] += (static_cast<double>(accB[t]) - corr) * sc;
            }
          }
        }
      }

      if (cg == 0) {
#pragma unroll
        for (int t = 0; t < kTokP; ++t) {
          if (t < nt) {
            Ys[t][wr * 16 + ra] = static_cast<float>(sumA[t] * scale_a);
            Ys[t][wr * 16 + rb] = static_cast<float>(sumB[t] * scale_b);
          }
        }
      }
    }
    __syncthreads();

    if (apply_rot_out && rot_out > 1) {
      const int half_n = nrows >> 1;
      for (int hh = 1; hh < rot_out; hh <<= 1) {
        for (int bidx = tid; bidx < nt * half_n; bidx += blockDim.x) {
          const int tt = bidx / half_n;
          const int i = bidx % half_n;
          const int jj = (i / hh) * 2 * hh + (i % hh);
          const float a = Ys[tt][jj], c = Ys[tt][jj + hh];
          Ys[tt][jj] = a + c;
          Ys[tt][jj + hh] = a - c;
        }
        __syncthreads();
      }
    }

    if (tid < nrows) {
      const int grow = r0 + tid;
      float sg = 1.0f;
      if (apply_rot_out && rot_out > 1) {
        sg = (sign_bit(out_signs, grow) ? -1.0f : 1.0f) * had_scale_dev(rot_out);
      }
#pragma unroll
      for (int t = 0; t < kTokP; ++t) {
        if (t < nt) {
          store_elem(out, int64_t(m0 + t) * N + grow, Ys[t][tid] * sg);
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------- 5. MoE routing kernels (E = global, Kl = local)
__global__ void count_v2_kernel(const int* __restrict__ ids, int MT, int E, int Kl, const int* __restrict__ emap,
                                int* __restrict__ counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= MT) return;
  const int id = ids[i];
  if (id < 0 || id >= E) return;
  const int e = emap[id];
  if (e >= 0 && e < Kl) atomicAdd(counts + e, 1);
}

__global__ void scan_v2_kernel(const int* __restrict__ counts, int Kl, int* __restrict__ offsets,
                               int* __restrict__ total, int* __restrict__ active) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int s = 0, na = 0;
  for (int e = 0; e < Kl; ++e) {
    offsets[e] = s;
    const int c = counts[e];
    s += c;
    if (c > 0) active[na++] = e;
  }
  offsets[Kl] = s;
  total[0] = s;
  total[1] = na;
}

__global__ void scatter_v2_kernel(const int* __restrict__ ids, int MT, int T, int E, int Kl,
                                  const int* __restrict__ emap, const int* __restrict__ offsets,
                                  int* __restrict__ fill, int* __restrict__ slot_token, int* __restrict__ slot_expert,
                                  int* __restrict__ slot_of) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= MT) return;
  const int id = ids[i];
  const int e = (id >= 0 && id < E) ? emap[id] : -1;
  if (e < 0 || e >= Kl) {
    slot_of[i] = -1;
    return;
  }
  const int s = offsets[e] + atomicAdd(fill + e, 1);
  slot_token[s] = i / T;
  slot_expert[s] = e;
  slot_of[i] = s;
}

// ---------------------------------------------------------------- 6. MoE general A8 GEMM kernel (gate_up & down)
// Grid: ((rows + 127) / 128, min(Kl, MT)), 256 threads.
// Uses input_major [K/16, N/16, W] tiles, raw FP32 s_row * code_unit(code_id), block-b_a8 factored-centre dot.
template <bool GU>
__global__ void __launch_bounds__(256) moe_gemm_a8_kernel(
    const int* __restrict__ active, const int* __restrict__ total, const int* __restrict__ counts,
    const int* __restrict__ offsets, const int* __restrict__ slot_token, const uint32_t* __restrict__ streams_base,
    const float* __restrict__ srow_base, const uint32_t* __restrict__ out_signs_base,
    const int64_t* __restrict__ expert_meta, int N, int K, int rot_out, int b_a8, const int8_t* __restrict__ aq,
    const float* __restrict__ ascale, const int* __restrict__ asum, float* __restrict__ out_buf, int64_t out_stride,
    int slot_lo, int slot_hi, int row0, int pass_rows, bool apply_rot_out) {
  if (int(blockIdx.y) >= total[1]) return;
  const int r_off = int(blockIdx.x) * kRows;
  if (r_off >= pass_rows) return;
  const int r0 = row0 + r_off;
  if (r0 >= N) return;
  const int nrows = min(kRows, min(pass_rows - r_off, N - r0));

  const int e = active[blockIdx.y];
  const int cnt = counts[e];
  const int base = offsets[e];
  if (base >= slot_hi || base + cnt <= slot_lo) return;

  const int64_t* em = expert_meta + int64_t(e) * 6;
  const int code = static_cast<int>(em[GU ? 0 : 1]);
  const int64_t stream_off = em[GU ? 2 : 3];
  const int64_t srow_off = em[GU ? 4 : 5];
  const bool is_plain8 = (code == fitq2::kPlain8CodeId);
  const int W = fitq2::code_words(code);
  if (!is_plain8 && W == 0) return;

  const uint32_t* __restrict__ streams_u32 = streams_base + stream_off;
  const uint8_t* __restrict__ streams_u8 = reinterpret_cast<const uint8_t*>(streams_u32);
  const float* __restrict__ srow = srow_base + srow_off;
  const int osign_words = (N + 31) >> 5;
  const uint32_t* __restrict__ osign = (rot_out > 1) ? (out_signs_base + int64_t(e) * osign_words) : nullptr;

  const bool needs_xor = fitq2::code_needs_s8_xor(code);
  const uint32_t xor_mask = needs_xor ? 0x80808080u : 0u;
  const float centre = fitq2::code_centre(code);
  const double centre_eff = static_cast<double>(needs_xor ? (centre - 128.0f) : centre);
  const double unit_d = static_cast<double>(fitq2::code_unit(code));

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wr = tid >> 5;
  const int cg = lane & 3;
  const int ra = lane >> 2;
  const int rb = 8 + (lane >> 2);

  const int NT = N >> 4;
  const int nb_k = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int ni = (r0 >> 4) + wr;
  const bool warp_active = (wr * 16 < nrows);

  const double scale_a = warp_active ? (static_cast<double>(srow[r0 + wr * 16 + ra]) * unit_d) : 0.0;
  const double scale_b = warp_active ? (static_cast<double>(srow[r0 + wr * 16 + rb]) * unit_d) : 0.0;

  __shared__ float Ys[kTokP][kRows];
  __shared__ int srcrow[kTokP];

  for (int c0 = 0; c0 < cnt; c0 += kTokP) {
    const int nt = min(kTokP, cnt - c0);
    if (base + c0 >= slot_hi || base + c0 + nt <= slot_lo) continue;
    if (tid < kTokP) {
      srcrow[tid] = (tid < nt) ? (GU ? slot_token[base + c0 + tid] : (base + c0 + tid)) : 0;
    }
    __syncthreads();

    double sumA[kTokP], sumB[kTokP];
#pragma unroll
    for (int t = 0; t < kTokP; ++t) {
      sumA[t] = 0.0;
      sumB[t] = 0.0;
    }

    if (warp_active) {
      const int8_t* arow[kTokP];
#pragma unroll
      for (int t = 0; t < kTokP; ++t) {
        arow[t] = (t < nt) ? (aq + int64_t(srcrow[t]) * K + 4 * cg) : nullptr;
      }

      for (int b = 0; b < nb_k; ++b) {
        int accA[kTokP], accB[kTokP];
#pragma unroll
        for (int t = 0; t < kTokP; ++t) {
          accA[t] = 0;
          accB[t] = 0;
        }
        const int ki0 = b * kt_per_blk;
        for (int ks = 0; ks < kt_per_blk; ++ks) {
          const int ki = ki0 + ks;
          int qa, qb;
          if (!is_plain8) {
            const uint32_t* tj = streams_u32 + (int64_t(ki) * NT + ni) * W;
            qa = static_cast<int>(fitq2::decode_quad(tj, code, lane) ^ xor_mask);
            qb = static_cast<int>(fitq2::decode_quad(tj, code, lane + 32) ^ xor_mask);
          } else {
            // Expert plain8 is tiled [N/16][K/64][16][64] (fitq2_common.h). When K % 64 != 0 the last tile of each
            // 16-row band is K % 64 bytes wide, so a band always holds exactly 16 * K bytes.
            const int kt64 = ki >> 2;
            const int tile_w = min(64, K - 64 * kt64);
            const uint8_t* tile =
                streams_u8 + int64_t(ni) * 16 * K + int64_t(kt64) * 1024 + 16 * (ki & 3) + 4 * cg;
            qa = static_cast<int>(*reinterpret_cast<const uint32_t*>(tile + ra * tile_w) ^ 0x80808080u);
            qb = static_cast<int>(*reinterpret_cast<const uint32_t*>(tile + rb * tile_w) ^ 0x80808080u);
          }
#pragma unroll
          for (int t = 0; t < kTokP; ++t) {
            if (t < nt) {
              const int a4 = __ldg(reinterpret_cast<const int*>(arow[t] + int64_t(ki) * 16));
              accA[t] = __dp4a(qa, a4, accA[t]);
              accB[t] = __dp4a(qb, a4, accB[t]);
            }
          }
        }
#pragma unroll
        for (int t = 0; t < kTokP; ++t) {
          if (t < nt) {
            accA[t] += __shfl_xor_sync(0xffffffffu, accA[t], 1);
            accA[t] += __shfl_xor_sync(0xffffffffu, accA[t], 2);
            accB[t] += __shfl_xor_sync(0xffffffffu, accB[t], 1);
            accB[t] += __shfl_xor_sync(0xffffffffu, accB[t], 2);
            if (cg == 0) {
              const int64_t bi = int64_t(srcrow[t]) * nb_k + b;
              const double sc = static_cast<double>(ascale[bi]);
              const double corr = centre_eff * static_cast<double>(asum[bi]);
              sumA[t] += (static_cast<double>(accA[t]) - corr) * sc;
              sumB[t] += (static_cast<double>(accB[t]) - corr) * sc;
            }
          }
        }
      }

      if (cg == 0) {
#pragma unroll
        for (int t = 0; t < kTokP; ++t) {
          if (t < nt) {
            Ys[t][wr * 16 + ra] = static_cast<float>(sumA[t] * scale_a);
            Ys[t][wr * 16 + rb] = static_cast<float>(sumB[t] * scale_b);
          }
        }
      }
    }
    __syncthreads();

    if (apply_rot_out && rot_out > 1) {
      const int half_n = nrows >> 1;
      for (int hh = 1; hh < rot_out; hh <<= 1) {
        for (int bidx = tid; bidx < nt * half_n; bidx += blockDim.x) {
          const int tt = bidx / half_n;
          const int i = bidx % half_n;
          const int jj = (i / hh) * 2 * hh + (i % hh);
          const float a = Ys[tt][jj], c = Ys[tt][jj + hh];
          Ys[tt][jj] = a + c;
          Ys[tt][jj + hh] = a - c;
        }
        __syncthreads();
      }
    }

    if (tid < nrows) {
      const int grow = r0 + tid;
      float sg = 1.0f;
      if (apply_rot_out && rot_out > 1) {
        sg = (sign_bit(osign, grow) ? -1.0f : 1.0f) * had_scale_dev(rot_out);
      }
#pragma unroll
      for (int t = 0; t < kTokP; ++t) {
        if (t < nt) {
          const int slot = base + c0 + t;
          const float v = Ys[t][tid] * sg;
          if (slot >= slot_lo && slot < slot_hi) {
            if (GU) {
              out_buf[int64_t(slot - slot_lo) * out_stride + grow] = v;
            } else {
              out_buf[int64_t(slot - slot_lo) * out_stride + (grow - row0)] = v;
            }
          }
        }
      }
    }
    __syncthreads();
  }
}

// In-place inverse output rotation for MoE when rot_out > 128.
// Grid: (num_slots, pass_rows / rot_out)
__global__ void __launch_bounds__(1024) moe_inv_rot_inplace_kernel(
    float* __restrict__ buf, int64_t stride, int N, int row0, int rot_out, const int* __restrict__ total,
    const int* __restrict__ slot_expert, const uint32_t* __restrict__ out_signs_base, int slot_lo) {
  extern __shared__ float sv[];
  const int s_local = blockIdx.x;
  const int s = slot_lo + s_local;
  if (s >= total[0]) return;
  const int e = slot_expert[s];
  const int local_r0 = int(blockIdx.y) * rot_out;
  const int grow0 = row0 + local_r0;
  const int osign_words = (N + 31) >> 5;
  const uint32_t* __restrict__ osign = out_signs_base + int64_t(e) * osign_words;
  float* row = buf + int64_t(s_local) * stride + local_r0;

  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) sv[i] = row[i];
  __syncthreads();
  fwht_shared(sv, rot_out, rot_out);
  const float rscale = had_scale_dev(rot_out);
  for (int i = threadIdx.x; i < rot_out; i += blockDim.x) {
    float v = sv[i] * rscale;
    if (sign_bit(osign, grow0 + i)) v = -v;
    row[i] = v;
  }
}

// ---------------------------------------------------------------- 7. MoE clamped SwiGLU + down rot_in + block-b_i A8
// Grid: (hi - lo, I / chunk), where chunk = max(dn_rot_in, b_i).
__global__ void __launch_bounds__(1024) act_rot_q_v2_kernel(
    const float* __restrict__ h, int64_t hstride, int I, const int* __restrict__ total,
    const int* __restrict__ slot_expert, const uint32_t* __restrict__ dn_sign_in, bool dn_sign_per_expert,
    int dn_rot_in, int b_i, int chunk, float limit, int8_t* __restrict__ aq, float* __restrict__ as,
    int* __restrict__ asum, int slot_lo) {
  extern __shared__ float av[];
  __shared__ float redf[32];
  __shared__ float redn[32];
  __shared__ int redi[32];

  const int s_local = blockIdx.x;
  const int s = slot_lo + s_local;
  if (s >= total[0]) return;

  const int c = blockIdx.y;
  const int col0 = c * chunk;
  const int nb_i = I / b_i;
  const int blk0 = col0 / b_i;
  const float* hrow = h + int64_t(s_local) * hstride;
  const int isign_words = (I + 31) >> 5;
  const uint32_t* sin_ptr = nullptr;
  if (dn_rot_in > 1) {
    sin_ptr = dn_sign_per_expert ? (dn_sign_in + int64_t(slot_expert[s]) * isign_words) : dn_sign_in;
  }

  for (int i = threadIdx.x; i < chunk; i += blockDim.x) {
    float g = hrow[col0 + i];
    float u = hrow[I + col0 + i];
    if (limit > 0.0f) {
      if (g > limit) g = limit;
      if (u < -limit) u = -limit;
      if (u > limit) u = limit;
    }
    float v = (g / (1.0f + expf(-g))) * u;
    if (dn_rot_in > 1 && sign_bit(sin_ptr, col0 + i)) v = -v;
    av[i] = v;
  }
  __syncthreads();
  if (dn_rot_in > 1) {
    fwht_shared(av, chunk, dn_rot_in);
    const float rscale = had_scale_dev(dn_rot_in);
    for (int i = threadIdx.x; i < chunk; i += blockDim.x) av[i] *= rscale;
    __syncthreads();
  }
  quantize_chunk_a8(av, chunk, b_i, aq + int64_t(s) * I + col0, as + int64_t(s) * nb_i + blk0,
                    asum + int64_t(s) * nb_i + blk0, redf, redn, redi);
}

// ---------------------------------------------------------------- 8. MoE combine (deterministic top-k order -> bf16)
__global__ void __launch_bounds__(256) combine_v2_f32_kernel(const float* __restrict__ y,
                                                             const int* __restrict__ slot_of,
                                                             const float* __restrict__ topk_w, int T, int D, int row0,
                                                             int rows, int64_t ystride, __nv_bfloat16* __restrict__ out) {
  const int m = blockIdx.x;
  const int r = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float acc = 0.0f;
  const int base = m * T;
  for (int k = 0; k < T; ++k) {
    const int s = slot_of[base + k];
    if (s >= 0) {
      acc = fmaf(topk_w[base + k], y[int64_t(s) * ystride + r], acc);
    }
  }
  out[int64_t(m) * D + row0 + r] = __float2bfloat16(acc);
}

// Slot-chunked MoE combine for dn_rot_out > 128 when MT * prow * 4 > r2_bytes (P0-5, ABI-preserving).
// Uses exact FP32 accumulation in acc_buf when non-null; falls back to bf16 out accumulation if extreme M.
__global__ void __launch_bounds__(256) combine_v2_chunk_kernel(
    const float* __restrict__ y, const int* __restrict__ slot_of, const float* __restrict__ topk_w, int T, int D,
    int row0, int rows, int64_t ystride, int slot_lo, int slot_hi, bool first_chunk, bool last_chunk,
    float* __restrict__ acc_buf, int64_t acc_stride, __nv_bfloat16* __restrict__ out) {
  const int m = blockIdx.x;
  const int r = blockIdx.y * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float acc = 0.0f;
  if (!first_chunk) {
    acc = (acc_buf != nullptr) ? acc_buf[int64_t(m) * acc_stride + r]
                               : __bfloat162float(out[int64_t(m) * D + row0 + r]);
  }
  const int base = m * T;
  for (int k = 0; k < T; ++k) {
    const int s = slot_of[base + k];
    if (s >= slot_lo && s < slot_hi) {
      acc = fmaf(topk_w[base + k], y[int64_t(s - slot_lo) * ystride + r], acc);
    }
  }
  if (last_chunk) {
    out[int64_t(m) * D + row0 + r] = __float2bfloat16(acc);
  } else if (acc_buf != nullptr) {
    acc_buf[int64_t(m) * acc_stride + r] = acc;
  } else {
    out[int64_t(m) * D + row0 + r] = __float2bfloat16(acc);
  }
}

// ---------------------------------------------------------------- host utilities
bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

void check_same_device(const at::Tensor& ref, const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.device() == ref.device(), "_fitq2_C: ", name, " must be on the same CUDA device as x (got ",
              t.device(), " vs ", ref.device(), ")");
}

bool is_u32_or_i32(at::ScalarType dt) { return dt == at::kInt || dt == at::kUInt32; }

int chunk_threads(int chunk) {
  if (chunk <= 32) return 32;
  if (chunk <= 256) return ((chunk + 31) / 32) * 32;
  if (chunk <= 1024) return 256;
  return 512;
}

int device_max_optin_smem(int dev) {
  static int cache[64] = {0};
  if (dev < 0 || dev >= 64) dev = 0;
  if (cache[dev] == 0) {
    int n = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    cache[dev] = n > 0 ? n : (48 * 1024);
  }
  return cache[dev];
}

template <auto KernelFn>
void ensure_smem_once(size_t smem) {
  if (smem <= 48 * 1024) return;
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  const int idx = (dev >= 0 && dev < 64) ? dev : 0;
  static int cached[64] = {0};
  if (cached[idx] >= static_cast<int>(smem)) return;
  const int limit = device_max_optin_smem(idx);
  TORCH_CHECK(static_cast<int64_t>(smem) <= limit, "_fitq2_C: requested dynamic shared memory (", smem,
              " B) exceeds device opt-in limit (", limit, " B); reduce rot_in/rot_out or set a8_block_size=128");
  C10_CUDA_CHECK(cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  cached[idx] = static_cast<int>(smem);
}

bool force_general_v2() {
  static const bool env_force = [] {
    const char* s1 = std::getenv("FITQ2_FORCE_GENERAL");
    if (s1 != nullptr && std::atoi(s1) != 0) return true;
    const char* s2 = std::getenv("FITQ2_KERNEL");
    if (s2 != nullptr && (std::string(s2) == "ref" || std::string(s2) == "general")) return true;
    return false;
  }();
  return env_force || fitq2::knobs_v2()[fitq2::kKnobForceGeneral] != 0;
}

int device_sms_v2(int dev) {
  static int cache[64] = {0};
  if (dev < 0 || dev >= 64) dev = 0;
  if (cache[dev] == 0) {
    int n = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    cache[dev] = n > 0 ? n : 108;
  }
  return cache[dev];
}

void run_general_v2(const fitq2::CallV2& c, cudaStream_t st) {
  const fitq2::LayoutV2 L = fitq2::make_layout_v2(c.M, c.D, c.I, c.T, c.Kl, c.a8_block_size);
  const int64_t M = c.M, D = c.D, I = c.I, T = c.T, E = c.E, Kl = c.Kl;
  const int MT = static_cast<int>(M * T);
  const int b_d = fitq2::effective_a8_block(c.D, c.a8_block_size);
  const int b_i = fitq2::effective_a8_block(c.I, c.a8_block_size);

  int32_t* w32 = c.ws;
  int* counts = w32 + L.gtab;
  int* fill = counts + Kl;
  int* total = counts + 2 * Kl;
  int* offsets = counts + 2 * Kl + 32;
  int* active = counts + 3 * Kl + 64;
  int* slot_token = w32 + L.sorted;
  int* slot_expert = w32 + L.gslot_expert;
  int* slot_of = w32 + L.slot_of;

  int8_t* xq = reinterpret_cast<int8_t*>(w32 + L.r2);
  float* hbuf = reinterpret_cast<float*>(w32 + L.r2 + fitq2::al4((M * D + 3) / 4));
  float* ybuf = reinterpret_cast<float*>(w32 + L.r2);
  int8_t* aq = reinterpret_cast<int8_t*>(w32 + L.r1);
  float* xs = reinterpret_cast<float*>(w32 + L.xs);
  int* xsum = w32 + L.xsum;
  float* as = reinterpret_cast<float*>(w32 + L.as);
  int* asum = w32 + L.asum;

  // 1. Route planning
  C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<size_t>(2 * Kl + 32) * 4, st));
  const int rb = (MT + 255) / 256;
  count_v2_kernel<<<rb, 256, 0, st>>>(c.ids, MT, static_cast<int>(E), static_cast<int>(Kl), c.emap, counts);
  scan_v2_kernel<<<1, 32, 0, st>>>(counts, static_cast<int>(Kl), offsets, total, active);
  scatter_v2_kernel<<<rb, 256, 0, st>>>(c.ids, MT, static_cast<int>(T), static_cast<int>(E), static_cast<int>(Kl),
                                        c.emap, offsets, fill, slot_token, slot_expert, slot_of);

  // 2. Gate-up input rotation + block-b_d A8 quantization
  const int gu_chunk = std::max(c.gu_rot_in, b_d);
  const size_t gu_qsmem = static_cast<size_t>(gu_chunk) * sizeof(float);
  ensure_smem_once<quant_rot_in_a8_kernel<__nv_bfloat16>>(gu_qsmem);
  quant_rot_in_a8_kernel<__nv_bfloat16>
      <<<dim3(static_cast<unsigned>(M), static_cast<unsigned>(D / gu_chunk)), chunk_threads(gu_chunk), gu_qsmem, st>>>(
          c.x, static_cast<int>(D), c.gu_sign_in, c.gu_rot_in, b_d, gu_chunk, xq, xs, xsum);

  // 3. Gate-up GEMM + SwiGLU + down input rotation + block-b_i A8 (chunked over slots)
  TORCH_CHECK(std::min<int64_t>(Kl, MT) <= 65535, "_fitq2_C: general path requires min(Kl, M*T) <= 65535");
  const unsigned ny = static_cast<unsigned>(std::min<int64_t>(Kl, MT));
  const int hslots = static_cast<int>(fitq2::general_h_slots_v2(M, MT, D, I));
  const bool gu_rot_inline = (c.gu_rot_out <= kRows);
  const int dn_chunk = std::max(c.dn_rot_in, b_i);
  const size_t dn_qsmem = static_cast<size_t>(dn_chunk) * sizeof(float);
  ensure_smem_once<act_rot_q_v2_kernel>(dn_qsmem);
  if (!gu_rot_inline) ensure_smem_once<moe_inv_rot_inplace_kernel>(static_cast<size_t>(c.gu_rot_out) * sizeof(float));

  for (int lo = 0; lo < MT; lo += hslots) {
    const int hi = std::min(MT, lo + hslots);
    const int nslot = hi - lo;
    moe_gemm_a8_kernel<true><<<dim3(static_cast<unsigned>((2 * I + kRows - 1) / kRows), ny), 256, 0, st>>>(
        active, total, counts, offsets, slot_token, c.gu_streams, c.gu_srow, c.gu_out_signs, c.expert_meta,
        static_cast<int>(2 * I), static_cast<int>(D), c.gu_rot_out, b_d, xq, xs, xsum, hbuf, 2 * I, lo, hi, 0,
        static_cast<int>(2 * I), gu_rot_inline);
    if (!gu_rot_inline) {
      const size_t rsmem = static_cast<size_t>(c.gu_rot_out) * sizeof(float);
      moe_inv_rot_inplace_kernel<<<dim3(static_cast<unsigned>(nslot), static_cast<unsigned>((2 * I) / c.gu_rot_out)),
                                   chunk_threads(c.gu_rot_out), rsmem, st>>>(
          hbuf, 2 * I, static_cast<int>(2 * I), 0, c.gu_rot_out, total, slot_expert, c.gu_out_signs, lo);
    }
    act_rot_q_v2_kernel<<<dim3(static_cast<unsigned>(nslot), static_cast<unsigned>(I / dn_chunk)),
                          chunk_threads(dn_chunk), dn_qsmem, st>>>(
        hbuf, 2 * I, static_cast<int>(I), total, slot_expert, c.dn_sign_in, c.dn_sign_per_expert, c.dn_rot_in, b_i,
        dn_chunk, c.limit, aq, as, asum, lo);
  }

  // 4. Down GEMM + combine in output-row passes (exact FP32 intermediate ybuf; slot-chunked when dn_rot_out > 128)
  const bool dn_rot_inline = (c.dn_rot_out <= kRows);
  if (!dn_rot_inline) ensure_smem_once<moe_inv_rot_inplace_kernel>(static_cast<size_t>(c.dn_rot_out) * sizeof(float));
  const int64_t prow = fitq2::down_rows_per_pass_f32(MT, D, dn_rot_inline ? kRows : c.dn_rot_out);
  const int64_t r2_bytes = (L.words - L.r2) * 4;

  if (int64_t(MT) * prow * 4 <= r2_bytes) {
    for (int64_t row0 = 0; row0 < D; row0 += prow) {
      const int rows = static_cast<int>(std::min(prow, D - row0));
      moe_gemm_a8_kernel<false><<<dim3(static_cast<unsigned>((rows + kRows - 1) / kRows), ny), 256, 0, st>>>(
          active, total, counts, offsets, slot_token, c.dn_streams, c.dn_srow, c.dn_out_signs, c.expert_meta,
          static_cast<int>(D), static_cast<int>(I), c.dn_rot_out, b_i, aq, as, asum, ybuf, prow, 0, MT,
          static_cast<int>(row0), rows, dn_rot_inline);
      if (!dn_rot_inline) {
        const size_t rsmem = static_cast<size_t>(c.dn_rot_out) * sizeof(float);
        moe_inv_rot_inplace_kernel<<<dim3(static_cast<unsigned>(MT), static_cast<unsigned>(rows / c.dn_rot_out)),
                                     chunk_threads(c.dn_rot_out), rsmem, st>>>(
            ybuf, prow, static_cast<int>(D), static_cast<int>(row0), c.dn_rot_out, total, slot_expert, c.dn_out_signs,
            0);
      }
      combine_v2_f32_kernel<<<dim3(static_cast<unsigned>(M), static_cast<unsigned>((rows + 255) / 256)), 256, 0, st>>>(
          ybuf, slot_of, c.topk_w, static_cast<int>(T), static_cast<int>(D), static_cast<int>(row0), rows, prow, c.out);
    }
  } else {
    // ABI-preserving slot-chunked Stage 4 (P0-5): avoids r2 under-allocation for large dn_rot_out > 128.
    const int64_t acc_words = fitq2::al4(M * prow);
    const int64_t acc_bytes = acc_words * 4;
    const bool use_fp32_acc = (T > 1) && (acc_bytes + prow * 4 <= r2_bytes) && (acc_bytes <= r2_bytes / 2);
    float* acc_buf = use_fp32_acc ? ybuf : nullptr;
    float* ychunk = use_fp32_acc ? (ybuf + acc_words) : ybuf;
    const int64_t y_avail = use_fp32_acc ? (r2_bytes - acc_bytes) : r2_bytes;
    TORCH_CHECK(prow * 4 <= y_avail, "_fitq2_C: single-slot down pass exceeds workspace r2");
    const int yslots = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(MT, y_avail / (prow * 4))));

    for (int64_t row0 = 0; row0 < D; row0 += prow) {
      const int rows = static_cast<int>(std::min(prow, D - row0));
      for (int slo = 0; slo < MT; slo += yslots) {
        const int shi = std::min(MT, slo + yslots);
        const int nslot = shi - slo;
        moe_gemm_a8_kernel<false><<<dim3(static_cast<unsigned>((rows + kRows - 1) / kRows), ny), 256, 0, st>>>(
            active, total, counts, offsets, slot_token, c.dn_streams, c.dn_srow, c.dn_out_signs, c.expert_meta,
            static_cast<int>(D), static_cast<int>(I), c.dn_rot_out, b_i, aq, as, asum, ychunk, prow, slo, shi,
            static_cast<int>(row0), rows, dn_rot_inline);
        if (!dn_rot_inline) {
          const size_t rsmem = static_cast<size_t>(c.dn_rot_out) * sizeof(float);
          moe_inv_rot_inplace_kernel<<<dim3(static_cast<unsigned>(nslot), static_cast<unsigned>(rows / c.dn_rot_out)),
                                       chunk_threads(c.dn_rot_out), rsmem, st>>>(
              ychunk, prow, static_cast<int>(D), static_cast<int>(row0), c.dn_rot_out, total, slot_expert,
              c.dn_out_signs, slo);
        }
        combine_v2_chunk_kernel<<<dim3(static_cast<unsigned>(M), static_cast<unsigned>((rows + 255) / 256)), 256, 0,
                                  st>>>(ychunk, slot_of, c.topk_w, static_cast<int>(T), static_cast<int>(D),
                                        static_cast<int>(row0), rows, prow, slo, shi, slo == 0, shi >= MT, acc_buf,
                                        prow, c.out);
      }
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

namespace fitq2 {

int* knobs_v2() {
  static int k[kKnobCount] = {0};
  static const bool init = [] {
    const char* dc = std::getenv("FITQ2_DECODE_CTAS");
    k[kKnobDecodeCtas] = (dc != nullptr) ? std::atoi(dc) : 3;
    k[kKnobSplitMaxGu] = 4;
    k[kKnobSplitMaxDn] = 2;
    const char* st = std::getenv("FITQ2_STAGES");
    k[kKnobStages] = (st != nullptr) ? std::atoi(st) : 0;  // 0 = all 5 stages
    k[kKnobDup] = 0;
    const char* hf = std::getenv("FITQ2_HEAVY_FIRST");
    k[kKnobHeavyFirst] = (hf != nullptr) ? std::atoi(hf) : 0;  // opt-in: same outputs, only the schedule changes
    return true;
  }();
  (void)init;
  return k;
}

#ifdef FITQ2_GENERAL_ONLY
bool fast2_supported(const CallV2&) { return false; }
void run_fast2(const CallV2&, cudaStream_t) {}
int64_t fast2_kernel_info(bool, bool, int, int, int) { return 0; }
bool linear_fast2_supported(const LinearCallV2&) { return false; }
int linear_fast2_split_k(const LinearCallV2&) { return 1; }
void run_linear_fast2_prep(const LinearCallV2&, cudaStream_t) {}
void run_linear_fast2_gemm(const LinearCallV2&, cudaStream_t) {}
#endif

}  // namespace fitq2

// ---------------------------------------------------------------- exported Torch ops
at::Tensor fitq2_debug_decode(const at::Tensor& words, int64_t code_id) {
  TORCH_CHECK(code_id >= 0 && code_id < fitq2::kNumPackedCodes,
              "_fitq2_C: fitq2_debug_decode requires packed code_id in 0..14, got ", code_id);
  const int W = fitq2::code_words(static_cast<int>(code_id));
  TORCH_CHECK(words.is_cuda() && is_u32_or_i32(words.scalar_type()) && words.is_contiguous() && words.dim() == 2 &&
                  words.size(1) == W,
              "_fitq2_C: words must be contiguous CUDA int32/uint32 [T, ", W, "]");
  at::Tensor q = at::empty({words.size(0), 256}, words.options().dtype(at::kByte));
  if (words.size(0) == 0) return q;
  const c10::cuda::OptionalCUDAGuard guard(words.device());
  decode_tiles_v2_kernel<<<static_cast<unsigned>(words.size(0)), 64, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint32_t*>(words.data_ptr()), static_cast<int>(code_id), W, q.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q;
}

void fitq2_linear_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                     const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                     int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out) {
  TORCH_CHECK(code_id >= 0 && code_id < fitq2::kNumCodes, "_fitq2_C: bad code_id ", code_id);
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() >= 2 &&
                  (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat),
              "_fitq2_C: x must be contiguous CUDA bf16/fp32 [..., K]");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == x.dim() &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat),
              "_fitq2_C: out must be contiguous CUDA bf16/fp32 [..., N]");
  check_same_device(x, out, "out");
  for (int64_t d = 0; d < x.dim() - 1; ++d) {
    TORCH_CHECK(out.size(d) == x.size(d), "_fitq2_C: x and out batch dims must match");
  }
  const int64_t K = x.size(x.dim() - 1);
  const int64_t N = out.size(out.dim() - 1);
  TORCH_CHECK(N >= 16 && K >= 16 && N % 16 == 0 && K % 16 == 0 && N <= INT_MAX && K <= INT_MAX,
              "_fitq2_C: N and K must be positive multiples of 16 (<= INT_MAX), got N=", N, " K=", K);
  const int64_t M = x.numel() / K;
  TORCH_CHECK(M <= INT_MAX, "_fitq2_C: M exceeds INT_MAX");
  TORCH_CHECK(s_row.is_cuda() && s_row.is_contiguous() && s_row.scalar_type() == at::kFloat && s_row.numel() == N,
              "_fitq2_C: s_row must be contiguous CUDA fp32 [N]");
  check_same_device(x, s_row, "s_row");
  TORCH_CHECK(is_pow2(rot_in) && K % rot_in == 0, "_fitq2_C: rot_in=", rot_in, " must be power of 2 dividing K=", K);
  TORCH_CHECK(is_pow2(rot_out) && N % rot_out == 0, "_fitq2_C: rot_out=", rot_out,
              " must be power of 2 dividing N=", N);
  TORCH_CHECK(a8_block_size <= 0 || (is_pow2(a8_block_size) && a8_block_size >= 16),
              "_fitq2_C: a8_block_size must be <=0 or power of 2 >= 16, got ", a8_block_size);

  const bool is_plain8 = (code_id == fitq2::kPlain8CodeId);
  if (!is_plain8) {
    const int W = fitq2::code_words(static_cast<int>(code_id));
    TORCH_CHECK(streams.is_cuda() && streams.is_contiguous() && is_u32_or_i32(streams.scalar_type()),
                "_fitq2_C: packed streams must be contiguous CUDA int32/uint32");
    check_same_device(x, streams, "streams");
    if (streams.dim() == 3) {
      TORCH_CHECK(streams.size(0) == K / 16 && streams.size(1) == N / 16 && streams.size(2) == W,
                  "_fitq2_C: packed streams shape mismatch (expected [", K / 16, ", ", N / 16, ", ", W, "])");
    } else {
      TORCH_CHECK(streams.numel() == (K / 16) * (N / 16) * W, "_fitq2_C: packed streams numel mismatch");
    }
  } else {
    TORCH_CHECK(streams.is_cuda() && streams.is_contiguous() && streams.scalar_type() == at::kByte,
                "_fitq2_C: plain8 streams must be contiguous CUDA uint8 [N, K]");
    check_same_device(x, streams, "streams");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(streams.data_ptr()) & 3u) == 0u,
                "_fitq2_C: plain8 streams data pointer must be 4-byte aligned");
    if (streams.dim() == 2) {
      TORCH_CHECK(streams.size(0) == N && streams.size(1) == K, "_fitq2_C: plain8 shape mismatch");
    } else {
      TORCH_CHECK(streams.numel() == N * K, "_fitq2_C: plain8 numel mismatch");
    }
  }

  const uint32_t* sign_in_ptr = nullptr;
  if (rot_in > 1) {
    TORCH_CHECK(sign_in.is_cuda() && sign_in.is_contiguous() && is_u32_or_i32(sign_in.scalar_type()) &&
                    static_cast<int64_t>(sign_in.nbytes()) * 8 >= K,
                "_fitq2_C: sign_in must hold at least K sign bits");
    check_same_device(x, sign_in, "sign_in");
    sign_in_ptr = reinterpret_cast<const uint32_t*>(sign_in.data_ptr());
  }
  const uint32_t* out_signs_ptr = nullptr;
  if (rot_out > 1) {
    TORCH_CHECK(out_signs.is_cuda() && out_signs.is_contiguous() && is_u32_or_i32(out_signs.scalar_type()) &&
                    static_cast<int64_t>(out_signs.nbytes()) * 8 >= N,
                "_fitq2_C: out_signs must hold at least N sign bits");
    check_same_device(x, out_signs, "out_signs");
    out_signs_ptr = reinterpret_cast<const uint32_t*>(out_signs.data_ptr());
  }

  if (M == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();

  const int b_a8 = fitq2::effective_a8_block(static_cast<int>(K), static_cast<int>(a8_block_size));
  const int64_t nb_k = K / b_a8;
  const auto opts_i8 = x.options().dtype(at::kChar);
  const auto opts_f32 = x.options().dtype(at::kFloat);
  const auto opts_i32 = x.options().dtype(at::kInt);

  at::Tensor xq = at::empty({M, K}, opts_i8);
  at::Tensor xs = at::empty({M, nb_k}, opts_f32);
  at::Tensor xsum = at::empty({M, nb_k}, opts_i32);

  // Fast SM80 Tensor-Core path (all 15 packed fq0p5..fq6 codes + plain8; bypassable via kKnobForceGeneral).
  fitq2::LinearCallV2 lc{};
  lc.x = x.data_ptr();
  lc.streams = streams.data_ptr();
  lc.s_row = s_row.data_ptr<float>();
  lc.sign_in = sign_in_ptr;
  lc.out_signs = out_signs_ptr;
  lc.xq = xq.data_ptr<int8_t>();
  lc.xs = xs.data_ptr<float>();
  lc.xsum = xsum.data_ptr<int>();
  lc.partials = nullptr;
  lc.out = out.data_ptr();
  lc.code_id = static_cast<int>(code_id);
  lc.M = static_cast<int>(M);
  lc.N = static_cast<int>(N);
  lc.K = static_cast<int>(K);
  lc.rot_in = static_cast<int>(rot_in);
  lc.rot_out = static_cast<int>(rot_out);
  lc.b_a8 = b_a8;
  lc.split_k = 1;
  lc.sms = device_sms_v2(x.get_device());
  lc.unit = static_cast<float>(unit);
  lc.centre = static_cast<float>(centre);
  lc.x_bf16 = (x.scalar_type() == at::kBFloat16);
  lc.out_bf16 = (out.scalar_type() == at::kBFloat16);

  const bool use_fast = (!force_general_v2()) && fitq2::linear_fast2_supported(lc);
  if (use_fast) {
    if (rot_in <= 128) {
      fitq2::run_linear_fast2_prep(lc, st);
    } else {
      const int chunk = std::max(static_cast<int>(rot_in), b_a8);
      const size_t qsmem = static_cast<size_t>(chunk) * sizeof(float);
      const dim3 qgrid(static_cast<unsigned>(M), static_cast<unsigned>(K / chunk));
      const int qthr = chunk_threads(chunk);
      if (lc.x_bf16) {
        ensure_smem_once<quant_rot_in_a8_kernel<__nv_bfloat16>>(qsmem);
        quant_rot_in_a8_kernel<__nv_bfloat16><<<qgrid, qthr, qsmem, st>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<int>(K), sign_in_ptr,
            static_cast<int>(rot_in), b_a8, chunk, xq.data_ptr<int8_t>(), xs.data_ptr<float>(), xsum.data_ptr<int>());
      } else {
        ensure_smem_once<quant_rot_in_a8_kernel<float>>(qsmem);
        quant_rot_in_a8_kernel<float><<<qgrid, qthr, qsmem, st>>>(
            x.data_ptr<float>(), static_cast<int>(K), sign_in_ptr, static_cast<int>(rot_in), b_a8, chunk,
            xq.data_ptr<int8_t>(), xs.data_ptr<float>(), xsum.data_ptr<int>());
      }
    }
    const int split_k = fitq2::linear_fast2_split_k(lc);
    at::Tensor partials;
    if (split_k > 1) {
      partials = at::empty({split_k, M, N}, opts_f32);
      lc.partials = partials.data_ptr<float>();
    }
    lc.split_k = split_k;
    fitq2::run_linear_fast2_gemm(lc, st);
    fitq2::knobs_v2()[fitq2::kKnobLastPath] = 1;
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  fitq2::knobs_v2()[fitq2::kKnobLastPath] = 2;

  // 1. Input sign + FWHT + block-b_a8 A8 quantization (scalar general fallback)
  const int chunk = std::max(static_cast<int>(rot_in), b_a8);
  const size_t qsmem = static_cast<size_t>(chunk) * sizeof(float);
  const dim3 qgrid(static_cast<unsigned>(M), static_cast<unsigned>(K / chunk));
  const int qthr = chunk_threads(chunk);
  if (x.scalar_type() == at::kBFloat16) {
    ensure_smem_once<quant_rot_in_a8_kernel<__nv_bfloat16>>(qsmem);
    quant_rot_in_a8_kernel<__nv_bfloat16><<<qgrid, qthr, qsmem, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), static_cast<int>(K), sign_in_ptr,
        static_cast<int>(rot_in), b_a8, chunk, xq.data_ptr<int8_t>(), xs.data_ptr<float>(), xsum.data_ptr<int>());
  } else {
    ensure_smem_once<quant_rot_in_a8_kernel<float>>(qsmem);
    quant_rot_in_a8_kernel<float><<<qgrid, qthr, qsmem, st>>>(
        x.data_ptr<float>(), static_cast<int>(K), sign_in_ptr, static_cast<int>(rot_in), b_a8, chunk,
        xq.data_ptr<int8_t>(), xs.data_ptr<float>(), xsum.data_ptr<int>());
  }

  // 2. Factored-centre GEMM + inverse output rotation
  const unsigned gx = static_cast<unsigned>((N + kRows - 1) / kRows);
  const bool rot_out_inline = (rot_out <= kRows);
  if (rot_out_inline) {
    if (out.scalar_type() == at::kBFloat16) {
      linear_gemm_a8_kernel<__nv_bfloat16><<<gx, 256, 0, st>>>(
          streams.data_ptr(), s_row.data_ptr<float>(), out_signs_ptr, static_cast<int>(code_id), static_cast<int>(M),
          static_cast<int>(N), static_cast<int>(K), static_cast<int>(rot_out), b_a8, static_cast<float>(unit),
          static_cast<float>(centre), xq.data_ptr<int8_t>(), xs.data_ptr<float>(), xsum.data_ptr<int>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), true);
    } else {
      linear_gemm_a8_kernel<float><<<gx, 256, 0, st>>>(
          streams.data_ptr(), s_row.data_ptr<float>(), out_signs_ptr, static_cast<int>(code_id), static_cast<int>(M),
          static_cast<int>(N), static_cast<int>(K), static_cast<int>(rot_out), b_a8, static_cast<float>(unit),
          static_cast<float>(centre), xq.data_ptr<int8_t>(), xs.data_ptr<float>(), xsum.data_ptr<int>(),
          out.data_ptr<float>(), true);
    }
  } else {
    at::Tensor y_rot = at::empty({M, N}, opts_f32);
    linear_gemm_a8_kernel<float><<<gx, 256, 0, st>>>(
        streams.data_ptr(), s_row.data_ptr<float>(), out_signs_ptr, static_cast<int>(code_id), static_cast<int>(M),
        static_cast<int>(N), static_cast<int>(K), static_cast<int>(rot_out), b_a8, static_cast<float>(unit),
        static_cast<float>(centre), xq.data_ptr<int8_t>(), xs.data_ptr<float>(), xsum.data_ptr<int>(),
        y_rot.data_ptr<float>(), false);
    const size_t rsmem = static_cast<size_t>(rot_out) * sizeof(float);
    const dim3 rgrid(static_cast<unsigned>(M), static_cast<unsigned>(N / rot_out));
    const int rthr = chunk_threads(static_cast<int>(rot_out));
    if (out.scalar_type() == at::kBFloat16) {
      ensure_smem_once<inv_rot_out_kernel<__nv_bfloat16>>(rsmem);
      inv_rot_out_kernel<__nv_bfloat16><<<rgrid, rthr, rsmem, st>>>(
          y_rot.data_ptr<float>(), static_cast<int>(N), out_signs_ptr, static_cast<int>(rot_out),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    } else {
      ensure_smem_once<inv_rot_out_kernel<float>>(rsmem);
      inv_rot_out_kernel<float><<<rgrid, rthr, rsmem, st>>>(
          y_rot.data_ptr<float>(), static_cast<int>(N), out_signs_ptr, static_cast<int>(rot_out),
          out.data_ptr<float>());
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t fitq2_moe_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter, int64_t topk,
                                 int64_t local_experts, int64_t a8_block_size) {
  return fitq2::make_layout_v2(max_rows, hidden, inter, topk, local_experts, a8_block_size).words + 4;
}

int64_t fitq2_moe_debug_knob(int64_t idx, int64_t value) {
  TORCH_CHECK(idx >= 0 && idx < fitq2::kKnobCount, "_fitq2_C: bad knob index ", idx);
  if (idx == fitq2::kKnobKernelInfo) {
    const int max_w = static_cast<int>((value >> 5) & 0x3F);  // optional bits 5..10 (0 -> default 48)
    return fitq2::fast2_kernel_info((value & 1) != 0, (value & 2) != 0, (value & 4) ? 3 : 2,
                                    static_cast<int>((value >> 3) & 3), max_w);
  }
  const int old = fitq2::knobs_v2()[idx];
  if (idx != fitq2::kKnobLastPath && value >= 0) {
    fitq2::knobs_v2()[idx] = static_cast<int>(value);
  }
  return old;
}

void fitq2_moe_fused(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
                     const at::Tensor& gu_streams, const at::Tensor& dn_streams, const at::Tensor& gu_srow,
                     const at::Tensor& dn_srow, const at::Tensor& gu_out_signs, const at::Tensor& dn_out_signs,
                     const at::Tensor& gu_sign_in, const at::Tensor& dn_sign_in, const at::Tensor& expert_meta,
                     const at::Tensor& expert_map, int64_t gu_rot_in, int64_t gu_rot_out, int64_t dn_rot_in,
                     int64_t dn_rot_out, int64_t a8_block_size, int64_t inter, double swiglu_limit, at::Tensor& out,
                     at::Tensor& ws, int64_t max_w) {
  TORCH_CHECK(max_w >= 0 && max_w <= 48, "_fitq2_C: max_w must be in [0, 48], got ", max_w);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2,
              "_fitq2_C: x must be contiguous CUDA bf16 [M, D]");
  const int64_t M = x.size(0), D = x.size(1), I = inter;
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.dim() == 2 &&
                  out.size(0) == M && out.size(1) == D,
              "_fitq2_C: out must be contiguous CUDA bf16 [M, D]");
  check_same_device(x, out, "out");
  TORCH_CHECK(std::isfinite(swiglu_limit), "_fitq2_C: swiglu_limit must be finite");
  if (M == 0) return;

  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == at::kInt && topk_ids.is_contiguous() &&
                  topk_ids.dim() == 2 && topk_ids.size(0) == M,
              "_fitq2_C: topk_ids must be contiguous CUDA int32 [M, T]");
  check_same_device(x, topk_ids, "topk_ids");
  const int64_t T = topk_ids.size(1);
  TORCH_CHECK(topk_w.is_cuda() && topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous() &&
                  topk_w.dim() == 2 && topk_w.size(0) == M && topk_w.size(1) == T,
              "_fitq2_C: topk_w must be contiguous CUDA fp32 [M, T]");
  check_same_device(x, topk_w, "topk_w");
  TORCH_CHECK(expert_meta.is_cuda() && expert_meta.scalar_type() == at::kLong && expert_meta.is_contiguous() &&
                  expert_meta.dim() == 2 && expert_meta.size(1) == 6,
              "_fitq2_C: expert_meta must be contiguous CUDA int64 [Kl, 6]");
  check_same_device(x, expert_meta, "expert_meta");
  const int64_t Kl = expert_meta.size(0);
  TORCH_CHECK(expert_map.is_cuda() && expert_map.scalar_type() == at::kInt && expert_map.is_contiguous() &&
                  expert_map.dim() == 1,
              "_fitq2_C: expert_map must be contiguous CUDA int32 [E]");
  check_same_device(x, expert_map, "expert_map");
  const int64_t E = expert_map.size(0);

  if (Kl == 0 || T == 0) {
    out.zero_();
    return;
  }

  TORCH_CHECK(gu_streams.is_cuda() && gu_streams.is_contiguous() && is_u32_or_i32(gu_streams.scalar_type()),
              "_fitq2_C: gu_streams must be contiguous CUDA int32/uint32");
  check_same_device(x, gu_streams, "gu_streams");
  TORCH_CHECK(dn_streams.is_cuda() && dn_streams.is_contiguous() && is_u32_or_i32(dn_streams.scalar_type()),
              "_fitq2_C: dn_streams must be contiguous CUDA int32/uint32");
  check_same_device(x, dn_streams, "dn_streams");
  TORCH_CHECK(gu_srow.is_cuda() && gu_srow.is_contiguous() && gu_srow.scalar_type() == at::kFloat,
              "_fitq2_C: gu_srow must be contiguous CUDA fp32");
  check_same_device(x, gu_srow, "gu_srow");
  TORCH_CHECK(dn_srow.is_cuda() && dn_srow.is_contiguous() && dn_srow.scalar_type() == at::kFloat,
              "_fitq2_C: dn_srow must be contiguous CUDA fp32");
  check_same_device(x, dn_srow, "dn_srow");
  TORCH_CHECK(ws.is_cuda() && ws.is_contiguous() && ws.scalar_type() == at::kInt,
              "_fitq2_C: ws must be contiguous CUDA int32");
  check_same_device(x, ws, "ws");

  TORCH_CHECK(D >= 16 && I >= 16 && D % 16 == 0 && I % 16 == 0 && D <= INT_MAX && I <= INT_MAX && E <= INT_MAX &&
                  Kl <= INT_MAX,
              "_fitq2_C: D and I must be positive multiples of 16 (<= INT_MAX), got D=", D, " I=", I);
  TORCH_CHECK(is_pow2(gu_rot_in) && D % gu_rot_in == 0, "_fitq2_C: bad gu_rot_in=", gu_rot_in);
  TORCH_CHECK(is_pow2(gu_rot_out) && I % gu_rot_out == 0, "_fitq2_C: bad gu_rot_out=", gu_rot_out);
  TORCH_CHECK(is_pow2(dn_rot_in) && I % dn_rot_in == 0, "_fitq2_C: bad dn_rot_in=", dn_rot_in);
  TORCH_CHECK(is_pow2(dn_rot_out) && D % dn_rot_out == 0, "_fitq2_C: bad dn_rot_out=", dn_rot_out);
  TORCH_CHECK(a8_block_size <= 0 || (is_pow2(a8_block_size) && a8_block_size >= 16),
              "_fitq2_C: bad a8_block_size=", a8_block_size);
  TORCH_CHECK(M * T < (int64_t(1) << 30), "_fitq2_C: too many routed rows");

  const uint32_t* gu_sign_in_ptr = nullptr;
  if (gu_rot_in > 1) {
    TORCH_CHECK(gu_sign_in.is_cuda() && gu_sign_in.is_contiguous() && is_u32_or_i32(gu_sign_in.scalar_type()) &&
                    static_cast<int64_t>(gu_sign_in.nbytes()) * 8 >= D,
                "_fitq2_C: gu_sign_in must hold at least D sign bits");
    check_same_device(x, gu_sign_in, "gu_sign_in");
    gu_sign_in_ptr = reinterpret_cast<const uint32_t*>(gu_sign_in.data_ptr());
  }

  const uint32_t* dn_sign_in_ptr = nullptr;
  bool dn_sign_per_expert = false;
  if (dn_rot_in > 1) {
    TORCH_CHECK(dn_sign_in.is_cuda() && dn_sign_in.is_contiguous() && is_u32_or_i32(dn_sign_in.scalar_type()),
                "_fitq2_C: dn_sign_in must be contiguous CUDA int32/uint32");
    check_same_device(x, dn_sign_in, "dn_sign_in");
    const int64_t i_words = (I + 31) / 32;
    if (dn_sign_in.dim() == 2 && dn_sign_in.size(0) == Kl) {
      TORCH_CHECK(dn_sign_in.size(1) == i_words, "_fitq2_C: per-expert dn_sign_in must be [Kl, ", i_words, "]");
      dn_sign_per_expert = true;
    } else {
      TORCH_CHECK(static_cast<int64_t>(dn_sign_in.nbytes()) * 8 >= I,
                  "_fitq2_C: shared dn_sign_in must hold at least I sign bits");
    }
    dn_sign_in_ptr = reinterpret_cast<const uint32_t*>(dn_sign_in.data_ptr());
  }

  const uint32_t* gu_out_signs_ptr = nullptr;
  if (gu_rot_out > 1) {
    const int64_t gu_owords = (2 * I + 31) / 32;
    TORCH_CHECK(gu_out_signs.is_cuda() && gu_out_signs.is_contiguous() && is_u32_or_i32(gu_out_signs.scalar_type()) &&
                    gu_out_signs.numel() >= Kl * gu_owords,
                "_fitq2_C: gu_out_signs must hold [Kl, ", gu_owords, "] uint32 words");
    check_same_device(x, gu_out_signs, "gu_out_signs");
    gu_out_signs_ptr = reinterpret_cast<const uint32_t*>(gu_out_signs.data_ptr());
  }

  const uint32_t* dn_out_signs_ptr = nullptr;
  if (dn_rot_out > 1) {
    const int64_t dn_owords = (D + 31) / 32;
    TORCH_CHECK(dn_out_signs.is_cuda() && dn_out_signs.is_contiguous() && is_u32_or_i32(dn_out_signs.scalar_type()) &&
                    dn_out_signs.numel() >= Kl * dn_owords,
                "_fitq2_C: dn_out_signs must hold [Kl, ", dn_owords, "] uint32 words");
    check_same_device(x, dn_out_signs, "dn_out_signs");
    dn_out_signs_ptr = reinterpret_cast<const uint32_t*>(dn_out_signs.data_ptr());
  }

  const fitq2::LayoutV2 L = fitq2::make_layout_v2(M, D, I, T, Kl, a8_block_size);
  const uintptr_t raw = reinterpret_cast<uintptr_t>(ws.data_ptr<int32_t>());
  const uintptr_t base = (raw + 15) & ~uintptr_t(15);
  const int64_t skew = static_cast<int64_t>(base - raw) / 4;
  TORCH_CHECK(L.words + skew <= ws.numel(), "_fitq2_C: workspace too small (", ws.numel(), " < ", L.words + skew,
              " words)");

  const c10::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream();

  fitq2::CallV2 c{};
  c.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  c.ids = topk_ids.data_ptr<int>();
  c.topk_w = topk_w.data_ptr<float>();
  c.gu_streams = reinterpret_cast<const uint32_t*>(gu_streams.data_ptr());
  c.dn_streams = reinterpret_cast<const uint32_t*>(dn_streams.data_ptr());
  c.gu_srow = gu_srow.data_ptr<float>();
  c.dn_srow = dn_srow.data_ptr<float>();
  c.gu_out_signs = gu_out_signs_ptr;
  c.dn_out_signs = dn_out_signs_ptr;
  c.gu_sign_in = gu_sign_in_ptr;
  c.dn_sign_in = dn_sign_in_ptr;
  c.expert_meta = expert_meta.data_ptr<int64_t>();
  c.emap = expert_map.data_ptr<int>();
  c.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  c.ws = reinterpret_cast<int32_t*>(base);
  c.M = static_cast<int>(M);
  c.T = static_cast<int>(T);
  c.D = static_cast<int>(D);
  c.I = static_cast<int>(I);
  c.E = static_cast<int>(E);
  c.Kl = static_cast<int>(Kl);
  c.gu_rot_in = static_cast<int>(gu_rot_in);
  c.gu_rot_out = static_cast<int>(gu_rot_out);
  c.dn_rot_in = static_cast<int>(dn_rot_in);
  c.dn_rot_out = static_cast<int>(dn_rot_out);
  c.a8_block_size = static_cast<int>(a8_block_size);
  c.sms = device_sms_v2(x.get_device());
  c.max_w = static_cast<int>(max_w);
  c.limit = static_cast<float>(swiglu_limit);
  c.dn_sign_per_expert = dn_sign_per_expert;

  if (!force_general_v2() && fitq2::fast2_supported(c)) {
    fitq2::knobs_v2()[fitq2::kKnobLastPath] = 1;
    fitq2::run_fast2(c, st);
    return;
  }
  fitq2::knobs_v2()[fitq2::kKnobLastPath] = 2;
  run_general_v2(c, st);
}
