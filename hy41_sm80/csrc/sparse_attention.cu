// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 circuitbreaker77 (vendored from https://github.com/circuitbreaker77/vllm-fitq-a100)
// Sparse latent attention (MLA with an indexer): every token has its own list of cached rows, which are its keys and, up to `values` numbers, its values.
//
// For prompts: a block takes one token and all heads, so it needs many tokens to fill the card. It brings 32 or 64 rows at a time into shared memory, multiplies them
// with the queries, turns the scores into weights against a running reference (online softmax) and adds weight * row to the result. So each row is
// read once and nothing is written in between. bf16 products are exact in fp32 and the sums are fp32. A weight is used as the sum of two bf16 numbers, since
// one would be too coarse. Fragment layouts: PTX ISA, "Matrix Fragments for mma.m16n8k16 with floating point type".
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <atomic>
#include <climits>
#include <type_traits>

#include "ops.h"

namespace fitqk {

constexpr int kValues = 512;
constexpr float kSlack = 20.0f;  // a score may exceed the reference by this much before the sums are rescaled

__device__ __forceinline__ void mma16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bring16(void* dst, const void* src, bool ok) {  // !ok: zeros
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

struct Lists {
  const char* q;       // [tokens][heads][dim] bf16
  const char* rows;    // bf16
  const int* index;    // [tokens][index_stride]
  const int* counts;   // valid places of a token's list; null: those with index >= 0
  const float* sinks;  // [heads], the logit of one more key without a value; or null
  int64_t row_bytes, index_stride;
  int width;
  float scale;
};

// A 16-byte load from shared memory serves 8 lanes at a time, and these should meet in none of the 32 banks. Hence the padding: neighbouring queries lie 64 bytes
// apart modulo 128, neighbouring cached rows 32, neighbouring weights 16; and the order in which the columns of a product use the rows (row_of_column).
// Without this the kernel took 1.2 times as long.
template <int H, int D, int BUFS, int kRows> struct AttentionBlock {
  uint32_t q[H][D / 2 + 16], k[BUFS][kRows][D / 2 + 8], p[2][H][kRows / 2 + 4];
  float top[4][H], sum[4][H];
};

// Columns 0-7 of a score tile are the rows 0, 2, 1, 3, 6, 4, 7, 5: lanes 0-7 of both products then read 128 different bytes modulo 128.
__device__ __forceinline__ int row_of_column(int c) { return (c & ~7) + ((0x57463120 >> (4 * (c & 7))) & 7); }

// H / 4 warps: four per 16 heads. Each takes 8 of the 32 rows for the scores and 128 of the 512 values for the result.
template <int H, int D, int BUFS, int kRows>
__global__ void __launch_bounds__(8 * H, H == 32 && BUFS == 1 ? 2 : 1) attend_block(Lists L, __nv_bfloat16* out) {
  extern __shared__ __align__(16) unsigned char shared[];
  AttentionBlock<H, D, BUFS, kRows>& sh = *reinterpret_cast<AttentionBlock<H, D, BUFS, kRows>*>(shared);
  constexpr int R = kRows / 32;  // rows per thread to bring, and groups of 8 rows a warp scores
  constexpr int T = 8 * H, ROW = D / 8, TILES = kValues / 4 / 8;  // 16-byte pieces of a row; 8-wide result tiles of a warp
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, j = lane & 3, nt = warp & 3, h0 = (warp >> 2) * 16 + g;
  const int token = blockIdx.x, steps = (L.width + kRows - 1) / kRows;
  const int* list = L.index + token * L.index_stride;
  const int count = L.counts ? min(L.counts[token], L.width) : L.width;
#pragma unroll 4
  for (int e = tid; e < H * ROW; e += T) bring16(&sh.q[e / ROW][4 * (e % ROW)], L.q + (int64_t(token) * H * ROW + e) * 16, true);

  auto row_at = [&](int s) { const int n = s; return n < count ? list[n] : -1; };
  struct Places { int row[R]; };
  auto places = [&](int s) {
    Places p;
#pragma unroll
    for (int i = 0; i < R; ++i) p.row[i] = row_at(s * kRows + 32 * i + lane);
    return p;
  };
  // Rows 16 * c to 16 * c + 15 of a round. A warp brings whole rows, so that it reads complete cache lines. One lane of `places` knows each row.
  auto bring = [&](int buf, const Places& p, int c) {
#pragma unroll
    for (int i = warp; i < 16; i += H / 4) {
      const int n = 16 * c + i, at = __shfl_sync(~0u, p.row[R == 1 ? 0 : (n >> 5) & (R - 1)], n & 31);
      const char* from = L.rows + (at >= 0 ? at * L.row_bytes : 0);
#pragma unroll
      for (int e = 0; e < ROW; e += 32)
        if (e + lane < ROW) bring16(&sh.k[buf][n][4 * (e + lane)], from + 16 * (e + lane), at >= 0);
    }
  };
  auto bring_all = [&](int buf, const Places& p) {
#pragma unroll
    for (int c = 0; c < kRows / 16; ++c) bring(buf, p, c);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  float O[TILES][4], ref[2] = {-INFINITY, -INFINITY}, total[2] = {0, 0};
#pragma unroll
  for (int t = 0; t < TILES; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) O[t][i] = 0;

  Places row = places(0), next;
  bring_all(0, row);
  for (int s = 0; s < steps; ++s) {
    const int buf = BUFS == 1 ? 0 : s & 1;
    next = places(s + 1);
    if constexpr (BUFS == 2) { bring_all(buf ^ 1, next); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    uint32_t valid[R], any = 0;
#pragma unroll
    for (int i = 0; i < R; ++i) any |= valid[i] = __ballot_sync(~0u, row.row[i] >= 0);
    if (any) {
      // Scores of 16 heads x 8 rows. The order of the summed inputs is free, so a thread takes 8 neighbours of every 32.
      float xs[R][4] = {}, ys[R][4] = {};
#pragma unroll 4
      for (int c = 0; c < D / 32; ++c) {
        const uint4 a = *reinterpret_cast<const uint4*>(&sh.q[h0][16 * c + 4 * j]), b = *reinterpret_cast<const uint4*>(&sh.q[h0 + 8][16 * c + 4 * j]);
#pragma unroll
        for (int i = 0; i < R; ++i) {
          const uint4 k = *reinterpret_cast<const uint4*>(&sh.k[buf][row_of_column(8 * (R * nt + i) + g)][16 * c + 4 * j]);
          mma16(xs[i], a.x, b.x, a.y, b.y, k.x, k.y);
          mma16(ys[i], a.z, b.z, a.w, b.w, k.z, k.w);
        }
      }
      float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int i = 0; i < R; ++i) {
        const int n = 8 * (R * nt + i) + 2 * j, n0 = row_of_column(n), n1 = row_of_column(n + 1);
        const uint32_t mine = ((valid[n0 >> 5] >> (n0 & 31)) & 1) | ((valid[n1 >> 5] >> (n1 & 31)) & 1) << 1;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          xs[i][e] = (mine >> (e & 1)) & 1 ? (xs[i][e] + ys[i][e]) * L.scale : -INFINITY;
          m[e >> 1] = fmaxf(m[e >> 1], xs[i][e]);
        }
      }
      // The largest score of each head over all rows of the round
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) m[e] = fmaxf(m[e], __shfl_xor_sync(~0u, m[e], d));
        if (!j) sh.top[nt][h0 + 8 * e] = m[e];
      }
      __syncthreads();
      float f[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int w = 0; w < 4; ++w) m[e] = fmaxf(m[e], sh.top[w][h0 + 8 * e]);
        const bool move = m[e] > ref[e] + kSlack;  // always so for the first valid rows
        f[e] = move ? __expf(ref[e] - m[e]) : 1.0f;
        if (move) { ref[e] = m[e]; total[e] *= f[e]; }
      }
      if (!__all_sync(~0u, f[0] == 1.0f && f[1] == 1.0f))
#pragma unroll
        for (int t = 0; t < TILES; ++t) { O[t][0] *= f[0]; O[t][1] *= f[0]; O[t][2] *= f[1]; O[t][3] *= f[1]; }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum = 0;
#pragma unroll
        for (int i = 0; i < R; ++i) {
        const float* x = xs[i];
        const float p0 = x[2 * e] == -INFINITY ? 0.0f : __expf(x[2 * e] - ref[e]), p1 = x[2 * e + 1] == -INFINITY ? 0.0f : __expf(x[2 * e + 1] - ref[e]);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(p0, p1);
        const uint32_t u = *reinterpret_cast<const uint32_t*>(&hi);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(p0 - __uint_as_float(u << 16), p1 - __uint_as_float(u & 0xffff0000u));
        sh.p[0][h0 + 8 * e][4 * (R * nt + i) + j] = u;
        sh.p[1][h0 + 8 * e][4 * (R * nt + i) + j] = *reinterpret_cast<const uint32_t*>(&lo);
        sum += p0 + p1;
        }
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) sum += __shfl_xor_sync(~0u, sum, d);
        if (!j) sh.sum[nt][h0 + 8 * e] = sum;
      }
      __syncthreads();
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int w = 0; w < 4; ++w) total[e] += sh.sum[w][h0 + 8 * e];
      // Result: 16 heads x 128 values. Tile t holds the values 8 * column + t (t < 8) or 64 + 8 * column + t - 8 of the warp's 128, so that one load of
      // 8 neighbours from two rows serves 8 tiles.
#pragma unroll
      for (int c = 0; c < kRows / 16; ++c) {
        uint32_t a[2][4];
#pragma unroll
        for (int z = 0; z < 2; ++z)
#pragma unroll
          for (int i = 0; i < 4; ++i) a[z][i] = sh.p[z][h0 + 8 * (i & 1)][8 * c + j + 4 * (i >> 1)];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int at = nt * 64 + half * 32 + 4 * g, r = 16 * c + 2 * j;  // in pairs of values
          uint4 v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) v[i] = *reinterpret_cast<const uint4*>(&sh.k[buf][row_of_column(r + (i & 1) + 8 * (i >> 1))][at]);
          const uint32_t w[4][4] = {{v[0].x, v[0].y, v[0].z, v[0].w}, {v[1].x, v[1].y, v[1].z, v[1].w}, {v[2].x, v[2].y, v[2].z, v[2].w}, {v[3].x, v[3].y, v[3].z, v[3].w}};
          uint32_t b[8][2];
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            const int pick = t & 1 ? 0x7632 : 0x5410;
            b[t][0] = __byte_perm(w[0][t >> 1], w[1][t >> 1], pick);
            b[t][1] = __byte_perm(w[2][t >> 1], w[3][t >> 1], pick);
          }
          // All tiles with one part of the weights, then all with the other: two products in a row for the same sums would wait for each other.
#pragma unroll
          for (int z = 0; z < 2; ++z)
#pragma unroll
            for (int t = 0; t < 8; ++t) mma16(O[8 * half + t], a[z][0], a[z][1], a[z][2], a[z][3], b[t][0], b[t][1]);
        }
      }
    }
    __syncthreads();  // the rows and weights have been used
    if constexpr (BUFS == 1) if (s + 1 < steps) bring_all(0, next);
    row = next;
  }

#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int h = h0 + 8 * e;
    if (L.sinks) total[e] += __expf(L.sinks[h] - ref[e]);
    const float f = ref[e] > -INFINITY && total[e] > 0 ? 1.0f / total[e] : 0.0f;  // no valid row: zeros
#pragma unroll
    for (int t = 0; t < TILES; ++t)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int d = nt * 128 + (t >> 3) * 64 + 8 * (2 * j + i) + (t & 7);
        out[(int64_t(token) * H + h) * kValues + d] = __float2bfloat16_rn(O[t][2 * e + i] * f);
      }
  }
}

static bool attention_shape(int64_t heads, int64_t dim, int64_t values) { return (heads == 16 || heads == 32 || heads == 64) && (dim == 512 || dim == 576) && values == kValues; }

at::Tensor sparse_attention(at::Tensor q, at::Tensor rows, at::Tensor index, at::Tensor counts, at::Tensor sinks, double scale, int64_t values) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.is_contiguous() && q.scalar_type() == at::kBFloat16 && attention_shape(q.size(1), q.size(2), values), "queries: contiguous bf16 [tokens, 16, 32, or 64 heads, 512 or 576], 512 values");
  const int64_t tokens = q.size(0), heads = q.size(1), dim = q.size(2);
  TORCH_CHECK(rows.dim() == 2 && rows.size(1) == dim && rows.stride(1) == 1 && rows.scalar_type() == at::kBFloat16, "rows must be bf16 [n, dim]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(rows.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && rows.stride(0) % 8 == 0, "rows and queries must be aligned to 16 bytes");
  TORCH_CHECK(index.dim() == 2 && index.size(0) == tokens && index.stride(1) == 1 && index.scalar_type() == at::kInt, "index must be int32 [tokens, places]");
  TORCH_CHECK(!counts.numel() || (counts.numel() == tokens && counts.is_contiguous() && counts.scalar_type() == at::kInt), "counts must be contiguous int32 [tokens], or empty");
  TORCH_CHECK(!sinks.numel() || (sinks.numel() == heads && sinks.is_contiguous() && sinks.scalar_type() == at::kFloat), "sinks must be contiguous fp32 [heads], or empty");
  auto out = at::empty({tokens, heads, values}, q.options());
  if (!tokens) return out;
  if (!index.size(1)) return out.zero_();
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const Lists L{static_cast<const char*>(q.data_ptr()), static_cast<const char*>(rows.data_ptr()), index.data_ptr<int>(), counts.numel() ? counts.data_ptr<int>() : nullptr,
                sinks.numel() ? sinks.data_ptr<float>() : nullptr, rows.stride(0) * 2, index.stride(0), int(index.size(1)), float(scale)};
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto run = [&](auto h, auto d, auto bufs, auto n) {
    constexpr int H = decltype(h)::value, D = decltype(d)::value, BUFS = decltype(bufs)::value, N = decltype(n)::value;
    constexpr int bytes = sizeof(AttentionBlock<H, D, BUFS, N>);
    C10_CUDA_CHECK(cudaFuncSetAttribute(attend_block<H, D, BUFS, N>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    attend_block<H, D, BUFS, N><<<tokens, 8 * H, bytes, stream>>>(L, o);
  };
  // 64 rows at a time need fewer reads of the queries; 32 in two buffers where 64 do not fit, and for 16/32 heads (16 heads = 4 warps = 128 threads for TP=2 DSA).
  const std::integral_constant<int, 16> h16; const std::integral_constant<int, 32> h32; const std::integral_constant<int, 64> h64;
  const std::integral_constant<int, 512> d512; const std::integral_constant<int, 576> d576;
  const std::integral_constant<int, 32> n32; const std::integral_constant<int, 64> n64; const std::integral_constant<int, 1> one; const std::integral_constant<int, 2> two;
  if (heads == 16) dim == 512 ? run(h16, d512, two, n32) : run(h16, d576, two, n32);
  else if (heads == 32) dim == 512 ? run(h32, d512, two, n32) : run(h32, d576, two, n32);
  else dim == 512 ? run(h64, d512, one, n64) : run(h64, d576, two, n32);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

struct SplitWorkspace {
  float* o;        // [tokens, splits, heads, kValues]
  float* ref;      // [tokens, splits, heads]
  float* total;    // [tokens, splits, heads]
  int64_t o_s0, o_s1;
  int64_t r_s0, r_s1;
  int64_t t_s0, t_s1;
};

// Split-K variant of `attend_block` for small batches (1 <= tokens < 64):
// launches `tokens * splits` blocks so small batches saturate A100 SMs, skips
// empty rounds (both left-packed DSA and right-packed SWA) before issuing KV
// cp.async loads, and writes raw unnormalized FP32 partials for `merge_attention_splits`.
template <int H, int D, int BUFS, int kRows>
__global__ void __launch_bounds__(8 * H, H == 32 && BUFS == 1 ? 2 : 1)
attend_block_split(Lists L, SplitWorkspace W, int splits) {
  extern __shared__ __align__(16) unsigned char shared[];
  AttentionBlock<H, D, BUFS, kRows>& sh = *reinterpret_cast<AttentionBlock<H, D, BUFS, kRows>*>(shared);
  constexpr int R = kRows / 32;
  constexpr int T = 8 * H, ROW = D / 8, TILES = kValues / 4 / 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, j = lane & 3, nt = warp & 3, h0 = (warp >> 2) * 16 + g;
  const int token = blockIdx.x / splits, part = blockIdx.x % splits;
  const int steps = (L.width + kRows - 1) / kRows;
  const int s0 = (steps * part) / splits;
  const int s1 = (steps * (part + 1)) / splits;
  const int* list = L.index + token * L.index_stride;
  const int count = L.counts ? max(0, min(L.counts[token], L.width)) : L.width;
  const int s1_eff = min(s1, (count + kRows - 1) / kRows);

  auto row_at = [&](int n) { return n < count ? list[n] : -1; };
  struct Places { int row[R]; };
  auto places = [&](int s) {
    Places p;
#pragma unroll
    for (int i = 0; i < R; ++i) p.row[i] = row_at(s * kRows + 32 * i + lane);
    return p;
  };
  auto has_any = [&](const Places& p) {
    uint32_t any = 0;
#pragma unroll
    for (int i = 0; i < R; ++i) any |= __ballot_sync(~0u, p.row[i] >= 0);
    return any != 0;
  };
  auto next_valid_round = [&](int start, Places& out_p) {
    for (int s = start; s < s1_eff; ++s) {
      Places p = places(s);
      if (has_any(p)) {
        out_p = p;
        return s;
      }
    }
    return s1_eff;
  };
  auto bring = [&](int buf, const Places& p, int c) {
#pragma unroll
    for (int i = warp; i < 16; i += H / 4) {
      const int n = 16 * c + i, at = __shfl_sync(~0u, p.row[R == 1 ? 0 : (n >> 5) & (R - 1)], n & 31);
      const char* from = L.rows + (at >= 0 ? at * L.row_bytes : 0);
#pragma unroll
      for (int e = 0; e < ROW; e += 32)
        if (e + lane < ROW) bring16(&sh.k[buf][n][4 * (e + lane)], from + 16 * (e + lane), at >= 0);
    }
  };
  auto bring_all = [&](int buf, const Places& p) {
#pragma unroll
    for (int c = 0; c < kRows / 16; ++c) bring(buf, p, c);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  float O[TILES][4], ref[2] = {-INFINITY, -INFINITY}, total[2] = {0.0f, 0.0f};
#pragma unroll
  for (int t = 0; t < TILES; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) O[t][i] = 0.0f;

  Places row;
  int cur = next_valid_round(s0, row);
  if (cur < s1_eff) {
#pragma unroll 4
    for (int e = tid; e < H * ROW; e += T)
      bring16(&sh.q[e / ROW][4 * (e % ROW)], L.q + (int64_t(token) * H * ROW + e) * 16, true);
    bring_all(0, row);
    int buf = 0;
    while (cur < s1_eff) {
      Places next;
      const int nxt = next_valid_round(cur + 1, next);
      if constexpr (BUFS == 2) {
        if (nxt < s1_eff) {
          bring_all(buf ^ 1, next);
          asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
          asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
      } else {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
      }
      __syncthreads();
      uint32_t valid[R];
#pragma unroll
      for (int i = 0; i < R; ++i) valid[i] = __ballot_sync(~0u, row.row[i] >= 0);

      float xs[R][4] = {}, ys[R][4] = {};
#pragma unroll 4
      for (int c = 0; c < D / 32; ++c) {
        const uint4 a = *reinterpret_cast<const uint4*>(&sh.q[h0][16 * c + 4 * j]), b = *reinterpret_cast<const uint4*>(&sh.q[h0 + 8][16 * c + 4 * j]);
#pragma unroll
        for (int i = 0; i < R; ++i) {
          const uint4 k = *reinterpret_cast<const uint4*>(&sh.k[buf][row_of_column(8 * (R * nt + i) + g)][16 * c + 4 * j]);
          mma16(xs[i], a.x, b.x, a.y, b.y, k.x, k.y);
          mma16(ys[i], a.z, b.z, a.w, b.w, k.z, k.w);
        }
      }
      float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int i = 0; i < R; ++i) {
        const int n = 8 * (R * nt + i) + 2 * j, n0 = row_of_column(n), n1 = row_of_column(n + 1);
        const uint32_t mine = ((valid[n0 >> 5] >> (n0 & 31)) & 1) | ((valid[n1 >> 5] >> (n1 & 31)) & 1) << 1;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          xs[i][e] = (mine >> (e & 1)) & 1 ? (xs[i][e] + ys[i][e]) * L.scale : -INFINITY;
          m[e >> 1] = fmaxf(m[e >> 1], xs[i][e]);
        }
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) m[e] = fmaxf(m[e], __shfl_xor_sync(~0u, m[e], d));
        if (!j) sh.top[nt][h0 + 8 * e] = m[e];
      }
      __syncthreads();
      float f[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int w = 0; w < 4; ++w) m[e] = fmaxf(m[e], sh.top[w][h0 + 8 * e]);
        const bool move = m[e] > ref[e] + kSlack;
        f[e] = move ? __expf(ref[e] - m[e]) : 1.0f;
        if (move) { ref[e] = m[e]; total[e] *= f[e]; }
      }
      if (!__all_sync(~0u, f[0] == 1.0f && f[1] == 1.0f))
#pragma unroll
        for (int t = 0; t < TILES; ++t) { O[t][0] *= f[0]; O[t][1] *= f[0]; O[t][2] *= f[1]; O[t][3] *= f[1]; }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < R; ++i) {
          const float* x = xs[i];
          const float p0 = x[2 * e] == -INFINITY ? 0.0f : __expf(x[2 * e] - ref[e]), p1 = x[2 * e + 1] == -INFINITY ? 0.0f : __expf(x[2 * e + 1] - ref[e]);
          const __nv_bfloat162 hi = __floats2bfloat162_rn(p0, p1);
          const uint32_t u = *reinterpret_cast<const uint32_t*>(&hi);
          const __nv_bfloat162 lo = __floats2bfloat162_rn(p0 - __uint_as_float(u << 16), p1 - __uint_as_float(u & 0xffff0000u));
          sh.p[0][h0 + 8 * e][4 * (R * nt + i) + j] = u;
          sh.p[1][h0 + 8 * e][4 * (R * nt + i) + j] = *reinterpret_cast<const uint32_t*>(&lo);
          sum += p0 + p1;
        }
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) sum += __shfl_xor_sync(~0u, sum, d);
        if (!j) sh.sum[nt][h0 + 8 * e] = sum;
      }
      __syncthreads();
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int w = 0; w < 4; ++w) total[e] += sh.sum[w][h0 + 8 * e];
#pragma unroll
      for (int c = 0; c < kRows / 16; ++c) {
        uint32_t a[2][4];
#pragma unroll
        for (int z = 0; z < 2; ++z)
#pragma unroll
          for (int i = 0; i < 4; ++i) a[z][i] = sh.p[z][h0 + 8 * (i & 1)][8 * c + j + 4 * (i >> 1)];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int at = nt * 64 + half * 32 + 4 * g, r = 16 * c + 2 * j;
          uint4 v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) v[i] = *reinterpret_cast<const uint4*>(&sh.k[buf][row_of_column(r + (i & 1) + 8 * (i >> 1))][at]);
          const uint32_t w[4][4] = {{v[0].x, v[0].y, v[0].z, v[0].w}, {v[1].x, v[1].y, v[1].z, v[1].w}, {v[2].x, v[2].y, v[2].z, v[2].w}, {v[3].x, v[3].y, v[3].z, v[3].w}};
          uint32_t b[8][2];
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            const int pick = t & 1 ? 0x7632 : 0x5410;
            b[t][0] = __byte_perm(w[0][t >> 1], w[1][t >> 1], pick);
            b[t][1] = __byte_perm(w[2][t >> 1], w[3][t >> 1], pick);
          }
#pragma unroll
          for (int z = 0; z < 2; ++z)
#pragma unroll
            for (int t = 0; t < 8; ++t) mma16(O[8 * half + t], a[z][0], a[z][1], a[z][2], a[z][3], b[t][0], b[t][1]);
        }
      }
      __syncthreads();
      if constexpr (BUFS == 1) {
        if (nxt < s1_eff) bring_all(0, next);
      } else {
        buf ^= 1;
      }
      row = next;
      cur = nxt;
    }
  }

  // Raw FP32 partial epilogue (no sink, no division).
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int h = h0 + 8 * e;
    if (nt == 0 && j == 0) {
      W.ref[token * W.r_s0 + part * W.r_s1 + h] = ref[e];
      W.total[token * W.t_s0 + part * W.t_s1 + h] = total[e];
    }
    if (ref[e] > -INFINITY) {
      float* o_dst = W.o + token * W.o_s0 + part * W.o_s1 + int64_t(h) * kValues;
#pragma unroll
      for (int t = 0; t < TILES; ++t)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = nt * 128 + (t >> 3) * 64 + 8 * (2 * j + i) + (t & 7);
          o_dst[d] = O[t][2 * e + i];
        }
    }
  }
}

// Fixed-order FP32 softmax merge across splits -> BF16 [tokens, heads, 512].
// 1 block per (token, head), 128 threads x 4 values = 512 values.
__global__ void merge_attention_splits(
    SplitWorkspace W,
    const float* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int heads,
    int splits) {
  const int bh = blockIdx.x;
  const int token = bh / heads;
  const int h = bh % heads;
  const int tid = threadIdx.x;

  const float* ref_base = W.ref + token * W.r_s0 + h;
  const float* tot_base = W.total + token * W.t_s0 + h;
  const float* o_base = W.o + token * W.o_s0 + int64_t(h) * kValues;
  __nv_bfloat16* out_base = out + int64_t(bh) * kValues;

  float R = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    R = fmaxf(R, ref_base[s * W.r_s1]);
  }
  if (R == -INFINITY) {
    const uint2 zero = {0u, 0u};
    reinterpret_cast<uint2*>(out_base)[tid] = zero;
    return;
  }

  float total = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < splits; ++s) {
    const float ref_s = ref_base[s * W.r_s1];
    if (ref_s > -INFINITY) {
      const float f_s = (ref_s == R) ? 1.0f : expf(ref_s - R);
      total += f_s * tot_base[s * W.t_s1];
      const float4 v = reinterpret_cast<const float4*>(o_base + s * W.o_s1)[tid];
      acc.x += f_s * v.x;
      acc.y += f_s * v.y;
      acc.z += f_s * v.z;
      acc.w += f_s * v.w;
    }
  }
  if (sinks) {
    total += __expf(sinks[h] - R);
  }
  const float inv_total = (total > 0.0f) ? (1.0f / total) : 0.0f;

  const __nv_bfloat162 lo = __floats2bfloat162_rn(acc.x * inv_total, acc.y * inv_total);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(acc.z * inv_total, acc.w * inv_total);
  uint2 packed;
  packed.x = *reinterpret_cast<const uint32_t*>(&lo);
  packed.y = *reinterpret_cast<const uint32_t*>(&hi);
  reinterpret_cast<uint2*>(out_base)[tid] = packed;
}

at::Tensor sparse_attention_split(
    at::Tensor q,
    at::Tensor rows,
    at::Tensor index,
    at::Tensor counts,
    at::Tensor sinks,
    double scale,
    int64_t values,
    int64_t splits,
    at::Tensor partial_o,
    at::Tensor partial_ref,
    at::Tensor partial_total) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.is_contiguous() && q.scalar_type() == at::kBFloat16 && attention_shape(q.size(1), q.size(2), values),
              "queries: contiguous bf16 [tokens, 16, 32, or 64 heads, 512 or 576], 512 values");
  const int64_t tokens = q.size(0), heads = q.size(1), dim = q.size(2);
  TORCH_CHECK(splits >= 1 && tokens * splits <= INT_MAX, "splits must be >= 1 and tokens * splits <= INT_MAX");
  TORCH_CHECK(rows.dim() == 2 && rows.size(1) == dim && rows.stride(1) == 1 && rows.scalar_type() == at::kBFloat16, "rows must be bf16 [n, dim]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(rows.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && rows.stride(0) % 8 == 0,
              "rows and queries must be aligned to 16 bytes");
  TORCH_CHECK(index.dim() == 2 && index.size(0) == tokens && index.stride(1) == 1 && index.scalar_type() == at::kInt, "index must be int32 [tokens, places]");
  TORCH_CHECK(!counts.numel() || (counts.numel() == tokens && counts.is_contiguous() && counts.scalar_type() == at::kInt), "counts must be contiguous int32 [tokens], or empty");
  TORCH_CHECK(!sinks.numel() || (sinks.numel() == heads && sinks.is_contiguous() && sinks.scalar_type() == at::kFloat), "sinks must be contiguous fp32 [heads], or empty");

  auto out = at::empty({tokens, heads, values}, q.options());
  if (!tokens) return out;
  if (!index.size(1)) return out.zero_();

  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();

  // Accept caller-provided static workspace buffers (zero-alloc for FULL CUDA graphs),
  // or allocate temporary workspace if empty tensors are passed.
  at::Tensor po = partial_o.numel() ? partial_o : at::empty({tokens, splits, heads, values}, q.options().dtype(at::kFloat));
  at::Tensor pr = partial_ref.numel() ? partial_ref : at::empty({tokens, splits, heads}, q.options().dtype(at::kFloat));
  at::Tensor pt = partial_total.numel() ? partial_total : at::empty({tokens, splits, heads}, q.options().dtype(at::kFloat));

  TORCH_CHECK(po.is_cuda() && po.device() == q.device() && po.scalar_type() == at::kFloat && po.dim() == 4 &&
                  po.size(0) == tokens && po.size(1) == splits && po.size(2) == heads && po.size(3) == values &&
                  po.stride(3) == 1 && po.stride(2) == values && reinterpret_cast<uintptr_t>(po.data_ptr()) % 16 == 0,
              "partial_o must be fp32 [tokens, splits, heads, 512] on q.device with 16-byte alignment");
  TORCH_CHECK(pr.is_cuda() && pr.device() == q.device() && pr.scalar_type() == at::kFloat && pr.dim() == 3 &&
                  pr.size(0) == tokens && pr.size(1) == splits && pr.size(2) == heads && pr.stride(2) == 1,
              "partial_ref must be fp32 [tokens, splits, heads] on q.device");
  TORCH_CHECK(pt.is_cuda() && pt.device() == q.device() && pt.scalar_type() == at::kFloat && pt.dim() == 3 &&
                  pt.size(0) == tokens && pt.size(1) == splits && pt.size(2) == heads && pt.stride(2) == 1,
              "partial_total must be fp32 [tokens, splits, heads] on q.device");

  const Lists L{static_cast<const char*>(q.data_ptr()), static_cast<const char*>(rows.data_ptr()), index.data_ptr<int>(),
                counts.numel() ? counts.data_ptr<int>() : nullptr,
                sinks.numel() ? sinks.data_ptr<float>() : nullptr,
                rows.stride(0) * 2, index.stride(0), int(index.size(1)), float(scale)};
  const SplitWorkspace W{po.data_ptr<float>(), pr.data_ptr<float>(), pt.data_ptr<float>(),
                         po.stride(0), po.stride(1), pr.stride(0), pr.stride(1), pt.stride(0), pt.stride(1)};
  const int dev = q.device().index();

  auto run = [&](auto h, auto d, auto bufs, auto n) {
    constexpr int H = decltype(h)::value, D = decltype(d)::value, BUFS = decltype(bufs)::value, N = decltype(n)::value;
    constexpr int bytes = sizeof(AttentionBlock<H, D, BUFS, N>);
    static std::atomic<uint64_t> configured_devices{0};
    if (dev < 0 || dev >= 64 || !(configured_devices.load(std::memory_order_relaxed) & (uint64_t(1) << dev))) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(attend_block_split<H, D, BUFS, N>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      if (dev >= 0 && dev < 64) configured_devices.fetch_or(uint64_t(1) << dev, std::memory_order_relaxed);
    }
    attend_block_split<H, D, BUFS, N><<<int(tokens * splits), 8 * H, bytes, stream>>>(L, W, int(splits));
  };
  const std::integral_constant<int, 16> h16; const std::integral_constant<int, 32> h32; const std::integral_constant<int, 64> h64;
  const std::integral_constant<int, 512> d512; const std::integral_constant<int, 576> d576;
  const std::integral_constant<int, 32> n32; const std::integral_constant<int, 64> n64; const std::integral_constant<int, 1> one; const std::integral_constant<int, 2> two;
  if (heads == 16) dim == 512 ? run(h16, d512, two, n32) : run(h16, d576, two, n32);
  else if (heads == 32) dim == 512 ? run(h32, d512, two, n32) : run(h32, d576, two, n32);
  else dim == 512 ? run(h64, d512, one, n64) : run(h64, d576, two, n32);

  merge_attention_splits<<<int(tokens * heads), 128, 0, stream>>>(
      W, L.sinks, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), int(heads), int(splits));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace fitqk
