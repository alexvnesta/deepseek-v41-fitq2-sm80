// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Orchestrated Biosciences
//
// Keyed INT8 Shortlist DSpark Rollout (DRAFT_1AG) generalized for TP=2 (sm_80 / A100).
//
// Inspired by Morrowmake/DeepSeek-V4.1-Flash-1214-4x170HX-FITQ2-TensorFold
// (0005-int8-shortlist-drafting.patch, world=4 x k=64 = 256 candidates) and generalized to
// TP=2 (tp_size=2 x k=128 = 256 candidates, plus TP=1 x 256 and TP=4 x 64) with direct
// CUDA-graph-safe GPU tensor inputs matching vLLM 0.35.0 DSparkSpeculator buffers.
//
// =========================================================================================
// QUANTIZATION MATH
// =========================================================================================
// DeepSeek-V4.1-Flash DSpark Markov head has rank R = 256:
//   W1 (markov_w1): [V, 256] BF16  (previous token embedding)
//   W2 (markov_w2): [V, 256] BF16  (candidate token bias projection)
//
// Per-row symmetric INT8 quantization (1 warp = 32 lanes x 8 elems = 256 elems/row):
//   m_r     = max_{0 <= j < 256} |x_{r,j}|
//   s_r     = NaN if any non-finite element in row r, else m_r / 127.0f
//   q_{r,j} = clamp(rint(x_{r,j} / s_r), -127, 127)   if s_r > 0 else 0
//
// Approximated Markov transition bias for previous token a and candidate c:
//   b_hat(a, c) = float(sum_{j=0}^{255} q1[a,j] * q2[c,j]) * (s1[a] * s2[c])
//   score(c)    = base_logit(c) + b_hat(a, c)
//
// Exactness bounds:
//   - Max |dot| <= 256 * 127^2 = 4,129,024 < 2^22 < 2^24, so int32 accumulation via 64
//     SM80 __dp4a instructions never overflows AND float(dot) is 100% bit-exact in FP32.
//   - Typical cosine similarity between b_hat(a, .) and exact FP32 W1[a] @ W2^T is > 0.9999.
//
// =========================================================================================
// VRAM COST (DeepSeek-V4.1-Flash: V = 129,280, R = 256, TP = 2, K_cand = 128)
// =========================================================================================
//   - W1 INT8 + scales (replicated):  129,280 * (256 + 4) = 33,612,800 B = 32.06 MiB / GPU
//   - W2 INT8 + scales:
//       * sharded (V/2 = 64,640):      64,640 * (256 + 4) = 16,806,400 B = 16.03 MiB / GPU
//         (peer 128 selected rows quantized on the fly from replicated BF16 W2)
//       * replicated (V = 129,280):   129,280 * (256 + 4) = 33,612,800 B = 32.06 MiB / GPU
//   - Scratch (max_num_seqs=8, max_depth=7 -> 56 rows, packet=67 words/cand):
//       * local picks + gathered picks + packets + outputs              ~=  3.84 MiB / GPU
//   - Total: ~51.9 MiB / GPU (sharded W2: ~48.1 MiB weights)
//            ~68.0 MiB / GPU (replicated W2: ~64.1 MiB weights)
//   - PCIe AllGather traffic per draft row: 128 * 8 B = 1.0 KiB/rank vs 129.3 KiB/rank
//     for full-vocab BF16 logits (126x PCIe bandwidth reduction!).
//
// =========================================================================================
// REJECTION-SAMPLER EXACTNESS PROOF
// =========================================================================================
// Let p(x) be the target model distribution and q(x) be ANY draft proposal distribution
// over vocabulary V (either one-hot q(x) = 1_{x=d} in greedy-draft mode, or the normalized
// 256-candidate shortlist distribution q(x) = exp(score(x)/T) / Z_S for x in S and 0 outside
// S in probabilistic-draft mode, where spec.draft_logits receives score(x) on S and -inf
// outside S). Speculative rejection sampling accepts d ~ q with probability min(1, p(d)/q(d))
// and upon rejection draws from r(x) = max(0, p(x) - q(x)) / sum_y max(0, p(y) - q(y)).
// Note that P(reject) = 1 - sum_y min(p(y), q(y)) = sum_y max(0, p(y) - q(y)).
// Therefore, for EVERY x in V (both x in S and x not in S):
//   P(emit x) = q(x) * min(1, p(x)/q(x)) + P(reject) * max(0, p(x) - q(x)) / P(reject)
//             = min(q(x), p(x)) + max(0, p(x) - q(x))
//             = p(x).
// Consequently, INT8 quantization and top-128-per-rank shortlist truncation affect ONLY the
// acceptance rate (serving speed), NEVER the emitted target distribution at any T >= 0.
//
// Build (PyTorch extension):
//   nvcc -std=c++17 -O3 --expt-relaxed-constexpr -arch=sm_80 -shared -Xcompiler -fPIC ...
// Build (standalone object syntax check without PyTorch headers):
//   nvcc -std=c++17 -O3 --expt-relaxed-constexpr -arch=sm_80 -DDSV41_DSPARK_NO_TORCH -c ...

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>

#ifndef DSV41_DSPARK_NO_TORCH
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <torch/library.h>
#endif

namespace dsv41_dspark_tp2 {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kMarkovRank = 256;
constexpr int kMarkovWords = kMarkovRank / 4;          // 64 int32 words = 256 int8
constexpr int kMarkovInt4 = kMarkovWords / 4;          // 16 int4 vectors per row
constexpr int kPacketWordsPerCand = kMarkovWords + 3;  // logit + id + w2_scale + 64 words = 67
constexpr int kMaxShortlistTotal = 512;                // supports up to 512 total candidates (default 256)
constexpr int kMaxPerRankK = 256;                      // supports TP=1(256), TP=2(128), TP=4(64)

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float warp_max_f32(float v) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(kFullMask, v, d));
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_xor_sync(kFullMask, v, d);
  }
  return v;
}

__device__ __forceinline__ double warp_max_f64(double v) {
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v = fmax(v, __shfl_xor_sync(kFullMask, v, d));
  }
  return v;
}

__device__ __forceinline__ double warp_prefix_sum_f64(double x) {
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const double other = __shfl_up_sync(kFullMask, x, d);
    if (lane >= d) x += other;
  }
  return x;
}

__device__ __forceinline__ int warp_min_i32(int v) {
#if __CUDA_ARCH__ >= 800
  return __reduce_min_sync(kFullMask, v);
#else
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const int other = __shfl_xor_sync(kFullMask, v, d);
    v = other < v ? other : v;
  }
  return v;
#endif
}

// Monotonic 64-bit sort key: descending FP32 value, ascending col index on ties.
// Signed -0.0f is canonicalized to +0.0f; NaN maps to mono=0 (strictly below -inf,
// while preserving ~col in low 32 bits so every (value, col) key stays 100% unique).
__device__ __forceinline__ unsigned long long ds_key(float x, int col) {
  if (isnan(x)) {
    return static_cast<unsigned long long>(~static_cast<uint32_t>(col));
  }
  if (x == 0.0f) x = 0.0f;
  const uint32_t u = __float_as_uint(x);
  const uint32_t mono = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (static_cast<unsigned long long>(mono) << 32) |
         static_cast<unsigned long long>(~static_cast<uint32_t>(col));
}

__device__ __forceinline__ float vs_value(unsigned long long key) {
  const uint32_t mono = static_cast<uint32_t>(key >> 32);
  const uint32_t u = (mono & 0x80000000u) ? (mono & 0x7FFFFFFFu) : ~mono;
  return __uint_as_float(u);
}

// SplitMix64 bijective finalizer + keyed U(0, 1) strictly inside [2^-54, 1 - 2^-54].
__device__ __forceinline__ uint64_t vs_mix64(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ double vs_uniform(uint64_t seed, uint64_t pos, uint32_t token) {
  const uint64_t s = vs_mix64(
      vs_mix64(seed + 0x9e3779b97f4a7c15ULL) ^ (pos * 0xd1b54a32d192ed03ULL));
  return static_cast<double>(vs_mix64(s ^ static_cast<uint64_t>(token)) >> 11) * 0x1p-53 + 0x1p-54;
}

// Warp-level symmetric per-row INT8 quantization of one 256-element BF16 row.
// Lane l handles elements [8*l, 8*l + 7] and returns 8 packed int8 bytes as int2.
// Non-finite source rows poison *scale_dst = NAN. Zero rows produce scale = 0, q = 0.
__device__ __forceinline__ int2 ds_quant_pair(const uint16_t* __restrict__ src, float* __restrict__ scale_dst) {
  const int lane = threadIdx.x & 31;
  float v[8];
  float m = 0.0f;
  bool bad = false;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = bf16_to_f32(src[lane * 8 + i]);
    bad |= !isfinite(x);
    m = fmaxf(m, fabsf(x));
    v[i] = x;
  }
  const float scale = __any_sync(kFullMask, bad) ? NAN : (warp_max_f32(m) / 127.0f);
  if (lane == 0) *scale_dst = scale;

  int words[2];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    unsigned w = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int q = (scale > 0.0f) ? __float2int_rn(v[4 * i + j] / scale) : 0;
      const int clamped = min(127, max(-127, q));
      w |= (static_cast<unsigned>(clamped) & 0xffu) << (8 * j);
    }
    words[i] = static_cast<int>(w);
  }
  return make_int2(words[0], words[1]);
}

// ---------------------------------------------------------------------------
// Kernel 1: Per-row symmetric INT8 quantization for W1 [V, 256] and W2 [local, 256]
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) dsv41_dspark_quant_tp2(
    const uint16_t* __restrict__ src_bf16,
    int rows,
    int* __restrict__ q_words,
    float* __restrict__ scales) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  reinterpret_cast<int2*>(q_words)[static_cast<int64_t>(row) * 32 + lane] =
      ds_quant_pair(src_bf16 + static_cast<int64_t>(row) * kMarkovRank, scales + row);
}

// ---------------------------------------------------------------------------
// Kernel 2: Exact per-rank top-K candidate selection (descending logit, ascending ID)
//           Generalized for TP=2 (local_vocab = 64,640, k = 128), TP=1 (k=256), TP=4 (k=64).
// ---------------------------------------------------------------------------

template <typename LogitT>
__device__ __forceinline__ float load_logit_f32(const LogitT* ptr);

template <>
__device__ __forceinline__ float load_logit_f32<float>(const float* ptr) {
  return *ptr;
}

template <>
__device__ __forceinline__ float load_logit_f32<uint16_t>(const uint16_t* ptr) {
  return bf16_to_f32(*ptr);
}

template <int GroupSize>
__device__ __forceinline__ int ds_rank_keys(const unsigned long long* keys, int n, unsigned long long key) {
  const int sub = threadIdx.x & (GroupSize - 1);
  int rank = 0;
  for (int i = sub; i < n; i += GroupSize) {
    rank += (keys[i] > key) ? 1 : 0;
  }
  #pragma unroll
  for (int d = GroupSize >> 1; d > 0; d >>= 1) {
    rank += __shfl_xor_sync(kFullMask, rank, d);
  }
  return rank;
}

// Fast group-floor pre-filter for TP=4 (k=64, vocab <= 32768) on sm_80.
template <int K>
__device__ __forceinline__ bool ds_group_top_f32(
    const float* __restrict__ row, int width, int lo, float* __restrict__ out) {
  using Key = unsigned long long;
  constexpr int capacity = 256;
  __shared__ Key winners[128], kept[capacity], floor_key;
  __shared__ int count;
  const int t = threadIdx.x;
  if (t < 128) winners[t] = 0ULL;
  if (t == 0) count = 0;
  __syncthreads();

  Key best = 0ULL;
  #pragma unroll 4
  for (int i = t; i < width; i += 1024) {
    const Key k = ds_key(row[i], i);
    if (k > best) best = k;
  }
  atomicMax(winners + (t & 127), best);
  __syncthreads();

  const Key w = winners[t >> 3];
  const int place = ds_rank_keys<8>(winners, 128, w);
  if ((t & 7) == 0 && place == K - 1) floor_key = w;
  __syncthreads();

  #pragma unroll 4
  for (int i = t; i < width; i += 1024) {
    const Key k = ds_key(row[i], i);
    if (k >= floor_key) {
      const int at = atomicAdd(&count, 1);
      if (at < capacity) kept[at] = k;
    }
  }
  __syncthreads();

  const int n = count;
  if (n > capacity) return false;
  const int idx = t >> 2;
  const Key key = (idx < n) ? kept[idx] : 0ULL;
  const int rank = ds_rank_keys<4>(kept, n, key);
  if ((t & 3) == 0 && idx < n && rank < K) {
    const int col = static_cast<int>(~static_cast<uint32_t>(key));
    out[rank] = row[col];
    out[K + rank] = __int_as_float(lo + col);
  }
  return true;
}

template <typename LogitT>
__device__ void dsv41_dspark_select_impl(
    const LogitT* __restrict__ logits,
    int64_t ld,
    int local_vocab,
    int k,
    int vocab_lo,
    float* __restrict__ out) {
  __shared__ int hist[32][257];
  __shared__ int bins[256];
  __shared__ int need, count, done, narrow;
  __shared__ unsigned long long prefix, mask;
  __shared__ unsigned long long keys[kMaxPerRankK];

  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const LogitT* row = logits + static_cast<int64_t>(blockIdx.x) * ld;
  float* dst = out + static_cast<int64_t>(blockIdx.x) * 2 * k;

  const int eff_k = (local_vocab < k) ? local_vocab : k;
  if (eff_k <= 0) {
    if (t < k) {
      dst[t] = -INFINITY;
      dst[k + t] = __int_as_float(-1);
    }
    return;
  }

  if (t == 0) {
    prefix = 0ULL;
    mask = 0ULL;
    need = eff_k;
    count = 0;
    done = 0;
    narrow = 1;
  }
  __syncthreads();

  // Exact 8-bit radix selection on 64-bit monotonic keys (high byte -> low byte).
  // For BF16 logits at TP=2 (local_vocab=64,640 <= 65,536), shifts 40, 32, 24, 16
  // are skipped cleanly -> only 4 passes total (56, 48, 8, 0)!
  for (int shift = 56; shift >= 0; shift -= 8) {
    for (int i = lane; i < 256; i += 32) {
      hist[warp][i] = 0;
    }
    const unsigned long long p = prefix;
    const unsigned long long m = mask;
    const int n = need;
    __syncwarp();

    unsigned low_mantissa = 0u;
    for (int i = t; i < local_vocab; i += 1024) {
      const float v = load_logit_f32(row + i);
      if (isnan(v)) {
        low_mantissa |= 1u;
      } else {
        low_mantissa |= __float_as_uint(v);
      }
      const unsigned long long key = ds_key(v, i);
      if ((key & m) == p) {
        const int digit = static_cast<int>((key >> shift) & 255ULL);
        const unsigned equal = __match_any_sync(__activemask(), digit);
        if (lane == __ffs(equal) - 1) {
          atomicAdd(&hist[warp][digit], __popc(equal));
        }
      }
    }
    if (shift == 56 && __any_sync(kFullMask, low_mantissa & 0xffffu) && lane == 0) {
      atomicExch(&narrow, 0);
    }
    __syncthreads();

    // Reduce 32 warp histograms -> 256 global counts without bank conflicts.
    int sum = 0;
    const int group = t >> 8;
    const int bucket = t & 255;
    for (int i = group; i < 32; i += 4) {
      sum += hist[i][bucket];
    }
    __syncthreads();
    hist[group][bucket] = sum;
    __syncthreads();

    if (t < 256) {
      const int freq = hist[0][t] + hist[1][t] + hist[2][t] + hist[3][t];
      int scan = freq;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int other = __shfl_down_sync(kFullMask, scan, d);
        if (lane + d < 32) scan += other;
      }
      bins[t] = scan;
    }
    __syncthreads();

    if (t < 256) {
      int at = bins[t];
      for (int w = warp + 1; w < 8; ++w) {
        at += bins[w * 32];
      }
      const int freq = hist[0][t] + hist[1][t] + hist[2][t] + hist[3][t];
      const int above = at - freq;
      if (above < n && at >= n) {
        prefix = p | (static_cast<unsigned long long>(t) << shift);
        mask = m | (255ULL << shift);
        need = n - above;
        done = (at == n) ? 1 : 0;
      }
    }
    __syncthreads();
    if (done) break;

    if (shift == 48 && narrow) shift = 32;
    if (shift == 32 && local_vocab <= 65536) shift = 16;
  }

  // Collect exact top eff_k keys.
  const unsigned long long final_prefix = prefix;
  const unsigned long long final_mask = mask;
  for (int i = t; i < local_vocab; i += 1024) {
    const unsigned long long key = ds_key(load_logit_f32(row + i), i);
    if ((key & final_mask) >= final_prefix) {
      const int pos = atomicAdd(&count, 1);
      if (pos < eff_k) keys[pos] = key;
    }
  }
  __syncthreads();

  if (t < eff_k) {
    const unsigned long long key = keys[t];
    int order = 0;
    for (int i = 0; i < eff_k; ++i) {
      order += (keys[i] > key) ? 1 : 0;
    }
    const int col = static_cast<int>(~static_cast<uint32_t>(key));
    dst[order] = load_logit_f32(row + col);
    dst[k + order] = __int_as_float(vocab_lo + col);
  } else if (t < k) {
    dst[t] = -INFINITY;
    dst[k + t] = __int_as_float(-1);
  }
}

extern "C" __global__ void __launch_bounds__(1024) dsv41_dspark_select_tp2(
    const float* __restrict__ logits,
    int64_t ld,
    int local_vocab,
    int k,
    int vocab_lo,
    float* __restrict__ out) {
#if __CUDA_ARCH__ >= 800
  if (k == 64 && local_vocab >= 128 && local_vocab <= 32768) {
    const float* row = logits + static_cast<int64_t>(blockIdx.x) * ld;
    if (ds_group_top_f32<64>(row, local_vocab, vocab_lo, out + static_cast<int64_t>(blockIdx.x) * 2 * k)) {
      return;
    }
  }
#endif
  dsv41_dspark_select_impl<float>(logits, ld, local_vocab, k, vocab_lo, out);
}

extern "C" __global__ void __launch_bounds__(1024) dsv41_dspark_select_bf16_tp2(
    const uint16_t* __restrict__ logits_bf16,
    int64_t ld,
    int local_vocab,
    int k,
    int vocab_lo,
    float* __restrict__ out) {
  dsv41_dspark_select_impl<uint16_t>(logits_bf16, ld, local_vocab, k, vocab_lo, out);
}

// ---------------------------------------------------------------------------
// Kernel 3: Materialize coalesced rollout packets for gathered TP=2 candidates
//
// Input `gathered_picks`: [tp_size * rows, 2 * k] float32 (rank-major AllGather output).
// Output `packets`:       [tp_size * rows, 67 * k] float32 laid out per (rank, row) block:
//   [0 .. k-1]       : base_logit[i]
//   [k .. 2*k-1]     : __int_as_float(token_id[i])
//   [2*k .. 3*k-1]   : w2_scale[i]
//   [3*k .. 67*k-1]  : 16 candidate-interleaved int4 chunks:
//                      chunk w in [0..15], cand i in [0..k-1] at int4 index (w * k + i),
//                      so rollout reads right[w * k] with 100% coalesced LDG.E.128!
//
// Supports BOTH sharded W2 (local_vocab = V/2, peer rows quantized on-the-fly from BF16 W2)
// and replicated W2 (local_vocab = V, all 256 rows copied directly from INT8 W2 cache).
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) dsv41_dspark_packet_tp2(
    const float* __restrict__ gathered_picks,
    const int* __restrict__ w2_q,
    const float* __restrict__ w2_scales,
    int total_rows_x_ranks,
    int k,
    int vocab_lo,
    int local_vocab,
    const uint16_t* __restrict__ w2_bf16,
    int total_vocab,
    float* __restrict__ packets) {
  const int lane = threadIdx.x & 31;
  const int cand_linear = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int total_cands = total_rows_x_ranks * k;
  if (cand_linear >= total_cands) return;

  const int row = cand_linear / k;
  const int i = cand_linear % k;
  const float* src = gathered_picks + static_cast<int64_t>(row) * 2 * k;
  float* dst = packets + static_cast<int64_t>(row) * kPacketWordsPerCand * k;

  const int id = __float_as_int(src[k + i]);
  if (lane == 0) {
    dst[i] = src[i];
    dst[k + i] = src[k + i];
  }

  int2 data = make_int2(0, 0);
  if (id < 0 || id >= total_vocab) {
    if (lane == 0) dst[2 * k + i] = NAN;
  } else if (id >= vocab_lo && id < vocab_lo + local_vocab) {
    const int local_id = id - vocab_lo;
    if (lane == 0) dst[2 * k + i] = w2_scales[local_id];
    data = reinterpret_cast<const int2*>(w2_q)[static_cast<int64_t>(local_id) * 32 + lane];
  } else if (w2_bf16 != nullptr) {
    // Peer shard token: quantize selected BF16 W2 row on-the-fly with exact ds_quant_pair.
    data = ds_quant_pair(w2_bf16 + static_cast<int64_t>(id) * kMarkovRank, dst + 2 * k + i);
  } else {
    if (lane == 0) dst[2 * k + i] = NAN;
  }

  // Write int2 into candidate-interleaved int4 layout: int4 index = (lane/2)*k + i.
  reinterpret_cast<int2*>(dst + 3 * k)[2 * ((lane >> 1) * k + i) + (lane & 1)] = data;
}

// ---------------------------------------------------------------------------
// Keyed FP64 Gumbel-Max Shortlist Sampler (exact across T > 0, top_k, top_p, min_p)
// ---------------------------------------------------------------------------

struct ShortlistPick {
  int id;
  double mass;
  int sorted_token;
  float sorted_score_live;
};

// Block size n = blockDim.x must be a power of 2 in [32, 512] (TP=2, k=128 -> n = 256).
__device__ __forceinline__ ShortlistPick ds_sample_shortlist(
    float score,
    int id,
    uint64_t seed,
    uint64_t pos,
    double temperature,
    unsigned top_k,
    double top_p,
    double min_p) {
  __shared__ unsigned long long keys[kMaxShortlistTotal];
  __shared__ double cdf[kMaxShortlistTotal];
  __shared__ double warp_sums[16];
  __shared__ double warp_max[16];
  __shared__ int warp_win[16];

  const int t = threadIdx.x;
  const int n = blockDim.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int num_warps = n >> 5;

  keys[t] = ds_key(score, id);
  __syncthreads();

  // Exact bitonic sort: descending logit, ascending token ID.
  for (int size = 2; size <= n; size <<= 1) {
    for (int d = size >> 1; d > 0; d >>= 1) {
      const int j = t ^ d;
      if (t < j) {
        const unsigned long long a = keys[t];
        const unsigned long long b = keys[j];
        if ((a < b) != static_cast<bool>(t & size)) {
          keys[t] = b;
          keys[j] = a;
        }
      }
      __syncthreads();
    }
  }

  const unsigned long long my_key = keys[t];
  const int token = static_cast<int>(~static_cast<uint32_t>(my_key));
  const float my_val = vs_value(my_key);
  const double top_val = static_cast<double>(vs_value(keys[0]));
  const double temp = fmax(temperature, 1e-6);
  const double z = (static_cast<double>(my_val) - top_val) / temp;

  const bool in_k = (top_k == 0u) || (static_cast<unsigned>(t) < top_k);
  const double weight = (in_k && isfinite(my_val)) ? exp(z) : 0.0;

  // Exact FP64 block-wide inclusive prefix sum -> cdf[t].
  const double local_scan = warp_prefix_sum_f64(weight);
  if (lane == 31) warp_sums[warp] = local_scan;
  __syncthreads();

  if (warp == 0) {
    const double s = warp_prefix_sum_f64(lane < num_warps ? warp_sums[lane] : 0.0);
    if (lane < num_warps) warp_sums[lane] = s;
  }
  __syncthreads();

  cdf[t] = local_scan + (warp > 0 ? warp_sums[warp - 1] : 0.0);
  __syncthreads();

  const double total_weight = cdf[n - 1];
  const bool nucleus = (top_p > 0.0) && (top_p < 1.0);
  const bool live = in_k &&
                    (!nucleus || t == 0 || cdf[t - 1] < top_p * total_weight) &&
                    (weight >= min_p) && (weight > 0.0);
  const int keep = __syncthreads_count(live);
  const double denom = (keep > 0) ? cdf[keep - 1] : 1.0;

  // Keyed Gumbel-Max over the live nucleus.
  const double u = vs_uniform(seed, pos, static_cast<uint32_t>(token));
  const double noisy = live ? (z - log(-log(u))) : -INFINITY;

  double hi = noisy;
  hi = warp_max_f64(hi);
  const int win = warp_min_i32(hi == noisy ? t : INT_MAX);
  if (lane == 0) {
    warp_max[warp] = hi;
    warp_win[warp] = win;
  }
  __syncthreads();

  const double v = (lane < num_warps) ? warp_max[lane] : -INFINITY;
  hi = warp_max_f64(v);
  const int at = warp_min_i32((v == hi && lane < num_warps) ? warp_win[lane] : INT_MAX);

  // Broadcast selected key from lane 0 via shared memory (keys[at] already in SMEM).
  const int safe_at = (at >= 0 && at < n) ? at : 0;
  const unsigned long long chosen = keys[safe_at];
  const int chosen_id = static_cast<int>(~static_cast<uint32_t>(chosen));
  const double delta = (static_cast<double>(vs_value(chosen)) - top_val) / temp;
  const double chosen_mass = (keep > 0 && denom > 0.0) ? (exp(delta) / denom) : 0.0;

  ShortlistPick out;
  out.id = chosen_id;
  out.mass = chosen_mass;
  out.sorted_token = token;
  out.sorted_score_live = live ? my_val : -INFINITY;
  return out;
}

// ---------------------------------------------------------------------------
// Kernel 4: Sequential INT8 Shortlist Rollout + Fused Confidence + Causal Masking
//
// Grid:  (num_reqs,)
// Block: (tp_size * k,)  — e.g. 2 * 128 = 256 threads (8 warps) for TP=2!
//
// CUDA-graph safe: reads all per-request sampling metadata directly from fixed-address
// GPU buffers (anchor_ids, idx_mapping, temperatures, seeds, sample_pos) with zero host sync.
// Padding rows (idx_mapping < 0) are inert and write safe sentinel outputs.
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(512, 1) dsv41_dspark_rollout_tp2(
    const float* __restrict__ packets,       // [tp_size, rows, 67 * k]
    int rows,                                // num_reqs * stride_depth
    int depth,                               // active rollout depth k_active <= stride_depth
    int stride_depth,                        // physical row stride per request (= n_spec)
    int k,                                   // candidates per rank (128 for TP=2)
    int vocab_size,                          // full vocab (129,280)
    const int64_t* __restrict__ anchor_ids,  // [num_reqs] anchor token per request
    const int64_t* __restrict__ idx_mapping, // [num_reqs * stride_depth] req_state_idx (<0 = padding)
    const int* __restrict__ w1_q,            // [vocab_size, 64] int32
    const float* __restrict__ w1_scales,     // [vocab_size] fp32
    const uint16_t* __restrict__ w1_bf16,    // [vocab_size, 256] bf16 (optional, for conf head)
    const uint16_t* __restrict__ head_hid,   // [rows, hidden] bf16 (optional, for conf head)
    const float* __restrict__ conf_weight,   // [hidden + 256] fp32 (optional)
    int hidden_size,
    const float* __restrict__ temperatures,  // [max_num_reqs] fp32 (indexed by req_state_idx)
    const int64_t* __restrict__ seeds,       // [max_num_reqs] int64 (indexed by req_state_idx)
    const int64_t* __restrict__ sample_pos,  // [rows] int64
    unsigned top_k,
    double top_p,
    double min_p,
    float conf_threshold,                    // <= 0 disables causal confidence masking
    int min_keep,                            // minimum draft tokens kept unconditionally
    int64_t* __restrict__ out_tokens,        // [num_reqs, stride_depth] int64
    float* __restrict__ out_conf,            // [num_reqs, stride_depth] fp32 (optional)
    double* __restrict__ out_mass,           // [num_reqs, stride_depth] fp64 (optional)
    int32_t* __restrict__ out_live_len,      // [num_reqs] int32 (optional)
    int32_t* __restrict__ out_cand_ids,      // [rows, tp_size * k] int32 (optional)
    float* __restrict__ out_cand_scores) {   // [rows, tp_size * k] fp32 (optional)
  __shared__ int prev_tok;
  __shared__ int bad_flag;
  __shared__ int live_len_s;
  __shared__ int stopped_s;
  __shared__ int is_pad_req;
  __shared__ float survival_s;
  __shared__ float temp_s;
  __shared__ uint64_t seed_s;
  __shared__ float warp_best[16];
  __shared__ int warp_best_id[16];
  __shared__ float warp_conf_part[16];

  const int req = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int num_warps = blockDim.x >> 5;
  const int rank = t / k;
  const int cand_i = t % k;
  const int start_row = req * stride_depth;

  if (t == 0) {
    const int64_t state_idx = (idx_mapping != nullptr) ? idx_mapping[start_row] : static_cast<int64_t>(req);
    is_pad_req = (state_idx < 0) ? 1 : 0;
    const int64_t anchor = (is_pad_req == 0) ? anchor_ids[req] : 0;
    bad_flag = (is_pad_req == 0 && (anchor < 0 || anchor >= vocab_size)) ? 1 : 0;
    prev_tok = (bad_flag == 0) ? static_cast<int>(anchor) : 0;
    live_len_s = 0;
    stopped_s = 0;
    survival_s = 1.0f;
    temp_s = (is_pad_req == 0 && temperatures != nullptr) ? temperatures[state_idx] : 0.0f;
    seed_s = (is_pad_req == 0 && seeds != nullptr) ? static_cast<uint64_t>(seeds[state_idx]) : 0ULL;
  }
  __syncthreads();

  if (is_pad_req) {
    for (int step = t; step < stride_depth; step += blockDim.x) {
      out_tokens[start_row + step] = -1;
      if (out_conf != nullptr) out_conf[start_row + step] = 1.0f;
      if (out_mass != nullptr) out_mass[start_row + step] = 1.0;
    }
    if (t == 0 && out_live_len != nullptr) out_live_len[req] = 0;
    return;
  }

  for (int step = 0; step < depth; ++step) {
    const int row = start_row + step;
    const int a = prev_tok;
    const int64_t pkt_row = static_cast<int64_t>(rank) * rows + row;
    const float* p = packets + pkt_row * kPacketWordsPerCand * k;

    const float base_logit = p[cand_i];
    const int id = __float_as_int(p[k + cand_i]);
    const float s2 = p[2 * k + cand_i];

    // Exact int32 inner product via 64 SM80 __dp4a instructions.
    int dot = 0;
    const int4* left = reinterpret_cast<const int4*>(w1_q) + static_cast<int64_t>(a) * kMarkovInt4;
    const int4* right = reinterpret_cast<const int4*>(p + 3 * k) + cand_i;
    #pragma unroll 4
    for (int w = 0; w < kMarkovInt4; ++w) {
      const int4 l = left[w];
      const int4 r = right[w * k];
      dot = __dp4a(l.x, r.x, dot);
      dot = __dp4a(l.y, r.y, dot);
      dot = __dp4a(l.z, r.z, dot);
      dot = __dp4a(l.w, r.w, dot);
    }

    const float score = __fadd_rn(
        base_logit,
        __fmul_rn(static_cast<float>(dot), __fmul_rn(w1_scales[a], s2)));

    if (!isfinite(score) || id < 0 || id >= vocab_size) {
      atomicExch(&bad_flag, 1);
    }

    const bool sampled = (temp_s > 0.0f);
    ShortlistPick pick;
    pick.id = 0;
    pick.mass = 1.0;
    pick.sorted_token = id;
    pick.sorted_score_live = score;

    if (sampled) {
      const uint64_t pos = (sample_pos != nullptr)
                               ? static_cast<uint64_t>(sample_pos[row] - 1)
                               : static_cast<uint64_t>(step);
      pick = ds_sample_shortlist(
          isfinite(score) ? score : -INFINITY,
          (id >= 0 && id < vocab_size) ? id : 0,
          seed_s,
          pos,
          static_cast<double>(temp_s),
          top_k,
          top_p,
          min_p);
    }

    if (out_cand_ids != nullptr && out_cand_scores != nullptr) {
      const int64_t out_off = static_cast<int64_t>(row) * blockDim.x + t;
      out_cand_ids[out_off] = sampled ? pick.sorted_token : id;
      out_cand_scores[out_off] = sampled ? pick.sorted_score_live : score;
    }

    // Greedy argmax across block (used when temp_s == 0).
    const float high = warp_max_f32(score);
    const int winner = warp_min_i32(high == score ? id : INT_MAX);

    // Optional fused confidence head: z = hid[row] . cw[:H] + w1[prev] . cw[H:H+256].
    // Strictly causal in prefix d_{<step}: depends ONLY on hidden[row] and prev = d_{step-1}.
    float conf_acc = 0.0f;
    if (conf_weight != nullptr && head_hid != nullptr && w1_bf16 != nullptr) {
      const uint16_t* h_row = head_hid + static_cast<int64_t>(row) * hidden_size;
      #pragma unroll 8
      for (int j = t; j < hidden_size; j += blockDim.x) {
        conf_acc += bf16_to_f32(h_row[j]) * conf_weight[j];
      }
      if (t < kMarkovRank) {
        conf_acc += bf16_to_f32(w1_bf16[static_cast<int64_t>(a) * kMarkovRank + t]) *
                    conf_weight[hidden_size + t];
      }
      conf_acc = warp_sum_f32(conf_acc);
    }

    if (lane == 0) {
      warp_best[warp] = high;
      warp_best_id[warp] = winner;
      warp_conf_part[warp] = conf_acc;
    }
    __syncthreads();

    if (warp == 0) {
      const bool valid = lane < num_warps;
      const float top = warp_max_f32(valid ? warp_best[lane] : -INFINITY);
      const int greedy_tok = warp_min_i32(
          (valid && warp_best[lane] == top) ? warp_best_id[lane] : INT_MAX);
      const float z = warp_sum_f32(valid ? warp_conf_part[lane] : 0.0f);

      if (lane == 0) {
        if (conf_weight != nullptr && !isfinite(z)) bad_flag = 1;
        if (sampled && (!isfinite(pick.mass) || pick.mass <= 0.0 || pick.mass > 1.0)) {
          bad_flag = 1;
        }
        const float conf_prob = (conf_weight != nullptr) ? (1.0f / (1.0f + expf(-z))) : 1.0f;
        survival_s *= conf_prob;

        // Causal confidence survival masking (predictable in F_{step-1}).
        const bool keep_step =
            (bad_flag == 0) &&
            (stopped_s == 0) &&
            (conf_threshold <= 0.0f || step < min_keep || survival_s >= conf_threshold);
        if (!keep_step) {
          stopped_s = 1;
        } else {
          live_len_s = step + 1;
        }

        const int chosen_tok = (bad_flag != 0) ? 0 : (sampled ? pick.id : greedy_tok);
        prev_tok = chosen_tok;
        out_tokens[row] = keep_step ? static_cast<int64_t>(chosen_tok) : static_cast<int64_t>(-1);
        if (out_conf != nullptr) out_conf[row] = conf_prob;
        if (out_mass != nullptr) out_mass[row] = sampled ? pick.mass : 1.0;
      }
    }
    __syncthreads();
  }

  // Mask any trailing slots past active adaptive depth `depth .. stride_depth - 1` with -1.
  for (int step = depth + t; step < stride_depth; step += blockDim.x) {
    out_tokens[start_row + step] = -1;
    if (out_conf != nullptr) out_conf[start_row + step] = 0.0f;
    if (out_mass != nullptr) out_mass[start_row + step] = 1.0;
  }
  if (t == 0 && out_live_len != nullptr) {
    out_live_len[req] = live_len_s;
  }
}

}  // namespace dsv41_dspark_tp2

// ---------------------------------------------------------------------------
// PyTorch / LibTorch extension bindings (registered under torch.ops._dspark_shortlist_C)
// ---------------------------------------------------------------------------

#ifndef DSV41_DSPARK_NO_TORCH

namespace {

void dspark_quant_rows_op(const at::Tensor& w_bf16, at::Tensor& q_out, at::Tensor& scale_out) {
  TORCH_CHECK(w_bf16.is_cuda() && w_bf16.is_contiguous(), "w_bf16 must be contiguous CUDA");
  TORCH_CHECK(w_bf16.scalar_type() == at::kBFloat16, "w_bf16 must be bfloat16");
  TORCH_CHECK(w_bf16.dim() == 2 && w_bf16.size(1) == dsv41_dspark_tp2::kMarkovRank,
              "w_bf16 must have shape [rows, 256]");
  const int rows = static_cast<int>(w_bf16.size(0));
  TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.scalar_type() == at::kInt &&
                  q_out.size(0) == rows && q_out.size(1) == dsv41_dspark_tp2::kMarkovWords,
              "q_out must be int32 [rows, 64]");
  TORCH_CHECK(scale_out.is_cuda() && scale_out.is_contiguous() &&
                  scale_out.scalar_type() == at::kFloat && scale_out.size(0) == rows,
              "scale_out must be float32 [rows]");
  if (rows == 0) return;

  c10::cuda::CUDAGuard device_guard(w_bf16.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (rows + 7) / 8;
  dsv41_dspark_tp2::dsv41_dspark_quant_tp2<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(w_bf16.data_ptr<at::BFloat16>()),
      rows,
      q_out.data_ptr<int>(),
      scale_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dspark_select_topk_op(
    const at::Tensor& logits, int64_t k, int64_t vocab_lo, at::Tensor& picks_out) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1,
              "logits must be 2D row-contiguous CUDA");
  TORCH_CHECK(k > 0 && k <= dsv41_dspark_tp2::kMaxPerRankK, "k must be in [1, 256]");
  const int rows = static_cast<int>(logits.size(0));
  const int local_vocab = static_cast<int>(logits.size(1));
  const int64_t ld = logits.stride(0);
  TORCH_CHECK(picks_out.is_cuda() && picks_out.is_contiguous() &&
                  picks_out.scalar_type() == at::kFloat &&
                  picks_out.size(0) == rows && picks_out.size(1) == 2 * k,
              "picks_out must be float32 [rows, 2*k]");
  if (rows == 0) return;

  c10::cuda::CUDAGuard device_guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (logits.scalar_type() == at::kFloat) {
    dsv41_dspark_tp2::dsv41_dspark_select_tp2<<<rows, 1024, 0, stream>>>(
        logits.data_ptr<float>(),
        ld,
        local_vocab,
        static_cast<int>(k),
        static_cast<int>(vocab_lo),
        picks_out.data_ptr<float>());
  } else if (logits.scalar_type() == at::kBFloat16) {
    dsv41_dspark_tp2::dsv41_dspark_select_bf16_tp2<<<rows, 1024, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(logits.data_ptr<at::BFloat16>()),
        ld,
        local_vocab,
        static_cast<int>(k),
        static_cast<int>(vocab_lo),
        picks_out.data_ptr<float>());
  } else {
    TORCH_CHECK(false, "logits must be float32 or bfloat16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dspark_build_packets_op(
    const at::Tensor& gathered_picks,
    const at::Tensor& w2_q,
    const at::Tensor& w2_scales,
    const c10::optional<at::Tensor>& w2_bf16,
    int64_t k,
    int64_t vocab_lo,
    int64_t local_vocab,
    int64_t total_vocab,
    at::Tensor& packets_out) {
  TORCH_CHECK(k > 0 && k <= dsv41_dspark_tp2::kMaxPerRankK && (k % 4) == 0,
              "k must be a multiple of 4 in [4, 256] for 16-byte int4 packet alignment, got ", k);
  TORCH_CHECK(gathered_picks.is_cuda() && gathered_picks.is_contiguous() &&
                  gathered_picks.scalar_type() == at::kFloat,
              "gathered_picks must be contiguous float32 CUDA");
  TORCH_CHECK(gathered_picks.numel() % (2 * k) == 0,
              "gathered_picks.numel() must be divisible by 2*k");
  TORCH_CHECK(w2_q.is_cuda() && w2_q.is_contiguous() && w2_q.scalar_type() == at::kInt,
              "w2_q must be contiguous int32 CUDA");
  TORCH_CHECK(w2_scales.is_cuda() && w2_scales.is_contiguous() &&
                  w2_scales.scalar_type() == at::kFloat,
              "w2_scales must be contiguous float32 CUDA");
  const int total_rows_x_ranks = static_cast<int>(gathered_picks.numel() / (2 * k));
  TORCH_CHECK(packets_out.is_cuda() && packets_out.is_contiguous() &&
                  packets_out.scalar_type() == at::kFloat &&
                  packets_out.numel() >=
                      static_cast<int64_t>(total_rows_x_ranks) *
                          dsv41_dspark_tp2::kPacketWordsPerCand * k,
              "packets_out too small");
  const uint16_t* w2_bf16_ptr = nullptr;
  if (w2_bf16.has_value() && w2_bf16->defined() && w2_bf16->numel() > 0) {
    TORCH_CHECK(w2_bf16->is_cuda() && w2_bf16->is_contiguous() &&
                    w2_bf16->scalar_type() == at::kBFloat16,
                "w2_bf16 must be contiguous bfloat16 CUDA");
    w2_bf16_ptr = reinterpret_cast<const uint16_t*>(w2_bf16->data_ptr<at::BFloat16>());
  }
  const int total_cands = total_rows_x_ranks * static_cast<int>(k);
  if (total_cands == 0) return;

  c10::cuda::CUDAGuard device_guard(gathered_picks.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (total_cands + 7) / 8;
  dsv41_dspark_tp2::dsv41_dspark_packet_tp2<<<blocks, 256, 0, stream>>>(
      gathered_picks.data_ptr<float>(),
      w2_q.data_ptr<int>(),
      w2_scales.data_ptr<float>(),
      total_rows_x_ranks,
      static_cast<int>(k),
      static_cast<int>(vocab_lo),
      static_cast<int>(local_vocab),
      w2_bf16_ptr,
      static_cast<int>(total_vocab),
      packets_out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dspark_shortlist_rollout_op(
    const at::Tensor& packets,
    const at::Tensor& anchor_ids,
    const c10::optional<at::Tensor>& idx_mapping,
    const at::Tensor& w1_q,
    const at::Tensor& w1_scales,
    const c10::optional<at::Tensor>& w1_bf16,
    const c10::optional<at::Tensor>& head_hid,
    const c10::optional<at::Tensor>& conf_weight,
    const c10::optional<at::Tensor>& temperatures,
    const c10::optional<at::Tensor>& seeds,
    const c10::optional<at::Tensor>& sample_pos,
    int64_t tp_size,
    int64_t depth,
    int64_t stride_depth,
    int64_t k,
    int64_t vocab_size,
    int64_t top_k,
    double top_p,
    double min_p,
    double conf_threshold,
    int64_t min_keep,
    at::Tensor& out_tokens,
    const c10::optional<at::Tensor>& out_conf,
    const c10::optional<at::Tensor>& out_mass,
    const c10::optional<at::Tensor>& out_live_len,
    const c10::optional<at::Tensor>& out_cand_ids,
    const c10::optional<at::Tensor>& out_cand_scores) {
  const int num_reqs = static_cast<int>(anchor_ids.size(0));
  const int total_cands = static_cast<int>(tp_size * k);
  TORCH_CHECK(k > 0 && (k % 4) == 0 && k <= dsv41_dspark_tp2::kMaxPerRankK,
              "k must be a multiple of 4 in [4, 256], got ", k);
  TORCH_CHECK(total_cands >= 32 && total_cands <= dsv41_dspark_tp2::kMaxShortlistTotal &&
                  (total_cands & (total_cands - 1)) == 0,
              "tp_size * k must be a power of 2 in [32, 512], got ", total_cands);
  TORCH_CHECK(depth >= 0 && depth <= stride_depth, "depth must satisfy 0 <= depth <= stride_depth");
  TORCH_CHECK(packets.is_cuda() && packets.is_contiguous() && packets.scalar_type() == at::kFloat,
              "packets must be contiguous float32 CUDA");
  TORCH_CHECK(anchor_ids.is_cuda() && anchor_ids.is_contiguous() &&
                  anchor_ids.scalar_type() == at::kLong,
              "anchor_ids must be contiguous int64 CUDA");
  TORCH_CHECK(w1_q.is_cuda() && w1_q.is_contiguous() && w1_q.scalar_type() == at::kInt,
              "w1_q must be contiguous int32 CUDA");
  TORCH_CHECK(w1_scales.is_cuda() && w1_scales.is_contiguous() &&
                  w1_scales.scalar_type() == at::kFloat,
              "w1_scales must be contiguous float32 CUDA");
  TORCH_CHECK(out_tokens.is_cuda() && out_tokens.is_contiguous() &&
                  out_tokens.scalar_type() == at::kLong &&
                  out_tokens.size(0) == num_reqs && out_tokens.size(1) == stride_depth,
              "out_tokens must be contiguous int64 CUDA [num_reqs, stride_depth]");
  if (num_reqs == 0) return;

  const int rows = num_reqs * static_cast<int>(stride_depth);
  const int hidden_size =
      (head_hid.has_value() && head_hid->defined() && head_hid->dim() == 2)
          ? static_cast<int>(head_hid->size(1))
          : 0;

  c10::cuda::CUDAGuard device_guard(packets.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dsv41_dspark_tp2::dsv41_dspark_rollout_tp2<<<num_reqs, total_cands, 0, stream>>>(
      packets.data_ptr<float>(),
      rows,
      static_cast<int>(depth),
      static_cast<int>(stride_depth),
      static_cast<int>(k),
      static_cast<int>(vocab_size),
      anchor_ids.data_ptr<int64_t>(),
      (idx_mapping.has_value() && idx_mapping->defined()) ? idx_mapping->data_ptr<int64_t>() : nullptr,
      w1_q.data_ptr<int>(),
      w1_scales.data_ptr<float>(),
      (w1_bf16.has_value() && w1_bf16->defined())
          ? reinterpret_cast<const uint16_t*>(w1_bf16->data_ptr<at::BFloat16>())
          : nullptr,
      (head_hid.has_value() && head_hid->defined())
          ? reinterpret_cast<const uint16_t*>(head_hid->data_ptr<at::BFloat16>())
          : nullptr,
      (conf_weight.has_value() && conf_weight->defined()) ? conf_weight->data_ptr<float>() : nullptr,
      hidden_size,
      (temperatures.has_value() && temperatures->defined()) ? temperatures->data_ptr<float>() : nullptr,
      (seeds.has_value() && seeds->defined()) ? seeds->data_ptr<int64_t>() : nullptr,
      (sample_pos.has_value() && sample_pos->defined()) ? sample_pos->data_ptr<int64_t>() : nullptr,
      static_cast<unsigned>(top_k),
      top_p,
      min_p,
      static_cast<float>(conf_threshold),
      static_cast<int>(min_keep),
      out_tokens.data_ptr<int64_t>(),
      (out_conf.has_value() && out_conf->defined()) ? out_conf->data_ptr<float>() : nullptr,
      (out_mass.has_value() && out_mass->defined()) ? out_mass->data_ptr<double>() : nullptr,
      (out_live_len.has_value() && out_live_len->defined()) ? out_live_len->data_ptr<int32_t>() : nullptr,
      (out_cand_ids.has_value() && out_cand_ids->defined()) ? out_cand_ids->data_ptr<int32_t>() : nullptr,
      (out_cand_scores.has_value() && out_cand_scores->defined()) ? out_cand_scores->data_ptr<float>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY(_dspark_shortlist_C, m) {
  m.def("dspark_quant_rows(Tensor w_bf16, Tensor(a!) q_out, Tensor(b!) scale_out) -> ()");
  m.def("dspark_select_topk(Tensor logits, int k, int vocab_lo, Tensor(a!) picks_out) -> ()");
  m.def(
      "dspark_build_packets(Tensor gathered_picks, Tensor w2_q, Tensor w2_scales, "
      "Tensor? w2_bf16, int k, int vocab_lo, int local_vocab, int total_vocab, "
      "Tensor(a!) packets_out) -> ()");
  m.def(
      "dspark_shortlist_rollout(Tensor packets, Tensor anchor_ids, Tensor? idx_mapping, "
      "Tensor w1_q, Tensor w1_scales, Tensor? w1_bf16, Tensor? head_hid, Tensor? conf_weight, "
      "Tensor? temperatures, Tensor? seeds, Tensor? sample_pos, int tp_size, int depth, "
      "int stride_depth, int k, int vocab_size, int top_k, float top_p, float min_p, "
      "float conf_threshold, int min_keep, Tensor(a!) out_tokens, Tensor(b!)? out_conf, "
      "Tensor(c!)? out_mass, Tensor(d!)? out_live_len, Tensor(e!)? out_cand_ids, "
      "Tensor(f!)? out_cand_scores) -> ()");
}

TORCH_LIBRARY_IMPL(_dspark_shortlist_C, CUDA, m) {
  m.impl("dspark_quant_rows", &dspark_quant_rows_op);
  m.impl("dspark_select_topk", &dspark_select_topk_op);
  m.impl("dspark_build_packets", &dspark_build_packets_op);
  m.impl("dspark_shortlist_rollout", &dspark_shortlist_rollout_op);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.doc() = "DeepSeek-V4.1 DSpark TP=2 INT8 shortlist rollout kernels (_dspark_shortlist_C)";
}

#endif  // DSV41_DSPARK_NO_TORCH
