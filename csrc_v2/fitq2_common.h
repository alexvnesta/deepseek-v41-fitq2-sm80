// SPDX-License-Identifier: Apache-2.0
// _fitq2_C shared host-side ABI: CallV2, LayoutV2, runtime knobs, and fast-path entry declarations.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace fitq2 {

constexpr int kHdrWords = 192;  // 0:rtotal, 1:ttotal, 8..40:pass offsets, 42..171:dynamic queue counters
constexpr int kHdrQueueBase = 42;
constexpr int kPassBase = 8;
constexpr int kMaxPasses = 32;
constexpr int kSplitUnits = 256;
constexpr int kPartInts = 2048;          // 8 warps x 32 lanes x 8 32-bit accumulators
constexpr int64_t kPassBytesV2 = 64LL << 20;  // 64 MiB default chunk/pass budget

// Runtime tuning / diagnostic knobs (torch.ops._fitq2_C.fitq2_moe_debug_knob).
enum KnobV2 {
  kKnobForceGeneral = 0,
  kKnobLastPath = 1,
  kKnobDecodeCtas = 2,
  kKnobSplitMaxGu = 3,
  kKnobSplitMaxDn = 4,
  kKnobStages = 5,      // 0 or >=5 = all 5 stages; 1..4 = stop after stage k
  kKnobDup = 6,         // launch stage k twice when k in 1..5 (default 0; CUDA-graph delta timing)
  kKnobKernelInfo = 7,  // read-only: value = gu + 2*decode + 4*(ctas==3) + 8*what (0=occ,1=regs,2=dyn_smem,3=static_smem)
  kKnobHeavyFirst = 8,  // 1 = hand out MoE tiles widest code first (env FITQ2_HEAVY_FIRST); 0 = expert order (default)
  kKnobCount = 9,
};
int* knobs_v2();

inline int64_t al4(int64_t words) { return (words + 3) & ~int64_t(3); }

// Largest power-of-2 divisor of a positive integer K.
inline int64_t largest_pow2_divisor(int64_t k) { return k > 0 ? (k & -k) : 1; }

// Effective A8 block size for width K (FORMAT.md Section 4):
// a8_block_size <= 0 selects whole-token A8 (b = K); otherwise min(a8_block_size, largest_pow2_divisor(K)).
inline int effective_a8_block(int K, int a8_block_size) {
  if (a8_block_size <= 0) return K;
  const int lp2 = static_cast<int>(largest_pow2_divisor(K));
  return a8_block_size < lp2 ? a8_block_size : lp2;
}

// fl32(1 / sqrt(b)) for a power of two b (exact for even powers; IEEE-nearest for odd powers).
inline float had_scale(int64_t b) {
  float s = 1.0f;
  while (b >= 4) {
    s *= 0.5f;
    b >>= 2;
  }
  if (b == 2) s *= 0.70710678118654752440f;
  return s;
}

// Output rows per down pass for int16 y [A, rows] (fast path) and fp32 y [A, rows] (reference/general path).
inline int64_t down_rows_per_pass_i16(int64_t A, int64_t D) {
  if (A <= 0 || A * D * 2 <= kPassBytesV2) return D;
  const int64_t rows = (kPassBytesV2 / (A * 2)) / 256 * 256;
  return std::max<int64_t>(256, std::min(rows, D));
}

inline int64_t down_rows_per_pass_f32(int64_t A, int64_t D, int64_t min_step = 128) {
  const int64_t step = std::min<int64_t>(D, std::max<int64_t>(128, min_step));
  if (A <= 0 || A * D * 4 <= kPassBytesV2) return D;
  const int64_t rows = (kPassBytesV2 / (A * 4)) / step * step;
  return std::max<int64_t>(step, std::min(rows, D));
}

// General path: r2 holds int8 xq [R, D] followed by fp32 gate_up chunk h [slots, 2*I].
inline int64_t general_h_budget_v2(int64_t R, int64_t D) {
  return std::max(kPassBytesV2 / 4, kPassBytesV2 - al4((R * D + 3) / 4) * 4);
}

inline int64_t general_h_slots_v2(int64_t R, int64_t A, int64_t D, int64_t I) {
  if (A <= 0 || I <= 0) return 1;
  return std::max<int64_t>(1, std::min(A, general_h_budget_v2(R, D) / (8 * I)));
}

// Per-call argument block shared between fitq2_ref_ops.cu and fitq2_fast.cu.
//   E  = global experts (expert_map.size(0))
//   Kl = local experts  (expert_meta.size(0))
//   expert_meta[Kl, 6] int64:
//     [e,0]=gu_code_id, [e,1]=dn_code_id, [e,2]=gu_stream_word_off,
//     [e,3]=dn_stream_word_off, [e,4]=gu_srow_off, [e,5]=dn_srow_off
//     INVARIANT (P1-4): gu_stream_word_off and dn_stream_word_off MUST be multiples of 4 (16-byte aligned)
//     for SM80 cp.async.cg 16-byte transfers on the fast path.
//   gu_srow / dn_srow hold FP32 s_row; MoE kernels multiply by canonical code_unit(code_id) (loader pre-scales
//     s_row by rec_unit / code_unit(code_id) if a checkpoint overrides the default manifest unit, P1-8).
//   gu_streams / dn_streams store input_major [K/16, N/16, W] tiles per packed expert. plain8 experts
//     (code_id == 15) are tiled uint8 [N/16][K/64][16][64], written by fitq2_loader.py::tile_plain8_expert:
//       byte(n, k) = (n / 16) * 16 * K + (k / 64) * 1024 + (n % 16) * 64 + (k % 64)
//     (if K % 64 != 0, the last tile of each band is [16][K % 64]; general path only).
//     fitq2_linear_a8 plain8 streams are NOT tiled: they stay row-major uint8 [N, K].
struct CallV2 {
  const __nv_bfloat16* x;
  const int* ids;
  const float* topk_w;
  const uint32_t* gu_streams;
  const uint32_t* dn_streams;
  const float* gu_srow;
  const float* dn_srow;
  const uint32_t* gu_out_signs;
  const uint32_t* dn_out_signs;
  const uint32_t* gu_sign_in;
  const uint32_t* dn_sign_in;
  const int64_t* expert_meta;
  const int* emap;
  __nv_bfloat16* out;
  int32_t* ws;  // 16-byte aligned workspace base
  int M, T, D, I, E, Kl;
  int gu_rot_in, gu_rot_out, dn_rot_in, dn_rot_out;
  int a8_block_size;
  int sms;
  int max_w;  // 0 = default 48 (fq6/plain8 max); otherwise widest tile word count W in 1..48
  float limit;
  bool dn_sign_per_expert;
};

// Workspace layout in int32 words from a 16-byte aligned base (every offset is a multiple of 4 words = 16 B).
//   xs   : fp32  [R, D / b_d]      A8 block scales for gate_up input
//   xsum : int32 [R, D / b_d]      A8 block sums for gate_up input
//   as   : fp32  [A, I / b_i]      A8 block scales for down input
//   asum : int32 [A, I / b_i]      A8 block sums for down input
//   r1   : int8  xq [R, D]         | int8 aq [A, I]
//   r2   : fp32  ar [A, I]         | int16/fp32 y [A, rows_per_pass]
//        | general path: int8 xq [R, D] + fp32 h [slots_per_chunk, 2*I]
// Monotonic in max_rows (R): a workspace sized for max_rows fits every smaller M <= max_rows.
struct LayoutV2 {
  int64_t hdr, kcnt, tiles, sorted, slot_of;
  int64_t xs, xsum, as, asum, yscale, parts;
  int64_t gtab, gslot_expert;
  int64_t r1, r2, words;
};

inline LayoutV2 make_layout_v2(int64_t max_rows, int64_t hidden, int64_t inter, int64_t topk, int64_t local_experts,
                               int64_t a8_block_size) {
  LayoutV2 L{};
  const int64_t R = std::max<int64_t>(0, max_rows);
  const int64_t D = std::max<int64_t>(0, hidden);
  const int64_t I = std::max<int64_t>(0, inter);
  const int64_t T = std::max<int64_t>(0, topk);
  const int64_t Kl = std::max<int64_t>(0, local_experts);
  const int64_t A = R * T;

  const int b_d = D > 0 ? effective_a8_block(static_cast<int>(D), static_cast<int>(a8_block_size)) : 1;
  const int b_i = I > 0 ? effective_a8_block(static_cast<int>(I), static_cast<int>(a8_block_size)) : 1;
  const int64_t nb_d = D > 0 ? (D + b_d - 1) / b_d : 0;
  const int64_t nb_i = I > 0 ? (I + b_i - 1) / b_i : 0;

  int64_t o = 0;
  L.hdr = o;          o += kHdrWords;
  L.kcnt = o;         o += 2 * kSplitUnits;
  L.tiles = o;        o += al4(4 * (std::min(A, Kl) + A / 8 + kMaxPasses + 1));
  L.sorted = o;       o += al4(A);
  L.slot_of = o;      o += al4(A);
  L.xs = o;           o += al4(R * nb_d);
  L.xsum = o;         o += al4(R * nb_d);
  L.as = o;           o += al4(A * nb_i);
  L.asum = o;         o += al4(A * nb_i);
  L.yscale = o;       o += al4(A * ((D + 127) / 128));
  L.parts = o;        o += int64_t(kSplitUnits) * kPartInts;
  L.gtab = o;         o += al4(4 * Kl + 128);
  L.gslot_expert = o; o += al4(A);
  L.r1 = o;           o += al4((std::max(R * D, A * I) + 3) / 4);
  const int64_t ybytes = (A * 512 > kPassBytesV2) ? (A * 512) : std::min(A * D * 4, kPassBytesV2);
  const int64_t xqb = al4((R * D + 3) / 4) * 4;
  const int64_t hbytes =
      std::max(std::min(xqb + A * I * 8, std::max(kPassBytesV2, xqb + kPassBytesV2 / 4)), xqb + I * 8);
  L.r2 = o;           o += al4(std::max<int64_t>(A * I, (std::max(ybytes, hbytes) + 3) / 4));
  L.words = o;
  return L;
}

// Fast path (implemented in csrc_v2/fitq2_fast.cu).
bool fast2_supported(const CallV2& c);
void run_fast2(const CallV2& c, cudaStream_t st);
int64_t fast2_kernel_info(bool gu, bool decode, int ctas, int what, int max_w = 48);

// Fast linear path (implemented in csrc_v2/fitq2_linear_fast.cu).
struct LinearCallV2 {
  const void* x;        // bf16 or fp32 [M, K]
  const void* streams;  // packed u32 [K/16, N/16, W] or plain8 u8 [N, K]
  const float* s_row;   // fp32 [N]
  const uint32_t* sign_in;
  const uint32_t* out_signs;
  int8_t* xq;           // [M, K]
  float* xs;            // [M, K/128]
  int* xsum;            // [M, K/128]
  float* partials;      // optional FP32 [split_k, M, N] when split_k > 1
  void* out;            // bf16 or fp32 [M, N]
  int code_id;
  int M, N, K;
  int rot_in, rot_out;
  int b_a8;
  int split_k;
  int sms;
  float unit, centre;
  bool x_bf16, out_bf16;
};

bool linear_fast2_supported(const LinearCallV2& c);
int linear_fast2_split_k(const LinearCallV2& c);
void run_linear_fast2_prep(const LinearCallV2& c, cudaStream_t st);
void run_linear_fast2_gemm(const LinearCallV2& c, cudaStream_t st);

}  // namespace fitq2
