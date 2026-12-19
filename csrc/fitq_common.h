// SPDX-License-Identifier: Apache-2.0
// _fitq_C shared host-side declarations: workspace layout and the per-call argument block.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace fitq {

constexpr int kHdrWords = 64;     // hdr[0] = routed rows, hdr[1] = row tiles, hdr[kPassBase + p] = first tile of down pass p
constexpr int kPassBase = 8;
constexpr int kMaxPasses = 32;
constexpr int kSplitUnits = 256;  // K-split parts that may be in flight (one persistent CTA each)
constexpr int kPartInts = 2048;   // 8 warps x 32 lanes x 8 int32 accumulators

// Workspace layout in int32 words from a 16-byte aligned base. Every offset is a multiple of 4 words (16 B).
//   r1: int8   xq [R, D] (prep -> gate_up)        | aq [A, I] (quant -> down)
//   r2: fp32   ar [A, I] (gate_up -> quant)       | y int16 [A, D] (down -> combine) | legacy h fp32 [A, 2I]
struct Layout {
  int64_t hdr, kcnt, tiles, sorted, slot_of, xs, xsum, as, asum, yscale, parts;
  int64_t gtab, gslot_expert;  // general (legacy) path tables
  int64_t r1, r2, words;
};

inline int64_t al4(int64_t words) { return (words + 3) & ~int64_t(3); }

inline Layout make_layout(int64_t R, int64_t D, int64_t I, int64_t T, int64_t E) {
  Layout L{};
  const int64_t A = R * T;
  int64_t o = 0;
  L.hdr = o;          o += kHdrWords;
  L.kcnt = o;         o += 2 * kSplitUnits;  // gate_up counters, then down counters
  L.tiles = o;        o += al4(4 * (std::min(A, E) + A / 8 + kMaxPasses + 1));
  L.sorted = o;       o += al4(A);
  L.slot_of = o;      o += al4(A);
  L.xs = o;           o += al4(R);
  L.xsum = o;         o += al4(R);
  L.as = o;           o += al4(A);
  L.asum = o;         o += al4(A);
  L.yscale = o;       o += al4(A * ((D + 127) / 128));
  L.parts = o;        o += int64_t(kSplitUnits) * kPartInts;
  L.gtab = o;         o += al4(4 * E + 128);
  L.gslot_expert = o; o += al4(A);
  L.r1 = o;           o += al4((std::max(R * D, A * I) + 3) / 4);
  L.r2 = o;           o += al4(std::max(std::max(A * I, (A * D + 1) / 2), A * 2 * I));
  L.words = o;
  return L;
}

// fl32(1 / sqrt(b)) for a power of two b (exact for even powers).
inline float had_scale(int64_t b) {
  float s = 1.0f;
  while (b >= 4) { s *= 0.5f; b >>= 2; }
  if (b == 2) s *= 0.70710678118654752440f;
  return s;
}

struct Call {
  const __nv_bfloat16* x;
  const int* ids;
  const void* w;
  bool w_is_f32;
  const int64_t* ptrs;
  const int64_t* meta;
  const float* units;
  const int* emap;
  const uint32_t* gsign;
  __nv_bfloat16* out;
  int32_t* ws;  // 16-byte aligned workspace base
  int M, T, D, I, E, Kl;
  int gu_rot_in, gu_code, dn_code;
  float limit;
  int sms;     // streaming multiprocessors on the device
  int stages;  // debug: stop after this many launches
};

// Runtime tuning / profiling knobs (fitq_moe_debug_knob). Defaults are the shipped configuration.
enum Knob {
  kKnobStages = 0,   // stop after this many launches
  kKnobGridGu,       // gate_up grid (0 = 2 CTAs per SM)
  kKnobGridDn,       // down grid (0 = 2 CTAs per SM)
  kKnobDecodeMaxA,   // routed rows up to which the 8-row decode tiles are used
  kKnobSplitMax,     // largest gate_up K-split
  kKnobDup,          // profiling: launch stage k twice (every stage is idempotent)
  kKnobSplitMaxDn,   // largest down K-split (off by default: no gain measured at M = 1)
  kKnobForceGeneral, // 1 = always take the general path
  kKnobLastPath,     // read-only: 1 = last call took the fast path, 2 = general path
  kKnobCount = 16
};
int* knobs();

bool fast_supported(const Call& c);
void run_fast(const Call& c, cudaStream_t st);
// out[m] = sum_k w[m, k] * yscale[slot, row / 128] * y[slot, row] over the routed slots of token m (bf16 out).
void launch_combine(const Call& c, const int16_t* y, const float* yscale, const int* slot_of, cudaStream_t st);

}  // namespace fitq
