// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 code types (FORMAT.md 6.1-6.3), written from the spec's normative C99 reference.
// One step decoder for all seven code types; used by the general kernel and by the decode conformance op.
#pragma once

#include <cstdint>

namespace fitq {

constexpr int kNumCodes = 7;  // t2, t2p5, t3 (SyAv) | t3p5 (split-trellis Q2) | t4, t5, t6 (split-trellis Q3)

// u32 words per 256-value tile, or 0 for an unknown code id.
#ifdef __CUDACC__
__host__ __device__
#endif
inline int code_words(int code) {
  switch (code) {
    case 0: return 16;
    case 1: return 20;
    case 2: return 24;
    case 3: return 28;
    case 4: return 32;
    case 5: return 40;
    case 6: return 48;
    default: return 0;
  }
}

#ifdef __CUDACC__
__device__ __forceinline__ uint32_t codec_syav_k(int ph) {
  return ph == 0 ? 0x229C08B7u : ph == 1 ? 0x1721C301u : ph == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}
__device__ __forceinline__ uint32_t codec_k0(int ph) {
  return ph == 0 ? 0xA4B0A0D3u : ph == 1 ? 0x56A38BFBu : ph == 2 ? 0x67BC822Du : 0xED744423u;
}
__device__ __forceinline__ uint32_t codec_k1(int ph) {
  return ph == 0 ? 0xCA260199u : ph == 1 ? 0xE0A3BAE7u : ph == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// 32 stream bits starting at bit s (MSB first) of a circular stream of nw whole u32 words, 0 <= s < 32 * nw.
__device__ __forceinline__ uint32_t ring_window32(const uint32_t* __restrict__ w, int nw, int s) {
  const int wi = s >> 5;
  const uint32_t hi = w[wi], lo = w[wi + 1 == nw ? 0 : wi + 1];
  return __funnelshift_l(lo, hi, s & 31);
}

// Value word r_t of step t (0 <= t < 64) of one 256-value tile: q of value 4t + v is byte v.
__device__ __forceinline__ uint32_t step_word(const uint32_t* __restrict__ w, int code, int t) {
  const int ph = t & 3;
  if (code <= 2) {  // 6.2 SyAv: 32-bit window ending before bit (t + 1) * kS of a ring of 64 * kS bits
    const int kS = 8 + 2 * code;
    int s = (t + 1) * kS - 32;
    if (s < 0) s += 64 * kS;
    const uint32_t r1 = ring_window32(w, 2 * kS, s) * codec_syav_k(ph);
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
  // 6.3 split trellis: coarse ring of 64 * kS_c bits (L = 24 for Q2, 32 for Q3), then planar fine words.
  const int kSc = code == 3 ? 6 : 8, wc = 2 * kSc;
  int s = (t + 1) * kSc - 32;
  if (s < 0) s += 64 * kSc;
  uint32_t x = ring_window32(w, wc, s);
  if (code == 3) x &= 0x00FFFFFFu;
  const uint32_t a = x * codec_k0(ph);
  uint32_t c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if (code != 3) c += (x * codec_k1(ph)) & 0x0F0F0F0Fu;
  const uint32_t* wf = w + wc;
  uint32_t f;
  if (code <= 4) {  // f = 2
    f = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  } else if (code == 5) {  // f = 3: 8 steps per 3-word group
    const int g = 3 * (t >> 3), sub = t & 7;
    const uint32_t u0 = wf[g], u1 = wf[g + 1], u2 = wf[g + 2];
    if (sub < 6) {
      const uint32_t u = sub < 2 ? u0 : sub < 4 ? u1 : u2;
      f = (u >> (3 * (sub & 1))) & 0x07070707u;
    } else if (sub == 6) {
      f = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    } else {
      f = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
  } else {  // f = 4
    f = (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  }
  const uint32_t sc = code >= 5 ? 4u : 1u;
  const uint32_t delta = code <= 4 ? 4u : code == 5 ? 7u : 3u;
  return sc * c + delta * f;
}
#endif

}  // namespace fitq
