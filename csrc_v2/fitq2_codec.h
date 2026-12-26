// SPDX-License-Identifier: Apache-2.0
// FITQ 2.0 unified 15-code fq ladder (fq0p5..fq6) + plain8 (FORMAT.md Section 2 & 3).
// Normative constants and host/device tile & step decoders; verified bit-for-bit against check_spec_20.py.
#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define FITQ2_HD __host__ __device__ __forceinline__
#else
#define FITQ2_HD inline
#endif

namespace fitq2 {

constexpr int kNumPackedCodes = 15;  // 0=fq0p5 .. 14=fq6
constexpr int kPlain8CodeId = 15;    // 15=plain8 (unpacked uint8 [N, K])
constexpr int kNumCodes = 16;

enum ModeId : int {
  kModeInvalid = 0,
  kModeQ2 = 1,
  kModeQ3 = 2,
  kModeQ4 = 3,
  kModeU4V8 = 16,
  kModeV16Tern = 17,
  kModeV16Lin = 19,
  kModePlain8 = 255,
};

// u32 words per 256-value (16x16) tile; 0 for plain8 or unknown code id.
FITQ2_HD int code_words(int code) {
  switch (code) {
    case 0: return 4;    // fq0p5
    case 1: return 6;    // fq0p75
    case 2: return 8;    // fq1
    case 3: return 10;   // fq1p25
    case 4: return 12;   // fq1p5
    case 5: return 14;   // fq1p75
    case 6: return 16;   // fq2
    case 7: return 20;   // fq2p5
    case 8: return 24;   // fq3
    case 9: return 28;   // fq3p5
    case 10: return 32;  // fq4
    case 11: return 36;  // fq4p5
    case 12: return 40;  // fq5
    case 13: return 44;  // fq5p5
    case 14: return 48;  // fq6
    case 15: return 0;   // plain8
    default: return 0;
  }
}

// Values decoded per trellis step (V in {16, 8, 4}); 0 for plain8 or invalid.
FITQ2_HD int code_v(int code) {
  switch (code) {
    case 0:
    case 1: return 16;
    case 2:
    case 3:
    case 4: return 8;
    case 5:
    case 6:
    case 7:
    case 8:
    case 9:
    case 10:
    case 11:
    case 12:
    case 13:
    case 14: return 4;
    default: return 0;
  }
}

// Coarse circular state window width L in bits (24 or 32).
FITQ2_HD int code_l(int code) {
  if (code == 9 || code == 13) return 24;
  if (code >= 0 && code < kNumPackedCodes) return 32;
  return 0;
}

// Coarse bits shifted per step (kS_c).
FITQ2_HD int code_ksc(int code) {
  switch (code) {
    case 0: return 8;
    case 1: return 12;
    case 2: return 8;
    case 3: return 10;
    case 4: return 12;
    case 5: return 7;
    case 6: return 8;
    case 7: return 10;
    case 8: return 8;
    case 9: return 6;
    case 10: return 8;
    case 11: return 10;
    case 12: return 8;
    case 13: return 6;
    case 14: return 8;
    default: return 0;
  }
}

// Planar fine bits per lane (f_bits in {0, 1, 2, 3, 4}).
FITQ2_HD int code_fbits(int code) {
  switch (code) {
    case 0:
    case 1:
    case 2:
    case 3:
    case 4:
    case 5:
    case 6:
    case 7: return 0;
    case 8: return 1;
    case 9:
    case 10:
    case 11: return 2;
    case 12: return 3;
    case 13:
    case 14: return 4;
    default: return 0;
  }
}

// Vernier coarse multiplier sc.
FITQ2_HD int code_sc(int code) {
  if (code >= 0 && code <= 11) return 1;
  if (code == 12) return 4;
  if (code == 13 || code == 14) return 3;
  if (code == 15) return 1;
  return 0;
}

// Vernier fine multiplier delta.
FITQ2_HD int code_delta(int code) {
  if (code >= 0 && code <= 7) return 0;
  if (code == 8) return 8;
  if (code >= 9 && code <= 11) return 4;
  if (code == 12) return 7;
  if (code == 13 || code == 14) return 4;
  return 0;
}

// Decoder family mode id (matches check_spec_20.py).
FITQ2_HD int code_mode(int code) {
  switch (code) {
    case 0: return kModeV16Lin;
    case 1: return kModeV16Tern;
    case 2: return kModeU4V8;
    case 3:
    case 4:
    case 5:
    case 8:
    case 9: return kModeQ2;
    case 6:
    case 7:
    case 10:
    case 11:
    case 12:
    case 13: return kModeQ3;
    case 14: return kModeQ4;
    case 15: return kModePlain8;
    default: return kModeInvalid;
  }
}

// Coarse u32 words per 256-value tile: (256 / V) * kS_c / 32 (exact integer for all 15 codes).
FITQ2_HD int code_wc(int code) {
  const int v = code_v(code);
  return v > 0 ? ((256 / v) * code_ksc(code)) / 32 : 0;
}

// Planar fine u32 words per 256-value tile.
FITQ2_HD int code_wf(int code) {
  return code_words(code) - code_wc(code);
}

// Exact mathematical centre for dequantization: w_tilde = ((fp32(q) - centre) * unit) * s_row.
FITQ2_HD float code_centre(int code) {
  switch (code) {
    case 0: return 1.5f;
    case 1: return 1.0f;
    case 2: return 7.5f;
    case 3:
    case 4:
    case 5: return 15.0f;
    case 6:
    case 7: return 22.5f;
    case 8: return 19.0f;
    case 9: return 21.0f;
    case 10:
    case 11: return 28.5f;
    case 12: return 114.5f;
    case 13: return 97.5f;
    case 14: return 120.0f;
    case 15: return 128.0f;
    default: return 0.0f;
  }
}

// Exact IEEE-754 binary32 hex bits of the informative default unit from FORMAT.md Section 2.
FITQ2_HD uint32_t code_unit_bits(int code) {
  switch (code) {
    case 0: return 0x3F40BFF2u;   // fq0p5  0.75292885
    case 1: return 0x3FA43882u;   // fq0p75 1.28297448
    case 2: return 0x3E56958Au;   // fq1    0.20955482
    case 3: return 0x3E18AD25u;   // fq1p25 0.14909799
    case 4: return 0x3E19EED5u;   // fq1p5  0.15032513
    case 5: return 0x3E24ED9Bu;   // fq1p75 0.16106264
    case 6: return 0x3E004030u;   // fq2    0.12524486
    case 7: return 0x3E05617Au;   // fq2p5  0.13025466
    case 8: return 0x3E18A01Cu;   // fq3    0.14904827
    case 9: return 0x3E14F4B8u;   // fq3p5  0.14546478
    case 10: return 0x3DF62ACFu;  // fq4    0.12019884
    case 11: return 0x3DFCE181u;  // fq4p5  0.12347699
    case 12: return 0x3D073D59u;  // fq5    0.03301749
    case 13: return 0x3D1DDC2Bu;  // fq5p5  0.03854005
    case 14: return 0x3D116618u;  // fq6    0.03549775
    case 15: return 0x3F800000u;  // plain8 1.0
    default: return 0u;
  }
}

// Default unit as exact fp32 (decoders MUST still use the manifest's stored unit when provided).
FITQ2_HD float code_unit(int code) {
  const uint32_t bits = code_unit_bits(code);
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

// True iff max(q) > 127 (fq5, fq5p5, fq6, plain8): signed s8 lowering uses q_s8 = int8(q ^ 0x80) and centre - 128.
FITQ2_HD bool code_needs_s8_xor(int code) {
  return code >= 12 && code <= 15;
}

// Frozen FITQ 32-bit hash constant tables (FORMAT.md Section 2).
FITQ2_HD uint32_t codec_k0(int ph) {
  return ph == 0 ? 0xA4B0A0D3u : ph == 1 ? 0x56A38BFBu : ph == 2 ? 0x67BC822Du : 0xED744423u;
}

FITQ2_HD uint32_t codec_k1(int ph) {
  return ph == 0 ? 0xCA260199u : ph == 1 ? 0xE0A3BAE7u : ph == 2 ? 0x30541CA5u : 0x6764AA37u;
}

// 32 stream bits starting at MSB-first bit s of a circular stream of nw whole u32 words (0 <= s < 32 * nw).
FITQ2_HD uint32_t ring_window32(const uint32_t* w, int nw, int s) {
  const int wi = s >> 5;
  const int sh = s & 31;
  const uint32_t hi = w[wi];
  const uint32_t lo = w[wi + 1 == nw ? 0 : wi + 1];
#ifdef __CUDA_ARCH__
  return __funnelshift_l(lo, hi, sh);
#else
  return sh == 0 ? hi : ((hi << sh) | (lo >> (32 - sh)));
#endif
}

// Extract the L-bit coarse circular window state for step t (0 <= t < 256 / V) of a 256-value tile.
FITQ2_HD uint32_t decode_coarse_state(const uint32_t* w, int code, int t) {
  const int wc = code_wc(code);
  const int ksc = code_ksc(code);
  const int B = wc * 32;
  int s = (t + 1) * ksc - 32;
  if (s < 0) s += B;
  uint32_t st = ring_window32(w, wc, s);
  if (code_l(code) == 24) st &= 0x00FFFFFFu;
  return st;
}

// Extract 4-lane planar fine word (byte e holds lane e) for step t (0 <= t < 64) when f_bits > 0.
FITQ2_HD uint32_t decode_fine_word(const uint32_t* wf, int f_bits, int t) {
  if (f_bits == 0) return 0u;
  if (f_bits == 1) return (wf[t >> 3] >> (t & 7)) & 0x01010101u;
  if (f_bits == 2) return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  if (f_bits == 3) {
    const int g = 3 * (t >> 3);
    const int sub = t & 7;
    const uint32_t u0 = wf[g], u1 = wf[g + 1], u2 = wf[g + 2];
    if (sub < 6) {
      const uint32_t u = sub < 2 ? u0 : sub < 4 ? u1 : u2;
      return (u >> (3 * (sub & 1))) & 0x07070707u;
    }
    if (sub == 6) return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
  }
  // f_bits == 4
  return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
}

// Compute 4-byte packed coarse word cw for quad q (0 <= q < V / 4) from wrapping products A = st*K0[ph], B = st*K1[ph].
FITQ2_HD uint32_t decode_coarse_quad(uint32_t A, uint32_t B, int mode, int q) {
  switch (mode) {
    case kModeV16Lin:
      return (A >> (2 * q)) & 0x03030303u;
    case kModeV16Tern: {
      const uint32_t S = A - ((A >> 1) & 0x55555555u);
      return (S >> (2 * q)) & 0x03030303u;
    }
    case kModeU4V8:
      return (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    case kModeQ2: {
      const uint32_t X = (q == 0) ? A : B;
      return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    }
    case kModeQ3:
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    case kModeQ4:
      return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    default:
      return 0u;
  }
}

// Decode one step t (0 <= t < 256 / V) of a 256-value tile into out_quads[0 .. V/4 - 1].
// Byte e of out_quads[q] holds unsigned uint8 code q[t * V + 4 * q + e].
FITQ2_HD void decode_step(const uint32_t* w, int code, int t, uint32_t* out_quads) {
  const int v = code_v(code);
  const int nq = v >> 2;
  const int mode = code_mode(code);
  const int ph = t & 3;
  const uint32_t st = decode_coarse_state(w, code, t);
  const uint32_t A = st * codec_k0(ph);
  const uint32_t B = st * codec_k1(ph);
  const int fb = code_fbits(code);
  if (fb == 0) {
    for (int q = 0; q < nq; ++q) {
      out_quads[q] = decode_coarse_quad(A, B, mode, q);
    }
  } else {
    // All split-fine codes (fq3..fq6) have V == 4 (nq == 1); sc*cw + delta*fw never overflows any byte lane.
    const uint32_t cw = decode_coarse_quad(A, B, mode, 0);
    const uint32_t fw = decode_fine_word(w + code_wc(code), fb, t);
    out_quads[0] = static_cast<uint32_t>(code_sc(code)) * cw + static_cast<uint32_t>(code_delta(code)) * fw;
  }
}

// Decode a single 4-value quad p (0 <= p < 64) of a 16x16 row-major tile:
// tile row = p >> 2 (0..15), columns = 4*(p & 3) .. 4*(p & 3) + 3 packed in bytes 0..3.
FITQ2_HD uint32_t decode_quad(const uint32_t* w, int code, int p) {
  const int v = code_v(code);
  const int t = (v == 16) ? (p >> 2) : (v == 8) ? (p >> 1) : p;
  const int q = (v == 16) ? (p & 3) : (v == 8) ? (p & 1) : 0;
  const int ph = t & 3;
  const uint32_t st = decode_coarse_state(w, code, t);
  const uint32_t A = st * codec_k0(ph);
  const uint32_t B = st * codec_k1(ph);
  const uint32_t cw = decode_coarse_quad(A, B, code_mode(code), q);
  const int fb = code_fbits(code);
  if (fb == 0) return cw;
  const uint32_t fw = decode_fine_word(w + code_wc(code), fb, t);
  return static_cast<uint32_t>(code_sc(code)) * cw + static_cast<uint32_t>(code_delta(code)) * fw;
}

// Decode an entire 16x16 (256-value) row-major tile into out_q[0..255] (row*16 + col).
FITQ2_HD void decode_tile_256(const uint32_t* w, int code, uint8_t* out_q) {
  const int v = code_v(code);
  if (v <= 0) return;
  const int n_steps = 256 / v;
  const int nq = v >> 2;
  uint32_t quads[4];
  for (int t = 0; t < n_steps; ++t) {
    decode_step(w, code, t, quads);
    const int base = t * v;
    for (int q = 0; q < nq; ++q) {
      const uint32_t word = quads[q];
      const int off = base + (q << 2);
      out_q[off + 0] = static_cast<uint8_t>(word & 0xFFu);
      out_q[off + 1] = static_cast<uint8_t>((word >> 8) & 0xFFu);
      out_q[off + 2] = static_cast<uint8_t>((word >> 16) & 0xFFu);
      out_q[off + 3] = static_cast<uint8_t>((word >> 24) & 0xFFu);
    }
  }
}

}  // namespace fitq2
