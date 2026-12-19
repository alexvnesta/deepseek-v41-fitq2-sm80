"""NumPy reference for FITQ 1.0 decode (all seven code types) + DeepSeek-V4.1 routed-expert MoE math.

Written from Morrowmake/fitq FORMAT.md (FITQ spec v1, CC BY 4.0):
  §6.1 streams/tiles, §6.2 SyAv decoder, §6.3 split-trellis decoder, §6.6 reference code, §6.7 value arithmetic,
  §7 rotation and signs.
This is the correctness oracle for the CUDA extension, not a fast path.
"""
from __future__ import annotations

import numpy as np

# §6.2 SyAv constants (t2 / t2p5 / t3)
SYAV_K = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=np.uint32)
SYAV_M = np.uint32(0x87878787)
# §6.3 split-trellis constants (t3p5 / t4 / t5 / t6)
FITQ_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
FITQ_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)

# code type -> (kS, W words per 256-value tile, centre256)
CODES = {"t2": (8, 16, 32347), "t2p5": (10, 20, 32347), "t3": (12, 24, 32347), "t3p5": (14, 28, 5376),
         "t4": (16, 32, 7296), "t5": (20, 40, 29312), "t6": (24, 48, 28800)}
CODE_NAMES = ["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"]  # index = fitq_code_id
# split-trellis parameters: code -> (kS_c, L, f_bits, is_q2, sc, delta)
SPLIT = {"t3p5": (6, 24, 2, True, 1, 4), "t4": (8, 32, 2, False, 1, 4), "t5": (8, 32, 3, False, 4, 7),
         "t6": (8, 32, 4, False, 4, 3)}
M32 = 0xFFFFFFFF


def _window(w, B: int, e: int, L: int) -> int:
    """§6.6 window(): the L-bit state ending before stream bit e of a circular MSB-first stream of B bits."""
    s = 0
    for i in range(L):
        x = (e - L + i) % B
        s = (s << 1) | ((int(w[x >> 5]) >> (31 - (x & 31))) & 1)
    return s


def _fine_word(wf, t: int, f: int) -> int:
    if f == 2:
        return (int(wf[t >> 2]) >> (2 * (t & 3))) & 0x03030303
    if f == 3:
        g, sub = t >> 3, t & 7
        u0, u1, u2 = int(wf[3 * g]), int(wf[3 * g + 1]), int(wf[3 * g + 2])
        if sub < 6:
            return ((u0, u1, u2)[sub >> 1] >> (3 * (sub & 1))) & 0x07070707
        if sub == 6:
            return ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)
        return ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)
    return (int(wf[t >> 1]) >> (4 * (t & 1))) & 0x0F0F0F0F


def decode_ring(words, code: str, nvals: int = 256) -> np.ndarray:
    """Bit-by-bit transliteration of the normative decode_ring() of §6.6 (slow; the conformance oracle)."""
    kS = CODES[code][0]
    n = nvals // 4
    q = np.empty(nvals, dtype=np.uint8)
    for t in range(n):
        if code in SPLIT:
            kSc, L, f, is_q2, sc, delta = SPLIT[code]
            Bc = n * kSc
            Wc = (Bc + 31) // 32
            x = _window(words, Bc, (t + 1) * kSc, L)
            a = (x * int(FITQ_K0[t & 3])) & M32
            c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
            if not is_q2:
                c += ((x * int(FITQ_K1[t & 3])) & M32) & 0x0F0F0F0F
            r = (sc * c + delta * _fine_word(words[Wc:], t, f)) & M32
        else:
            x = _window(words, n * kS, (t + 1) * kS, 32)
            r1 = (x * int(SYAV_K[t & 3])) & M32
            r = ((r1 & 0x87878787) * 0x11 + r1) & M32
        for v in range(4):
            q[4 * t + v] = (r >> (8 * v)) & 255
    return q


def check_pad_bits(words, code: str, nvals: int) -> bool:
    """§6.6 check_pad_bits(): True iff nvals is a positive multiple of 32 and every pad bit of the ring is zero."""
    if nvals <= 0 or nvals % 32:
        return False
    n = nvals // 4
    bits = n * (SPLIT[code][0] if code in SPLIT else CODES[code][0])
    nw = (bits + 31) // 32
    pad = 32 * nw - bits
    return not (pad and (int(words[nw - 1]) & ((1 << pad) - 1)))


def _ring_windows(ring: np.ndarray, t: int, kS: int) -> np.ndarray:
    """32-bit windows ending before bit (t+1)*kS for many 256-value tiles at once. ring: uint32 [n, nw]."""
    nw = ring.shape[1]
    ext = np.concatenate([ring, ring[:, :1]], axis=1).astype(np.uint64)
    s = ((t + 1) * kS - 32) % (32 * nw)
    wi, sh = s >> 5, s & 31
    if sh == 0:
        return ext[:, wi].astype(np.uint32)
    return (((ext[:, wi] << np.uint64(sh)) | (ext[:, wi + 1] >> np.uint64(32 - sh))) & np.uint64(M32)).astype(np.uint32)


def decode_tiles(streams: np.ndarray, code: str = "t3") -> np.ndarray:
    """Decode 16x16 tiles of any code type. streams: uint32 [..., W]. Returns uint8 q [..., 256] in tile order
    (value p = 4*t + v is row p // 16, column p % 16)."""
    kS, W, _ = CODES[code]
    st = np.ascontiguousarray(streams, dtype=np.uint32)
    assert st.shape[-1] == W
    lead = st.shape[:-1]
    st = st.reshape(-1, W)
    q = np.empty((st.shape[0], 256), dtype=np.uint8)
    m4 = np.uint32(0x0F0F0F0F)
    for t in range(64):
        if code in SPLIT:
            kSc, L, f, is_q2, sc, delta = SPLIT[code]
            Wc = 2 * kSc
            x = _ring_windows(st[:, :Wc], t, kSc)
            if L == 24:
                x = x & np.uint32(0x00FFFFFF)
            a = x * FITQ_K0[t & 3]
            c = (a & m4) + ((a >> np.uint32(4)) & m4)
            if not is_q2:
                c = c + ((x * FITQ_K1[t & 3]) & m4)
            wf = st[:, Wc:]
            if f == 2:
                fv = (wf[:, t >> 2] >> np.uint32(2 * (t & 3))) & np.uint32(0x03030303)
            elif f == 3:
                g, sub = t >> 3, t & 7
                u0, u1, u2 = wf[:, 3 * g], wf[:, 3 * g + 1], wf[:, 3 * g + 2]
                if sub < 6:
                    fv = ((u0, u1, u2)[sub >> 1] >> np.uint32(3 * (sub & 1))) & np.uint32(0x07070707)
                elif sub == 6:
                    fv = ((u0 >> np.uint32(6)) & np.uint32(0x03030303)) | ((u1 >> np.uint32(4)) & np.uint32(0x04040404))
                else:
                    fv = ((u1 >> np.uint32(7)) & np.uint32(0x01010101)) | ((u2 >> np.uint32(5)) & np.uint32(0x06060606))
            else:
                fv = (wf[:, t >> 1] >> np.uint32(4 * (t & 1))) & m4
            r = (np.uint32(sc) * c + np.uint32(delta) * fv).astype(np.uint32)
        else:
            r1 = (_ring_windows(st, t, kS) * SYAV_K[t & 3]).astype(np.uint32)
            r = ((r1 & SYAV_M) * np.uint32(0x11) + r1).astype(np.uint32)
        for v in range(4):
            q[:, 4 * t + v] = ((r >> np.uint32(8 * v)) & np.uint32(0xFF)).astype(np.uint8)
    return q.reshape(*lead, 256)


def decode_syav_tiles(streams: np.ndarray, code: str = "t3") -> np.ndarray:
    """Kept for the existing tests: SyAv tiles (t2 / t2p5 / t3)."""
    assert code in ("t2", "t2p5", "t3")
    return decode_tiles(streams, code)


def tiles_to_matrix(q_tiles: np.ndarray, N: int, K: int) -> np.ndarray:
    """q_tiles [N/16, K/16, 256] (row-major tile order) -> q [N, K]."""
    t = q_tiles.reshape(N // 16, K // 16, 16, 16)
    return t.transpose(0, 2, 1, 3).reshape(N, K)


def rotated_weight(q: np.ndarray, unit: float, s_row_f16: np.ndarray, code: str = "t3") -> np.ndarray:
    """§6.7: w~ = fl32(fl32(fl32(q - c) * unit) * s_row), left to right in fp32."""
    c = np.float32(CODES[code][2] / 256.0)
    v = (q.astype(np.float32) - c) * np.float32(unit)
    return v * s_row_f16.astype(np.float32)[:, None]


def unpack_signs(words: np.ndarray, n: int) -> np.ndarray:
    """§5.5: sign i is bit (i mod 32) of word i // 32; 1 means -1."""
    w = np.asarray(words, dtype=np.uint32)
    bits = (w[np.arange(n) // 32] >> (np.arange(n) % 32).astype(np.uint32)) & 1
    return np.where(bits == 1, -1.0, 1.0)


def had_blocks(x: np.ndarray, b: int, axis: int = -1) -> np.ndarray:
    """Apply orthonormal Sylvester Hadamard H_b to consecutive blocks of length b along axis (fp64)."""
    x = np.moveaxis(np.asarray(x, dtype=np.float64), axis, -1)
    n = x.shape[-1]
    assert n % b == 0 and (b & (b - 1)) == 0
    y = x.reshape(*x.shape[:-1], n // b, b).copy()
    h = 1
    while h < b:
        y = y.reshape(*y.shape[:-1], b // (2 * h), 2, h)
        a, c = y[..., 0, :].copy(), y[..., 1, :].copy()
        y[..., 0, :], y[..., 1, :] = a + c, a - c
        y = y.reshape(*y.shape[:-3], b)
        h *= 2
    y = y / np.sqrt(b)
    return np.moveaxis(y.reshape(*x.shape[:-1], n), -1, axis)


def original_weight(Wt: np.ndarray, sig_in: np.ndarray, rot_in: int, sig_out: np.ndarray, rot_out: int) -> np.ndarray:
    """§7.2: W = diag(s_out) · had_out · W~ · had_in · diag(s_in)  (fp64)."""
    W = had_blocks(Wt.astype(np.float64), rot_out, axis=0) * sig_out[:, None]
    W = had_blocks(W, rot_in, axis=1) * sig_in[None, :]
    return W


def linear_rotated(x: np.ndarray, Wt: np.ndarray, sig_in, rot_in, sig_out, rot_out) -> np.ndarray:
    """W x = R_out^-1( W~ · R_in(x) ), R(x) = had(s ⊙ x), R^-1(y) = s ⊙ had(y). x: [M, K] -> [M, N]."""
    xr = had_blocks(x.astype(np.float64) * sig_in[None, :], rot_in, axis=1)
    yt = xr @ Wt.astype(np.float64).T
    return had_blocks(yt, rot_out, axis=1) * sig_out[None, :]


def swiglu_limit(h: np.ndarray, limit: float) -> np.ndarray:
    """vLLM SiluAndMulWithClamp: gate = clamp(max=L), up = clamp(-L, L), silu(gate) * up."""
    d = h.shape[-1] // 2
    g, u = h[..., :d], h[..., d:]
    if limit > 0:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    return g / (1.0 + np.exp(-g)) * u
