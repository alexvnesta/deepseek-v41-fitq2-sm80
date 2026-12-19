"""NumPy reference for FITQ 1.0 t3 decode + DeepSeek-V4.1 routed-expert MoE math.

Written from Morrowmake/fitq FORMAT.md (FITQ spec v1, CC BY 4.0):
  §6.1 streams/tiles, §6.2 SyAv decoder, §6.7 value arithmetic, §7 rotation and signs.
This is the correctness oracle for the CUDA extension, not a fast path.
"""
from __future__ import annotations

import numpy as np

# §6.2 SyAv constants (t2 / t2p5 / t3)
SYAV_K = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=np.uint32)
SYAV_M = np.uint32(0x87878787)

# code type -> (kS, W words per 256-value tile, centre256)
CODES = {"t2": (8, 16, 32347), "t2p5": (10, 20, 32347), "t3": (12, 24, 32347)}


def decode_syav_tiles(streams: np.ndarray, code: str = "t3") -> np.ndarray:
    """Decode 16x16 tiles. streams: uint32 [..., W]. Returns uint8 q [..., 256] in tile order
    (value p = 4*t + v is row p // 16, column p % 16)."""
    kS, W, _ = CODES[code]
    st = np.ascontiguousarray(streams, dtype=np.uint32)
    assert st.shape[-1] == W
    lead = st.shape[:-1]
    st = st.reshape(-1, W)
    B = 64 * kS  # 64 steps per tile
    ext = np.concatenate([st, st[:, :2]], axis=1).astype(np.uint64)  # wrap for tail-biting reads
    q = np.empty((st.shape[0], 256), dtype=np.uint8)
    for t in range(64):
        e = (t + 1) * kS
        s = (e - 32) % B  # first bit of the 32-bit window (MSB-first, oldest bit most significant)
        wi, sh = s >> 5, s & 31
        if sh == 0:
            x = ext[:, wi]
        else:
            x = ((ext[:, wi] << sh) | (ext[:, wi + 1] >> (32 - sh))) & 0xFFFFFFFF
        x = x.astype(np.uint32)
        r1 = (x * SYAV_K[t & 3]).astype(np.uint32)
        r = ((r1 & SYAV_M) * np.uint32(0x11) + r1).astype(np.uint32)
        for v in range(4):
            q[:, 4 * t + v] = ((r >> np.uint32(8 * v)) & np.uint32(0xFF)).astype(np.uint8)
    return q.reshape(*lead, 256)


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
