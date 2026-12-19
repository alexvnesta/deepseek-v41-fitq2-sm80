"""Check the t3 decoder against the normative FORMAT.md §6.8 test vector."""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ref"))
from fitq_ref import decode_syav_tiles, rotated_weight  # noqa: E402


def xorshift_words(n, x=0x12345678):
    out = []
    for _ in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(x)
    return np.array(out, dtype=np.uint32)


def test_t3_vector():
    w = xorshift_words(24)
    assert w[0] == 0x87985AA5 and w[23] == 0xCF4BA921
    q = decode_syav_tiles(w[None, :], "t3")[0]
    expect_first = [246, 172, 230, 149, 124, 140, 148, 104, 18, 62, 26, 238, 182, 120, 57, 90]
    assert list(q[:16]) == expect_first, list(q[:16])
    assert int(q.astype(np.int64).sum()) == 33981
    check = int(((np.arange(256, dtype=np.int64) + 1) * q.astype(np.int64)).sum() % 2**32)
    assert check == 0x0040FF36, hex(check)
    unit = struct.unpack("<f", struct.pack("<I", 0x3CAB35F1))[0]
    srow = np.array([0x3555], dtype=np.uint16).view(np.float16)
    wt = rotated_weight(q[None, :8], unit, srow, "t3")[0]
    bits = [struct.unpack("<I", struct.pack("<f", float(v)))[0] for v in wt]
    expect = [0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7]
    assert bits == expect, [hex(b) for b in bits]


if __name__ == "__main__":
    test_t3_vector()
    print("t3 spec vector: PASS (q, sum, check, w[0:8] bit-exact)")
