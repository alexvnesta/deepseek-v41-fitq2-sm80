"""Decode one Modcall F2 FITQ-t3 expert and compare with DeepSeek's official 1214 MXFP4 expert.

Validates: tile layout, SyAv decode, unit/centre/s_row arithmetic, Hadamard block sizes,
sign-bit layout, and Modcall's per-layer packing (manifest offsets), end to end.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
sys.path.insert(0, str(ROOT / "tools"))
from fitq_ref import decode_syav_tiles, original_weight, rotated_weight, tiles_to_matrix, unpack_signs  # noqa: E402
from hf_tensor_fetch import dequant_mxfp4, fetch_tensors  # noqa: E402

HOST = "ubuntuserver.local"
MDIR = "/home/alex/dsv41-a100-qual-20261125/models/Modcall-DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3/fitq_t3"
OFFICIAL = ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "8108c1f477ea07125394e8be834696f6f9b13cfe")


def remote_bytes(path: str, off: int, length: int) -> bytes:
    cmd = ["ssh", "-o", "BatchMode=yes", HOST,
           f"python3 -c \"import sys;f=open('{path}','rb');f.seek({off});sys.stdout.buffer.write(f.read({length}))\""]
    b = subprocess.run(cmd, check=True, capture_output=True).stdout
    assert len(b) == length, (len(b), length)
    return b


def part(path, p, dtype):
    return np.frombuffer(remote_bytes(path, p[0], p[1]), dtype=dtype)


def main(layer: int = 2, local_idx: int = 0, manifest="manifest.json"):
    m = json.loads(Path(manifest).read_text())
    L = m["layers"][str(layer)]
    e = L["experts"][local_idx]
    oid = int(e["orig_expert_id"])
    lf = f"{MDIR}/{L['file']}"
    sf = f"{MDIR}/{m['signs_file']}"
    print(f"layer {layer} local {local_idx} -> official expert {oid}")

    ix_path = "/mnt/ple/dsv41-engram/model.safetensors.index.json"
    ix_size = int(subprocess.run(["ssh", HOST, f"stat -c %s {ix_path}"], capture_output=True, text=True).stdout)
    ix = json.loads(remote_bytes(ix_path, 0, ix_size))["weight_map"]
    pre = f"layers.{layer}.ffn.experts.{oid}."
    names = [pre + s for s in ("w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale")]
    off = fetch_tensors(*OFFICIAL, ix[names[0]], names)
    w1 = dequant_mxfp4(off[names[0]][0], off[names[1]][0])
    w3 = dequant_mxfp4(off[names[2]][0], off[names[3]][0])
    w2 = dequant_mxfp4(off[names[4]][0], off[names[5]][0])
    ref_gu = np.concatenate([w1, w3], axis=0)  # gate rows first, then up (§8.2)

    results = {}
    for proj, ref in (("gate_up", ref_gu), ("down", w2)):
        t = e[proj]
        N, K = t["shape"]
        st = part(lf, t["parts"]["streams"], np.uint32).reshape(N // 16, K // 16, 24)
        sr = part(lf, t["parts"]["s_row"], np.float16)
        os_ = part(lf, t["parts"]["out_signs"], np.uint32)
        si_rec = m["signs_tensors"][t["sign_in"]]
        si = part(sf, si_rec["parts"]["bits"], np.uint32)
        q = tiles_to_matrix(decode_syav_tiles(st, t["code"]), N, K)
        Wt = rotated_weight(q, t["unit"], sr, t["code"])
        W = original_weight(Wt, unpack_signs(si, K), t["rot_in"], unpack_signs(os_, N), t["rot_out"])
        cos = float((W * ref).sum() / np.linalg.norm(W) / np.linalg.norm(ref))
        rel = float(np.linalg.norm(W - ref) / np.linalg.norm(ref))
        results[proj] = (cos, rel)
        print(f"{proj:8s} shape {N}x{K}  cosine {cos:.5f}  rel_err {rel:.4f}  |W| {np.linalg.norm(W):.2f} |ref| {np.linalg.norm(ref):.2f}")
    return results


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
