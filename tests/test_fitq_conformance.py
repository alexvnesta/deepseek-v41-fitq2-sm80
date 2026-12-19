"""FITQ 1.0 conformance test for _fitq_C (FORMAT.md §6, §7, §9, §11.2).

  python3 tests/test_fitq_conformance.py --cpu-only                        # oracle vs the spec vectors, anywhere
  VLLM_DSV41_FITQ_EXT=/out/_fitq_C.so python3 tests/test_fitq_conformance.py --fork /fork     # full, on a GPU

Sections
  1. §6.8 vectors: the NumPy oracle (bit-by-bit transliteration of the normative §6.6 decoder) reproduces all 19
     vectors: q[0:64] (q[0:32] for ring 32), sum, check, the §6.7 weights w[0:8], and the pad-bit rule.
  2. Decode op on the GPU (the step decoder the general kernel uses): all 256 values of each of the seven vector
     tiles, random tiles of every code type, and the all-zero invariant.
  3. Fused kernel against an fp64 A8 oracle (§9.2) on synthetic layers: each of the seven code types as a uniform
     layer, per-expert mixed codes (gu_code_id == dn_code_id == -1, code read from meta[e, stage, 0]), gate_up rot_in
     in {1, 128, 1024, 4096}, rot_out in {1, 128}, down rot_in in {1, 128, 256}, null sign pointers whenever the
     rotation block is 1, hot (-1) experts, bf16 and fp32 routing weights, unaligned x / out.
     The fast path must be taken for uniform t2 / t2p5 / t3 layers and the general path otherwise; both paths are
     checked where both apply. Determinism and CUDA-graph replay are checked on each path.
Pass bar per case (same as the hill-climb gate): rel_err < 3e-3 and cosine >= 0.99999 for batches of >= 30 tokens;
smaller batches use rel_err < 8e-3 and cosine >= 0.9999 (see SMALL_M below).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
from fitq_ref import CODE_NAMES, CODES, check_pad_bits, decode_ring, decode_tiles  # noqa: E402

UNITS = {"t2": 0x3C99E99B, "t2p5": 0x3CA84241, "t3": 0x3CAB35F1, "t3p5": 0x3E14F4B8, "t4": 0x3DF62ACF,
         "t5": 0x3D073D59, "t6": 0x3D16A4F8}  # §6.7 default units (fp32 bits)
KNOB_FORCE_GENERAL, KNOB_LAST_PATH, KNOB_PASS_KIB = 7, 8, 9
REL_MAX, COS_MIN = 3e-3, 0.99999
# Batches below this size get the small-batch bar: a single A8 rounding flip against an oracle whose Hadamard
# rounds differently (allowed, §9.4) is amplified by the second quantization to ~5e-3 for that token.
SMALL_M, SMALL_REL_MAX, SMALL_COS_MIN = 30, 8e-3, 0.9999
FAILS: list[str] = []
VERBOSE = False


def check(ok: bool, what: str) -> bool:
    if not ok:
        FAILS.append(what)
        print(f"  FAIL: {what}")
    return ok


def f32(bits: int) -> np.float32:
    return np.array([bits], dtype=np.uint32).view(np.float32)[0]


# ------------------------------------------------------------------------------------------ 1. spec vectors
def parse_vectors():
    txt = (ROOT / "ref" / "FORMAT.md").read_text()
    blk = txt[txt.index("<!-- vectors:begin -->"):txt.index("<!-- vectors:end -->")]
    out = []
    for b in blk.split("\n\n"):
        lines = [ln for ln in b.strip().splitlines() if ln and not ln.startswith(("```", "<!--"))]
        if not lines or not lines[0].startswith("code "):
            continue
        hd = lines[0].split()
        v = {"code": hd[1], "nvals": int(hd[3]) if len(hd) > 3 else 256, "words": [], "q": [], "w": []}
        for ln in lines[1:]:
            key, *rest = ln.split()
            if key == "words":
                v["words"] += [int(x, 16) for x in rest]
            elif key.startswith("q["):
                v["q"] += [int(x) for x in rest]
            elif key == "sum":
                v["sum"] = int(rest[0])
            elif key == "check":
                v["check"] = int(rest[0], 16)
            elif key == "unit":
                v["unit"] = int(rest[0].split(":")[1], 16)
            elif key == "srow":
                v["srow"] = int(rest[0], 16)
            elif key.startswith("w["):
                v["w"] += [int(x, 16) for x in rest]
        out.append(v)
    return out


def test_vectors():
    vecs = parse_vectors()
    print(f"[1] §6.8 vectors: {len(vecs)} parsed")
    check(len(vecs) == 19, "expected 19 spec vectors")
    check(sorted({v["code"] for v in vecs if v["nvals"] == 256}) == sorted(CODE_NAMES), "a 256-value tile per code")
    for v in vecs:
        tag = f"{v['code']} ring {v['nvals']}"
        words = np.array(v["words"], dtype=np.uint32)
        q = decode_ring(words, v["code"], v["nvals"])
        ok = list(q[:len(v["q"])]) == v["q"]
        ok &= int(q.astype(np.int64).sum()) == v["sum"]
        ok &= (sum((p + 1) * int(x) for p, x in enumerate(q)) & 0xFFFFFFFF) == v["check"]
        ok &= check_pad_bits(words, v["code"], v["nvals"])
        if v["w"]:  # §6.7: ((float)q - c) * unit * s_row, left to right in fp32
            c = np.float32(CODES[v["code"]][2] / 256.0)
            srow = np.array([v["srow"]], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
            wt = ((q[:8].astype(np.float32) - c) * f32(v["unit"])) * srow
            ok &= list(wt.astype(np.float32).view(np.uint32)) == v["w"]
        if v["nvals"] == 256:  # the vectorised tile decoder used for the big cases agrees with the ring decoder
            ok &= np.array_equal(decode_tiles(words[None], v["code"])[0], q)
            ok &= not decode_tiles(np.zeros((1, len(words)), np.uint32), v["code"]).any()
        check(bool(ok), f"vector {tag}")
    print(f"    oracle reproduces q / sum / check / w[0:8] / pad bits: {'ok' if not FAILS else 'see failures'}")
    return vecs


# ------------------------------------------------------------------------------------------ 2. GPU decode op
def test_decode_op(ops, dev, vecs):
    import torch

    print("[2] decode op (general-path step decoder)")
    rng = np.random.default_rng(7)
    for cid, code in enumerate(CODE_NAMES):
        check(int(ops.fitq_code_id(code)) == cid, f"fitq_code_id({code})")
        W = CODES[code][1]
        v = next(x for x in vecs if x["code"] == code and x["nvals"] == 256)
        rnd = rng.integers(0, 2**32, size=(4096, W), dtype=np.uint64).astype(np.uint32)
        tiles = np.concatenate([np.array(v["words"], np.uint32)[None], np.zeros((1, W), np.uint32), rnd])
        q = ops.fitq_debug_decode(torch.from_numpy(tiles.view(np.int32)).to(dev), cid).cpu().numpy()
        ok = list(q[0][:64]) == v["q"] and int(q[0].astype(np.int64).sum()) == v["sum"]
        ok &= (sum((p + 1) * int(x) for p, x in enumerate(q[0])) & 0xFFFFFFFF) == v["check"]
        check(bool(ok), f"decode op {code}: §6.8 tile (256 values: q[0:64], sum, check)")
        check(not q[1].any(), f"decode op {code}: all-zero invariant")
        check(np.array_equal(q, decode_tiles(tiles, code)), f"decode op {code}: 4098 tiles == oracle")
        print(f"    {code:5s} W={W:2d}  vector / zero / 4096 random tiles: ok" if not FAILS else f"    {code}: FAILED")


# ------------------------------------------------------------------------------------------ 3. fused kernel
def had(x, b: int):
    """Orthonormal Sylvester Hadamard on consecutive blocks of b along the last axis (torch, fp64)."""
    import torch

    if b == 1:
        return x
    n = x.shape[-1]
    y = x.reshape(*x.shape[:-1], n // b, b)
    h = 1
    while h < b:
        y = y.reshape(*y.shape[:-1], b // (2 * h), 2, h)
        y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], dim=-2).reshape(*y.shape[:-3], b)
        h *= 2
    return (y / math.sqrt(b)).reshape(x.shape)


def a8(v):
    """§9.2 step 2 in its fp32 order: amax = max|x~|, s = fl32(127 / amax), a = clamp(RNE(fl32(x~ * s)), +-127).
    (Unrotated bf16 inputs sit on a coarse grid where exact .5 ties are common, so the order matters.)"""
    import torch

    v32 = v.float()
    amax = v32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s = torch.tensor(127.0, dtype=torch.float32, device=v.device) / amax
    a = torch.clamp(torch.round(v32 * s), -127, 127)
    return a.double() * (amax.double() / 127.0)


class SynLayer:
    """A synthetic routed-expert layer in the hook's packed form (ptrs / meta / units / expert_map)."""

    def __init__(self, dev, D, I, codes_gu, codes_dn, n_hot, seed):
        import torch

        self.dev, self.D, self.I, self.E, self.n_hot = dev, D, I, len(codes_gu), n_hot
        self.codes_gu, self.codes_dn = codes_gu, codes_dn
        rng = np.random.default_rng(seed)
        self.keep = []
        self.exp = []
        for e in range(self.E):
            ent = {}
            for st, (code, N, K) in enumerate(((codes_gu[e], 2 * I, D), (codes_dn[e], D, I))):
                W = CODES[code][1]
                words = rng.integers(0, 2**32, size=(N // 16, K // 16, W), dtype=np.uint64).astype(np.uint32)
                if e == 0 and st == 0:
                    words[:2] = 0  # all-zero tiles are legal streams (q == 0)
                srow = rng.uniform(0.5, 1.5, size=N).astype(np.float16)
                unit = np.float32(f32(UNITS[code]) * (2.0 / math.sqrt(K)))
                q = decode_tiles(words, code).reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K)
                wt = ((q.astype(np.float32) - np.float32(CODES[code][2] / 256.0)) * unit) * srow.astype(np.float32)[:, None]
                osign = rng.integers(0, 2**32, size=(N + 31) // 32, dtype=np.uint64).astype(np.uint32)
                isign = rng.integers(0, 2**32, size=(K + 31) // 32, dtype=np.uint64).astype(np.uint32)
                t_words = torch.from_numpy(words.view(np.int32).reshape(-1)).to(dev)
                t_srow = torch.from_numpy(srow).to(dev)
                t_os = torch.from_numpy(osign.view(np.int32)).to(dev)
                t_is = torch.from_numpy(isign.view(np.int32)).to(dev)
                self.keep += [t_words, t_srow, t_os, t_is]
                ent[st] = dict(code=code, N=N, K=K, unit=float(unit), wt=torch.from_numpy(wt).to(dev).double(),
                               words=t_words, srow=t_srow, os=t_os, isg=t_is,
                               os_pm=self._pm(osign, N), is_pm=self._pm(isign, K))
            self.exp.append(ent)
        gs = rng.integers(0, 2**32, size=(D + 31) // 32, dtype=np.uint64).astype(np.uint32)
        self.gsign = torch.from_numpy(gs.view(np.int32)).to(dev)
        self.gsign_pm = self._pm(gs, D)
        self.emap = torch.tensor([-1] * n_hot + list(range(self.E)), dtype=torch.int32, device=dev)
        for t in self.keep + [self.gsign]:
            assert t.data_ptr() % 16 == 0

    def _pm(self, words, n):
        import torch

        i = np.arange(n)
        bits = (words[i // 32] >> (i % 32).astype(np.uint32)) & 1
        return torch.from_numpy(np.where(bits == 1, -1.0, 1.0)).to(self.dev)

    def packed(self, ops, rot):
        """rot = (gu_rot_in, gu_rot_out, dn_rot_in, dn_rot_out). Sign pointers are null when the block is 1."""
        import torch

        gri, gro, dri, dro = rot
        ptrs = torch.zeros((self.E, 2, 4), dtype=torch.int64)
        meta = torch.zeros((self.E, 2, 6), dtype=torch.int64)
        units = torch.zeros((self.E, 2), dtype=torch.float32)
        for e, ent in enumerate(self.exp):
            for st, (ri, ro) in enumerate(((gri, gro), (dri, dro))):
                x = ent[st]
                sin = self.gsign if st == 0 else x["isg"]
                ptrs[e, st] = torch.tensor([x["words"].data_ptr(), x["srow"].data_ptr(),
                                            sin.data_ptr() if ri > 1 else 0, x["os"].data_ptr() if ro > 1 else 0])
                meta[e, st] = torch.tensor([int(ops.fitq_code_id(x["code"])), x["K"], x["N"], ri, ro, CODES[x["code"]][2]])
                units[e, st] = x["unit"]
        cg, cd = set(self.codes_gu), set(self.codes_dn)
        return dict(ptrs=ptrs.to(self.dev), meta=meta.to(self.dev), units=units.to(self.dev), gu_rot_in=gri,
                    gsign=self.gsign if gri > 1 else torch.zeros((0,), dtype=torch.int32, device=self.dev),
                    gu_code_id=int(ops.fitq_code_id(next(iter(cg)))) if len(cg) == 1 else -1,
                    dn_code_id=int(ops.fitq_code_id(next(iter(cd)))) if len(cd) == 1 else -1)

    def reference(self, x, ids, w, rot, limit):
        """fp64 A8 route (§9.2) per routed (token, expert) pair, summed with the routing weights."""
        import torch

        gri, gro, dri, dro = rot
        xd = x.double()
        out = torch.zeros_like(xd)
        ones_d = torch.ones(self.D, dtype=torch.float64, device=self.dev)
        xr = a8(had(xd * (self.gsign_pm if gri > 1 else ones_d), gri))
        emap = self.emap.cpu().numpy()
        ids_np = ids.cpu().numpy()
        for e, ent in enumerate(self.exp):
            g, d = ent[0], ent[1]
            sel = np.argwhere(emap[ids_np] == e)
            if len(sel) == 0:
                continue
            rows = torch.from_numpy(sel[:, 0]).to(self.dev)
            cols = torch.from_numpy(sel[:, 1]).to(self.dev)
            h = had(xr[rows] @ g["wt"].T, gro)
            if gro > 1:
                h = h * g["os_pm"]
            gate, up = h[:, :self.I], h[:, self.I:]
            if limit > 0:
                gate = gate.clamp(max=limit)
                up = up.clamp(-limit, limit)
            a = gate * torch.sigmoid(gate) * up
            if dri > 1:
                a = a * d["is_pm"]
            y = had(a8(had(a, dri)) @ d["wt"].T, dro)
            if dro > 1:
                y = y * d["os_pm"]
            out.index_add_(0, rows, y * w.double()[rows, cols][:, None])
        return out


def run_fused(ops, layer, pk, x, ids, w, limit, out=None, ws=None):
    import torch

    M, T = ids.shape
    if ws is None:
        ws = torch.empty((int(ops.fitq_moe_workspace_size(max(M, 1), layer.D, layer.I, T, layer.E)),),
                         dtype=torch.int32, device=layer.dev)
    out = torch.empty_like(x) if out is None else out
    ops.fitq_moe_fused(x, ids, w, pk["ptrs"], pk["meta"], pk["units"], layer.emap, pk["gsign"], pk["gu_rot_in"],
                       layer.I, limit, out, ws, pk["gu_code_id"], pk["dn_code_id"])
    return out


def test_fused(ops, dev):
    import torch

    print("[3] fused kernel vs fp64 A8 oracle (synthetic layers; D=4096, I=256, top-k 3, 5 FITQ + 2 hot experts)")
    D, I, T, LIMIT = 4096, 256, 3, 10.0
    torch.manual_seed(11)
    gen = torch.Generator(device="cpu").manual_seed(5)
    worst = {1: 0.0, 2: 0.0}
    ncase = 0

    def one(layer, rot, M, tag, expect_fast, w_bf16=False, unaligned=False):
        nonlocal ncase
        pk = layer.packed(ops, rot)
        Kl = layer.E + layer.n_hot
        xs = (torch.randn(M + 1, D, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        x = xs[:M] if not unaligned else xs.reshape(-1)[1:1 + M * D].reshape(M, D).contiguous()
        ids = torch.stack([torch.randperm(Kl, generator=gen)[:T] for _ in range(M)]).to(torch.int32).to(dev)
        if M >= 3:
            ids[1] = torch.tensor([0, 1, 0], dtype=torch.int32)[:T]  # a token routed to hot experts only -> zeros
        w = torch.softmax(torch.randn(M, T, generator=gen), -1).to(dev)
        if w_bf16:
            w = w.to(torch.bfloat16)
        ref = layer.reference(x.float(), ids, w.float(), rot, LIMIT)
        for force in ((0, 1) if expect_fast else (0,)):
            ops.fitq_moe_debug_knob(KNOB_FORCE_GENERAL, force)
            out = run_fused(ops, layer, pk, x, ids, w, LIMIT).double()
            path = int(ops.fitq_moe_debug_knob(KNOB_LAST_PATH, 0))
            ops.fitq_moe_debug_knob(KNOB_FORCE_GENERAL, 0)
            want = 1 if (expect_fast and not force) else 2
            rel = float((out - ref).norm() / ref.norm().clamp_min(1e-30))
            cos = float((out * ref).sum() / (out.norm() * ref.norm()).clamp_min(1e-30))
            rmax, cmin = (REL_MAX, COS_MIN) if M >= SMALL_M else (SMALL_REL_MAX, SMALL_COS_MIN)
            ok = rel < rmax and cos >= cmin and path == want and bool(torch.isfinite(out).all())
            if M >= 3:
                ok &= not bool(out[1].any())
            if M >= SMALL_M:
                worst[path] = max(worst.get(path, 0.0), rel)
            ncase += 1
            if VERBOSE:
                print(f"      {tag} M={M} {'fast' if path == 1 else 'general'}: rel {rel:.2e} cos {cos:.7f}")
            check(ok, f"{tag} M={M} path={'fast' if path == 1 else 'general'} (want {'fast' if want == 1 else 'general'}) "
                      f"rel {rel:.2e} cos {cos:.7f}")
        return pk

    base_rot = (1024, 128, 128, 128)
    layers = {}
    for cid, code in enumerate(CODE_NAMES):  # uniform layers, one per code type
        layers[code] = SynLayer(dev, D, I, [code] * 5, [code] * 5, 2, 100 + cid)
        for M in (1, 7, 70):
            one(layers[code], base_rot, M, f"uniform {code}", expect_fast=cid <= 2)
        print(f"    uniform {code:5s}: M=1,7,70 {'fast + general' if cid <= 2 else 'general'}: "
              f"{'ok' if not FAILS else 'see failures'}")
    # uniform layers with different gate_up / down SyAv codes still take the fast path
    cross = SynLayer(dev, D, I, ["t2"] * 5, ["t2p5"] * 5, 2, 150)
    one(cross, base_rot, 40, "gate_up t2 / down t2p5", expect_fast=True)
    # split-trellis gate_up with SyAv down: general path
    one(SynLayer(dev, D, I, ["t4"] * 5, ["t3"] * 5, 2, 151), base_rot, 40, "gate_up t4 / down t3", expect_fast=False)
    # per-expert mixed codes: layer ids are -1, the code comes from meta[e, stage, 0]
    mixed = SynLayer(dev, D, I, ["t2", "t3p5", "t3", "t6", "t5"], ["t4", "t2p5", "t5", "t3", "t3p5"], 2, 160)
    pkm = None
    for M in (1, 7, 70):
        pkm = one(mixed, base_rot, M, "mixed codes", expect_fast=False)
    check(pkm["gu_code_id"] == -1 and pkm["dn_code_id"] == -1, "mixed layer reports code id -1")
    print(f"    mixed per-expert codes (gu/dn id -1): {'ok' if not FAILS else 'see failures'}")
    # rotation boundaries (null sign pointers whenever a block is 1)
    for gri in (1, 128, 1024, 4096):
        for gro in (1, 128):
            for dri, dro in ((1, 1), (128, 128), (256, 128), (128, 1)):
                rot = (gri, gro, dri, dro)
                one(layers["t3"], rot, 40, f"t3 rot {rot}", expect_fast=True)
                one(layers["t5"], rot, 40, f"t5 rot {rot}", expect_fast=False)
    one(mixed, (1, 1, 1, 1), 40, "mixed rot (1, 1, 1, 1)", expect_fast=False)
    one(mixed, (4096, 128, 256, 128), 40, "mixed rot (4096, 128, 256, 128)", expect_fast=False)
    print(f"    rot_in {{1,128,1024,4096}} x rot_out {{1,128}} x down {{1,128,256}}: {'ok' if not FAILS else 'see failures'}")
    # bf16 routing weights, unaligned x, prefill-sized batch (64-row tiles), limit off
    one(layers["t3"], base_rot, 33, "t3 bf16 weights", expect_fast=True, w_bf16=True)
    one(layers["t2p5"], base_rot, 33, "t2p5 unaligned x", expect_fast=True, unaligned=True)
    one(layers["t2"], base_rot, 300, "t2 prefill", expect_fast=True)
    one(layers["t2p5"], base_rot, 300, "t2p5 prefill", expect_fast=True)
    one(layers["t6"], base_rot, 300, "t6 prefill", expect_fast=False)
    one(mixed, base_rot, 300, "mixed prefill", expect_fast=False)

    # large-batch machinery at small sizes: shrink the pass budget so the down GEMM + combine run in several
    # output-row passes and the general path chunks its gate_up output; results must be bit-identical to one pass.
    for layer, tag, Ms in ((layers["t3"], "fast t3", (70, 300)), (layers["t2p5"], "fast t2p5", (40,)),
                           (mixed, "general mixed", (70, 300))):
        pk = layer.packed(ops, base_rot)
        for M in Ms:
            x = (torch.randn(M, D, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
            ids = torch.stack([torch.randperm(layer.E + layer.n_hot, generator=gen)[:T] for _ in range(M)]).to(torch.int32).to(dev)
            w = torch.softmax(torch.randn(M, T, generator=gen), -1).to(dev)
            single = run_fused(ops, layer, pk, x, ids, w, LIMIT).clone()
            ws1 = int(ops.fitq_moe_workspace_size(M, D, I, T, layer.E))
            old = int(ops.fitq_moe_debug_knob(KNOB_PASS_KIB, 256))
            ws2 = int(ops.fitq_moe_workspace_size(M, D, I, T, layer.E))
            multi = run_fused(ops, layer, pk, x, ids, w, LIMIT).clone()
            ops.fitq_moe_debug_knob(KNOB_PASS_KIB, old)
            ref = layer.reference(x.float(), ids, w.float(), base_rot, LIMIT)
            rel = float((multi.double() - ref).norm() / ref.norm())
            check(bool(torch.equal(single, multi)) and ws2 < ws1 and rel < REL_MAX,
                  f"{tag} M={M}: multi-pass == single pass (rel {rel:.2e}, workspace {ws1} -> {ws2} words)")
    print(f"    multi-pass down / chunked gate_up bit-identical to single pass: {'ok' if not FAILS else 'see failures'}")

    # determinism + CUDA graph replay on each path
    for layer, tag in ((layers["t3"], "fast t3"), (layers["t2"], "fast t2"), (mixed, "general mixed")):
        pk = layer.packed(ops, base_rot)
        for M in (1, 40):
            x = (torch.randn(M, D, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
            ids = torch.stack([torch.randperm(layer.E + layer.n_hot, generator=gen)[:T] for _ in range(M)]).to(torch.int32).to(dev)
            w = torch.softmax(torch.randn(M, T, generator=gen), -1).to(dev)
            ws = torch.empty((int(ops.fitq_moe_workspace_size(M, D, I, T, layer.E)),), dtype=torch.int32, device=dev)
            o1 = run_fused(ops, layer, pk, x, ids, w, LIMIT, ws=ws).clone()
            o2 = run_fused(ops, layer, pk, x, ids, w, LIMIT, ws=ws).clone()
            out = torch.empty_like(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run_fused(ops, layer, pk, x, ids, w, LIMIT, out=out, ws=ws)
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            check(bool(torch.equal(o1, o2)) and bool(torch.equal(out, o1)), f"{tag} M={M}: deterministic + graph replay")
    print(f"    determinism + CUDA-graph replay (fast t3, fast t2, general mixed): {'ok' if not FAILS else 'see failures'}")
    print(f"    {ncase} kernel-vs-oracle cases; worst rel_err at M >= {SMALL_M}: fast {worst[1]:.2e}, "
          f"general {worst[2]:.2e} (bar {REL_MAX:.0e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fork", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)  # accepted for tools/remote_py.sh symmetry; unused
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    global VERBOSE
    VERBOSE = a.verbose
    vecs = test_vectors()
    if not a.cpu_only:
        import torch

        spec = importlib.util.spec_from_file_location("dsv41_fitq_moe", a.fork / "patches" / "dsv41_fitq_moe.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ops = mod._load_fitq_ops()
        dev = torch.device("cuda", 0)
        print(f"extension: {os.environ.get('VLLM_DSV41_FITQ_EXT', '(default)')}")
        test_decode_op(ops, dev, vecs)
        test_fused(ops, dev)
    print("CONFORMANCE_RESULT:", "PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    for f in FAILS[:40]:
        print("  -", f)
    sys.exit(0 if not FAILS else 1)


if __name__ == "__main__":
    main()
