#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Post-conversion zero-copy Track B MTP expert compressor for DeepSeek-V4.1 FITQ 2.0.

Takes a completed FITQ 2.0 DeepSeek-V4.1 checkpoint (whose ``mtp.{0..2}.ffn.experts.*``
are stored as verbatim ``exact`` MXFP4 = 7.22 GB) and emits a symlinked overlay folder
replacing ONLY the 3 x 128 MTP routed experts with FITQ 2.0 ``packed`` fused
``gate_up``/``down`` tensors (e.g. ``fq2`` = ~3.45 GB or ``fq2p5`` = ~4.31 GB, saving
``+1.4..1.8 GiB/GPU`` on 2x A100 80GB while preserving exact MXFP8 MTP attn/shared/heads).

Uses ``fitq``'s native GPU trellis encoder (``H = I``, ``rot_in = 128``, ``rot_out = 1``)
and re-signs ``fitq_manifest.json`` (``weights_sha256`` + ``signature``) and
``model.safetensors.index.json`` so ``fitq verify`` passes 100%.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

MTP_EXPERT_RE = re.compile(
    r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$"
)


def _read_st_header(path: Path) -> tuple[dict[str, Any], int]:
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        raw = f.read(hlen)
    return json.loads(raw.decode("utf-8")), 8 + hlen


def _pread_bytes(path: Path, offset: int, nbytes: int) -> bytes:
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            n = os.preadv(fd, [mv[got:]], offset + got)
            if n <= 0:
                raise EOFError(f"Short pread on {path} at {offset + got}")
            got += n
        return bytes(buf)
    finally:
        os.close(fd)


def _write_fitq2_shard(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
    snapshot: str = "2.0",
) -> dict[str, Any]:
    aligned, tiny = [], []
    for name, dt, sh, raw in entries:
        if len(raw) >= 256 or name.endswith((".streams", ".q", ".s_row", ".scales")):
            aligned.append((name, dt, sh, raw))
        else:
            tiny.append((name, dt, sh, raw))
    ordered = aligned + tiny
    header: dict[str, Any] = {
        "__metadata__": {
            "format": "fitq",
            "version": snapshot,
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        }
    }
    chunks: list[bytes] = []
    pos = 0
    pad_idx = 0
    for name, dt, sh, raw in ordered:
        need_align = len(raw) >= 256 or name.endswith((".streams", ".q", ".s_row", ".scales"))
        if need_align and (pos % 256) != 0:
            pad_len = 256 - (pos % 256)
            header[f"__fitq_pad_{pad_idx}"] = {
                "dtype": "U8",
                "shape": [pad_len],
                "data_offsets": [pos, pos + pad_len],
            }
            chunks.append(b"\x00" * pad_len)
            pos += pad_len
            pad_idx += 1
        header[name] = {"dtype": dt, "shape": sh, "data_offsets": [pos, pos + len(raw)]}
        chunks.append(raw)
        pos += len(raw)

    def _enc(h: dict[str, Any]) -> bytes:
        b = json.dumps(h, sort_keys=True, separators=(",", ":")).encode("utf-8")
        rem = (8 + len(b)) % 256
        if rem:
            b += b" " * (256 - rem)
        return b

    hb = _enc(header)
    tot = 8 + len(hb) + pos
    if tot % 16384 != 0:
        sp = 16384 - (tot % 16384)
        for _ in range(16):
            h2 = dict(header)
            h2["__fitq_shard_pad"] = {
                "dtype": "U8",
                "shape": [sp],
                "data_offsets": [pos, pos + sp],
            }
            hb2 = _enc(h2)
            tot2 = 8 + len(hb2) + pos + sp
            if tot2 % 16384 == 0:
                header, hb = h2, hb2
                chunks.append(b"\x00" * sp)
                pos += sp
                break
            sp += 16384 - (tot2 % 16384)
        else:
            raise RuntimeError("Failed to solve 16 KiB shard alignment")

    hasher = hashlib.sha256()
    with open(path, "wb") as f:
        lb = struct.pack("<Q", len(hb))
        f.write(lb)
        hasher.update(lb)
        f.write(hb)
        hasher.update(hb)
        for c in chunks:
            f.write(c)
            hasher.update(c)
    sz = path.stat().st_size
    assert sz % 16384 == 0
    return {
        "file": path.name,
        "bytes": sz,
        "data_offset": 8 + len(hb),
        "sha256": hasher.hexdigest(),
    }


def _sign_manifest(doc: dict[str, Any]) -> bytes:
    doc["meta"]["signature"] = "0" * 64
    raw = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    doc["meta"]["signature"] = hashlib.sha256(raw).hexdigest()
    return json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _encode_stage_on_gpu(
    stage: int,
    eids: list[int],
    load_mxfp4_fn: Any,
    code: str,
    effort: str | None,
    device_str: str,
    seed: int,
    names_obj: Any,
) -> tuple[list[Any], dict[str, float]]:
    from fitq.format import container as hx
    from fitq.format.codes import CodeChoice, resolve_effort, set_snapshot
    from fitq.format.hadamard import Rotations
    from fitq.format.records import PackedTensor, SignVector

    set_snapshot("2.0")
    dev = torch.device(device_str)
    choice = CodeChoice(code, resolve_effort(code, effort), None, "auto", snapshot="2.0", starts=1)
    rots = Rotations(seed=seed + 1000 * stage, device=dev, max_block_in=128)

    # Probe shapes from expert 0
    w1_0 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eids[0]}.w1")
    w2_0 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eids[0]}.w2")
    I, H = w1_0.shape
    assert w2_0.shape == (H, I)

    gu_sign_key = f"MTP{stage}.in.ffn.experts.gate_up"
    dn_sign_key = f"MTP{stage}.in.ffn.experts.down"
    U_gu = rots.get(gu_sign_key, H)
    U_dn = rots.get(dn_sign_key, I)
    assert U_gu.b == 128 and U_dn.b == 128

    packed_out: list[Any] = [
        hx.pack_record(SignVector(key=gu_sign_key, neg=(U_gu.signs < 0).cpu(), block=U_gu.b), names_obj),
        hx.pack_record(SignVector(key=dn_sign_key, neg=(U_dn.signs < 0).cpu(), block=U_dn.b), names_obj),
    ]

    wmse_gu_list: list[float] = []
    wmse_dn_list: list[float] = []
    t0 = time.monotonic()

    for idx, eid in enumerate(eids):
        if idx == 0:
            w1 = w1_0
            w2 = w2_0
        else:
            w1 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w1")
            w2 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w2")
        w3 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w3")

        # 1. Fused gate_up [2*I, H]
        W_gu = torch.from_numpy(np.concatenate([w1, w3], axis=0)).to(dev)
        Wr_gu = U_gu.fwd(W_gu.double()).float()
        gu_name = f"mtp.layers.{stage}.ffn.experts.{eid}.gate_up"
        q_gu = choice.quantizer(gu_name, fp32_scales=True)
        q_gu.fit(Wr_gu, None)
        q_gu.fit_group(Wr_gu, 0)
        Qr_gu = q_gu.quantize(Wr_gu, 0)
        wmse_gu = float((Wr_gu - Qr_gu).pow(2).sum() / Wr_gu.pow(2).sum().clamp_min(1e-30))
        wmse_gu_list.append(wmse_gu)
        st_gu = q_gu.last_states.reshape((2 * I) // 16, H // 16, choice.nsteps).to(torch.int64).cpu()
        s_gu = q_gu.s.view(-1).to(torch.float32).cpu()
        rec_gu = PackedTensor(
            name=gu_name, layer=-1, shape=(2 * I, H), code=choice.describe(),
            states=st_gu, s_row=s_gu, sign_in=gu_sign_key, rot_in=U_gu.b,
            out_neg=None, rot_out=1, role="mtp",
        )
        packed_out.append(hx.pack_record(rec_gu, names_obj))

        # 2. down [H, I]
        W_dn = torch.from_numpy(w2).to(dev)
        Wr_dn = U_dn.fwd(W_dn.double()).float()
        dn_name = f"mtp.layers.{stage}.ffn.experts.{eid}.down"
        q_dn = choice.quantizer(dn_name, fp32_scales=True)
        q_dn.fit(Wr_dn, None)
        q_dn.fit_group(Wr_dn, 0)
        Qr_dn = q_dn.quantize(Wr_dn, 0)
        wmse_dn = float((Wr_dn - Qr_dn).pow(2).sum() / Wr_dn.pow(2).sum().clamp_min(1e-30))
        wmse_dn_list.append(wmse_dn)
        st_dn = q_dn.last_states.reshape(H // 16, I // 16, choice.nsteps).to(torch.int64).cpu()
        s_dn = q_dn.s.view(-1).to(torch.float32).cpu()
        rec_dn = PackedTensor(
            name=dn_name, layer=-1, shape=(H, I), code=choice.describe(),
            states=st_dn, s_row=s_dn, sign_in=dn_sign_key, rot_in=U_dn.b,
            out_neg=None, rot_out=1, role="mtp",
        )
        packed_out.append(hx.pack_record(rec_dn, names_obj))

        if (idx + 1) % 32 == 0 or (idx + 1) == len(eids):
            print(
                f"  [mtp.{stage} @ {device_str}] {idx + 1}/{len(eids)} experts encoded "
                f"({time.monotonic() - t0:.1f}s) mean_wmse gu={np.mean(wmse_gu_list):.4%} dn={np.mean(wmse_dn_list):.4%}",
                flush=True,
            )

    stats = {
        "mean_wmse_gu": float(np.mean(wmse_gu_list)),
        "max_wmse_gu": float(np.max(wmse_gu_list)),
        "mean_wmse_dn": float(np.mean(wmse_dn_list)),
        "max_wmse_dn": float(np.max(wmse_dn_list)),
        "elapsed_s": time.monotonic() - t0,
    }
    return packed_out, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir", type=Path, help="Completed FITQ 2.0 checkpoint dir (with exact MTP or --drafter omit)")
    ap.add_argument("dst_dir", type=Path, help="Output symlinked MTP overlay dir")
    ap.add_argument("--code", default="fq2", help="Target FITQ 2.0 code for MTP experts (default: fq2)")
    ap.add_argument("--effort", default=None, help="Optional FITQ 2.0 effort override (e.g. keep256, 1x)")
    ap.add_argument("--hf-source", type=Path, default=None, help="Base HF checkpoint dir to inject MTP from (for --drafter omit base models)")
    ap.add_argument("--gpus", default="0,1", help="Comma-separated CUDA device IDs (default: 0,1)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from fitq.format import blockfp as bfp
    from fitq.format import container as hx
    from fitq.format.header import _strip_v2_entry
    from fitq.format.records import ExactTensor
    from fitq.format.safetensors_v2 import safetensors_part_spec

    src_dir = args.src_dir.resolve()
    dst_dir = args.dst_dir.resolve()
    if dst_dir.exists():
        raise SystemExit(f"Output directory already exists: {dst_dir}")

    manifest = json.loads((src_dir / "fitq_manifest.json").read_text(encoding="utf-8"))
    snap = str(manifest["meta"].get("snapshot", "2.0"))
    orig_shards = manifest["meta"]["shards"]
    orig_tensors = manifest["tensors"]
    orig_sha = manifest["meta"]["tensor_sha256"]
    names_obj = hx.Names.of(manifest["meta"]["names"])

    stage_experts: dict[int, set[int]] = {}
    mtp_expert_names: set[str] = set()
    touched_shard_idxs: set[int] = set()
    shard_headers: dict[int, tuple[Path, dict[str, Any], int]] = {}
    extra_exact_packed: list[Any] = []

    if args.hf_source is not None:
        from fitq.convert.ckpt import Checkpoint

        ck = Checkpoint(str(args.hf_source.resolve()))
        non_expert_keys: list[str] = []
        for k in sorted(ck.map):
            if not k.startswith("mtp."):
                continue
            m = MTP_EXPERT_RE.match(k)
            if m is not None:
                stage_experts.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
            else:
                non_expert_keys.append(k)
        if not stage_experts:
            raise SystemExit(f"No mtp.*.ffn.experts.* found in --hf-source {args.hf_source}")
        # Also remove any pre-existing mtp.* tensors from src_dir if present
        for tname, rec in orig_tensors.items():
            if tname.startswith("mtp.") or rec.get("role") == "mtp":
                mtp_expert_names.add(tname)
                touched_shard_idxs.add(int(rec["shard"]))
        for si in sorted(touched_shard_idxs):
            sp = src_dir / orig_shards[si]["file"]
            shdr, base = _read_st_header(sp)
            shard_headers[si] = (sp, shdr, base)

        print(
            f"[compress_mtp] --hf-source mode: src={src_dir} + hf={args.hf_source} -> dst={dst_dir} "
            f"code={args.code} effort={args.effort or 'default'} stages={sorted(stage_experts)} "
            f"non_expert_mtp={len(non_expert_keys)}",
            flush=True,
        )
        # Pack exact non-expert MTP tensors (attn/shared/main_proj/norms/gates -> BF16/F32, ~1.28 GB)
        t_ex = time.monotonic()
        for k in non_expert_keys:
            t_exact = ck.get(k)
            if ck.blockfp(k) is not None and t_exact.dtype == torch.float32:
                t_bf16 = t_exact.to(torch.bfloat16)
                if bool(torch.isfinite(t_bf16).all()):
                    t_exact = t_bf16
            extra_exact_packed.append(
                hx.pack_record(ExactTensor(name=k, tensor=t_exact.detach().cpu(), role="mtp"), names_obj)
            )
        print(
            f"  [mtp exact dense/attn/shared] packed {len(extra_exact_packed)} tensors in {time.monotonic() - t_ex:.1f}s",
            flush=True,
        )

        import threading
        ck_lock = threading.Lock()

        def _load_mxfp4_hf(prefix: str) -> np.ndarray:
            with ck_lock:
                t = ck.get(f"{prefix}.weight")
            return t.to(torch.float32).cpu().numpy()

        load_mxfp4_fn = _load_mxfp4_hf
    else:
        # Discover MTP routed experts and which shards contain them in src_dir
        for tname, rec in orig_tensors.items():
            m = MTP_EXPERT_RE.match(tname)
            if m is not None and rec.get("kind") == "exact":
                stage = int(m.group(1))
                eid = int(m.group(2))
                stage_experts.setdefault(stage, set()).add(eid)
                mtp_expert_names.add(tname)
                touched_shard_idxs.add(int(rec["shard"]))

        if not stage_experts:
            raise SystemExit(f"No exact MXFP4 mtp.*.ffn.experts.* found in {src_dir} (pass --hf-source for --drafter omit models)")

        print(
            f"[compress_mtp] src={src_dir} -> dst={dst_dir} code={args.code} "
            f"stages={sorted(stage_experts)} expert_tensors={len(mtp_expert_names)} "
            f"touched_shards={sorted(touched_shard_idxs)}",
            flush=True,
        )
        for si in sorted(touched_shard_idxs):
            sp = src_dir / orig_shards[si]["file"]
            shdr, base = _read_st_header(sp)
            shard_headers[si] = (sp, shdr, base)

        def _load_raw_part(tname: str) -> tuple[np.ndarray, list[int], str]:
            rec = orig_tensors[tname]
            si = int(rec["shard"])
            sp, shdr, base = shard_headers[si]
            st_key = rec["parts"]["data"]
            ent = shdr[st_key]
            a, b = int(ent["data_offsets"][0]), int(ent["data_offsets"][1])
            raw = _pread_bytes(sp, base + a, b - a)
            dt = str(ent["dtype"])
            shp = [int(x) for x in ent["shape"]]
            np_dt = np.int8 if dt == "I8" else np.uint8
            return np.frombuffer(raw, dtype=np_dt).reshape(shp).copy(), shp, dt

        def _load_mxfp4_manifest(prefix: str) -> np.ndarray:
            w, _, _ = _load_raw_part(f"{prefix}.weight")
            s, _, _ = _load_raw_part(f"{prefix}.scale")
            return bfp.mxfp4_values(w, s)

        load_mxfp4_fn = _load_mxfp4_manifest

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    devices = [f"cuda:{g}" for g in gpu_ids] if torch.cuda.is_available() else ["cpu"]

    # Encode all MTP stages (parallel across GPUs!)
    all_packed: list[Any] = list(extra_exact_packed)
    stage_stats: dict[str, Any] = {}
    sorted_stages = sorted(stage_experts)
    with ThreadPoolExecutor(max_workers=min(len(devices), len(sorted_stages))) as ex:
        futs = {
            st: ex.submit(
                _encode_stage_on_gpu,
                st,
                sorted(stage_experts[st]),
                load_mxfp4_fn,
                args.code,
                args.effort,
                devices[i % len(devices)],
                args.seed,
                names_obj,
            )
            for i, st in enumerate(sorted_stages)
        }
        for st in sorted_stages:
            recs, stats = futs[st].result()
            all_packed.extend(recs)
            stage_stats[f"mtp.{st}"] = stats

    # Build destination directory: symlink all untouched files & shards
    dst_dir.mkdir(parents=True, exist_ok=True)
    touched_files = {orig_shards[si]["file"] for si in touched_shard_idxs}
    for item in src_dir.iterdir():
        if item.name in (
            "fitq_manifest.json",
            "fitq_manifest.json.sha256",
            "model.safetensors.index.json",
        ) or item.name in touched_files:
            continue
        os.symlink(item, dst_dir / item.name)

    # Rebuild shard index cleanly: keep untouched shards, re-emit any non-expert tensors from touched shards
    new_shards: list[dict[str, Any]] = []
    old_to_new_shard: dict[int, int] = {}
    for si, sm in enumerate(orig_shards):
        if si not in touched_shard_idxs:
            old_to_new_shard[si] = len(new_shards)
            new_shards.append(dict(sm))

    new_tensors: dict[str, dict[str, Any]] = {}
    new_tensor_sha: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    # Preserve non-touched tensors directly
    salvage_entries: list[tuple[str, str, list[int], bytes]] = []
    salvage_tensors: list[tuple[str, dict[str, Any], str]] = []

    for tname, rec in orig_tensors.items():
        if tname in mtp_expert_names:
            continue
        si = int(rec["shard"])
        if si not in touched_shard_idxs:
            nsi = old_to_new_shard[si]
            nrec = dict(rec, shard=nsi)
            new_tensors[tname] = nrec
            new_tensor_sha[tname] = orig_sha[tname]
            fname = new_shards[nsi]["file"]
            for st_key in nrec["parts"].values():
                weight_map[st_key] = fname
        else:
            # Copy non-expert tensors that shared a touched shard into the new MTP shard(s)
            sp, shdr, base = shard_headers[si]
            for st_key in rec["parts"].values():
                ent = shdr[st_key]
                a, b = int(ent["data_offsets"][0]), int(ent["data_offsets"][1])
                raw = _pread_bytes(sp, base + a, b - a)
                salvage_entries.append((st_key, str(ent["dtype"]), [int(x) for x in ent["shape"]], raw))
            salvage_tensors.append((tname, dict(rec), orig_sha[tname]))

    # Pack new MTP shards (<= 3.8 GB per shard)
    max_shard_bytes = int(3.8 * 1024**3)
    cur_entries: list[tuple[str, str, list[int], bytes]] = list(salvage_entries)
    cur_bytes = sum(len(x[3]) for x in cur_entries)
    cur_records: list[tuple[str, dict[str, Any], str]] = list(salvage_tensors)
    shard_batches: list[tuple[list[tuple[str, str, list[int], bytes]], list[tuple[str, dict[str, Any], str]]]] = []

    def _flush():
        nonlocal cur_entries, cur_bytes, cur_records
        if cur_entries:
            shard_batches.append((cur_entries, cur_records))
            cur_entries, cur_bytes, cur_records = [], 0, []

    for pr in all_packed:
        pr_entries = []
        pr_bytes = 0
        pr_entry = _strip_v2_entry(dict(pr.entry))
        part_map: dict[str, str] = {}
        for pn in sorted(pr.parts):
            t_part = pr.parts[pn]
            st_key, dt, sh, expected_nb, _ = safetensors_part_spec(
                pr.name, pr_entry, pn, snapshot=snap
            )
            if isinstance(t_part, torch.Tensor):
                raw_b = t_part.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            elif isinstance(t_part, np.ndarray):
                raw_b = np.ascontiguousarray(t_part).view(np.uint8).tobytes()
            else:
                raw_b = bytes(t_part)
            if len(raw_b) != expected_nb:
                raise RuntimeError(
                    f"{pr.name}.{pn}: byte size {len(raw_b)} != expected {expected_nb}"
                )
            part_map[pn] = st_key
            pr_entries.append((st_key, dt, list(sh), raw_b))
            pr_bytes += len(raw_b)
        pr_entry["parts"] = part_map
        if cur_entries and cur_bytes + pr_bytes > max_shard_bytes:
            _flush()
        cur_entries.extend(pr_entries)
        cur_bytes += pr_bytes
        cur_records.append((pr.name, pr_entry, pr.sha256))
    _flush()

    for bi, (entries, recs) in enumerate(shard_batches):
        nsi = len(new_shards)
        fname = f"model-mtp-{args.code}-{bi + 1:05d}-of-{len(shard_batches):05d}.safetensors"
        smeta = _write_fitq2_shard(dst_dir / fname, entries, snapshot=snap)
        new_shards.append(smeta)
        for tname, rec, tsha in recs:
            rec["shard"] = nsi
            new_tensors[tname] = rec
            new_tensor_sha[tname] = tsha
            for st_key in rec["parts"].values():
                weight_map[st_key] = fname

    # Compute canonical weights_sha256 + sign manifest via fitq's native header10_text
    new_meta = {
        k: v
        for k, v in json.loads(json.dumps(manifest["meta"])).items()
        if k not in ("signature", "weights_sha256")
    }
    new_meta["shards"] = new_shards
    new_meta["tensor_sha256"] = new_tensor_sha
    manifest_bytes = hx.header10_text(new_meta, new_tensors, version=hx.FORMAT_VERSION_20)
    (dst_dir / "fitq_manifest.json").write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (dst_dir / "fitq_manifest.json.sha256").write_text(
        f"{manifest_sha}  fitq_manifest.json\n", encoding="utf-8"
    )
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )
    (dst_dir / "mtp_compress_stats.json").write_text(
        json.dumps({"code": args.code, "stages": stage_stats}, indent=2),
        encoding="utf-8",
    )

    new_mtp_bytes = sum(s["bytes"] for s in new_shards[len(old_to_new_shard):])
    orig_mtp_bytes = sum(orig_shards[si]["bytes"] for si in touched_shard_idxs)
    print(
        f"[compress_mtp] COMPLETE -> {dst_dir} | touched_orig={orig_mtp_bytes/1e9:.2f}GB -> "
        f"new={new_mtp_bytes/1e9:.2f}GB | stats={json.dumps(stage_stats)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
