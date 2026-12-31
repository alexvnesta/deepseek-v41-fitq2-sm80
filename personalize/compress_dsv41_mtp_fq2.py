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


def _clamped_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    if limit > 0.0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up


def _load_stage_capture(capture_dir: Path, stage: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    chunks = sorted(capture_dir.glob(f"stage{stage}_chunk*.pt"))
    if not chunks:
        raise FileNotFoundError(f"No stage{stage}_chunk*.pt found in {capture_dir}")
    xs, ids, ws = [], [], []
    for p in chunks:
        d = torch.load(p, map_location="cpu", weights_only=True)
        xs.append(d["x"])
        ids.append(d["topk_ids"])
        ws.append(d["topk_w"])
    x = torch.cat(xs, dim=0)
    topk_ids = torch.cat(ids, dim=0)
    topk_w = torch.cat(ws, dim=0)
    swiglu_limit = 10.0
    meta_p = capture_dir / f"stage{stage}_meta.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        swiglu_limit = float(meta.get("swiglu_limit", 10.0) or 0.0)
    return x, topk_ids, topk_w, swiglu_limit


def _resolve_expert_code(code_default: str, code_map: dict[str, str] | None, stage: int, eid: int, kind: str) -> str:
    if not code_map:
        return code_default
    for key in (
        f"mtp.{stage}.experts.{eid}.{kind}",
        f"mtp.{stage}.experts.{eid}",
        f"mtp.{stage}.{kind}",
        f"mtp.{stage}",
        "default",
    ):
        if key in code_map:
            return str(code_map[key])
    return code_default


@torch.no_grad()
def _encode_stage_on_gpu(
    stage: int,
    eids: list[int],
    load_mxfp4_fn: Any,
    code: str,
    effort: str | None,
    device_str: str,
    seed: int,
    names_obj: Any,
    *,
    capture_dir: Path | None = None,
    rot_out: int = 1,
    starts: int = 1,
    damp: float = 0.05,
    lazy: int = 128,
    srow_refit: bool = False,
    sequential_down: bool = True,
    cov_n: int = 512,
    moe_eps: float = 0.01,
    batch_size: int = 16,
    code_map: dict[str, str] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    from fitq.convert.rounding import proxy_error
    from fitq.convert.twosided import Item, round_items
    from fitq.format import container as hx
    from fitq.format.codes import CodeChoice, resolve_effort, set_snapshot
    from fitq.format.hadamard import Rotations, rotate_hessian, rotate_weight, unrotate_weight
    from fitq.format.records import PackedTensor, SignVector

    set_snapshot("2.0")
    dev = torch.device(device_str)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    rots_in = Rotations(seed=seed + 1000 * stage, device=dev, max_block_in=128, max_block_out=128)
    rots_out = (
        Rotations(
            seed=seed + 50000 + 1000 * stage,
            device=dev,
            max_block_in=int(rot_out),
            max_block_out=int(rot_out),
        )
        if int(rot_out) > 1
        else None
    )

    choice_cache: dict[str, CodeChoice] = {}

    def _get_choice(code_name: str) -> CodeChoice:
        ch = choice_cache.get(code_name)
        if ch is None:
            ch = CodeChoice(
                code_name,
                resolve_effort(code_name, effort),
                None,
                "auto",
                snapshot="2.0",
                starts=int(starts),
            )
            choice_cache[code_name] = ch
        return ch

    # Probe shapes from expert 0
    w1_0 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eids[0]}.w1")
    w2_0 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eids[0]}.w2")
    I, H = w1_0.shape
    assert w2_0.shape == (H, I)

    gu_sign_key = f"MTP{stage}.in.ffn.experts.gate_up"
    dn_sign_key = f"MTP{stage}.in.ffn.experts.down"
    U_gu = rots_in.get(gu_sign_key, H)
    U_dn = rots_in.get(dn_sign_key, I)
    assert U_gu.b == 128 and U_dn.b == 128

    packed_out: list[Any] = [
        hx.pack_record(SignVector(key=gu_sign_key, neg=(U_gu.signs < 0).cpu(), block=U_gu.b), names_obj),
        hx.pack_record(SignVector(key=dn_sign_key, neg=(U_dn.signs < 0).cpu(), block=U_dn.b), names_obj),
    ]

    wmse_gu_list: list[float] = []
    wmse_dn_list: list[float] = []
    proxy_gu_list: list[float] = []
    proxy_dn_list: list[float] = []
    code_counts: dict[str, int] = {}
    t0 = time.monotonic()

    if capture_dir is None:
        # Legacy H=I direct encoding path (100% backwards-compatible)
        for idx, eid in enumerate(eids):
            if idx == 0:
                w1, w2 = w1_0, w2_0
            else:
                w1 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w1")
                w2 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w2")
            w3 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w3")

            c_gu = _resolve_expert_code(code, code_map, stage, eid, "gate_up")
            c_dn = _resolve_expert_code(code, code_map, stage, eid, "down")
            ch_gu = _get_choice(c_gu)
            ch_dn = _get_choice(c_dn)
            code_counts[c_gu] = code_counts.get(c_gu, 0) + 1
            code_counts[c_dn] = code_counts.get(c_dn, 0) + 1

            # 1. Fused gate_up [2*I, H]
            w1_t = torch.from_numpy(w1).to(dev)
            w3_t = torch.from_numpy(w3).to(dev)
            if rots_out is not None:
                V_g = rots_out.get(f"MTP{stage}.out.ffn.experts.{eid}.gate", I)
                V_u = rots_out.get(f"MTP{stage}.out.ffn.experts.{eid}.up", I)
                Wr_gu = torch.cat([rotate_weight(w1_t, U_gu, V_g), rotate_weight(w3_t, U_gu, V_u)], dim=0)
                out_neg_gu = torch.cat([(V_g.signs < 0), (V_u.signs < 0)], dim=0).cpu()
                gu_ro = int(V_g.b)
            else:
                Wr_gu = U_gu.fwd(torch.cat([w1_t, w3_t], dim=0).double()).float()
                out_neg_gu = None
                gu_ro = 1
            gu_name = f"mtp.layers.{stage}.ffn.experts.{eid}.gate_up"
            q_gu = ch_gu.quantizer(gu_name, fp32_scales=True)
            q_gu.fit(Wr_gu, None)
            q_gu.fit_group(Wr_gu, 0)
            Qr_gu = q_gu.quantize(Wr_gu, 0)
            wmse_gu = float((Wr_gu - Qr_gu).pow(2).sum() / Wr_gu.pow(2).sum().clamp_min(1e-30))
            wmse_gu_list.append(wmse_gu)
            st_gu = q_gu.last_states.reshape((2 * I) // 16, H // 16, ch_gu.nsteps).to(torch.int64).cpu()
            s_gu = q_gu.s.view(-1).to(torch.float32).cpu()
            rec_gu = PackedTensor(
                name=gu_name, layer=-1, shape=(2 * I, H), code=ch_gu.describe(),
                states=st_gu, s_row=s_gu, sign_in=gu_sign_key, rot_in=U_gu.b,
                out_neg=out_neg_gu, rot_out=gu_ro, role="mtp",
            )
            packed_out.append(hx.pack_record(rec_gu, names_obj))

            # 2. down [H, I]
            W_dn = torch.from_numpy(w2).to(dev)
            if rots_out is not None:
                V_d = rots_out.get(f"MTP{stage}.out.ffn.experts.{eid}.down", H)
                Wr_dn = rotate_weight(W_dn, U_dn, V_d)
                out_neg_dn = (V_d.signs < 0).cpu()
                dn_ro = int(V_d.b)
            else:
                Wr_dn = U_dn.fwd(W_dn.double()).float()
                out_neg_dn = None
                dn_ro = 1
            dn_name = f"mtp.layers.{stage}.ffn.experts.{eid}.down"
            q_dn = ch_dn.quantizer(dn_name, fp32_scales=True)
            q_dn.fit(Wr_dn, None)
            q_dn.fit_group(Wr_dn, 0)
            Qr_dn = q_dn.quantize(Wr_dn, 0)
            wmse_dn = float((Wr_dn - Qr_dn).pow(2).sum() / Wr_dn.pow(2).sum().clamp_min(1e-30))
            wmse_dn_list.append(wmse_dn)
            st_dn = q_dn.last_states.reshape(H // 16, I // 16, ch_dn.nsteps).to(torch.int64).cpu()
            s_dn = q_dn.s.view(-1).to(torch.float32).cpu()
            rec_dn = PackedTensor(
                name=dn_name, layer=-1, shape=(H, I), code=ch_dn.describe(),
                states=st_dn, s_row=s_dn, sign_in=dn_sign_key, rot_in=U_dn.b,
                out_neg=out_neg_dn, rot_out=dn_ro, role="mtp",
            )
            packed_out.append(hx.pack_record(rec_dn, names_obj))

            if (idx + 1) % 32 == 0 or (idx + 1) == len(eids):
                print(
                    f"  [mtp.{stage} @ {device_str}] {idx + 1}/{len(eids)} experts encoded "
                    f"({time.monotonic() - t0:.1f}s) mean_wmse gu={np.mean(wmse_gu_list):.4%} dn={np.mean(wmse_dn_list):.4%}",
                    flush=True,
                )
    else:
        # Calibrated FITQ 2.0 mode: live target-aligned Hessians + LDLQ + rot_out + srow_refit
        x_cpu, ids_cpu, w_cpu, swiglu_limit = _load_stage_capture(capture_dir, stage)
        T = int(x_cpu.shape[0])
        x_dev = x_cpu.to(dev, dtype=torch.bfloat16)
        ids_dev = ids_cpu.to(dev, dtype=torch.int64)
        w_dev = w_cpu.to(dev, dtype=torch.float32)

        # Stage-wide input Hessian Hall = (1/T) X^T X in FP64 -> FP32
        Hall = torch.zeros((H, H), dtype=torch.float64, device=dev)
        for s0 in range(0, T, 4096):
            xb = x_dev[s0 : s0 + 4096].float()
            Hall.add_(xb.T @ xb)
        Hall = (Hall / max(1, T)).float()

        # Stratified all-token slice for full-rank background Ad_e on down_proj
        n_bg = min(T, 4096)
        bg_idx = torch.linspace(0, T - 1, n_bg, device=dev).long()
        x_bg = x_dev[bg_idx].float()

        print(
            f"  [mtp.{stage} @ {device_str}] Loaded {T} capture rows (swiglu_limit={swiglu_limit}, "
            f"rot_out={rot_out}, starts={starts}, damp={damp}, srow_refit={srow_refit}, seq_down={sequential_down})",
            flush=True,
        )

        # Group experts by (c_gu, c_dn) so lockstep round_items batches homogeneous codes cleanly
        groups: dict[tuple[str, str], list[int]] = {}
        for eid in eids:
            c_gu = _resolve_expert_code(code, code_map, stage, eid, "gate_up")
            c_dn = _resolve_expert_code(code, code_map, stage, eid, "down")
            groups.setdefault((c_gu, c_dn), []).append(eid)

        done_cnt = 0
        for (c_gu, c_dn), grp_eids in groups.items():
            ch_gu = _get_choice(c_gu)
            ch_dn = _get_choice(c_dn)
            for b0 in range(0, len(grp_eids), max(1, int(batch_size))):
                sub_eids = grp_eids[b0 : b0 + max(1, int(batch_size))]

                # --- Phase 1: Batch gate_up LDLQ ---
                gu_items: list[Item] = []
                gu_meta: dict[str, tuple[int, torch.Tensor, torch.Tensor, Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}

                for eid in sub_eids:
                    code_counts[c_gu] = code_counts.get(c_gu, 0) + 1
                    w1 = w1_0 if (eid == eids[0] and done_cnt == 0) else load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w1")
                    w3 = load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w3")
                    w1_t = torch.from_numpy(w1).to(dev)
                    w3_t = torch.from_numpy(w3).to(dev)

                    # Routed token mask + routing weight^2 for expert eid
                    hit = ids_dev == eid
                    row_hit = hit.any(dim=-1)
                    n_e = int(row_hit.sum().item())
                    if n_e > 0:
                        x_e = x_dev[row_hit].float()
                        g_e = (w_dev[row_hit] * hit[row_hit].float()).sum(dim=-1)
                        g2 = (g_e * g_e).clamp_min(1e-12)
                        gbar = float(g2.sum().item())
                        xw = x_e * g_e.unsqueeze(-1)
                        R_e = (xw.T @ xw).float()
                        alpha = float(n_e) / float(n_e + max(1, cov_n))
                        H_gu = alpha * (R_e / max(gbar, 1e-30)) + (1.0 - alpha + moe_eps) * Hall
                    else:
                        x_e = x_bg[:0]
                        g_e = torch.empty((0,), device=dev, dtype=torch.float32)
                        alpha = 0.0
                        H_gu = (1.0 + moe_eps) * Hall

                    if rots_out is not None:
                        V_g = rots_out.get(f"MTP{stage}.out.ffn.experts.{eid}.gate", I)
                        V_u = rots_out.get(f"MTP{stage}.out.ffn.experts.{eid}.up", I)
                        assert int(V_g.b) <= int(rot_out) and int(V_u.b) <= int(rot_out), (
                            f"rot_out mismatch: V_g.b={V_g.b}, V_u.b={V_u.b}, expected <= {rot_out}"
                        )
                        Wr_gu = torch.cat([rotate_weight(w1_t, U_gu, V_g), rotate_weight(w3_t, U_gu, V_u)], dim=0)
                    else:
                        V_g = V_u = None
                        Wr_gu = U_gu.fwd(torch.cat([w1_t, w3_t], dim=0).double()).float()
                    Hr_gu = rotate_hessian(H_gu, U_gu)

                    gu_name = f"mtp.layers.{stage}.ffn.experts.{eid}.gate_up"
                    q_gu = ch_gu.quantizer(gu_name, fp32_scales=True, srow_refit=bool(srow_refit))
                    gu_items.append(Item(name=gu_name, W=Wr_gu, H=Hr_gu, q=q_gu, consume_w=False))
                    gu_meta[gu_name] = (eid, w1_t, w3_t, V_g, V_u, Hr_gu, x_e, g_e, alpha)

                gu_res = round_items(gu_items, damp=float(damp), lazy=int(lazy))

                # Pack gate_up records & prepare down_proj items (sequential using Q_gu if enabled!)
                dn_items: list[Item] = []
                dn_meta: dict[str, tuple[int, Any, torch.Tensor]] = {}

                for it in gu_items:
                    eid, w1_t, w3_t, V_g, V_u, Hr_gu, x_e, g_e, alpha = gu_meta[it.name]
                    r = gu_res[it.name]
                    wmse_gu = float((it.W - r.Q).pow(2).sum() / it.W.pow(2).sum().clamp_min(1e-30))
                    px_gu = float(proxy_error(it.W, r.Q, Hr_gu))
                    wmse_gu_list.append(wmse_gu)
                    proxy_gu_list.append(px_gu)

                    if V_g is not None:
                        out_neg_gu = torch.cat([(V_g.signs < 0), (V_u.signs < 0)], dim=0).cpu()
                        gu_ro = int(V_g.b)
                    else:
                        out_neg_gu = None
                        gu_ro = 1

                    rec_gu = PackedTensor(
                        name=it.name, layer=-1, shape=(2 * I, H), code=ch_gu.describe(),
                        states=r.states.to(torch.int64).cpu(),
                        s_row=r.s.view(-1).to(torch.float32).cpu(),
                        sign_in=gu_sign_key, rot_in=U_gu.b,
                        out_neg=out_neg_gu, rot_out=gu_ro, role="mtp",
                    )
                    packed_out.append(hx.pack_record(rec_gu, names_obj))

                    # Build down_proj Hessian using quantized Q_gu (sequential) or original W_gu
                    if sequential_down:
                        if V_g is not None:
                            q_w1 = unrotate_weight(r.Q[:I], U_gu, V_g)
                            q_w3 = unrotate_weight(r.Q[I:], U_gu, V_u)
                        else:
                            q_w1 = U_gu.inv(r.Q[:I].double()).float()
                            q_w3 = U_gu.inv(r.Q[I:].double()).float()
                    else:
                        q_w1, q_w3 = w1_t, w3_t

                    # Background full-rank Ad_e over x_bg
                    h_bg = _clamped_swiglu(x_bg @ q_w1.T, x_bg @ q_w3.T, swiglu_limit)
                    Ad_e = ((h_bg.T @ h_bg) / max(1, int(x_bg.shape[0]))).float()
                    del h_bg

                    n_e = int(x_e.shape[0])
                    if n_e > 0:
                        h_e = _clamped_swiglu(x_e @ q_w1.T, x_e @ q_w3.T, swiglu_limit)
                        g2 = (g_e * g_e).clamp_min(1e-12)
                        gbar = float(g2.sum().item())
                        hw = h_e * g_e.unsqueeze(-1)
                        Rd_e = (hw.T @ hw).float()
                        H_dn = alpha * (Rd_e / max(gbar, 1e-30)) + (1.0 - alpha + moe_eps) * Ad_e
                        del h_e, hw, Rd_e
                    else:
                        H_dn = (1.0 + moe_eps) * Ad_e
                    del Ad_e, q_w1, q_w3

                    # Prepare down_proj item
                    code_counts[c_dn] = code_counts.get(c_dn, 0) + 1
                    w2 = w2_0 if (eid == eids[0] and done_cnt == 0) else load_mxfp4_fn(f"mtp.{stage}.ffn.experts.{eid}.w2")
                    W_dn = torch.from_numpy(w2).to(dev)
                    if rots_out is not None:
                        V_d = rots_out.get(f"MTP{stage}.out.ffn.experts.{eid}.down", H)
                        assert int(V_d.b) <= int(rot_out), f"rot_out mismatch: V_d.b={V_d.b}, expected <= {rot_out}"
                        Wr_dn = rotate_weight(W_dn, U_dn, V_d)
                    else:
                        V_d = None
                        Wr_dn = U_dn.fwd(W_dn.double()).float()
                    Hr_dn = rotate_hessian(H_dn, U_dn)
                    del W_dn, H_dn

                    dn_name = f"mtp.layers.{stage}.ffn.experts.{eid}.down"
                    q_dn = ch_dn.quantizer(dn_name, fp32_scales=True, srow_refit=bool(srow_refit))
                    dn_items.append(Item(name=dn_name, W=Wr_dn, H=Hr_dn, q=q_dn, consume_w=False))
                    dn_meta[dn_name] = (eid, V_d, Hr_dn)

                del gu_res, gu_items, gu_meta

                # --- Phase 2: Batch down LDLQ ---
                dn_res = round_items(dn_items, damp=float(damp), lazy=int(lazy))
                for it in dn_items:
                    eid, V_d, Hr_dn = dn_meta[it.name]
                    r = dn_res[it.name]
                    wmse_dn = float((it.W - r.Q).pow(2).sum() / it.W.pow(2).sum().clamp_min(1e-30))
                    px_dn = float(proxy_error(it.W, r.Q, Hr_dn))
                    wmse_dn_list.append(wmse_dn)
                    proxy_dn_list.append(px_dn)

                    out_neg_dn = (V_d.signs < 0).cpu() if V_d is not None else None
                    dn_ro = int(V_d.b) if V_d is not None else 1
                    rec_dn = PackedTensor(
                        name=it.name, layer=-1, shape=(H, I), code=ch_dn.describe(),
                        states=r.states.to(torch.int64).cpu(),
                        s_row=r.s.view(-1).to(torch.float32).cpu(),
                        sign_in=dn_sign_key, rot_in=U_dn.b,
                        out_neg=out_neg_dn, rot_out=dn_ro, role="mtp",
                    )
                    packed_out.append(hx.pack_record(rec_dn, names_obj))

                del dn_res, dn_items, dn_meta
                prev_done = done_cnt
                done_cnt += len(sub_eids)
                if (done_cnt // 32) > (prev_done // 32) or done_cnt == len(eids):
                    print(
                        f"  [mtp.{stage} @ {device_str}] {done_cnt}/{len(eids)} experts LDLQ-encoded "
                        f"({time.monotonic() - t0:.1f}s) wmse gu={np.mean(wmse_gu_list):.4%} dn={np.mean(wmse_dn_list):.4%} | "
                        f"proxy gu={np.mean(proxy_gu_list):.4%} dn={np.mean(proxy_dn_list):.4%}",
                        flush=True,
                    )

    stats: dict[str, Any] = {
        "mean_wmse_gu": float(np.mean(wmse_gu_list)),
        "max_wmse_gu": float(np.max(wmse_gu_list)),
        "mean_wmse_dn": float(np.mean(wmse_dn_list)),
        "max_wmse_dn": float(np.max(wmse_dn_list)),
        "codes": code_counts,
        "rot_out": int(rot_out),
        "starts": int(starts),
        "calibrated": bool(capture_dir is not None),
        "elapsed_s": time.monotonic() - t0,
    }
    if proxy_gu_list:
        stats["mean_proxy_gu"] = float(np.mean(proxy_gu_list))
        stats["max_proxy_gu"] = float(np.max(proxy_gu_list))
        stats["mean_proxy_dn"] = float(np.mean(proxy_dn_list))
        stats["max_proxy_dn"] = float(np.max(proxy_dn_list))
    return packed_out, stats


def _stage_worker_hf(
    stage: int,
    eids: list[int],
    hf_source_str: str,
    code: str,
    effort: str | None,
    device_str: str,
    seed: int,
    names_dict: dict[str, Any],
    out_pt_str: str,
    kwargs: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    from fitq.convert.ckpt import Checkpoint
    from fitq.format import container as hx

    ck = Checkpoint(hf_source_str)

    def _load(prefix: str) -> np.ndarray:
        return ck.get(f"{prefix}.weight").to(torch.float32).cpu().numpy()

    names_obj = hx.Names.of(names_dict)
    recs, stats = _encode_stage_on_gpu(
        stage, eids, _load, code, effort, device_str, seed, names_obj, **kwargs
    )
    torch.save(recs, out_pt_str)
    return out_pt_str, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir", type=Path, help="Completed FITQ 2.0 checkpoint dir (with exact MTP or --drafter omit)")
    ap.add_argument("dst_dir", type=Path, help="Output symlinked MTP overlay dir")
    ap.add_argument("--code", default="fq2", help="Default FITQ 2.0 code for MTP experts (default: fq2)")
    ap.add_argument("--effort", default=None, help="Optional FITQ 2.0 effort override (e.g. 1x, keep256)")
    ap.add_argument("--hf-source", type=Path, default=None, help="Base HF checkpoint dir to inject MTP from (for --drafter omit base models)")
    ap.add_argument("--capture-dir", type=Path, default=None, help="Directory with live stage{0,1,2}_chunk*.pt MTP activations for Hessian+LDLQ")
    ap.add_argument("--rot-out", type=int, default=None, help="Output Hadamard block size (default: 128 if --capture-dir else 1)")
    ap.add_argument("--starts", type=int, default=1, help="Number of trellis multi-starts (default: 1)")
    ap.add_argument("--damp", type=float, default=0.05, help="LDLQ Hessian diagonal damping (default: 0.05)")
    ap.add_argument("--lazy", type=int, default=128, help="LDLQ lazy batch width (default: 128)")
    ap.add_argument("--srow-refit", action="store_true", help="Refit FP32 s_row scales post-LDLQ")
    ap.add_argument("--no-sequential-down", action="store_true", help="Use exact MXFP4 gate_up instead of quantized Q_gu when computing down Hessians")
    ap.add_argument("--cov-n", type=int, default=512, help="Empirical-Bayes shrinkage N for per-expert Hessian blending (default: 512)")
    ap.add_argument("--moe-eps", type=float, default=0.01, help="Minimum stage-wide Hessian floor weight (default: 0.01)")
    ap.add_argument("--batch-size", type=int, default=16, help="Experts per batched GPU LDLQ call (default: 16)")
    ap.add_argument("--code-map", type=Path, default=None, help="Optional JSON file mapping mtp.{stage}[.experts.{eid}[.gate_up|down]] -> code")
    ap.add_argument("--shard-tag", default=None, help="Optional shard filename tag (default: --code)")
    ap.add_argument("--gpus", default="0,1", help="Comma-separated CUDA device IDs (default: 0,1)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.rot_out is None:
        args.rot_out = 128 if args.capture_dir is not None else 1
    code_map = json.loads(args.code_map.read_text(encoding="utf-8")) if args.code_map is not None else None
    shard_tag = args.shard_tag or args.code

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
        # Also remove any pre-existing mtp.* / MTP* sign tensors from src_dir if present
        for tname, rec in orig_tensors.items():
            if tname.startswith(("mtp.", "MTP")) or rec.get("role") == "mtp":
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

    # Encode all MTP stages (isolated spawned processes per GPU for multi-GPU CUDA safety!)
    all_packed: list[Any] = list(extra_exact_packed)
    stage_stats: dict[str, Any] = {}
    sorted_stages = sorted(stage_experts)
    enc_kwargs: dict[str, Any] = dict(
        capture_dir=args.capture_dir,
        rot_out=args.rot_out,
        starts=args.starts,
        damp=args.damp,
        lazy=args.lazy,
        srow_refit=args.srow_refit,
        sequential_down=(not args.no_sequential_down),
        cov_n=args.cov_n,
        moe_eps=args.moe_eps,
        batch_size=args.batch_size,
        code_map=code_map,
    )
    dst_dir.mkdir(parents=True, exist_ok=True)
    if args.hf_source is not None and len(devices) > 1 and len(sorted_stages) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        hf_str = str(args.hf_source.resolve())
        names_dict = manifest["meta"]["names"]
        ctx_mp = mp.get_context("spawn")
        # Assign GPUs cleanly via a 1-slot-per-GPU queue so no two stages share a GPU concurrently
        gpu_queue = ctx_mp.Manager().Queue()
        for d in devices:
            gpu_queue.put(d)

        def _run_one_stage(st: int) -> tuple[str, dict[str, Any]]:
            dev_s = gpu_queue.get()
            try:
                tmp_pt = str(dst_dir / f".stage_{st}_packed.pt")
                with ProcessPoolExecutor(max_workers=1, mp_context=ctx_mp) as pex:
                    fut = pex.submit(
                        _stage_worker_hf,
                        st,
                        sorted(stage_experts[st]),
                        hf_str,
                        args.code,
                        args.effort,
                        dev_s,
                        args.seed,
                        names_dict,
                        tmp_pt,
                        enc_kwargs,
                    )
                    return fut.result()
            finally:
                gpu_queue.put(dev_s)

        with ThreadPoolExecutor(max_workers=len(devices)) as tex:
            futs = {st: tex.submit(_run_one_stage, st) for st in sorted_stages}
            for st in sorted_stages:
                pt_path, stats = futs[st].result()
                recs = torch.load(pt_path, map_location="cpu", weights_only=False)
                Path(pt_path).unlink(missing_ok=True)
                all_packed.extend(recs)
                stage_stats[f"mtp.{st}"] = stats
    else:
        for st in sorted_stages:
            recs, stats = _encode_stage_on_gpu(
                st,
                sorted(stage_experts[st]),
                load_mxfp4_fn,
                args.code,
                args.effort,
                devices[0],
                args.seed,
                names_obj,
                **enc_kwargs,
            )
            all_packed.extend(recs)
            stage_stats[f"mtp.{st}"] = stats

    # Build destination directory: symlink all untouched files & shards
    touched_files = {orig_shards[si]["file"] for si in touched_shard_idxs}
    for item in src_dir.iterdir():
        if item.name in (
            "fitq_manifest.json",
            "fitq_manifest.json.sha256",
            "model.safetensors.index.json",
            "mtp_compress_stats.json",
            "pre_heal_rollback.safetensors",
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
        fname = f"model-mtp-{shard_tag}-{bi + 1:05d}-of-{len(shard_batches):05d}.safetensors"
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
        json.dumps({
            "code": args.code,
            "shard_tag": shard_tag,
            "effort": args.effort or "default",
            "rot_out": args.rot_out,
            "starts": args.starts,
            "damp": args.damp,
            "srow_refit": bool(args.srow_refit),
            "sequential_down": bool(not args.no_sequential_down),
            "calibrated": bool(args.capture_dir is not None),
            "code_map": str(args.code_map) if args.code_map else None,
            "stages": stage_stats,
        }, indent=2),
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
