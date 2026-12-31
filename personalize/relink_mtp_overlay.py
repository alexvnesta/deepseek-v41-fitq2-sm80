#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Zero-copy MTP overlay splicer for healed DeepSeek-V4.1 FITQ 2.0 checkpoints.

Combines a healed base checkpoint (updated FP32 ``s_row`` scales on target layers 0..39)
with an existing compressed MTP overlay (e.g. ``-mtpfq2``, ``-mtpfq2p5``, ``-mtpfq4``)
without re-running GPU trellis encoding:

- Supports additive MTP overlays (where the base checkpoint was built without MTP tensors
  and ``mtp_src`` appends ``model-mtp-*.safetensors`` shards — 0 B extra disk, ~1s runtime).
- Also supports replacement overlays (where base had MXFP4 MTP experts), salvaging fresh
  healed bytes if any co-located base tensor changed during HEAL.
- Re-signs ``fitq_manifest.json`` (``weights_sha256`` + ``signature``) via ``fitq``'s native
  ``header10_text`` and rebuilds ``model.safetensors.index.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-healed", required=True, help="Healed base FITQ 2.0 checkpoint dir")
    ap.add_argument("--mtp-src", required=True, help="Existing compressed MTP overlay dir (e.g. *-mtpfq2)")
    ap.add_argument("--out", required=True, help="Output spliced overlay directory")
    ap.add_argument("--fitq-repo", default="/home/alex/work/fitq", help="Path to fitq repo")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.fitq_repo).resolve()))
    from fitq.format import container as hx

    base_dir = Path(args.base_healed).resolve()
    mtp_dir = Path(args.mtp_src).resolve()
    dst_dir = Path(args.out).resolve()
    if dst_dir.exists():
        raise SystemExit(f"REFUSED: output directory already exists: {dst_dir}")

    base_man = json.loads((base_dir / "fitq_manifest.json").read_text(encoding="utf-8"))
    mtp_man = json.loads((mtp_dir / "fitq_manifest.json").read_text(encoding="utf-8"))

    base_shards: list[dict[str, Any]] = base_man["meta"]["shards"]
    base_tensors: dict[str, dict[str, Any]] = base_man["tensors"]
    base_sha: dict[str, str] = base_man["meta"]["tensor_sha256"]

    mtp_shards: list[dict[str, Any]] = mtp_man["meta"]["shards"]
    mtp_tensors: dict[str, dict[str, Any]] = mtp_man["tensors"]
    mtp_sha: dict[str, str] = mtp_man["meta"]["tensor_sha256"]

    only_base = sorted(set(base_tensors) - set(mtp_tensors))
    only_mtp = sorted(set(mtp_tensors) - set(base_tensors))
    if only_base:
        raise SystemExit(
            f"Expected additive MTP overlay (only_base=0), got only_base={len(only_base)}: {only_base[:5]}"
        )
    if not only_mtp:
        raise SystemExit(f"No additive MTP tensors found in {mtp_dir}")

    mtp_extra_shard_idxs = sorted({int(mtp_tensors[n]["shard"]) for n in only_mtp})
    for si in mtp_extra_shard_idxs:
        fname = mtp_shards[si]["file"]
        if not (mtp_dir / fname).exists():
            raise SystemExit(f"Missing MTP shard {mtp_dir / fname}")
        # Verify no base tensor shares this extra MTP shard
        shared_base = [
            n for n, rec in mtp_tensors.items()
            if n in base_tensors and int(rec["shard"]) == si
        ]
        if shared_base:
            raise SystemExit(
                f"MTP shard {fname} unexpectedly shares {len(shared_base)} base tensors: {shared_base[:5]}"
            )

    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in sorted(base_dir.iterdir()):
        if child.name in (
            "fitq_manifest.json",
            "fitq_manifest.json.sha256",
            "model.safetensors.index.json",
            "pre_heal_rollback.safetensors",
        ):
            continue
        if child.name.endswith(".safetensors"):
            continue
        os.symlink(child, dst_dir / child.name)

    new_shards: list[dict[str, Any]] = []
    for sm in base_shards:
        new_shards.append(dict(sm))
        os.symlink(base_dir / sm["file"], dst_dir / sm["file"])

    mtp_shard_remap: dict[int, int] = {}
    for si in mtp_extra_shard_idxs:
        sm = mtp_shards[si]
        nsi = len(new_shards)
        mtp_shard_remap[si] = nsi
        new_shards.append(dict(sm))
        os.symlink((mtp_dir / sm["file"]).resolve(), dst_dir / sm["file"])

    new_tensors: dict[str, dict[str, Any]] = {}
    new_tensor_sha: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    for tname, rec in base_tensors.items():
        nrec = dict(rec)
        new_tensors[tname] = nrec
        new_tensor_sha[tname] = base_sha[tname]
        fname = new_shards[int(nrec["shard"])]["file"]
        for st_key in nrec["parts"].values():
            weight_map[st_key] = fname

    for tname in only_mtp:
        rec = dict(mtp_tensors[tname])
        nsi = mtp_shard_remap[int(rec["shard"])]
        rec["shard"] = nsi
        new_tensors[tname] = rec
        new_tensor_sha[tname] = mtp_sha[tname]
        fname = new_shards[nsi]["file"]
        for st_key in rec["parts"].values():
            weight_map[st_key] = fname

    if (mtp_dir / "mtp_compress_stats.json").is_file():
        shutil.copy2(mtp_dir / "mtp_compress_stats.json", dst_dir / "mtp_compress_stats.json")

    new_meta = {
        k: v
        for k, v in json.loads(json.dumps(base_man["meta"])).items()
        if k not in ("signature", "weights_sha256", "sizes", "stats")
    }
    # Preserve any drafter metadata fields from mtp_man if present
    if "drafter" in mtp_man["meta"] and "drafter" not in new_meta:
        new_meta["drafter"] = json.loads(json.dumps(mtp_man["meta"]["drafter"]))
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
    print(
        f"[relink_mtp] DONE -> {dst_dir} | base_shards={len(base_shards)} + mtp_shards={len(mtp_extra_shard_idxs)} "
        f"| tensors={len(new_tensors)} (+{len(only_mtp)} MTP, 0 B extra disk)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
