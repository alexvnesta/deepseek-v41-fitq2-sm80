#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Wire dsv41_engram_fastio.py into an installed vLLM 0.35.0 + ToyBox456 FITQ patches.

Two anchored edits and two installed files:

  models/deepseek_v41/common/disk_engram.py   a hook at the end of the module that, only
                                              when VLLM_DSV41_ENGRAM_FASTIO=1, imports the
                                              fast-staging module and lets it wrap
                                              DiskEngramStager
  models/deepseek_v41/nvidia/model_state.py   hands the step's batch and request states to
                                              the stager (the read-ahead needs them)
  .../common/dsv41_engram_fastio.py           the fast-staging module
  .../common/libengram_fastio.so              built here from engram_fastio.c with gcc

With the switch unset the patched files run the shipped code path: the hook does not even
import the module, and the model_state edit is skipped when no fast stager exists.

  python3 patch_engram_fastio.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, PatchError, RuntimeFile, main, sha256  # noqa: E402

MARKER = "# engram-fastio: patched"
COMMON = "models/deepseek_v41/common"
C_SOURCE = HERE / "engram_fastio.c"
LIB_BUILD = HERE / "libengram_fastio.so"
ABI_VERSION = 1

DISK_ENGRAM_TAIL = (
    "            if num_tokens_after_padding > num_tokens:\n"
    "                engram.staged_rows[num_tokens:num_tokens_after_padding].zero_()\n"
)

PATCHES = [
    FilePatch(
        target=f"{COMMON}/disk_engram.py",
        # as installed by ToyBox456/vllm-dsv41-fitq in vllm-dsv41-fitq:0.35.0-sm80 (and -vo1, -sw2)
        pristine_sha256="22d5f5997ff5f55d5d3b3c69b064f586ce7a6e1a4484c8dd989148d7176b47f1",
        marker=MARKER,
        backup_suffix=".orig-engram-fastio",
        edits=[
            (
                "install hook at the end of the module",
                DISK_ENGRAM_TAIL,
                DISK_ENGRAM_TAIL
                + "\n\n"
                + f"{MARKER}\n"
                + "# Optional fast staging (dsv41_engram_fastio.py, next to this file). Not even\n"
                + "# imported unless VLLM_DSV41_ENGRAM_FASTIO=1; a failure here leaves the shipped\n"
                + "# reader in place.\n"
                + 'if os.environ.get("VLLM_DSV41_ENGRAM_FASTIO", "0").strip() == "1":\n'
                + "    try:\n"
                + "        import sys as _sys\n"
                + "\n"
                + "        from . import dsv41_engram_fastio as _engram_fastio\n"
                + "\n"
                + "        _engram_fastio.install(_sys.modules[__name__])\n"
                + "    except Exception:  # noqa: BLE001\n"
                + '        logger.exception("Engram fast staging not installed; using the shipped reader")\n',
            ),
        ],
    ),
    FilePatch(
        target="models/deepseek_v41/nvidia/model_state.py",
        pristine_sha256="e7e383414983db3bca751b6ceb48c3eded3803b60b038285ec519108d5fcef2e",
        marker=MARKER,
        backup_suffix=".orig-engram-fastio",
        edits=[
            (
                "hand the batch to the fast stager",
                "        if self._disk_engram_stager is not None:\n"
                "            self._disk_engram_stager.stage_step(\n",
                "        if self._disk_engram_stager is not None:\n"
                f"            {MARKER} (the read-ahead reads the request states)\n"
                '            if getattr(self._disk_engram_stager, "_fastio", None) is not None:\n'
                "                self._disk_engram_stager._fastio_ctx = (input_batch, req_states)\n"
                "            self._disk_engram_stager.stage_step(\n",
            ),
        ],
    ),
]


def build_library() -> None:
    """Compile engram_fastio.c next to this script (gcc is part of the serving image)."""
    if not C_SOURCE.is_file():
        raise PatchError(f"{C_SOURCE} is missing")
    cmd = ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-pthread",
           "-o", str(LIB_BUILD), str(C_SOURCE)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise PatchError("gcc not found; build libengram_fastio.so inside the serving image") from exc
    except subprocess.CalledProcessError as exc:
        raise PatchError(f"gcc failed:\n{exc.stderr}") from exc
    LIB_BUILD.with_name(LIB_BUILD.name + ".src-sha256").write_text(sha256(C_SOURCE.read_bytes()) + "\n")


def verify_library(root: Path) -> None:
    lib_path = root / COMMON / "libengram_fastio.so"
    try:
        lib = ctypes.CDLL(str(lib_path))
        lib.eio_abi_version.restype = ctypes.c_int
        version = lib.eio_abi_version()
    except OSError as exc:
        raise PatchError(f"{lib_path} does not load: {exc}") from exc
    if version != ABI_VERSION:
        raise PatchError(f"{lib_path}: ABI {version}, expected {ABI_VERSION}")
    stamp = root / COMMON / "libengram_fastio.so.src-sha256"
    if C_SOURCE.is_file() and stamp.is_file():
        if stamp.read_text().strip() != sha256(C_SOURCE.read_bytes()):
            raise PatchError(f"{lib_path} was not built from this engram_fastio.c")


OVERLAY = Overlay(
    name="engram_fastio",
    patches=PATCHES,
    runtime=[
        RuntimeFile(HERE / "dsv41_engram_fastio.py", f"{COMMON}/dsv41_engram_fastio.py"),
        RuntimeFile(LIB_BUILD, f"{COMMON}/libengram_fastio.so"),
        RuntimeFile(LIB_BUILD.with_name(LIB_BUILD.name + ".src-sha256"),
                    f"{COMMON}/libengram_fastio.so.src-sha256"),
    ],
    prepare=build_library,
    verify=verify_library,
)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))
