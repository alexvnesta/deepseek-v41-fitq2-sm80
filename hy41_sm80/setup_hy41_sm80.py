#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Build `_hy41_sm80_C.so` for NVIDIA Ampere (`sm_80`) without `--use_fast_math`.

Compiles `hy41_sm80/csrc/{hy41_sm80_ops.cpp,sparse_attention.cu,fp8_index.cu}`
against the active PyTorch + CUDA toolchain, emitting ptxas register/stack/smem
diagnostics (`--ptxas-options=-v`) and strictly avoiding `--use_fast_math`.

Usage:
    python3 hy41_sm80/setup_hy41_sm80.py build_ext --inplace
"""
from __future__ import annotations

import os
import re
import subprocess
import sysconfig
import tempfile
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = Path(__file__).resolve().parent
CSRC = HERE / "csrc"

# Enforce SM80-only build (-gencode=arch=compute_80,code=sm_80 via PyTorch
# CUDAExtension) and CPU-safe compilation (never probe live GPUs).
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

include_dirs = [str(CSRC)]
cu13_inc = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cu13" / "include"
if cu13_inc.is_dir():
    include_dirs.append(str(cu13_inc))

nvcc_flags = [
    "-O3",
    "-std=c++20",
    "-lineinfo",
    "--ptxas-options=-v",
]

# Handle glibc >= 2.42 + nvcc rsqrt/rsqrtf noexcept mismatch if present.
try:
    _ldd = subprocess.check_output(["ldd", "--version"], text=True, stderr=subprocess.STDOUT)
    _m = re.search(r"(\d+)\.(\d+)", _ldd.splitlines()[0])
    if _m and (int(_m.group(1)), int(_m.group(2))) >= (2, 42):
        _shim = Path(tempfile.gettempdir()) / "hy41_sm80_glibc_rsqrt_compat.h"
        _shim.write_text(
            "#pragma once\n"
            "#if defined(__CUDACC__) && defined(__GLIBC__) && "
            "((__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 42))\n"
            "#ifndef _NV_RSQRT_SPECIFIER\n"
            "#define _NV_RSQRT_SPECIFIER noexcept(true)\n"
            "#endif\n"
            "#endif\n"
        )
        nvcc_flags.extend(["-include", str(_shim)])
except Exception:
    pass

# Guardrail: never allow --use_fast_math to sneak in via environment flags.
for flag in nvcc_flags:
    if "use_fast_math" in flag:
        raise RuntimeError("--use_fast_math is forbidden for SM80 CUDA kernels")

setup(
    name="_hy41_sm80_C",
    version="0.1.0",
    description="Hy4.1-Flash SM80 sparse MLA & software E4M3 indexer CUDA extension",
    ext_modules=[
        CUDAExtension(
            name="_hy41_sm80_C",
            sources=[
                str(CSRC / "hy41_sm80_ops.cpp"),
                str(CSRC / "sparse_attention.cu"),
                str(CSRC / "fp8_index.cu"),
            ],
            include_dirs=include_dirs,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(no_python_abi_suffix=True)},
)
