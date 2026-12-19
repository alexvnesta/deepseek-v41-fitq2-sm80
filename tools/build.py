#!/usr/bin/env python3
"""Build _fitq_C.so with torch.utils.cpp_extension (run inside the vLLM 0.35.0 image; no GPU needed)."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP = """
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(
    name="_fitq_C",
    ext_modules=[CUDAExtension(
        name="_fitq_C",
        sources=["module.cpp", "fitq_moe.cu", "fitq_fast.cu"],
        extra_compile_args={"cxx": ["-O3", "-std=c++20"],
                            "nvcc": ["-O3", "-std=c++20", "-lineinfo", "--ptxas-options=-v"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="8.0")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="fitqc_build_") as tmp:
        w = Path(tmp)
        for f in (ROOT / "csrc").iterdir():
            shutil.copy2(f, w / f.name)
        (w / "setup.py").write_text(SETUP)
        env = dict(os.environ, TORCH_CUDA_ARCH_LIST=a.arch, MAX_JOBS="4", CUDA_VISIBLE_DEVICES="")
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=w, env=env, check=True)
        built = sorted(w.glob("_fitq_C*.so"))
        assert built, "no _fitq_C*.so produced"
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built[0], out)
        print(f"built {out} ({out.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
