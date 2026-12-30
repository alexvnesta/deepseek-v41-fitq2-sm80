#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build _fitq2_C.so (FITQ 2.0 CUDA extension for sm_80, PyTorch 2.14+cu132 / Python 3.14).

Local (inside CPU-only docker container):
  python3 tools/build_v2.py --out /out/_fitq2_C.so [--arch 8.0] [--general-only]

Remote (from macOS/host, runs throwaway CPU-only docker on ubuntuserver.local):
  python3 tools/build_v2.py --remote --out /tmp/_fitq2_C.so [--remote-out /path/on/host/_fitq2_C.so] [--general-only]

Strict IEEE RNE arithmetic: NEVER enables --use_fast_math.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = "vllm-dsv41-fitq:0.35.0-sm80-vo1-sw4"
DEFAULT_HOST = "ubuntuserver.local"
DEFAULT_REMOTE_WORK = "/tmp/fitq2-build"

GLIBC_RSQRT_COMPAT = r"""// Auto-generated compat shim for glibc >= 2.42 + nvcc rsqrt/rsqrtf noexcept mismatch.
#pragma once
#if defined(__CUDACC__) && defined(__GLIBC__) && ((__GLIBC__ > 2) || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 42))
#ifndef _NV_RSQRT_SPECIFIER
#define _NV_RSQRT_SPECIFIER noexcept(true)
#endif
#endif
"""


def _glibc_version() -> tuple[int, int]:
    try:
        out = subprocess.check_output(["ldd", "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"(\d+)\.(\d+)", out.splitlines()[0])
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return (0, 0)


def _make_setup_py(sources: list[str], extra_nvcc: list[str], extra_cxx: list[str]) -> str:
    return f"""from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="_fitq2_C",
    ext_modules=[CUDAExtension(
        name="_fitq2_C",
        sources={sources!r},
        extra_compile_args={{
            "cxx": {extra_cxx!r},
            "nvcc": {extra_nvcc!r},
        }},
    )],
    cmdclass={{"build_ext": BuildExtension}},
)
"""


def build_local(args: argparse.Namespace) -> None:
    csrc = ROOT / "csrc_v2"
    if not csrc.is_dir():
        raise SystemExit(f"missing source directory: {csrc}")

    sources = ["module_v2.cpp", "fitq2_ref_ops.cu"]
    extra_cxx = ["-O3", "-std=c++20"]
    extra_nvcc = ["-O3", "-std=c++20", "-lineinfo", "--ptxas-options=-v"]

    if args.general_only:
        extra_cxx.append("-DFITQ2_GENERAL_ONLY=1")
        extra_nvcc.append("-DFITQ2_GENERAL_ONLY=1")
    else:
        if not (csrc / "fitq2_fast.cu").is_file():
            raise SystemExit(
                f"missing {csrc / 'fitq2_fast.cu'} (pass --general-only to compile without fitq2_fast.cu)"
            )
        sources.append("fitq2_fast.cu")
        if (csrc / "fitq2_linear_fast.cu").is_file():
            sources.append("fitq2_linear_fast.cu")
        if (csrc / "fitq2_grouped_woa_and_prefill.cu").is_file():
            sources.append("fitq2_grouped_woa_and_prefill.cu")

    # Guard against accidentally sneaking --use_fast_math into nvcc flags.
    assert "--use_fast_math" not in extra_nvcc and "-use_fast_math" not in extra_nvcc

    with tempfile.TemporaryDirectory(prefix="fitq2c_build_") as tmp:
        w = Path(tmp)
        for f in csrc.iterdir():
            if f.is_file():
                shutil.copy2(f, w / f.name)

        glibc = _glibc_version()
        if glibc >= (2, 42) or args.force_glibc_compat:
            compat = w / "fitq2_glibc_compat.h"
            compat.write_text(GLIBC_RSQRT_COMPAT, encoding="utf-8")
            extra_nvcc.extend(["-include", str(compat)])
            print(f"[build_v2] glibc {glibc[0]}.{glibc[1]} detected: enabling rsqrt compat shim")

        (w / "setup.py").write_text(_make_setup_py(sources, extra_nvcc, extra_cxx), encoding="utf-8")

        env = dict(
            os.environ,
            TORCH_CUDA_ARCH_LIST=args.arch,
            MAX_JOBS=str(args.jobs),
            CUDA_VISIBLE_DEVICES="",
        )
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=w, env=env, check=True)
        built = sorted(w.glob("_fitq2_C*.so"))
        assert built, "no _fitq2_C*.so produced"
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built[0], out)
        print(f"built {out} ({out.stat().st_size / 2**20:.2f} MiB)")


def build_remote(args: argparse.Namespace) -> None:
    host = args.host
    rwork = args.remote_work.rstrip("/")
    rsrc = f"{rwork}/src"
    rout_dir = f"{rwork}/out"
    so_name = Path(args.remote_out).name if args.remote_out else Path(args.out).name

    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {shlex.quote(rsrc)}/csrc_v2 {shlex.quote(rsrc)}/tools {shlex.quote(rout_dir)}"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-a", "--delete", f"{ROOT / 'csrc_v2'}/", f"{host}:{rsrc}/csrc_v2/"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-a", str(ROOT / "tools" / "build_v2.py"), f"{host}:{rsrc}/tools/build_v2.py"],
        check=True,
    )

    inner_flags = [
        "python3", "/src/tools/build_v2.py",
        "--out", f"/out/{so_name}",
        "--arch", args.arch,
        "--jobs", str(args.jobs),
    ]
    if args.general_only:
        inner_flags.append("--general-only")
    if args.force_glibc_compat:
        inner_flags.append("--force-glibc-compat")

    docker_cmd = (
        f"timeout 1200 docker run --rm --entrypoint bash "
        f"-e CUDA_VISIBLE_DEVICES= "
        f"-v {shlex.quote(rsrc)}:/src:ro "
        f"-v {shlex.quote(rout_dir)}:/out "
        f"{shlex.quote(args.image)} "
        f"-c {shlex.quote(' '.join(shlex.quote(x) for x in inner_flags))}"
    )
    print(f"[build_v2] running CPU-only docker build on {host} ({args.image}) ...")
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, docker_cmd], check=True)

    remote_so = f"{rout_dir}/{so_name}"
    if args.remote_out and args.remote_out != remote_so:
        subprocess.run(
            [
                "ssh", "-o", "BatchMode=yes", host,
                f"mkdir -p {shlex.quote(str(Path(args.remote_out).parent))} && cp -f {shlex.quote(remote_so)} {shlex.quote(args.remote_out)}",
            ],
            check=True,
        )
        remote_so = args.remote_out
    if args.out and not args.no_fetch:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["scp", "-q", f"{host}:{remote_so}", str(out_p)], check=True)
        print(f"[build_v2] fetched {out_p} ({out_p.stat().st_size / 2**20:.2f} MiB)")
    else:
        print(f"[build_v2] remote artifact ready at {host}:{remote_so}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build FITQ 2.0 _fitq2_C.so CUDA extension")
    ap.add_argument("--out", required=True, help="Output .so path (local path inside container or fetched locally with --remote)")
    ap.add_argument("--arch", default="8.0", help="TORCH_CUDA_ARCH_LIST (default: 8.0)")
    ap.add_argument("--jobs", type=int, default=4, help="MAX_JOBS for parallel nvcc/cxx build")
    ap.add_argument("--general-only", action="store_true", help="Compile without fitq2_fast.cu (general path only)")
    ap.add_argument("--force-glibc-compat", action="store_true", help="Force glibc >= 2.42 rsqrt compat header")
    ap.add_argument("--remote", action="store_true", help="Sync csrc_v2/ to remote host and build inside throwaway CPU-only docker")
    ap.add_argument("--host", default=DEFAULT_HOST, help=f"SSH host for --remote (default: {DEFAULT_HOST})")
    ap.add_argument("--image", default=DEFAULT_IMAGE, help=f"Docker image for --remote (default: {DEFAULT_IMAGE})")
    ap.add_argument("--remote-work", default=DEFAULT_REMOTE_WORK, help="Remote staging dir for --remote")
    ap.add_argument("--remote-out", default="", help="Optional final path on remote host")
    ap.add_argument("--no-fetch", action="store_true", help="With --remote, leave .so on remote host without scp back")
    args = ap.parse_args()
    if args.remote:
        build_remote(args)
    else:
        build_local(args)


if __name__ == "__main__":
    main()
