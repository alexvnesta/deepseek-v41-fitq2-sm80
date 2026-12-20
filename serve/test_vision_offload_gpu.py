#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""GPU check of the vision-offload prefetch path (VLLM_DSV41_VISION_OFFLOAD_PREFETCH=1).

  python3 test_vision_offload_gpu.py                 # one free GPU, well under a minute
  python3 test_vision_offload_gpu.py --dry-run-cpu   # self-check of this script, no GPU

Needs no checkpoint. It builds a synthetic tower with the layout and the sizes of the
TP=2 production tower (36 stages, about 0.45 GiB: a 1.2 MiB patch embed, 32 blocks of
12 MiB, a norm, 45 MiB and 25 MiB aligner projections), installs the real
``dsv41_vision_offload`` hooks through ``install()`` with the production environment
switches, and compares, for a small and a large image:

  * the output of the prefetch path with the output of the shipped per-tensor path, bit
    for bit, pass by pass, also with VERIFY on and with many passes queued back to back
    while other work on the compute stream allocates and frees blocks of the buffers' sizes
    (so the copy stream runs while Python is far ahead of the GPU);
  * peak GPU memory of a pass against the two buffers, and memory at rest against zero;
  * wall time of a pass for both paths.

The last line is ``PASS`` or ``FAIL``; the exit status follows it. A control run with the
ordering waits removed is reported for information only: it shows whether this run would
have noticed a broken schedule.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import logging
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import dsv41_vision_offload as vo  # the copy next to this script
except ImportError:  # run from elsewhere inside the patched image
    from vllm.models.deepseek_v41.nvidia import dsv41_vision_offload as vo

MIB = 1 << 20
PATCH_DIM = 3 * 14 * 14
ENV_NAMES = (
    vo.ENV_ENABLE,
    vo.ENV_PIN,
    vo.ENV_PREFETCH,
    vo.ENV_PREFETCH_MAX_MB,
    vo.ENV_PREFETCH_VERIFY,
)


# --- synthetic tower -----------------------------------------------------------------------


def _uniform(shape, gen: torch.Generator, scale: float, dtype) -> torch.Tensor:
    return torch.rand(shape, generator=gen).mul_(2).sub_(1).mul_(scale).to(dtype)


class Linear(nn.Module):
    def __init__(self, n_in: int, n_out: int, gen, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(
            _uniform((n_out, n_in), gen, n_in**-0.5, torch.bfloat16), requires_grad=False
        )
        if bias:
            self.bias = nn.Parameter(
                _uniform((n_out,), gen, 0.05, torch.bfloat16), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, gen):
        super().__init__()
        weight = _uniform((dim,), gen, 0.5, torch.float32) + 1.0  # float32, as in the ViT
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide = x.float()
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (wide * self.weight).to(x.dtype)


class PatchEmbed(nn.Module):
    def __init__(self, dim: int, gen):
        super().__init__()
        self.proj = Linear(PATCH_DIM, dim, gen)
        self.register_buffer("perm", torch.randperm(PATCH_DIM, generator=gen))  # int64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # remainder: always a legal index, so even the control run (which reads weights that
        # are not there yet) cannot trip a device-side assert.
        return self.proj(x[:, self.perm.remainder(PATCH_DIM)])


class Block(nn.Module):
    """About 12 x (dim / 1024)^2 MiB in eight tensors, every element of which is read."""

    def __init__(self, dim: int, gen):
        super().__init__()
        self.norm1 = RMSNorm(dim, gen)
        self.mix = Linear(dim, 3 * dim // 2, gen, bias=False)
        self.out = Linear(dim // 2, dim, gen, bias=False)
        self.norm2 = RMSNorm(dim, gen)
        self.w1 = Linear(dim, 2 * dim, gen)
        self.w2 = Linear(2 * dim, dim, gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b, c = self.mix(self.norm1(x)).chunk(3, dim=-1)
        x = x + self.out(torch.sigmoid(a * b) * c)
        return x + self.w2(torch.nn.functional.gelu(self.w1(self.norm2(x))))


class ViT(nn.Module):
    def __init__(self, dim: int, n_blocks: int, gen):
        super().__init__()
        self.patch_embed = PatchEmbed(dim, gen)
        self.blocks = nn.ModuleList([Block(dim, gen) for _ in range(n_blocks)])
        self.norm = RMSNorm(dim, gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Aligner(nn.Module):
    def __init__(self, dim: int, gen):
        super().__init__()
        mid = dim * 5 // 2
        self.w1 = Linear(9 * dim, mid, gen)  # 45 MiB at dim 1024
        self.w2 = Linear(mid, 2 * mid, gen)  # 25 MiB

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(x.shape[0] // 9, -1)  # the 3 x 3 patch merge
        return self.w2(torch.nn.functional.gelu(self.w1(x)))


class Tower(nn.Module):
    def __init__(self, dim: int, n_blocks: int, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vision = ViT(dim, n_blocks, gen)
        self.aligner = Aligner(dim, gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.aligner(self.vision(x))


# --- backends used only by this script ---------------------------------------------------


class _NoWaitBackend(vo._CudaBackend):
    """Control: the schedule without its ordering. Expected to corrupt weights."""

    def wait(self, stream, event) -> None:
        pass


class _DryRunBackend(vo._CudaBackend):
    """--dry-run-cpu: every operation runs at once on the host. Tests nothing about CUDA."""

    needs_pinned_arena = False

    def supports(self, device) -> bool:
        return True

    def capturing(self) -> bool:
        return False

    def main_stream(self, device):
        return "main"

    def new_copy_stream(self, device):
        return "copy"

    def copy(self, dst, src, stream, tag) -> None:
        dst.copy_(src)

    def record(self, stream, tag):
        return tag

    def wait(self, stream, event) -> None:
        pass

    def synchronize(self, stream) -> None:
        pass


# --- measurement ---------------------------------------------------------------------------


class Bench:
    def __init__(self, device: torch.device, dry_run: bool, passes: int):
        self.device = device
        self.dry_run = dry_run
        self.passes = passes
        self.failures: list[str] = []
        self.records: list[logging.LogRecord] = []

    def check(self, ok: bool, what: str) -> bool:
        print(f"  [{'ok' if ok else 'FAILED'}] {what}")
        if not ok:
            self.failures.append(what)
        return ok

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def allocated(self) -> int:
        return torch.cuda.memory_allocated(self.device) if self.device.type == "cuda" else 0

    def peak(self) -> int:
        if self.device.type != "cuda":
            return 0
        return torch.cuda.max_memory_allocated(self.device)

    def reset_peak(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def offloaded(self, base: nn.Module, env: dict[str, str], backend=None):
        """A copy of the tower with the offload installed the way the engine installs it."""
        for name in ENV_NAMES:
            os.environ.pop(name, None)
        os.environ[vo.ENV_ENABLE] = "1"
        os.environ.update(env)
        kwargs: dict = {}
        if self.dry_run:
            kwargs.update(pin=False, mover=lambda host, device: host.clone(), force_upload=True)
            if env.get(vo.ENV_PREFETCH) == "1" and env.get(vo.ENV_PIN) != "0":
                backend = _DryRunBackend()
        if backend is not None:
            kwargs["prefetch_backend"] = backend
        model = copy.deepcopy(base)
        offload = vo.install(model, **kwargs)
        assert offload is not None
        return model, offload

    def run(self, model: nn.Module, x: torch.Tensor) -> dict:
        """Warm up, then time `passes` passes and measure the memory of one more."""
        wall, python, outs = [], [], []
        with torch.inference_mode():
            for _ in range(2):
                model(x)
            for _ in range(self.passes):
                self.sync()
                start = time.perf_counter()
                out = model(x)
                returned = time.perf_counter()
                self.sync()
                done = time.perf_counter()
                wall.append((done - start) * 1e3)
                python.append((returned - start) * 1e3)
                outs.append(out.cpu())
                del out
            self.sync()
            rest_before = self.allocated()
            self.reset_peak()
            out = model(x)
            self.sync()
            peak = self.peak() - rest_before
            del out
            self.sync()
            rest = self.allocated() - rest_before
        return {
            "outs": outs,
            "ms": statistics.median(wall),
            "python_ms": statistics.median(python),
            "peak": peak,
            "rest": rest,
        }

    def queued(self, model: nn.Module, x: torch.Tensor, sizes, passes: int) -> list[torch.Tensor]:
        """Passes issued back to back, no synchronize, with allocator churn in between."""
        outs = []
        with torch.inference_mode():
            for _ in range(passes):
                # Other work on the compute stream: blocks of the buffers' sizes, written by
                # kernels that are still queued when the host frees them. The next pass's
                # buffers are allocated straight onto these blocks.
                junk = [torch.empty(n, dtype=torch.uint8, device=self.device) for n in sizes]
                for block in junk:
                    block.fill_(0xFF)
                del junk, block
                outs.append(model(x))
            self.sync()
            return [out.cpu() for out in outs]


def same(outs: list[torch.Tensor], want: torch.Tensor) -> int:
    """How many outputs are bit-identical to the reference."""
    return sum(out.dtype == want.dtype and torch.equal(out, want) for out in outs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dim", type=int, default=1024, help="ViT width (1024: production sizes)")
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--passes", type=int, default=7, help="timed passes per path and size")
    parser.add_argument("--queued", type=int, default=16, help="back-to-back passes in the stress")
    parser.add_argument("--slack-mb", type=float, default=16.0, help="allocator rounding allowance")
    parser.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="run this script's logic on the CPU with a stand-in backend (tests no CUDA path)",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    dry_run = args.dry_run_cpu
    if dry_run:
        device = torch.device("cpu")
        args.dim, args.blocks, sizes_px = min(args.dim, 64), min(args.blocks, 4), (9 * 4, 9 * 16)
        print("DRY RUN ON THE CPU: checks this script's logic only, not the CUDA path.")
    else:
        if not torch.cuda.is_available():
            print("no CUDA device is available (use --dry-run-cpu for a script self-check)")
            print("FAIL")
            return 1
        device = torch.device(args.device)
        sizes_px = (9 * 64, 9 * 608)  # 576 patches (about 336 px) and 5,472 (about 1024 px)
    bench = Bench(device, dry_run, args.passes)

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            bench.records.append(record)

    vo.logger.addHandler(Capture(level=logging.INFO))
    if vo.logger.getEffectiveLevel() > logging.INFO:
        vo.logger.setLevel(logging.INFO)

    module_path = Path(vo.__file__)
    print(f"module   {module_path} sha256 {hashlib.sha256(module_path.read_bytes()).hexdigest()}")
    print(f"torch    {torch.__version__}, device {device}", end="")
    print(f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")

    base = Tower(args.dim, args.blocks).eval()
    gen = torch.Generator().manual_seed(1)
    inputs = {
        n: _uniform((n, PATCH_DIM), gen, 1.0, torch.bfloat16).to(device) for n in sizes_px
    }

    # Reference 1: the tower resident on the device, no offload at all.
    resident = copy.deepcopy(base).to(device)
    results: dict[tuple[str, int], dict] = {}
    for n, x in inputs.items():
        results["resident", n] = bench.run(resident, x)
    del resident
    bench.sync()

    def measure(label: str, env: dict[str, str], backend=None):
        model, offload = bench.offloaded(base, env, backend)
        for n, x in inputs.items():
            results[label, n] = bench.run(model, x)
        return model, offload

    # Reference 2, the one the acceptance rests on: the shipped per-tensor path.
    model, shipped = measure("shipped", {})
    n_stages = len(shipped.stages)
    spans = [stage.span for stage in shipped.stages]
    buffers = (max(spans[0::2]), max(spans[1::2], default=0))
    print(
        f"tower    {sum(len(s.slots) for s in shipped.stages)} tensors in {n_stages} stages, "
        f"{shipped.nbytes / MIB:.1f} MiB, largest stage "
        f"{shipped.largest_stage_bytes / MIB:.1f} MiB, "
        f"arena {'page-locked' if shipped.pinned else 'pageable'}; "
        f"prefetch buffers {buffers[0] / MIB:.1f} + {buffers[1] / MIB:.1f} MiB"
    )
    shipped.remove()
    del model

    model, prefetch = measure("prefetch", {vo.ENV_PREFETCH: "1"})
    passes_per_size = args.passes + 3  # warm-up, timed, memory
    state = prefetch.prefetch
    stats = prefetch.stats

    print("\nchecks")
    want = {n: results["shipped", n]["outs"][0] for n in inputs}
    for n in inputs:
        bench.check(
            bool(torch.isfinite(want[n].float()).all()) and bool(want[n].float().abs().sum() > 0),
            f"{n} patches: the reference output is finite and non-zero",
        )
        bench.check(
            same(results["shipped", n]["outs"], want[n]) == args.passes,
            f"{n} patches: the shipped path repeats itself bit for bit ({args.passes} passes)",
        )
        got = same(results["prefetch", n]["outs"], want[n])
        bench.check(
            got == args.passes,
            f"{n} patches: prefetch output bit-identical to the shipped path "
            f"({got}/{args.passes} passes)",
        )
        resident_same = same(results["resident", n]["outs"], want[n])
        print(
            f"  [info] {n} patches: resident (no offload) output "
            f"{'bit-identical to' if resident_same == args.passes else 'DIFFERS from'} "
            "the shipped path"
        )
    if not dry_run:
        bench.check(shipped.pinned and prefetch.pinned, "the host arena is page-locked")
    bench.check(
        state is not None
        and state.disabled is None
        and stats.buffered_stages == stats.uploads == len(inputs) * passes_per_size * n_stages
        and stats.prefetched_stages == len(inputs) * passes_per_size * (n_stages - 1)
        and stats.stale_prefetches == 0,
        "every stage of every prefetch pass ran from a buffer, all but the first copied ahead "
        f"(buffered {stats.buffered_stages}, ahead {stats.prefetched_stages}, "
        f"uploads {stats.uploads})",
    )
    if state is not None:
        bench.check(state.sizes == buffers, "buffer sizes: largest even and largest odd stage")
    slack = int(args.slack_mb * MIB)
    for n in inputs:
        extra = results["prefetch", n]["peak"] - results["resident", n]["peak"]
        was = results["shipped", n]["peak"] - results["resident", n]["peak"]
        bench.check(
            dry_run or extra <= sum(buffers) + slack,
            f"{n} patches: peak GPU memory beyond the activations is {extra / MIB:.1f} MiB, within "
            f"the two buffers ({sum(buffers) / MIB:.1f} MiB) + {args.slack_mb:g} MiB "
            f"(shipped path: {was / MIB:.1f} MiB)",
        )
        bench.check(
            results["prefetch", n]["rest"] == 0 and stats.buffer_bytes == 0,
            f"{n} patches: nothing left on the GPU after a prefetch pass "
            f"({results['prefetch', n]['rest']} B)",
        )

    # Passes queued back to back with allocator churn: Python far ahead of the GPU.
    large = max(inputs)
    outs = bench.queued(model, inputs[large], buffers, args.queued)
    got = same(outs, want[large])
    bench.check(
        got == args.queued and (state is None or state.disabled is None),
        f"{large} patches: {args.queued} passes queued without a synchronize, allocator churn "
        f"between them: {got}/{args.queued} bit-identical",
    )
    prefetch.remove()
    del model, outs

    # VERIFY: every buffer is compared with a fresh upload, before and after its stage.
    budget = 2
    model, verify = measure(
        "verify", {vo.ENV_PREFETCH: "1", vo.ENV_PREFETCH_VERIFY: str(budget)}
    )
    state = verify.prefetch
    for n in inputs:
        got = same(results["verify", n]["outs"], want[n])
        bench.check(
            got == args.passes,
            f"{n} patches: output with VERIFY={budget} bit-identical ({got}/{args.passes} passes)",
        )
    lines = [r.getMessage() for r in bench.records if "prefetch verified" in r.getMessage()]
    bench.check(
        state is not None
        and state.mismatches == 0
        and state.disabled is None
        and state.verified_passes == budget
        and state.verified_stages == budget * n_stages
        and len(lines) == 1
        and lines[0].endswith(f"passes={budget} stages={budget * n_stages} mismatches=0"),
        f"verify log line: {lines[0] if lines else '(none)'}",
    )
    verify.remove()
    del model

    # Fallbacks that can be shown without breaking anything.
    model, pageable = measure("pageable", {vo.ENV_PREFETCH: "1", vo.ENV_PIN: "0"})
    bench.check(
        pageable.prefetch is None
        and all(same(results["pageable", n]["outs"], want[n]) == args.passes for n in inputs),
        "pageable arena: prefetch is refused, the shipped path runs, same output",
    )
    pageable.remove()
    del model
    model, capped = measure(
        "capped", {vo.ENV_PREFETCH: "1", vo.ENV_PREFETCH_MAX_MB: f"{sum(buffers) / MIB / 2:.6f}"}
    )
    bench.check(
        capped.prefetch is None
        and all(same(results["capped", n]["outs"], want[n]) == args.passes for n in inputs),
        f"{vo.ENV_PREFETCH_MAX_MB} below the two buffers: prefetch is refused, same output",
    )
    capped.remove()
    del model

    # Control, for information: the same stress with the ordering waits removed.
    try:
        model, broken = bench.offloaded(base, {vo.ENV_PREFETCH: "1"}, backend=_NoWaitBackend())
        outs = bench.queued(model, inputs[large], buffers, args.queued)
        bad = args.queued - same(outs, want[large])
        note = (
            "this run would have noticed a broken schedule"
            if bad
            else "this run did not expose a broken schedule (timing-dependent)"
        )
        if dry_run:
            note = "not meaningful in a dry run"
        print(
            f"  [info] control without the ordering waits: {bad}/{args.queued} passes differ; "
            f"{note}"
        )
        broken.remove()
        del model, outs
        bench.sync()
    except Exception as exc:  # the control must never decide the result
        print(
            f"  [info] control without the ordering waits: not run ({type(exc).__name__}: {exc})"
        )

    print("\nlog lines from the module")
    for record in bench.records:
        message = record.getMessage()
        if "prefetch" in message:
            print(f"  {record.levelname:<7} {message}")

    print(
        f"\ntiming (median of {args.passes} passes; python = time until the pass returned, "
        "before any synchronize)"
    )
    print(
        f"  {'patches':>8} {'path':<10} {'pass ms':>9} {'python ms':>10} {'peak MiB':>9} "
        f"{'rest B':>7}"
    )
    for n in inputs:
        for label in ("resident", "shipped", "prefetch", "verify", "pageable"):
            r = results[label, n]
            print(
                f"  {n:>8} {label:<10} {r['ms']:>9.2f} {r['python_ms']:>10.2f} "
                f"{r['peak'] / MIB:>9.1f} {r['rest']:>7}"
            )
        shipped_ms, prefetch_ms = results["shipped", n]["ms"], results["prefetch", n]["ms"]
        print(
            f"  {n:>8} prefetch saves {shipped_ms - prefetch_ms:.2f} ms per pass "
            f"({(1 - prefetch_ms / shipped_ms) * 100:.0f}%)"
        )
    print("  (verify synchronizes at every stage and uploads every stage twice more: it is slow)")

    elapsed = time.perf_counter() - started
    print(f"\n{elapsed:.1f} s, {len(bench.failures)} failed check(s)")
    for failure in bench.failures:
        print(f"  FAILED: {failure}")
    if dry_run:
        print("DRY-RUN OK" if not bench.failures else "DRY-RUN FAILED")
        return 1 if bench.failures else 0
    print("PASS" if not bench.failures else "FAIL")
    return 1 if bench.failures else 0


if __name__ == "__main__":
    sys.exit(main())
