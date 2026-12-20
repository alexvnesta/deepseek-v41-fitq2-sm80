#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Two-GPU parity test of the one-shot Lamport all-reduce (patch_ampere_one_shot_tp2.py).

Run it in a container of the patched image while production is stopped (it needs both
GPUs idle; it does not need the model checkpoint):

  docker run --rm --name sw4-s4-gpu-test --gpus all --ipc=host \
    --ulimit memlock=-1:-1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -v "$PWD":/src:ro --entrypoint python3 <the -sw4 image> \
    /src/test_ampere_one_shot_tp2_gpu.py

The parent starts one process per GPU. Each process sets up torch.distributed the way a
vLLM TP=2 worker does (default group on NCCL over a TCP store, the TP device group from
`new_group`, device `cuda:<rank>`) and builds two `AmpereAllReduce` objects on it, each
with its own mailbox: the two-shot reference (switch unset) and the one-shot
(VLLM_DSV41_AMPERE_ONE_SHOT_TP2=1). Both ranks then run the same sequence of calls:

  eager       all five kernels (all_reduce, post_collapse and finalize_post_collapse, each
              of the last two with and without the stream mean) at 1, 5, 6, 24 and 128
              rows, on finite inputs and on inputs with +0, -0, subnormals, the smallest
              and largest normals, infinities and NaNs of several payloads (every pair of
              them across the two ranks included): every output of the one-shot must equal
              the two-shot's as int16, on both ranks; the plain sum of exact integers must
              be the exact sum; the ranks' outputs must agree with each other.
  graphs      CUDA graphs of four reductions (all three entry points) at 6, 24 and 128
              rows, replayed 5,000 times with the one-shot in a fixed pseudo-random
              interleaving, on inputs that change every replay; every replay is compared
              with the two-shot graph's outputs for the same inputs (the generation of a
              row wraps every three reductions), with a full count at the end.
  timing      microseconds per call, two-shot against one-shot, at 6 and 24 rows: the
              median over 300 replays of a CUDA graph of 64 calls, timed from the replay
              to the end of the synchronize on each rank.
  guard       last, the two ranks construct an `AmpereAllReduce` with different
              settings on purpose: both must raise instead of building one.

Every wait of the parent has a timeout (a broken protocol leaves a kernel polling
forever): when a rank stays silent past its phase's limit, or the whole run passes its
budget, the parent kills both children by pid and prints `FAIL: timeout in <phase>`. The
last line is `PASS` or `FAIL`, and the exit status follows it.

`--rehearse` runs the same parent, children and checks on CPU with a small torch model in
place of the kernels (the two processes exchange the partial rows over a socket). It
proves this harness, not the kernels; `--rehearse hang|crash|mismatch` injects a fault.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import multiprocessing.connection
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback

ENV = "VLLM_DSV41_AMPERE_ONE_SHOT_TP2"
# DeepSeek-V4.1-Flash: hidden size, routes a token; the kernels' row capacity.
HIDDEN, TOP_K, CAPACITY = 5120, 6, 128
EPS = 1e-6
PROTOCOLS = ("two-shot", "one-shot")

PARITY_ROWS = (1, 5, 6, 24, 128)
INPUT_KINDS = ("finite", "specials")
# Leading columns that hold small integers in the finite inputs: their sums are exact.
EXACT = 256

GRAPH_ROWS = (6, 24, 128)
GRAPH_WEIGHTS = (9, 9, 2)
GRAPH_REDUCTIONS = 4  # not a multiple of the three generations
POOL = 4  # input sets a graph cycles through
PROGRESS_EVERY = 500

TIMING_ROWS = (6, 24)
TIMING_KINDS = ("all_reduce", "post_collapse", "finalize_post_collapse")
TIMING_CALLS, TIMING_WARMUP, TIMING_REPLAYS = 64, 20, 300

# Seconds a rank may stay silent in a phase, and the whole run's budget.
SETUP_TIMEOUT, PHASE_TIMEOUT, BUDGET = 150.0, 60.0, 270.0
BUSY_MIB = 4096

# BF16 bit patterns: zeros, subnormals and the smallest normals; then the largest
# normals, infinities, NaNs (quiet and signaling, several payloads, both signs) and ones.
ZERO_LIKE = (0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080)
EXTREME = (
    0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7FC1, 0x7FFF, 0xFFFF,
    0x7F81, 0x7FA5, 0xFF81, 0x3F80, 0xBF80,
)  # fmt: skip


# ---------------------------------------------------------------------------
# Inputs (generated on CPU from fixed seeds, so both ranks hold the same data)
# ---------------------------------------------------------------------------


def _bits(patterns):
    import torch

    return torch.tensor([p - 0x10000 if p >= 0x8000 else p for p in patterns], dtype=torch.int16)


def _random_bf16(shape, generator):
    import torch

    magnitude = torch.exp2(torch.randint(-12, 13, shape, generator=generator).float())
    return (torch.randn(shape, generator=generator) * magnitude).to(torch.bfloat16)


def _scatter(values, row_kind, generator) -> None:
    """Overwrite elements of `values` (BF16 `[2, n, hidden]`) with special bit
    patterns: any of them in rows of kind 0, zeros and subnormals in rows of kind 1."""
    import torch

    bits = values.view(torch.int16)
    for kind, patterns, share in ((0, ZERO_LIKE + EXTREME, 1 / 32), (1, ZERO_LIKE, 1 / 8)):
        rows = (row_kind == kind).nonzero().flatten()
        if rows.numel() == 0:
            continue
        table = _bits(patterns)
        shape = (2, rows.numel(), values.shape[-1])
        mask = torch.rand(shape, generator=generator) < share
        pick = table[torch.randint(0, table.numel(), shape, generator=generator)]
        bits[:, rows] = torch.where(mask, pick, bits[:, rows])


class _Case:
    """The inputs of one set of calls, on CPU. `x`, `shared` and `routes` hold
    both ranks' partial rows (`[rank]`); everything else is the same on both ranks,
    as the residual streams, mixes and norm weight are in the model."""

    def __init__(self, rows: int, kind: str, variant: int):
        import torch

        specials = kind == "specials"
        generator = torch.Generator().manual_seed(1_000_003 * rows + 101 * int(specials) + variant)
        self.rows = rows
        self.x = _random_bf16((2, rows, HIDDEN), generator)
        self.shared = _random_bf16((2, rows, HIDDEN), generator)
        self.routes = _random_bf16((2, rows * TOP_K, HIDDEN), generator)
        self.expected_x = self.expected_shared = None
        if specials:
            # Rows 0, 3, ...: every special; rows 1, 4, ...: zeros and subnormals only
            # (their fused outputs stay finite); rows 2, 5, ...: none.
            row_kind = torch.arange(rows) % 3
            _scatter(self.x, row_kind, generator)
            _scatter(self.shared, row_kind, generator)
            _scatter(self.routes, row_kind.repeat_interleave(TOP_K), generator)
            # Row 0 starts with every pair of specials across the two ranks.
            table = _bits(ZERO_LIKE + EXTREME)
            count = table.numel()
            pairs = self.x.view(torch.int16)
            pairs[0, 0, : count * count] = table.repeat_interleave(count)
            pairs[1, 0, : count * count] = table.repeat(count)
        else:
            for name in ("x", "shared"):
                values = getattr(self, name)
                values[:, :, :EXACT] = torch.randint(-64, 65, (2, rows, EXACT), generator=generator).to(torch.bfloat16)
                exact = values[0, :, :EXACT].float() + values[1, :, :EXACT].float()
                setattr(self, f"expected_{name}", exact.to(torch.bfloat16))
        self.route_weights = torch.rand((rows, TOP_K), generator=generator) * 0.5
        self.residual = torch.randn((rows, 4, HIDDEN), generator=generator).to(torch.bfloat16)
        self.post_mix = torch.randn((rows, 4), generator=generator)
        self.comb_mix = torch.rand((rows, 4, 4), generator=generator)
        self.pre_mix = torch.rand((rows, 4), generator=generator)
        self.norm_weight = (1 + 0.1 * torch.randn(HIDDEN, generator=generator)).to(torch.bfloat16)


class _Inputs:
    """One rank's tensors of a `_Case` on its device, each in its own storage."""

    PER_RANK = ("x", "shared", "routes")
    COMMON = ("route_weights", "residual", "post_mix", "comb_mix", "pre_mix", "norm_weight")

    def __init__(self, case: _Case, rank: int, device):
        for name in self.PER_RANK:
            setattr(self, name, getattr(case, name)[rank].clone().to(device))
        for name in self.COMMON:
            setattr(self, name, getattr(case, name).clone().to(device))

    def load(self, other: "_Inputs") -> None:
        """Copy another set's partial rows into these (static graph inputs)."""
        for name in self.PER_RANK:
            getattr(self, name).copy_(getattr(other, name))


# ---------------------------------------------------------------------------
# The calls and their comparison
# ---------------------------------------------------------------------------


def _collapse(ar, t: _Inputs, write_aux: bool):
    return ar.post_collapse(
        x=t.x,
        residual=t.residual,
        post_mix=t.post_mix,
        comb_mix=t.comb_mix,
        pre_mix=t.pre_mix,
        norm_weight=t.norm_weight,
        norm_eps=EPS,
        write_aux=write_aux,
    )


def _finalize(ar, t: _Inputs, write_aux: bool):
    return ar.finalize_post_collapse(
        routes=t.routes,
        route_weights=t.route_weights,
        shared=t.shared,
        residual=t.residual,
        post_mix=t.post_mix,
        comb_mix=t.comb_mix,
        pre_mix=t.pre_mix,
        norm_weight=t.norm_weight,
        norm_eps=EPS,
        write_aux=write_aux,
    )


def _all_kernels(ar, t: _Inputs) -> list:
    """Every kernel of `ar` once: a list of (name, output)."""
    outputs = [("all_reduce", ar(t.x))]
    for label, call in (("post_collapse", _collapse), ("finalize_post_collapse", _finalize)):
        for write_aux in (False, True):
            streams, layer_input, aux = call(ar, t, write_aux)
            prefix = f"{label}[aux={int(write_aux)}]"
            outputs += [(f"{prefix}.streams", streams), (f"{prefix}.layer_input", layer_input), (f"{prefix}.aux", aux)]
    return outputs


def _graph_body(ar, t: _Inputs) -> list:
    """The reductions a parity graph holds: every entry point, four reductions."""
    outputs = [ar(t.x)]
    outputs += _collapse(ar, t, True)
    outputs += _finalize(ar, t, False)
    outputs.append(ar(t.shared))
    return outputs


def _timed_call(ar, t: _Inputs, kind: str):
    if kind == "all_reduce":
        return ar(t.x)
    return (_collapse if kind == "post_collapse" else _finalize)(ar, t, False)


def _as_int16(tensor):
    import torch

    return tensor.contiguous().view(torch.int16)


def _differing(a, b) -> int:
    """Values of two tensors that differ as int16 (-1 for different shapes)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    return int((_as_int16(a) != _as_int16(b)).sum().item())


def _digest(tensors) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(_as_int16(tensor).cpu().numpy().tobytes())
    return digest.hexdigest()


def _sum_problems(label: str, output, expected) -> list[str]:
    """Checks of a plain all-reduce output: no negative zero, and where the inputs
    were small integers (`expected`), the exact sum."""
    problems = []
    negative_zeros = int((_as_int16(output) == -32768).sum().item())
    if negative_zeros:
        problems.append(f"{label}: {negative_zeros} negative zeros in the all-reduce output")
    if expected is not None:
        wrong = _differing(output[:, :EXACT].cpu(), expected)
        if wrong:
            problems.append(f"{label}: {wrong} of {expected.numel()} exact integer sums are wrong")
    return problems


def _nan_patterns(output) -> str:
    """The NaN bit patterns among the all-pairs block of a specials output."""
    count = len(ZERO_LIKE + EXTREME) ** 2
    bits = _as_int16(output[0, :count]).cpu().int() & 0xFFFF
    nans = ((bits & 0x7F80) == 0x7F80) & ((bits & 0x007F) != 0)
    return ",".join(f"{p:#06x}" for p in sorted(set(bits[nans].tolist()))) or "none"


# ---------------------------------------------------------------------------
# Backends: the two GPUs, or the CPU rehearsal
# ---------------------------------------------------------------------------


class _Gpu:
    """A vLLM TP=2 worker's setup for `AmpereAllReduce`: NCCL default group over a
    TCP store, the TP device group from `new_group`, device `cuda:<rank>`."""

    def __init__(self, rank: int, port: int):
        import torch
        import torch.distributed as dist

        if torch.cuda.device_count() < 2:
            raise RuntimeError(f"two GPUs are needed, {torch.cuda.device_count()} visible")
        self.rank = rank
        self.device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(self.device)
        dist.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=rank)
        self.group = dist.new_group([0, 1], backend="nccl")
        properties = torch.cuda.get_device_properties(rank)
        self.description = (
            f"{properties.name}, sm_{properties.major}{properties.minor}, "
            f"{properties.multi_processor_count} SMs, peer access "
            f"{'yes' if torch.cuda.can_device_access_peer(rank, 1 - rank) else 'NO'}"
        )

    def build(self, one_shot: bool):
        """`AmpereAllReduce` as `init_ampere_all_reduce` builds it (collective)."""
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import AmpereAllReduce

        if one_shot:
            os.environ[ENV] = "1"
        else:
            os.environ.pop(ENV, None)
        built = AmpereAllReduce(self.group, HIDDEN, self.device, top_k=TOP_K)
        if not hasattr(built, "one_shot"):
            raise RuntimeError(
                "AmpereAllReduce has no one_shot attribute: this image does not carry patch_ampere_one_shot_tp2"
            )
        if built.one_shot is not one_shot or built.capacity != CAPACITY:
            raise RuntimeError(f"expected one_shot={one_shot}, capacity {CAPACITY}; got {built.one_shot}, {built.capacity}")
        return built

    def mismatched_build(self) -> str:
        """Construct with the switch set on rank 0 only; the error both ranks get."""
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import AmpereAllReduce

        if self.rank == 0:
            os.environ[ENV] = "1"
        else:
            os.environ.pop(ENV, None)
        try:
            AmpereAllReduce(self.group, HIDDEN, self.device, top_k=TOP_K)
        except RuntimeError as error:
            if ENV not in str(error):
                raise
            return str(error)
        finally:
            os.environ.pop(ENV, None)
        return ""

    def sync(self) -> None:
        import torch

        torch.cuda.synchronize(self.device)

    def capture(self, body):
        """A CUDA graph of `body()` and the outputs it writes on every replay."""
        import torch

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = body()
        return graph, outputs

    def unfused_collapse(self, reduced, t: _Inputs):
        """`PostCollapse` on its own, which the fused kernel must reproduce."""
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import mhc_post_collapse

        return mhc_post_collapse(reduced, t.residual, t.post_mix, t.comb_mix, t.pre_mix, t.norm_weight, EPS, False)


def _flat(outputs) -> list:
    """The tensors of a list of tensors and tuples of tensors."""
    flat = []
    for output in outputs:
        flat += list(output) if isinstance(output, tuple) else [output]
    return flat


class _ModelGraph:
    def __init__(self, body, outputs):
        self.body, self.outputs = body, outputs

    def replay(self) -> None:
        for kept, fresh in zip(_flat(self.outputs), _flat(self.body())):
            kept.copy_(fresh)


class _ModelAllReduce:
    """A torch model of the three entry points for the rehearsal: the sanitized
    FP32 sum of the two ranks' partial rows rounded to BF16, then a stand-in for
    the collapse. Where vLLM imports, every call first goes through the installed
    `AmpereAllReduce` entry point with no-op kernels, so its argument checks run."""

    def __init__(self, backend, one_shot: bool):
        self.backend, self.one_shot, self.capacity = backend, one_shot, CAPACITY
        self.ctas = 124

    def _reduce(self, partial):
        import torch

        backend = self.backend
        backend.reductions += 1
        if backend.rank == 1 and backend.reductions == 60:
            if backend.fault == "hang":
                time.sleep(3600)
            if backend.fault == "crash":
                raise RuntimeError("rehearsed crash")
        own = torch.where(partial == 0, torch.zeros_like(partial), partial)
        payload = _as_int16(own).numpy().tobytes()
        if backend.rank == 0:
            backend.channel.send_bytes(payload)
            received = backend.channel.recv_bytes()
        else:
            received = backend.channel.recv_bytes()
            backend.channel.send_bytes(payload)
        peer = torch.frombuffer(bytearray(received), dtype=torch.int16).view(torch.bfloat16).view(own.shape)
        total = (own.float() + peer.float()).to(torch.bfloat16)
        total = torch.where(total == 0, torch.zeros_like(total), total)
        bits = _as_int16(total)
        bits[total != total] = 0x7FFF  # the GPU's canonical NaN
        if backend.fault == "mismatch" and self.one_shot and backend.rank == 1 and partial.shape[0] == 5:
            bits[0, 0] ^= 1
        return total

    def _collapsed(self, reduced, residual, post_mix, norm_weight, write_aux):
        import torch

        streams = (residual.float() + post_mix.reshape(-1, 4, 1) * reduced.float()[:, None, :]).to(torch.bfloat16)
        mean = streams.float().mean(dim=1)
        aux = mean.to(torch.bfloat16) if write_aux else streams.new_empty((0, streams.shape[-1]))
        return streams, (mean * norm_weight.float()).to(torch.bfloat16), aux

    def __call__(self, x):
        if self.backend.real is not None:
            self.backend.real(x)
        return self._reduce(x)

    def post_collapse(self, x, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps, write_aux=False):
        if self.backend.real is not None:
            self.backend.real.post_collapse(x, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps, write_aux)
        return self._collapsed(self._reduce(x), residual, post_mix, norm_weight, write_aux)

    def finalize_post_collapse(
        self, routes, route_weights, shared, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps, write_aux=False
    ):  # fmt: skip
        import torch

        if self.backend.real is not None:
            self.backend.real.finalize_post_collapse(
                routes, route_weights, shared, residual, post_mix, comb_mix, pre_mix, norm_weight, norm_eps, write_aux
            )
        rows, top_k = route_weights.shape
        weighted = routes[: rows * top_k].float().view(rows, top_k, -1) * route_weights[:, :, None]
        partial = (weighted.sum(dim=1) + shared.float()).to(torch.bfloat16)
        return self._collapsed(self._reduce(partial), residual, post_mix, norm_weight, write_aux)


class _Rehearsal:
    """The CPU stand-in for `_Gpu`: the same interface over `_ModelAllReduce`."""

    def __init__(self, rank: int, port: int, fault: str):
        import torch

        self.rank, self.fault, self.reductions = rank, fault, 0
        self.device = torch.device("cpu")
        address = ("127.0.0.1", port)
        if rank == 0:
            with multiprocessing.connection.Listener(address) as listener:
                self.channel = listener.accept()
        else:
            for attempt in range(200):
                try:
                    self.channel = multiprocessing.connection.Client(address)
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("rank 0 never listened")
        self.real = self._installed_entry_points()
        self.description = f"CPU rehearsal, installed entry points {'checked' if self.real is not None else 'not importable'}"

    def _installed_entry_points(self):
        """The installed `AmpereAllReduce` with no-op kernels, or None."""
        try:
            import torch
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import all_reduce as module
        except Exception:  # noqa: BLE001
            return None
        module.current_cu_stream = lambda: None
        real = object.__new__(module.AmpereAllReduce)
        real.world, real.rank, real.hidden, real.capacity, real.top_k, real.ctas = 2, self.rank, HIDDEN, CAPACITY, TOP_K, 124
        real.peers = torch.zeros(2, dtype=torch.int64)
        real.generations = torch.zeros(CAPACITY, dtype=torch.int32)
        real.kernel = lambda *args: None
        real.collapse_kernels = [real.kernel] * 2
        real.finalize_kernels = [real.kernel] * 2
        return real

    def build(self, one_shot: bool):
        return _ModelAllReduce(self, one_shot)

    def mismatched_build(self) -> str:
        return f"{ENV} differs across the TP ranks (rehearsed)"

    def sync(self) -> None:
        pass

    def capture(self, body):
        outputs = body()
        return _ModelGraph(body, outputs), outputs

    def unfused_collapse(self, reduced, t: _Inputs):
        return None


# ---------------------------------------------------------------------------
# A rank's process
# ---------------------------------------------------------------------------


class _Reporter:
    """Messages of one rank to the parent: (kind, phase, text, data)."""

    def __init__(self, connection):
        self.connection, self.phase = connection, "start"

    def begin(self, phase: str) -> None:
        self.phase = phase
        self.connection.send(("begin", phase, "", {}))

    def progress(self, text: str) -> None:
        self.connection.send(("progress", self.phase, text, {}))

    def end(self, problems: list[str], text: str, data: dict | None = None) -> None:
        kind = "fail" if problems else "ok"
        self.connection.send((kind, self.phase, "; ".join(problems) or text, data or {}))


def _eager_phase(name, rows, kind, variant, rank, backend, two_shot, one_shot, report, cross_check=False) -> None:
    report.begin(name)
    case = _Case(rows, kind, variant)
    t = _Inputs(case, rank, backend.device)
    reference = _all_kernels(two_shot, t)
    outputs = _all_kernels(one_shot, t)
    backend.sync()
    problems = []
    for (label, expected), (_, output) in zip(reference, outputs):
        wrong = _differing(expected, output)
        if wrong:
            problems.append(f"{label}: {wrong if wrong > 0 else 'all'} of {expected.numel()} values differ from the two-shot")
    problems += _sum_problems("two-shot", reference[0][1], case.expected_x)
    problems += _sum_problems("one-shot", outputs[0][1], case.expected_x)
    text = f"{len(outputs)} outputs bit-identical to the two-shot"
    if kind == "finite":
        text += f", {case.expected_x.numel()} integer sums exact"
    else:
        text += f", NaN outputs of the special pairs: {_nan_patterns(outputs[0][1])}"
    if cross_check:
        try:
            unfused = backend.unfused_collapse(reference[0][1], t)
            if unfused is not None:
                backend.sync()
                wrong = sum(abs(_differing(a, b[1])) for a, b in zip(unfused, reference[1:4]))
                text += f"; fused collapse == all-reduce then PostCollapse: {'yes' if not wrong else f'NO ({wrong} values)'}"
        except Exception as error:  # noqa: BLE001
            text += f"; unfused cross-check skipped ({error!r})"
    data = {"digest": {"two-shot": _digest(o for _, o in reference), "one-shot": _digest(o for _, o in outputs)}}
    report.end(problems, text, data)


class _GraphSet:
    """The parity graphs of one row count: static inputs, a pool of input sets, a
    graph per protocol and the two-shot graph's outputs for every pooled set."""

    def __init__(self, rows, rank, backend, two_shot, one_shot):
        self.rows = rows
        self.cases = [_Case(rows, INPUT_KINDS[j % 2], 10 + j) for j in range(POOL)]
        self.pool = [_Inputs(case, rank, backend.device) for case in self.cases]
        self.static = _Inputs(self.cases[0], rank, backend.device)
        self.reference_graph, self.reference_outputs = backend.capture(lambda: _graph_body(two_shot, self.static))
        self.graph, self.outputs = backend.capture(lambda: _graph_body(one_shot, self.static))
        self.references = []
        self.problems = []
        for j in range(POOL):
            self.static.load(self.pool[j])
            self.reference_graph.replay()
            backend.sync()
            self.references.append([output.clone() for output in self.reference_outputs])
            label = f"two-shot graph, {rows} rows, set {j}"
            self.problems += _sum_problems(label, self.reference_outputs[0], self.cases[j].expected_x)
            self.problems += _sum_problems(label, self.reference_outputs[-1], self.cases[j].expected_shared)


def _graph_phases(rank, backend, two_shot, one_shot, report, replays: int) -> None:
    import torch

    report.begin("graphs capture")
    sets = [_GraphSet(rows, rank, backend, two_shot, one_shot) for rows in GRAPH_ROWS]
    problems = [problem for graph_set in sets for problem in graph_set.problems]
    report.end(
        problems,
        f"graphs of {GRAPH_REDUCTIONS} reductions at {', '.join(str(r) for r in GRAPH_ROWS)} rows for both protocols; "
        f"two-shot references for {POOL} input sets each, integer sums exact",
    )

    report.begin("graphs replay")
    schedule = random.Random(20261220).choices(range(len(sets)), weights=GRAPH_WEIGHTS, k=replays)
    wrong = torch.zeros((), dtype=torch.int64, device=backend.device)
    problems, seen, checked = [], 0, 0
    for index, choice in enumerate(schedule):
        graph_set = sets[choice]
        j = index % POOL
        graph_set.static.load(graph_set.pool[j])
        graph_set.graph.replay()
        for output, expected in zip(graph_set.outputs, graph_set.references[j]):
            wrong += (output.view(torch.int16) != expected.view(torch.int16)).any()
        if (index + 1) % PROGRESS_EVERY == 0 or index + 1 == replays:
            backend.sync()
            total = int(wrong.item())
            if total != seen:
                problems.append(f"replays {checked + 1}-{index + 1}: {total - seen} outputs differ from the two-shot")
            seen, checked = total, index + 1
            report.progress(f"{index + 1}/{replays} replays, {total} outputs differing so far")
    # A full count on every graph and input set, after all the wraps.
    for graph_set in sets:
        for j in range(POOL):
            graph_set.static.load(graph_set.pool[j])
            graph_set.graph.replay()
            backend.sync()
            different = sum(abs(_differing(e, o)) for e, o in zip(graph_set.references[j], graph_set.outputs))
            if different:
                problems.append(f"final check, {graph_set.rows} rows, set {j}: {different} values differ from the two-shot")
            label = f"one-shot graph, {graph_set.rows} rows, set {j}"
            problems += _sum_problems(label, graph_set.outputs[0], graph_set.cases[j].expected_x)
            problems += _sum_problems(label, graph_set.outputs[-1], graph_set.cases[j].expected_shared)
    counts = ", ".join(f"{schedule.count(i)} at {s.rows} rows" for i, s in enumerate(sets))
    final = [o for s in sets for o in s.outputs]
    report.end(
        problems,
        f"{replays} one-shot replays ({counts}), every output of every replay equal to the two-shot's; "
        f"final full check of {len(sets) * POOL} replays equal",
        {"digest": {"one-shot": _digest(final)}},
    )


def _timing_phase(rows, rank, backend, two_shot, one_shot, report, calls, warmup, replays) -> None:
    report.begin(f"timing rows={rows}")
    t = _Inputs(_Case(rows, "finite", 50), rank, backend.device)
    medians = {}
    for kind in TIMING_KINDS:
        for protocol, ar in zip(PROTOCOLS, (two_shot, one_shot)):
            graph, outputs = backend.capture(lambda: [_timed_call(ar, t, kind) for _ in range(calls)])
            for _ in range(warmup):
                graph.replay()
            backend.sync()
            samples = []
            for _ in range(replays):
                start = time.perf_counter()
                graph.replay()
                backend.sync()
                samples.append(time.perf_counter() - start)
            medians[f"{kind}/{protocol}"] = statistics.median(samples) / calls * 1e6
            del graph, outputs
    report.end([], ", ".join(f"{key} {value:.1f} us" for key, value in medians.items()), {"us": medians})


def _rank_body(rank: int, port: int, options: dict, report: _Reporter) -> None:
    import torch

    torch.set_num_threads(4)
    report.begin("setup")
    if options["rehearse"]:
        backend = _Rehearsal(rank, port, options["rehearse"])
    else:
        backend = _Gpu(rank, port)
    two_shot = backend.build(False)
    one_shot = backend.build(True)
    report.end([], f"{backend.description}; two-shot and one-shot AmpereAllReduce built, {one_shot.ctas} CTAs a call")

    for rows in PARITY_ROWS:
        for variant, kind in enumerate(INPUT_KINDS):
            name = f"eager rows={rows} {kind}"
            _eager_phase(name, rows, kind, variant, rank, backend, two_shot, one_shot, report, cross_check=rows == 6)
    _graph_phases(rank, backend, two_shot, one_shot, report, options["replays"])
    # Eager calls again: they continue from the generations the graphs left.
    _eager_phase("eager after graphs rows=5 finite", 5, "finite", 7, rank, backend, two_shot, one_shot, report)
    _eager_phase("eager after graphs rows=24 specials", 24, "specials", 8, rank, backend, two_shot, one_shot, report)
    for rows in TIMING_ROWS:
        _timing_phase(rows, rank, backend, two_shot, one_shot, report, *options["timing"])
    # Last, so that a guard that misbehaves cannot cost the results above.
    report.begin("rank mismatch guard")
    error = backend.mismatched_build()
    report.end([] if error else ["ranks with different settings built an AmpereAllReduce"], f"raised: {error}")


def _rank_main(rank: int, port: int, options: dict, connection) -> None:
    try:
        # Die with the parent, whatever happens to it.
        import ctypes

        ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001
        pass
    report = _Reporter(connection)
    try:
        _rank_body(rank, port, options, report)
        connection.send(("done", report.phase, "", {}))
    except BaseException:  # noqa: BLE001
        try:
            connection.send(("error", report.phase, traceback.format_exc(), {}))
        except Exception:  # noqa: BLE001
            pass
    finally:
        connection.close()
        sys.stdout.flush()
        sys.stderr.flush()
        # No interpreter teardown: nothing here may wait for the peer again.
        os._exit(0)


# ---------------------------------------------------------------------------
# The parent: starts the two ranks, watches them, reports
# ---------------------------------------------------------------------------


class _Rank:
    def __init__(self, index, process, connection, deadline):
        self.index, self.process, self.connection = index, process, connection
        self.phase, self.deadline, self.finished = "start", deadline, False
        self.ok: list[str] = []


def _say(text: str) -> None:
    print(f"[s4] {text}", flush=True)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _busy_gpus() -> list[str]:
    """GPUs with memory in use, read through nvidia-smi (no CUDA context)."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        rows = [line.split(",") for line in done.stdout.strip().splitlines()]
        return [f"GPU {i.strip()} has {u.strip()} MiB in use" for i, u in rows if int(u) > BUSY_MIB]
    except Exception as error:  # noqa: BLE001
        _say(f"note: could not read GPU memory through nvidia-smi ({error!r}); continuing")
        return []


def _stop(ranks: list[_Rank]) -> None:
    """End the children: a finished one exits by itself, any other is killed by pid."""
    for rank in ranks:
        if rank.finished:
            rank.process.join(20)
        if rank.process.is_alive():
            _say(f"killing rank {rank.index} (pid {rank.process.pid})")
            os.kill(rank.process.pid, signal.SIGKILL)
    for rank in ranks:
        rank.process.join(20)
        if rank.process.is_alive():
            _say(f"rank {rank.index} (pid {rank.process.pid}) is still alive after SIGKILL")


def _watch(ranks: list[_Rank], scale: float, budget_end: float, failures: list[str], shared: dict) -> None:
    """Receive the ranks' messages until both are done, one fails hard or a wait
    times out."""
    by_connection = {rank.connection: rank for rank in ranks}
    while True:
        pending = [rank for rank in ranks if not rank.finished]
        if not pending:
            return
        now = time.monotonic()
        late = min(pending, key=lambda rank: rank.deadline)
        if now >= budget_end:
            failures.append(f"FAIL: timeout in {late.phase} (the run's budget of {BUDGET:.0f} s is used up)")
            return
        if now >= late.deadline:
            failures.append(f"FAIL: timeout in {late.phase} (rank {late.index} silent past its limit)")
            return
        wait = max(0.0, min(late.deadline, budget_end) - now)
        for connection in multiprocessing.connection.wait([rank.connection for rank in pending], timeout=min(wait, 1.0)):
            rank = by_connection[connection]
            try:
                kind, phase, text, data = connection.recv()
            except (EOFError, OSError):
                rank.process.join(5)
                failures.append(f"FAIL: rank {rank.index} exited in {rank.phase} without finishing (exit code {rank.process.exitcode})")
                return
            rank.phase = phase
            rank.deadline = time.monotonic() + (SETUP_TIMEOUT if phase == "setup" else PHASE_TIMEOUT) * scale
            if kind == "done":
                rank.finished = True
            elif kind == "error":
                failures.append(f"FAIL: rank {rank.index} raised in {phase}")
                print(text, flush=True)
                return
            elif kind == "progress":
                _say(f"rank {rank.index} | ..   | {phase} | {text}")
            elif kind in ("ok", "fail"):
                _say(f"rank {rank.index} | {'ok  ' if kind == 'ok' else 'FAIL'} | {phase} | {text}")
                if kind == "fail":
                    failures.append(f"FAIL: rank {rank.index}, {phase}: {text}")
                else:
                    rank.ok.append(phase)
                shared.setdefault(phase, {})[rank.index] = data
                _compare_ranks(phase, shared[phase], failures)


def _compare_ranks(phase: str, by_rank: dict, failures: list[str]) -> None:
    """Once both ranks reported a phase: their outputs must agree bit for bit."""
    if len(by_rank) < 2 or "digest" not in by_rank[0] or "digest" not in by_rank[1]:
        return
    same = {p: by_rank[0]["digest"][p] == by_rank[1]["digest"][p] for p in by_rank[0]["digest"]}
    if all(same.values()):
        _say(f"both   | ok   | {phase} | the two ranks' outputs agree bit for bit ({', '.join(same)})")
    elif same.get("two-shot", True):
        _say(f"both   | FAIL | {phase} | the ranks' one-shot outputs differ from each other")
        failures.append(f"FAIL: {phase}: the two ranks' one-shot outputs differ")
    else:
        # Not the one-shot's doing: the reference itself disagrees across the ranks.
        _say(f"both   | WARN | {phase} | the ranks' two-shot outputs differ from each other (as do the one-shot's)")


def _timing_table(shared: dict, calls: int, replays: int) -> None:
    header = f"timing: median microseconds per call ({replays} replays of a CUDA graph of {calls} calls), rank 0 / rank 1"
    for rows in TIMING_ROWS:
        by_rank = shared.get(f"timing rows={rows}", {})
        if len(by_rank) < 2 or "us" not in by_rank[0] or "us" not in by_rank[1]:
            continue
        if header:
            _say(header)
            header = ""
        for kind in TIMING_KINDS:
            cells, means = [], []
            for protocol in PROTOCOLS:
                values = [by_rank[r]["us"][f"{kind}/{protocol}"] for r in (0, 1)]
                means.append(sum(values) / 2)
                cells.append(f"{protocol} {values[0]:6.2f} / {values[1]:6.2f}")
            change = (means[1] / means[0] - 1) * 100 if means[0] else 0.0
            _say(f"timing | rows={rows:<3} | {kind:<22} | {cells[0]} | {cells[1]} | {change:+.1f}%")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replays", type=int, help="one-shot graph replays (default 5000; 60 in a rehearsal)")
    parser.add_argument("--allow-busy", action="store_true", help="run although a GPU has memory in use")
    parser.add_argument("--timeout-scale", type=float, default=1.0, help="multiplies the per-phase timeouts")
    parser.add_argument(
        "--rehearse",
        nargs="?",
        const="ok",
        choices=("ok", "hang", "crash", "mismatch"),
        help="run the harness on CPU with a model of the kernels, optionally with a fault",
    )
    args = parser.parse_args()
    started = time.monotonic()
    failures: list[str] = []
    shared: dict = {}
    ranks: list[_Rank] = []

    busy = [] if args.rehearse or args.allow_busy else _busy_gpus()
    if busy:
        _say(f"FAIL: {'; '.join(busy)}. Stop production first (the test needs both GPUs idle), or pass --allow-busy.")
        print("FAIL", flush=True)
        return 1

    # What the production launcher sets and a TP worker inherits.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("VLLM_DSV41_ALLOW_PCIE_P2P", "1")
    os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")
    os.environ.pop(ENV, None)
    options = {
        "rehearse": args.rehearse,
        "replays": args.replays or (60 if args.rehearse else 5000),
        # The model exchanges every row over a socket: a rehearsal times a token amount.
        "timing": (4, 1, 3) if args.rehearse else (TIMING_CALLS, TIMING_WARMUP, TIMING_REPLAYS),
    }
    context = multiprocessing.get_context("spawn")
    port = _free_port()
    try:
        for index in range(2):
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=_rank_main, args=(index, port, options, sender), name=f"s4-rank{index}")
            process.start()
            sender.close()
            ranks.append(_Rank(index, process, receiver, time.monotonic() + SETUP_TIMEOUT * args.timeout_scale))
        _say(f"started rank 0 (pid {ranks[0].process.pid}) and rank 1 (pid {ranks[1].process.pid}), {'rehearsal on CPU' if args.rehearse else 'one GPU each'}")
        _watch(ranks, args.timeout_scale, started + BUDGET * args.timeout_scale, failures, shared)
    except KeyboardInterrupt:
        failures.append("FAIL: interrupted")
    finally:
        _stop(ranks)

    _timing_table(shared, options["timing"][0], options["timing"][2])
    if not failures:
        if not all(rank.finished for rank in ranks):
            failures.append("FAIL: a rank did not finish")
        elif not ranks[0].ok or ranks[0].ok != ranks[1].ok:
            failures.append("FAIL: the ranks did not report the same phases")
    for failure in failures:
        print(failure, flush=True)
    passed = [len(rank.ok) for rank in ranks] + [0, 0]
    _say(f"{passed[0]} phases passed on rank 0, {passed[1]} on rank 1, {len(failures)} failures, {time.monotonic() - started:.0f} s")
    print("FAIL" if failures else "PASS", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
