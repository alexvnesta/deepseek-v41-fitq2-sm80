# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU tests for patch_ampere_one_shot_tp2.py. No GPU is used or needed.

Run in a throwaway container of the serving image (-sw3 or -sw4), with overlay_patch.py,
patch_ampere_one_shot_tp2.py and this file in one directory:

  python3 -m pytest -q -p no:cacheprovider test_ampere_one_shot_tp2.py

Three groups, each on a temporary copy of the pristine all_reduce.py (the installed file
in -sw3, its backup in -sw4, or S4_PRISTINE=/path):

* the patch itself: pinned sha256, anchors that match once, marker, apply / check / revert
  restoring the pristine bytes, and an AST comparison showing that nothing but the listed
  definitions changed and that the two-shot body is the pristine one under a new name;
* `AmpereAllReduce.__init__` of the pristine and the patched module run side by side on
  CPU with the collectives, the symmetric memory and the kernel compilers stubbed: with
  the switch unset the kernel cache keys are the pristine ones, with it set every key
  carries the flag, a rank mismatch raises, and each rank logs its protocol;
* the kernels (CuTe DSL compiles for sm_80 without a GPU): with the switch off the PTX of
  all five kernels is byte-identical to the pristine file's, and with it on each kernel
  has one polling loop and one mailbox store per row instead of two.

The last two groups are skipped where vLLM or the CuTe DSL cannot be imported.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import overlay_patch  # noqa: E402
import patch_ampere_one_shot_tp2 as patch  # noqa: E402

PATCH = patch.PATCHES[0]
ENV = patch.ENV
PACKAGE = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere"
# DeepSeek-V4.1-Flash at TP=2: hidden size, ranks, rows a call, routes a token.
HIDDEN, WORLD, CAPACITY, TOP_K = 5120, 2, 128, 6

# The definitions the patch edits or adds; every other one must be untouched.
EDITED = {
    "TwoShotAllReduce.__init__",
    "TwoShotAllReduce.reduce_row",
    "TwoShotAllReducePostCollapse.__init__",
    "TwoShotAllReduceFinalizePostCollapse.__init__",
    "_kernel",
    "_collapse_kernel",
    "_finalize_kernel",
    "AmpereAllReduce.__init__",
}
ADDED = {"TwoShotAllReduce.one_shot_row", "TwoShotAllReduce.two_shot_row"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pristine_candidates() -> list[Path]:
    candidates = []
    if os.environ.get("S4_PRISTINE"):
        candidates.append(Path(os.environ["S4_PRISTINE"]))
    spec = importlib.util.find_spec("vllm")  # locates the package without importing it
    if spec is not None and spec.submodule_search_locations:
        installed = Path(next(iter(spec.submodule_search_locations))) / PATCH.target
        candidates += [installed, installed.with_name(installed.name + PATCH.backup_suffix)]
    candidates.append(HERE.parent / "work" / "sw4" / "vllm" / PATCH.target)
    return candidates


@pytest.fixture(scope="session")
def pristine() -> bytes:
    for candidate in _pristine_candidates():
        if candidate.is_file() and _sha256(candidate.read_bytes()) == PATCH.pristine_sha256:
            return candidate.read_bytes()
    pytest.fail(
        "no all_reduce.py with the pinned sha256 found (looked at "
        + ", ".join(str(c) for c in _pristine_candidates())
        + "); set S4_PRISTINE"
    )


@pytest.fixture(scope="session")
def patched(pristine) -> str:
    return overlay_patch.patched_source(PATCH, pristine.decode("utf-8"))


def _tree(tmp_path: Path, content: bytes) -> tuple[Path, Path]:
    """A vllm root holding only the target file."""
    root = tmp_path / "vllm"
    target = root / PATCH.target
    target.parent.mkdir(parents=True)
    target.write_bytes(content)
    return root, target


# ---------------------------------------------------------------------------
# The patch
# ---------------------------------------------------------------------------


def test_anchors_match_once_in_order(pristine):
    source = pristine.decode("utf-8")
    assert PATCH.marker not in source
    for label, old, new in PATCH.edits:
        assert source.count(old) == 1, label
        source = source.replace(old, new)
    for label, _old, new in PATCH.edits:
        assert source.count(new) == 1, label
    assert source.count(PATCH.marker) == 1
    assert source.count(f'ONE_SHOT_ENV = "{ENV}"') == 1
    ast.parse(source)
    overlay_patch.verify_patched(PATCH, source)


def test_apply_check_revert_restores_pristine_bytes(tmp_path, pristine):
    root, target = _tree(tmp_path, pristine)
    backup = target.with_name(target.name + PATCH.backup_suffix)
    assert overlay_patch.apply(patch.OVERLAY, root) == [f"{PATCH.target}: patched"]
    assert PATCH.marker in target.read_text(encoding="utf-8")
    assert backup.read_bytes() == pristine
    once = target.read_bytes()
    assert overlay_patch.apply(patch.OVERLAY, root) == [f"{PATCH.target}: already patched"]
    assert target.read_bytes() == once
    assert overlay_patch.check(patch.OVERLAY, root) == [f"{PATCH.target}: ok"]
    assert overlay_patch.revert(patch.OVERLAY, root) == [f"{PATCH.target}: restored"]
    assert target.read_bytes() == pristine
    assert not backup.exists()
    assert overlay_patch.revert(patch.OVERLAY, root) == [f"{PATCH.target}: not patched"]
    with pytest.raises(overlay_patch.PatchError):
        overlay_patch.check(patch.OVERLAY, root)


def test_command_line_round_trip(tmp_path, pristine):
    root, target = _tree(tmp_path, pristine)
    for mode in ("--apply", "--check", "--revert"):
        done = subprocess.run(
            [sys.executable, str(HERE / "patch_ampere_one_shot_tp2.py"), mode, "--vllm-root", str(root)],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
    assert target.read_bytes() == pristine


def test_refuses_any_other_build_of_the_file(tmp_path, pristine):
    root, target = _tree(tmp_path, pristine + b"\n")
    with pytest.raises(overlay_patch.PatchError, match="sha256"):
        overlay_patch.apply(patch.OVERLAY, root)
    assert target.read_bytes() == pristine + b"\n"


def _definitions(source: str) -> dict[str, ast.AST]:
    """Module-level functions and the methods of module-level classes, by name."""
    found: dict[str, ast.AST] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    found[f"{node.name}.{item.name}"] = item
    return found


def test_only_the_listed_definitions_change(pristine, patched):
    before, after = _definitions(pristine.decode("utf-8")), _definitions(patched)
    assert set(after) - set(before) == ADDED
    assert set(before) - set(after) == set()
    for name, node in before.items():
        same = ast.dump(node) == ast.dump(after[name])
        assert same != (name in EDITED), name
    # Kernel bodies, launches and slot arithmetic are among the untouched ones.
    for name in (
        "poll",
        "TwoShotAllReduce.kernel",
        "TwoShotAllReduce.__call__",
        "TwoShotAllReduce.mailbox_bytes",
        "TwoShotAllReduce.scatter_slot",
        "TwoShotAllReduce.gather_slot",
        "TwoShotAllReducePostCollapse.kernel",
        "TwoShotAllReduceFinalizePostCollapse.kernel",
        "AmpereAllReduce.__call__",
        "AmpereAllReduce.post_collapse",
        "AmpereAllReduce.finalize_post_collapse",
        "AmpereAllReduce._collapse_args",
        "AmpereAllReduce.supports",
    ):
        assert name in before and name not in EDITED


def test_two_shot_body_is_the_pristine_reduce_row(pristine, patched):
    before = _definitions(pristine.decode("utf-8"))["TwoShotAllReduce.reduce_row"]
    after = _definitions(patched)["TwoShotAllReduce.two_shot_row"]
    after.name = "reduce_row"
    assert ast.dump(after) == ast.dump(before)


def test_reduce_row_is_a_compile_time_dispatch(patched):
    definitions = _definitions(patched)
    node = definitions["TwoShotAllReduce.reduce_row"]
    arguments = [a.arg for a in node.args.args]
    assert arguments == [a.arg for a in definitions["TwoShotAllReduce.two_shot_row"].args.args]
    assert arguments == [a.arg for a in definitions["TwoShotAllReduce.one_shot_row"].args.args]
    docstring, branch = node.body
    assert isinstance(docstring, ast.Expr) and isinstance(docstring.value, ast.Constant)
    assert isinstance(branch, ast.If)
    assert ast.unparse(branch.test) == "cutlass.const_expr(self.one_shot)"
    passed = ", ".join(arguments[1:])
    assert [ast.unparse(s) for s in branch.body] == [f"self.one_shot_row({passed})"]
    assert [ast.unparse(s) for s in branch.orelse] == [f"self.two_shot_row({passed})"]


def test_one_shot_row_uses_gather_slots_only(patched):
    body = ast.unparse(_definitions(patched)["TwoShotAllReduce.one_shot_row"])
    assert "scatter_slot" not in body and "shuffle" not in body
    assert body.count("self.gather_slot(generation, row, tid)") == 1
    assert body.count("store_fragment(") == 1 and body.count("poll(") == 1
    # Negative zeros are replaced before the store (and the sum) and after the rounding.
    assert body.count("sanitize_negative_zero_u32(") == 2
    assert "Int32(1) - rank" in body


# ---------------------------------------------------------------------------
# AmpereAllReduce.__init__, pristine and patched side by side
# ---------------------------------------------------------------------------


def _load(path: Path, name: str):
    """A copy of all_reduce.py as a module of the ampere package."""
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def modules(tmp_path_factory, pristine, patched):
    pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    try:
        importlib.import_module(PACKAGE)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"vLLM's ampere package does not import here: {exc!r}")
    folder = tmp_path_factory.mktemp("modules")
    (folder / "pristine.py").write_bytes(pristine)
    (folder / "patched.py").write_text(patched, encoding="utf-8")
    return (
        _load(folder / "pristine.py", "_s4_test_pristine"),
        _load(folder / "patched.py", "_s4_test_patched"),
    )


class _Dist:
    """torch.distributed as `AmpereAllReduce.__init__` uses it, with a peer
    whose all-reduce payload is `peer(local payload)`."""

    class ReduceOp:
        MIN = "min"

    def __init__(self, world: int, rank: int, peer):
        self.world, self.rank, self.peer = world, rank, peer
        self.payloads: list[list[int]] = []
        self.barriers = 0

    def get_world_size(self, group):
        return self.world

    def get_rank(self, group):
        return self.rank

    def all_reduce(self, tensor, op, group):
        import torch

        assert op == self.ReduceOp.MIN
        local = tensor.tolist()
        self.payloads.append(local)
        tensor.copy_(torch.minimum(tensor, torch.tensor(self.peer(local), dtype=tensor.dtype)))

    def barrier(self, group):
        self.barriers += 1


def _agreeing_peer(peer_ctas: int = 128):
    return lambda local: [peer_ctas, *local[1:]]


def _peer_with(setting: int, peer_ctas: int = 128):
    return lambda local: [peer_ctas, setting, -setting]


class _Log:
    def __init__(self):
        self.lines: list[str] = []

    def info(self, message, *args):
        self.lines.append(message % args)


def _construct(module, monkeypatch, setting, *, world=WORLD, rank=0, peer=None, top_k=TOP_K):
    """`module.AmpereAllReduce(...)` on CPU with everything cross-rank or GPU
    stubbed; returns the object, the kernel cache keys it asked for, the
    collectives it issued and its log lines."""
    import torch

    if setting is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, setting)
    keys: list[tuple] = []

    def recorder(name):
        def compile_(*args, **kwargs):
            keys.append((name, args, kwargs))
            return (name, args)

        return compile_

    dist = _Dist(world, rank, peer or _agreeing_peer())
    log = _Log()
    for name in ("_kernel", "_collapse_kernel", "_finalize_kernel"):
        monkeypatch.setattr(module, name, recorder(name))
    monkeypatch.setattr(module, "dist", dist)
    monkeypatch.setattr(
        module,
        "symm_mem",
        SimpleNamespace(
            empty=lambda size, dtype, device: torch.empty(size, dtype=dtype),
            rendezvous=lambda tensor, group: SimpleNamespace(buffer_ptrs=[4096 * (r + 1) for r in range(world)]),
        ),
    )
    monkeypatch.setattr(module, "current_platform", SimpleNamespace(num_compute_units=lambda index: 124))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *args, **kwargs: None)
    if hasattr(module, "logger"):
        monkeypatch.setattr(module, "logger", log)
    built = module.AmpereAllReduce(object(), HIDDEN, torch.device("cpu"), top_k=top_k)
    return built, keys, dist, log.lines


TWO_SHOT_KEYS = [
    ("_kernel", (None, HIDDEN, WORLD, CAPACITY), {}),
    ("_collapse_kernel", (None, HIDDEN, WORLD, CAPACITY, False), {}),
    ("_collapse_kernel", (None, HIDDEN, WORLD, CAPACITY, True), {}),
    ("_finalize_kernel", (None, HIDDEN, WORLD, CAPACITY, False, TOP_K), {}),
    ("_finalize_kernel", (None, HIDDEN, WORLD, CAPACITY, True, TOP_K), {}),
]


@pytest.mark.parametrize("setting", [None, "", "0", " 0 "])
def test_switch_off_keeps_the_pristine_cache_keys_and_state(modules, monkeypatch, setting):
    import torch

    reference, ref_keys, ref_dist, _ = _construct(modules[0], monkeypatch, setting)
    built, keys, dist, lines = _construct(modules[1], monkeypatch, setting)
    assert ref_keys == TWO_SHOT_KEYS
    assert keys == TWO_SHOT_KEYS
    assert built.one_shot is False
    assert built.kernel == reference.kernel
    assert built.collapse_kernels == reference.collapse_kernels
    assert built.finalize_kernels == reference.finalize_kernels
    for name in ("world", "rank", "hidden", "capacity", "top_k", "ctas"):
        assert getattr(built, name) == getattr(reference, name), name
    assert built.ctas == 124
    assert built.mailbox.shape == reference.mailbox.shape
    assert built.mailbox.dtype == reference.mailbox.dtype
    assert built.mailbox.view(torch.int16).eq(-32768).all()
    assert built.peers.tolist() == reference.peers.tolist()
    assert built.generations.tolist() == reference.generations.tolist()
    # The same collectives: one all-reduce (three int32 now, the CTA count first), one barrier.
    assert ref_dist.payloads == [[124]] and dist.payloads == [[124, 0, 0]]
    assert ref_dist.barriers == dist.barriers == 1
    assert len(lines) == 1 and "rank 0 of 2 runs the two-shot Lamport protocol" in lines[0]
    assert f"{ENV}=0" in lines[0]


def test_switch_on_adds_the_flag_to_every_cache_key(modules, monkeypatch):
    built, keys, dist, lines = _construct(modules[1], monkeypatch, "1", rank=1)
    assert keys == [(name, (*args, True), kwargs) for name, args, kwargs in TWO_SHOT_KEYS]
    assert built.one_shot is True
    assert dist.payloads == [[124, 1, -1]]
    assert built.mailbox.numel() * 2 == 2 * 3 * CAPACITY * HIDDEN * 2  # no resize
    assert len(lines) == 1 and "rank 1 of 2 runs the one-shot Lamport protocol" in lines[0]
    assert f"{ENV}=1" in lines[0]


def test_ctas_are_still_the_minimum_over_the_ranks(modules, monkeypatch):
    for setting in (None, "1"):
        built, _, _, _ = _construct(modules[1], monkeypatch, setting, peer=_agreeing_peer(108))
        assert built.ctas == 108


def test_without_top_k_no_finalize_kernels(modules, monkeypatch):
    for setting, extra in ((None, ()), ("1", (True,))):
        built, keys, _, _ = _construct(modules[1], monkeypatch, setting, top_k=None)
        assert built.finalize_kernels == []
        assert keys == [(name, (*args, *extra), kwargs) for name, args, kwargs in TWO_SHOT_KEYS[:3]]


@pytest.mark.parametrize("world", [4, 8])
def test_more_than_two_ranks_stay_two_shot(modules, monkeypatch, world):
    built, keys, _, lines = _construct(modules[1], monkeypatch, "1", world=world)
    assert built.one_shot is False
    assert keys == [(name, (args[0], args[1], world, *args[3:]), kwargs) for name, args, kwargs in TWO_SHOT_KEYS]
    assert "two-shot" in lines[0] and "ignored" in lines[0]


@pytest.mark.parametrize("local, peer", [("1", 0), ("0", 1), (None, 1)])
def test_rank_mismatch_raises_instead_of_hanging(modules, monkeypatch, local, peer):
    with pytest.raises(RuntimeError, match=ENV):
        _construct(modules[1], monkeypatch, local, peer=_peer_with(peer))


@pytest.mark.parametrize("setting", ["2", "-1", "true", "on"])
def test_bad_values_refuse_to_start(modules, monkeypatch, setting):
    with pytest.raises(ValueError, match=ENV):
        _construct(modules[1], monkeypatch, setting)


def test_kernel_classes_keep_their_shape(modules):
    before, after = modules
    reference = vars(before.TwoShotAllReduce(HIDDEN, WORLD, CAPACITY))
    for one_shot in (False, True):
        built = after.TwoShotAllReduce(HIDDEN, WORLD, CAPACITY, one_shot)
        assert built.one_shot is one_shot
        assert {k: v for k, v in vars(built).items() if k != "one_shot"} == reference
        assert built.mailbox_bytes() == 2 * 3 * CAPACITY * HIDDEN * 2
    assert after.TwoShotAllReduce(HIDDEN, WORLD, CAPACITY).one_shot is False
    assert after.TwoShotAllReducePostCollapse(HIDDEN, WORLD, CAPACITY, True).one_shot is False
    assert after.TwoShotAllReducePostCollapse(HIDDEN, WORLD, CAPACITY, True, True).one_shot is True
    finalize = after.TwoShotAllReduceFinalizePostCollapse(HIDDEN, WORLD, CAPACITY, False, TOP_K, True)
    assert finalize.one_shot is True and finalize.top_k == TOP_K
    assert after.TwoShotAllReduceFinalizePostCollapse(HIDDEN, WORLD, CAPACITY, False, TOP_K).one_shot is False
    with pytest.raises(AssertionError):
        after.TwoShotAllReduce(HIDDEN, 4, CAPACITY, True)


# ---------------------------------------------------------------------------
# The kernels' PTX (compiled for sm_80; nothing is launched)
# ---------------------------------------------------------------------------

KERNELS = ["plain", "collapse", "collapse_aux", "finalize", "finalize_aux"]


def _ptx_worker(pristine_path: str, patched_path: str) -> None:
    """Compile every kernel through the modules' own cached compile helpers
    and print their PTX statistics as JSON. Runs in its own process: the DSL
    reads its environment when it is imported."""
    import cutlass.cute  # noqa: F401

    no_device = SimpleNamespace(
        accelerator=SimpleNamespace(device_index=lambda index: contextlib.nullcontext())
    )

    def compile_all(module, extra):
        compiled = {
            "plain": module._kernel(0, HIDDEN, WORLD, CAPACITY, *extra),
            "collapse": module._collapse_kernel(0, HIDDEN, WORLD, CAPACITY, False, *extra),
            "collapse_aux": module._collapse_kernel(0, HIDDEN, WORLD, CAPACITY, True, *extra),
            "finalize": module._finalize_kernel(0, HIDDEN, WORLD, CAPACITY, False, TOP_K, *extra),
            "finalize_aux": module._finalize_kernel(0, HIDDEN, WORLD, CAPACITY, True, TOP_K, *extra),
        }
        # The helpers cache by their arguments: asking again compiles nothing.
        assert module._kernel(0, HIDDEN, WORLD, CAPACITY, *extra) is compiled["plain"]
        report = {}
        for name, kernel in compiled.items():
            ptx = kernel.artifacts.PTX
            assert isinstance(ptx, str) and ".target sm_80" in ptx
            report[name] = {
                "sha256": _sha256(ptx.encode("utf-8")),
                "polls": ptx.count("ld.volatile.global.v4.u32"),
                "volatile_stores": ptx.count("st.volatile.global.v4.u32"),
                "shuffles": ptx.count("shfl.sync.bfly"),
                "adds": ptx.count("add.f32"),
                "threads": ".reqntid 640, 1, 1" in ptx,
            }
        return report

    result = {}
    # The same module name for both files, so that the kernels' symbol names agree.
    for label, path, variants in (
        ("pristine", pristine_path, {"off": ()}),
        ("patched", patched_path, {"off": (), "on": (True,)}),
    ):
        module = _load(Path(path), "_s4_ptx")
        module.torch = no_device  # the helpers only enter torch.accelerator.device_index
        for variant, extra in variants.items():
            result[f"{label}_{variant}"] = compile_all(module, extra)
        if label == "patched":
            info = module._kernel.cache_info()
            result["patched_plain_cache"] = [info.misses, info.currsize]
    print("S4_PTX_JSON " + json.dumps(result))


@pytest.fixture(scope="session")
def ptx(tmp_path_factory, pristine, patched, modules):
    folder = tmp_path_factory.mktemp("ptx")
    (folder / "pristine.py").write_bytes(pristine)
    (folder / "patched.py").write_text(patched, encoding="utf-8")
    (folder / "dump").mkdir()
    env = dict(
        os.environ,
        CUTE_DSL_ARCH="sm_80",
        CUTE_DSL_KEEP="ptx",
        CUTE_DSL_DUMP_DIR=str(folder / "dump"),
        CUTE_DSL_DISABLE_FILE_CACHING="1",
    )
    env.pop(ENV, None)
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--ptx-worker", str(folder / "pristine.py"), str(folder / "patched.py")],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(folder),
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    line = next(l for l in done.stdout.splitlines() if l.startswith("S4_PTX_JSON "))
    return json.loads(line.removeprefix("S4_PTX_JSON "))


def test_switch_off_compiles_the_pristine_kernels_bit_for_bit(ptx):
    assert sorted(ptx["pristine_off"]) == sorted(KERNELS)
    for name in KERNELS:
        assert ptx["patched_off"][name] == ptx["pristine_off"][name], name
        # Two polling loops (scatter, gather), each an initial load and a loop load.
        assert ptx["pristine_off"][name]["polls"] == 4, name
        assert ptx["pristine_off"][name]["threads"], name
    # Five different kernels, not one kernel five times.
    assert len({ptx["pristine_off"][name]["sha256"] for name in KERNELS}) == len(KERNELS)


def test_switch_on_recompiles_all_five_kernels_as_one_hop(ptx):
    on, off = ptx["patched_on"], ptx["patched_off"]
    assert len({on[name]["sha256"] for name in KERNELS}) == len(KERNELS)
    for name in KERNELS:
        assert on[name]["sha256"] != off[name]["sha256"], name
        assert on[name]["threads"], name
        # One polling loop and one data store plus one sentinel reset fewer.
        assert on[name]["polls"] == 2, name
        assert on[name]["volatile_stores"] == off[name]["volatile_stores"] - 2, name
        # The butterfly of the reduce phase is gone; the eight sums remain.
        assert on[name]["shuffles"] == off[name]["shuffles"] - 8, name
        assert on[name]["adds"] == off[name]["adds"], name
    assert on["plain"]["volatile_stores"] == 3 and on["plain"]["shuffles"] == 0
    # `_kernel` holds one entry per protocol: the flag is part of its cache key.
    assert ptx["patched_plain_cache"] == [2, 2]


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--ptx-worker":
        _ptx_worker(sys.argv[2], sys.argv[3])
    else:
        sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", __file__, *sys.argv[1:]]))
