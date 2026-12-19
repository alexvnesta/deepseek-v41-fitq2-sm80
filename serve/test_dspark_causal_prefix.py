# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU-only tests for patch_dspark_causal_prefix.py.

Run inside the serving image (no GPU needed):
  python3 -m pytest -q -p no:cacheprovider test_dspark_causal_prefix.py

The tests use the real vLLM 0.35.0 ``sparse_swa.py``: the installed package if there
is one, else ``$VLLM_ROOT``. They never modify the installed file.

The key-list tests run the kernel's own source text, pristine and patched, one
program at a time, against a small NumPy stand-in for ``triton.language`` that
bounds-checks every unmasked load and store. Where Triton is installed, one more test
compiles both texts for SM80 (no device needed) and compares the Triton IR.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import py_compile
import re
import shutil
import sys
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import patch_dspark_causal_prefix as pcp

WINDOW = 128  # sliding_window of DeepSeek-V4.1-Flash
INDEX_WIDTH = 192  # get_dspark_swa_index_width(128, k) for every k <= 64
BLOCK_SIZE = 32  # block size of the SWA KV-cache groups
TRITON_BLOCK = 1024
# Context lengths per request: empty, shorter than, equal to and longer than the window.
PREFIX_LENS = (0, 1, 3, 127, 128, 129, 1000)


def real_vllm_root() -> Path | None:
    if os.environ.get("VLLM_ROOT"):
        return Path(os.environ["VLLM_ROOT"])
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


@pytest.fixture(scope="module")
def pristine_text() -> str:
    root = real_vllm_root()
    if root is None or not (root / pcp.TARGET).is_file():
        pytest.skip("no vLLM 0.35.0 tree available (install vllm or set VLLM_ROOT)")
    target = root / pcp.TARGET
    backup = target.with_name(target.name + pcp.BACKUP_SUFFIX)
    text = (backup if backup.is_file() else target).read_text()
    if pcp.is_patched(text):
        pytest.skip(f"{target} is patched and its backup is missing")
    return text


@pytest.fixture(scope="module")
def patched_text(pristine_text) -> str:
    return pcp.patched_source(pristine_text)


@pytest.fixture
def tree(tmp_path, pristine_text):
    target = tmp_path / "vllm" / pcp.TARGET
    target.parent.mkdir(parents=True)
    target.write_text(pristine_text)
    return tmp_path / "vllm"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- patcher


def test_target_is_the_file_the_patch_was_written_against(pristine_text):
    assert pcp.sha256(pristine_text.encode()) == pcp.PRISTINE_SHA256


def test_apply_check_revert_round_trip(tree):
    target = tree / pcp.TARGET
    backup = target.with_name(target.name + pcp.BACKUP_SUFFIX)
    assert pcp.main(["--check", "--vllm-root", str(tree)]) == 1
    assert pcp.main(["--revert", "--vllm-root", str(tree)]) == 0  # nothing to revert
    assert digest(target) == pcp.PRISTINE_SHA256
    assert pcp.main(["--apply", "--vllm-root", str(tree)]) == 0
    assert digest(target) == pcp.PATCHED_SHA256
    assert digest(backup) == pcp.PRISTINE_SHA256
    assert pcp.main(["--apply", "--vllm-root", str(tree)]) == 0  # idempotent
    assert digest(target) == pcp.PATCHED_SHA256
    assert pcp.main(["--check", "--vllm-root", str(tree)]) == 0
    py_compile.compile(str(target), cfile=str(tree / "sparse_swa.pyc"), doraise=True)
    assert pcp.main(["--revert", "--vllm-root", str(tree)]) == 0
    assert digest(target) == pcp.PRISTINE_SHA256
    assert not backup.exists()


def test_other_contents_are_refused(tree):
    target = tree / pcp.TARGET
    target.write_text(target.read_text() + "\n# local change\n")
    before = target.read_bytes()
    assert pcp.main(["--apply", "--vllm-root", str(tree)]) == 1
    assert target.read_bytes() == before
    assert not target.with_name(target.name + pcp.BACKUP_SUFFIX).exists()


def test_ambiguous_anchor_is_refused(pristine_text):
    with pytest.raises(pcp.PatchError, match="matched 2 times"):
        pcp.patched_source(pristine_text + pcp.EDITS[1][1])


def test_check_rejects_a_hand_edited_patched_file(tree):
    target = tree / pcp.TARGET
    assert pcp.main(["--apply", "--vllm-root", str(tree)]) == 0
    edited = target.read_text().replace("tl.minimum(prefix_len + ", "tl.maximum(prefix_len + ")
    assert edited != target.read_text()
    target.write_text(edited)
    assert pcp.main(["--check", "--vllm-root", str(tree)]) == 1


def kernel_node(text: str) -> ast.FunctionDef:
    return pcp.kernel_function(ast.parse(text))


def test_patch_only_adds_one_compile_time_branch_to_the_kernel(pristine_text, patched_text):
    pristine, patched = kernel_node(pristine_text), kernel_node(patched_text)
    branches = [
        (i, stmt)
        for i, stmt in enumerate(patched.body)
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == f"{pcp.CONSTANT} > 0"
    ]
    assert len(branches) == 1
    index, branch = branches[0]
    assert ast.unparse(patched.body[index - 1]) == "end_pos = seq_len"
    assert ast.unparse(patched.body[index + 1]) == "swa_len = end_pos - start_pos"
    assert [ast.unparse(t) for stmt in branch.body for t in stmt.targets] == ["end_pos"]
    del patched.body[index]
    assert ast.dump(patched) == ast.dump(pristine)
    # Same arguments and decorators: the launcher, warmup keys and graphs are untouched.
    assert ast.dump(patched.args) == ast.dump(pristine.args)

    # Outside the kernel, the module gains the reader function and the constant only.
    def top_level(text: str) -> list[str]:
        return [
            ast.dump(node)
            for node in ast.parse(text).body
            if not (isinstance(node, ast.ClassDef) and node.name == pcp.KERNEL_CLASS)
        ]

    added = [dump for dump in top_level(patched_text) if dump not in top_level(pristine_text)]
    assert len(added) == 2 and len(top_level(patched_text)) == len(top_level(pristine_text)) + 2


# ----------------------------------------------------------------- reading the variable


class _Language:
    """The few ``triton.language`` names the kernel uses, on NumPy int64."""

    def __init__(self) -> None:
        self.pid = 0

    @staticmethod
    def constexpr(value):
        return value

    def program_id(self, axis: int) -> int:
        assert axis == 0
        return self.pid

    @staticmethod
    def arange(start: int, end: int) -> np.ndarray:
        return np.arange(start, end, dtype=np.int64)

    @staticmethod
    def maximum(a, b):
        return np.maximum(a, b)

    @staticmethod
    def minimum(a, b):
        return np.minimum(a, b)

    @staticmethod
    def where(cond, a, b):
        return np.where(cond, a, b)

    @staticmethod
    def load(ptr: "_Ptr", mask=None, other=None):
        return ptr.load(mask, other)

    @staticmethod
    def store(ptr: "_Ptr", value, mask=None) -> None:
        ptr.store(value, mask)


class _Ptr:
    """A pointer into one flat buffer; unmasked accesses must be in bounds."""

    def __init__(self, data: np.ndarray, offset=0) -> None:
        assert data.ndim == 1
        self.data, self.offset = data, offset

    def __add__(self, other) -> "_Ptr":
        return _Ptr(self.data, self.offset + other)

    __radd__ = __add__

    def _lanes(self, mask):
        index = np.asarray(self.offset, dtype=np.int64)
        live = np.ones(index.shape, dtype=bool) if mask is None else np.broadcast_to(mask, index.shape)
        checked = index[live]
        assert ((checked >= 0) & (checked < self.data.size)).all(), "out-of-bounds access"
        return index, live

    def load(self, mask, other):
        index, live = self._lanes(mask)
        out = np.full(index.shape, 0 if other is None else other, dtype=np.int64)
        out[live] = self.data[index[live]]
        return out if out.ndim else out[()]

    def store(self, value, mask) -> None:
        index, live = self._lanes(mask)
        self.data[index[live]] = np.broadcast_to(np.asarray(value), index.shape)[live]


def read_constant(patched_text: str, monkeypatch, value: str | None) -> int:
    """Run the patched module's own reader under ``VLLM_DSPARK_CAUSAL_PREFIX=value``."""
    if value is None:
        monkeypatch.delenv(pcp.ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(pcp.ENV_VAR, value)
    nodes = [
        node
        for node in ast.parse(patched_text).body
        if (isinstance(node, ast.FunctionDef) and node.name == "_read_dspark_causal_prefix")
        or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == pcp.CONSTANT)
    ]
    assert len(nodes) == 2
    namespace: dict = {"tl": _Language()}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<patched header>", "exec"), namespace)
    return namespace[pcp.CONSTANT]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 0), ("", 0), ("  ", 0), ("0", 0), ("1", 1), ("5", 5), (" 7 ", 7), ("+6", 6)],
)
def test_variable_is_read_as_a_non_negative_integer(patched_text, monkeypatch, value, expected):
    assert read_constant(patched_text, monkeypatch, value) == expected


@pytest.mark.parametrize("value", ["-1", "five", "5.0", "0x5", "5,7"])
def test_bad_values_fail_the_import(patched_text, monkeypatch, value):
    with pytest.raises(ValueError, match=pcp.ENV_VAR):
        read_constant(patched_text, monkeypatch, value)


# ------------------------------------------------------------------------- key lists


def kernel_source(text: str, with_decorators: bool = False) -> str:
    node = kernel_node(text)
    first = node.decorator_list[0].lineno if with_decorators else node.lineno
    lines = text.splitlines()[first - 1 : node.end_lineno]
    source = textwrap.dedent("\n".join(lines)) + "\n"
    return source.replace("@staticmethod\n", "")


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


class Batch:
    """A uniform DSpark draft batch: ``k`` query rows for each context length."""

    def __init__(self, k: int, prefix_lens=PREFIX_LENS, invalid_rows=(), seed: int = 0):
        self.k, self.prefix_lens = k, tuple(prefix_lens)
        self.num_reqs = len(self.prefix_lens)
        self.num_tokens = self.num_reqs * k
        self.query_start_loc = np.arange(self.num_reqs + 1, dtype=np.int64) * k
        self.seq_lens = np.asarray(self.prefix_lens, dtype=np.int64) + k
        self.token_to_req = np.repeat(np.arange(self.num_reqs, dtype=np.int64), k)
        self.is_valid = np.ones(self.num_tokens, dtype=bool)
        self.is_valid[list(invalid_rows)] = False
        # Distinct physical blocks per request, the same for every k (the table is
        # as wide as the widest block tested needs).
        columns = cdiv(max(self.prefix_lens) + 16, BLOCK_SIZE)
        rng = np.random.default_rng(seed)
        self.block_table = rng.permutation(self.num_reqs * columns).reshape(self.num_reqs, columns) + 7

    def run(self, source: str, prefix: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Launch one kernel program per token; ``(indices [T, W], lens [T])``."""
        language = _Language()
        namespace: dict = {"tl": language}
        if prefix is not None:
            namespace[pcp.CONSTANT] = prefix
        exec(compile(source, "<kernel>", "exec"), namespace)
        # Stale contents, so a row the kernel does not fully write is caught.
        indices = np.full(self.num_tokens * INDEX_WIDTH, 123456789, dtype=np.int64)
        lens = np.full(self.num_tokens, 987654321, dtype=np.int64)
        for pid in range(self.num_tokens):
            language.pid = pid
            namespace["kernel"](
                _Ptr(indices),
                INDEX_WIDTH,
                _Ptr(lens),
                WINDOW,
                INDEX_WIDTH,
                _Ptr(self.query_start_loc),
                _Ptr(self.seq_lens),
                _Ptr(self.token_to_req),
                _Ptr(self.is_valid),
                _Ptr(self.block_table.reshape(-1)),
                self.block_table.shape[1],
                BLOCK_SIZE,
                0,
                TRITON_BLOCK_SIZE=TRITON_BLOCK,
            )
        return indices.reshape(self.num_tokens, INDEX_WIDTH), lens

    def expected(self, prefix: int) -> tuple[np.ndarray, np.ndarray]:
        """The documented key lists, written out independently of the kernel."""
        indices = np.full((self.num_tokens, INDEX_WIDTH), -1, dtype=np.int64)
        lens = np.zeros(self.num_tokens, dtype=np.int64)
        for token in range(self.num_tokens):
            if not self.is_valid[token]:
                continue
            req, row = divmod(token, self.k)
            # The kernel's own context length; prefix_lens[req] unless seq_len is clamped.
            context = int(self.seq_lens[req]) - self.k
            block_tokens = min(prefix, self.k) if 0 < prefix and row < prefix else self.k
            positions = np.arange(max(context - WINDOW, 0), context + block_tokens)
            slots = self.block_table[req, positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE
            indices[token, : len(positions)] = slots
            lens[token] = len(positions)
        return indices, lens


def same(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("k", [5, 6, 7])
def test_pristine_kernel_matches_the_documented_stock_block(pristine_text, k):
    batch = Batch(k, invalid_rows=(1, k + 2))
    assert same(batch.run(kernel_source(pristine_text), None), batch.expected(0))


@pytest.mark.parametrize("k", [5, 6, 7])
@pytest.mark.parametrize("value", [None, "", "0"])
def test_unset_or_zero_equals_pristine(pristine_text, patched_text, monkeypatch, k, value):
    prefix = read_constant(patched_text, monkeypatch, value)
    batch = Batch(k, invalid_rows=(0, 2 * k - 1))
    pristine = batch.run(kernel_source(pristine_text), None)
    assert same(batch.run(kernel_source(patched_text), prefix), pristine)


def test_prefix_equal_to_width_equals_pristine(pristine_text, patched_text, monkeypatch):
    prefix = read_constant(patched_text, monkeypatch, "5")
    batch = Batch(5)
    assert same(batch.run(kernel_source(patched_text), prefix), batch.run(kernel_source(pristine_text), None))


@pytest.mark.parametrize("k", [6, 7])
def test_first_five_queries_of_a_wider_block_see_a_five_wide_block(
    pristine_text, patched_text, monkeypatch, k
):
    prefix = read_constant(patched_text, monkeypatch, "5")
    assert prefix == 5
    wide, narrow = Batch(k), Batch(5)
    assert np.array_equal(wide.block_table, narrow.block_table)
    indices, lens = wide.run(kernel_source(patched_text), prefix)
    stock_indices, stock_lens = wide.run(kernel_source(pristine_text), None)
    narrow_indices, narrow_lens = narrow.run(kernel_source(pristine_text), None)
    for req, context in enumerate(wide.prefix_lens):
        first = slice(req * k, req * k + 5)
        rest = slice(req * k + 5, (req + 1) * k)
        five = slice(req * 5, req * 5 + 5)
        # Queries 0..4: the whole key list (slots, order, padding, length) of the
        # same query in a 5-wide block.
        assert np.array_equal(indices[first], narrow_indices[five])
        assert np.array_equal(lens[first], narrow_lens[five])
        assert (lens[first] == min(context, WINDOW) + 5).all()
        # Queries 5..k-1: unchanged, context window plus all k block tokens.
        assert np.array_equal(indices[rest], stock_indices[rest])
        assert np.array_equal(lens[rest], stock_lens[rest])
        assert (lens[rest] == min(context, WINDOW) + k).all()
        # The stock wide block does differ for queries 0..4: they see k - 5 more tokens.
        assert (stock_lens[first] - lens[first] == k - 5).all()


@pytest.mark.parametrize("k", range(1, 9))
@pytest.mark.parametrize("prefix", range(0, 10))
def test_patched_kernel_matches_the_documented_block(patched_text, k, prefix):
    batch = Batch(k, invalid_rows=(k - 1,), seed=prefix)
    assert same(batch.run(kernel_source(patched_text), prefix), batch.expected(prefix))


def test_padded_rows_are_cleared(patched_text):
    batch = Batch(7, invalid_rows=range(7, 14))
    indices, lens = batch.run(kernel_source(patched_text), 5)
    assert (indices[7:14] == -1).all() and (lens[7:14] == 0).all()


@pytest.mark.parametrize("prefix", [0, 5, 9])
def test_sequence_length_clamped_at_max_model_len(pristine_text, patched_text, prefix):
    # prepare_dflash_inputs clamps seq_len at max_model_len, so the kernel can see a
    # seq_len below context + k. The key lists then follow the kernel's own context
    # length (seq_len - k), as in the stock kernel, and never reach past seq_len.
    batch = Batch(7, prefix_lens=(1000, 40))
    batch.seq_lens[:] = (1000 + 3, 40 + 6)
    result = batch.run(kernel_source(patched_text), prefix)
    assert same(result, batch.expected(prefix))
    stock_lens = batch.run(kernel_source(pristine_text), None)[1]
    assert (result[1] <= stock_lens).all()
    assert (result[1][batch.token_to_req == 0] <= WINDOW + 7).all()


# ------------------------------------------------------------------------ Triton IR


def _triton_ir(tmp_path: Path, name: str, text: str, prefix: int | None) -> tuple[str, str]:
    import triton.compiler as triton_compiler
    from triton.backends.compiler import GPUTarget

    header = "import triton\nimport triton.language as tl\n\n"
    if prefix is not None:
        header += f"{pcp.CONSTANT} = tl.constexpr({prefix})\n\n"
    (tmp_path / f"{name}.py").write_text(header + kernel_source(text, with_decorators=True))
    spec = importlib.util.spec_from_file_location(name, tmp_path / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    kernel = module.kernel
    types = {
        "swa_indices_ptr": "*i32",
        "swa_indices_stride": "i64",
        "swa_lens_ptr": "*i32",
        "window_size": "i32",
        "index_width": "i32",
        "query_start_loc_ptr": "*i32",
        "seq_lens_ptr": "*i32",
        "token_to_req_indices_ptr": "*i32",
        "is_valid_token_ptr": "*i1",
        "block_table_ptr": "*i32",
        "block_table_stride": "i64",
        "block_size": "i32",
        "token_offset": "i32",
        "TRITON_BLOCK_SIZE": "constexpr",
    }
    assert list(types) == list(kernel.arg_names)
    constexprs = {(kernel.arg_names.index("TRITON_BLOCK_SIZE"),): TRITON_BLOCK}
    source = triton_compiler.ASTSource(kernel, types, constexprs=constexprs, attrs={})
    compiled = triton_compiler.compile(source, target=GPUTarget("cuda", 80, 32))
    # Drop source locations (the two texts sit at different lines) and the kernel name.
    ir = re.sub(r"\s*loc\([^\n]*\)", "", compiled.asm["ttir"])
    ir = "\n".join(line for line in ir.splitlines() if not line.lstrip().startswith("#loc"))
    return ir, kernel.cache_key


def test_triton_ir_is_the_stock_kernel_unless_a_prefix_is_set(
    tmp_path, monkeypatch, pristine_text, patched_text
):
    pytest.importorskip("triton")
    from triton.backends import backends

    if "nvidia" not in backends:
        pytest.skip("Triton has no NVIDIA backend here")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    stock, stock_key = _triton_ir(tmp_path, "dspark_kernel_stock", pristine_text, None)
    zero, zero_key = _triton_ir(tmp_path, "dspark_kernel_p0", patched_text, 0)
    five, five_key = _triton_ir(tmp_path, "dspark_kernel_p5", patched_text, 5)
    seven, seven_key = _triton_ir(tmp_path, "dspark_kernel_p7", patched_text, 7)
    assert zero == stock
    assert five != stock and seven != five
    # P = 5 adds the row offset, its compare with P, context + P, the min with seq_len
    # and the select; nothing else changes.

    def operations(ir: str) -> Counter:
        return Counter(
            line.split(" = ", 1)[1].split()[0]
            for line in ir.splitlines()
            if " = " in line and " = arith.constant" not in line
        )

    assert operations(five) - operations(stock) == Counter(
        {"arith.subi": 1, "arith.cmpi": 1, "arith.addi": 1, "arith.minsi": 1, "arith.select": 1}
    )
    assert not operations(stock) - operations(five)
    # Each value of P is its own kernel in Triton's cache: no stale binary is reused.
    assert len({stock_key, zero_key, five_key, seven_key}) == 4
