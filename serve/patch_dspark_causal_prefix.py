#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
#
# The change this script applies is the "F4" prefix-causal draft block of
# darkmaniac7/dsv41-flash-a100-recipe (https://github.com/darkmaniac7/dsv41-flash-a100-recipe,
# commit 31e77faf3, f4/diffs/sparse_swa.py.diff; Copyright 2026 darkmaniac7, Apache
# License 2.0), re-anchored on the vLLM 0.35.0 file named below. The modified file,
# vllm/v1/attention/backends/mla/sparse_swa.py, is vLLM code (Copyright contributors
# to the vLLM project, Apache License 2.0). Modification notice: the patched file is
# changed from the vLLM 0.35.0 original by the two edits in EDITS.
"""Prefix-causal DSpark draft block for an installed vLLM 0.35.0 (DeepSeek-V4/V4.1).

Two anchored edits to ``vllm/v1/attention/backends/mla/sparse_swa.py``. Nothing
changes at runtime unless ``VLLM_DSPARK_CAUSAL_PREFIX`` is an integer P >= 1.

  python3 patch_dspark_causal_prefix.py --apply      # idempotent
  python3 patch_dspark_causal_prefix.py --check      # exit 0 if applied and consistent
  python3 patch_dspark_causal_prefix.py --revert     # restore the pristine file
  python3 patch_dspark_causal_prefix.py --apply --vllm-root /path/to/site-packages/vllm

What it changes. DSpark drafts a block of N = num_speculative_tokens tokens in one
forward pass: N query rows per request (the anchor, then N - 1 noise tokens) at
positions L .. L + N - 1, where L is the request's context length. The draft layers
attend through a per-row key list that ``ComputeDSparkNoncausalSWAIndicesKernel``
writes; nothing else masks the block. With W = sliding_window:

  stock        every row q in 0 .. N-1 attends to positions
               [max(L - W, 0), L + N): the context window and the whole block.
  patched, P   rows q < P attend to [max(L - W, 0), min(L + P, L + N)): the context
               window and block tokens 0 .. P-1, which is what the rows of a P-wide
               block attend to. Rows q >= P are unchanged (context window and the
               whole block).

So with P equal to the trained block width (dspark_block_size, 5 for
DeepSeek-V4.1-Flash) a wider block keeps the inputs of drafts 1 .. P those of a
P-wide block, and drafts P+1 .. N come on top. N <= P gives the stock block. The
block stays non-causal inside each of the two row groups.

The edits are exact-string replacements, each of which must match exactly once; any
other vLLM build fails loudly instead of being patched approximately. P is read once,
when the module is imported, into a Triton constexpr: with P = 0 the added branch is
dropped at compile time and the kernel is the stock one. The key-list width, every
buffer shape and the kernel's arguments are the same for every P.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path

TARGET = "v1/attention/backends/mla/sparse_swa.py"
BACKUP_SUFFIX = ".orig-dspark-causal-prefix"
MARKER = "# dspark-causal-prefix: patched"
ENV_VAR = "VLLM_DSPARK_CAUSAL_PREFIX"
CONSTANT = "_DSPARK_CAUSAL_PREFIX"
KERNEL_CLASS = "ComputeDSparkNoncausalSWAIndicesKernel"
# sha256 of sparse_swa.py as shipped in vllm-dsv41-fitq:0.35.0-sm80-vo1 (vLLM 0.35.0
# with the ToyBox456/vllm-dsv41-fitq patches). Other contents are refused unless
# --force is given; the anchors below must still match exactly once.
PRISTINE_SHA256 = "006962ace8b44119d1136a4b4245bc49e918aaa398021e35bb66e8cfdb3f117c"
# sha256 of that file after --apply.
PATCHED_SHA256 = "33a27a42d34afef3c6edfd41722c96ea193eaa459536a75b31326cbb0f507730"

_LAYER_TYPES_ANCHOR = (
    "# DeepseekV4 decode layer types, keyed by compress_ratio. Each type has a distinct\n"
)
_WINDOW_ANCHOR = (
    "        # Block-anchored window (shared by every token in the block) + full block.\n"
    "        start_pos = tl.maximum(prefix_len - window_size, 0)\n"
    "        end_pos = seq_len\n"
)

EDITS: list[tuple[str, str, str]] = [
    (
        "read VLLM_DSPARK_CAUSAL_PREFIX once at import",
        _LAYER_TYPES_ANCHOR,
        f"{MARKER}\n"
        "# Prefix-causal DSpark draft block (F4 of darkmaniac7/dsv41-flash-a100-recipe,\n"
        "# commit 31e77faf3, Apache-2.0). VLLM_DSPARK_CAUSAL_PREFIX=P, an integer >= 1:\n"
        "# the first P queries of a draft block (the anchor and P - 1 noise tokens) attend\n"
        "# to the context window and block tokens 0..P-1 only, as in a P-wide block;\n"
        "# later queries still attend to the whole block. Unset, empty or 0: the stock\n"
        "# block. Read once, here.\n"
        "def _read_dspark_causal_prefix() -> int:\n"
        "    import os\n"
        "\n"
        f'    raw = os.environ.get("{ENV_VAR}", "").strip()\n'
        "    if not raw:\n"
        "        return 0\n"
        "    try:\n"
        "        prefix = int(raw)\n"
        "    except ValueError:\n"
        "        prefix = -1\n"
        "    if prefix < 0:\n"
        "        raise ValueError(\n"
        f'            f"{ENV_VAR}={{raw!r}}: expected an integer >= 0 "\n'
        '            "(0 or unset keeps the stock DSpark draft block)"\n'
        "        )\n"
        "    return prefix\n"
        "\n"
        "\n"
        f"{CONSTANT} = tl.constexpr(_read_dspark_causal_prefix())\n"
        "\n" + _LAYER_TYPES_ANCHOR,
    ),
    (
        "end the first P block queries' key list at block token P-1",
        _WINDOW_ANCHOR,
        _WINDOW_ANCHOR
        + f"        if {CONSTANT} > 0:\n"
        "            # Prefix-causal block: queries 0..P-1 stop after block token P-1.\n"
        "            end_pos = tl.where(\n"
        f"                token_idx - query_start < {CONSTANT},\n"
        f"                tl.minimum(prefix_len + {CONSTANT}, seq_len),\n"
        "                seq_len,\n"
        "            )\n",
    ),
]


class PatchError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_vllm_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit)
    else:
        spec = importlib.util.find_spec("vllm")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            raise PatchError("vllm is not installed here; pass --vllm-root")
        root = Path(next(iter(spec.submodule_search_locations)))
    if not (root / TARGET).is_file():
        raise PatchError(f"{root / TARGET} not found: not a vLLM 0.35.0 DeepSeek-V4 tree")
    return root


def patched_source(source: str) -> str:
    """Apply every edit to pristine source; raise if an anchor is missing or ambiguous."""
    for label, old, new in EDITS:
        count = source.count(old)
        if count != 1:
            raise PatchError(f"anchor for '{label}' matched {count} times, expected exactly 1")
        source = source.replace(old, new)
    ast.parse(source)
    return source


def is_patched(source: str) -> bool:
    return MARKER in source


def kernel_function(tree: ast.Module) -> ast.FunctionDef:
    """The Triton kernel that writes the draft block's key lists."""
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == KERNEL_CLASS]
    if len(classes) != 1:
        raise PatchError(f"expected exactly one class {KERNEL_CLASS}, found {len(classes)}")
    kernels = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == "kernel"]
    if len(kernels) != 1:
        raise PatchError(f"expected exactly one {KERNEL_CLASS}.kernel, found {len(kernels)}")
    return kernels[0]


def verify_patched(source: str) -> None:
    """Structural check of a patched file (used by --check and after --apply)."""
    for label, _old, new in EDITS:
        if source.count(new) != 1:
            raise PatchError(f"patched text for '{label}' not present exactly once")
    tree = ast.parse(source)

    # One module-level constant, a Triton constexpr of the value read from the environment.
    assigns = [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == CONSTANT for t in node.targets)
    ]
    if len(assigns) != 1 or ast.unparse(assigns[0].value) != (
        "tl.constexpr(_read_dspark_causal_prefix())"
    ):
        raise PatchError(f"{CONSTANT} is not assigned exactly once from the environment")
    stores = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == CONSTANT and not isinstance(node.ctx, ast.Load)
    ]
    if len(stores) != 1:
        raise PatchError(f"{CONSTANT} is written in {len(stores)} places, expected 1")

    # The constant is read by the DSpark kernel only, under one compile-time branch.
    kernel = kernel_function(tree)
    reads = {
        id(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == CONSTANT and isinstance(node.ctx, ast.Load)
    }
    in_kernel = {
        id(node)
        for node in ast.walk(kernel)
        if isinstance(node, ast.Name) and node.id == CONSTANT
    }
    if reads != in_kernel:
        raise PatchError(f"{CONSTANT} is read outside {KERNEL_CLASS}.kernel")
    branches = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.If) and ast.unparse(node.test) == f"{CONSTANT} > 0"
    ]
    if len(branches) != 1 or branches[0].orelse:
        raise PatchError(f"expected exactly one 'if {CONSTANT} > 0:' branch in the kernel")
    guarded = {
        id(node)
        for node in ast.walk(branches[0])
        if isinstance(node, ast.Name) and node.id == CONSTANT
    }
    if guarded != in_kernel:
        raise PatchError(f"{CONSTANT} is used outside its compile-time branch")
    body = branches[0].body
    if not (
        len(body) == 1
        and isinstance(body[0], ast.Assign)
        and ast.unparse(body[0].targets[0]) == "end_pos"
    ):
        raise PatchError("the compile-time branch must only reassign end_pos")


def apply(root: Path, force: bool = False) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    current = target.read_text()
    if is_patched(current):
        verify_patched(current)
        return "already applied"
    digest = sha256(current.encode())
    if digest != PRISTINE_SHA256 and not force:
        raise PatchError(
            f"{target} has sha256 {digest}, not the v0.35.0 file this patch was written "
            "against. Inspect the difference, then re-run with --force if the anchors "
            "still apply."
        )
    new = patched_source(current)
    verify_patched(new)
    if digest == PRISTINE_SHA256 and sha256(new.encode()) != PATCHED_SHA256:
        raise PatchError(
            f"patched text has sha256 {sha256(new.encode())}, expected {PATCHED_SHA256}: "
            "EDITS and PATCHED_SHA256 disagree"
        )
    shutil.copyfile(target, backup)
    target.write_text(new)
    return f"applied {len(EDITS)} edits to {target}; backup at {backup.name}"


def check(root: Path) -> str:
    target = root / TARGET
    source = target.read_text()
    if not is_patched(source):
        raise PatchError(f"{target} is not patched")
    verify_patched(source)
    digest = sha256(source.encode())
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if backup.is_file():
        if patched_source(backup.read_text()) != source:
            raise PatchError(f"{target} is not {backup.name} plus this patch")
        pristine = sha256(backup.read_bytes()) == PRISTINE_SHA256
    else:
        pristine = False
    if digest == PATCHED_SHA256:
        return f"patched and consistent: {target} (sha256 {digest})"
    if pristine:
        raise PatchError(f"{target} has sha256 {digest}, expected {PATCHED_SHA256}")
    return f"patched and consistent (base file is not the pinned one): {target} (sha256 {digest})"


def revert(root: Path) -> str:
    target = root / TARGET
    backup = target.with_name(target.name + BACKUP_SUFFIX)
    if not is_patched(target.read_text()):
        return "not patched; nothing to revert"
    if not backup.is_file():
        raise PatchError(f"{backup} is missing; reinstall vLLM to restore the file")
    shutil.copyfile(backup, target)
    backup.unlink()
    return f"reverted {target} (sha256 {sha256(target.read_bytes())})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--revert", action="store_true")
    parser.add_argument("--vllm-root", help="path of the installed vllm package directory")
    parser.add_argument("--force", action="store_true", help="skip the pristine-hash check")
    args = parser.parse_args(argv)
    try:
        root = find_vllm_root(args.vllm_root)
        if args.apply:
            message = apply(root, force=args.force)
        elif args.check:
            message = check(root)
        else:
            message = revert(root)
    except PatchError as exc:
        print(f"patch_dspark_causal_prefix: ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"patch_dspark_causal_prefix: {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
