#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Close the six inference-time Triton JIT gaps of vLLM 0.35.0 (DeepSeek-V4.1, SM80).

Seven anchored edits to four files of an installed vLLM. Four kernels stop
specializing on a value that only real traffic varies (the image's own
``do_not_specialize`` idiom), so the variant compiled during boot serves every
request. Two sampler kernels get one more end-to-end warmup pass.

  candidate_blocks.py  _block_scores_kernel, _mask_candidates_kernel: ``stride_row``
                       is the indexer logits width (context length); Triton keys on
                       ==1 / multiple of 16 / other.
  mm_input_norm.py     _fused_mm_input_norm_kernel: ``numel`` and ``L`` follow the
                       image size (same three classes).
  cache_utils.py       _compute_global_topk_indices_and_lens_kernel: the two
                       per-token inputs are slices at a batch-dependent offset, so
                       their 16-byte pointer alignment varies independently. Both
                       feed scalar loads only.
  warmup.py            a temperature-only pass (no top-k/top-p/min-p) compiles
                       _gumbel_sample_kernel on FP32 logits and _resample_kernel
                       with SKIP_MASKED_BLOCKS=False.

  python3 patch_jit_warmup.py --apply      # idempotent
  python3 patch_jit_warmup.py --check      # exit 0 if applied and consistent
  python3 patch_jit_warmup.py --revert     # restore the pristine files
  python3 patch_jit_warmup.py --apply --vllm-root /path/to/site-packages/vllm

The edits are exact-string replacements, each of which must match exactly once; any
other vLLM build fails loudly instead of being patched approximately. The decorator
edits keep every line number, so the Triton cache keys of the other kernels in
those files (which hash the starting line) stay valid.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

BACKUP_SUFFIX = ".orig-jit-warmup"
MARKER = "# dsv41-jit-warmup: patched"
OVERRIDE_ARG = "sampling_params_override"


@dataclass(frozen=True)
class Decorator:
    """A ``@triton.jit(<keyword>=[...])`` the patched file must carry."""

    function: str
    keyword: str
    names: tuple[str, ...]


@dataclass(frozen=True)
class Target:
    path: str
    # sha256 of the file as shipped in vllm-dsv41-fitq:0.35.0-sm80-vo1. Other
    # contents are refused unless --force is given; the anchors must still match
    # exactly once.
    pristine_sha256: str
    edits: tuple[tuple[str, str, str], ...]
    decorators: tuple[Decorator, ...] = ()


TARGETS: tuple[Target, ...] = (
    Target(
        path="model_executor/kernels/attention/dsa/candidate_blocks.py",
        pristine_sha256="18676f14a1ac0b9ce5983e8eb20d810048f37ca246e7345b8963a781ec3c5721",
        edits=(
            (
                "_block_scores_kernel: do not specialize on stride_row",
                '@triton.jit(do_not_specialize=["stride_scores", "width", "nblocks"])\n'
                "def _block_scores_kernel(\n",
                '@triton.jit(do_not_specialize=["stride_row", "stride_scores", "width", '
                f'"nblocks"])  {MARKER}\n'
                "def _block_scores_kernel(\n",
            ),
            (
                "_mask_candidates_kernel: do not specialize on stride_row",
                '@triton.jit(do_not_specialize=["width", "nblocks"])\n'
                "def _mask_candidates_kernel(\n",
                '@triton.jit(do_not_specialize=["stride_row", "width", "nblocks"])'
                f"  {MARKER}\n"
                "def _mask_candidates_kernel(\n",
            ),
        ),
        decorators=(
            Decorator(
                "_block_scores_kernel",
                "do_not_specialize",
                ("stride_row", "stride_scores", "width", "nblocks"),
            ),
            Decorator(
                "_mask_candidates_kernel",
                "do_not_specialize",
                ("stride_row", "width", "nblocks"),
            ),
        ),
    ),
    Target(
        path="model_executor/layers/fusion/mm_input_norm.py",
        pristine_sha256="bbfa5e372cbebac6c7bc6ade702f838482a71545f6a8734ed527dcf4a854dd7c",
        edits=(
            (
                "_fused_mm_input_norm_kernel: do not specialize on numel and L",
                "@triton.jit\ndef _fused_mm_input_norm_kernel(\n",
                f'@triton.jit(do_not_specialize=["numel", "L"])  {MARKER}\n'
                "def _fused_mm_input_norm_kernel(\n",
            ),
        ),
        decorators=(
            Decorator("_fused_mm_input_norm_kernel", "do_not_specialize", ("numel", "L")),
        ),
    ),
    Target(
        path="models/deepseek_v41/common/ops/cache_utils.py",
        pristine_sha256="8accf0f18ea50d22f643ddd8f16189fee0332ba84780c734c3eb4f2c3a1d2cb7",
        edits=(
            (
                "_compute_global_topk_indices_and_lens_kernel: ignore the alignment of "
                "the two per-token inputs",
                "@triton.jit\ndef _compute_global_topk_indices_and_lens_kernel(\n",
                "@triton.jit(do_not_specialize_on_alignment=["
                f'"token_to_req_indices_ptr", "is_valid_token_ptr"])  {MARKER}\n'
                "def _compute_global_topk_indices_and_lens_kernel(\n",
            ),
        ),
        decorators=(
            Decorator(
                "_compute_global_topk_indices_and_lens_kernel",
                "do_not_specialize_on_alignment",
                ("token_to_req_indices_ptr", "is_valid_token_ptr"),
            ),
        ),
    ),
    Target(
        path="v1/worker/gpu/warmup.py",
        pristine_sha256="1f11663256184e96ee35ca277719fc2e65431cf0a860b609f87f26564b94d4cb",
        edits=(
            (
                "third warmup pass with temperature-only sampling",
                "            _warmup_kernels(\n"
                "                model_runner, worker_execute_model, worker_sample_tokens,"
                " greedy=True\n"
                "            )\n"
                "    adaptive_verification = model_runner.adaptive_verification\n",
                "            _warmup_kernels(\n"
                "                model_runner, worker_execute_model, worker_sample_tokens,"
                " greedy=True\n"
                "            )\n"
                f"        if not model_runner.is_pooling_model:  {MARKER}\n"
                "            # Temperature-only sampling (no top-k/top-p/min-p) takes the\n"
                "            # non-fused Gumbel path on FP32 processed logits, and the\n"
                "            # rejection sampler resamples with SKIP_MASKED_BLOCKS=False.\n"
                "            # Neither pass above compiles those two variants.\n"
                "            _warmup_kernels(\n"
                "                model_runner,\n"
                "                worker_execute_model,\n"
                "                worker_sample_tokens,\n"
                f"                {OVERRIDE_ARG}=SamplingParams(temperature=0.9),\n"
                "            )\n"
                "    adaptive_verification = model_runner.adaptive_verification\n",
            ),
            (
                "_warmup_kernels: accept explicit sampling params",
                "    greedy: bool = False,\n"
                ") -> None:\n"
                "    if model_runner.vllm_config.is_mm_encoder_only:\n",
                "    greedy: bool = False,\n"
                f"    {OVERRIDE_ARG}: SamplingParams | None = None,\n"
                ") -> None:\n"
                "    if model_runner.vllm_config.is_mm_encoder_only:\n",
            ),
            (
                "_warmup_kernels: use the explicit sampling params",
                "        sampling_params = (\n"
                "            SamplingParams(temperature=0)\n"
                "            if greedy\n"
                "            else SamplingParams.for_sampler_warmup()\n"
                "        )\n",
                "        sampling_params = (\n"
                f"            {OVERRIDE_ARG}\n"
                f"            if {OVERRIDE_ARG} is not None\n"
                "            else SamplingParams(temperature=0)\n"
                "            if greedy\n"
                "            else SamplingParams.for_sampler_warmup()\n"
                "        )\n",
            ),
        ),
    ),
)

WARMUP_TARGET = "v1/worker/gpu/warmup.py"
NUM_EDITS = sum(len(target.edits) for target in TARGETS)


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
    for target in TARGETS:
        if not (root / target.path).is_file():
            raise PatchError(
                f"{root / target.path} not found: not a vLLM 0.35.0 DeepSeek-V4.1 tree"
            )
    return root


def backup_path(path: Path) -> Path:
    return path.with_name(path.name + BACKUP_SUFFIX)


def patched_source(target: Target, source: str) -> str:
    """Apply every edit to pristine source; raise if an anchor is missing or ambiguous."""
    for label, old, new in target.edits:
        count = source.count(old)
        if count != 1:
            raise PatchError(
                f"{target.path}: anchor for '{label}' matched {count} times, expected "
                "exactly 1"
            )
        source = source.replace(old, new)
    ast.parse(source)
    return source


def is_patched(source: str) -> bool:
    return MARKER in source


def _functions(tree: ast.AST) -> dict[str, ast.FunctionDef]:
    return {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


def _arg_names(function: ast.FunctionDef) -> set[str]:
    args = function.args
    return {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _verify_decorator(path: str, tree: ast.AST, expected: Decorator) -> None:
    """Triton ignores unknown names in these lists, so check them against the signature."""
    function = _functions(tree).get(expected.function)
    if function is None:
        raise PatchError(f"{path}: {expected.function} not found")
    found: list[str] | None = None
    for decorator in function.decorator_list:
        if not isinstance(decorator, ast.Call) or ast.unparse(decorator.func) != "triton.jit":
            continue
        for keyword in decorator.keywords:
            if keyword.arg == expected.keyword:
                found = ast.literal_eval(keyword.value)
    if found is None or tuple(found) != expected.names:
        raise PatchError(
            f"{path}: {expected.function} has {expected.keyword}={found}, expected "
            f"{list(expected.names)}"
        )
    unknown = sorted(set(expected.names) - _arg_names(function))
    if unknown:
        raise PatchError(f"{path}: {expected.function} has no parameters named {unknown}")


def _verify_warmup(path: str, tree: ast.AST) -> None:
    functions = _functions(tree)
    for name in ("warmup_kernels", "_warmup_kernels"):
        if name not in functions:
            raise PatchError(f"{path}: {name} not found")
    if OVERRIDE_ARG not in _arg_names(functions["_warmup_kernels"]):
        raise PatchError(f"{path}: _warmup_kernels has no {OVERRIDE_ARG} parameter")
    passes = [
        node
        for node in ast.walk(functions["warmup_kernels"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_warmup_kernels"
    ]
    overrides = [
        call for call in passes if any(kw.arg == OVERRIDE_ARG for kw in call.keywords)
    ]
    if len(passes) != 3 or len(overrides) != 1:
        raise PatchError(
            f"{path}: expected 3 _warmup_kernels passes with 1 {OVERRIDE_ARG}, found "
            f"{len(passes)} and {len(overrides)}"
        )


def verify_patched(target: Target, source: str) -> None:
    """Structural check of a patched file (used by --check and after --apply)."""
    for label, _old, new in target.edits:
        if source.count(new) != 1:
            raise PatchError(
                f"{target.path}: patched text for '{label}' not present exactly once"
            )
    tree = ast.parse(source)
    for expected in target.decorators:
        _verify_decorator(target.path, tree, expected)
    if target.path == WARMUP_TARGET:
        _verify_warmup(target.path, tree)


def apply(root: Path, force: bool = False) -> str:
    # Validate every file before writing any of them.
    pending: list[tuple[Path, str]] = []
    for target in TARGETS:
        path = root / target.path
        current = path.read_text()
        if is_patched(current):
            verify_patched(target, current)
            continue
        digest = sha256(current.encode())
        if digest != target.pristine_sha256 and not force:
            raise PatchError(
                f"{path} has sha256 {digest}, not the v0.35.0 file this patch was "
                "written against. Inspect the difference, then re-run with --force if "
                "the anchors still apply."
            )
        new = patched_source(target, current)
        verify_patched(target, new)
        pending.append((path, new))
    if not pending:
        return f"already applied ({len(TARGETS)} files)"
    for path, new in pending:
        shutil.copyfile(path, backup_path(path))
        path.write_text(new)
    return (
        f"applied {NUM_EDITS} edits across {len(TARGETS)} files under {root} "
        f"({len(pending)} written); backups end in {BACKUP_SUFFIX}"
    )


def check(root: Path) -> str:
    digests = []
    for target in TARGETS:
        path = root / target.path
        source = path.read_text()
        if not is_patched(source):
            raise PatchError(f"{path} is not patched")
        verify_patched(target, source)
        digests.append(f"{sha256(source.encode())}  {target.path}")
    return f"patched and consistent under {root}:\n" + "\n".join(digests)


def revert(root: Path) -> str:
    patched = [
        root / target.path
        for target in TARGETS
        if is_patched((root / target.path).read_text())
    ]
    if not patched:
        return "not patched; nothing to revert"
    for path in patched:
        if not backup_path(path).is_file():
            raise PatchError(
                f"{backup_path(path)} is missing; reinstall vLLM to restore the file"
            )
    for path in patched:
        shutil.copyfile(backup_path(path), path)
        backup_path(path).unlink()
    return f"reverted {len(patched)} files under {root}"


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
        print(f"patch_jit_warmup: ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"patch_jit_warmup: {message}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
