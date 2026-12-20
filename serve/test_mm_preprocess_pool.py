# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""CPU tests for patch_mm_preprocess_pool.py. Run inside the serving image (no GPU):

  python3 -m pytest -q -p no:cacheprovider test_mm_preprocess_pool.py

The patch is applied to a temporary copy of the pristine vLLM 0.35.0
``mm_preprocess.py`` (the installed file, its ``.orig-mm-preprocess-pool`` backup if the
image is already patched, or ``$VLLM_ROOT``); the installed file is never modified.
The patched copy and the pristine file are then loaded as two modules, so every
comparison is against the code vLLM 0.35.0 ships, not against a re-implementation of it.
The modules import the real ``vllm`` package (CPU imports only).
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import io
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import overlay_patch
import patch_mm_preprocess_pool as pmp

THREADS_ENV = "VLLM_MEDIA_LOADING_THREAD_COUNT"
POOL_THREAD_PREFIX = "dsv41-image-preprocess"
FIELDS = {"patches", "vit_grid", "llm_grid", "types"}
# (width, height). The first twelve are the sizes of the upstream PR's own test.
IMAGE_SIZES = [
    (1700, 1890),  # downscaled
    (2480, 3508),
    (3508, 2480),
    (4000, 1000),
    (23, 2600),  # upscaled, narrow
    (1218, 1344),  # patch-grid aligned
    (1024, 768),
    (800, 600),
    (640, 480),
    (300, 200),  # upscaled
    (97, 131),
    (1, 1),
    (14, 14),  # one patch before the minimum-pixels upscale
    (1344, 1344),
    (5000, 30),  # very wide: a single row of tokens
    (333, 777),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pristine_file() -> Path | None:
    if os.environ.get("VLLM_ROOT"):
        root = Path(os.environ["VLLM_ROOT"])
    else:
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            return None
        root = Path(next(iter(spec.submodule_search_locations)))
    target = root / pmp.TARGET
    for candidate in (target, target.with_name(target.name + pmp.SUFFIX)):
        if candidate.is_file() and sha256(candidate) == pmp.PRISTINE_SHA256:
            return candidate
    return None


def pristine_copy(directory: Path) -> Path:
    """Copy the pristine file to ``directory/mm_preprocess.py`` (always a ``.py`` name)."""
    source = pristine_file()
    if source is None:
        pytest.skip("no pristine vLLM 0.35.0 mm_preprocess.py (install vllm or set VLLM_ROOT)")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / Path(pmp.TARGET).name
    shutil.copyfile(source, target)
    return target


def apply(root: Path, *extra: str) -> int:
    return overlay_patch.main(pmp.OVERLAY, [*extra, "--vllm-root", str(root)])


@pytest.fixture
def tree(tmp_path) -> Path:
    pristine_copy((tmp_path / "vllm" / pmp.TARGET).parent)
    return tmp_path / "vllm"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules(tmp_path_factory):
    """(patched, pristine) modules built from the same pristine file."""
    base = tmp_path_factory.mktemp("pool")
    root = base / "vllm"
    target = pristine_copy((root / pmp.TARGET).parent)
    assert apply(root, "--apply") == 0
    patched = load(target, "dsv41_mm_preprocess_patched")
    pristine = load(pristine_copy(base / "pristine"), "dsv41_mm_preprocess_pristine")
    yield patched, pristine
    if patched._image_pool is not None:
        patched._image_pool.shutdown()


@pytest.fixture
def pool_on(monkeypatch):
    monkeypatch.setenv(pmp.ENV_SWITCH, "1")
    monkeypatch.delenv(THREADS_ENV, raising=False)


def processor(module, normalize: bool = False, **overrides):
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    config = DeepseekV41Config()
    for name, value in overrides.items():
        assert hasattr(config, name)
        setattr(config, name, value)
    return module.DeepseekV4VLProcessor(config, do_rescale=normalize, do_normalize=normalize)


def noise_images(sizes=IMAGE_SIZES, seed: int = 0) -> list[Image.Image]:
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for w, h in sizes]


def record_threads(proc) -> list[str]:
    names: list[str] = []
    inner = proc.image_processor

    def wrapped(image, **kwargs):
        names.append(threading.current_thread().name)
        return inner(image, **kwargs)

    proc.image_processor = wrapped
    return names


def assert_same(actual, expected) -> None:
    assert set(actual.keys()) == set(expected.keys())
    for name in expected.keys():
        assert actual[name].dtype == expected[name].dtype, name
        assert actual[name].shape == expected[name].shape, name
        assert torch.equal(actual[name], expected[name]), name


# --- the patch script ------------------------------------------------------------------------


def test_target_is_the_file_the_patch_was_written_against(tree):
    assert sha256(tree / pmp.TARGET) == pmp.PRISTINE_SHA256


def test_apply_check_revert_round_trip(tree):
    target = tree / pmp.TARGET
    backup = target.with_name(target.name + pmp.SUFFIX)
    assert apply(tree, "--check") == 1
    assert apply(tree, "--apply") == 0
    patched = target.read_bytes()
    assert pmp.MARKER.encode() in patched and sha256(backup) == pmp.PRISTINE_SHA256
    assert apply(tree, "--apply") == 0  # idempotent
    assert target.read_bytes() == patched
    assert apply(tree, "--check") == 0
    assert apply(tree, "--revert") == 0
    assert sha256(target) == pmp.PRISTINE_SHA256 and not backup.exists()


def test_patch_is_the_three_upstream_hunks_plus_the_switch(tree):
    before = (tree / pmp.TARGET).read_text().splitlines()
    assert apply(tree, "--apply") == 0
    after = (tree / pmp.TARGET).read_text()
    assert len(pmp.PATCHES) == 1 and len(pmp.PATCHES[0].edits) == 3
    assert after.count(pmp.ENV_SWITCH) == 1 and after.count(pmp.MARKER) == 1
    assert "envs.VLLM_MEDIA_LOADING_THREAD_COUNT" in after
    assert "if isinstance(image, Image.Image):\n                    image.load()" in after
    # Nothing of the pristine file is lost except the five lines the hunks replace
    # (upstream: +61/-5; here 10 more lines for the switch).
    delta = [
        line
        for line in difflib.unified_diff(before, after.splitlines(), lineterm="", n=0)
        if line[:1] in "+-" and line[:3] not in ("+++", "---")
    ]
    assert sum(line[0] == "-" for line in delta) == 5, delta
    assert sum(line[0] == "+" for line in delta) == 71


def test_changed_anchor_fails_loudly(tree, capsys):
    target = tree / pmp.TARGET
    source = target.read_text()
    target.write_text(source.replace("for image in images or []:", "for image in images:"))
    assert apply(tree, "--apply") == 1
    assert "sha256" in capsys.readouterr().err
    assert apply(tree, "--apply", "--force") == 1
    assert "matched 0 times" in capsys.readouterr().err
    assert pmp.MARKER not in target.read_text()  # nothing was written


def test_thread_count_setting_exists_in_this_vllm():
    from vllm import envs

    assert isinstance(envs.VLLM_MEDIA_LOADING_THREAD_COUNT, int)
    assert "VLLM_MEDIA_LOADING_THREAD_COUNT" in envs.environment_variables


# --- behavior: pooled output equals the shipped serial code ---------------------------------


@pytest.mark.parametrize("normalize", [False, True], ids=["uint8", "bf16"])
@pytest.mark.parametrize("count", [1, 2, 4, 8, len(IMAGE_SIZES)])
def test_pool_output_equals_shipped_serial_output(pool_on, modules, normalize, count):
    patched, pristine = modules
    # Rotate through the sizes so every count mixes small, large and non-square images.
    images = noise_images((IMAGE_SIZES * 2)[count : 2 * count], seed=count)
    expected = processor(pristine, normalize)(images=images)
    proc = processor(patched, normalize)
    names = record_threads(proc)

    actual = proc(images=images)

    assert_same(actual, expected)
    assert set(actual.keys()) == FIELDS
    assert actual["patches"].dtype == (torch.bfloat16 if normalize else torch.uint8)
    assert len(actual["vit_grid"]) == len(actual["llm_grid"]) == count
    caller = threading.current_thread().name
    assert len(names) == count
    if count == 1:
        assert names == [caller]  # a single image never goes through the pool
    else:
        assert all(name.startswith(POOL_THREAD_PREFIX) for name in names)


def test_all_sizes_with_a_small_token_budget(pool_on, modules):
    patched, pristine = modules
    images = noise_images(seed=3)
    for budget in (64, 256):
        expected = processor(pristine, vision_max_n_token=budget)(images=images)
        assert_same(processor(patched, vision_max_n_token=budget)(images=images), expected)


def test_order_is_preserved_when_later_images_finish_first(pool_on, modules):
    patched, pristine = modules
    sizes = [(1344, 1344), (800, 600), (300, 200), (640, 480), (1024, 768), (97, 131)]
    images = noise_images(sizes, seed=5)
    expected = processor(pristine)(images=images)
    proc = processor(patched)
    inner = proc.image_processor
    finished: list[int] = []

    def slow_first(image, **kwargs):
        index = next(i for i, candidate in enumerate(images) if candidate is image)
        time.sleep(0.03 * (len(images) - index))  # the first image takes the longest
        result = inner(image, **kwargs)
        finished.append(index)
        return result

    proc.image_processor = slow_first
    actual = proc(images=images)
    assert finished != sorted(finished)  # they really completed out of order
    assert_same(actual, expected)
    # Row i of the grids belongs to image i.
    per_image = [processor(pristine)(images=[image]) for image in images]
    assert actual["vit_grid"].tolist() == [p["vit_grid"][0].tolist() for p in per_image]
    assert actual["llm_grid"].tolist() == [p["llm_grid"][0].tolist() for p in per_image]


def test_no_images_and_none(pool_on, modules):
    patched, pristine = modules
    for images in (None, []):
        assert dict(processor(patched)(images=images)) == dict(processor(pristine)(images=images))
        assert dict(processor(patched)(images=images)) == {}


def test_lazy_and_repeated_pil_images(pool_on, modules):
    patched, pristine = modules
    buf = io.BytesIO()
    noise_images([(1218, 1344)])[0].save(buf, "PNG")
    palette = io.BytesIO()
    noise_images([(640, 480)])[0].convert("P").save(palette, "PNG")
    for data in (buf.getvalue(), palette.getvalue()):
        expected = processor(pristine)(images=[Image.open(io.BytesIO(data))] * 8)
        lazy = Image.open(io.BytesIO(data))  # not decoded yet, the same object eight times
        assert_same(processor(patched)(images=[lazy] * 8), expected)


# --- behavior: when the serial loop runs ------------------------------------------------------


@pytest.mark.parametrize("switch", [None, "0", "", "true", "2"])
def test_switch_off_is_the_serial_loop(monkeypatch, tree, switch):
    # A fresh module: with the switch off no pool may ever be created.
    assert apply(tree, "--apply") == 0
    patched = load(tree / pmp.TARGET, "dsv41_mm_preprocess_off")
    if switch is None:
        monkeypatch.delenv(pmp.ENV_SWITCH, raising=False)
    else:
        monkeypatch.setenv(pmp.ENV_SWITCH, switch)
    monkeypatch.setenv(THREADS_ENV, "8")
    images = noise_images(IMAGE_SIZES[5:11])
    reference = load(pristine_copy(tree.parent / "pristine"), "dsv41_mm_preprocess_reference")
    expected = processor(reference)(images=images)
    proc = processor(patched)
    names = record_threads(proc)
    assert_same(proc(images=images), expected)
    assert names == [threading.current_thread().name] * len(images)
    assert patched._image_pool is None
    # As in vLLM 0.35.0, the images only need to be iterable.
    assert_same(processor(patched)(images=iter(images)), expected)
    assert patched._image_pool is None


def test_one_thread_or_one_image_is_serial(monkeypatch, pool_on, modules):
    patched, pristine = modules
    caller = threading.current_thread().name
    images = noise_images(IMAGE_SIZES[5:11])

    monkeypatch.setenv(THREADS_ENV, "1")
    assert patched._get_image_pool() is None
    proc = processor(patched)
    names = record_threads(proc)
    assert_same(proc(images=images), processor(pristine)(images=images))
    assert names == [caller] * len(images)

    monkeypatch.delenv(THREADS_ENV, raising=False)
    proc = processor(patched)
    names = record_threads(proc)
    assert_same(proc(images=images[:1]), processor(pristine)(images=images[:1]))
    assert names == [caller]


def test_pool_is_shared_bounded_and_dropped_after_fork(monkeypatch, tree):
    assert apply(tree, "--apply") == 0
    patched = load(tree / pmp.TARGET, "dsv41_mm_preprocess_sized")
    monkeypatch.setenv(pmp.ENV_SWITCH, "1")
    monkeypatch.setenv(THREADS_ENV, "3")
    pool = None
    try:
        proc = processor(patched)
        names = record_threads(proc)
        proc(images=noise_images([(300, 200)] * 12))
        pool = patched._image_pool
        assert pool is not None and pool._max_workers == 3
        assert 1 <= len(set(names)) <= 3 and len(names) == 12
        assert patched._get_image_pool() is pool  # one pool for every processor
        processor(patched)(images=noise_images([(97, 131)] * 4))
        assert patched._image_pool is pool
        patched._drop_image_pool_after_fork()  # what a forked child runs
        assert patched._image_pool is None and not patched._image_pool_lock.locked()
    finally:
        if pool is not None:
            pool.shutdown()


# --- behavior: exceptions ---------------------------------------------------------------------


class Boom(Exception):
    pass


@pytest.mark.parametrize("threads", ["1", "8"], ids=["serial", "pool"])
def test_exceptions_propagate_and_the_pool_stays_usable(monkeypatch, pool_on, modules, threads):
    patched, pristine = modules
    monkeypatch.setenv(THREADS_ENV, threads)
    good = noise_images(IMAGE_SIZES[6:10])

    # A truncated file fails when it is decoded (OSError), on either path.
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (9, 9, 9)).save(buf, "PNG")
    data = buf.getvalue()
    for module in (patched, pristine):
        images = list(good)
        images.insert(2, Image.open(io.BytesIO(data[: len(data) // 2])))
        with pytest.raises(OSError):
            processor(module)(images=images)

    # A mode Pillow cannot convert fails inside the transform (a worker thread, with the pool).
    for module in (patched, pristine):
        images = list(good)
        images.insert(2, Image.new("La", (300, 200)))
        with pytest.raises(ValueError):
            processor(module)(images=images)

    # Any exception type comes back unchanged, raised by the image that failed first in order.
    proc = processor(patched)
    inner = proc.image_processor

    def failing(image, **kwargs):
        index = next(i for i, candidate in enumerate(good) if candidate is image)
        if index in (1, 3):
            raise Boom(f"image {index}")
        return inner(image, **kwargs)

    proc.image_processor = failing
    with pytest.raises(Boom, match="image 1"):
        proc(images=good)

    assert_same(processor(patched)(images=good), processor(pristine)(images=good))
