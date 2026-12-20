#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Orchestrated Biosciences
"""Per-image preprocessing pool for DeepSeek-V4.1 vision prompts, on vLLM 0.35.0.

Hand-anchored port of vllm-project/vllm#74236 (open on 2026-12-20, head 5656406f):
`DeepseekV4VLProcessor.__call__` transforms the images of one prompt on a shared, bounded
thread pool instead of one after the other. Pillow's resize and NumPy's patch packing
release the GIL, so a prompt with several images is preprocessed several times faster; a
prompt with one image is unchanged. The pool has `VLLM_MEDIA_LOADING_THREAD_COUNT` workers
(a vLLM 0.35.0 setting, default 8), results keep the order of the images, and an
exception in any image propagates to the caller exactly as before.

The upstream diff does not apply to 0.35.0 as it is (one context line names a
`to_pil_image` import that 0.35.0 does not have), so the three hunks are anchored here by
hand: the imports, the pool helpers after `load_image`, and the loop in `__call__`.

One addition to the upstream change: the pool is used only when
`VLLM_DSV41_MM_PREPROCESS_POOL=1`. Unset (the default), the images are transformed one by
one on the calling thread, in order, as vLLM 0.35.0 does. The serial path is also taken,
with the switch on, for a single image and when `VLLM_MEDIA_LOADING_THREAD_COUNT` is 1.

  python3 patch_mm_preprocess_pool.py --apply | --check | --revert [--vllm-root DIR]
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from overlay_patch import FilePatch, Overlay, PatchError, main  # noqa: E402

TARGET = "models/deepseek_v41/common/mm_preprocess.py"
# sha256 of the file inside vllm-dsv41-fitq:0.35.0-sm80-vo1-sw3 (unchanged from v0.35.0).
PRISTINE_SHA256 = "d2c80019edc7fa9a6d8ccbc0dfedc4b5b601e6010a8671ddf146cd27fa90bd3a"
MARKER = "# dsv41-mm-preprocess-pool: patched"
SUFFIX = ".orig-mm-preprocess-pool"
ENV_SWITCH = "VLLM_DSV41_MM_PREPROCESS_POOL"

PATCHES = [
    FilePatch(
        target=TARGET,
        pristine_sha256=PRISTINE_SHA256,
        marker=MARKER,
        backup_suffix=SUFFIX,
        edits=[
            (
                "imports",
                "import math\n"
                "from collections.abc import Mapping, Sequence\n"
                "from typing import Any\n"
                "\n"
                "import numpy as np\n"
                "import torch\n"
                "from PIL import Image, ImageOps\n"
                "from transformers import BatchFeature\n"
                "\n"
                "from vllm.config.multimodal import MultiModalDummyOptions\n",
                "import math\n"
                "import os\n"
                "import threading\n"
                "from collections.abc import Iterable, Mapping, Sequence\n"
                "from concurrent.futures import ThreadPoolExecutor\n"
                "from functools import partial\n"
                "from typing import Any\n"
                "\n"
                "import numpy as np\n"
                "import torch\n"
                "from PIL import Image, ImageOps\n"
                "from transformers import BatchFeature\n"
                "\n"
                f"from vllm import envs  {MARKER} (vllm-project/vllm#74236)\n"
                "from vllm.config.multimodal import MultiModalDummyOptions\n",
            ),
            (
                "pool helpers after load_image",
                "    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w\n"
                "\n"
                "\n"
                "def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:\n",
                "    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w\n"
                "\n"
                "\n"
                "# Multimodal prompts render on a single worker thread in BaseRenderer, so\n"
                "# transforming many images serially blocks every other multimodal request.\n"
                "# Pillow resize and NumPy patch packing release the GIL, so spreading one\n"
                "# prompt's per-image transforms across a bounded shared pool keeps latency\n"
                "# low without creating unbounded threads.\n"
                "_image_pool: ThreadPoolExecutor | None = None\n"
                "_image_pool_lock = threading.Lock()\n"
                "\n"
                "\n"
                "def _image_pool_enabled() -> bool:\n"
                '    """Not in the upstream change: the pool is opt-in on this stack."""\n'
                f'    return os.environ.get("{ENV_SWITCH}", "0").strip() == "1"\n'
                "\n"
                "\n"
                "def _get_image_pool() -> ThreadPoolExecutor | None:\n"
                '    """Shared pool for per-image transforms, or None to run serially."""\n'
                "    global _image_pool\n"
                "    max_workers = envs.VLLM_MEDIA_LOADING_THREAD_COUNT\n"
                "    if max_workers <= 1:\n"
                "        return None\n"
                "    with _image_pool_lock:\n"
                "        if _image_pool is None:\n"
                "            _image_pool = ThreadPoolExecutor(\n"
                "                max_workers=max_workers,\n"
                '                thread_name_prefix="dsv41-image-preprocess",\n'
                "            )\n"
                "        return _image_pool\n"
                "\n"
                "\n"
                "def _drop_image_pool_after_fork() -> None:\n"
                "    # Threads do not survive fork(); reset the pool and lock in child processes.\n"
                "    global _image_pool, _image_pool_lock\n"
                "    _image_pool = None\n"
                "    _image_pool_lock = threading.Lock()\n"
                "\n"
                "\n"
                'if hasattr(os, "register_at_fork"):\n'
                "    os.register_at_fork(after_in_child=_drop_image_pool_after_fork)\n"
                "\n"
                "\n"
                "def image_token_types(n_llm_h: int, n_llm_w: int) -> torch.Tensor:\n",
            ),
            (
                "per-image loop in DeepseekV4VLProcessor.__call__",
                "        for image in images or []:\n"
                "            patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = self.image_processor(\n"
                "                image, do_rescale=self.do_rescale, do_normalize=self.do_normalize\n"
                "            )\n",
                "        images = images or []\n"
                "        transform = partial(\n"
                "            self.image_processor,\n"
                "            do_rescale=self.do_rescale,\n"
                "            do_normalize=self.do_normalize,\n"
                "        )\n"
                "        # Switch off: no pool, and `images` is only iterated, as in vLLM 0.35.0.\n"
                "        pool = (\n"
                "            _get_image_pool()\n"
                "            if _image_pool_enabled() and len(images) > 1\n"
                "            else None\n"
                "        )\n"
                "        results: Iterable[tuple[torch.Tensor, int, int, int, int]]\n"
                "        if pool is None:\n"
                "            results = map(transform, images)\n"
                "        else:\n"
                "            # Pillow decodes lazily opened files and applies pending palettes\n"
                "            # in place on first use. Materialize PIL images once on the calling\n"
                "            # thread so worker threads only read them, even if an image object\n"
                "            # appears more than once in the prompt.\n"
                "            for image in images:\n"
                "                if isinstance(image, Image.Image):\n"
                "                    image.load()\n"
                "            results = pool.map(transform, images)\n"
                "        for patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w in results:\n",
            ),
        ],
    ),
]


def _verify(root: Path) -> None:
    """The patched module still parses and has the pieces the switch depends on."""
    source = (root / TARGET).read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    needed = {"_image_pool_enabled", "_get_image_pool", "_drop_image_pool_after_fork"}
    missing = needed - functions
    if missing:
        raise PatchError(f"{TARGET}: missing {', '.join(sorted(missing))} after patching")
    if source.count(f'"{ENV_SWITCH}"') != 1:
        raise PatchError(f"{TARGET}: the {ENV_SWITCH} switch is not read exactly once")


OVERLAY = Overlay(name="mm_preprocess_pool", patches=PATCHES, verify=_verify)

if __name__ == "__main__":
    sys.exit(main(OVERLAY))
