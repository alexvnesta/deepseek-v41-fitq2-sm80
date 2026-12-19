#!/usr/bin/env python3
"""Print size / SHA-256 / registered ops of the extension named by VLLM_DSV41_FITQ_EXT (provenance for hand-off)."""
import hashlib
import os
from pathlib import Path

import torch

p = Path(os.environ["VLLM_DSV41_FITQ_EXT"])
print(f"{p.name}: {p.stat().st_size} bytes sha256={hashlib.sha256(p.read_bytes()).hexdigest()}")
torch.ops.load_library(str(p))
ops = ("fitq_code_id", "fitq_moe_workspace_size", "fitq_moe_fused", "fitq_debug_decode", "fitq_moe_debug_knob")
print("ops:", ", ".join(o for o in ops if hasattr(torch.ops._fitq_C, o)))
print("torch", torch.__version__, "cuda", torch.version.cuda)
