# fitq-c-dsv41

Clean-room, Apache-2.0 `_fitq_C.so` for serving `Modcall/DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3` with
unmodified [ToyBox456/vllm-dsv41-fitq](https://github.com/ToyBox456/vllm-dsv41-fitq) on sm_80 (A100), written from the
FITQ 1.0 spec (Morrowmake/fitq `FORMAT.md`, CC BY 4.0). Ops: `fitq_code_id`, `fitq_moe_workspace_size`,
`fitq_moe_fused` (plus `fitq_debug_decode`, `fitq_moe_debug_knob`, `fitq_moe_debug_layout` for tests and profiling).

## Kernels (v3)

- **Fast path** (`csrc/fitq_fast.cu`; t2 / t2p5 / t3 layers): prep (route, rot_in, A8) -> gate_up GEMM -> A8 of the
  SwiGLU activation -> down GEMM -> top-k combine. The GEMMs stage raw 16x16 tiles with `cp.async` into a
  shared-memory ring, decode them in registers and feed `mma.m16n8k32` (u8 x s8) directly; persistent CTAs, 2 per SM.
- **General path** (`csrc/fitq_moe.cu`; t3p5 / t4 / t5 / t6 and per-expert mixed codes, or `FITQ_KERNEL=v2`): one step
  decoder for all seven codes (`csrc/fitq_codec.h`), same A8 integer form and the same combine.
- Arithmetic follows FORMAT.md 9.2 / 9.3 exactly (fp32 order, round-to-nearest-even, exact integer centre removal);
  no `--use_fast_math`. Deterministic and CUDA-graph safe.
- Workspace at `max_rows=2048, E=312`: 81.7 MiB (down GEMM + combine run in output-row passes above 64 MiB).

## Layout

- `ref/fitq_ref.py`: NumPy oracle for all seven codes (decode 6, rotation 7, vLLM swiglu-limit).
- `tests/test_fitq_conformance.py`: 6.8 vectors, GPU decode op, fused kernel vs fp64 A8 oracle (uniform / mixed codes,
  rot sweeps, null sign pointers, multi-pass bit identity, determinism, graph replay).
- `tests/bench_hillclimb.py` + `tools/eval_candidate.sh <label>`: build, accuracy gate and timing on GPU 0.
- `tests/bench_stages.py`: per-stage marginal cost and knob sweeps (short windows; the GPU power-throttles under
  sustained load). `tests/xcheck_paths.py`: fast vs general path on real layers.
- `tests/bench_waves.py`: decode GEMM occupancy (registers, shared memory, CTAs per SM), time and achieved GB/s
  against the number of distinct cold experts, knob sweeps, and `--save` / `--compare` for bit parity between two
  builds. `FITQ_DECODE_CTAS=3` selects decode kernels compiled for 3 CTAs per SM (default 2; measured, not adopted:
  `OVERNIGHT_OPT_RESULTS.md` section 3.3).
- `tests/test_spec_vector.py`, `tests/check_vs_official.py`, `tests/test_kernel_gpu.py`: earlier v1 checks.
- `tools/build.py`: build inside the vLLM 0.35.0 image (C++20, CUDA 13.2, torch 2.14).
  `tools/remote_py.sh <label> <script>`: 60 s one-off on GPU 0. `tools/artifact_info.py`: size / SHA-256 of a build.
