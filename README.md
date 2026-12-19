# fitq-c-dsv41

Clean-room `_fitq_C.so` for serving `Modcall/DeepSeek-V4.1-Flash-1214-UNCENSORED-F2-FITQ-t3` with
[ToyBox456/vllm-dsv41-fitq](https://github.com/ToyBox456/vllm-dsv41-fitq) on sm_80, written from the FITQ spec
(Morrowmake/fitq `FORMAT.md`, CC BY 4.0). Implements `fitq_code_id`, `fitq_moe_workspace_size`, `fitq_moe_fused`.

- v1: correctness-first fused decode + fp32 CUDA-core GEMM, deterministic, CUDA-graph safe. Speed is NOT Modcall's.
- `ref/fitq_ref.py`: NumPy oracle (decode §6, rotation §7, vLLM swiglu-limit).
- `tests/test_spec_vector.py`: bit-exact vs FORMAT.md §6.8 t3 vector (PASS).
- `tests/check_vs_official.py`: decoded expert vs official 1214 MXFP4 (L2: cos 0.985; L36: cos 0.988).
- `tests/test_kernel_gpu.py`: kernel vs oracle, TP=2 both ranks, hybrid layer, determinism, CUDA graphs, timing.
- `tools/build.py`: build inside `vllm/vllm-openai:v0.35.0` (C++20, CUDA 13.2, torch 2.14).
