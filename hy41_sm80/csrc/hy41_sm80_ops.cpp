// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Orchestrated Biosciences
// Portions adapted from circuitbreaker77/vllm-fitq-a100 (Apache-2.0, Copyright 2026 circuitbreaker77).
//
// PyTorch C++ extension bindings for `_hy41_sm80_C`:
//   - Registers ops under `torch.ops._hy41_sm80_C` (CUDA dispatch)
//   - Also exposes direct Python entrypoints on the `_hy41_sm80_C` module.
#include <ATen/ATen.h>
#include <torch/extension.h>
#include <torch/library.h>

#include "ops.h"

TORCH_LIBRARY(_hy41_sm80_C, m) {
  m.def("fp8_queries(Tensor q, Tensor weights, int padded_heads, float weights_scale, float floor) -> (Tensor, Tensor)");
  m.def("fp8_keys(Tensor k, Tensor gain, Tensor bias, float eps, Tensor slots, Tensor(a!) cache, float floor) -> ()");
  m.def("fp8_rotated(Tensor q, float floor) -> (Tensor, Tensor)");
  m.def("fp8_pooled_keys(Tensor k, Tensor gate, Tensor bias, Tensor slots, Tensor ring_slots, Tensor(a!) cache, Tensor(b!) rings, float floor) -> ()");
  m.def("sparse_attention(Tensor q, Tensor rows, Tensor index, Tensor counts, Tensor sinks, float scale, int values) -> Tensor");
  m.def("sparse_attention_split(Tensor q, Tensor rows, Tensor index, Tensor counts, Tensor sinks, float scale, int values, int splits, Tensor(a!) partial_o, Tensor(b!) partial_ref, Tensor(c!) partial_total) -> Tensor");
}

TORCH_LIBRARY_IMPL(_hy41_sm80_C, CUDA, m) {
  m.impl("fp8_queries", &fitqk::fp8_queries);
  m.impl("fp8_keys", &fitqk::fp8_keys);
  m.impl("fp8_rotated", &fitqk::fp8_rotated);
  m.impl("fp8_pooled_keys", &fitqk::fp8_pooled_keys);
  m.impl("sparse_attention", &fitqk::sparse_attention);
  m.impl("sparse_attention_split", &fitqk::sparse_attention_split);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.doc() = "Hy4.1-Flash SM80 sparse MLA & software E4M3 indexer ops (also registered under torch.ops._hy41_sm80_C)";
  mod.def("fp8_queries", &fitqk::fp8_queries, "SM80 software E4M3 indexer query quantization");
  mod.def("fp8_keys", &fitqk::fp8_keys, "SM80 software E4M3 indexer key layernorm + quantization");
  mod.def("fp8_rotated", &fitqk::fp8_rotated, "SM80 128-pt Hadamard + software E4M3 quantization");
  mod.def("fp8_pooled_keys", &fitqk::fp8_pooled_keys, "SM80 gated pooled indexer key quantization + ring update");
  mod.def("sparse_attention", &fitqk::sparse_attention, "SM80 sparse MLA online-softmax attention (K=512/576, V=512, H=16/32/64, optional sink)");
  mod.def("sparse_attention_split", &fitqk::sparse_attention_split, "SM80 split-K sparse MLA online-softmax attention for small batches (K=512/576, V=512, H=16/32/64, optional sink)");
}
