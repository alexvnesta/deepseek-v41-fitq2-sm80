// SPDX-License-Identifier: Apache-2.0
// _fitq_C: FITQ 1.0 (all seven code types) routed-expert MoE for DeepSeek-V4.1 on vLLM (sm_80).
//
// Clean-room implementation of the op interface used by ToyBox456/vllm-dsv41-fitq
// (patches/dsv41_fitq_moe.py), written from the FITQ spec (Morrowmake/fitq FORMAT.md):
//   torch.ops._fitq_C.fitq_code_id(str) -> int
//   torch.ops._fitq_C.fitq_moe_workspace_size(max_rows, hidden, inter, topk, local_experts) -> int (int32 words)
//   torch.ops._fitq_C.fitq_moe_fused(x, topk_ids, topk_w, ptrs, meta, units, expert_map, shared_gu_sign,
//                                    gu_rot_in, inter, swiglu_limit, out, ws, gu_code_id, dn_code_id) -> ()
#include <torch/extension.h>
#include <torch/library.h>

#include <string>
#include <vector>

int64_t fitq_code_id(std::string code) {
  if (code == "t2") return 0;
  if (code == "t2p5") return 1;
  if (code == "t3") return 2;
  if (code == "t3p5") return 3;
  if (code == "t4") return 4;
  if (code == "t5") return 5;
  if (code == "t6") return 6;
  TORCH_CHECK(false, "_fitq_C: unknown FITQ code type '", code, "'");
}

int64_t fitq_moe_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter, int64_t topk,
                                int64_t local_experts);

int64_t fitq_moe_debug_knob(int64_t idx, int64_t value);

std::vector<int64_t> fitq_moe_debug_layout(int64_t rows, int64_t hidden, int64_t inter, int64_t topk,
                                           int64_t local_experts);

at::Tensor fitq_debug_decode(const at::Tensor& words, int64_t code_id);

void fitq_moe_fused(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
                    const at::Tensor& ptrs, const at::Tensor& meta, const at::Tensor& units,
                    const at::Tensor& expert_map, const at::Tensor& shared_gu_sign, int64_t gu_rot_in,
                    int64_t inter, double swiglu_limit, at::Tensor& out, at::Tensor& ws, int64_t gu_code_id,
                    int64_t dn_code_id);

TORCH_LIBRARY(_fitq_C, m) {
  m.def("fitq_code_id(str code) -> int", &fitq_code_id);
  m.def("fitq_moe_workspace_size(int max_rows, int hidden, int inter, int topk, int local_experts) -> int",
        &fitq_moe_workspace_size);
  m.def("fitq_moe_debug_knob(int idx, int value) -> int", &fitq_moe_debug_knob);
  m.def("fitq_moe_debug_layout(int rows, int hidden, int inter, int topk, int local_experts) -> int[]",
        &fitq_moe_debug_layout);
  m.def("fitq_debug_decode(Tensor words, int code_id) -> Tensor", &fitq_debug_decode);
  m.def(
      "fitq_moe_fused(Tensor x, Tensor topk_ids, Tensor topk_w, Tensor ptrs, Tensor meta, Tensor units, "
      "Tensor expert_map, Tensor shared_gu_sign, int gu_rot_in, int inter, float swiglu_limit, "
      "Tensor(a!) out, Tensor(b!) ws, int gu_code_id, int dn_code_id) -> ()");
}

TORCH_LIBRARY_IMPL(_fitq_C, CUDA, m) { m.impl("fitq_moe_fused", &fitq_moe_fused); }

// importlib.util.spec_from_file_location("_fitq_C", ...) needs a Python module init symbol.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) { mod.doc() = "FITQ 1.0 MoE ops (registered under torch.ops._fitq_C)"; }
