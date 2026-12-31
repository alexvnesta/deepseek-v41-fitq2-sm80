// SPDX-License-Identifier: Apache-2.0
// _fitq2_C: FITQ 2.0 (15-code fq0p5..fq6 + plain8, input_major tiles, block-128 A8) linear & MoE ops for sm_80.
#include "fitq2_codec.h"

#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <string>

int64_t fitq2_code_id(std::string code) {
  if (code == "fq0p5") return 0;
  if (code == "fq0p75") return 1;
  if (code == "fq1") return 2;
  if (code == "fq1p25") return 3;
  if (code == "fq1p5") return 4;
  if (code == "fq1p75") return 5;
  if (code == "fq2") return 6;
  if (code == "fq2p5") return 7;
  if (code == "fq3") return 8;
  if (code == "fq3p5") return 9;
  if (code == "fq4") return 10;
  if (code == "fq4p5") return 11;
  if (code == "fq5") return 12;
  if (code == "fq5p5") return 13;
  if (code == "fq6") return 14;
  if (code == "plain8") return 15;
  TORCH_CHECK(false, "_fitq2_C: unknown or illegal FITQ 2.0 code '", code, "'");
}

int64_t fitq2_code_words(int64_t code_id) {
  if (code_id < 0 || code_id >= fitq2::kNumCodes) return 0;
  return static_cast<int64_t>(fitq2::code_words(static_cast<int>(code_id)));
}

at::Tensor fitq2_debug_decode(const at::Tensor& words, int64_t code_id);

void fitq2_linear_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                     const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                     int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out);

int64_t fitq2_moe_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter, int64_t topk,
                                 int64_t local_experts, int64_t a8_block_size);

int64_t fitq2_moe_debug_knob(int64_t idx, int64_t value);

void fitq2_moe_fused(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
                     const at::Tensor& gu_streams, const at::Tensor& dn_streams, const at::Tensor& gu_srow,
                     const at::Tensor& dn_srow, const at::Tensor& gu_out_signs, const at::Tensor& dn_out_signs,
                     const at::Tensor& gu_sign_in, const at::Tensor& dn_sign_in, const at::Tensor& expert_meta,
                     const at::Tensor& expert_map, int64_t gu_rot_in, int64_t gu_rot_out, int64_t dn_rot_in,
                     int64_t dn_rot_out, int64_t a8_block_size, int64_t inter, double swiglu_limit, at::Tensor& out,
                     at::Tensor& ws, int64_t max_w);

#ifndef FITQ2_GENERAL_ONLY
int64_t fitq2_grouped_woa_workspace_size(int64_t max_rows, int64_t groups, int64_t n_group, int64_t k);

void fitq2_grouped_woa_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                          const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                          int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out,
                          at::Tensor& ws);

int64_t fitq2_shared_mlp_workspace_size(int64_t max_rows, int64_t hidden, int64_t inter);

void fitq2_shared_mlp_a8(const at::Tensor& x, const at::Tensor& gu_streams, const at::Tensor& gu_srow,
                         const at::Tensor& gu_sign_in, const at::Tensor& gu_out_signs, const at::Tensor& dn_streams,
                         const at::Tensor& dn_srow, const at::Tensor& dn_sign_in, const at::Tensor& dn_out_signs,
                         int64_t gu_code_id, int64_t dn_code_id, int64_t gu_rot_in, int64_t gu_rot_out,
                         int64_t dn_rot_in, int64_t dn_rot_out, int64_t a8_block_size, double gu_unit,
                         double gu_centre, double dn_unit, double dn_centre, double swiglu_limit, at::Tensor& out,
                         at::Tensor& ws);

void fitq2_linear_prefill_a8(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                             const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                             int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out);

void fitq2_moe_prefill_a8(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
                          const at::Tensor& gu_streams, const at::Tensor& dn_streams, const at::Tensor& gu_srow,
                          const at::Tensor& dn_srow, const at::Tensor& gu_out_signs, const at::Tensor& dn_out_signs,
                          const at::Tensor& gu_sign_in, const at::Tensor& dn_sign_in, const at::Tensor& expert_meta,
                          const at::Tensor& expert_map, int64_t gu_rot_in, int64_t gu_rot_out, int64_t dn_rot_in,
                          int64_t dn_rot_out, int64_t a8_block_size, int64_t inter, double swiglu_limit,
                          at::Tensor& out, at::Tensor& ws, int64_t max_w);

void fitq2_fused_dual_plain8_a8(const at::Tensor& x, const at::Tensor& streams_a, const at::Tensor& s_row_a,
                                const at::Tensor& sign_in_a, const at::Tensor& out_signs_a, int64_t rot_in_a,
                                int64_t rot_out_a, double unit_a, double centre_a, const at::Tensor& streams_b,
                                const at::Tensor& s_row_b, const at::Tensor& sign_in_b, const at::Tensor& out_signs_b,
                                int64_t rot_in_b, int64_t rot_out_b, double unit_b, double centre_b,
                                int64_t a8_block_size, at::Tensor& out);

void fitq2_repack_moe_stage_major(at::Tensor& gu_streams, at::Tensor& dn_streams, const at::Tensor& expert_meta,
                                  int64_t hidden, int64_t inter);

int64_t fitq2_moe_waved_kernel_info(bool gu, bool decode, int64_t ctas, int64_t what, int64_t max_w, int64_t layout,
                                    int64_t code_family);

void fitq2_moe_fused_ex(const at::Tensor& x, const at::Tensor& topk_ids, const at::Tensor& topk_w,
                        const at::Tensor& gu_streams, const at::Tensor& dn_streams, const at::Tensor& gu_srow,
                        const at::Tensor& dn_srow, const at::Tensor& gu_out_signs, const at::Tensor& dn_out_signs,
                        const at::Tensor& gu_sign_in, const at::Tensor& dn_sign_in, const at::Tensor& expert_meta,
                        const at::Tensor& expert_map, int64_t gu_rot_in, int64_t gu_rot_out, int64_t dn_rot_in,
                        int64_t dn_rot_out, int64_t a8_block_size, int64_t inter, double swiglu_limit, at::Tensor& out,
                        at::Tensor& ws, int64_t max_w, int64_t layout, int64_t code_family);

void fitq2_repack_linear_stage_major(at::Tensor& streams, int64_t code_id, int64_t n, int64_t k, int64_t groups);

void fitq2_linear_a8_ex(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                        const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                        int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out,
                        int64_t layout);

void fitq2_grouped_woa_a8_ex(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                             const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id, int64_t rot_in,
                             int64_t rot_out, int64_t a8_block_size, double unit, double centre, at::Tensor& out,
                             at::Tensor& ws, int64_t layout);

void fitq2_linear_prefill_a8_ex(const at::Tensor& x, const at::Tensor& streams, const at::Tensor& s_row,
                                const at::Tensor& sign_in, const at::Tensor& out_signs, int64_t code_id,
                                int64_t rot_in, int64_t rot_out, int64_t a8_block_size, double unit, double centre,
                                at::Tensor& out, int64_t layout);
#endif

TORCH_LIBRARY(_fitq2_C, m) {
  m.def("fitq2_code_id(str code) -> int", &fitq2_code_id);
  m.def("fitq2_code_words(int code_id) -> int", &fitq2_code_words);
  m.def("fitq2_debug_decode(Tensor words, int code_id) -> Tensor", &fitq2_debug_decode);
  m.def(
      "fitq2_linear_a8(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, Tensor(a!) out) -> ()");
  m.def(
      "fitq2_moe_workspace_size(int max_rows, int hidden, int inter, int topk, int local_experts, "
      "int a8_block_size) -> int",
      &fitq2_moe_workspace_size);
  m.def("fitq2_moe_debug_knob(int idx, int value) -> int", &fitq2_moe_debug_knob);
  m.def(
      "fitq2_moe_fused(Tensor x, Tensor topk_ids, Tensor topk_w, Tensor gu_streams, Tensor dn_streams, "
      "Tensor gu_srow, Tensor dn_srow, Tensor gu_out_signs, Tensor dn_out_signs, Tensor gu_sign_in, "
      "Tensor dn_sign_in, Tensor expert_meta, Tensor expert_map, int gu_rot_in, int gu_rot_out, "
      "int dn_rot_in, int dn_rot_out, int a8_block_size, int inter, float swiglu_limit, "
      "Tensor(a!) out, Tensor(b!) ws, int max_w=0) -> ()");
#ifndef FITQ2_GENERAL_ONLY
  m.def(
      "fitq2_grouped_woa_workspace_size(int max_rows, int groups, int n_group, int k) -> int",
      &fitq2_grouped_woa_workspace_size);
  m.def(
      "fitq2_grouped_woa_a8(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, "
      "Tensor(a!) out, Tensor(b!) ws) -> ()");
  m.def(
      "fitq2_shared_mlp_workspace_size(int max_rows, int hidden, int inter) -> int",
      &fitq2_shared_mlp_workspace_size);
  m.def(
      "fitq2_shared_mlp_a8(Tensor x, Tensor gu_streams, Tensor gu_srow, Tensor gu_sign_in, Tensor gu_out_signs, "
      "Tensor dn_streams, Tensor dn_srow, Tensor dn_sign_in, Tensor dn_out_signs, "
      "int gu_code_id, int dn_code_id, int gu_rot_in, int gu_rot_out, int dn_rot_in, int dn_rot_out, "
      "int a8_block_size, float gu_unit, float gu_centre, float dn_unit, float dn_centre, "
      "float swiglu_limit, Tensor(a!) out, Tensor(b!) ws) -> ()");
  m.def(
      "fitq2_linear_prefill_a8(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, Tensor(a!) out) -> ()");
  m.def(
      "fitq2_moe_prefill_a8(Tensor x, Tensor topk_ids, Tensor topk_w, Tensor gu_streams, Tensor dn_streams, "
      "Tensor gu_srow, Tensor dn_srow, Tensor gu_out_signs, Tensor dn_out_signs, Tensor gu_sign_in, "
      "Tensor dn_sign_in, Tensor expert_meta, Tensor expert_map, int gu_rot_in, int gu_rot_out, "
      "int dn_rot_in, int dn_rot_out, int a8_block_size, int inter, float swiglu_limit, "
      "Tensor(a!) out, Tensor(b!) ws, int max_w=0) -> ()");
  m.def(
      "fitq2_fused_dual_plain8_a8(Tensor x, Tensor streams_a, Tensor s_row_a, Tensor sign_in_a, Tensor out_signs_a, "
      "int rot_in_a, int rot_out_a, float unit_a, float centre_a, Tensor streams_b, Tensor s_row_b, "
      "Tensor sign_in_b, Tensor out_signs_b, int rot_in_b, int rot_out_b, float unit_b, float centre_b, "
      "int a8_block_size, Tensor(a!) out) -> ()");
  m.def(
      "fitq2_repack_moe_stage_major(Tensor(a!) gu_streams, Tensor(b!) dn_streams, Tensor expert_meta, "
      "int hidden, int inter) -> ()");
  m.def(
      "fitq2_moe_waved_kernel_info(bool gu, bool decode, int ctas, int what, int max_w=48, int layout=0, "
      "int code_family=0) -> int",
      &fitq2_moe_waved_kernel_info);
  m.def(
      "fitq2_moe_fused_ex(Tensor x, Tensor topk_ids, Tensor topk_w, Tensor gu_streams, Tensor dn_streams, "
      "Tensor gu_srow, Tensor dn_srow, Tensor gu_out_signs, Tensor dn_out_signs, Tensor gu_sign_in, "
      "Tensor dn_sign_in, Tensor expert_meta, Tensor expert_map, int gu_rot_in, int gu_rot_out, "
      "int dn_rot_in, int dn_rot_out, int a8_block_size, int inter, float swiglu_limit, "
      "Tensor(a!) out, Tensor(b!) ws, int max_w=0, int layout=0, int code_family=0) -> ()");
  m.def(
      "fitq2_repack_linear_stage_major(Tensor(a!) streams, int code_id, int n, int k, int groups=1) -> ()");
  m.def(
      "fitq2_linear_a8_ex(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, "
      "Tensor(a!) out, int layout=0) -> ()");
  m.def(
      "fitq2_grouped_woa_a8_ex(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, "
      "Tensor(a!) out, Tensor(b!) ws, int layout=0) -> ()");
  m.def(
      "fitq2_linear_prefill_a8_ex(Tensor x, Tensor streams, Tensor s_row, Tensor sign_in, Tensor out_signs, "
      "int code_id, int rot_in, int rot_out, int a8_block_size, float unit, float centre, "
      "Tensor(a!) out, int layout=0) -> ()");
#endif
}

TORCH_LIBRARY_IMPL(_fitq2_C, CUDA, m) {
  m.impl("fitq2_linear_a8", &fitq2_linear_a8);
  m.impl("fitq2_moe_fused", &fitq2_moe_fused);
#ifndef FITQ2_GENERAL_ONLY
  m.impl("fitq2_grouped_woa_a8", &fitq2_grouped_woa_a8);
  m.impl("fitq2_shared_mlp_a8", &fitq2_shared_mlp_a8);
  m.impl("fitq2_linear_prefill_a8", &fitq2_linear_prefill_a8);
  m.impl("fitq2_moe_prefill_a8", &fitq2_moe_prefill_a8);
  m.impl("fitq2_fused_dual_plain8_a8", &fitq2_fused_dual_plain8_a8);
  m.impl("fitq2_repack_moe_stage_major", &fitq2_repack_moe_stage_major);
  m.impl("fitq2_moe_fused_ex", &fitq2_moe_fused_ex);
  m.impl("fitq2_repack_linear_stage_major", &fitq2_repack_linear_stage_major);
  m.impl("fitq2_linear_a8_ex", &fitq2_linear_a8_ex);
  m.impl("fitq2_grouped_woa_a8_ex", &fitq2_grouped_woa_a8_ex);
  m.impl("fitq2_linear_prefill_a8_ex", &fitq2_linear_prefill_a8_ex);
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.doc() = "FITQ 2.0 linear & MoE ops (registered under torch.ops._fitq2_C)";
}
