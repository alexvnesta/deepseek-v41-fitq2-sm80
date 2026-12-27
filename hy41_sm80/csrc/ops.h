// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 circuitbreaker77 (adapted from https://github.com/circuitbreaker77/vllm-fitq-a100)
#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <tuple>

namespace fitqk {

std::tuple<at::Tensor, at::Tensor> fp8_queries(
    at::Tensor q, at::Tensor weights, int64_t padded_heads, double weights_scale, double floor);

void fp8_keys(
    at::Tensor k, at::Tensor gain, at::Tensor bias, double eps,
    at::Tensor slots, at::Tensor cache, double floor);

std::tuple<at::Tensor, at::Tensor> fp8_rotated(at::Tensor q, double floor);

void fp8_pooled_keys(
    at::Tensor k, at::Tensor gate, at::Tensor bias,
    at::Tensor slots, at::Tensor ring_slots,
    at::Tensor cache, at::Tensor rings, double floor);

at::Tensor sparse_attention(
    at::Tensor q, at::Tensor rows, at::Tensor index,
    at::Tensor counts, at::Tensor sinks, double scale, int64_t values);

at::Tensor sparse_attention_split(
    at::Tensor q, at::Tensor rows, at::Tensor index,
    at::Tensor counts, at::Tensor sinks, double scale, int64_t values,
    int64_t splits, at::Tensor partial_o, at::Tensor partial_ref, at::Tensor partial_total);

}  // namespace fitqk
