// SPDX-License-Identifier: Apache-2.0
//
// The routed experts' NVFP4 products (`fp4_smalln.cu`, `fp4_fused.cu`): native SM100
// block-scaled MMA kernels over the same NVFP4 tensors as prefill, launched on the stream of the
// call that runs them. Each returns the launch's error, `cudaSuccess` when it was enqueued.
//
// An expert's first product is `[2 · ED, 2560]` (its `ED` gate rows, then its `ED` up rows; `ED`
// is the rank's expert columns, `shape.h`), its rows padded to `EXPERT_ROWS`, its second `[2560,
// ED]` padded to `DOWN_K` columns; activations are NVFP4 with one E4M3 scale a 16
// elements and a global scale. `first_scales` is the experts' dequantization of the first
// product, `[514]` F32: entry `e < 512` is expert `e`'s weight scale times the input's global
// scale, entry 512 the global scale of the activation between the two products. A route's rows
// are the step's tokens (`route_rows[e · rows + i]`, the `i`-th token expert `e` serves) and its
// slots their `token · 10 + k` places (`route_slots`); `counts[e]` is expert `e`'s tokens and
// `counts[512]` the experts the step touches, listed in `active`.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "shape.h"

struct ExpertWeights {
    const uint8_t* up_gate;
    const uint8_t* up_gate_scales;
    const uint8_t* down;
    const uint8_t* down_scales;
};

/// Experts of the layer, and the entry of `first_scales` that holds the intermediate's global
/// scale.
constexpr int EXPERT_COUNT = 512;

/// Sets the function attributes the first split product and the fused products launch with, where
/// the device does not already hold them. Setting one waits for the device to drain, so the
/// sparse layer calls these before it launches any kernel of a call (`set_attributes` in
/// `sparse_layer.cu`), and the launches below only rely on them.
cudaError_t qsa_first_split_attributes();
cudaError_t qsa_expert_fused_attributes();

/// The first product of a step of four tokens, split over K into two FP32 partial sums,
/// `partial` `[groups, 2, rows, EXPERT_ROWS]`, in the gate and up row order.
cudaError_t qsa_first_split_partials(const uint8_t* a, const uint8_t* sfa, ExpertWeights weights,
    const int* counts, const int* active, int groups, const int* route_rows, int rows, float* partial, cudaStream_t stream);

/// The second product of a step of four tokens from the first product's partial sums: the
/// activation `silu(gate) · up` quantized in the kernel, `out` `[rows · 10, 2560]` FP32 by slot.
cudaError_t qsa_down_from_partials(const float* partials, ExpertWeights weights, const int* counts,
    const int* active, const float* first_scales, int groups, const int* route_slots, int rows,
    float* out, cudaStream_t stream);

/// Both products of any step with more than four tokens in one kernel, `out` `[rows · 10, 2560]`
/// FP32 by slot.
cudaError_t qsa_expert_fused(const uint8_t* a, const uint8_t* sfa, ExpertWeights weights,
    const int* counts, const int* active, const float* first_scales,
    int groups, const int* route_rows, const int* route_slots, int rows, float* out,
    cudaStream_t stream);
