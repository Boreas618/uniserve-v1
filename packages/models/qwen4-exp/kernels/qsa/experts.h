// SPDX-License-Identifier: Apache-2.0
//
// The sparse layer's routed experts (`experts.cu`): the gated delta layer's routed expert kernel
// (`k_expert`, `gdn/experts.cuh`) on a step of the sparse layer, launched on the stream of the
// call that runs it. Both layers hold their experts' NVFP4 values and block scales in the same
// layout and hand a step to the kernel in the same form (`route_choice`): the sparse layer's
// routing writes the routes, the quantized input and the counts, this launches the products, and
// the layer's combine sums the routed slots.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

/// A step's routed experts: the experts' matrices and output scales, the step's routes and
/// quantized input, and where the products go.
struct RoutedExperts {
    /// The experts' NVFP4 values and E4M3 block scales of both products.
    const uint8_t* up_gate;
    const uint8_t* up_gate_scales;
    const uint8_t* down;
    const uint8_t* down_scales;
    /// `[512, 2]` the first product's output scales of each expert's gate and up rows, then the
    /// input's and the intermediate's global scales; `[512]` the second product's.
    const float* first_scales;
    const float* second_scales;
    /// The tokens of each expert, then the experts' job counter, `[512 + 1]`, zero at the step's
    /// start but for the routing's counts; each expert's tokens `[512, 256]`; each choice's
    /// expert, weight times output scale and first output scales, `[rows · 10]`.
    uint32_t* counts;
    const uint2* lists;
    const int32_t* choice_experts;
    const float* choice_weights;
    const float2* choice_scales;
    /// `[rows, 1440]`: a row's 1280 bytes of E2M1 codes, then its 160 E4M3 block scales.
    const uint8_t* quantized;
    /// `[rows · 10 · routed_parts(rows), 2560]` F32: each choice's product, weighted, a slot a
    /// choice and part.
    float* routed;
    int rows;
    int multiprocessors;
};

/// The slots each choice of a step of `rows` rows takes in the routed outputs: up to 16 rows an
/// expert's parts run apart (every pair of a token and a choice its own work), so each part has
/// its slot; past that a choice's parts add up in one.
int routed_parts(int rows);

/// Sets the function attributes the routed experts launch with where the device does not already
/// hold them. Setting one waits for the device to drain, so the sparse layer calls this before it
/// launches any kernel of a call (`attributes_on_device` in `sparse_layer.cu`), and the launch
/// below only relies on it.
cudaError_t routed_experts_attributes();

/// Launches the routed experts of a step with programmatic dependence on the stream's previous
/// kernel (the routing); returns the launch's error, `cudaSuccess` when it was enqueued.
cudaError_t routed_experts(const RoutedExperts& step, cudaStream_t stream);
