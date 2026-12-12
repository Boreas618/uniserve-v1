// SPDX-License-Identifier: Apache-2.0
//
// Only the tensor and input scales need to be combined at load time.

#pragma once

namespace qsa {

/// The experts' dequantization scales: `first[e] = first_global[e] · input`, `first[512] =
/// intermediate`, `first[513] = input`; `second[e] = second_global[e] · intermediate`.
__global__ void expert_scales_kernel(const float* first_global, const float* second_global,
    const float* input, const float* intermediate, float* first, float* second) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    float a = *input, b = *intermediate;
    if (e < EXPERTS) {
        // first_global follows Nvfp4FusedMoe's [up_proj, gate_proj] order: row 1 is gate_proj.
        first[e] = first_global[EXPERTS + e] * a;
        second[e] = second_global[e] * b;
    }
    if (e == 0) {
        first[INTERMEDIATE_GLOBAL] = b;
        first[INPUT_GLOBAL] = a;
    }
}

}  // namespace qsa
