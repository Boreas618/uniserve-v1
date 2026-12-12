// SPDX-License-Identifier: Apache-2.0
//
// Only the tensor and input scales need to be combined at load time.

#pragma once

namespace qsa {

/// The routed experts' output scales as `k_expert` reads them (`gdn/experts.cuh`): `first[2e]`
/// and `first[2e + 1]` expert `e`'s gate and up rows' weight scales times the input's global
/// scale (the first product's output scales), then `first[1024] = input` and `first[1025] =
/// intermediate`, the two activations' global scales; `second[e] = second_global[e] ·
/// intermediate`, the second product's output scale.
__global__ void expert_scales_kernel(const float* first_global, const float* second_global,
    const float* input, const float* intermediate, float* first, float* second) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    float a = *input, b = *intermediate;
    if (e < EXPERTS) {
        // first_global follows Nvfp4FusedMoe's [up_proj, gate_proj] order: row 1 is gate_proj.
        first[2 * e] = first_global[EXPERTS + e] * a;
        first[2 * e + 1] = first_global[e] * a;
        second[e] = second_global[e] * b;
    }
    if (e == 0) {
        first[2 * EXPERTS] = a;
        first[2 * EXPERTS + 1] = b;
    }
}

}  // namespace qsa
