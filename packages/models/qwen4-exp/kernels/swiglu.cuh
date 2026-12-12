// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <math_constants.h>

namespace swiglu {

__device__ __forceinline__ float reciprocal(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Match the routed NVFP4 epilogue. Factor the gate multiplier into the
// exponential and the linear term, leaving the up multiplier for quantization.
__device__ __forceinline__ float product(float gate, float up, float gate_scale) {
  const float exponent = -gate * (gate_scale * CUDART_L2E_F);
  float exponential;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(exponent));
  const float sigmoid = reciprocal(1.f + exponential);
  return (up * gate_scale) * (gate * sigmoid);
}

// The up multiplier includes the reciprocal of the intermediate tensor scale.
// Both conversions round to nearest even. Zero-scale blocks encode as zeros.
__device__ __forceinline__ float block_scale(float maximum, float up_scale) {
  return (maximum * up_scale) * (1.f / 6.f);
}

__device__ __forceinline__ float normalize(float value, float scale, float up_scale) {
  return scale == 0.f ? 0.f : (value * reciprocal(scale)) * up_scale;
}

}  // namespace swiglu
