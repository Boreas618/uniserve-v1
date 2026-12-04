// SPDX-License-Identifier: Apache-2.0
//
// Native Blackwell/Hopper PDL CUDA kernel for 1-D rotary cosine/sine factor tables
// (`BuiltinRotary` and 1-D `BuiltinRotaryFactors`).
//
// Computes `cos[t, p] = cosf(float(positions[t]) * frequencies[p]) * scale` and
// `sin[t, p] = sinf(float(positions[t]) * frequencies[p]) * scale` using a single FP32
// range-reduced `sincosf` call per element (matching CUDA libdevice full-range precision).
//
// `positions` and `frequencies` are read strictly after `griddepcontrol.wait` with ordinary
// coherent loads (no `__restrict__`) so step-produced positions are always observed coherently.
//
// Grid: `(ceil(total / 128), 1, 1)`, Block: `128` threads (4 warps).

#include <cuda_runtime.h>

#include <cstdint>

namespace {

template <typename PosT>
__device__ __forceinline__ void rotary_1d_f32_impl(
    const PosT* positions,
    const float* frequencies,
    float* __restrict__ cosine,
    float* __restrict__ sine,
    int64_t total,
    int32_t columns,
    float scale) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * 128LL + static_cast<int64_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  if (idx < total) {
    const int64_t col_stride = static_cast<int64_t>(columns);
    const int64_t token = idx / col_stride;
    const int32_t col = static_cast<int32_t>(idx - token * col_stride);
    const float pos = static_cast<float>(positions[token]);
    const float freq = frequencies[col];
    float s;
    float c;
    sincosf(pos * freq, &s, &c);
    cosine[idx] = c * scale;
    sine[idx] = s * scale;
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) hlse_rotary_1d_f32_i32(
    const int32_t* positions,
    const float* frequencies,
    float* __restrict__ cosine,
    float* __restrict__ sine,
    int64_t total,
    int32_t columns,
    float scale) {
  rotary_1d_f32_impl<int32_t>(positions, frequencies, cosine, sine, total, columns, scale);
}

extern "C" __global__ void __launch_bounds__(128) hlse_rotary_1d_f32_i64(
    const int64_t* positions,
    const float* frequencies,
    float* __restrict__ cosine,
    float* __restrict__ sine,
    int64_t total,
    int32_t columns,
    float scale) {
  rotary_1d_f32_impl<int64_t>(positions, frequencies, cosine, sine, total, columns, scale);
}

extern "C" __global__ void __launch_bounds__(128) hlse_rotary_1d_f32_u32(
    const uint32_t* positions,
    const float* frequencies,
    float* __restrict__ cosine,
    float* __restrict__ sine,
    int64_t total,
    int32_t columns,
    float scale) {
  rotary_1d_f32_impl<uint32_t>(positions, frequencies, cosine, sine, total, columns, scale);
}
