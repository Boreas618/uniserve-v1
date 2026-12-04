// SPDX-License-Identifier: Apache-2.0
//
// PDL-enabled CUDA kernels for gated multi-stream hyper-connections (`layers::nn::HyperConnection`).
//
// Step-produced inputs carry no `__restrict__` and are read only after `griddepcontrol.wait`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f32(float x) { return x; }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
  return x;
}

template <typename T>
__device__ __forceinline__ void combine_impl(
    const T* streams,
    const T* output,
    const T* logits,
    T* __restrict__ out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs, and their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (b < tokens * count) {
    const int32_t t = b / count;
    const int32_t c = b % count;
    const float inv_count = 1.0f / static_cast<float>(count);
    const float logit = to_f32(logits[static_cast<int64_t>(t) * count + c]);
    const float scaled = __fmul_rn(logit, inv_count);
    const float gain = __fmul_rn(2.0f, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-scaled))));
    const T* s_row = streams + static_cast<int64_t>(b) * hidden;
    const T* o_row = output + static_cast<int64_t>(t) * hidden;
    T* dst = out + static_cast<int64_t>(b) * hidden;
    for (int32_t d = tid; d < hidden; d += 256) {
      const float update = __fmul_rn(to_f32(o_row[d]), gain);
      dst[d] = from_f32<T>(__fadd_rn(to_f32(s_row[d]), update));
    }
  }
}

template <typename T>
__device__ __forceinline__ void low_act_impl(
    const T* both,
    T* __restrict__ low_out,
    T* __restrict__ logits_out,
    int32_t tokens,
    int32_t rank,
    int32_t count,
    int32_t injects) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (t < tokens) {
    const int32_t stride = (injects != 0) ? (rank + count) : rank;
    const T* src = both + static_cast<int64_t>(t) * stride;
    T* dst_low = low_out + static_cast<int64_t>(t) * rank;
    const float inv_count = 1.0f / static_cast<float>(count);
    for (int32_t d = tid; d < rank; d += 256) {
      const float x = __fmul_rn(to_f32(src[d]), inv_count);
      const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
      dst_low[d] = from_f32<T>(__fmul_rn(x, sig));
    }
    if (injects != 0) {
      T* dst_logits = logits_out + static_cast<int64_t>(t) * count;
      for (int32_t c = tid; c < count; c += 256) {
        dst_logits[c] = src[rank + c];
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void mix_gate_impl(
    const T* normed,
    const T* gate,
    T* __restrict__ mixed_out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
  const int64_t total = static_cast<int64_t>(tokens) * hidden;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (i < total) {
    const int64_t t = i / hidden;
    const int64_t d = i % hidden;
    const int64_t base = t * count * hidden + d;
    float mean = 0.0f;
    if (count == 4) {
      // Pairwise non-FMA reduction matches `opened.broadcast_mul(&wide).mean(1)`.
      float p[4];
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        const int64_t idx = base + static_cast<int64_t>(c) * hidden;
        const float opened = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-to_f32(gate[idx]))));
        p[c] = __fmul_rn(opened, to_f32(normed[idx]));
      }
      mean = __fmul_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])), 0.25f);
    } else {
      float sum = 0.0f;
      for (int32_t c = 0; c < count; ++c) {
        const int64_t idx = base + static_cast<int64_t>(c) * hidden;
        const float opened = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-to_f32(gate[idx]))));
        sum = __fadd_rn(sum, __fmul_rn(opened, to_f32(normed[idx])));
      }
      mean = __fdiv_rn(sum, static_cast<float>(count));
    }
    mixed_out[i] = from_f32<T>(mean);
  }
}

template <typename T>
__device__ __forceinline__ void add_broadcast_impl(
    const T* streams,
    const T* addend,
    T* __restrict__ out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
  const int64_t total = static_cast<int64_t>(tokens) * count * hidden;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (i < total) {
    const int64_t t = i / (static_cast<int64_t>(count) * hidden);
    const int64_t d = i % hidden;
    out[i] = from_f32<T>(to_f32(streams[i]) + to_f32(addend[t * hidden + d]));
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_combine_bf16(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* output,
    const __nv_bfloat16* logits,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  combine_impl<__nv_bfloat16>(streams, output, logits, out, tokens, count, hidden);
}

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_combine_f32(
    const float* streams,
    const float* output,
    const float* logits,
    float* __restrict__ out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  combine_impl<float>(streams, output, logits, out, tokens, count, hidden);
}

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_low_act_bf16(
    const __nv_bfloat16* both,
    __nv_bfloat16* __restrict__ low_out,
    __nv_bfloat16* __restrict__ logits_out,
    int32_t tokens,
    int32_t rank,
    int32_t count,
    int32_t injects) {
  low_act_impl<__nv_bfloat16>(both, low_out, logits_out, tokens, rank, count, injects);
}

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_low_act_f32(
    const float* both,
    float* __restrict__ low_out,
    float* __restrict__ logits_out,
    int32_t tokens,
    int32_t rank,
    int32_t count,
    int32_t injects) {
  low_act_impl<float>(both, low_out, logits_out, tokens, rank, count, injects);
}

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_mix_gate_bf16(
    const __nv_bfloat16* normed,
    const __nv_bfloat16* gate,
    __nv_bfloat16* __restrict__ mixed_out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  mix_gate_impl<__nv_bfloat16>(normed, gate, mixed_out, tokens, count, hidden);
}

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_mix_gate_f32(
    const float* normed,
    const float* gate,
    float* __restrict__ mixed_out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  mix_gate_impl<float>(normed, gate, mixed_out, tokens, count, hidden);
}

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_add_broadcast_bf16(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* addend,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  add_broadcast_impl<__nv_bfloat16>(streams, addend, out, tokens, count, hidden);
}

extern "C" __global__ void __launch_bounds__(256) hlse_hyper_add_broadcast_f32(
    const float* streams,
    const float* addend,
    float* __restrict__ out,
    int32_t tokens,
    int32_t count,
    int32_t hidden) {
  add_broadcast_impl<float>(streams, addend, out, tokens, count, hidden);
}
