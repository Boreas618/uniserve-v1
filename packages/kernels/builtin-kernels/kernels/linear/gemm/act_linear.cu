// SPDX-License-Identifier: Apache-2.0
//
// Native PDL CUDA `relu2` activation + cuBLASLt linear projection (`act_linear`):
//
//   activated[m, k] = bf16_rn(max(x, 0)^2)
//   out[m, n]       = alpha * activated @ weight   (kxn) or alpha * activated @ weight^T (nxk)
//
// Both steps enqueue onto the exact `stream` handed to `hlse_launch`, so a single
// `compute::launch` serves synchronous `ActLinear` and a single `compute::start` runs the entire
// shared-expert activation + down-projection on the forward's branch stream beside routing.
//
// When `HLSE_PRE_INPUT_F32` is 1, each FP32 input element is first rounded to BF16 before
// applying `relu(x)^2`, matching the bit-exact rounding of a separate BF16 up-projection followed
// by `hlse_relu2_bf16` (used when slicing the shared expert's pre-activations from a fused
// FP32 `[router; shared_up]` projection).
//
// The plan entry (`hlse_plan`) plans the embedded product (`hlse_gemm::plan`): the activation
// kernel is a plain launch and keeps no state of its own.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "act_linear.h"
#include "gemm.h"
#include "hlse_plan.h"

#if !defined(HLSE_PRE_INPUT_F32)
#error "HLSE_PRE_INPUT_F32 must be defined by act_linear_build.py"
#endif

namespace hlse_gemm {
int run(HlseGemmCall* call, void* stream);
int plan(HlseGemmCall* call, hlse_plan* plan, void* stream);
}  // namespace hlse_gemm

namespace {

int fail(HlseActLinearCall* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

/// The call of the embedded product: `out = alpha * activated @ weight`, over the contiguous
/// activated rows the activation kernel writes.
HlseGemmCall product_of(const HlseActLinearCall* call) {
  HlseGemmCall gemm_call{};
  gemm_call.out = call->out;
  gemm_call.input = call->activated;
  gemm_call.weight = call->weight;
  gemm_call.bias = nullptr;
  gemm_call.weight_scale = nullptr;
  gemm_call.input_scale = nullptr;
  gemm_call.workspace = call->workspace;
  gemm_call.m = call->m;
  gemm_call.n = call->n;
  gemm_call.k = call->k;
  gemm_call.input_row_stride = call->k;
  gemm_call.weight_row_stride = call->weight_row_stride;
  gemm_call.out_row_stride = call->out_row_stride;
  gemm_call.workspace_bytes = call->workspace_bytes;
  gemm_call.batch_count = 1;
  gemm_call.input_batch_stride = 0;
  gemm_call.weight_batch_stride = 0;
  gemm_call.out_batch_stride = 0;
  gemm_call.alpha = call->alpha;
  return gemm_call;
}

__device__ __forceinline__ __nv_bfloat162 relu2_f32_pair(float a, float b) {
  const float pa = a > 0.0f ? a : 0.0f;
  const float pb = b > 0.0f ? b : 0.0f;
  return __floats2bfloat162_rn(pa * pa, pb * pb);
}

}  // namespace

// Step-produced `input` is intentionally not `__restrict__` so `ptxas` emits coherent loads
// strictly after `griddepcontrol.wait`.
//
// Grid: `(m, ceil(k / 2048), 1)`, Block: `256` (8 BF16 elements per thread).
extern "C" __global__ void __launch_bounds__(256) hlse_relu2_bf16_to_bf16(
    const __nv_bfloat16* input,
    __nv_bfloat16* __restrict__ activated,
    int32_t m,
    int32_t k,
    int64_t input_row_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col =
      (static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x)) * 8;
  if (row < m && col < k) {
    const __nv_bfloat16* in_row = input + static_cast<int64_t>(row) * input_row_stride;
    __nv_bfloat16* out_row = activated + static_cast<int64_t>(row) * k;
    const bool vec8 = ((k & 7) == 0) && ((input_row_stride & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(activated) & 15u) == 0u);
    if (vec8) {
      const uint4 v = *reinterpret_cast<const uint4*>(in_row + col);
      const __nv_bfloat162* in2 = reinterpret_cast<const __nv_bfloat162*>(&v);
      uint4 ov;
      __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(in2[i]);
        out2[i] = relu2_f32_pair(f.x, f.y);
      }
      *reinterpret_cast<uint4*>(out_row + col) = ov;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int32_t c = col + i;
        if (c < k) {
          const float x = __bfloat162float(in_row[c]);
          const float p = x > 0.0f ? x : 0.0f;
          out_row[c] = __float2bfloat16_rn(p * p);
        }
      }
    }
  }
}

// Step-produced `input` (strided FP32 slice) is intentionally not `__restrict__` so `ptxas` emits
// coherent loads strictly after `griddepcontrol.wait`. Rounds each FP32 input to BF16 before
// `relu(x)^2` to match `bf16(up) -> relu2` bit-for-bit.
//
// Grid: `(m, ceil(k / 1024), 1)`, Block: `256` (4 FP32 elements -> 4 BF16 elements per thread).
extern "C" __global__ void __launch_bounds__(256) hlse_relu2_f32_to_bf16(
    const float* input,
    __nv_bfloat16* __restrict__ activated,
    int32_t m,
    int32_t k,
    int64_t input_row_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t col =
      (static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x)) * 4;
  if (row < m && col < k) {
    const float* in_row = input + static_cast<int64_t>(row) * input_row_stride;
    __nv_bfloat16* out_row = activated + static_cast<int64_t>(row) * k;
    const bool vec4 = ((k & 3) == 0) && ((input_row_stride & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(activated) & 7u) == 0u);
    if (vec4) {
      const float4 v = *reinterpret_cast<const float4*>(in_row + col);
      const float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
      const float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(v.z, v.w));
      const __nv_bfloat162 o0 = relu2_f32_pair(b0.x, b0.y);
      const __nv_bfloat162 o1 = relu2_f32_pair(b1.x, b1.y);
      uint2 packed;
      packed.x = *reinterpret_cast<const uint32_t*>(&o0);
      packed.y = *reinterpret_cast<const uint32_t*>(&o1);
      *reinterpret_cast<uint2*>(out_row + col) = packed;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int32_t c = col + i;
        if (c < k) {
          const float b = __bfloat162float(__float2bfloat16_rn(in_row[c]));
          const float p = b > 0.0f ? b : 0.0f;
          out_row[c] = __float2bfloat16_rn(p * p);
        }
      }
    }
  }
}

extern "C" int hlse_launch(HlseActLinearCall* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  if (call->m <= 0 || call->n <= 0 || call->k <= 0) {
    return fail(call, "act_linear: m, n, and k must be positive");
  }
  if (call->m > INT32_MAX || call->k > INT32_MAX) {
    return fail(call, "act_linear: m or k exceeds 32-bit kernel indexing");
  }
  if (call->input == nullptr || call->weight == nullptr || call->activated == nullptr ||
      call->out == nullptr) {
    return fail(call, "act_linear: null operand pointer");
  }

  cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute pdl_attr{};
  pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl_attr.val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t config{};
  config.blockDim = dim3(256u, 1u, 1u);
  config.stream = cuda_stream;
  config.attrs = &pdl_attr;
  config.numAttrs = 1;

  cudaError_t launch_err = cudaSuccess;
  if constexpr (HLSE_PRE_INPUT_F32 != 0) {
    const unsigned col_blocks = static_cast<unsigned>((call->k + 1023) / 1024);
    config.gridDim = dim3(static_cast<unsigned>(call->m), col_blocks, 1u);
    launch_err = cudaLaunchKernelEx(
        &config, hlse_relu2_f32_to_bf16, static_cast<const float*>(call->input),
        static_cast<__nv_bfloat16*>(call->activated), static_cast<int32_t>(call->m),
        static_cast<int32_t>(call->k), call->input_row_stride);
  } else {
    const unsigned col_blocks = static_cast<unsigned>((call->k + 2047) / 2048);
    config.gridDim = dim3(static_cast<unsigned>(call->m), col_blocks, 1u);
    launch_err = cudaLaunchKernelEx(
        &config, hlse_relu2_bf16_to_bf16, static_cast<const __nv_bfloat16*>(call->input),
        static_cast<__nv_bfloat16*>(call->activated), static_cast<int32_t>(call->m),
        static_cast<int32_t>(call->k), call->input_row_stride);
  }
  if (launch_err != cudaSuccess) {
    std::snprintf(call->error, sizeof(call->error), "act_linear relu2 launch: %s",
                  cudaGetErrorString(launch_err));
    return 1;
  }

  HlseGemmCall gemm_call = product_of(call);
  const int rc = hlse_gemm::run(&gemm_call, stream);
  if (rc != 0) {
    std::snprintf(call->error, sizeof(call->error), "%s", gemm_call.error);
  }
  return rc;
}

// Plans the embedded product: the activation is a plain kernel launch with no host state.
extern "C" int32_t hlse_plan(HlseActLinearCall* call, struct hlse_plan* plan, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  call->error[0] = '\0';
  HlseGemmCall gemm_call = product_of(call);
  const int rc = hlse_gemm::plan(&gemm_call, plan, stream);
  if (rc != 0) {
    std::snprintf(call->error, sizeof(call->error), "%s", gemm_call.error);
  }
  return rc;
}
