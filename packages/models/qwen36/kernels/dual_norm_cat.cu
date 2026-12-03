// SPDX-License-Identifier: Apache-2.0
//
// Fused dual RMSNorm + horizontal concatenation (`[tokens, width] || [tokens, width] ->
// [tokens, 2 * width]`) for Qwen3.6's MTP entry and chained draft passes.
//
// `evoserve_embed_dual_rms_norm_cat_bf16` additionally fuses the replicated token-embedding
// gather (`embed_table[ids[row]]`) into `blockIdx.y == 0`, eliminating 3 `embedding` kernel
// launches and 3 `[tokens, width]` global-memory round-trips per step.
//
// The step-produced inputs (`ids`, `left`, `right`) are read only after `griddepcontrol.wait`, with
// ordinary coherent loads, so they are not `__restrict__`: the compiler would otherwise turn their
// reads into read-only-path (`ld.global.nc`) loads, which may be served from a non-coherent line
// fetched before the predecessor's writes and which `ptxas` may move above the wait.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include "evoserve_pdl.h"

namespace {

// Keep static norm weight preloads pinned above `griddepcontrol.wait` (`ACQBULK`).
__device__ __forceinline__ void pin_before_wait(uint32_t dep, uint64_t never) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      :: "r"(dep), "l"(never)
      : "memory");
#else
  (void)dep;
  (void)never;
#endif
}

template <typename U>
__device__ __forceinline__ const U* launder_ptr(const U* p) {
  asm volatile("" : "+l"(p));
  return p;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, d);
  }
  return v;
}

__device__ __forceinline__ void rms_norm_row_bf16(
    const __nv_bfloat16* src_row,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ dst_row,
    int32_t width,
    float eps,
    int32_t centred,
    bool valid_src,
    const uint4& prefetched_w,
    bool has_prefetched_w) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // Fast single-pass register-resident path for `width == 2048` (256 threads x 8 BF16 = 2048).
  const bool fast_2048 =
      has_prefetched_w && (width == 2048) &&
      (!valid_src || ((reinterpret_cast<uintptr_t>(src_row) & 15) == 0)) &&
      ((reinterpret_cast<uintptr_t>(dst_row) & 15) == 0);

  __shared__ float s_warp[8];

  if (fast_2048) {
    const uint4 xv = valid_src ? reinterpret_cast<const uint4*>(src_row)[tid]
                               : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&prefetched_w);

    float xf[8];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(x2[i]);
      xf[2 * i] = f.x;
      xf[2 * i + 1] = f.y;
      sq = fmaf(f.x, f.x, sq);
      sq = fmaf(f.y, f.y, sq);
    }

    const float wsum = warp_sum(sq);
    if (lane == 0) {
      s_warp[warp] = wsum;
    }
    __syncthreads();

    float total = s_warp[lane & 7];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      total += __shfl_xor_sync(0xffffffffu, total, d);
    }
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 wf = __bfloat1622float2(w2[i]);
      const float g0 = centred ? (wf.x + 1.0f) : wf.x;
      const float g1 = centred ? (wf.y + 1.0f) : wf.y;
      o2[i] = __floats2bfloat162_rn(xf[2 * i] * inv * g0, xf[2 * i + 1] * inv * g1);
    }
    reinterpret_cast<uint4*>(dst_row)[tid] = ov;
    return;
  }

  float sq = 0.0f;
  if (valid_src) {
    for (int32_t col = tid; col < width; col += 256) {
      const float v = __bfloat162float(src_row[col]);
      sq = fmaf(v, v, sq);
    }
  }
  const float wsum = warp_sum(sq);
  if (lane == 0) {
    s_warp[warp] = wsum;
  }
  __syncthreads();

  float total = s_warp[lane & 7];
#pragma unroll
  for (int d = 4; d > 0; d >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, d);
  }
  const float inv = rsqrtf(total / static_cast<float>(width) + eps);

  for (int32_t col = tid; col < width; col += 256) {
    const float v = valid_src ? __bfloat162float(src_row[col]) : 0.0f;
    const float w = __bfloat162float(w_ptr[col]);
    const float g = centred ? (w + 1.0f) : w;
    dst_row[col] = __float2bfloat16(v * inv * g);
  }
}

}  // namespace

// Grid: `(tokens, 2, 1)`, Block: `(256, 1, 1)` (8 warps).
// `blockIdx.y == 0` gathers `embed_table[ids[row]]` and normalizes with `left_weight` into
// `out[row, 0..width)`.
// `blockIdx.y == 1` normalizes `right[row]` with `right_weight` into `out[row, width..2*width)`.
extern "C" __global__ void __launch_bounds__(256) evoserve_embed_dual_rms_norm_cat_bf16(
    const uint32_t* ids,
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ left_weight,
    const __nv_bfloat16* right,
    const __nv_bfloat16* __restrict__ right_weight,
    __nv_bfloat16* __restrict__ out,
    int32_t vocab_size,
    int32_t width,
    float eps,
    int32_t centred) {
  // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
  EVOSERVE_PDL_CONSTANT(left_weight);
  EVOSERVE_PDL_CONSTANT(right_weight);
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t half = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const __nv_bfloat16* w_ptr = (half == 0 ? left_weight : right_weight);
  __nv_bfloat16* dst_row = out + static_cast<int64_t>(row) * (static_cast<int64_t>(width) * 2) +
                           static_cast<int64_t>(half) * width;

  // Prefetch static norm weights while overlapping upstream `mtp_prepare` / `all_reduce_argmax`.
  const bool prefetch_w = (width == 2048) && ((reinterpret_cast<uintptr_t>(w_ptr) & 15) == 0);
  const uint4 wv = prefetch_w ? reinterpret_cast<const uint4*>(w_ptr)[tid]
                              : make_uint4(0u, 0u, 0u, 0u);
  pin_before_wait(wv.x ^ wv.w, reinterpret_cast<uint64_t>(w_ptr));

  // Before `griddepcontrol.wait` this grid reads only model parameters (the norm weights) and
  // writes nothing: `ids` and `right` are produced within the step and become visible only after
  // the wait, and `out` may still be in use by a predecessor until then.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  ids = launder_ptr(ids);
  right = launder_ptr(right);

  const __nv_bfloat16* src_row = nullptr;
  bool valid_src = true;
  if (half == 0) {
    const uint32_t id = ids[row];
    valid_src = (id < static_cast<uint32_t>(vocab_size));
    src_row = valid_src ? (embed_table + static_cast<int64_t>(id) * width) : nullptr;
  } else {
    src_row = right + static_cast<int64_t>(row) * width;
  }

  rms_norm_row_bf16(src_row, w_ptr, dst_row, width, eps, centred, valid_src, wv, prefetch_w);

  // Synchronize all 8 warps before releasing downstream `fc` GEMM via Blackwell PDL.
  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Grid: `(tokens, 2, 1)`, Block: `(256, 1, 1)` (8 warps).
// `blockIdx.y == 0` normalizes `left` with `left_weight` into `out[row, 0..width)`.
// `blockIdx.y == 1` normalizes `right` with `right_weight` into `out[row, width..2*width)`.
extern "C" __global__ void __launch_bounds__(256) evoserve_dual_rms_norm_cat_bf16(
    const __nv_bfloat16* left,
    const __nv_bfloat16* __restrict__ left_weight,
    const __nv_bfloat16* right,
    const __nv_bfloat16* __restrict__ right_weight,
    __nv_bfloat16* __restrict__ out,
    int32_t width,
    float eps,
    int32_t centred) {
  // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
  EVOSERVE_PDL_CONSTANT(left_weight);
  EVOSERVE_PDL_CONSTANT(right_weight);
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t half = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const __nv_bfloat16* w_ptr = (half == 0 ? left_weight : right_weight);
  __nv_bfloat16* dst_row = out + static_cast<int64_t>(row) * (static_cast<int64_t>(width) * 2) +
                           static_cast<int64_t>(half) * width;

  // Prefetch static norm weights while overlapping the upstream tail.
  const bool prefetch_w = (width == 2048) && ((reinterpret_cast<uintptr_t>(w_ptr) & 15) == 0);
  const uint4 wv = prefetch_w ? reinterpret_cast<const uint4*>(w_ptr)[tid]
                              : make_uint4(0u, 0u, 0u, 0u);
  pin_before_wait(wv.x ^ wv.w, reinterpret_cast<uint64_t>(w_ptr));

  // Before `griddepcontrol.wait` this grid reads only model parameters (the norm weights) and
  // writes nothing: `left` and `right` are produced within the step and become visible only after
  // the wait, and `out` may still be in use by a predecessor until then.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  left = launder_ptr(left);
  right = launder_ptr(right);
  const __nv_bfloat16* src_row = (half == 0 ? left : right) + static_cast<int64_t>(row) * width;

  rms_norm_row_bf16(src_row, w_ptr, dst_row, width, eps, centred, true, wv, prefetch_w);

  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
