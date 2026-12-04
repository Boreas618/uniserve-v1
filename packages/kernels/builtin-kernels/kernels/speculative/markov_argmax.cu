// SPDX-License-Identifier: Apache-2.0
//
// The greedy step of a DSpark Markov chain (`markov_argmax`) on any device and at any number of
// rows: each rank's `(max value bits, lowest global index)` over its vocabulary shard of one
// depth's base logits plus the Markov correction the caller computed (`local_mk`, the product of
// the previous tokens' embeddings and the shard's head rows, in FP32), `[rows, 2]` I32, which the
// ranks then reduce. `markov_argmax_sm100.cu` fuses the correction's product into the same pass on
// Blackwell for up to 64 rows; these kernels compute the same values from the materialized
// correction:
//   - hlse_markov_local_argmax: one CTA a row;
//   - hlse_markov_local_argmax_part + hlse_markov_reduce_parts: a row split over `parts`
//     CTAs when the rows leave the device's multiprocessors idle.
// Ties go to the lowest global token id, as the fused kernel and the ranks' reduction break them.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef HLSE_MARKOV_ROUNDED
#define HLSE_MARKOV_ROUNDED 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HLSE_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define HLSE_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define HLSE_PDL_WAIT()
#define HLSE_PDL_RELEASE()
#endif

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256

__device__ __forceinline__ bool better_pair(float v_a, uint32_t i_a, float v_b, uint32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__device__ __forceinline__ float add_corrected(float base, float bias) {
#if HLSE_MARKOV_ROUNDED
  return __bfloat162float(__float2bfloat16_rn(
      __bfloat162float(__float2bfloat16_rn(base)) +
      __bfloat162float(__float2bfloat16_rn(bias))));
#else
  return base + bias;
#endif
}

// Coherent global loads, which `ptxas` cannot hoist above `HLSE_PDL_WAIT()`.
__device__ __forceinline__ float ld_f32(const void* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float4 ld_f32x4(const void* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ int32_t ld_i32(const void* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void cta_reduce_and_store_pair(
    float best_v,
    uint32_t best_i,
    int tid,
    int32_t* __restrict__ out_pair) {
  const int lane = tid & 31;
  const int warp = tid >> 5;

#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float s_val[kWarps];
  __shared__ uint32_t s_idx[kWarps];
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    best_v = (lane < kWarps) ? s_val[lane] : -__int_as_float(0x7F800000);
    best_i = (lane < kWarps) ? s_idx[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int d = kWarps >> 1; d >= 1; d >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
      uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
      if (better_pair(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      out_pair[0] = static_cast<int32_t>(__float_as_uint(best_v));
      out_pair[1] = static_cast<int32_t>(best_i);
    }
  }
}

}  // namespace

// Grid: (rows, 1, 1), Block: (256, 1, 1).
// Computes local `(max_val_bits, global_idx)` over `local_base[row*drafts + step, 0..valid_cols)`
// + `local_mk[row, 0..valid_cols)` and writes `[rows, 2]` I32 (bitcast f32 val, u32 global idx).
extern "C" __global__ void __launch_bounds__(256) hlse_markov_local_argmax(
    const float* __restrict__ local_base,
    const float* __restrict__ local_mk,
    int32_t* __restrict__ out_best,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;

  const float* __restrict__ base_row = local_base + (row * drafts + step) * shard_stride;
  const float* __restrict__ mk_row = local_mk + row * shard_stride;

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  HLSE_PDL_WAIT();
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  HLSE_PDL_RELEASE();

  const int64_t vec_cols = valid_cols >> 2;
  const float4* __restrict__ b4 = reinterpret_cast<const float4*>(base_row);
  const float4* __restrict__ m4 = reinterpret_cast<const float4*>(mk_row);
  for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
    float4 bv = ld_f32x4(b4 + vi);
    float4 mv = ld_f32x4(m4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    float s0 = add_corrected(bv.x, mv.x);
    float s1 = add_corrected(bv.y, mv.y);
    float s2 = add_corrected(bv.z, mv.z);
    float s3 = add_corrected(bv.w, mv.w);
    if (better_pair(s0, c0 + 0u, best_v, best_i)) { best_v = s0; best_i = c0 + 0u; }
    if (better_pair(s1, c0 + 1u, best_v, best_i)) { best_v = s1; best_i = c0 + 1u; }
    if (better_pair(s2, c0 + 2u, best_v, best_i)) { best_v = s2; best_i = c0 + 2u; }
    if (better_pair(s3, c0 + 3u, best_v, best_i)) { best_v = s3; best_i = c0 + 3u; }
  }
  for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
    float s = add_corrected(ld_f32(base_row + c), ld_f32(mk_row + c));
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(s, gi, best_v, best_i)) { best_v = s; best_i = gi; }
  }

  cta_reduce_and_store_pair(best_v, best_i, tid, out_best + row * 2);
}

// Grid: (rows, parts, 1), Block: (256, 1, 1).
// Split-N partner of `hlse_markov_local_argmax` saturating SMs when `rows` is small.
extern "C" __global__ void __launch_bounds__(256) hlse_markov_local_argmax_part(
    const float* __restrict__ local_base,
    const float* __restrict__ local_mk,
    int32_t* __restrict__ out_partial,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts,
    int64_t parts) {
  const int64_t row = blockIdx.x;
  const int64_t part = blockIdx.y;
  const int tid = threadIdx.x;

  const float* __restrict__ base_row = local_base + (row * drafts + step) * shard_stride;
  const float* __restrict__ mk_row = local_mk + row * shard_stride;

  const int64_t vec_cols = valid_cols >> 2;
  const int64_t vec_per = (vec_cols + parts - 1) / parts;
  const int64_t v_start = part * vec_per;
  const int64_t v_end = min(v_start + vec_per, vec_cols);

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  HLSE_PDL_WAIT();
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  HLSE_PDL_RELEASE();

  const float4* __restrict__ b4 = reinterpret_cast<const float4*>(base_row);
  const float4* __restrict__ m4 = reinterpret_cast<const float4*>(mk_row);
  for (int64_t vi = v_start + tid; vi < v_end; vi += kThreads) {
    float4 bv = ld_f32x4(b4 + vi);
    float4 mv = ld_f32x4(m4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    float s0 = add_corrected(bv.x, mv.x);
    float s1 = add_corrected(bv.y, mv.y);
    float s2 = add_corrected(bv.z, mv.z);
    float s3 = add_corrected(bv.w, mv.w);
    if (better_pair(s0, c0 + 0u, best_v, best_i)) { best_v = s0; best_i = c0 + 0u; }
    if (better_pair(s1, c0 + 1u, best_v, best_i)) { best_v = s1; best_i = c0 + 1u; }
    if (better_pair(s2, c0 + 2u, best_v, best_i)) { best_v = s2; best_i = c0 + 2u; }
    if (better_pair(s3, c0 + 3u, best_v, best_i)) { best_v = s3; best_i = c0 + 3u; }
  }
  if (part == parts - 1) {
    for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
      float s = add_corrected(ld_f32(base_row + c), ld_f32(mk_row + c));
      uint32_t gi = static_cast<uint32_t>(rank_base + c);
      if (better_pair(s, gi, best_v, best_i)) { best_v = s; best_i = gi; }
    }
  }

  cta_reduce_and_store_pair(best_v, best_i, tid, out_partial + (row * parts + part) * 2);
}

// Grid: (rows, 1, 1), Block: (32, 1, 1).
// Reduces `[rows, parts, 2]` I32 partial pairs -> `[rows, 2]` I32 in a single warp.
extern "C" __global__ void __launch_bounds__(32) hlse_markov_reduce_parts(
    const int32_t* __restrict__ partial_best,
    int32_t* __restrict__ out_best,
    int64_t parts) {
  const int64_t row = blockIdx.x;
  const int lane = threadIdx.x;

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  HLSE_PDL_WAIT();
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  HLSE_PDL_RELEASE();

  const int32_t* __restrict__ row_part = partial_best + row * parts * 2;
  for (int64_t p = lane; p < parts; p += 32) {
    float v = __uint_as_float(static_cast<uint32_t>(ld_i32(row_part + p * 2 + 0)));
    uint32_t idx = static_cast<uint32_t>(ld_i32(row_part + p * 2 + 1));
    if (better_pair(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    out_best[row * 2 + 0] = static_cast<int32_t>(__float_as_uint(best_v));
    out_best[row * 2 + 1] = static_cast<int32_t>(best_i);
  }
}
