// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a CUDA kernels for distributed vocabulary-parallel greedy argmax.
//
// Each TP rank computes exact `(max_val_f32_bits, min_global_idx)` over its local
// `[rows, shard_stride]` logit shard in BF16/FP16/FP32 and writes `[rows, 2]` I32
// (8 bytes/row). Gathering only 8 bytes/row across TP ranks replaces full-vocabulary
// AllGather + VocabUnpad + FP32 Sample (100% bit-exact with full-vocab argmax).
//
// Every kernel reads the step's logits or candidates only after `griddepcontrol.wait`, with
// ordinary coherent loads, so neither input is `__restrict__`: a read-only-path (`__ldg` /
// `ld.global.nc`) load, which the compiler would otherwise emit for it, may be served from a
// non-coherent line fetched before the predecessor's writes, and `ptxas` may move it above the
// wait.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kWarps = 32;
constexpr int kThreads = kWarps * 32;  // 1024

__device__ __forceinline__ bool better_pair(float v_a, uint32_t i_a, float v_b, uint32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__device__ __forceinline__ void warp_and_block_reduce(
    float best_v,
    uint32_t best_i,
    int32_t* __restrict__ out_best,
    int64_t row) {
  const int tid = threadIdx.x;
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
      out_best[row * 2 + 0] = static_cast<int32_t>(__float_as_uint(best_v));
      out_best[row * 2 + 1] = static_cast<int32_t>(best_i);
    }
  }
}

}  // namespace

extern "C" __global__ void evoserve_local_argmax_bf16(
    const __nv_bfloat16* local_logits,
    int32_t* __restrict__ out_best,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const __nv_bfloat16* row_ptr = local_logits + row * shard_stride;

  // Before `griddepcontrol.wait` this grid touches no memory: the logits are produced within the
  // step, and `out_best` may still be in use by a predecessor until the wait returns.
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  int64_t c_start = 0;
  if (aligned16) {
    const int64_t vec_cols = valid_cols >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row_ptr);
    for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
      uint4 raw = r8[vi];
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
      uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 3));
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fv = __bfloat1622float2(pairs[p]);
        uint32_t i0 = c0 + static_cast<uint32_t>(p * 2);
        if (better_pair(fv.x, i0, best_v, best_i)) {
          best_v = fv.x;
          best_i = i0;
        }
        if (better_pair(fv.y, i0 + 1u, best_v, best_i)) {
          best_v = fv.y;
          best_i = i0 + 1u;
        }
      }
    }
    c_start = vec_cols << 3;
  }
  for (int64_t c = c_start + tid; c < valid_cols; c += kThreads) {
    float v = __bfloat162float(row_ptr[c]);
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(v, gi, best_v, best_i)) {
      best_v = v;
      best_i = gi;
    }
  }

  warp_and_block_reduce(best_v, best_i, out_best, row);
}

extern "C" __global__ void evoserve_local_argmax_fp16(
    const __half* local_logits,
    int32_t* __restrict__ out_best,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const __half* row_ptr = local_logits + row * shard_stride;

  // Before `griddepcontrol.wait` this grid touches no memory: the logits are produced within the
  // step, and `out_best` may still be in use by a predecessor until the wait returns.
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  int64_t c_start = 0;
  if (aligned16) {
    const int64_t vec_cols = valid_cols >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row_ptr);
    for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
      uint4 raw = r8[vi];
      const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
      uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 3));
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 fv = __half22float2(pairs[p]);
        uint32_t i0 = c0 + static_cast<uint32_t>(p * 2);
        if (better_pair(fv.x, i0, best_v, best_i)) {
          best_v = fv.x;
          best_i = i0;
        }
        if (better_pair(fv.y, i0 + 1u, best_v, best_i)) {
          best_v = fv.y;
          best_i = i0 + 1u;
        }
      }
    }
    c_start = vec_cols << 3;
  }
  for (int64_t c = c_start + tid; c < valid_cols; c += kThreads) {
    float v = __half2float(row_ptr[c]);
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(v, gi, best_v, best_i)) {
      best_v = v;
      best_i = gi;
    }
  }

  warp_and_block_reduce(best_v, best_i, out_best, row);
}

extern "C" __global__ void evoserve_local_argmax_fp32(
    const float* local_logits,
    int32_t* __restrict__ out_best,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row_ptr = local_logits + row * shard_stride;

  // Before `griddepcontrol.wait` this grid touches no memory: the logits are produced within the
  // step, and `out_best` may still be in use by a predecessor until the wait returns.
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  const bool aligned16 = (reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u;
  int64_t c_start = 0;
  if (aligned16) {
    const int64_t vec_cols = valid_cols >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(row_ptr);
    for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
      float4 v = r4[vi];
      uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
      if (better_pair(v.x, c0 + 0u, best_v, best_i)) { best_v = v.x; best_i = c0 + 0u; }
      if (better_pair(v.y, c0 + 1u, best_v, best_i)) { best_v = v.y; best_i = c0 + 1u; }
      if (better_pair(v.z, c0 + 2u, best_v, best_i)) { best_v = v.z; best_i = c0 + 2u; }
      if (better_pair(v.w, c0 + 3u, best_v, best_i)) { best_v = v.w; best_i = c0 + 3u; }
    }
    c_start = vec_cols << 2;
  }
  for (int64_t c = c_start + tid; c < valid_cols; c += kThreads) {
    float v = row_ptr[c];
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(v, gi, best_v, best_i)) {
      best_v = v;
      best_i = gi;
    }
  }

  warp_and_block_reduce(best_v, best_i, out_best, row);
}

// Grid: (ceil(rows / 32), 1, 1), Block: (32, 1, 1).
// Reduces rank-major `all_best` `[ranks, rows, 2]` I32 -> `out_tok` `[rows]` U32.
extern "C" __global__ void evoserve_reduce_argmax(
    const int32_t* all_best,
    uint32_t* __restrict__ out_tok,
    int64_t rows,
    int64_t ranks,
    int64_t vocab) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
  if (row >= rows) return;

  // Before `griddepcontrol.wait` this grid touches no memory: the per-rank candidates are produced
  // within the step, and `out_tok` may still be in use by a predecessor until the wait returns.
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;
  for (int64_t r = 0; r < ranks; ++r) {
    int64_t off = (r * rows + row) * 2;
    float v = __uint_as_float(static_cast<uint32_t>(all_best[off + 0]));
    uint32_t idx = static_cast<uint32_t>(all_best[off + 1]);
    if (idx < vocab_u32 && better_pair(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  out_tok[row] = (best_i < vocab_u32) ? best_i : 0u;
}
