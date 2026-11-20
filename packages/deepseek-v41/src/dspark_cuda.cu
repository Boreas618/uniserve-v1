// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a CUDA kernels for DeepSeek-V4.1 DSpark Distributed Local-Top-1 Markov Head.
//
// Eliminates 4x full-vocabulary FP32 NCCL AllGathers (397 MB/step at BS=128) + 4x VocabUnpad
// by computing each TP rank's exact local `(max_val, min_global_idx)` over its vocab shard
// and gathering only 8 bytes/row (4 KB/step at BS=128 — 100,000x less collective traffic,
// 100% bit-exact with full-vocab argmax).

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256

__device__ __forceinline__ bool better_pair(float v_a, uint32_t i_a, float v_b, uint32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

}  // namespace

// Grid: (rows, 1, 1), Block: (256, 1, 1).
// Computes local `(max_val_bits, global_idx)` over `local_base[row*drafts + step, 0..valid_cols)`
// + `local_mk[row, 0..valid_cols)` and writes `[rows, 2]` I32 (bitcast f32 val, u32 global idx).
extern "C" __global__ void dsv41_dspark_local_argmax(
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
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const float* __restrict__ base_row = local_base + (row * drafts + step) * shard_stride;
  const float* __restrict__ mk_row = local_mk + row * shard_stride;

  float best_v = -3.402823466e+38f;
  uint32_t best_i = 0xFFFFFFFFu;

  const int64_t vec_cols = valid_cols >> 2;
  const float4* __restrict__ b4 = reinterpret_cast<const float4*>(base_row);
  const float4* __restrict__ m4 = reinterpret_cast<const float4*>(mk_row);
  for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
    float4 bv = __ldg(b4 + vi);
    float4 mv = __ldg(m4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    float s0 = bv.x + mv.x;
    float s1 = bv.y + mv.y;
    float s2 = bv.z + mv.z;
    float s3 = bv.w + mv.w;
    if (better_pair(s0, c0 + 0u, best_v, best_i)) { best_v = s0; best_i = c0 + 0u; }
    if (better_pair(s1, c0 + 1u, best_v, best_i)) { best_v = s1; best_i = c0 + 1u; }
    if (better_pair(s2, c0 + 2u, best_v, best_i)) { best_v = s2; best_i = c0 + 2u; }
    if (better_pair(s3, c0 + 3u, best_v, best_i)) { best_v = s3; best_i = c0 + 3u; }
  }
  for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
    float s = __ldg(base_row + c) + __ldg(mk_row + c);
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(s, gi, best_v, best_i)) { best_v = s; best_i = gi; }
  }

  // Warp reduction
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
  }

  __shared__ float s_val[kWarps];
  __shared__ uint32_t s_idx[kWarps];
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    best_v = (lane < kWarps) ? s_val[lane] : -3.402823466e+38f;
    best_i = (lane < kWarps) ? s_idx[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int d = kWarps >> 1; d >= 1; d >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
      uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
      if (better_pair(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) {
      out_best[row * 2 + 0] = static_cast<int32_t>(__float_as_uint(best_v));
      out_best[row * 2 + 1] = static_cast<int32_t>(best_i);
    }
  }
}

// Grid: (rows, 1, 1), Block: (256, 1, 1).
// Computes local `(max_val_bits, global_idx)` over a single FP32 logit shard
// `local_logits[row, 0..valid_cols)` and writes `[rows, 2]` I32 for TP all-gather reduction.
extern "C" __global__ void dsv41_local_argmax_f32(
    const float* __restrict__ local_logits,
    int32_t* __restrict__ out_best,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const float* __restrict__ row_ptr = local_logits + row * shard_stride;
  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  const int64_t vec_cols = valid_cols >> 2;
  const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row_ptr);
  for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
    float4 v = __ldg(r4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    if (better_pair(v.x, c0 + 0u, best_v, best_i)) { best_v = v.x; best_i = c0 + 0u; }
    if (better_pair(v.y, c0 + 1u, best_v, best_i)) { best_v = v.y; best_i = c0 + 1u; }
    if (better_pair(v.z, c0 + 2u, best_v, best_i)) { best_v = v.z; best_i = c0 + 2u; }
    if (better_pair(v.w, c0 + 3u, best_v, best_i)) { best_v = v.w; best_i = c0 + 3u; }
  }
  for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
    float v = __ldg(row_ptr + c);
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(v, gi, best_v, best_i)) { best_v = v; best_i = gi; }
  }

#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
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
      if (better_pair(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) {
      out_best[row * 2 + 0] = static_cast<int32_t>(__float_as_uint(best_v));
      out_best[row * 2 + 1] = static_cast<int32_t>(best_i);
    }
  }
}

// Grid: (ceil(rows / 32), 1, 1), Block: (32, 1, 1).
// Reduces rank-major `all_best` `[ranks, rows, 2]` I32 -> `out_tok` `[rows]` U32.
// Guards against out-of-range/NaN entries (e.g. rehearsal buffers where `all_gather` is a no-op).
extern "C" __global__ void dsv41_dspark_reduce_argmax(
    const int32_t* __restrict__ all_best,
    uint32_t* __restrict__ out_tok,
    int64_t rows,
    int64_t ranks,
    int64_t vocab) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
  if (row >= rows) return;

  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
  float best_v = -3.402823466e+38f;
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
