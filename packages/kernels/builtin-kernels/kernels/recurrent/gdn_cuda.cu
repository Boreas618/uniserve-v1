// SPDX-License-Identifier: Apache-2.0
//
// Native Blackwell sm_100a CUDA kernels for recurrent Gated Delta Rule (`Form::Recurrent`).
//
// Replaces the register-spilling Triton kernel (255 regs + 104B stack spill, 16 CTAs on 148 SMs,
// 60-97 us/layer) with zero-spill register-resident CUDA kernels specialized for BOTH state layouts:
// - `VALUE_ROWS == 0` (`StateAxes::KeyValue`, `[H, K, V]` — Qwen3.6's layout):
//   128 threads = `TILE_V` coalesced V-lanes x `K_GROUPS` K-splits (`K_PER_THREAD = KEY_DIM / K_GROUPS`).
//   Dynamic `TILE_V` in {8, 16, 32} fills all 148 SMs from BS=1 (128 CTAs, 8 regs/thread) up to BS=128.
// - `VALUE_ROWS == 1` (`StateAxes::ValueKey`, `[H, V, K]`):
//   FlashInfer-style warp-per-V-slice (`4` warps, 32 lanes x `float4` covering `K = 128`),
//   coalesced `float4` state loads/stores, zero shared memory, zero `__syncthreads()`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#ifndef UNISERVE_DTYPE
#define UNISERVE_DTYPE 1  // 0 = fp32, 1 = bf16, 2 = fp16
#endif
#ifndef UNISERVE_KEY_HEADS
#define UNISERVE_KEY_HEADS 4
#endif
#ifndef UNISERVE_VALUE_HEADS
#define UNISERVE_VALUE_HEADS 8
#endif
#ifndef UNISERVE_KEY_DIM
#define UNISERVE_KEY_DIM 128
#endif
#ifndef UNISERVE_VALUE_DIM
#define UNISERVE_VALUE_DIM 128
#endif
#ifndef UNISERVE_TILE_V
#define UNISERVE_TILE_V 16
#endif
#ifndef UNISERVE_VALUE_ROWS
#define UNISERVE_VALUE_ROWS 0
#endif

namespace {

#if UNISERVE_DTYPE == 0
using elem_t = float;
__device__ __forceinline__ float to_f32(elem_t v) { return v; }
__device__ __forceinline__ elem_t from_f32(float v) { return v; }
#elif UNISERVE_DTYPE == 1
using elem_t = __nv_bfloat16;
__device__ __forceinline__ float to_f32(elem_t v) { return __bfloat162float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2bfloat16(v); }
#elif UNISERVE_DTYPE == 2
using elem_t = __half;
__device__ __forceinline__ float to_f32(elem_t v) { return __half2float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2half(v); }
#endif

constexpr int kKeyHeads = UNISERVE_KEY_HEADS;
constexpr int kValueHeads = UNISERVE_VALUE_HEADS;
constexpr int kKeyDim = UNISERVE_KEY_DIM;
constexpr int kValueDim = UNISERVE_VALUE_DIM;
constexpr int kTileV = UNISERVE_TILE_V;
constexpr bool kValueRows = (UNISERVE_VALUE_ROWS != 0);
constexpr int kThreads = 128;  // 4 warps
constexpr float kL2Eps = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;

__device__ __forceinline__ void decay_and_step(
    float a, float b, float a_log, float dt_bias, float& exp_g, float& beta) {
  const float x = a + dt_bias;
  const float sp =
      (x > kSoftplusThreshold) ? x : (fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))));
  const float g = -expf(a_log) * sp;
  exp_g = expf(g);
  beta = 1.0f / (1.0f + expf(-b));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  }
  return v;
}

}  // namespace

// Grid: (VALUE_DIM / TILE_V, VALUE_HEADS, rows), Block: (128, 1, 1).
extern "C" __global__ void gdn_recurrent_kernel(
    const elem_t* __restrict__ query_ptr,
    const elem_t* __restrict__ key_ptr,
    const elem_t* __restrict__ value_ptr,
    const elem_t* __restrict__ a_ptr,
    const elem_t* __restrict__ b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* __restrict__ offsets_ptr,
    const int32_t* __restrict__ queries_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    const int32_t* __restrict__ blocks_ptr,
    const int32_t* __restrict__ checkpoints_ptr,
    const int32_t* __restrict__ checkpoint_blocks_ptr,
    const int32_t* __restrict__ token_blocks_ptr,
    float* __restrict__ state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t row_stride_i32,
    int32_t gate_stride_i32,
    int64_t block_stride,
    float scale,
    int32_t per_token,
    int32_t recurrent_tokens) {
  const int v_tile = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);
  const int v_base = v_tile * kTileV;
  const int key_head = head / (kValueHeads / kKeyHeads);
  const int tid = static_cast<int>(threadIdx.x);

  const int32_t first = offsets_ptr[row];
  const int32_t count = queries_ptr[row];
  // A row of more new tokens than the recurrence takes is the chunked rule's.
  if (count > recurrent_tokens) return;

  // A step of one stride lays each row's span out whole; the span's tokens past the row's
  // queries are no row's, and their outputs are finite zeros.
  {
    const elem_t zero = from_f32(0.0f);
    for (int32_t i = count; i < offsets_ptr[row + 1] - first; ++i) {
      const int64_t out_off =
          (static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim + v_base;
      if (tid < kTileV) {
        out_ptr[out_off + tid] = zero;
      }
    }
  }
  if (count <= 0) return;

  const int32_t block_id = blocks_ptr[row];
  if (block_id < 0) {
    const elem_t zero = from_f32(0.0f);
    for (int32_t i = 0; i < count; ++i) {
      const int64_t out_off =
          (static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim + v_base;
      if (tid < kTileV) {
        out_ptr[out_off + tid] = zero;
      }
    }
    return;
  }

  const int32_t end = seq_lens_ptr[row];
  const int32_t start = end - count;
  const int32_t checkpoint = checkpoints_ptr[row];
  const int64_t row_stride = static_cast<int64_t>(row_stride_i32);
  const int64_t gate_stride = static_cast<int64_t>(gate_stride_i32);
  const int64_t head_off = static_cast<int64_t>(head) * kKeyDim * kValueDim;
  float* const head_base = state_ptr + head_off;
  const int64_t live_off = static_cast<int64_t>(block_id) * block_stride;

  const float a_log = to_f32(a_log_ptr[head]);
  const float dt_bias = to_f32(dt_bias_ptr[head]);

  if constexpr (kValueRows) {
    // ---- ValueKey layout `[H, V, K]`: 4 warps, each lane owns 4 contiguous K elements ----
    static_assert(kKeyDim == 128, "ValueKey CUDA kernel expects KEY_DIM == 128");
    static_assert(kTileV % 4 == 0, "TILE_V must be a multiple of 4 warps");
    constexpr int kVPerWarp = kTileV / 4;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k0 = lane * 4;
    const int warp_v0 = v_base + warp * kVPerWarp;

    float4 s[kVPerWarp];
    if (start > 0) {
      const float* src = head_base + live_off;
#pragma unroll
      for (int vi = 0; vi < kVPerWarp; ++vi) {
        const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
        s[vi] = *reinterpret_cast<const float4*>(src + off);
      }
    } else {
#pragma unroll
      for (int vi = 0; vi < kVPerWarp; ++vi) {
        s[vi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }

    for (int32_t i = 0; i < count; ++i) {
      const int64_t tok = static_cast<int64_t>(first + i);
      const elem_t* q_row = query_ptr + tok * row_stride + static_cast<int64_t>(key_head) * kKeyDim;
      const elem_t* k_row = key_ptr + tok * row_stride + static_cast<int64_t>(key_head) * kKeyDim;
      const elem_t* v_row = value_ptr + tok * row_stride + static_cast<int64_t>(head) * kValueDim;

      float4 q4 = make_float4(
          to_f32(q_row[k0 + 0]), to_f32(q_row[k0 + 1]),
          to_f32(q_row[k0 + 2]), to_f32(q_row[k0 + 3]));
      float4 k4 = make_float4(
          to_f32(k_row[k0 + 0]), to_f32(k_row[k0 + 1]),
          to_f32(k_row[k0 + 2]), to_f32(k_row[k0 + 3]));

      const float q_ss = warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
      const float k_ss = warp_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
      const float q_inv = rsqrtf(q_ss + kL2Eps) * scale;
      const float k_inv = rsqrtf(k_ss + kL2Eps);
      q4.x *= q_inv; q4.y *= q_inv; q4.z *= q_inv; q4.w *= q_inv;
      k4.x *= k_inv; k4.y *= k_inv; k4.z *= k_inv; k4.w *= k_inv;

      const float a_val = to_f32(a_ptr[tok * gate_stride + head]);
      const float b_val = to_f32(b_ptr[tok * gate_stride + head]);
      float exp_g, beta;
      decay_and_step(a_val, b_val, a_log, dt_bias, exp_g, beta);

      const int64_t out_base = (tok * kValueHeads + head) * kValueDim + warp_v0;

#pragma unroll
      for (int vi = 0; vi < kVPerWarp; ++vi) {
        s[vi].x *= exp_g;
        s[vi].y *= exp_g;
        s[vi].z *= exp_g;
        s[vi].w *= exp_g;

        const float dot_k = warp_sum(
            k4.x * s[vi].x + k4.y * s[vi].y + k4.z * s[vi].z + k4.w * s[vi].w);
        const float v_val = to_f32(v_row[warp_v0 + vi]);
        const float delta = (v_val - dot_k) * beta;

        s[vi].x = fmaf(k4.x, delta, s[vi].x);
        s[vi].y = fmaf(k4.y, delta, s[vi].y);
        s[vi].z = fmaf(k4.z, delta, s[vi].z);
        s[vi].w = fmaf(k4.w, delta, s[vi].w);

        const float out_v = warp_sum(
            q4.x * s[vi].x + q4.y * s[vi].y + q4.z * s[vi].z + q4.w * s[vi].w);
        if (lane == 0) {
          out_ptr[out_base + vi] = from_f32(out_v);
        }
      }

      if (checkpoint == start + i + 1) {
        const int64_t kb_off = static_cast<int64_t>(checkpoint_blocks_ptr[row]) * block_stride;
        float* dst = head_base + kb_off;
#pragma unroll
        for (int vi = 0; vi < kVPerWarp; ++vi) {
          const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
          *reinterpret_cast<float4*>(dst + off) = s[vi];
        }
      }
      if (per_token != 0) {
        const int32_t tb = token_blocks_ptr[tok];
        if (tb >= 0) {
          float* dst = head_base + static_cast<int64_t>(tb) * block_stride;
#pragma unroll
          for (int vi = 0; vi < kVPerWarp; ++vi) {
            const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
            *reinterpret_cast<float4*>(dst + off) = s[vi];
          }
        }
      }
    }

    float* dst = head_base + live_off;
#pragma unroll
    for (int vi = 0; vi < kVPerWarp; ++vi) {
      const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
      *reinterpret_cast<float4*>(dst + off) = s[vi];
    }
  } else {
    // ---- KeyValue layout `[H, K, V]` (Qwen3.6): coalesced along V, split across K ----
    static_assert(kKeyDim == 128, "KeyValue CUDA kernel expects KEY_DIM == 128");
    static_assert(
        kTileV == 8 || kTileV == 16 || kTileV == 32,
        "TILE_V must be 8, 16, or 32 for KeyValue layout");
    constexpr int kKGroups = kThreads / kTileV;      // 16, 8, or 4
    constexpr int kKPerThread = kKeyDim / kKGroups;  // 8, 16, or 32
    constexpr int kKGroupsPerWarp = 32 / kTileV;     // 4, 2, or 1

    const int v_lane = tid & (kTileV - 1);
    const int k_group = tid / kTileV;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_start = k_group * kKPerThread;
    const int v_col = v_base + v_lane;

    __shared__ float sq[kKeyDim];
    __shared__ float sk[kKeyDim];
    __shared__ float s_norm_q[4];
    __shared__ float s_norm_k[4];
    __shared__ float s_red[4][kTileV];
    __shared__ float s_delta[kTileV];

    float s[kKPerThread];
    if (start > 0) {
      const float* src = head_base + live_off + v_col;
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        s[ki] = src[static_cast<int64_t>(k_start + ki) * kValueDim];
      }
    } else {
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        s[ki] = 0.0f;
      }
    }

    for (int32_t i = 0; i < count; ++i) {
      const int64_t tok = static_cast<int64_t>(first + i);
      const elem_t* q_row = query_ptr + tok * row_stride + static_cast<int64_t>(key_head) * kKeyDim;
      const elem_t* k_row = key_ptr + tok * row_stride + static_cast<int64_t>(key_head) * kKeyDim;
      const elem_t* v_row = value_ptr + tok * row_stride + static_cast<int64_t>(head) * kValueDim;

      // 128 threads load 128 Q and K elements coalesced and compute L2 norms.
      const float q_elem = to_f32(q_row[tid]);
      const float k_elem = to_f32(k_row[tid]);
      const float w_qss = warp_sum(q_elem * q_elem);
      const float w_kss = warp_sum(k_elem * k_elem);
      if (lane == 0) {
        s_norm_q[warp] = w_qss;
        s_norm_k[warp] = w_kss;
      }
      __syncthreads();

      const float total_qss = s_norm_q[0] + s_norm_q[1] + s_norm_q[2] + s_norm_q[3];
      const float total_kss = s_norm_k[0] + s_norm_k[1] + s_norm_k[2] + s_norm_k[3];
      sq[tid] = q_elem * rsqrtf(total_qss + kL2Eps) * scale;
      sk[tid] = k_elem * rsqrtf(total_kss + kL2Eps);
      __syncthreads();

      const float a_val = to_f32(a_ptr[tok * gate_stride + head]);
      const float b_val = to_f32(b_ptr[tok * gate_stride + head]);
      float exp_g, beta;
      decay_and_step(a_val, b_val, a_log, dt_bias, exp_g, beta);

      // Decay state and compute partial k^T S.
      float partial_k = 0.0f;
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        s[ki] *= exp_g;
        partial_k = fmaf(sk[k_start + ki], s[ki], partial_k);
      }

      // Reduce partial_k across K-groups sharing `v_lane`.
      if constexpr (kKGroupsPerWarp >= 2) {
        partial_k += __shfl_xor_sync(0xFFFFFFFFu, partial_k, kTileV);
      }
      if constexpr (kKGroupsPerWarp >= 4) {
        partial_k += __shfl_xor_sync(0xFFFFFFFFu, partial_k, kTileV * 2);
      }
      if (lane < kTileV) {
        s_red[warp][lane] = partial_k;
      }
      __syncthreads();

      if (tid < kTileV) {
        const float recalled =
            s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        const float v_val = to_f32(v_row[v_base + tid]);
        s_delta[tid] = (v_val - recalled) * beta;
      }
      __syncthreads();

      // Update state and compute partial q^T S.
      const float delta = s_delta[v_lane];
      float partial_q = 0.0f;
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        s[ki] = fmaf(sk[k_start + ki], delta, s[ki]);
        partial_q = fmaf(sq[k_start + ki], s[ki], partial_q);
      }

      if constexpr (kKGroupsPerWarp >= 2) {
        partial_q += __shfl_xor_sync(0xFFFFFFFFu, partial_q, kTileV);
      }
      if constexpr (kKGroupsPerWarp >= 4) {
        partial_q += __shfl_xor_sync(0xFFFFFFFFu, partial_q, kTileV * 2);
      }
      if (lane < kTileV) {
        s_red[warp][lane] = partial_q;
      }
      __syncthreads();

      if (tid < kTileV) {
        const float out_v =
            s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        out_ptr[(tok * kValueHeads + head) * kValueDim + v_base + tid] = from_f32(out_v);
      }

      if (checkpoint == start + i + 1) {
        const int64_t kb_off = static_cast<int64_t>(checkpoint_blocks_ptr[row]) * block_stride;
        float* dst = head_base + kb_off + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          dst[static_cast<int64_t>(k_start + ki) * kValueDim] = s[ki];
        }
      }
      if (per_token != 0) {
        const int32_t tb = token_blocks_ptr[tok];
        if (tb >= 0) {
          float* dst = head_base + static_cast<int64_t>(tb) * block_stride + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerThread; ++ki) {
            dst[static_cast<int64_t>(k_start + ki) * kValueDim] = s[ki];
          }
        }
      }
    }

    float* dst = head_base + live_off + v_col;
#pragma unroll
    for (int ki = 0; ki < kKPerThread; ++ki) {
      dst[static_cast<int64_t>(k_start + ki) * kValueDim] = s[ki];
    }
  }
}
