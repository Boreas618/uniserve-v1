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
//
// `state_ptr` is the field's view of the whole device arena; a request's state is the page at
// byte offset `pages_ptr[row]` (`checkpoint_pages_ptr[row]` for its checkpoint, and
// `token_pages_ptr[token]` for the state after a token of a verification), as
// `gated_delta_rule.py` states the contract.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#ifndef EVOSERVE_DTYPE
#define EVOSERVE_DTYPE 1  // 0 = fp32, 1 = bf16, 2 = fp16
#endif
#ifndef EVOSERVE_STATE_DTYPE
#define EVOSERVE_STATE_DTYPE 0  // 0 = fp32, 1 = bf16
#endif
#ifndef EVOSERVE_KEY_HEADS
#define EVOSERVE_KEY_HEADS 4
#endif
#ifndef EVOSERVE_VALUE_HEADS
#define EVOSERVE_VALUE_HEADS 8
#endif
#ifndef EVOSERVE_KEY_DIM
#define EVOSERVE_KEY_DIM 128
#endif
#ifndef EVOSERVE_VALUE_DIM
#define EVOSERVE_VALUE_DIM 128
#endif
#ifndef EVOSERVE_TILE_V
#define EVOSERVE_TILE_V 16
#endif
#ifndef EVOSERVE_VALUE_ROWS
#define EVOSERVE_VALUE_ROWS 0
#endif

namespace {

#if EVOSERVE_DTYPE == 0
using elem_t = float;
__device__ __forceinline__ float to_f32(elem_t v) { return v; }
__device__ __forceinline__ elem_t from_f32(float v) { return v; }
#elif EVOSERVE_DTYPE == 1
using elem_t = __nv_bfloat16;
__device__ __forceinline__ float to_f32(elem_t v) { return __bfloat162float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2bfloat16(v); }
#elif EVOSERVE_DTYPE == 2
using elem_t = __half;
__device__ __forceinline__ float to_f32(elem_t v) { return __half2float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2half(v); }
#endif

// Recurrent state storage type in HBM (`float` or `__nv_bfloat16`). All inner-loop recurrence
// state and arithmetic stay in FP32 registers; conversion occurs strictly at HBM load/store.
#if EVOSERVE_STATE_DTYPE == 0
using state_t = float;
__device__ __forceinline__ float state_to_f32(state_t v) { return v; }
__device__ __forceinline__ state_t f32_to_state(float v) { return v; }
__device__ __forceinline__ float4 load_state4(const state_t* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}
__device__ __forceinline__ void store_state4(state_t* ptr, float4 v) {
  *reinterpret_cast<float4*>(ptr) = v;
}
__device__ __forceinline__ float2 load_state2(const state_t* ptr) {
  return *reinterpret_cast<const float2*>(ptr);
}
__device__ __forceinline__ void store_state2(state_t* ptr, float2 v) {
  *reinterpret_cast<float2*>(ptr) = v;
}
#elif EVOSERVE_STATE_DTYPE == 1
using state_t = __nv_bfloat16;
__device__ __forceinline__ float state_to_f32(state_t v) { return __bfloat162float(v); }
__device__ __forceinline__ state_t f32_to_state(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float4 load_state4(const state_t* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ void store_state4(state_t* ptr, float4 v) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const uint32_t*>(&lo);
  raw.y = *reinterpret_cast<const uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(ptr) = raw;
}
__device__ __forceinline__ float2 load_state2(const state_t* ptr) {
  const uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}
__device__ __forceinline__ void store_state2(state_t* ptr, float2 v) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(v.x, v.y);
  *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<const uint32_t*>(&packed);
}
#endif

constexpr int kKeyHeads = EVOSERVE_KEY_HEADS;
constexpr int kValueHeads = EVOSERVE_VALUE_HEADS;
constexpr int kKeyDim = EVOSERVE_KEY_DIM;
constexpr int kValueDim = EVOSERVE_VALUE_DIM;
constexpr int kTileV = EVOSERVE_TILE_V;
constexpr bool kValueRows = (EVOSERVE_VALUE_ROWS != 0);
constexpr int kThreads = 128;  // 4 warps
constexpr float kL2Eps = 1e-6f;
constexpr float kSoftplusThreshold = 20.0f;

__device__ __forceinline__ void decay_and_step(
    float a, float b, float neg_exp_a_log, float dt_bias, float& exp_g, float& beta) {
  const float x = a + dt_bias;
  const float sp =
      (x > kSoftplusThreshold) ? x : (fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))));
  const float g = neg_exp_a_log * sp;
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

// The element of `state_ptr`, the field's view of the device arena, at which the page at byte
// offset `page` starts. The page columns hold u64 byte offsets read as `int64_t`: a caller tests
// `page < 0` (`u64::MAX`, no page) first. Every page is 256-byte aligned, so the division is
// exact and the vector state accesses below stay aligned.
__device__ __forceinline__ int64_t page_elements(int64_t page) {
  return page / static_cast<int64_t>(sizeof(state_t));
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
    const int64_t* __restrict__ pages_ptr,
    const int32_t* __restrict__ checkpoints_ptr,
    const int64_t* __restrict__ checkpoint_pages_ptr,
    const int64_t* __restrict__ token_pages_ptr,
    state_t* __restrict__ state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t row_stride_i32,
    int32_t gate_stride_i32,
    float scale,
    int32_t per_token,
    int32_t recurrent_tokens,
    int32_t tokens) {
  const int v_tile = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);
  const int v_base = v_tile * kTileV;
  const int key_head = head / (kValueHeads / kKeyHeads);
  const int tid = static_cast<int>(threadIdx.x);

  // Packed prefill buckets may pad `tokens` past `offsets_ptr[rows]`; zero those tail slots
  // across the grid so downstream elementwise ops never read uninitialized scratch memory.
  {
    const int32_t active = offsets_ptr[gridDim.z];
    if (active < tokens && tid < kTileV) {
      const elem_t zero = from_f32(0.0f);
      for (int32_t tok = active + row; tok < tokens; tok += static_cast<int32_t>(gridDim.z)) {
        const int64_t out_off =
            (static_cast<int64_t>(tok) * kValueHeads + head) * kValueDim + v_base;
        out_ptr[out_off + tid] = zero;
      }
    }
  }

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

  const int64_t page = pages_ptr[row];
  if (page < 0) {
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
  state_t* const head_base = state_ptr + head_off;
  const int64_t live_off = page_elements(page);

  const float neg_exp_a_log = -expf(to_f32(a_log_ptr[head]));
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
      const state_t* src = head_base + live_off;
#pragma unroll
      for (int vi = 0; vi < kVPerWarp; ++vi) {
        const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
        s[vi] = load_state4(src + off);
      }
    } else {
#pragma unroll
      for (int vi = 0; vi < kVPerWarp; ++vi) {
        s[vi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }

#if __CUDA_ARCH__ >= 900
    // Overlap initial state load with upstream `causal_conv1d`; wait before reading q/k/v/a/b.
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    for (int32_t i = 0; i < count; ++i) {
      const int64_t tok = static_cast<int64_t>(first + i);
      const elem_t* q_row = query_ptr + tok * row_stride + static_cast<int64_t>(key_head) * kKeyDim;
      const elem_t* k_row = key_ptr + tok * row_stride + static_cast<int64_t>(key_head) * kKeyDim;
      const elem_t* v_row = value_ptr + tok * row_stride + static_cast<int64_t>(head) * kValueDim;

      float4 q4;
      float4 k4;
#if EVOSERVE_DTYPE == 1
      {
        const uint2 rq = *reinterpret_cast<const uint2*>(q_row + k0);
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rq.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rq.y));
        q4 = make_float4(q01.x, q01.y, q23.x, q23.y);

        const uint2 rk = *reinterpret_cast<const uint2*>(k_row + k0);
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.y));
        k4 = make_float4(k01.x, k01.y, k23.x, k23.y);
      }
#else
      q4 = make_float4(
          to_f32(q_row[k0 + 0]), to_f32(q_row[k0 + 1]),
          to_f32(q_row[k0 + 2]), to_f32(q_row[k0 + 3]));
      k4 = make_float4(
          to_f32(k_row[k0 + 0]), to_f32(k_row[k0 + 1]),
          to_f32(k_row[k0 + 2]), to_f32(k_row[k0 + 3]));
#endif

      const float q_ss = warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
      const float k_ss = warp_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
      const float q_inv = rsqrtf(q_ss + kL2Eps) * scale;
      const float k_inv = rsqrtf(k_ss + kL2Eps);
      q4.x *= q_inv; q4.y *= q_inv; q4.z *= q_inv; q4.w *= q_inv;
      k4.x *= k_inv; k4.y *= k_inv; k4.z *= k_inv; k4.w *= k_inv;

      // Compute scalar gate decay/step once on lane 0 and broadcast to avoid 32x redundant SFU
      // `expf`/`log1pf` traffic per warp while keeping bit-identical FP32 gate values.
      float exp_g = 0.0f;
      float beta = 0.0f;
      if (lane == 0) {
        const float a_val = to_f32(a_ptr[tok * gate_stride + head]);
        const float b_val = to_f32(b_ptr[tok * gate_stride + head]);
        decay_and_step(a_val, b_val, neg_exp_a_log, dt_bias, exp_g, beta);
      }
      exp_g = __shfl_sync(0xFFFFFFFFu, exp_g, 0);
      beta = __shfl_sync(0xFFFFFFFFu, beta, 0);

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
#if EVOSERVE_STATE_DTYPE == 1
        // Match single-token HBM state quantization after every token so multi-token speculative
        // verification (`count > 1`) is bit-for-bit identical to step-by-step decoding (`count == 1`).
        const float2 q01 = __bfloat1622float2(__floats2bfloat162_rn(s[vi].x, s[vi].y));
        const float2 q23 = __bfloat1622float2(__floats2bfloat162_rn(s[vi].z, s[vi].w));
        s[vi] = make_float4(q01.x, q01.y, q23.x, q23.y);
#endif
      }

      if (checkpoint == start + i + 1) {
        const int64_t kb_off = page_elements(checkpoint_pages_ptr[row]);
        state_t* dst = head_base + kb_off;
#pragma unroll
        for (int vi = 0; vi < kVPerWarp; ++vi) {
          const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
          store_state4(dst + off, s[vi]);
        }
      }
      if (per_token != 0) {
        const int64_t token_page = token_pages_ptr[tok];
        if (token_page >= 0) {
          state_t* dst = head_base + page_elements(token_page);
#pragma unroll
          for (int vi = 0; vi < kVPerWarp; ++vi) {
            const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
            store_state4(dst + off, s[vi]);
          }
        }
      }
    }

    // Release downstream `gated_rms_norm` once all token outputs are written, overlapping state
    // writeback when `!already_live`.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    // When a verification step aliases its final token's state page to the live `page`,
    // the loop above has already written the post-step state directly to `live_off`.
    const bool already_live =
        (per_token != 0) && (token_pages_ptr[static_cast<int64_t>(first + count - 1)] == page);
    if (!already_live) {
      state_t* dst = head_base + live_off;
#pragma unroll
      for (int vi = 0; vi < kVPerWarp; ++vi) {
        const int64_t off = static_cast<int64_t>(warp_v0 + vi) * kKeyDim + k0;
        store_state4(dst + off, s[vi]);
      }
    }
  } else {
    // ---- KeyValue layout `[H, K, V]` (Qwen3.6): vectorized along V, split across K ----
    static_assert(kKeyDim == 128, "KeyValue CUDA kernel expects KEY_DIM == 128");
    static_assert(
        kTileV == 8 || kTileV == 16 || kTileV == 32 || kTileV == 64,
        "TILE_V must be 8, 16, 32, or 64 for KeyValue layout");
    constexpr int kVecV = (kTileV >= 16) ? 4 : 2;
    constexpr int kVLanes = kTileV / kVecV;            // 4, 4, 8, or 16
    constexpr int kKGroups = kThreads / kVLanes;       // 32, 32, 16, or 8
    constexpr int kKPerThread = kKeyDim / kKGroups;    // 4, 4, 8, or 16
    constexpr int kKGroupsPerWarp = 32 / kVLanes;      // 8, 8, 4, or 2

    const int v_lane = tid & (kVLanes - 1);
    const int k_group = tid / kVLanes;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_start = k_group * kKPerThread;
    const int v_col = v_base + v_lane * kVecV;

    __shared__ float sq[kKeyDim];
    __shared__ float sk[kKeyDim];
    __shared__ float s_norm_q[4];
    __shared__ float s_norm_k[4];
    __shared__ float s_gate[2];
    __shared__ float s_red[4][kTileV];
    __shared__ float s_delta[kTileV];

    float s[kKPerThread][kVecV];
    if (start > 0) {
      const state_t* src = head_base + live_off + v_col;
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        const state_t* row_src = src + static_cast<int64_t>(k_start + ki) * kValueDim;
        if constexpr (kVecV == 4) {
          const float4 v4 = load_state4(row_src);
          s[ki][0] = v4.x;
          s[ki][1] = v4.y;
          s[ki][2] = v4.z;
          s[ki][3] = v4.w;
        } else {
          const float2 v2 = load_state2(row_src);
          s[ki][0] = v2.x;
          s[ki][1] = v2.y;
        }
      }
    } else {
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s[ki][vi] = 0.0f;
        }
      }
    }

#if __CUDA_ARCH__ >= 900
    // Overlap initial vectorized state load with upstream `causal_conv1d`; wait before reading
    // q/k/v/a/b.
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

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
      if (tid == 0) {
        const float a_val = to_f32(a_ptr[tok * gate_stride + head]);
        const float b_val = to_f32(b_ptr[tok * gate_stride + head]);
        float eg, bt;
        decay_and_step(a_val, b_val, neg_exp_a_log, dt_bias, eg, bt);
        s_gate[0] = eg;
        s_gate[1] = bt;
      }
      __syncthreads();

      const float total_qss = s_norm_q[0] + s_norm_q[1] + s_norm_q[2] + s_norm_q[3];
      const float total_kss = s_norm_k[0] + s_norm_k[1] + s_norm_k[2] + s_norm_k[3];
      sq[tid] = q_elem * rsqrtf(total_qss + kL2Eps) * scale;
      sk[tid] = k_elem * rsqrtf(total_kss + kL2Eps);
      __syncthreads();

      const float exp_g = s_gate[0];
      const float beta = s_gate[1];

      // Decay state and compute partial k^T S across `kVecV` contiguous value columns.
      float partial_k[kVecV];
#pragma unroll
      for (int vi = 0; vi < kVecV; ++vi) {
        partial_k[vi] = 0.0f;
      }
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        const float sk_val = sk[k_start + ki];
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s[ki][vi] *= exp_g;
          partial_k[vi] = fmaf(sk_val, s[ki][vi], partial_k[vi]);
        }
      }

      // Reduce partial_k across K-groups sharing `v_lane`.
#pragma unroll
      for (int vi = 0; vi < kVecV; ++vi) {
        if constexpr (kKGroupsPerWarp >= 2) {
          partial_k[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_k[vi], kVLanes);
        }
        if constexpr (kKGroupsPerWarp >= 4) {
          partial_k[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_k[vi], kVLanes * 2);
        }
        if constexpr (kKGroupsPerWarp >= 8) {
          partial_k[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_k[vi], kVLanes * 4);
        }
      }
      if (lane < kVLanes) {
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s_red[warp][lane * kVecV + vi] = partial_k[vi];
        }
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
      float delta[kVecV];
      float partial_q[kVecV];
#pragma unroll
      for (int vi = 0; vi < kVecV; ++vi) {
        delta[vi] = s_delta[v_lane * kVecV + vi];
        partial_q[vi] = 0.0f;
      }
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        const float sk_val = sk[k_start + ki];
        const float sq_val = sq[k_start + ki];
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s[ki][vi] = fmaf(sk_val, delta[vi], s[ki][vi]);
          partial_q[vi] = fmaf(sq_val, s[ki][vi], partial_q[vi]);
        }
#if EVOSERVE_STATE_DTYPE == 1
        // Quantize carried state to BF16 after computing this token's output so multi-token
        // verification (`count > 1`) matches single-token decode (`count == 1`) bit-for-bit.
        if constexpr (kVecV == 4) {
          const float2 q0 = __bfloat1622float2(__floats2bfloat162_rn(s[ki][0], s[ki][1]));
          const float2 q1 = __bfloat1622float2(__floats2bfloat162_rn(s[ki][2], s[ki][3]));
          s[ki][0] = q0.x;
          s[ki][1] = q0.y;
          s[ki][2] = q1.x;
          s[ki][3] = q1.y;
        } else {
          const float2 q0 = __bfloat1622float2(__floats2bfloat162_rn(s[ki][0], s[ki][1]));
          s[ki][0] = q0.x;
          s[ki][1] = q0.y;
        }
#endif
      }

#pragma unroll
      for (int vi = 0; vi < kVecV; ++vi) {
        if constexpr (kKGroupsPerWarp >= 2) {
          partial_q[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_q[vi], kVLanes);
        }
        if constexpr (kKGroupsPerWarp >= 4) {
          partial_q[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_q[vi], kVLanes * 2);
        }
        if constexpr (kKGroupsPerWarp >= 8) {
          partial_q[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_q[vi], kVLanes * 4);
        }
      }
      if (lane < kVLanes) {
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s_red[warp][lane * kVecV + vi] = partial_q[vi];
        }
      }
      __syncthreads();

      if (tid < kTileV) {
        const float out_v =
            s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        out_ptr[(tok * kValueHeads + head) * kValueDim + v_base + tid] = from_f32(out_v);
      }

      if (checkpoint == start + i + 1) {
        const int64_t kb_off = page_elements(checkpoint_pages_ptr[row]);
        state_t* dst = head_base + kb_off + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          state_t* row_dst = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
          if constexpr (kVecV == 4) {
            store_state4(row_dst, make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]));
          } else {
            store_state2(row_dst, make_float2(s[ki][0], s[ki][1]));
          }
        }
      }
      if (per_token != 0) {
        const int64_t token_page = token_pages_ptr[tok];
        if (token_page >= 0) {
          state_t* dst = head_base + page_elements(token_page) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerThread; ++ki) {
            state_t* row_dst = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
            if constexpr (kVecV == 4) {
              store_state4(row_dst, make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]));
            } else {
              store_state2(row_dst, make_float2(s[ki][0], s[ki][1]));
            }
          }
        }
      }
    }

    // Release downstream `gated_rms_norm` once all token outputs are written, overlapping live
    // state writeback when `!already_live`.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    const bool already_live =
        (per_token != 0) && (token_pages_ptr[static_cast<int64_t>(first + count - 1)] == page);
    if (!already_live) {
      state_t* dst = head_base + live_off + v_col;
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        state_t* row_dst = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
        if constexpr (kVecV == 4) {
          store_state4(row_dst, make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]));
        } else {
          store_state2(row_dst, make_float2(s[ki][0], s[ki][1]));
        }
      }
    }
  }
}

// Fused recurrent Gated Delta Rule + Gated RMS Norm (`KeyValue` layout `[H, K=128, V=128]`).
//
// Owns the full `V = 128` row of one `(head, request)` pair in one 256-thread (8-warp) CTA:
// 32 lanes x 4 V-elements = 128 V-elements per warp, 16 K-rows per warp (`64` FP32 state
// registers/thread, zero spills, no pre-loop barrier), zero-bank-conflict `float4` shared
// reductions, and deferred final-token `MATRICES` (`checkpoint` / `per_token` / `live`)
// writebacks after `griddepcontrol.launch_dependents` so `out_proj` starts immediately via PDL.
//
// Grid: (1, VALUE_HEADS, rows), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) gdn_recurrent_norm_kernel(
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
    const int64_t* __restrict__ pages_ptr,
    const int32_t* __restrict__ checkpoints_ptr,
    const int64_t* __restrict__ checkpoint_pages_ptr,
    const int64_t* __restrict__ token_pages_ptr,
    state_t* __restrict__ state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t row_stride_i32,
    int32_t gate_stride_i32,
    float scale,
    int32_t per_token,
    int32_t recurrent_tokens,
    int32_t tokens,
    const elem_t* __restrict__ z_ptr,
    const elem_t* __restrict__ norm_weight_ptr,
    int32_t z_stride_i32,
    float norm_eps,
    int32_t sigmoid_gate) {
  if constexpr (!kValueRows && kKeyDim == 128 && kValueDim == 128) {
    constexpr int kNormWarps = 8;
    constexpr int kKPerWarp = kKeyDim / kNormWarps;  // 16
    constexpr int kVecV = 4;                         // 32 lanes * 4 == 128

    const int head = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.z);
    const int key_head = head / (kValueHeads / kKeyHeads);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_start = warp * kKPerWarp;
    const int v_col = lane * kVecV;

    // Zero any tail padding tokens past `offsets_ptr[rows]` so outputs remain deterministic.
    {
      const int32_t active = offsets_ptr[gridDim.z];
      if (active < tokens && tid < kValueDim) {
        const elem_t zero = from_f32(0.0f);
        for (int32_t tok = active + row; tok < tokens; tok += static_cast<int32_t>(gridDim.z)) {
          const int64_t out_off =
              (static_cast<int64_t>(tok) * kValueHeads + head) * kValueDim;
          out_ptr[out_off + tid] = zero;
        }
      }
    }

    const int32_t first = offsets_ptr[row];
    const int32_t count = queries_ptr[row];
    if (count > recurrent_tokens) return;

    {
      const elem_t zero = from_f32(0.0f);
      for (int32_t i = count; i < offsets_ptr[row + 1] - first; ++i) {
        const int64_t out_off =
            (static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim;
        if (tid < kValueDim) {
          out_ptr[out_off + tid] = zero;
        }
      }
    }
    if (count <= 0) return;

    const int64_t page = pages_ptr[row];
    if (page < 0) {
      const elem_t zero = from_f32(0.0f);
      for (int32_t i = 0; i < count; ++i) {
        const int64_t out_off =
            (static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim;
        if (tid < kValueDim) {
          out_ptr[out_off + tid] = zero;
        }
      }
      return;
    }

    const int32_t start_init = seq_lens_ptr[row] - count;

    __shared__ float sq[kKeyDim];
    __shared__ float sk[kKeyDim];
    __shared__ alignas(16) float sv[kValueDim];
    __shared__ float s_norm_q[4];
    __shared__ float s_norm_k[4];
    __shared__ float s_norm_out[4];
    __shared__ float s_gate[2];
    __shared__ alignas(16) float s_red_k[kNormWarps][kValueDim];
    __shared__ alignas(16) float s_red_q[kNormWarps][kValueDim];

    // Prefetch static norm weight (warps 0..3) and scalar gate constants (lane 0) in registers
    // before waiting on `causal_conv1d`; no pre-loop `__syncthreads()` required.
    const float norm_w = (tid < kValueDim) ? to_f32(norm_weight_ptr[tid]) : 0.0f;
    float neg_exp_a_log = 0.0f;
    float dt_bias = 0.0f;
    if (tid == 0) {
      neg_exp_a_log = -expf(to_f32(a_log_ptr[head]));
      dt_bias = to_f32(dt_bias_ptr[head]);
    }

    float s[kKPerWarp][kVecV];
    if (start_init > 0) {
      const state_t* src = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim +
                           page_elements(page) + v_col;
#pragma unroll
      for (int ki = 0; ki < kKPerWarp; ++ki) {
        const state_t* row_src = src + static_cast<int64_t>(k_start + ki) * kValueDim;
        const float4 v4 = load_state4(row_src);
        s[ki][0] = v4.x;
        s[ki][1] = v4.y;
        s[ki][2] = v4.z;
        s[ki][3] = v4.w;
      }
    } else {
#pragma unroll
      for (int ki = 0; ki < kKPerWarp; ++ki) {
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s[ki][vi] = 0.0f;
        }
      }
    }

#if __CUDA_ARCH__ >= 900
    // Overlap initial state load and norm weight prefetch with upstream `causal_conv1d`.
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    for (int32_t i = 0; i < count; ++i) {
      const int32_t tok_i32 = first + i;

      // Load Q + V (warps 0..3), K (warps 4..7), and scalar gate (tid 0) concurrently.
      if (tid < 128) {
        const elem_t* q_row = query_ptr + tok_i32 * row_stride_i32 + key_head * kKeyDim;
        const elem_t* v_row = value_ptr + tok_i32 * row_stride_i32 + head * kValueDim;
        const float q_elem = to_f32(q_row[tid]);
        sv[tid] = to_f32(v_row[tid]);
        sq[tid] = q_elem;
        const float w_qss = warp_sum(q_elem * q_elem);
        if (lane == 0) {
          s_norm_q[warp] = w_qss;
        }
        if (tid == 0) {
          const float a_val = to_f32(a_ptr[tok_i32 * gate_stride_i32 + head]);
          const float b_val = to_f32(b_ptr[tok_i32 * gate_stride_i32 + head]);
          float eg, bt;
          decay_and_step(a_val, b_val, neg_exp_a_log, dt_bias, eg, bt);
          s_gate[0] = eg;
          s_gate[1] = bt;
        }
      } else {
        const int idx = tid - 128;
        const elem_t* k_row = key_ptr + tok_i32 * row_stride_i32 + key_head * kKeyDim;
        const float k_elem = to_f32(k_row[idx]);
        sk[idx] = k_elem;
        const float w_kss = warp_sum(k_elem * k_elem);
        if (lane == 0) {
          s_norm_k[warp - 4] = w_kss;
        }
      }
      __syncthreads();

      const float k_inv =
          rsqrtf((s_norm_k[0] + s_norm_k[1]) + (s_norm_k[2] + s_norm_k[3]) + kL2Eps);
      const float exp_g = s_gate[0];

      float partial_k[kVecV] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int ki = 0; ki < kKPerWarp; ++ki) {
        const float sk_val = sk[k_start + ki] * k_inv;
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s[ki][vi] *= exp_g;
          partial_k[vi] = fmaf(sk_val, s[ki][vi], partial_k[vi]);
        }
      }
      *reinterpret_cast<float4*>(&s_red_k[warp][v_col]) =
          make_float4(partial_k[0], partial_k[1], partial_k[2], partial_k[3]);
      __syncthreads();

      // Zero-bank-conflict `LDS.128` reduction across 8 warps, update state, compute `partial_q`.
      float4 rec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int w = 0; w < kNormWarps; ++w) {
        const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_col]);
        rec.x += pk.x;
        rec.y += pk.y;
        rec.z += pk.z;
        rec.w += pk.w;
      }
      const float4 v4 = *reinterpret_cast<const float4*>(&sv[v_col]);
      const float beta = s_gate[1];
      const float delta[kVecV] = {
          (v4.x - rec.x) * beta,
          (v4.y - rec.y) * beta,
          (v4.z - rec.z) * beta,
          (v4.w - rec.w) * beta,
      };

      const float q_inv =
          rsqrtf((s_norm_q[0] + s_norm_q[1]) + (s_norm_q[2] + s_norm_q[3]) + kL2Eps) * scale;
      float partial_q[kVecV] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int ki = 0; ki < kKPerWarp; ++ki) {
        const float sk_val = sk[k_start + ki] * k_inv;
        const float sq_val = sq[k_start + ki] * q_inv;
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          const float updated = fmaf(sk_val, delta[vi], s[ki][vi]);
          s[ki][vi] = updated;
          partial_q[vi] = fmaf(sq_val, updated, partial_q[vi]);
        }
#if EVOSERVE_STATE_DTYPE == 1
        const float2 q0 = __bfloat1622float2(__floats2bfloat162_rn(s[ki][0], s[ki][1]));
        const float2 q1 = __bfloat1622float2(__floats2bfloat162_rn(s[ki][2], s[ki][3]));
        s[ki][0] = q0.x;
        s[ki][1] = q0.y;
        s[ki][2] = q1.x;
        s[ki][3] = q1.y;
#endif
      }
      *reinterpret_cast<float4*>(&s_red_q[warp][v_col]) =
          make_float4(partial_q[0], partial_q[1], partial_q[2], partial_q[3]);
      __syncthreads();

      // Fused gated RMS norm over the full `V = 128` head output (`norm_before_gate`) on warps
      // 0..3 using a 4-warp named barrier (`bar.sync 1, 128`), while warps 4..7 proceed directly
      // to intermediate (`i + 1 < count`) `MATRICES` state writebacks concurrently.
      if (tid < kValueDim) {
        float raw_v = 0.0f;
#pragma unroll
        for (int w = 0; w < kNormWarps; ++w) {
          raw_v += s_red_q[w][tid];
        }
        const float g_val =
            to_f32(z_ptr[tok_i32 * z_stride_i32 + head * kValueDim + tid]);
        const float x_v = to_f32(from_f32(raw_v));
        const float w_ss = warp_sum(x_v * x_v);
        if (lane == 0) {
          s_norm_out[warp] = w_ss;
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");

        const float total_ss =
            (s_norm_out[0] + s_norm_out[1]) + (s_norm_out[2] + s_norm_out[3]);
        const float inv_rms =
            rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
        const float opened = 1.0f / (1.0f + __expf(-g_val));
        const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
        const float y = (x_v * inv_rms * norm_w) * gated;
        out_ptr[(static_cast<int64_t>(tok_i32) * kValueHeads + head) * kValueDim + tid] =
            from_f32(y);
      }

      if (i + 1 < count) {
        state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;
        if (per_token != 0) {
          const int64_t token_page = token_pages_ptr[tok_i32];
          if (token_page >= 0) {
            state_t* dst = head_base + page_elements(token_page) + v_col;
#pragma unroll
            for (int ki = 0; ki < kKPerWarp; ++ki) {
              store_state4(
                  dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                  make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]));
            }
          }
        }
        if (checkpoints_ptr[row] == (seq_lens_ptr[row] - count) + i + 1) {
          state_t* dst =
              head_base + page_elements(checkpoint_pages_ptr[row]) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            store_state4(
                dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]));
          }
        }
      }
    }

    // Ensure warps 0..3 finish writing `out_ptr` before releasing downstream `out_proj` GEMM,
    // overlapping final-token `MATRICES` (`checkpoint` / `per_token` / `live`) writebacks via PDL.
    __syncthreads();
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;

    const int32_t end = seq_lens_ptr[row];
    const int32_t checkpoint = checkpoints_ptr[row];
    const int32_t last_tok_i32 = first + count - 1;
    const int64_t last_page = (per_token != 0) ? token_pages_ptr[last_tok_i32] : -1;
    const bool already_live = (per_token != 0) && (last_page == page);
    const int64_t out_pages[3] = {
        (checkpoint == end) ? checkpoint_pages_ptr[row] : -1,
        last_page,
        already_live ? -1 : page,
    };
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      if (out_pages[b] >= 0) {
        state_t* dst = head_base + page_elements(out_pages[b]) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          state_t* row_dst = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
          store_state4(row_dst, make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]));
        }
      }
    }
  }
}
