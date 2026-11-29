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
// `gated_delta_rule.py` states the contract. The kernels that fuse the causal convolution in front
// of the rule also read and write the convolution's window, the `WINDOW` field, through
// `conv_state_ptr` (that field's view of the arena) at the byte offsets of its own page columns
// (`conv_pages_ptr`, `conv_checkpoint_pages_ptr`, `conv_token_pages_ptr`), as
// `causal_conv1d_cuda.cu` does.
//
// The activations, gates and row metadata are read only after `griddepcontrol.wait`, with ordinary
// coherent loads, so they are not `__restrict__`: the compiler would otherwise turn their reads
// into read-only-path (`ld.global.nc`) loads, which may be served from a non-coherent line fetched
// before the predecessor's writes and which `ptxas` may move above the wait. The model parameters
// (`a_log`, `dt_bias`, the norm and convolution weights) stay `__restrict__`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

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
#ifndef EVOSERVE_CLUSTER_V
#define EVOSERVE_CLUSTER_V 1
#endif

namespace {

#if EVOSERVE_DTYPE == 0
using elem_t = float;
__device__ __forceinline__ float to_f32(elem_t v) { return v; }
__device__ __forceinline__ elem_t from_f32(float v) { return v; }
[[maybe_unused]] __device__ __forceinline__ float smem_to_f32(float v) { return v; }
#elif EVOSERVE_DTYPE == 1
using elem_t = __nv_bfloat16;
__device__ __forceinline__ float to_f32(elem_t v) { return __bfloat162float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2bfloat16(v); }
[[maybe_unused]] __device__ __forceinline__ float smem_to_f32(float v) { return v; }
[[maybe_unused]] __device__ __forceinline__ float smem_to_f32(elem_t v) { return to_f32(v); }
#elif EVOSERVE_DTYPE == 2
using elem_t = __half;
__device__ __forceinline__ float to_f32(elem_t v) { return __half2float(v); }
__device__ __forceinline__ elem_t from_f32(float v) { return __float2half(v); }
[[maybe_unused]] __device__ __forceinline__ float smem_to_f32(float v) { return v; }
[[maybe_unused]] __device__ __forceinline__ float smem_to_f32(elem_t v) { return to_f32(v); }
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
__device__ __forceinline__ void store_state4_cs(state_t* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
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
__device__ __forceinline__ void store_state4_cs(state_t* ptr, float4 v) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  const uint32_t x = *reinterpret_cast<const uint32_t*>(&lo);
  const uint32_t y = *reinterpret_cast<const uint32_t*>(&hi);
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
               :: "l"(ptr), "r"(x), "r"(y)
               : "memory");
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
constexpr int kClusterV = EVOSERVE_CLUSTER_V;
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
    const elem_t* query_ptr,
    const elem_t* key_ptr,
    const elem_t* value_ptr,
    const elem_t* a_ptr,
    const elem_t* b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    const int64_t* token_pages_ptr,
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

  // The gate constants are model parameters: fetch them while the upstream grid drains.
  const float neg_exp_a_log = -expf(to_f32(a_log_ptr[head]));
  const float dt_bias = to_f32(dt_bias_ptr[head]);

  // Before `griddepcontrol.wait` this grid reads only model parameters and writes nothing: the
  // row metadata (offsets, queries, lengths, page columns), Q/K/V and gates, and the recurrent
  // state pages are produced or updated within the step and become visible only after the wait,
  // and `out` and the state pages may still be in use by a predecessor until then.
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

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
    const elem_t* query_ptr,
    const elem_t* key_ptr,
    const elem_t* value_ptr,
    const elem_t* a_ptr,
    const elem_t* b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    const int64_t* token_pages_ptr,
    state_t* __restrict__ state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t row_stride_i32,
    int32_t gate_stride_i32,
    float scale,
    int32_t per_token,
    int32_t recurrent_tokens,
    int32_t tokens,
    const elem_t* z_ptr,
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

    // Prefetch the static norm weight (warps 0..3) and scalar gate constants (lane 0) in
    // registers while the upstream grid drains; no pre-loop `__syncthreads()` required.
    const float norm_w = (tid < kValueDim) ? to_f32(norm_weight_ptr[tid]) : 0.0f;
    float neg_exp_a_log = 0.0f;
    float dt_bias = 0.0f;
    if (tid == 0) {
      neg_exp_a_log = -expf(to_f32(a_log_ptr[head]));
      dt_bias = to_f32(dt_bias_ptr[head]);
    }

    // Before `griddepcontrol.wait` this grid reads only model parameters and writes nothing: the
    // row metadata (offsets, queries, lengths, page columns), Q/K/V and gates, and the recurrent
    // state pages are produced or updated within the step and become visible only after the wait,
    // and `out` and the state pages may still be in use by a predecessor until then.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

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

namespace {

__device__ __forceinline__ void copy_conv_taps4(
    elem_t dst[4], const elem_t* __restrict__ conv_weight_ptr, int32_t ch) {
#if EVOSERVE_DTYPE == 0
  *reinterpret_cast<float4*>(dst) =
      *reinterpret_cast<const float4*>(conv_weight_ptr + static_cast<int64_t>(ch) * 4);
#else
  *reinterpret_cast<uint2*>(dst) =
      *reinterpret_cast<const uint2*>(conv_weight_ptr + static_cast<int64_t>(ch) * 4);
#endif
}

__device__ __forceinline__ void unpack_conv_taps4(const elem_t src[4], float (&w)[4]) {
#if EVOSERVE_DTYPE == 1
  const uint2 raw = *reinterpret_cast<const uint2*>(src);
  const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  w[0] = w01.x;
  w[1] = w01.y;
  w[2] = w23.x;
  w[3] = w23.y;
#else
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    w[t] = to_f32(src[t]);
  }
#endif
}

__device__ __forceinline__ void store_conv_ring3(
    elem_t* __restrict__ dst, int32_t channels, int32_t ch, float h0, float h1, float h2) {
  dst[static_cast<int64_t>(0) * channels + ch] = from_f32(h0);
  dst[static_cast<int64_t>(1) * channels + ch] = from_f32(h1);
  dst[static_cast<int64_t>(2) * channels + ch] = from_f32(h2);
}

// The element of `conv_state_ptr`, the `WINDOW` field's view of the device arena, at which the
// page at byte offset `page` starts (`page_elements` for the `MATRICES` view).
__device__ __forceinline__ int64_t conv_page_elements(int64_t page) {
  return page / static_cast<int64_t>(sizeof(elem_t));
}

// Waits until every CTA of the launch's thread-block cluster has passed the same point, with the
// reads before it ordered before the writes after it in every CTA. The fused kernels read a key
// head's Q/K `WINDOW` channels in every CTA that computes the key head and write them back from
// one: the CTAs of a key head form one cluster, and the writer waits here before its first write,
// so no CTA reads a window its writer already replaced. The order lives in the launch alone, so
// launches of the module on concurrent streams cannot disturb each other.
__device__ __forceinline__ void cluster_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#endif
}

}  // namespace

// Shared implementation for fused causal depthwise 1-D convolution (WIDTH=4, DILATION=1, SiLU) +
// recurrent Gated Delta Rule + Gated RMS Norm (`KeyValue` layout `[H, K=128, V=128]`).
//
// Two storage specializations share the exact same IEEE FP32 recurrence math and produce
// bit-for-bit identical outputs, `MATRICES`, and `WINDOW` states to `causal_conv1d_short` +
// `gdn_recurrent_norm_kernel`:
// - `kSmemState == false` (`gdn_conv_recurrent_norm_kernel`, 128 regs, 2 blk/SM = 304 CTAs/wave):
//   holds the 16x4 FP32 state slice per thread in registers with zero state SMEM reloads;
//   supports all activation (`fp32`/`bf16`/`fp16`) and state (`fp32`/`bf16`) dtypes and excels
//   when `rows * VALUE_HEADS <= 2 * SMs` (e.g. BS=1..32 on GB200).
// - `kSmemState == true` (`gdn_conv_recurrent_norm_smem_kernel`, 64 regs, 0 spills, 4 blk/SM =
//   608 CTAs/wave, static SMEM <= 48 KiB): holds the 32 KiB BF16 `[128, 128]` state matrix in
//   shared memory loaded/stored via Hopper/Blackwell TMA `cp.async.bulk`, halving register
//   footprint to double CTA occupancy so BS=48..64 run in a single wave instead of two.
//
// For the dominant decode and speculative-verify spans (`count <= 4`), all `count` tokens'
// 4-tap depthwise conv1d (with weights/ring buffer in registers) and scalar `decay_and_step`
// gates (parallelized across threads `0..count-1`) are hoisted ahead of the recurrence loop,
// and all `count` tokens' Gated RMSNorm passes are batched after the loop across all 8 warps
// (2 tokens concurrently on warps 0..3 and 4..7 via `bar.sync 1/2, 128`), leaving only 2 CTA
// barriers per recurrence token. Longer spans (`count > 4`) fall back to the general per-token
// loop with identical math.
//
// Grid: (VALUE_HEADS / KEY_HEADS, KEY_HEADS, rows), Block: (256, 1, 1),
// Cluster: (VALUE_HEADS / KEY_HEADS, 1, 1).
template <bool kSmemState>
__device__ __forceinline__ void gdn_conv_recurrent_norm_impl(
    const elem_t* qkv_ptr,
    const elem_t* __restrict__ conv_weight_ptr,
    const elem_t* a_ptr,
    const elem_t* b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    const int64_t* token_pages_ptr,
    state_t* __restrict__ state_ptr,
    const int64_t* conv_pages_ptr,
    const int64_t* conv_checkpoint_pages_ptr,
    const int64_t* conv_token_pages_ptr,
    elem_t* __restrict__ conv_state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t qkv_stride_i32,
    int32_t gate_stride_i32,
    float scale,
    int32_t per_token,
    int32_t conv_per_token,
    int32_t recurrent_tokens,
    int32_t tokens,
    const elem_t* z_ptr,
    const elem_t* __restrict__ norm_weight_ptr,
    int32_t z_stride_i32,
    float norm_eps,
    int32_t sigmoid_gate) {
  if constexpr (!kValueRows && kKeyDim == 128 && kValueDim == 128 &&
                (!kSmemState || (EVOSERVE_DTYPE == 1 && EVOSERVE_STATE_DTYPE == 1))) {
    constexpr int kNormWarps = 8;
    constexpr int kKPerWarp = kKeyDim / kNormWarps;  // 16
    constexpr int kVecV = 4;                         // 32 lanes * 4 == 128
    constexpr int kGroupSize = kValueHeads / kKeyHeads;
    constexpr int kKeyWidth = kKeyHeads * kKeyDim;
    constexpr int kChannels = 2 * kKeyWidth + kValueHeads * kValueDim;
    constexpr int kHoistMax = 4;

    const int key_head = static_cast<int>(blockIdx.y);
    const int head = key_head * kGroupSize + static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.z);
    const bool owns_qk_conv = (blockIdx.x == 0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_start = warp * kKPerWarp;
    const int v_col = lane * kVecV;

    // Before `griddepcontrol.wait` this grid reads and writes nothing: the row metadata
    // (offsets, queries, lengths, page columns), the `qkv` and gate activations, and the `WINDOW`
    // and `MATRICES` state pages are produced or updated within the step and become visible only
    // after the wait, and `out` and the state pages may still be in use by a predecessor until
    // then. The norm weight, conv taps and gate constants are read after it too, beside the
    // state's prefetch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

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
    const int64_t conv_page = conv_pages_ptr[row];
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

    const int32_t end = seq_lens_ptr[row];
    const int32_t start_init = end - count;
    const int32_t checkpoint = checkpoints_ptr[row];

    // In `kSmemState` mode, keep total static shared memory <= 48 KiB (48,864 B) so 4 CTAs/SM
    // launch without extra dynamic smem configuration: `sq`, `sv`, and `s_norm_w` are already
    // BF16-quantized (`from_f32`), so storing them as `elem_t` is bit-for-bit lossless while
    // keeping `sk` in FP32 avoids inner-loop BF16 decode in both recurrence passes, and
    // `conv_w` (used only before the hoisted recurrence loop) shares space with `red_q`.
    using qv_smem_t = typename std::conditional<kSmemState, elem_t, float>::type;
    __shared__ alignas(128)
        state_t s_mat_buf[kSmemState ? kKeyDim : 1][kSmemState ? kValueDim : 1];
    __shared__ alignas(8) uint64_t s_mbar;
    __shared__ alignas(16) qv_smem_t sq[kHoistMax][kKeyDim];
    __shared__ alignas(16) float sk[kHoistMax][kKeyDim];
    __shared__ alignas(16) qv_smem_t sv[kHoistMax][kValueDim];
    __shared__ elem_t s_out_raw[kHoistMax][kValueDim];
    __shared__ elem_t s_ha[256][3];
    __shared__ elem_t s_hv[kValueDim][3];
    __shared__ qv_smem_t s_norm_w[kValueDim];
    __shared__ float s_eg[kHoistMax];
    __shared__ float s_bt[kHoistMax];
    __shared__ float s_norm_q[kHoistMax][4];
    __shared__ float s_norm_k[kHoistMax][4];
    __shared__ float s_norm_out[2][4];
    __shared__ float s_head_const[2];
    __shared__ int64_t s_conv_page;
    __shared__ int32_t s_meta[4];
    __shared__ alignas(16) float s_red_k[kNormWarps][kValueDim];
    __shared__ union {
      alignas(16) elem_t conv_w[3][kKeyDim][4];
      alignas(16) float red_q[kNormWarps][kValueDim];
    } u_qr;

    state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;
    const uint32_t s_mat_addr =
        kSmemState ? static_cast<uint32_t>(__cvta_generic_to_shared(&s_mat_buf[0][0])) : 0u;
    const uint32_t s_mbar_addr =
        kSmemState ? static_cast<uint32_t>(__cvta_generic_to_shared(&s_mbar)) : 0u;

    float s_reg[kSmemState ? 1 : kKPerWarp][kVecV];

    // Start the `MATRICES` load (TMA into shared memory in `kSmemState` mode) and read the norm
    // weight, conv taps, scalar gate constants and `WINDOW` while it lands.
    if constexpr (kSmemState) {
      if (start_init > 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0) {
          asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s_mbar_addr));
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], 32768;"
                       :: "r"(s_mbar_addr)
                       : "memory");
          asm volatile(
              "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 32768, [%2];"
              :: "r"(s_mat_addr), "l"(head_base + page_elements(page)), "r"(s_mbar_addr)
              : "memory");
        }
#else
        const state_t* src = head_base + page_elements(page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          *reinterpret_cast<uint2*>(&s_mat_buf[k_start + ki][v_col]) =
              *reinterpret_cast<const uint2*>(src + static_cast<int64_t>(k_start + ki) * kValueDim);
        }
#endif
      } else {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* dst4 = reinterpret_cast<uint4*>(&s_mat_buf[0][0]);
        for (int idx = tid; idx < (kKeyDim * kValueDim * static_cast<int>(sizeof(state_t))) / 16;
             idx += 256) {
          dst4[idx] = z4;
        }
      }
    }

    if (tid < kValueDim) {
      if constexpr (kSmemState) {
        s_norm_w[tid] = norm_weight_ptr[tid];
      } else {
        s_norm_w[tid] = to_f32(norm_weight_ptr[tid]);
      }
    }
    if (tid == 0) {
      s_head_const[0] = -expf(to_f32(a_log_ptr[head]));
      s_head_const[1] = to_f32(dt_bias_ptr[head]);
      s_conv_page = conv_page;
      s_meta[1] = start_init;
      s_meta[2] = checkpoint;
      s_meta[3] = end;
    }

    const elem_t zero_e = from_f32(0.0f);
    if (tid < 128) {
      const int32_t q_ch = key_head * kKeyDim + tid;
      const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + tid;
      copy_conv_taps4(u_qr.conv_w[0][tid], conv_weight_ptr, q_ch);
      copy_conv_taps4(u_qr.conv_w[1][tid], conv_weight_ptr, v_ch);
      if (start_init > 0 && conv_page >= 0) {
        const elem_t* st = conv_state_ptr + conv_page_elements(conv_page);
        s_ha[tid][0] = st[0 * kChannels + q_ch];
        s_ha[tid][1] = st[1 * kChannels + q_ch];
        s_ha[tid][2] = st[2 * kChannels + q_ch];
        s_hv[tid][0] = st[0 * kChannels + v_ch];
        s_hv[tid][1] = st[1 * kChannels + v_ch];
        s_hv[tid][2] = st[2 * kChannels + v_ch];
      } else {
        s_ha[tid][0] = zero_e;
        s_ha[tid][1] = zero_e;
        s_ha[tid][2] = zero_e;
        s_hv[tid][0] = zero_e;
        s_hv[tid][1] = zero_e;
        s_hv[tid][2] = zero_e;
      }
    } else {
      const int32_t k_ch = kKeyWidth + key_head * kKeyDim + (tid - 128);
      copy_conv_taps4(u_qr.conv_w[2][tid - 128], conv_weight_ptr, k_ch);
      if (start_init > 0 && conv_page >= 0) {
        const elem_t* st = conv_state_ptr + conv_page_elements(conv_page);
        s_ha[tid][0] = st[0 * kChannels + k_ch];
        s_ha[tid][1] = st[1 * kChannels + k_ch];
        s_ha[tid][2] = st[2 * kChannels + k_ch];
      } else {
        s_ha[tid][0] = zero_e;
        s_ha[tid][1] = zero_e;
        s_ha[tid][2] = zero_e;
      }
    }

    // Every CTA of the key head read its Q/K window before the first CTA may write it back.
    if constexpr (kGroupSize > 1) {
      cluster_sync();
    }

    if constexpr (!kSmemState) {
      if (start_init > 0) {
        const state_t* src = head_base + page_elements(page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const state_t* row_src = src + static_cast<int64_t>(k_start + ki) * kValueDim;
          const float4 v4 = load_state4(row_src);
          s_reg[ki][0] = v4.x;
          s_reg[ki][1] = v4.y;
          s_reg[ki][2] = v4.z;
          s_reg[ki][3] = v4.w;
        }
      } else {
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
#pragma unroll
          for (int vi = 0; vi < kVecV; ++vi) {
            s_reg[ki][vi] = 0.0f;
          }
        }
      }
    }

    // Process tokens in hoisted chunks of up to `kHoistMax = 4` (single chunk for all decode
    // `count == 1` and speculative-verify `count <= 4` calls, and arbitrary-length fallback via
    // multiple chunks without duplicating the register-heavy recurrence loop).
    for (int32_t base = 0; base < count; base += kHoistMax) {
      const int32_t chunk = (count - base < kHoistMax) ? (count - base) : kHoistMax;
      if (base > 0) {
        __syncthreads();
      }

      if (tid < chunk) {
        const int64_t tok = static_cast<int64_t>(first + base + tid);
        float eg, bt;
        decay_and_step(
            to_f32(a_ptr[tok * static_cast<int64_t>(gate_stride_i32) + head]),
            to_f32(b_ptr[tok * static_cast<int64_t>(gate_stride_i32) + head]),
            s_head_const[0],
            s_head_const[1],
            eg,
            bt);
        s_eg[tid] = eg;
        s_bt[tid] = bt;
      }

      if (tid < 128) {
        const int32_t q_ch = key_head * kKeyDim + tid;
        const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + tid;
        float w_q[4];
        float w_v[4];
        if (base == 0) {
          unpack_conv_taps4(u_qr.conv_w[0][tid], w_q);
          unpack_conv_taps4(u_qr.conv_w[1][tid], w_v);
        } else {
          unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(q_ch) * 4, w_q);
          unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(v_ch) * 4, w_v);
        }
        elem_t hq0 = s_ha[tid][0];
        elem_t hq1 = s_ha[tid][1];
        elem_t hq2 = s_ha[tid][2];
        elem_t hv0 = s_hv[tid][0];
        elem_t hv1 = s_hv[tid][1];
        elem_t hv2 = s_hv[tid][2];

        for (int32_t i = 0; i < chunk; ++i) {
          const int32_t abs_i = base + i;
          const int32_t tok_i32 = first + abs_i;
          const elem_t* qkv_row =
              qkv_ptr + static_cast<int64_t>(tok_i32) * static_cast<int64_t>(qkv_stride_i32);

          const elem_t xq_e = qkv_row[q_ch];
          const float acc_q = fmaf(
              w_q[3], to_f32(xq_e),
              fmaf(w_q[2], to_f32(hq2), fmaf(w_q[1], to_f32(hq1), w_q[0] * to_f32(hq0))));
          const elem_t q_e = from_f32(acc_q / (1.0f + __expf(-acc_q)));
          const float q_elem = to_f32(q_e);
          hq0 = hq1;
          hq1 = hq2;
          hq2 = xq_e;

          const elem_t xv_e = qkv_row[v_ch];
          const float acc_v = fmaf(
              w_v[3], to_f32(xv_e),
              fmaf(w_v[2], to_f32(hv2), fmaf(w_v[1], to_f32(hv1), w_v[0] * to_f32(hv0))));
          const elem_t v_e = from_f32(acc_v / (1.0f + __expf(-acc_v)));
          const float v_elem = to_f32(v_e);
          hv0 = hv1;
          hv1 = hv2;
          hv2 = xv_e;

          if constexpr (kSmemState) {
            sq[i][tid] = q_e;
            sv[i][tid] = v_e;
          } else {
            sq[i][tid] = q_elem;
            sv[i][tid] = v_elem;
          }
          const float w_qss = warp_sum(q_elem * q_elem);
          if (lane == 0) {
            s_norm_q[i][warp] = w_qss;
          }

          if (abs_i + 1 < count && s_conv_page >= 0) {
            const bool is_ckpt = (s_meta[2] == s_meta[1] + abs_i + 1);
            const int64_t c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[tok_i32] : -1;
            const int64_t c_ck = is_ckpt ? conv_checkpoint_pages_ptr[row] : -1;
            const int64_t cp[2] = {c_tb, c_ck};
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
              if (cp[cb] >= 0) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(cp[cb]);
                cdst[0 * kChannels + v_ch] = hv0;
                cdst[1 * kChannels + v_ch] = hv1;
                cdst[2 * kChannels + v_ch] = hv2;
                if (owns_qk_conv) {
                  cdst[0 * kChannels + q_ch] = hq0;
                  cdst[1 * kChannels + q_ch] = hq1;
                  cdst[2 * kChannels + q_ch] = hq2;
                }
              }
            }
          }
        }
        s_ha[tid][0] = hq0;
        s_ha[tid][1] = hq1;
        s_ha[tid][2] = hq2;
        s_hv[tid][0] = hv0;
        s_hv[tid][1] = hv1;
        s_hv[tid][2] = hv2;
      } else {
        const int idx = tid - 128;
        const int32_t k_ch = kKeyWidth + key_head * kKeyDim + idx;
        float w_k[4];
        if (base == 0) {
          unpack_conv_taps4(u_qr.conv_w[2][idx], w_k);
        } else {
          unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(k_ch) * 4, w_k);
        }
        elem_t hk0 = s_ha[tid][0];
        elem_t hk1 = s_ha[tid][1];
        elem_t hk2 = s_ha[tid][2];

        for (int32_t i = 0; i < chunk; ++i) {
          const int32_t abs_i = base + i;
          const int32_t tok_i32 = first + abs_i;
          const elem_t* qkv_row =
              qkv_ptr + static_cast<int64_t>(tok_i32) * static_cast<int64_t>(qkv_stride_i32);

          const elem_t xk_e = qkv_row[k_ch];
          const float acc_k = fmaf(
              w_k[3], to_f32(xk_e),
              fmaf(w_k[2], to_f32(hk2), fmaf(w_k[1], to_f32(hk1), w_k[0] * to_f32(hk0))));
          const float k_elem = to_f32(from_f32(acc_k / (1.0f + __expf(-acc_k))));
          hk0 = hk1;
          hk1 = hk2;
          hk2 = xk_e;

          sk[i][idx] = k_elem;
          const float w_kss = warp_sum(k_elem * k_elem);
          if (lane == 0) {
            s_norm_k[i][warp - 4] = w_kss;
          }

          if (abs_i + 1 < count && s_conv_page >= 0 && owns_qk_conv) {
            const bool is_ckpt = (s_meta[2] == s_meta[1] + abs_i + 1);
            const int64_t c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[tok_i32] : -1;
            const int64_t c_ck = is_ckpt ? conv_checkpoint_pages_ptr[row] : -1;
            const int64_t cp[2] = {c_tb, c_ck};
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
              if (cp[cb] >= 0) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(cp[cb]);
                cdst[0 * kChannels + k_ch] = hk0;
                cdst[1 * kChannels + k_ch] = hk1;
                cdst[2 * kChannels + k_ch] = hk2;
              }
            }
          }
        }
        s_ha[tid][0] = hk0;
        s_ha[tid][1] = hk1;
        s_ha[tid][2] = hk2;
      }

      if constexpr (kSmemState) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (base == 0 && start_init > 0 && tid == 0) {
          asm volatile(
              "{\n"
              "  .reg .pred p;\n"
              "  W_GDN_TMA:\n"
              "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
              "  @!p bra W_GDN_TMA;\n"
              "}\n"
              :: "r"(s_mbar_addr)
              : "memory");
        }
#endif
      }
      __syncthreads();

      for (int32_t i = 0; i < chunk; ++i) {
        const int32_t abs_i = base + i;
        const int32_t tok_i32 = first + abs_i;
        const float k_inv = rsqrtf(
            (s_norm_k[i][0] + s_norm_k[i][1]) + (s_norm_k[i][2] + s_norm_k[i][3]) + kL2Eps);
        const float exp_g = s_eg[i];

        float partial_k[kVecV] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const float sk_val = sk[i][k_start + ki] * k_inv;
          if constexpr (kSmemState) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&s_mat_buf[k_start + ki][v_col]);
            const float2 f0 =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            partial_k[0] = fmaf(sk_val, f0.x * exp_g, partial_k[0]);
            partial_k[1] = fmaf(sk_val, f0.y * exp_g, partial_k[1]);
            partial_k[2] = fmaf(sk_val, f1.x * exp_g, partial_k[2]);
            partial_k[3] = fmaf(sk_val, f1.y * exp_g, partial_k[3]);
          } else {
            s_reg[ki][0] *= exp_g;
            s_reg[ki][1] *= exp_g;
            s_reg[ki][2] *= exp_g;
            s_reg[ki][3] *= exp_g;
            partial_k[0] = fmaf(sk_val, s_reg[ki][0], partial_k[0]);
            partial_k[1] = fmaf(sk_val, s_reg[ki][1], partial_k[1]);
            partial_k[2] = fmaf(sk_val, s_reg[ki][2], partial_k[2]);
            partial_k[3] = fmaf(sk_val, s_reg[ki][3], partial_k[3]);
          }
        }
        *reinterpret_cast<float4*>(&s_red_k[warp][v_col]) =
            make_float4(partial_k[0], partial_k[1], partial_k[2], partial_k[3]);
        __syncthreads();

        float4 rec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < kNormWarps; ++w) {
          const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_col]);
          rec.x += pk.x;
          rec.y += pk.y;
          rec.z += pk.z;
          rec.w += pk.w;
        }
        float4 v4;
        if constexpr (kSmemState) {
          const uint2 vr = *reinterpret_cast<const uint2*>(&sv[i][v_col]);
          const float2 vf0 =
              __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
          const float2 vf1 =
              __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
          v4 = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        } else {
          v4 = *reinterpret_cast<const float4*>(&sv[i][v_col]);
        }
        const float beta = s_bt[i];
        const float delta0 = (v4.x - rec.x) * beta;
        const float delta1 = (v4.y - rec.y) * beta;
        const float delta2 = (v4.z - rec.z) * beta;
        const float delta3 = (v4.w - rec.w) * beta;

        const float q_inv = rsqrtf(
                                (s_norm_q[i][0] + s_norm_q[i][1]) +
                                (s_norm_q[i][2] + s_norm_q[i][3]) + kL2Eps) *
                            scale;
        float partial_q[kVecV] = {0.0f, 0.0f, 0.0f, 0.0f};

        state_t* mid_tb_dst = nullptr;
        state_t* mid_ck_dst = nullptr;
        if (abs_i + 1 < count) {
          const int64_t mid_tb = (per_token != 0) ? token_pages_ptr[tok_i32] : -1;
          const int64_t mid_ck =
              (s_meta[2] == s_meta[1] + abs_i + 1) ? checkpoint_pages_ptr[row] : -1;
          if (mid_tb >= 0) mid_tb_dst = head_base + page_elements(mid_tb) + v_col;
          if (mid_ck >= 0) mid_ck_dst = head_base + page_elements(mid_ck) + v_col;
        }

#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const float sk_val = sk[i][k_start + ki] * k_inv;
          const float sq_val = smem_to_f32(sq[i][k_start + ki]) * q_inv;
          float u0, u1, u2, u3;
          if constexpr (kSmemState) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&s_mat_buf[k_start + ki][v_col]);
            const float2 f0 =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 =
                __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            u0 = fmaf(sk_val, delta0, f0.x * exp_g);
            u1 = fmaf(sk_val, delta1, f0.y * exp_g);
            u2 = fmaf(sk_val, delta2, f1.x * exp_g);
            u3 = fmaf(sk_val, delta3, f1.y * exp_g);
          } else {
            u0 = fmaf(sk_val, delta0, s_reg[ki][0]);
            u1 = fmaf(sk_val, delta1, s_reg[ki][1]);
            u2 = fmaf(sk_val, delta2, s_reg[ki][2]);
            u3 = fmaf(sk_val, delta3, s_reg[ki][3]);
          }
          partial_q[0] = fmaf(sq_val, u0, partial_q[0]);
          partial_q[1] = fmaf(sq_val, u1, partial_q[1]);
          partial_q[2] = fmaf(sq_val, u2, partial_q[2]);
          partial_q[3] = fmaf(sq_val, u3, partial_q[3]);
#if EVOSERVE_STATE_DTYPE == 1
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(u0, u1);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(u2, u3);
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
          if constexpr (kSmemState) {
            *reinterpret_cast<uint2*>(&s_mat_buf[k_start + ki][v_col]) = make_uint2(w0, w1);
          } else {
            const float2 q0 = __bfloat1622float2(b0);
            const float2 q1 = __bfloat1622float2(b1);
            s_reg[ki][0] = q0.x;
            s_reg[ki][1] = q0.y;
            s_reg[ki][2] = q1.x;
            s_reg[ki][3] = q1.y;
          }
          if (mid_tb_dst != nullptr) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                         :: "l"(mid_tb_dst + static_cast<int64_t>(k_start + ki) * kValueDim),
                            "r"(w0), "r"(w1)
                         : "memory");
          }
          if (mid_ck_dst != nullptr) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                         :: "l"(mid_ck_dst + static_cast<int64_t>(k_start + ki) * kValueDim),
                            "r"(w0), "r"(w1)
                         : "memory");
          }
#else
          s_reg[ki][0] = u0;
          s_reg[ki][1] = u1;
          s_reg[ki][2] = u2;
          s_reg[ki][3] = u3;
          if (mid_tb_dst != nullptr) {
            store_state4_cs(
                mid_tb_dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                make_float4(u0, u1, u2, u3));
          }
          if (mid_ck_dst != nullptr) {
            store_state4_cs(
                mid_ck_dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                make_float4(u0, u1, u2, u3));
          }
#endif
        }
        *reinterpret_cast<float4*>(&u_qr.red_q[warp][v_col]) =
            make_float4(partial_q[0], partial_q[1], partial_q[2], partial_q[3]);
        __syncthreads();

        if (tid < kValueDim) {
          float raw_v = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) {
            raw_v += u_qr.red_q[w][tid];
          }
          s_out_raw[i][tid] = from_f32(raw_v);
        }
      }

      // Batched 8-warp Gated RMSNorm: warps 0..3 and 4..7 normalize pairs of tokens concurrently.
      __syncthreads();
      const int half = tid >> 7;
      const int v_idx = tid & 127;
      const int local_warp = warp & 3;
      const float nw_val = smem_to_f32(s_norm_w[v_idx]);
      for (int32_t i = half; i < chunk; i += 2) {
        const int64_t tok = static_cast<int64_t>(first + base + i);
        const float x_v = to_f32(s_out_raw[i][v_idx]);
        const float g_val =
            to_f32(z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + v_idx]);
        const float w_ss = warp_sum(x_v * x_v);
        if (lane == 0) {
          s_norm_out[half][local_warp] = w_ss;
        }
        if (half == 0) {
          asm volatile("bar.sync 1, 128;" ::: "memory");
        } else {
          asm volatile("bar.sync 2, 128;" ::: "memory");
        }
        const float total_ss = (s_norm_out[half][0] + s_norm_out[half][1]) +
                               (s_norm_out[half][2] + s_norm_out[half][3]);
        const float inv_rms =
            rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
        const float opened = 1.0f / (1.0f + __expf(-g_val));
        const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
        out_ptr[(tok * kValueHeads + head) * kValueDim + v_idx] =
            from_f32((x_v * inv_rms * nw_val) * gated);
      }
    }

    // Release downstream `out_proj` GEMM before final-token `WINDOW` + `MATRICES` state writebacks.
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const int32_t last_tok_i32 = first + count - 1;
    const int64_t c_page = s_conv_page;
    const bool at_ckpt = (s_meta[2] == s_meta[3]);
    if (c_page >= 0) {
      const int64_t last_c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[last_tok_i32] : -1;
      const bool conv_already_live = (conv_per_token != 0) && (last_c_tb == c_page);
      const int64_t c_out[3] = {
          at_ckpt ? conv_checkpoint_pages_ptr[row] : -1,
          last_c_tb,
          conv_already_live ? -1 : c_page,
      };
#pragma unroll
      for (int cb = 0; cb < 3; ++cb) {
        if (c_out[cb] >= 0) {
          elem_t* cdst = conv_state_ptr + conv_page_elements(c_out[cb]);
          if (tid < 128) {
            const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + tid;
            cdst[0 * kChannels + v_ch] = s_hv[tid][0];
            cdst[1 * kChannels + v_ch] = s_hv[tid][1];
            cdst[2 * kChannels + v_ch] = s_hv[tid][2];
            if (owns_qk_conv) {
              const int32_t q_ch = key_head * kKeyDim + tid;
              cdst[0 * kChannels + q_ch] = s_ha[tid][0];
              cdst[1 * kChannels + q_ch] = s_ha[tid][1];
              cdst[2 * kChannels + q_ch] = s_ha[tid][2];
            }
          } else if (owns_qk_conv) {
            const int32_t k_ch = kKeyWidth + key_head * kKeyDim + (tid - 128);
            cdst[0 * kChannels + k_ch] = s_ha[tid][0];
            cdst[1 * kChannels + k_ch] = s_ha[tid][1];
            cdst[2 * kChannels + k_ch] = s_ha[tid][2];
          }
        }
      }
    }

    const int64_t last_tb = (per_token != 0) ? token_pages_ptr[last_tok_i32] : -1;
    const int64_t ckpt_page = at_ckpt ? checkpoint_pages_ptr[row] : -1;
    if constexpr (kSmemState) {
      const int64_t out_pages[3] = {
          (ckpt_page >= 0 && ckpt_page != page && ckpt_page != last_tb) ? ckpt_page : -1,
          (last_tb >= 0 && last_tb != page) ? last_tb : -1,
          page,
      };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (tid == 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          if (out_pages[b] >= 0) {
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 32768;"
                         :: "l"(head_base + page_elements(out_pages[b])), "r"(s_mat_addr)
                         : "memory");
          }
        }
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      }
#else
#pragma unroll
      for (int b = 0; b < 3; ++b) {
        if (out_pages[b] >= 0) {
          state_t* dst = head_base + page_elements(out_pages[b]) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            *reinterpret_cast<uint2*>(dst + static_cast<int64_t>(k_start + ki) * kValueDim) =
                *reinterpret_cast<const uint2*>(&s_mat_buf[k_start + ki][v_col]);
          }
        }
      }
#endif
    } else {
      const int64_t cs_pages[2] = {
          (ckpt_page >= 0 && ckpt_page != page && ckpt_page != last_tb) ? ckpt_page : -1,
          (last_tb >= 0 && last_tb != page) ? last_tb : -1,
      };
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (cs_pages[b] >= 0) {
          state_t* dst = head_base + page_elements(cs_pages[b]) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            store_state4_cs(
                dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          }
        }
      }
      {
        state_t* dst = head_base + page_elements(page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          store_state4(
              dst + static_cast<int64_t>(k_start + ki) * kValueDim,
              make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
        }
      }
    }
  }
}

// Register-resident fused conv1d + GDN + Gated RMSNorm (`2 blk/SM = 304 CTAs/wave`).
extern "C" __global__ void __launch_bounds__(256, 2) gdn_conv_recurrent_norm_kernel(
    const elem_t* qkv_ptr,
    const elem_t* __restrict__ conv_weight_ptr,
    const elem_t* a_ptr,
    const elem_t* b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    const int64_t* token_pages_ptr,
    state_t* __restrict__ state_ptr,
    const int64_t* conv_pages_ptr,
    const int64_t* conv_checkpoint_pages_ptr,
    const int64_t* conv_token_pages_ptr,
    elem_t* __restrict__ conv_state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t qkv_stride_i32,
    int32_t gate_stride_i32,
    float scale,
    int32_t per_token,
    int32_t conv_per_token,
    int32_t recurrent_tokens,
    int32_t tokens,
    const elem_t* z_ptr,
    const elem_t* __restrict__ norm_weight_ptr,
    int32_t z_stride_i32,
    float norm_eps,
    int32_t sigmoid_gate) {
  gdn_conv_recurrent_norm_impl<false>(
      qkv_ptr, conv_weight_ptr, a_ptr, b_ptr, a_log_ptr, dt_bias_ptr, offsets_ptr, queries_ptr,
      seq_lens_ptr, pages_ptr, checkpoints_ptr, checkpoint_pages_ptr, token_pages_ptr, state_ptr,
      conv_pages_ptr, conv_checkpoint_pages_ptr, conv_token_pages_ptr, conv_state_ptr, out_ptr,
      qkv_stride_i32, gate_stride_i32, scale, per_token, conv_per_token, recurrent_tokens, tokens,
      z_ptr, norm_weight_ptr, z_stride_i32, norm_eps, sigmoid_gate);
}

// High-occupancy TMA SMEM-state fused conv1d + GDN + Gated RMSNorm (`4 blk/SM = 608 CTAs/wave`).
extern "C" __global__ void __launch_bounds__(256, 4) gdn_conv_recurrent_norm_smem_kernel(
    const elem_t* qkv_ptr,
    const elem_t* __restrict__ conv_weight_ptr,
    const elem_t* a_ptr,
    const elem_t* b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    const int64_t* token_pages_ptr,
    state_t* __restrict__ state_ptr,
    const int64_t* conv_pages_ptr,
    const int64_t* conv_checkpoint_pages_ptr,
    const int64_t* conv_token_pages_ptr,
    elem_t* __restrict__ conv_state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t qkv_stride_i32,
    int32_t gate_stride_i32,
    float scale,
    int32_t per_token,
    int32_t conv_per_token,
    int32_t recurrent_tokens,
    int32_t tokens,
    const elem_t* z_ptr,
    const elem_t* __restrict__ norm_weight_ptr,
    int32_t z_stride_i32,
    float norm_eps,
    int32_t sigmoid_gate) {
  gdn_conv_recurrent_norm_impl<true>(
      qkv_ptr, conv_weight_ptr, a_ptr, b_ptr, a_log_ptr, dt_bias_ptr, offsets_ptr, queries_ptr,
      seq_lens_ptr, pages_ptr, checkpoints_ptr, checkpoint_pages_ptr, token_pages_ptr, state_ptr,
      conv_pages_ptr, conv_checkpoint_pages_ptr, conv_token_pages_ptr, conv_state_ptr, out_ptr,
      qkv_stride_i32, gate_stride_i32, scale, per_token, conv_per_token, recurrent_tokens, tokens,
      z_ptr, norm_weight_ptr, z_stride_i32, norm_eps, sigmoid_gate);
}

#if EVOSERVE_CLUSTER_V > 1
// Blackwell DSMEM thread-block-cluster fused causal conv1d + recurrent GDN + Gated RMS Norm
// (`EVOSERVE_CLUSTER_V` in `{2, 4}`, `KeyValue` layout `[H, K=128, V=128]`):
//
// Splits `V = 128` across `kClusterV` CTAs in a 1-D hardware thread-block cluster so small batches
// (`BS=1..8`) multiply SM utilization `2x..4x` and cut per-thread state registers `2x..4x`
// (`16` or `32` FP32 state regs/thread instead of `64`). Each CTA computes its partial output
// norm-square over `V_CTA = 128 / kClusterV` columns and reduces the `kClusterV` scalar floats via
// `barrier.cluster` + `mapa.shared::cluster` (~40 ns) with double-buffered `s_cta_ss[2]`.
//
// One cluster holds every CTA of one key head: its `VALUE_HEADS / KEY_HEADS` value heads, each
// split over `kClusterV` CTAs, so the cluster's first CTA writes the key head's Q/K `WINDOW`
// channels back once every CTA read them (`cluster_sync`), as in
// `gdn_conv_recurrent_norm_kernel`. A value head's CTAs are consecutive ranks of the cluster.
//
// Grid: (CLUSTER_V * VALUE_HEADS / KEY_HEADS, KEY_HEADS, rows), Block: (256, 1, 1),
// Cluster: (CLUSTER_V * VALUE_HEADS / KEY_HEADS, 1, 1).
extern "C" __global__ void __launch_bounds__(256) gdn_conv_recurrent_norm_cluster_kernel(
    const elem_t* qkv_ptr,
    const elem_t* __restrict__ conv_weight_ptr,
    const elem_t* a_ptr,
    const elem_t* b_ptr,
    const elem_t* __restrict__ a_log_ptr,
    const elem_t* __restrict__ dt_bias_ptr,
    const int32_t* offsets_ptr,
    const int32_t* queries_ptr,
    const int32_t* seq_lens_ptr,
    const int64_t* pages_ptr,
    const int32_t* checkpoints_ptr,
    const int64_t* checkpoint_pages_ptr,
    const int64_t* token_pages_ptr,
    state_t* __restrict__ state_ptr,
    const int64_t* conv_pages_ptr,
    const int64_t* conv_checkpoint_pages_ptr,
    const int64_t* conv_token_pages_ptr,
    elem_t* __restrict__ conv_state_ptr,
    elem_t* __restrict__ out_ptr,
    int32_t qkv_stride_i32,
    int32_t gate_stride_i32,
    float scale,
    int32_t per_token,
    int32_t conv_per_token,
    int32_t recurrent_tokens,
    int32_t tokens,
    const elem_t* z_ptr,
    const elem_t* __restrict__ norm_weight_ptr,
    int32_t z_stride_i32,
    float norm_eps,
    int32_t sigmoid_gate) {
  if constexpr (!kValueRows && kKeyDim == 128 && kValueDim == 128 &&
                (kClusterV == 2 || kClusterV == 4)) {
    constexpr int kNormWarps = 8;
    constexpr int kVPerCta = kValueDim / kClusterV;       // 64 or 32
    constexpr int kVecV = 4;                              // 64-bit uint2 BF16 / 128-bit float4 F32
    constexpr int kVLanes = kVPerCta / kVecV;             // 16 or 8
    constexpr int kKGroupsPerWarp = 32 / kVLanes;         // 2 or 4
    constexpr int kKGroups = kNormWarps * kKGroupsPerWarp; // 16 or 32
    constexpr int kKPerThread = kKeyDim / kKGroups;       // 8 or 4
    constexpr int kGroupSize = kValueHeads / kKeyHeads;
    constexpr int kKeyWidth = kKeyHeads * kKeyDim;
    constexpr int kChannels = 2 * kKeyWidth + kValueHeads * kValueDim;

    // The cluster spans the grid's x axis, so `blockIdx.x` is the CTA's rank in its cluster:
    // value head `group` of the key head owns ranks `group * kClusterV ..` of it.
    const int c_rank = static_cast<int>(blockIdx.x) % kClusterV;
    const int group = static_cast<int>(blockIdx.x) / kClusterV;
    const uint32_t peer_base = static_cast<uint32_t>(group * kClusterV);
    const int v_base = c_rank * kVPerCta;
    const int key_head = static_cast<int>(blockIdx.y);
    const int head = key_head * kGroupSize + group;
    const int row = static_cast<int>(blockIdx.z);
    const bool owns_qk_conv = (blockIdx.x == 0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_lane = lane & (kVLanes - 1);
    const int sub_k = lane / kVLanes;
    const int k_start = (warp * kKGroupsPerWarp + sub_k) * kKPerThread;
    const int v_local = v_lane * kVecV;
    const int v_col = v_base + v_local;

    __shared__ alignas(16) elem_t s_wq[kKeyDim][4];
    __shared__ alignas(16) elem_t s_wv[kVPerCta][4];
    __shared__ alignas(16) elem_t s_wk[kKeyDim][4];

    // Prefetch the static norm weight, the scalar gate constants and the conv taps while the
    // upstream `in_proj` GEMM drains.
    const float norm_w = (tid < kVPerCta) ? to_f32(norm_weight_ptr[v_base + tid]) : 0.0f;
    float neg_exp_a_log = 0.0f;
    float dt_bias = 0.0f;
    if (tid == 0) {
      neg_exp_a_log = -expf(to_f32(a_log_ptr[head]));
      dt_bias = to_f32(dt_bias_ptr[head]);
    }

    const int32_t q_ch = key_head * kKeyDim + tid;
    const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + tid;
    const int32_t k_ch = kKeyWidth + key_head * kKeyDim + (tid - 128);
    if (tid < 128) {
      copy_conv_taps4(s_wq[tid], conv_weight_ptr, q_ch);
      if (tid < kVPerCta) {
        copy_conv_taps4(s_wv[tid], conv_weight_ptr, v_ch);
      }
    } else {
      copy_conv_taps4(s_wk[tid - 128], conv_weight_ptr, k_ch);
    }

    // Before `griddepcontrol.wait` this grid reads only model parameters and writes nothing: the
    // row metadata (offsets, queries, lengths, page columns), the `qkv` and gate activations, and
    // the `WINDOW` and `MATRICES` state pages are produced or updated within the step and become
    // visible only after the wait, and `out` and the state pages may still be in use by a
    // predecessor until then.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    {
      const int32_t active = offsets_ptr[gridDim.z];
      if (active < tokens && tid < kVPerCta) {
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
    if (count > recurrent_tokens) return;

    {
      const elem_t zero = from_f32(0.0f);
      for (int32_t i = count; i < offsets_ptr[row + 1] - first; ++i) {
        const int64_t out_off =
            (static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim + v_base;
        if (tid < kVPerCta) {
          out_ptr[out_off + tid] = zero;
        }
      }
    }
    if (count <= 0) return;

    const int64_t page = pages_ptr[row];
    const int64_t conv_page = conv_pages_ptr[row];
    if (page < 0) {
      const elem_t zero = from_f32(0.0f);
      for (int32_t i = 0; i < count; ++i) {
        const int64_t out_off =
            (static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim + v_base;
        if (tid < kVPerCta) {
          out_ptr[out_off + tid] = zero;
        }
      }
      return;
    }

    const int32_t end = seq_lens_ptr[row];
    const int32_t start_init = end - count;
    const int32_t checkpoint = checkpoints_ptr[row];

    constexpr int kMaxBatched = 8;
    __shared__ float sq[kKeyDim];
    __shared__ float sk[kKeyDim];
    __shared__ alignas(16) float sv[kVPerCta];
    __shared__ float s_norm_q[4];
    __shared__ float s_norm_k[4];
    __shared__ float s_norm_out[2];
    __shared__ float s_gate[2];
    __shared__ float s_cta_ss[kMaxBatched];
    __shared__ alignas(16) float s_out_x[kMaxBatched][kVPerCta];
    __shared__ alignas(16) float s_red_k[kNormWarps][kVPerCta];
    __shared__ alignas(16) float s_red_q[kNormWarps][kVPerCta];
    const bool batch_norm = (count <= kMaxBatched);

    // Load both `WINDOW` and `MATRICES` initial states.
    float ha0 = 0.0f, ha1 = 0.0f, ha2 = 0.0f;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (tid < 128) {
      if (start_init > 0 && conv_page >= 0) {
        const elem_t* st = conv_state_ptr + conv_page_elements(conv_page);
        ha0 = to_f32(st[0 * kChannels + q_ch]);
        ha1 = to_f32(st[1 * kChannels + q_ch]);
        ha2 = to_f32(st[2 * kChannels + q_ch]);
        if (tid < kVPerCta) {
          hv0 = to_f32(st[0 * kChannels + v_ch]);
          hv1 = to_f32(st[1 * kChannels + v_ch]);
          hv2 = to_f32(st[2 * kChannels + v_ch]);
        }
      }
    } else {
      if (start_init > 0 && conv_page >= 0) {
        const elem_t* st = conv_state_ptr + conv_page_elements(conv_page);
        ha0 = to_f32(st[0 * kChannels + k_ch]);
        ha1 = to_f32(st[1 * kChannels + k_ch]);
        ha2 = to_f32(st[2 * kChannels + k_ch]);
      }
    }
    // Every CTA of the key head read its Q/K window before the first CTA may write it back.
    cluster_sync();

    float s[kKPerThread][kVecV];
    if (start_init > 0) {
      const state_t* src = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim +
                           page_elements(page) + v_col;
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        const float4 v4 = load_state4(src + static_cast<int64_t>(k_start + ki) * kValueDim);
        s[ki][0] = v4.x;
        s[ki][1] = v4.y;
        s[ki][2] = v4.z;
        s[ki][3] = v4.w;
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

    auto write_state_slice = [&](state_t* dst, bool is_live) {
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        state_t* row_dst = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
        const float4 v4 = make_float4(s[ki][0], s[ki][1], s[ki][2], s[ki][3]);
        if (is_live) {
          store_state4(row_dst, v4);
        } else {
          store_state4_cs(row_dst, v4);
        }
      }
    };

    const int64_t qkv_stride = static_cast<int64_t>(qkv_stride_i32);
    for (int32_t i = 0; i < count; ++i) {
      const int32_t tok_i32 = first + i;
      const elem_t* qkv_row = qkv_ptr + static_cast<int64_t>(tok_i32) * qkv_stride;

      if (tid < 128) {
        float w_a[4];
        unpack_conv_taps4(s_wq[tid], w_a);
        const float xq = to_f32(qkv_row[q_ch]);
        const float acc_q = fmaf(w_a[3], xq, fmaf(w_a[2], ha2, fmaf(w_a[1], ha1, w_a[0] * ha0)));
        const float q_elem = to_f32(from_f32(acc_q / (1.0f + __expf(-acc_q))));
        ha0 = ha1;
        ha1 = ha2;
        ha2 = xq;
        sq[tid] = q_elem;

        if (tid < kVPerCta) {
          float w_v[4];
          unpack_conv_taps4(s_wv[tid], w_v);
          const float xv = to_f32(qkv_row[v_ch]);
          const float acc_v =
              fmaf(w_v[3], xv, fmaf(w_v[2], hv2, fmaf(w_v[1], hv1, w_v[0] * hv0)));
          const float v_elem = to_f32(from_f32(acc_v / (1.0f + __expf(-acc_v))));
          hv0 = hv1;
          hv1 = hv2;
          hv2 = xv;
          sv[tid] = v_elem;
        }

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
        float w_a[4];
        unpack_conv_taps4(s_wk[tid - 128], w_a);
        const int idx = tid - 128;
        const float xk = to_f32(qkv_row[k_ch]);
        const float acc_k = fmaf(w_a[3], xk, fmaf(w_a[2], ha2, fmaf(w_a[1], ha1, w_a[0] * ha0)));
        const float k_elem = to_f32(from_f32(acc_k / (1.0f + __expf(-acc_k))));
        ha0 = ha1;
        ha1 = ha2;
        ha2 = xk;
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
      for (int ki = 0; ki < kKPerThread; ++ki) {
        const float sk_val = sk[k_start + ki] * k_inv;
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          s[ki][vi] *= exp_g;
          partial_k[vi] = fmaf(sk_val, s[ki][vi], partial_k[vi]);
        }
      }
#pragma unroll
      for (int off = 16; off >= kVLanes; off >>= 1) {
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          partial_k[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_k[vi], off);
        }
      }
      if (sub_k == 0) {
        *reinterpret_cast<float4*>(&s_red_k[warp][v_local]) =
            make_float4(partial_k[0], partial_k[1], partial_k[2], partial_k[3]);
      }
      __syncthreads();

      float4 rec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int w = 0; w < kNormWarps; ++w) {
        const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_local]);
        rec.x += pk.x;
        rec.y += pk.y;
        rec.z += pk.z;
        rec.w += pk.w;
      }
      const float4 v4 = *reinterpret_cast<const float4*>(&sv[v_local]);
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
      for (int ki = 0; ki < kKPerThread; ++ki) {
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
#pragma unroll
      for (int off = 16; off >= kVLanes; off >>= 1) {
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          partial_q[vi] += __shfl_xor_sync(0xFFFFFFFFu, partial_q[vi], off);
        }
      }
      if (sub_k == 0) {
        *reinterpret_cast<float4*>(&s_red_q[warp][v_local]) =
            make_float4(partial_q[0], partial_q[1], partial_q[2], partial_q[3]);
      }
      __syncthreads();

      if (batch_norm) {
        // Defer inter-CTA cluster norm exchange until all `count <= 8` tokens finish so the
        // recurrence loop runs with ZERO cluster barriers (2 total instead of `count + 1`).
        if (tid < kVPerCta) {
          float raw_v = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) {
            raw_v += s_red_q[w][tid];
          }
          const float x_v = to_f32(from_f32(raw_v));
          s_out_x[i][tid] = x_v;
          const float w_ss = warp_sum(x_v * x_v);
          if constexpr (kVPerCta == 32) {
            if (tid == 0) {
              s_cta_ss[i] = w_ss;
            }
          } else {
            if (lane == 0) {
              s_norm_out[warp] = w_ss;
            }
            asm volatile("bar.sync 1, 64;" ::: "memory");
            if (tid == 0) {
              s_cta_ss[i] = s_norm_out[0] + s_norm_out[1];
            }
          }
        }
      } else {
        float x_v = 0.0f;
        if (tid < kVPerCta) {
          float raw_v = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) {
            raw_v += s_red_q[w][tid];
          }
          x_v = to_f32(from_f32(raw_v));
          const float w_ss = warp_sum(x_v * x_v);
          if constexpr (kVPerCta == 32) {
            if (tid == 0) {
              s_cta_ss[i & 1] = w_ss;
            }
          } else {
            if (lane == 0) {
              s_norm_out[warp] = w_ss;
            }
            asm volatile("bar.sync 1, 64;" ::: "memory");
            if (tid == 0) {
              s_cta_ss[i & 1] = s_norm_out[0] + s_norm_out[1];
            }
          }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#endif
        if (tid < kVPerCta) {
          const uint32_t local_ss_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&s_cta_ss[i & 1]));
          float total_ss = 0.0f;
#pragma unroll
          for (int cr = 0; cr < kClusterV; ++cr) {
            float peer_ss = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile(
                "{ .reg .u32 rem;\n"
                "  mapa.shared::cluster.u32 rem, %1, %2;\n"
                "  ld.shared::cluster.f32 %0, [rem]; }\n"
                : "=f"(peer_ss)
                : "r"(local_ss_addr), "r"(peer_base + static_cast<uint32_t>(cr)));
#endif
            total_ss += peer_ss;
          }
          const float g_val =
              to_f32(z_ptr[tok_i32 * z_stride_i32 + head * kValueDim + v_base + tid]);
          const float inv_rms =
              rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
          const float opened = 1.0f / (1.0f + __expf(-g_val));
          const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
          const float y = (x_v * inv_rms * norm_w) * gated;
          out_ptr[(static_cast<int64_t>(tok_i32) * kValueHeads + head) * kValueDim + v_base +
                  tid] = from_f32(y);
        }
      }

      if (i + 1 < count) {
        state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;
        const bool is_ckpt = (checkpoint == start_init + i + 1);
        if (per_token != 0) {
          const int64_t tb = token_pages_ptr[tok_i32];
          if (tb >= 0) {
            write_state_slice(head_base + page_elements(tb) + v_col, false);
          }
        }
        if (is_ckpt) {
          write_state_slice(
              head_base + page_elements(checkpoint_pages_ptr[row]) + v_col,
              false);
        }
        if (conv_page >= 0) {
          const int64_t c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[tok_i32] : -1;
          const int64_t c_ck = is_ckpt ? conv_checkpoint_pages_ptr[row] : -1;
          const int64_t c_pages[2] = {c_tb, c_ck};
#pragma unroll
          for (int cb = 0; cb < 2; ++cb) {
            if (c_pages[cb] >= 0) {
              elem_t* cdst = conv_state_ptr + conv_page_elements(c_pages[cb]);
              if (tid < kVPerCta) {
                store_conv_ring3(cdst, kChannels, v_ch, hv0, hv1, hv2);
              }
              if (owns_qk_conv) {
                if (tid < 128) {
                  store_conv_ring3(cdst, kChannels, q_ch, ha0, ha1, ha2);
                } else {
                  store_conv_ring3(cdst, kChannels, k_ch, ha0, ha1, ha2);
                }
              }
            }
          }
        }
      }
    }

    if (batch_norm) {
      // Single batched cluster barrier to exchange `s_cta_ss[0..count-1]` across the cluster and
      // emit all gated RMS-normalized token outputs in one coalesced pass.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#else
      __syncthreads();
#endif
      if (tid < kVPerCta) {
        for (int32_t i = 0; i < count; ++i) {
          const uint32_t local_ss_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&s_cta_ss[i]));
          float total_ss = 0.0f;
#pragma unroll
          for (int cr = 0; cr < kClusterV; ++cr) {
            float peer_ss = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile(
                "{ .reg .u32 rem;\n"
                "  mapa.shared::cluster.u32 rem, %1, %2;\n"
                "  ld.shared::cluster.f32 %0, [rem]; }\n"
                : "=f"(peer_ss)
                : "r"(local_ss_addr), "r"(peer_base + static_cast<uint32_t>(cr)));
#endif
            total_ss += peer_ss;
          }
          const int32_t tok_i32 = first + i;
          const float g_val =
              to_f32(z_ptr[tok_i32 * z_stride_i32 + head * kValueDim + v_base + tid]);
          const float inv_rms =
              rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
          const float opened = 1.0f / (1.0f + __expf(-g_val));
          const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
          const float y = (s_out_x[i][tid] * inv_rms * norm_w) * gated;
          out_ptr[(static_cast<int64_t>(tok_i32) * kValueHeads + head) * kValueDim + v_base +
                  tid] = from_f32(y);
        }
      }
    }

    // Ensure every CTA in the cluster has finished reading peers' `s_cta_ss` and writing `out_ptr`
    // before any CTA signals dependent `out_proj` or exits (required by PTX DSMEM lifetime rules).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
    __syncthreads();
#endif

    const int32_t last_tok_i32 = first + count - 1;
    if (conv_page >= 0) {
      const int64_t last_c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[last_tok_i32] : -1;
      const bool conv_already_live = (conv_per_token != 0) && (last_c_tb == conv_page);
      const int64_t c_out[3] = {
          (checkpoint == end) ? conv_checkpoint_pages_ptr[row] : -1,
          last_c_tb,
          conv_already_live ? -1 : conv_page,
      };
#pragma unroll
      for (int cb = 0; cb < 3; ++cb) {
        if (c_out[cb] >= 0) {
          elem_t* cdst = conv_state_ptr + conv_page_elements(c_out[cb]);
          if (tid < kVPerCta) {
            store_conv_ring3(cdst, kChannels, v_ch, hv0, hv1, hv2);
          }
          if (owns_qk_conv) {
            if (tid < 128) {
              store_conv_ring3(cdst, kChannels, q_ch, ha0, ha1, ha2);
            } else {
              store_conv_ring3(cdst, kChannels, k_ch, ha0, ha1, ha2);
            }
          }
        }
      }
    }

    state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;
    const int64_t last_tb = (per_token != 0) ? token_pages_ptr[last_tok_i32] : -1;
    const bool already_live = (per_token != 0) && (last_tb == page);
    const int64_t out_pages[3] = {
        (checkpoint == end) ? checkpoint_pages_ptr[row] : -1,
        last_tb,
        already_live ? -1 : page,
    };
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      const int64_t dst_page = out_pages[b];
      if (dst_page >= 0) {
        write_state_slice(
            head_base + page_elements(dst_page) + v_col,
            dst_page == page);
      }
    }
  }
}
#endif
