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
#include "evoserve_pdl.h"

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
#ifndef EVOSERVE_SINGLE_CHUNK
#define EVOSERVE_SINGLE_CHUNK 0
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
[[maybe_unused]] __device__ __forceinline__ float4 load_state4(const state_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  float4 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const float4*>(ptr);
#endif
}
[[maybe_unused]] __device__ __forceinline__ void store_state4(state_t* ptr, float4 v) {
  *reinterpret_cast<float4*>(ptr) = v;
}
[[maybe_unused]] __device__ __forceinline__ void store_state4_cs(state_t* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void prefetch_l2(const state_t* ptr) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}
[[maybe_unused]] __device__ __forceinline__ float2 load_state2(const state_t* ptr) {
  return *reinterpret_cast<const float2*>(ptr);
}
[[maybe_unused]] __device__ __forceinline__ void store_state2(state_t* ptr, float2 v) {
  *reinterpret_cast<float2*>(ptr) = v;
}
[[maybe_unused]] __device__ __forceinline__ float load_state1(const state_t* ptr) {
  return *ptr;
}
[[maybe_unused]] __device__ __forceinline__ void store_state1(state_t* ptr, float v) {
  *ptr = v;
}
#elif EVOSERVE_STATE_DTYPE == 1
using state_t = __nv_bfloat16;
[[maybe_unused]] __device__ __forceinline__ float4 load_state4(const state_t* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}
[[maybe_unused]] __device__ __forceinline__ void store_state4(state_t* ptr, float4 v) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const uint32_t*>(&lo);
  raw.y = *reinterpret_cast<const uint32_t*>(&hi);
  *reinterpret_cast<uint2*>(ptr) = raw;
}
[[maybe_unused]] __device__ __forceinline__ void store_state4_cs(state_t* ptr, float4 v) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  const uint32_t x = *reinterpret_cast<const uint32_t*>(&lo);
  const uint32_t y = *reinterpret_cast<const uint32_t*>(&hi);
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
               :: "l"(ptr), "r"(x), "r"(y)
               : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void prefetch_l2(const state_t* ptr) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}
[[maybe_unused]] __device__ __forceinline__ float2 load_state2(const state_t* ptr) {
  const uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}
[[maybe_unused]] __device__ __forceinline__ void store_state2(state_t* ptr, float2 v) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(v.x, v.y);
  *reinterpret_cast<uint32_t*>(ptr) = *reinterpret_cast<const uint32_t*>(&packed);
}
[[maybe_unused]] __device__ __forceinline__ float load_state1(const state_t* ptr) {
  return __bfloat162float(*ptr);
}
[[maybe_unused]] __device__ __forceinline__ void store_state1(state_t* ptr, float v) {
  *ptr = __float2bfloat16_rn(v);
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

[[maybe_unused]] __device__ __forceinline__ void pin_before_wait(uint32_t dep, uint64_t never) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      :: "r"(dep), "l"(never)
      : "memory");
#else
  (void)dep; (void)never;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void prefetch_l2_bulk(const void* ptr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(ptr), "r"(bytes));
#else
  (void)ptr; (void)bytes;
#endif
}

// The element of `state_ptr`, the field's view of the device arena, at which the page at byte
// offset `page` starts. The page columns hold u64 byte offsets read as `int64_t`: a caller tests
// `page < 0` (`u64::MAX`, no page) first. Every page is 256-byte aligned, so the division is
// exact and the vector state accesses below stay aligned.
__device__ __forceinline__ int64_t page_elements(int64_t page) {
  return static_cast<int64_t>(static_cast<uint64_t>(page) / sizeof(state_t));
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
  // The model parameters, which no kernel of a step writes: read before the wait.
  EVOSERVE_PDL_CONSTANT(a_log_ptr);
  EVOSERVE_PDL_CONSTANT(dt_bias_ptr);
  const int v_tile = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.z);
  const int v_base = v_tile * kTileV;
  const int key_head = head / (kValueHeads / kKeyHeads);
  const int tid = static_cast<int>(threadIdx.x);

  // The gate constants are model parameters: fetch them while the upstream grid drains.
  const float neg_exp_a_log = -expf(to_f32(a_log_ptr[head]));
  const float dt_bias = to_f32(dt_bias_ptr[head]);
  pin_before_wait(
      __float_as_uint(neg_exp_a_log) ^ __float_as_uint(dt_bias),
      reinterpret_cast<uint64_t>(a_log_ptr));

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
  // The model parameters, which no kernel of a step writes: read before the wait.
  EVOSERVE_PDL_CONSTANT(a_log_ptr);
  EVOSERVE_PDL_CONSTANT(dt_bias_ptr);
  EVOSERVE_PDL_CONSTANT(norm_weight_ptr);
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
    pin_before_wait(
        __float_as_uint(norm_w) ^ __float_as_uint(neg_exp_a_log) ^ __float_as_uint(dt_bias),
        reinterpret_cast<uint64_t>(norm_weight_ptr));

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


// The element of `conv_state_ptr`, the `WINDOW` field's view of the device arena, at which the
// page at byte offset `page` starts (`page_elements` for the `MATRICES` view).
__device__ __forceinline__ int64_t conv_page_elements(int64_t page) {
  return static_cast<int64_t>(static_cast<uint64_t>(page) / sizeof(elem_t));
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
  // The model parameters, which no kernel of a step writes: read before the wait.
  EVOSERVE_PDL_CONSTANT(conv_weight_ptr);
  EVOSERVE_PDL_CONSTANT(a_log_ptr);
  EVOSERVE_PDL_CONSTANT(dt_bias_ptr);
  EVOSERVE_PDL_CONSTANT(norm_weight_ptr);
  if constexpr (!kValueRows && kKeyDim == 128 && kValueDim == 128 &&
                (kClusterV == 1 || kClusterV == 2 || kClusterV == 4) &&
                (!kSmemState ||
                 (kClusterV == 1 && EVOSERVE_DTYPE == 1 &&
                  (EVOSERVE_STATE_DTYPE == 0 || EVOSERVE_STATE_DTYPE == 1)))) {
    constexpr int kNormWarps = 8;
    constexpr int kKPerWarp = kKeyDim / kNormWarps;  // 16
    constexpr int kVPerCta = kValueDim / kClusterV;  // 128, 64, or 32
    constexpr int kVecV = kVPerCta / 32;             // 4, 2, or 1
    constexpr int kGroupSize = kValueHeads / kKeyHeads;
    constexpr int kClusterSize = kGroupSize * kClusterV;
    constexpr int kKeyWidth = kKeyHeads * kKeyDim;
    constexpr int kChannels = 2 * kKeyWidth + kValueHeads * kValueDim;
    constexpr int kHoistMax = 4;
    constexpr int kStateBytes = kKeyDim * kValueDim * static_cast<int>(sizeof(state_t));
    // FP32 state (`64 KiB`) exceeds the 48 KiB static shared-memory cap and lives in dynamic
    // shared memory (`shared = 65536`), reusing one `4 KiB` reduction scratch (`u_qr`) so total
    // shared memory stays at ~73.3 KiB (3 CTAs/SM = 444 CTAs/wave on 227 KiB SM100). BF16 state
    // (`32 KiB`) fits in static shared memory (`<= 48 KiB`, 4 CTAs/SM = 592 CTAs/wave) with
    // separate K/Q reduction buffers and zero extra barriers.
    constexpr bool kDynSmemMat = kSmemState && (EVOSERVE_STATE_DTYPE == 0);

    const int cluster_x = static_cast<int>(blockIdx.x);
    const int head_in_group = (kClusterV == 1) ? cluster_x : (cluster_x / kClusterV);
    const int v_chunk = (kClusterV == 1) ? 0 : (cluster_x - head_in_group * kClusterV);
    const int v_base = (kClusterV == 1) ? 0 : (v_chunk * kVPerCta);
    const int key_head = static_cast<int>(blockIdx.y);
    const int head = key_head * kGroupSize + head_in_group;
    const uint32_t peer_base = static_cast<uint32_t>(head_in_group * kClusterV);
    const int row = static_cast<int>(blockIdx.z);
    const bool owns_qk_conv = (cluster_x == 0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_start = warp * kKPerWarp;
    const int v_local = lane * kVecV;
    const int v_col = (kClusterV == 1) ? v_local : (v_base + v_local);

    using qv_smem_t = typename std::conditional<kSmemState, elem_t, float>::type;
    extern __shared__ __align__(128) uint8_t s_dyn_smem[];
    __shared__ alignas(128)
        state_t s_mat_static[(kSmemState && !kDynSmemMat) ? kKeyDim : 1]
                            [(kSmemState && !kDynSmemMat) ? kValueDim : 1];
    __shared__ alignas(8) uint64_t s_mbar;
    __shared__ alignas(16) qv_smem_t sq[kHoistMax][kKeyDim];
    __shared__ alignas(16) qv_smem_t sk[kHoistMax][kKeyDim];
    __shared__ alignas(16) qv_smem_t sv[kHoistMax][kVPerCta];
    __shared__ elem_t s_out_raw[kSmemState ? 1 : kHoistMax][kSmemState ? 1 : kVPerCta];
    __shared__ elem_t s_ha[kSmemState ? 1 : 256][kSmemState ? 1 : 3];
    __shared__ elem_t s_hv[kSmemState ? 1 : kVPerCta][kSmemState ? 1 : 3];
    __shared__ qv_smem_t s_norm_w[kVPerCta];
    __shared__ float s_eg[kHoistMax];
    __shared__ float s_bt[kHoistMax];
    __shared__ float s_norm_q[kHoistMax][4];
    __shared__ float s_norm_k[kHoistMax][4];
    __shared__ float s_norm_out[kHoistMax][4];
    __shared__ float s_cta_ss[kHoistMax];
    __shared__ float s_head_const[2];
    __shared__ int64_t s_conv_page;
    __shared__ int64_t s_page;
    __shared__ int32_t s_meta[4];
    __shared__ alignas(16)
        float s_red_k[kDynSmemMat ? 1 : kNormWarps][kDynSmemMat ? 1 : kVPerCta];
    __shared__ union {
      alignas(16) elem_t conv_w[3][kKeyDim][4];
      alignas(16) float red_q[kNormWarps][kVPerCta];
    } u_qr;
    state_t* const s_mat_base =
        kDynSmemMat ? reinterpret_cast<state_t*>(s_dyn_smem) : &s_mat_static[0][0];

    // Preload immutable model weights (`norm_weight`, `a_log`, `dt_bias`, `conv_weight`) into
    // CTA-private shared memory before `griddepcontrol.wait` so they overlap the preceding
    // projection GEMM via Blackwell PDL. Every step-produced input, metadata column, and state
    // page is accessed strictly after the wait.
    if (tid < kVPerCta) {
      if constexpr (kSmemState) {
        s_norm_w[tid] = norm_weight_ptr[v_base + tid];
      } else {
        s_norm_w[tid] = to_f32(norm_weight_ptr[v_base + tid]);
      }
      const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + tid;
      copy_conv_taps4(u_qr.conv_w[1][tid], conv_weight_ptr, v_ch);
    }
    if (tid == 0) {
      s_head_const[0] = -expf(to_f32(a_log_ptr[head]));
      s_head_const[1] = to_f32(dt_bias_ptr[head]);
    }
    if (tid < 128) {
      const int32_t q_ch = key_head * kKeyDim + tid;
      copy_conv_taps4(u_qr.conv_w[0][tid], conv_weight_ptr, q_ch);
    } else {
      const int32_t k_ch = kKeyWidth + key_head * kKeyDim + (tid - 128);
      copy_conv_taps4(u_qr.conv_w[2][tid - 128], conv_weight_ptr, k_ch);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    // Zero any tail padding tokens past `offsets_ptr[rows]` so outputs remain deterministic.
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

    state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;
    const uint32_t s_mat_addr =
        kSmemState ? static_cast<uint32_t>(__cvta_generic_to_shared(s_mat_base)) : 0u;
    const uint32_t s_mbar_addr =
        kSmemState ? static_cast<uint32_t>(__cvta_generic_to_shared(&s_mbar)) : 0u;

    float s_reg[kSmemState ? 1 : kKPerWarp][kVecV];

    // Start the `MATRICES` load (TMA into shared memory in `kSmemState` mode) and read `WINDOW`
    // while it lands.
    if constexpr (kSmemState) {
      if (start_init > 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0) {
          asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s_mbar_addr));
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
                       :: "r"(s_mbar_addr), "n"(kStateBytes)
                       : "memory");
          asm volatile(
              "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
              :: "r"(s_mat_addr), "l"(head_base + page_elements(page)), "n"(kStateBytes),
                 "r"(s_mbar_addr)
              : "memory");
        }
#else
        const state_t* src = head_base + page_elements(page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const int row_k = k_start + ki;
          if constexpr (EVOSERVE_STATE_DTYPE == 0) {
            *reinterpret_cast<float4*>(s_mat_base + row_k * kValueDim + v_col) =
                *reinterpret_cast<const float4*>(src + static_cast<int64_t>(row_k) * kValueDim);
          } else {
            *reinterpret_cast<uint2*>(s_mat_base + row_k * kValueDim + v_col) =
                *reinterpret_cast<const uint2*>(src + static_cast<int64_t>(row_k) * kValueDim);
          }
        }
#endif
      } else {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* dst4 = reinterpret_cast<uint4*>(s_mat_base);
        for (int idx = tid; idx < kStateBytes / 16; idx += 256) {
          dst4[idx] = z4;
        }
      }
    }

    if (tid == 0) {
      s_conv_page = conv_page;
      s_page = page;
      s_meta[1] = start_init;
      s_meta[2] = checkpoint;
      s_meta[3] = end;
    }

    const elem_t zero_e = from_f32(0.0f);
    elem_t r_ha0 = zero_e, r_ha1 = zero_e, r_ha2 = zero_e;
    elem_t r_hv0 = zero_e, r_hv1 = zero_e, r_hv2 = zero_e;
    if (tid < 128) {
      const int32_t q_ch = key_head * kKeyDim + tid;
      if (start_init > 0 && conv_page >= 0) {
        const elem_t* st = conv_state_ptr + conv_page_elements(conv_page);
        r_ha0 = st[0 * kChannels + q_ch];
        r_ha1 = st[1 * kChannels + q_ch];
        r_ha2 = st[2 * kChannels + q_ch];
      }
      if (tid < kVPerCta && start_init > 0 && conv_page >= 0) {
        const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + tid;
        const elem_t* st = conv_state_ptr + conv_page_elements(conv_page);
        r_hv0 = st[0 * kChannels + v_ch];
        r_hv1 = st[1 * kChannels + v_ch];
        r_hv2 = st[2 * kChannels + v_ch];
      }
    } else {
      const int32_t k_ch = kKeyWidth + key_head * kKeyDim + (tid - 128);
      if (start_init > 0 && conv_page >= 0) {
        const elem_t* st = conv_state_ptr + conv_page_elements(conv_page);
        r_ha0 = st[0 * kChannels + k_ch];
        r_ha1 = st[1 * kChannels + k_ch];
        r_ha2 = st[2 * kChannels + k_ch];
      }
    }
    if constexpr (!kSmemState) {
      s_ha[tid][0] = r_ha0;
      s_ha[tid][1] = r_ha1;
      s_ha[tid][2] = r_ha2;
      if (tid < kVPerCta) {
        s_hv[tid][0] = r_hv0;
        s_hv[tid][1] = r_hv1;
        s_hv[tid][2] = r_hv2;
      }
    }

    // Every CTA of the key head read its Q/K window before the first CTA may write it back.
    if constexpr (kClusterSize > 1) {
      cluster_sync();
    }

    if constexpr (!kSmemState) {
      if (start_init > 0) {
        const state_t* src = head_base + page_elements(page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const state_t* row_src = src + static_cast<int64_t>(k_start + ki) * kValueDim;
          if constexpr (kVecV == 4) {
            const float4 v4 = load_state4(row_src);
            s_reg[ki][0] = v4.x;
            s_reg[ki][1] = v4.y;
            s_reg[ki][2] = v4.z;
            s_reg[ki][3] = v4.w;
          } else if constexpr (kVecV == 2) {
            const float2 v2 = load_state2(row_src);
            s_reg[ki][0] = v2.x;
            s_reg[ki][1] = v2.y;
          } else {
            s_reg[ki][0] = load_state1(row_src);
          }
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

    bool tma_mid_pending = false;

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
        const bool owns_v = (tid < kVPerCta);
        const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + tid;
        float w_q[4];
        float w_v[4];
        if (base == 0) {
          unpack_conv_taps4(u_qr.conv_w[0][tid], w_q);
          if (owns_v) {
            unpack_conv_taps4(u_qr.conv_w[1][tid], w_v);
          }
        } else {
          unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(q_ch) * 4, w_q);
          if (owns_v) {
            unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(v_ch) * 4, w_v);
          }
        }
        elem_t hq0 = kSmemState ? r_ha0 : s_ha[tid][0];
        elem_t hq1 = kSmemState ? r_ha1 : s_ha[tid][1];
        elem_t hq2 = kSmemState ? r_ha2 : s_ha[tid][2];
        elem_t hv0 = owns_v ? (kSmemState ? r_hv0 : s_hv[tid][0]) : zero_e;
        elem_t hv1 = owns_v ? (kSmemState ? r_hv1 : s_hv[tid][1]) : zero_e;
        elem_t hv2 = owns_v ? (kSmemState ? r_hv2 : s_hv[tid][2]) : zero_e;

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

          if constexpr (kSmemState) {
            sq[i][tid] = q_e;
          } else {
            sq[i][tid] = q_elem;
          }
          const float w_qss = warp_sum(q_elem * q_elem);
          if (lane == 0) {
            s_norm_q[i][warp] = w_qss;
          }

          if (owns_v) {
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
              sv[i][tid] = v_e;
            } else {
              sv[i][tid] = v_elem;
            }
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
                if (owns_v) {
                  cdst[0 * kChannels + v_ch] = hv0;
                  cdst[1 * kChannels + v_ch] = hv1;
                  cdst[2 * kChannels + v_ch] = hv2;
                }
                if (owns_qk_conv) {
                  cdst[0 * kChannels + q_ch] = hq0;
                  cdst[1 * kChannels + q_ch] = hq1;
                  cdst[2 * kChannels + q_ch] = hq2;
                }
              }
            }
          }
        }
        if constexpr (kSmemState) {
          r_ha0 = hq0;
          r_ha1 = hq1;
          r_ha2 = hq2;
          if (owns_v) {
            r_hv0 = hv0;
            r_hv1 = hv1;
            r_hv2 = hv2;
          }
        } else {
          s_ha[tid][0] = hq0;
          s_ha[tid][1] = hq1;
          s_ha[tid][2] = hq2;
          if (owns_v) {
            s_hv[tid][0] = hv0;
            s_hv[tid][1] = hv1;
            s_hv[tid][2] = hv2;
          }
        }
      } else {
        const int idx = tid - 128;
        const int32_t k_ch = kKeyWidth + key_head * kKeyDim + idx;
        float w_k[4];
        if (base == 0) {
          unpack_conv_taps4(u_qr.conv_w[2][idx], w_k);
        } else {
          unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(k_ch) * 4, w_k);
        }
        elem_t hk0 = kSmemState ? r_ha0 : s_ha[tid][0];
        elem_t hk1 = kSmemState ? r_ha1 : s_ha[tid][1];
        elem_t hk2 = kSmemState ? r_ha2 : s_ha[tid][2];

        for (int32_t i = 0; i < chunk; ++i) {
          const int32_t abs_i = base + i;
          const int32_t tok_i32 = first + abs_i;
          const elem_t* qkv_row =
              qkv_ptr + static_cast<int64_t>(tok_i32) * static_cast<int64_t>(qkv_stride_i32);

          const elem_t xk_e = qkv_row[k_ch];
          const float acc_k = fmaf(
              w_k[3], to_f32(xk_e),
              fmaf(w_k[2], to_f32(hk2), fmaf(w_k[1], to_f32(hk1), w_k[0] * to_f32(hk0))));
          const elem_t k_e = from_f32(acc_k / (1.0f + __expf(-acc_k)));
          const float k_elem = to_f32(k_e);
          hk0 = hk1;
          hk1 = hk2;
          hk2 = xk_e;

          if constexpr (kSmemState) {
            sk[i][idx] = k_e;
          } else {
            sk[i][idx] = k_elem;
          }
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
        if constexpr (kSmemState) {
          r_ha0 = hk0;
          r_ha1 = hk1;
          r_ha2 = hk2;
        } else {
          s_ha[tid][0] = hk0;
          s_ha[tid][1] = hk1;
          s_ha[tid][2] = hk2;
        }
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

        float partial_k[kVecV];
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          partial_k[vi] = 0.0f;
        }
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const float sk_val = smem_to_f32(sk[i][k_start + ki]) * k_inv;
          if constexpr (kSmemState) {
            const state_t* mat_ptr = s_mat_base + (k_start + ki) * kValueDim + v_local;
            if constexpr (EVOSERVE_STATE_DTYPE == 0) {
              const float4 s4 = *reinterpret_cast<const float4*>(mat_ptr);
              partial_k[0] = fmaf(sk_val, s4.x * exp_g, partial_k[0]);
              partial_k[1] = fmaf(sk_val, s4.y * exp_g, partial_k[1]);
              partial_k[2] = fmaf(sk_val, s4.z * exp_g, partial_k[2]);
              partial_k[3] = fmaf(sk_val, s4.w * exp_g, partial_k[3]);
            } else {
              const uint2 raw = *reinterpret_cast<const uint2*>(mat_ptr);
              const float2 f0 =
                  __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
              const float2 f1 =
                  __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
              partial_k[0] = fmaf(sk_val, f0.x * exp_g, partial_k[0]);
              partial_k[1] = fmaf(sk_val, f0.y * exp_g, partial_k[1]);
              partial_k[2] = fmaf(sk_val, f1.x * exp_g, partial_k[2]);
              partial_k[3] = fmaf(sk_val, f1.y * exp_g, partial_k[3]);
            }
          } else {
#pragma unroll
            for (int vi = 0; vi < kVecV; ++vi) {
              s_reg[ki][vi] *= exp_g;
              partial_k[vi] = fmaf(sk_val, s_reg[ki][vi], partial_k[vi]);
            }
          }
        }
        if constexpr (kDynSmemMat) {
          *reinterpret_cast<float4*>(&u_qr.red_q[warp][v_local]) =
              make_float4(partial_k[0], partial_k[1], partial_k[2], partial_k[3]);
        } else if constexpr (kVecV == 4) {
          *reinterpret_cast<float4*>(&s_red_k[warp][v_local]) =
              make_float4(partial_k[0], partial_k[1], partial_k[2], partial_k[3]);
        } else if constexpr (kVecV == 2) {
          *reinterpret_cast<float2*>(&s_red_k[warp][v_local]) =
              make_float2(partial_k[0], partial_k[1]);
        } else {
          s_red_k[warp][v_local] = partial_k[0];
        }
        if constexpr (kSmemState) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          // Prior token's intermediate TMA store only reads `s_mat_base`, overlapping this
          // token's Pass 1; drain it before Pass 2 overwrites `s_mat_base`.
          if (tma_mid_pending) {
            asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
            tma_mid_pending = false;
          }
#endif
        }
        __syncthreads();

        float rec[kVecV];
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          rec[vi] = 0.0f;
        }
#pragma unroll
        for (int w = 0; w < kNormWarps; ++w) {
          if constexpr (kDynSmemMat) {
            const float4 pk = *reinterpret_cast<const float4*>(&u_qr.red_q[w][v_local]);
            rec[0] += pk.x;
            rec[1] += pk.y;
            rec[2] += pk.z;
            rec[3] += pk.w;
          } else if constexpr (kVecV == 4) {
            const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_local]);
            rec[0] += pk.x;
            rec[1] += pk.y;
            rec[2] += pk.z;
            rec[3] += pk.w;
          } else if constexpr (kVecV == 2) {
            const float2 pk = *reinterpret_cast<const float2*>(&s_red_k[w][v_local]);
            rec[0] += pk.x;
            rec[1] += pk.y;
          } else {
            rec[0] += s_red_k[w][v_local];
          }
        }
        if constexpr (kDynSmemMat) {
          // Wait until every warp finished reading `u_qr.red_q` before Pass 2 reuses it.
          __syncthreads();
        }
        float v_val[kVecV];
        if constexpr (kSmemState) {
          const uint2 vr = *reinterpret_cast<const uint2*>(&sv[i][v_local]);
          const float2 vf0 =
              __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
          const float2 vf1 =
              __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
          v_val[0] = vf0.x;
          v_val[1] = vf0.y;
          v_val[2] = vf1.x;
          v_val[3] = vf1.y;
        } else if constexpr (kVecV == 4) {
          const float4 v4 = *reinterpret_cast<const float4*>(&sv[i][v_local]);
          v_val[0] = v4.x;
          v_val[1] = v4.y;
          v_val[2] = v4.z;
          v_val[3] = v4.w;
        } else if constexpr (kVecV == 2) {
          const float2 v2 = *reinterpret_cast<const float2*>(&sv[i][v_local]);
          v_val[0] = v2.x;
          v_val[1] = v2.y;
        } else {
          v_val[0] = sv[i][v_local];
        }
        const float beta = s_bt[i];
        float delta[kVecV];
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          delta[vi] = (v_val[vi] - rec[vi]) * beta;
        }

        const float q_inv = rsqrtf(
                                (s_norm_q[i][0] + s_norm_q[i][1]) +
                                (s_norm_q[i][2] + s_norm_q[i][3]) + kL2Eps) *
                            scale;
        float partial_q[kVecV];
#pragma unroll
        for (int vi = 0; vi < kVecV; ++vi) {
          partial_q[vi] = 0.0f;
        }

        state_t* mid_tb_dst = nullptr;
        state_t* mid_ck_dst = nullptr;
        if constexpr (!kSmemState) {
          if (abs_i + 1 < count) {
            const int64_t mid_tb = (per_token != 0) ? token_pages_ptr[tok_i32] : -1;
            const int64_t mid_ck =
                (s_meta[2] == s_meta[1] + abs_i + 1) ? checkpoint_pages_ptr[row] : -1;
            if (mid_tb >= 0) mid_tb_dst = state_ptr + static_cast<int64_t>(head) * (kKeyDim * kValueDim) + page_elements(mid_tb) + v_col;
            if (mid_ck >= 0) mid_ck_dst = head_base + page_elements(mid_ck) + v_col;
          }
        }

#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const float sk_val = smem_to_f32(sk[i][k_start + ki]) * k_inv;
          const float sq_val = smem_to_f32(sq[i][k_start + ki]) * q_inv;
          float u[kVecV];
          if constexpr (kSmemState) {
            state_t* mat_ptr = s_mat_base + (k_start + ki) * kValueDim + v_local;
            if constexpr (EVOSERVE_STATE_DTYPE == 0) {
              const float4 s4 = *reinterpret_cast<const float4*>(mat_ptr);
              u[0] = fmaf(sk_val, delta[0], s4.x * exp_g);
              u[1] = fmaf(sk_val, delta[1], s4.y * exp_g);
              u[2] = fmaf(sk_val, delta[2], s4.z * exp_g);
              u[3] = fmaf(sk_val, delta[3], s4.w * exp_g);
            } else {
              const uint2 raw = *reinterpret_cast<const uint2*>(mat_ptr);
              const float2 f0 =
                  __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
              const float2 f1 =
                  __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
              u[0] = fmaf(sk_val, delta[0], f0.x * exp_g);
              u[1] = fmaf(sk_val, delta[1], f0.y * exp_g);
              u[2] = fmaf(sk_val, delta[2], f1.x * exp_g);
              u[3] = fmaf(sk_val, delta[3], f1.y * exp_g);
            }
          } else {
#pragma unroll
            for (int vi = 0; vi < kVecV; ++vi) {
              u[vi] = fmaf(sk_val, delta[vi], s_reg[ki][vi]);
            }
          }
#pragma unroll
          for (int vi = 0; vi < kVecV; ++vi) {
            partial_q[vi] = fmaf(sq_val, u[vi], partial_q[vi]);
          }
#if EVOSERVE_STATE_DTYPE == 1
          if constexpr (kSmemState) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(u[0], u[1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(u[2], u[3]);
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
            *reinterpret_cast<uint2*>(s_mat_base + (k_start + ki) * kValueDim + v_local) =
                make_uint2(w0, w1);
          } else if constexpr (kVecV == 4) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(u[0], u[1]);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(u[2], u[3]);
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
            const float2 q0 = __bfloat1622float2(b0);
            const float2 q1 = __bfloat1622float2(b1);
            s_reg[ki][0] = q0.x;
            s_reg[ki][1] = q0.y;
            s_reg[ki][2] = q1.x;
            s_reg[ki][3] = q1.y;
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
          } else if constexpr (kVecV == 2) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(u[0], u[1]);
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
            const float2 q0 = __bfloat1622float2(b0);
            s_reg[ki][0] = q0.x;
            s_reg[ki][1] = q0.y;
            if (mid_tb_dst != nullptr) {
              asm volatile("st.global.cs.u32 [%0], %1;"
                           :: "l"(mid_tb_dst + static_cast<int64_t>(k_start + ki) * kValueDim),
                              "r"(w0)
                           : "memory");
            }
            if (mid_ck_dst != nullptr) {
              asm volatile("st.global.cs.u32 [%0], %1;"
                           :: "l"(mid_ck_dst + static_cast<int64_t>(k_start + ki) * kValueDim),
                              "r"(w0)
                           : "memory");
            }
          } else {
            const __nv_bfloat16 b0 = __float2bfloat16_rn(u[0]);
            const uint16_t w0 = *reinterpret_cast<const uint16_t*>(&b0);
            s_reg[ki][0] = __bfloat162float(b0);
            if (mid_tb_dst != nullptr) {
              asm volatile("st.global.cs.u16 [%0], %1;"
                           :: "l"(mid_tb_dst + static_cast<int64_t>(k_start + ki) * kValueDim),
                              "h"(w0)
                           : "memory");
            }
            if (mid_ck_dst != nullptr) {
              asm volatile("st.global.cs.u16 [%0], %1;"
                           :: "l"(mid_ck_dst + static_cast<int64_t>(k_start + ki) * kValueDim),
                              "h"(w0)
                           : "memory");
            }
          }
#else
          if constexpr (kSmemState) {
            *reinterpret_cast<float4*>(s_mat_base + (k_start + ki) * kValueDim + v_local) =
                make_float4(u[0], u[1], u[2], u[3]);
          } else {
#pragma unroll
            for (int vi = 0; vi < kVecV; ++vi) {
              s_reg[ki][vi] = u[vi];
            }
            if (mid_tb_dst != nullptr) {
              state_t* d = mid_tb_dst + static_cast<int64_t>(k_start + ki) * kValueDim;
              if constexpr (kVecV == 4) {
                if (gridDim.z > 32u) {
                  store_state4_cs(d, make_float4(u[0], u[1], u[2], u[3]));
                } else {
                  store_state4(d, make_float4(u[0], u[1], u[2], u[3]));
                }
              } else if constexpr (kVecV == 2) {
                store_state2(d, make_float2(u[0], u[1]));
              } else {
                store_state1(d, u[0]);
              }
            }
            if (mid_ck_dst != nullptr) {
              state_t* d = mid_ck_dst + static_cast<int64_t>(k_start + ki) * kValueDim;
              if constexpr (kVecV == 4) {
                if (gridDim.z > 32u) {
                  store_state4_cs(d, make_float4(u[0], u[1], u[2], u[3]));
                } else {
                  store_state4(d, make_float4(u[0], u[1], u[2], u[3]));
                }
              } else if constexpr (kVecV == 2) {
                store_state2(d, make_float2(u[0], u[1]));
              } else {
                store_state1(d, u[0]);
              }
            }
          }
#endif
        }
        if constexpr (kVecV == 4) {
          *reinterpret_cast<float4*>(&u_qr.red_q[warp][v_local]) =
              make_float4(partial_q[0], partial_q[1], partial_q[2], partial_q[3]);
        } else if constexpr (kVecV == 2) {
          *reinterpret_cast<float2*>(&u_qr.red_q[warp][v_local]) =
              make_float2(partial_q[0], partial_q[1]);
        } else {
          u_qr.red_q[warp][v_local] = partial_q[0];
        }
        __syncthreads();

        if constexpr (kSmemState) {
          // Emit intermediate verification/checkpoint state snapshots through the TMA bulk copy
          // engine while token `i`'s output reduction and token `i + 1`'s Pass 1 run in parallel.
          if (abs_i + 1 < count && tid == 0) {
            const int64_t mid_tb = (per_token != 0) ? token_pages_ptr[tok_i32] : -1;
            const int64_t mid_ck =
                (s_meta[2] == s_meta[1] + abs_i + 1) ? checkpoint_pages_ptr[row] : -1;
            if (mid_tb >= 0 || mid_ck >= 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              if (mid_tb >= 0) {
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                             :: "l"(head_base + page_elements(mid_tb)), "r"(s_mat_addr),
                                "n"(kStateBytes)
                             : "memory");
              }
              if (mid_ck >= 0 && mid_ck != mid_tb) {
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                             :: "l"(head_base + page_elements(mid_ck)), "r"(s_mat_addr),
                                "n"(kStateBytes)
                             : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              tma_mid_pending = true;
#endif
            }
          }
        }

        if (tid < kVPerCta) {
          float raw_v = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) {
            raw_v += u_qr.red_q[w][tid];
          }
          if constexpr (kSmemState) {
            // `sv[i]` was consumed before the barrier above; reuse it for `out_raw[i]`.
            sv[i][tid] = from_f32(raw_v);
          } else {
            s_out_raw[i][tid] = from_f32(raw_v);
          }
        }
        if constexpr (kDynSmemMat) {
          if (i + 1 < chunk) {
            __syncthreads();
          }
        }
      }

      // Batched 8-warp Gated RMSNorm across all `chunk <= 4` tokens.
      __syncthreads();
      if constexpr (kClusterV == 1) {
        const int half = tid >> 7;
        const int v_idx = tid & 127;
        const int local_warp = warp & 3;
        const float nw_val = smem_to_f32(s_norm_w[v_idx]);
        for (int32_t i = half; i < chunk; i += 2) {
          const int64_t tok = static_cast<int64_t>(first + base + i);
          const float x_v = kSmemState ? smem_to_f32(sv[i][v_idx]) : to_f32(s_out_raw[i][v_idx]);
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
      } else {
        // Every token in the chunk reduces its `kVPerCta` slice in parallel across dedicated
        // warps, exchanges the `kClusterV` scalar sums in one cluster barrier in exact
        // `((ss0 + ss1) + (ss2 + ss3))` IEEE-754 order, and emits all outputs concurrently.
        constexpr int kWarpsPerTok = kVPerCta / 32;  // 2 for CLUSTER_V=2, 1 for CLUSTER_V=4
        const int tok_i = warp / kWarpsPerTok;
        const int local_w = warp - tok_i * kWarpsPerTok;
        const int v_idx = local_w * 32 + lane;
        float x_v = 0.0f;
        if (tok_i < chunk) {
          x_v = to_f32(s_out_raw[tok_i][v_idx]);
          const float w_ss = warp_sum(x_v * x_v);
          if constexpr (kWarpsPerTok == 1) {
            if (lane == 0) {
              s_cta_ss[tok_i] = w_ss;
            }
          } else {
            if (lane == 0) {
              s_norm_out[tok_i][local_w] = w_ss;
            }
          }
        }
        if constexpr (kWarpsPerTok > 1) {
          __syncthreads();
          if (tid < chunk) {
            s_cta_ss[tid] = s_norm_out[tid][0] + s_norm_out[tid][1];
          }
        }
        cluster_sync();
        if (tok_i < chunk) {
          const uint32_t local_ss_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&s_cta_ss[tok_i]));
          float peer_ss[kClusterV];
#pragma unroll
          for (int cr = 0; cr < kClusterV; ++cr) {
            float v = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile(
                "{ .reg .u32 rem;\n"
                "  mapa.shared::cluster.u32 rem, %1, %2;\n"
                "  ld.shared::cluster.f32 %0, [rem]; }\n"
                : "=f"(v)
                : "r"(local_ss_addr), "r"(peer_base + static_cast<uint32_t>(cr)));
#endif
            peer_ss[cr] = v;
          }
          const float total_ss = (kClusterV == 4)
                                     ? ((peer_ss[0] + peer_ss[1]) + (peer_ss[2] + peer_ss[3]))
                                     : (peer_ss[0] + peer_ss[1]);
          const int64_t tok = static_cast<int64_t>(first + base + tok_i);
          const float g_val = to_f32(
              z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + v_base + v_idx]);
          const float inv_rms =
              rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
          const float opened = 1.0f / (1.0f + __expf(-g_val));
          const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
          const float nw_val = smem_to_f32(s_norm_w[v_idx]);
          out_ptr[(tok * kValueHeads + head) * kValueDim + v_base + v_idx] =
              from_f32((x_v * inv_rms * nw_val) * gated);
        }
        // Keep DSMEM valid until every peer CTA finishes reading `s_cta_ss` and writing `out_ptr`.
        cluster_sync();
      }
    }

    // Release downstream `out_proj` GEMM before final-token `WINDOW` + `MATRICES` state writebacks.
    if constexpr (kClusterV == 1) {
      __syncthreads();
    }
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
          if (tid < kVPerCta) {
            const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + tid;
            cdst[0 * kChannels + v_ch] = kSmemState ? r_hv0 : s_hv[tid][0];
            cdst[1 * kChannels + v_ch] = kSmemState ? r_hv1 : s_hv[tid][1];
            cdst[2 * kChannels + v_ch] = kSmemState ? r_hv2 : s_hv[tid][2];
          }
          if (owns_qk_conv) {
            if (tid < 128) {
              const int32_t q_ch = key_head * kKeyDim + tid;
              cdst[0 * kChannels + q_ch] = kSmemState ? r_ha0 : s_ha[tid][0];
              cdst[1 * kChannels + q_ch] = kSmemState ? r_ha1 : s_ha[tid][1];
              cdst[2 * kChannels + q_ch] = kSmemState ? r_ha2 : s_ha[tid][2];
            } else {
              const int32_t k_ch = kKeyWidth + key_head * kKeyDim + (tid - 128);
              cdst[0 * kChannels + k_ch] = kSmemState ? r_ha0 : s_ha[tid][0];
              cdst[1 * kChannels + k_ch] = kSmemState ? r_ha1 : s_ha[tid][1];
              cdst[2 * kChannels + k_ch] = kSmemState ? r_ha2 : s_ha[tid][2];
            }
          }
        }
      }
    }

    const int64_t live_page = s_page;
    const int64_t last_tb = (per_token != 0) ? token_pages_ptr[last_tok_i32] : -1;
    const int64_t ckpt_page = at_ckpt ? checkpoint_pages_ptr[row] : -1;
    if constexpr (kSmemState) {
      const int64_t out_pages[3] = {
          (ckpt_page >= 0 && ckpt_page != live_page && ckpt_page != last_tb) ? ckpt_page : -1,
          (last_tb >= 0 && last_tb != live_page) ? last_tb : -1,
          live_page,
      };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (tid == 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          if (out_pages[b] >= 0) {
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                         :: "l"(head_base + page_elements(out_pages[b])), "r"(s_mat_addr),
                            "n"(kStateBytes)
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
            const int row_k = k_start + ki;
            if constexpr (EVOSERVE_STATE_DTYPE == 0) {
              *reinterpret_cast<float4*>(dst + static_cast<int64_t>(row_k) * kValueDim) =
                  *reinterpret_cast<const float4*>(s_mat_base + row_k * kValueDim + v_local);
            } else {
              *reinterpret_cast<uint2*>(dst + static_cast<int64_t>(row_k) * kValueDim) =
                  *reinterpret_cast<const uint2*>(s_mat_base + row_k * kValueDim + v_local);
            }
          }
        }
      }
#endif
    } else {
      const bool stream_evict = (gridDim.z > 32u);
      const int64_t cs_pages[2] = {
          (ckpt_page >= 0 && ckpt_page != live_page && ckpt_page != last_tb) ? ckpt_page : -1,
          (last_tb >= 0 && last_tb != live_page) ? last_tb : -1,
      };
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (cs_pages[b] >= 0) {
          state_t* dst = head_base + page_elements(cs_pages[b]) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            state_t* d = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
            if constexpr (kVecV == 4) {
              if (stream_evict) {
                store_state4_cs(
                    d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
              } else {
                store_state4(
                    d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
              }
            } else if constexpr (kVecV == 2) {
              store_state2(d, make_float2(s_reg[ki][0], s_reg[ki][1]));
            } else {
              store_state1(d, s_reg[ki][0]);
            }
          }
        }
      }
      {
        // When active batch rows exceed 32 (`gridDim.z > 32`, multi-layer recurrent state
        // working set overflows L2), stream writebacks (`st.global.cs`) so state traffic does not
        // evict attention KV or model weights; smaller batches stay L2-resident for `copy_pages`
        // and the next step.
        state_t* dst = head_base + page_elements(live_page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          state_t* d = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
          if constexpr (kVecV == 4) {
            if (stream_evict) {
              store_state4_cs(
                  d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            } else {
              store_state4(
                  d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            }
          } else if constexpr (kVecV == 2) {
            store_state2(d, make_float2(s_reg[ki][0], s_reg[ki][1]));
          } else {
            store_state1(d, s_reg[ki][0]);
          }
        }
      }
    }
  }
}

// Register-resident fused conv1d + GDN + Gated RMSNorm (`kClusterV in {1, 2, 4}`):
//
// Always vectorizes HBM state loads/stores to 128-bit (`kVecV = 4`, `float4` for FP32 state,
// `uint2` for BF16 state) across every `CLUSTER_V`:
// - `CLUSTER_V == 1`: 32 lanes x 4 V-cols = 128 V-cols, 16 K-rows/thread (64 state floats, 2 blk/SM).
// - `CLUSTER_V == 2`: 16 lanes x 4 V-cols = 64 V-cols, 2 half-warps x 8 K-rows/thread (32 floats, 4 blk/SM).
// - `CLUSTER_V == 4`:  8 lanes x 4 V-cols = 32 V-cols, 4 quarter-warps x 4 K-rows/thread (16 floats, 4 blk/SM).
//
// For the dominant decode and speculative-verify spans (`count <= 4`), `conv1d` pre-normalizes Q
// and K in shared memory while the initial state is prefetched into L2, and `s_reg` is scoped
// strictly after `conv1d` so `ptxas` compiles with zero register spills (`0 B` stack frame).
// Longer spans (`count > 4`) fall back to the multi-chunk loop with identical math.
__device__ __forceinline__ void gdn_conv_recurrent_norm_reg_impl(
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
  // The model parameters, which no kernel of a step writes: read before the wait.
  EVOSERVE_PDL_CONSTANT(conv_weight_ptr);
  EVOSERVE_PDL_CONSTANT(a_log_ptr);
  EVOSERVE_PDL_CONSTANT(dt_bias_ptr);
  EVOSERVE_PDL_CONSTANT(norm_weight_ptr);
  if constexpr (!kValueRows && kKeyDim == 128 && kValueDim == 128 &&
                (kClusterV == 1 || kClusterV == 2 || kClusterV == 4)) {
    constexpr int kNormWarps = 8;
    constexpr int kKPerWarp = kKeyDim / kNormWarps;  // 16
    constexpr int kVPerCta = kValueDim / kClusterV;  // 128, 64, or 32
    constexpr int kVecV = 4;
    constexpr int kVThreads = kVPerCta / kVecV;      // 32, 16, or 8
    constexpr int kSubWarp = 32 / kVThreads;         // 1, 2, or 4
    constexpr int kKPerThread = kKPerWarp / kSubWarp;  // 16, 8, or 4
    constexpr int kGroupSize = kValueHeads / kKeyHeads;
    constexpr int kClusterSize = kGroupSize * kClusterV;
    constexpr int kKeyWidth = kKeyHeads * kKeyDim;
    constexpr int kChannels = 2 * kKeyWidth + kValueHeads * kValueDim;
    constexpr int kHoistMax = 4;

    const int cluster_x = static_cast<int>(blockIdx.x);
    const int head_in_group = (kClusterV == 1) ? cluster_x : (cluster_x / kClusterV);
    const int v_chunk = (kClusterV == 1) ? 0 : (cluster_x - head_in_group * kClusterV);
    const int v_base = (kClusterV == 1) ? 0 : (v_chunk * kVPerCta);
    const int key_head = static_cast<int>(blockIdx.y);
    const int head = key_head * kGroupSize + head_in_group;
    const uint32_t peer_base = static_cast<uint32_t>(head_in_group * kClusterV);
    const int row = static_cast<int>(blockIdx.z);
    const bool owns_qk_conv = (cluster_x == 0);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 7;
    const int idx = tid & 127;
    const int local_warp = warp & 3;
    const int sub_w = (kSubWarp == 1) ? 0 : (lane / kVThreads);
    const int v_lane = (kSubWarp == 1) ? lane : (lane & (kVThreads - 1));
    const int k_base = warp * kKPerWarp + sub_w * kKPerThread;
    const int v_local = v_lane * kVecV;
    const int v_col = (kClusterV == 1) ? v_local : (v_base + v_local);

    __shared__ alignas(16) float sq[kHoistMax][kKeyDim];
    __shared__ alignas(16) float sk[kHoistMax][kKeyDim];
    __shared__ alignas(16) float sv[kHoistMax][kVPerCta];
    __shared__ elem_t s_out_raw[kHoistMax][kVPerCta];
    __shared__ float s_norm_w[kVPerCta];
    __shared__ float s_eg[kHoistMax];
    __shared__ float s_bt[kHoistMax];
    __shared__ float s_norm_qk[2][kHoistMax][4];
    __shared__ float s_norm_out[kHoistMax][4];
    __shared__ float s_cta_ss[kHoistMax];
    __shared__ alignas(16) float s_peer_ss[kClusterV][kHoistMax];
    __shared__ alignas(8) uint64_t s_norm_mbar;
    __shared__ float s_head_const[2];
    __shared__ int64_t s_pages[2 + kHoistMax];  // [0]=live_page, [1]=conv_page, [2..5]=token_pages
    __shared__ int32_t s_meta[4];               // [0]=unused, [1]=start_init, [2]=checkpoint, [3]=end
    __shared__ alignas(16) float s_red_k[kNormWarps][kVPerCta];
    __shared__ union {
      alignas(16) elem_t conv_w[3][kKeyDim][4];
      alignas(16) float red_q[kNormWarps][kVPerCta];
    } u_qr;

    // Preload immutable model weights before `griddepcontrol.wait` to overlap upstream GEMMs via PDL.
    const bool owns_v_conv = (kClusterV == 1) || (v_chunk == 0);
    if (tid < kVPerCta) {
      s_norm_w[tid] = to_f32(norm_weight_ptr[v_base + tid]);
    }
    if (tid == 0) {
      s_head_const[0] = -expf(to_f32(a_log_ptr[head]));
      s_head_const[1] = to_f32(dt_bias_ptr[head]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (kClusterV > 1 && EVOSERVE_SINGLE_CHUNK != 0) {
        const uint32_t mb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_norm_mbar));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb_addr) : "memory");
      }
#endif
    }
    if (half == 0) {
      const int32_t q_ch = key_head * kKeyDim + idx;
      copy_conv_taps4(u_qr.conv_w[0][idx], conv_weight_ptr, q_ch);
      if (owns_v_conv || idx < kVPerCta) {
        const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + (owns_v_conv ? idx : (v_base + idx));
        copy_conv_taps4(u_qr.conv_w[1][idx], conv_weight_ptr, v_ch);
      }
    } else {
      const int32_t k_ch = kKeyWidth + key_head * kKeyDim + idx;
      copy_conv_taps4(u_qr.conv_w[2][idx], conv_weight_ptr, k_ch);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    // Zero any tail padding tokens past `offsets_ptr[rows]`.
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
    const elem_t zero_e = from_f32(0.0f);

    // Compile-time single-chunk specialization (`count <= 4`, every decode and speculative-verify
    // step): finishes `conv1d` in a closed register scope before declaring `s_reg`, compiling with
    // zero spills (`cv=4` at 64 regs, `4 blk/SM`). For `cv=1` (16 K-rows/thread), `conv1d`
    // pre-normalizes `sq`/`sk` in SMEM; for `cv>1` (4–8 K-rows/thread), `conv1d` runs barrier-free
    // and applies `k_inv`/`q_inv` inside the short recurrence loop to avoid 4 `bar.sync` latencies.
    if constexpr (EVOSERVE_SINGLE_CHUNK != 0) {
      if (count > kHoistMax) return;

      {
        const bool do_v = (half == 0) && (owns_v_conv || idx < kVPerCta);
        const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + (owns_v_conv ? idx : (v_base + idx));
        const int32_t qk_ch = (half == 0 ? 0 : kKeyWidth) + key_head * kKeyDim + idx;
        elem_t r_ha0 = zero_e, r_ha1 = zero_e, r_ha2 = zero_e;
        elem_t r_hv0 = zero_e, r_hv1 = zero_e, r_hv2 = zero_e;
        if (start_init > 0 && conv_page >= 0) {
          const elem_t* cst_init = conv_state_ptr + conv_page_elements(conv_page);
          r_ha0 = cst_init[0 * kChannels + qk_ch];
          r_ha1 = cst_init[1 * kChannels + qk_ch];
          r_ha2 = cst_init[2 * kChannels + qk_ch];
          if (do_v) {
            r_hv0 = cst_init[0 * kChannels + v_ch];
            r_hv1 = cst_init[1 * kChannels + v_ch];
            r_hv2 = cst_init[2 * kChannels + v_ch];
          }
        }
        // Every token's convolution inputs and token page, loaded together before the per-token
        // loop: the loop's named barriers would otherwise order each token's global loads behind
        // the previous token's reduction, one load latency per token.
        elem_t x_a[kHoistMax], x_v[kHoistMax];
        int64_t c_tbs[kHoistMax];
#pragma unroll
        for (int i = 0; i < kHoistMax; ++i) {
          x_a[i] = zero_e;
          x_v[i] = zero_e;
          c_tbs[i] = -1;
          if (i < count) {
            const elem_t* qkv_row = qkv_ptr + static_cast<int64_t>(first + i) *
                                                  static_cast<int64_t>(qkv_stride_i32);
            x_a[i] = qkv_row[qk_ch];
            if (do_v) {
              x_v[i] = qkv_row[v_ch];
            }
            c_tbs[i] = (conv_per_token != 0) ? conv_token_pages_ptr[first + i] : -1;
          }
        }
        // Split-phase cluster sync: arrive with `.release` immediately after reading initial
        // `conv_state[conv_page]`, then overlap `prefetch_l2`, `s_meta`/`s_pages`, and
        // `decay_and_step` (`expf`/`log1pf`) with the cluster barrier before `wait.acquire`.
        if constexpr (kClusterSize > 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
#endif
        }
        if (start_init > 0 && tid == 0 && (kClusterV == 1 || v_chunk == 0)) {
          const state_t* psrc = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim +
                                page_elements(page);
          prefetch_l2_bulk(psrc, static_cast<uint32_t>(kKeyDim * kValueDim * sizeof(state_t)));
        }
        if (tid == 0) {
          s_pages[0] = page;
          s_pages[1] = conv_page;
          s_meta[0] = first;
          s_meta[1] = start_init;
          s_meta[2] = checkpoint;
          s_meta[3] = end;
        }
        if (tid < count) {
          const int64_t tok = static_cast<int64_t>(first + tid);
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
          s_pages[2 + tid] = (per_token != 0) ? token_pages_ptr[tok] : -1;
        }
        if constexpr (kClusterSize > 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#endif
        }
        if (half == 0) {
          float w_q[4], w_v[4];
          unpack_conv_taps4(u_qr.conv_w[0][idx], w_q);
          if (do_v) {
            unpack_conv_taps4(u_qr.conv_w[1][idx], w_v);
          }
#pragma unroll
          for (int32_t i = 0; i < kHoistMax; ++i) {
            if (i >= count) break;
            const int32_t tok_i32 = first + i;
            const elem_t xq = x_a[i];
            const float aq = fmaf(
                w_q[3], to_f32(xq),
                fmaf(w_q[2], to_f32(r_ha2), fmaf(w_q[1], to_f32(r_ha1), w_q[0] * to_f32(r_ha0))));
            const float qe = to_f32(from_f32(aq / (1.0f + __expf(-aq))));
            r_ha0 = r_ha1;
            r_ha1 = r_ha2;
            r_ha2 = xq;

            const float ss = warp_sum(qe * qe);
            if (lane == 0) {
              s_norm_qk[0][i][local_warp] = ss;
            }
            if constexpr (kClusterV == 1) {
              asm volatile("bar.sync 1, 128;" ::: "memory");
              const float inv = rsqrtf(
                  (s_norm_qk[0][i][0] + s_norm_qk[0][i][1]) +
                  (s_norm_qk[0][i][2] + s_norm_qk[0][i][3]) + kL2Eps);
              sq[i][idx] = qe * (inv * scale);
            } else {
              sq[i][idx] = qe;
            }
            if (do_v) {
              const elem_t xv = x_v[i];
              const float av = fmaf(
                  w_v[3], to_f32(xv),
                  fmaf(w_v[2], to_f32(r_hv2), fmaf(w_v[1], to_f32(r_hv1), w_v[0] * to_f32(r_hv0))));
              const float ve = to_f32(from_f32(av / (1.0f + __expf(-av))));
              r_hv0 = r_hv1;
              r_hv1 = r_hv2;
              r_hv2 = xv;
              if (idx < kVPerCta) {
                sv[i][idx] = ve;
              }
            }
            if (conv_page >= 0 && owns_v_conv) {
              const int64_t c_tb = c_tbs[i];
              if (c_tb >= 0) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(c_tb);
                cdst[0 * kChannels + v_ch] = r_hv0;
                cdst[1 * kChannels + v_ch] = r_hv1;
                cdst[2 * kChannels + v_ch] = r_hv2;
                if (owns_qk_conv) {
                  cdst[0 * kChannels + qk_ch] = r_ha0;
                  cdst[1 * kChannels + qk_ch] = r_ha1;
                  cdst[2 * kChannels + qk_ch] = r_ha2;
                }
              }
              if (i + 1 == count && c_tb != conv_page) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(conv_page);
                cdst[0 * kChannels + v_ch] = r_hv0;
                cdst[1 * kChannels + v_ch] = r_hv1;
                cdst[2 * kChannels + v_ch] = r_hv2;
                if (owns_qk_conv) {
                  cdst[0 * kChannels + qk_ch] = r_ha0;
                  cdst[1 * kChannels + qk_ch] = r_ha1;
                  cdst[2 * kChannels + qk_ch] = r_ha2;
                }
              }
              if (__builtin_expect(checkpoint == start_init + i + 1, 0)) {
                const int64_t c_ck = conv_checkpoint_pages_ptr[row];
                if (c_ck >= 0 && c_ck != c_tb && (i + 1 != count || c_ck != conv_page)) {
                  elem_t* cdst = conv_state_ptr + conv_page_elements(c_ck);
                  cdst[0 * kChannels + v_ch] = r_hv0;
                  cdst[1 * kChannels + v_ch] = r_hv1;
                  cdst[2 * kChannels + v_ch] = r_hv2;
                  if (owns_qk_conv) {
                    cdst[0 * kChannels + qk_ch] = r_ha0;
                    cdst[1 * kChannels + qk_ch] = r_ha1;
                    cdst[2 * kChannels + qk_ch] = r_ha2;
                  }
                }
              }
            }
          }
        } else {
          float w_k[4];
          unpack_conv_taps4(u_qr.conv_w[2][idx], w_k);
#pragma unroll
          for (int32_t i = 0; i < kHoistMax; ++i) {
            if (i >= count) break;
            const int32_t tok_i32 = first + i;
            const elem_t xk = x_a[i];
            const float ak = fmaf(
                w_k[3], to_f32(xk),
                fmaf(w_k[2], to_f32(r_ha2), fmaf(w_k[1], to_f32(r_ha1), w_k[0] * to_f32(r_ha0))));
            const float ke = to_f32(from_f32(ak / (1.0f + __expf(-ak))));
            r_ha0 = r_ha1;
            r_ha1 = r_ha2;
            r_ha2 = xk;

            const float ss = warp_sum(ke * ke);
            if (lane == 0) {
              s_norm_qk[1][i][local_warp] = ss;
            }
            if constexpr (kClusterV == 1) {
              asm volatile("bar.sync 2, 128;" ::: "memory");
              const float inv = rsqrtf(
                  (s_norm_qk[1][i][0] + s_norm_qk[1][i][1]) +
                  (s_norm_qk[1][i][2] + s_norm_qk[1][i][3]) + kL2Eps);
              sk[i][idx] = ke * inv;
            } else {
              sk[i][idx] = ke;
            }
            if (conv_page >= 0 && owns_qk_conv) {
              const int64_t c_tb = c_tbs[i];
              if (c_tb >= 0) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(c_tb);
                cdst[0 * kChannels + qk_ch] = r_ha0;
                cdst[1 * kChannels + qk_ch] = r_ha1;
                cdst[2 * kChannels + qk_ch] = r_ha2;
              }
              if (i + 1 == count && c_tb != conv_page) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(conv_page);
                cdst[0 * kChannels + qk_ch] = r_ha0;
                cdst[1 * kChannels + qk_ch] = r_ha1;
                cdst[2 * kChannels + qk_ch] = r_ha2;
              }
              if (__builtin_expect(checkpoint == start_init + i + 1, 0)) {
                const int64_t c_ck = conv_checkpoint_pages_ptr[row];
                if (c_ck >= 0 && c_ck != c_tb && (i + 1 != count || c_ck != conv_page)) {
                  elem_t* cdst = conv_state_ptr + conv_page_elements(c_ck);
                  cdst[0 * kChannels + qk_ch] = r_ha0;
                  cdst[1 * kChannels + qk_ch] = r_ha1;
                  cdst[2 * kChannels + qk_ch] = r_ha2;
                }
              }
            }
          }
        }
      }
      __syncthreads();

      const int64_t live_page = s_pages[0];
      state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;
      float s_reg[kKPerThread][kVecV];
      if (s_meta[1] > 0) {
        const state_t* src = head_base + page_elements(live_page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          const float4 v4 = load_state4(src + static_cast<int64_t>(k_base + ki) * kValueDim);
          s_reg[ki][0] = v4.x;
          s_reg[ki][1] = v4.y;
          s_reg[ki][2] = v4.z;
          s_reg[ki][3] = v4.w;
        }
      } else {
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          s_reg[ki][0] = 0.0f;
          s_reg[ki][1] = 0.0f;
          s_reg[ki][2] = 0.0f;
          s_reg[ki][3] = 0.0f;
        }
      }

      constexpr bool kStreamCs = (EVOSERVE_STATE_DTYPE == 0) && (kClusterV == 1);
      for (int32_t i = 0; i < count; ++i) {
        const float k_inv = (kClusterV == 1)
                                ? 1.0f
                                : rsqrtf((s_norm_qk[1][i][0] + s_norm_qk[1][i][1]) +
                                         (s_norm_qk[1][i][2] + s_norm_qk[1][i][3]) + kL2Eps);
        const float exp_g = s_eg[i];
        float pk0 = 0.0f, pk1 = 0.0f, pk2 = 0.0f, pk3 = 0.0f;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          const float sk_val =
              (kClusterV == 1) ? sk[i][k_base + ki] : (sk[i][k_base + ki] * k_inv);
          s_reg[ki][0] *= exp_g; pk0 = fmaf(sk_val, s_reg[ki][0], pk0);
          s_reg[ki][1] *= exp_g; pk1 = fmaf(sk_val, s_reg[ki][1], pk1);
          s_reg[ki][2] *= exp_g; pk2 = fmaf(sk_val, s_reg[ki][2], pk2);
          s_reg[ki][3] *= exp_g; pk3 = fmaf(sk_val, s_reg[ki][3], pk3);
        }
        if constexpr (kSubWarp >= 2) {
          pk0 += __shfl_xor_sync(0xFFFFFFFFu, pk0, 16);
          pk1 += __shfl_xor_sync(0xFFFFFFFFu, pk1, 16);
          pk2 += __shfl_xor_sync(0xFFFFFFFFu, pk2, 16);
          pk3 += __shfl_xor_sync(0xFFFFFFFFu, pk3, 16);
        }
        if constexpr (kSubWarp >= 4) {
          pk0 += __shfl_xor_sync(0xFFFFFFFFu, pk0, 8);
          pk1 += __shfl_xor_sync(0xFFFFFFFFu, pk1, 8);
          pk2 += __shfl_xor_sync(0xFFFFFFFFu, pk2, 8);
          pk3 += __shfl_xor_sync(0xFFFFFFFFu, pk3, 8);
        }
        if (sub_w == 0) {
          *reinterpret_cast<float4*>(&s_red_k[warp][v_local]) = make_float4(pk0, pk1, pk2, pk3);
        }
        __syncthreads();

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kNormWarps; ++w) {
          const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_local]);
          r0 += pk.x; r1 += pk.y; r2 += pk.z; r3 += pk.w;
        }
        const float4 v4 = *reinterpret_cast<const float4*>(&sv[i][v_local]);
        const float beta = s_bt[i];
        const float d0 = (v4.x - r0) * beta;
        const float d1 = (v4.y - r1) * beta;
        const float d2 = (v4.z - r2) * beta;
        const float d3 = (v4.w - r3) * beta;

        const float q_inv = (kClusterV == 1)
                                ? 1.0f
                                : (rsqrtf((s_norm_qk[0][i][0] + s_norm_qk[0][i][1]) +
                                          (s_norm_qk[0][i][2] + s_norm_qk[0][i][3]) + kL2Eps) *
                                   scale);
        float pq0 = 0.0f, pq1 = 0.0f, pq2 = 0.0f, pq3 = 0.0f;
        state_t* mid_tb_dst = nullptr;
        if (i + 1 < count) {
          const int64_t mid_tb = s_pages[2 + i];
          if (mid_tb >= 0) mid_tb_dst = head_base + page_elements(mid_tb) + v_col;
        }
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          const float sk_val =
              (kClusterV == 1) ? sk[i][k_base + ki] : (sk[i][k_base + ki] * k_inv);
          const float sq_val =
              (kClusterV == 1) ? sq[i][k_base + ki] : (sq[i][k_base + ki] * q_inv);
          const float u0 = fmaf(sk_val, d0, s_reg[ki][0]);
          const float u1 = fmaf(sk_val, d1, s_reg[ki][1]);
          const float u2 = fmaf(sk_val, d2, s_reg[ki][2]);
          const float u3 = fmaf(sk_val, d3, s_reg[ki][3]);
          pq0 = fmaf(sq_val, u0, pq0);
          pq1 = fmaf(sq_val, u1, pq1);
          pq2 = fmaf(sq_val, u2, pq2);
          pq3 = fmaf(sq_val, u3, pq3);
#if EVOSERVE_STATE_DTYPE == 1
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(u0, u1);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(u2, u3);
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
          const float2 q0 = __bfloat1622float2(b0);
          const float2 q1 = __bfloat1622float2(b1);
          s_reg[ki][0] = q0.x; s_reg[ki][1] = q0.y; s_reg[ki][2] = q1.x; s_reg[ki][3] = q1.y;
          if (mid_tb_dst != nullptr) {
            asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                         :: "l"(mid_tb_dst + static_cast<int64_t>(k_base + ki) * kValueDim),
                            "r"(w0), "r"(w1) : "memory");
          }
#else
          s_reg[ki][0] = u0; s_reg[ki][1] = u1; s_reg[ki][2] = u2; s_reg[ki][3] = u3;
          if (mid_tb_dst != nullptr) {
            state_t* d = mid_tb_dst + static_cast<int64_t>(k_base + ki) * kValueDim;
            if constexpr (kStreamCs) {
              store_state4_cs(d, make_float4(u0, u1, u2, u3));
            } else {
              store_state4(d, make_float4(u0, u1, u2, u3));
            }
          }
#endif
        }
        if constexpr (kSubWarp >= 2) {
          pq0 += __shfl_xor_sync(0xFFFFFFFFu, pq0, 16);
          pq1 += __shfl_xor_sync(0xFFFFFFFFu, pq1, 16);
          pq2 += __shfl_xor_sync(0xFFFFFFFFu, pq2, 16);
          pq3 += __shfl_xor_sync(0xFFFFFFFFu, pq3, 16);
        }
        if constexpr (kSubWarp >= 4) {
          pq0 += __shfl_xor_sync(0xFFFFFFFFu, pq0, 8);
          pq1 += __shfl_xor_sync(0xFFFFFFFFu, pq1, 8);
          pq2 += __shfl_xor_sync(0xFFFFFFFFu, pq2, 8);
          pq3 += __shfl_xor_sync(0xFFFFFFFFu, pq3, 8);
        }
        if (sub_w == 0) {
          *reinterpret_cast<float4*>(&u_qr.red_q[warp][v_local]) = make_float4(pq0, pq1, pq2, pq3);
        }
        __syncthreads();
        if (tid < kVPerCta) {
          float rv = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) {
            rv += u_qr.red_q[w][tid];
          }
          s_out_raw[i][tid] = from_f32(rv);
        }
        if (i + 1 < count && s_meta[2] == s_meta[1] + i + 1) {
          const int64_t mid_tb = s_pages[2 + i];
          const int64_t mid_ck = checkpoint_pages_ptr[row];
          if (mid_ck >= 0 && mid_ck != mid_tb) {
            state_t* mid_dst = head_base + page_elements(mid_ck) + v_col;
#pragma unroll
            for (int ki = 0; ki < kKPerThread; ++ki) {
              store_state4_cs(mid_dst + static_cast<int64_t>(k_base + ki) * kValueDim,
                              make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            }
          }
        }
      }

      __syncthreads();
      if constexpr (kClusterV == 1) {
        const float nw_val = s_norm_w[idx];
        for (int32_t i = half; i < count; i += 2) {
          const int64_t tok = static_cast<int64_t>(first + i);
          const float x_v = to_f32(s_out_raw[i][idx]);
          const float g_val =
              to_f32(z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + idx]);
          const float w_ss = warp_sum(x_v * x_v);
          if (lane == 0) s_norm_out[half][local_warp] = w_ss;
          if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
          else asm volatile("bar.sync 2, 128;" ::: "memory");
          const float total_ss = (s_norm_out[half][0] + s_norm_out[half][1]) +
                                 (s_norm_out[half][2] + s_norm_out[half][3]);
          const float inv_rms =
              rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
          const float opened = 1.0f / (1.0f + __expf(-g_val));
          const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
          out_ptr[(tok * kValueHeads + head) * kValueDim + idx] =
              from_f32((x_v * inv_rms * nw_val) * gated);
        }
        __syncthreads();
      } else {
        constexpr int kWarpsPerTok = kVPerCta / 32;
        const int tok_i = warp / kWarpsPerTok;
        const int local_w = warp - tok_i * kWarpsPerTok;
        const int v_idx = local_w * 32 + lane;
        float x_v = 0.0f;
        if (tok_i < count) {
          x_v = to_f32(s_out_raw[tok_i][v_idx]);
          const float w_ss = warp_sum(x_v * x_v);
          if constexpr (kWarpsPerTok == 1) {
            if (lane == 0) s_cta_ss[tok_i] = w_ss;
          } else {
            if (lane == 0) s_norm_out[tok_i][local_w] = w_ss;
          }
        }
        __syncthreads();
        if constexpr (kWarpsPerTok > 1) {
          if (tid < count) s_cta_ss[tid] = s_norm_out[tid][0] + s_norm_out[tid][1];
          __syncthreads();
        }
        // Push this CTA's 4 partial norm sums into every peer CTA's `s_peer_ss[v_chunk]` via
        // `st.async` + `mbarrier::complete_tx::bytes`, avoiding `barrier.cluster`'s global
        // `MEMBAR.ALL.GPU`/`ERRBAR`/`CCTL.IVALL` stalls and eliminating any exit cluster sync.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (tid == 0) {
          const uint32_t local_mb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_norm_mbar));
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
                       :: "r"(local_mb), "r"(static_cast<uint32_t>(kClusterV * 16))
                       : "memory");
        }
        if (tid < kClusterV) {
          const uint32_t peer_rank = peer_base + static_cast<uint32_t>(tid);
          const uint32_t local_dst =
              static_cast<uint32_t>(__cvta_generic_to_shared(&s_peer_ss[v_chunk][0]));
          const uint32_t local_mb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_norm_mbar));
          uint32_t rem_dst, rem_mb;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                       : "=r"(rem_dst) : "r"(local_dst), "r"(peer_rank));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                       : "=r"(rem_mb) : "r"(local_mb), "r"(peer_rank));
          asm volatile(
              "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
              "[%0], {%1, %2, %3, %4}, [%5];"
              :: "r"(rem_dst), "f"(s_cta_ss[0]), "f"(s_cta_ss[1]),
                 "f"(s_cta_ss[2]), "f"(s_cta_ss[3]), "r"(rem_mb)
              : "memory");
        }
        if (tid == 0) {
          const uint32_t local_mb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_norm_mbar));
          uint32_t complete = 0u;
          while (!complete) {
            asm volatile(
                "{\n"
                "  .reg .pred p;\n"
                "  mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                "  selp.b32 %0, 1, 0, p;\n"
                "}\n"
                : "=r"(complete)
                : "r"(local_mb)
                : "memory");
          }
        }
        __syncthreads();
#endif
        if (tok_i < count) {
          const float total_ss =
              (kClusterV == 4)
                  ? ((s_peer_ss[0][tok_i] + s_peer_ss[1][tok_i]) +
                     (s_peer_ss[2][tok_i] + s_peer_ss[3][tok_i]))
                  : (s_peer_ss[0][tok_i] + s_peer_ss[1][tok_i]);
          const int64_t tok = static_cast<int64_t>(first + tok_i);
          const float g_val = to_f32(
              z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + v_base + v_idx]);
          const float inv_rms =
              rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
          const float opened = 1.0f / (1.0f + __expf(-g_val));
          const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
          out_ptr[(tok * kValueHeads + head) * kValueDim + v_base + v_idx] =
              from_f32((x_v * inv_rms * s_norm_w[v_idx]) * gated);
        }
        __syncthreads();
      }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

      const bool live_cs = (EVOSERVE_STATE_DTYPE == 0) && (gridDim.z >= 16u);
      const int64_t last_tb = s_pages[2 + count - 1];
      const int64_t ckpt_page = (s_meta[2] == s_meta[3]) ? checkpoint_pages_ptr[row] : -1;
      if (ckpt_page >= 0 && ckpt_page != live_page && ckpt_page != last_tb) {
        state_t* dst = head_base + page_elements(ckpt_page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          state_t* d = dst + static_cast<int64_t>(k_base + ki) * kValueDim;
          if constexpr (kStreamCs) {
            store_state4_cs(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          } else {
            store_state4(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          }
        }
      }
      if (last_tb >= 0 && last_tb != live_page) {
        state_t* dst = head_base + page_elements(last_tb) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          state_t* d = dst + static_cast<int64_t>(k_base + ki) * kValueDim;
          if constexpr (kStreamCs) {
            store_state4_cs(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          } else {
            store_state4(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          }
        }
      }
      {
        state_t* dst = head_base + page_elements(live_page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          state_t* d = dst + static_cast<int64_t>(k_base + ki) * kValueDim;
          if constexpr (kStreamCs) {
            if (live_cs) {
              store_state4_cs(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            } else {
              store_state4(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            }
          } else {
            store_state4(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          }
        }
      }
      return;
    } else {
    // General multi-chunk path (arbitrary `count >= 1`, bit-identical pre-normalized math).
    if (tid == 0) {
      s_pages[0] = page;
      s_pages[1] = conv_page;
      s_meta[0] = first;
      s_meta[1] = start_init;
      s_meta[2] = checkpoint;
      s_meta[3] = end;
    }
    __shared__ elem_t s_ha[256][3];
    __shared__ elem_t s_hv[kVPerCta][3];
    {
      const int32_t qk_ch = (half == 0 ? 0 : kKeyWidth) + key_head * kKeyDim + idx;
      const bool owns_v = (half == 0 && idx < kVPerCta);
      const elem_t* cst_init =
          (start_init > 0 && conv_page >= 0) ? (conv_state_ptr + conv_page_elements(conv_page)) : nullptr;
      if (cst_init != nullptr) {
        s_ha[tid][0] = cst_init[0 * kChannels + qk_ch];
        s_ha[tid][1] = cst_init[1 * kChannels + qk_ch];
        s_ha[tid][2] = cst_init[2 * kChannels + qk_ch];
        if (owns_v) {
          const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + idx;
          s_hv[idx][0] = cst_init[0 * kChannels + v_ch];
          s_hv[idx][1] = cst_init[1 * kChannels + v_ch];
          s_hv[idx][2] = cst_init[2 * kChannels + v_ch];
        }
      } else {
        s_ha[tid][0] = zero_e;
        s_ha[tid][1] = zero_e;
        s_ha[tid][2] = zero_e;
        if (owns_v) {
          s_hv[idx][0] = zero_e;
          s_hv[idx][1] = zero_e;
          s_hv[idx][2] = zero_e;
        }
      }
    }
    if constexpr (kClusterSize > 1) {
      cluster_sync();
    }

    state_t* const head_base = state_ptr + static_cast<int64_t>(head) * kKeyDim * kValueDim;
    float s_reg[kKPerThread][kVecV];
    if (start_init > 0) {
      const state_t* src = head_base + page_elements(page) + v_col;
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        const float4 v4 = load_state4(src + static_cast<int64_t>(k_base + ki) * kValueDim);
        s_reg[ki][0] = v4.x; s_reg[ki][1] = v4.y; s_reg[ki][2] = v4.z; s_reg[ki][3] = v4.w;
      }
    } else {
#pragma unroll
      for (int ki = 0; ki < kKPerThread; ++ki) {
        s_reg[ki][0] = 0.0f; s_reg[ki][1] = 0.0f; s_reg[ki][2] = 0.0f; s_reg[ki][3] = 0.0f;
      }
    }

    for (int32_t base = 0; base < count; base += kHoistMax) {
      const int32_t chunk = (count - base < kHoistMax) ? (count - base) : kHoistMax;
      if (base > 0) __syncthreads();
      if (tid < chunk) {
        const int64_t tok = static_cast<int64_t>(first + base + tid);
        float eg, bt;
        decay_and_step(
            to_f32(a_ptr[tok * static_cast<int64_t>(gate_stride_i32) + head]),
            to_f32(b_ptr[tok * static_cast<int64_t>(gate_stride_i32) + head]),
            s_head_const[0], s_head_const[1], eg, bt);
        s_eg[tid] = eg;
        s_bt[tid] = bt;
      }
      {
        const int32_t qk_ch = (half == 0 ? 0 : kKeyWidth) + key_head * kKeyDim + idx;
        const bool owns_v = (half == 0 && idx < kVPerCta);
        const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + idx;
        float w_qk[4], w_v[4];
        if (base == 0) {
          unpack_conv_taps4(u_qr.conv_w[half == 0 ? 0 : 2][idx], w_qk);
          if (owns_v) unpack_conv_taps4(u_qr.conv_w[1][idx], w_v);
        } else {
          unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(qk_ch) * 4, w_qk);
          if (owns_v) unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(v_ch) * 4, w_v);
        }
        elem_t ha0 = s_ha[tid][0], ha1 = s_ha[tid][1], ha2 = s_ha[tid][2];
        elem_t hv0 = owns_v ? s_hv[idx][0] : zero_e;
        elem_t hv1 = owns_v ? s_hv[idx][1] : zero_e;
        elem_t hv2 = owns_v ? s_hv[idx][2] : zero_e;
        for (int32_t i = 0; i < chunk; ++i) {
          const int32_t abs_i = base + i;
          const int32_t tok_i32 = first + abs_i;
          const elem_t* qkv_row =
              qkv_ptr + static_cast<int64_t>(tok_i32) * static_cast<int64_t>(qkv_stride_i32);
          const elem_t xqk = qkv_row[qk_ch];
          const float aqk = fmaf(
              w_qk[3], to_f32(xqk),
              fmaf(w_qk[2], to_f32(ha2), fmaf(w_qk[1], to_f32(ha1), w_qk[0] * to_f32(ha0))));
          const float qke = to_f32(from_f32(aqk / (1.0f + __expf(-aqk))));
          ha0 = ha1; ha1 = ha2; ha2 = xqk;
          const float ss = warp_sum(qke * qke);
          if (lane == 0) s_norm_qk[half][i][local_warp] = ss;
          if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
          else asm volatile("bar.sync 2, 128;" ::: "memory");
          const float inv = rsqrtf(
              (s_norm_qk[half][i][0] + s_norm_qk[half][i][1]) +
              (s_norm_qk[half][i][2] + s_norm_qk[half][i][3]) + kL2Eps);
          if (half == 0) {
            sq[i][idx] = qke * (inv * scale);
            if (owns_v) {
              const elem_t xv = qkv_row[v_ch];
              const float av = fmaf(
                  w_v[3], to_f32(xv),
                  fmaf(w_v[2], to_f32(hv2), fmaf(w_v[1], to_f32(hv1), w_v[0] * to_f32(hv0))));
              hv0 = hv1; hv1 = hv2; hv2 = xv;
              sv[i][idx] = to_f32(from_f32(av / (1.0f + __expf(-av))));
            }
          } else {
            sk[i][idx] = qke * inv;
          }
          if (abs_i + 1 < count && s_pages[1] >= 0 && (owns_v || owns_qk_conv)) {
            const bool is_ckpt = (s_meta[2] == s_meta[1] + abs_i + 1);
            const int64_t c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[tok_i32] : -1;
            const int64_t c_ck = is_ckpt ? conv_checkpoint_pages_ptr[row] : -1;
            const int64_t cp[2] = {c_tb, (c_ck != c_tb) ? c_ck : -1};
#pragma unroll
            for (int cb = 0; cb < 2; ++cb) {
              if (cp[cb] >= 0) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(cp[cb]);
                if (owns_v) {
                  cdst[0 * kChannels + v_ch] = hv0; cdst[1 * kChannels + v_ch] = hv1; cdst[2 * kChannels + v_ch] = hv2;
                }
                if (owns_qk_conv) {
                  cdst[0 * kChannels + qk_ch] = ha0; cdst[1 * kChannels + qk_ch] = ha1; cdst[2 * kChannels + qk_ch] = ha2;
                }
              }
            }
          }
        }
        s_ha[tid][0] = ha0; s_ha[tid][1] = ha1; s_ha[tid][2] = ha2;
        if (owns_v) { s_hv[idx][0] = hv0; s_hv[idx][1] = hv1; s_hv[idx][2] = hv2; }
      }
      __syncthreads();

      for (int32_t i = 0; i < chunk; ++i) {
        const int32_t abs_i = base + i;
        const int32_t tok_i32 = first + abs_i;
        const float exp_g = s_eg[i];
        float pk0 = 0.0f, pk1 = 0.0f, pk2 = 0.0f, pk3 = 0.0f;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          const float sk_val = sk[i][k_base + ki];
          s_reg[ki][0] *= exp_g; pk0 = fmaf(sk_val, s_reg[ki][0], pk0);
          s_reg[ki][1] *= exp_g; pk1 = fmaf(sk_val, s_reg[ki][1], pk1);
          s_reg[ki][2] *= exp_g; pk2 = fmaf(sk_val, s_reg[ki][2], pk2);
          s_reg[ki][3] *= exp_g; pk3 = fmaf(sk_val, s_reg[ki][3], pk3);
        }
        if constexpr (kSubWarp >= 2) {
          pk0 += __shfl_xor_sync(0xFFFFFFFFu, pk0, 16); pk1 += __shfl_xor_sync(0xFFFFFFFFu, pk1, 16);
          pk2 += __shfl_xor_sync(0xFFFFFFFFu, pk2, 16); pk3 += __shfl_xor_sync(0xFFFFFFFFu, pk3, 16);
        }
        if constexpr (kSubWarp >= 4) {
          pk0 += __shfl_xor_sync(0xFFFFFFFFu, pk0, 8); pk1 += __shfl_xor_sync(0xFFFFFFFFu, pk1, 8);
          pk2 += __shfl_xor_sync(0xFFFFFFFFu, pk2, 8); pk3 += __shfl_xor_sync(0xFFFFFFFFu, pk3, 8);
        }
        if (sub_w == 0) *reinterpret_cast<float4*>(&s_red_k[warp][v_local]) = make_float4(pk0, pk1, pk2, pk3);
        __syncthreads();
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kNormWarps; ++w) {
          const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_local]);
          r0 += pk.x; r1 += pk.y; r2 += pk.z; r3 += pk.w;
        }
        const float4 v4 = *reinterpret_cast<const float4*>(&sv[i][v_local]);
        const float beta = s_bt[i];
        const float d0 = (v4.x - r0) * beta, d1 = (v4.y - r1) * beta, d2 = (v4.z - r2) * beta, d3 = (v4.w - r3) * beta;
        float pq0 = 0.0f, pq1 = 0.0f, pq2 = 0.0f, pq3 = 0.0f;
        state_t* mid_tb_dst = nullptr;
        state_t* mid_ck_dst = nullptr;
        if (abs_i + 1 < count) {
          const int64_t mid_tb = (per_token != 0) ? token_pages_ptr[tok_i32] : -1;
          const int64_t mid_ck = (s_meta[2] == s_meta[1] + abs_i + 1) ? checkpoint_pages_ptr[row] : -1;
          if (mid_tb >= 0) mid_tb_dst = head_base + page_elements(mid_tb) + v_col;
          if (mid_ck >= 0 && mid_ck != mid_tb) mid_ck_dst = head_base + page_elements(mid_ck) + v_col;
        }
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          const float sk_val = sk[i][k_base + ki];
          const float sq_val = sq[i][k_base + ki];
          const float u0 = fmaf(sk_val, d0, s_reg[ki][0]);
          const float u1 = fmaf(sk_val, d1, s_reg[ki][1]);
          const float u2 = fmaf(sk_val, d2, s_reg[ki][2]);
          const float u3 = fmaf(sk_val, d3, s_reg[ki][3]);
          pq0 = fmaf(sq_val, u0, pq0); pq1 = fmaf(sq_val, u1, pq1);
          pq2 = fmaf(sq_val, u2, pq2); pq3 = fmaf(sq_val, u3, pq3);
#if EVOSERVE_STATE_DTYPE == 1
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(u0, u1);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(u2, u3);
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&b0);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&b1);
          const float2 q0 = __bfloat1622float2(b0);
          const float2 q1 = __bfloat1622float2(b1);
          s_reg[ki][0] = q0.x; s_reg[ki][1] = q0.y; s_reg[ki][2] = q1.x; s_reg[ki][3] = q1.y;
          if (mid_tb_dst != nullptr) asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(mid_tb_dst + static_cast<int64_t>(k_base + ki) * kValueDim), "r"(w0), "r"(w1) : "memory");
          if (mid_ck_dst != nullptr) asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(mid_ck_dst + static_cast<int64_t>(k_base + ki) * kValueDim), "r"(w0), "r"(w1) : "memory");
#else
          s_reg[ki][0] = u0; s_reg[ki][1] = u1; s_reg[ki][2] = u2; s_reg[ki][3] = u3;
          if (mid_tb_dst != nullptr) store_state4_cs(mid_tb_dst + static_cast<int64_t>(k_base + ki) * kValueDim, make_float4(u0, u1, u2, u3));
          if (mid_ck_dst != nullptr) store_state4_cs(mid_ck_dst + static_cast<int64_t>(k_base + ki) * kValueDim, make_float4(u0, u1, u2, u3));
#endif
        }
        if constexpr (kSubWarp >= 2) {
          pq0 += __shfl_xor_sync(0xFFFFFFFFu, pq0, 16); pq1 += __shfl_xor_sync(0xFFFFFFFFu, pq1, 16);
          pq2 += __shfl_xor_sync(0xFFFFFFFFu, pq2, 16); pq3 += __shfl_xor_sync(0xFFFFFFFFu, pq3, 16);
        }
        if constexpr (kSubWarp >= 4) {
          pq0 += __shfl_xor_sync(0xFFFFFFFFu, pq0, 8); pq1 += __shfl_xor_sync(0xFFFFFFFFu, pq1, 8);
          pq2 += __shfl_xor_sync(0xFFFFFFFFu, pq2, 8); pq3 += __shfl_xor_sync(0xFFFFFFFFu, pq3, 8);
        }
        if (sub_w == 0) *reinterpret_cast<float4*>(&u_qr.red_q[warp][v_local]) = make_float4(pq0, pq1, pq2, pq3);
        __syncthreads();
        if (tid < kVPerCta) {
          float rv = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) rv += u_qr.red_q[w][tid];
          s_out_raw[i][tid] = from_f32(rv);
        }
      }

      __syncthreads();
      if constexpr (kClusterV == 1) {
        const float nw_val = s_norm_w[idx];
        for (int32_t i = half; i < chunk; i += 2) {
          const int64_t tok = static_cast<int64_t>(first + base + i);
          const float x_v = to_f32(s_out_raw[i][idx]);
          const float g_val = to_f32(z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + idx]);
          const float w_ss = warp_sum(x_v * x_v);
          if (lane == 0) s_norm_out[half][local_warp] = w_ss;
          if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
          else asm volatile("bar.sync 2, 128;" ::: "memory");
          const float total_ss = (s_norm_out[half][0] + s_norm_out[half][1]) + (s_norm_out[half][2] + s_norm_out[half][3]);
          const float inv_rms = rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
          const float opened = 1.0f / (1.0f + __expf(-g_val));
          const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
          out_ptr[(tok * kValueHeads + head) * kValueDim + idx] = from_f32((x_v * inv_rms * nw_val) * gated);
        }
      } else {
        constexpr int kWarpsPerTok = kVPerCta / 32;
        const int tok_i = warp / kWarpsPerTok;
        const int local_w = warp - tok_i * kWarpsPerTok;
        const int v_idx = local_w * 32 + lane;
        float x_v = 0.0f;
        if (tok_i < chunk) {
          x_v = to_f32(s_out_raw[tok_i][v_idx]);
          const float w_ss = warp_sum(x_v * x_v);
          if constexpr (kWarpsPerTok == 1) { if (lane == 0) s_cta_ss[tok_i] = w_ss; }
          else { if (lane == 0) s_norm_out[tok_i][local_w] = w_ss; }
        }
        if constexpr (kWarpsPerTok > 1) {
          __syncthreads();
          if (tid < chunk) s_cta_ss[tid] = s_norm_out[tid][0] + s_norm_out[tid][1];
        }
        cluster_sync();
        if (tok_i < chunk) {
          const uint32_t local_ss_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_cta_ss[tok_i]));
          float peer_ss[kClusterV];
#pragma unroll
          for (int cr = 0; cr < kClusterV; ++cr) {
            float v = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("{ .reg .u32 rem; mapa.shared::cluster.u32 rem, %1, %2; ld.shared::cluster.f32 %0, [rem]; }"
                         : "=f"(v) : "r"(local_ss_addr), "r"(peer_base + static_cast<uint32_t>(cr)));
#endif
            peer_ss[cr] = v;
          }
          const float total_ss = (kClusterV == 4)
                                     ? ((peer_ss[0] + peer_ss[1]) + (peer_ss[2] + peer_ss[3]))
                                     : (peer_ss[0] + peer_ss[1]);
          const int64_t tok = static_cast<int64_t>(first + base + tok_i);
          const float g_val = to_f32(z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + v_base + v_idx]);
          const float inv_rms = rsqrtf(total_ss * (1.0f / static_cast<float>(kValueDim)) + norm_eps);
          const float opened = 1.0f / (1.0f + __expf(-g_val));
          const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
          out_ptr[(tok * kValueHeads + head) * kValueDim + v_base + v_idx] =
              from_f32((x_v * inv_rms * s_norm_w[v_idx]) * gated);
        }
        cluster_sync();
      }
    }

    if constexpr (kClusterV == 1) __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const int32_t last_tok_i32 = first + count - 1;
    const int64_t c_page = s_pages[1];
    const bool at_ckpt = (s_meta[2] == s_meta[3]);
    if (c_page >= 0) {
      const int64_t last_c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[last_tok_i32] : -1;
      const int64_t c_ck = at_ckpt ? conv_checkpoint_pages_ptr[row] : -1;
      const int64_t c_out[3] = {
          c_ck,
          (last_c_tb != c_ck) ? last_c_tb : -1,
          (c_page != last_c_tb && c_page != c_ck) ? c_page : -1,
      };
#pragma unroll
      for (int cb = 0; cb < 3; ++cb) {
        if (c_out[cb] >= 0) {
          elem_t* cdst = conv_state_ptr + conv_page_elements(c_out[cb]);
          if (tid < kVPerCta) {
            const int32_t v_ch = 2 * kKeyWidth + head * kValueDim + v_base + tid;
            cdst[0 * kChannels + v_ch] = s_hv[tid][0];
            cdst[1 * kChannels + v_ch] = s_hv[tid][1];
            cdst[2 * kChannels + v_ch] = s_hv[tid][2];
          }
          if (owns_qk_conv) {
            const int32_t qk_ch = (half == 0 ? 0 : kKeyWidth) + key_head * kKeyDim + idx;
            cdst[0 * kChannels + qk_ch] = s_ha[tid][0];
            cdst[1 * kChannels + qk_ch] = s_ha[tid][1];
            cdst[2 * kChannels + qk_ch] = s_ha[tid][2];
          }
        }
      }
    }

    const int64_t live_page = s_pages[0];
    const int64_t last_tb = (per_token != 0) ? token_pages_ptr[last_tok_i32] : -1;
    const int64_t ckpt_page = at_ckpt ? checkpoint_pages_ptr[row] : -1;
    const bool live_cs = (EVOSERVE_STATE_DTYPE == 0) && (gridDim.z >= 16u);
    const int64_t cs_pages[2] = {
        (ckpt_page >= 0 && ckpt_page != live_page && ckpt_page != last_tb) ? ckpt_page : -1,
        (last_tb >= 0 && last_tb != live_page) ? last_tb : -1,
    };
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      if (cs_pages[b] >= 0) {
        state_t* dst = head_base + page_elements(cs_pages[b]) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          store_state4_cs(dst + static_cast<int64_t>(k_base + ki) * kValueDim,
                          make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
        }
      }
    }
      {
        state_t* dst = head_base + page_elements(live_page) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerThread; ++ki) {
          state_t* d = dst + static_cast<int64_t>(k_base + ki) * kValueDim;
          if (live_cs) {
            store_state4_cs(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          } else {
            store_state4(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          }
        }
      }
    }
  }
}

// Register-resident fused conv1d + GDN + Gated RMSNorm:
// `cv=1` (`64` state floats/thread) runs at `2 blk/SM` (`0 B` spills on `count <= 4`), while
// `cv=2` (`32` state floats/thread) and `cv=4` (`16` state floats/thread, `float4` vectorized)
// run at `4 blk/SM` (`64` regs, `592 CTAs/wave` on GB200).
extern "C" __global__ void __launch_bounds__(256, (EVOSERVE_CLUSTER_V <= 2) ? 2 : 4)
gdn_conv_recurrent_norm_kernel(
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
  gdn_conv_recurrent_norm_reg_impl(
      qkv_ptr, conv_weight_ptr, a_ptr, b_ptr, a_log_ptr, dt_bias_ptr, offsets_ptr, queries_ptr,
      seq_lens_ptr, pages_ptr, checkpoints_ptr, checkpoint_pages_ptr, token_pages_ptr, state_ptr,
      conv_pages_ptr, conv_checkpoint_pages_ptr, conv_token_pages_ptr, conv_state_ptr, out_ptr,
      qkv_stride_i32, gate_stride_i32, scale, per_token, conv_per_token, recurrent_tokens, tokens,
      z_ptr, norm_weight_ptr, z_stride_i32, norm_eps, sigmoid_gate);
}

// Single-CTA-per-key-head FP32 fused conv1d + GDN + Gated RMSNorm (`VALUE_HEADS / KEY_HEADS == 2`):
// Grid: `(1, KEY_HEADS, rows)`, Block: `(256, 1, 1)`, Cluster: `1` (zero cluster sync).
// Fits BS=64 (`256` CTAs) in one single wave at `2 blk/SM` (`296` CTAs/wave on GB200), halves
// Q/K conv1d + L2 normalization work, compiles with zero spills, and prefetches head 1's 64 KiB
// state into L2 during head 0's norm and writeback.
extern "C" __global__ void __launch_bounds__(256, 2)
gdn_conv_recurrent_norm_khead_kernel(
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
  // The model parameters, which no kernel of a step writes: read before the wait.
  EVOSERVE_PDL_CONSTANT(conv_weight_ptr);
  EVOSERVE_PDL_CONSTANT(a_log_ptr);
  EVOSERVE_PDL_CONSTANT(dt_bias_ptr);
  EVOSERVE_PDL_CONSTANT(norm_weight_ptr);
  if constexpr (!kValueRows && kKeyDim == 128 && kValueDim == 128 &&
                (kValueHeads / kKeyHeads) == 2 && EVOSERVE_STATE_DTYPE == 0) {
    constexpr int kNormWarps = 8;
    constexpr int kKPerWarp = kKeyDim / kNormWarps;  // 16
    constexpr int kKeyWidth = kKeyHeads * kKeyDim;
    constexpr int kChannels = 2 * kKeyWidth + kValueHeads * kValueDim;
    constexpr int kHoistMax = 4;

    const int key_head = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 7;
    const int idx = tid & 127;
    const int local_warp = warp & 3;
    const int v_col = lane << 2;
    const int k_start = warp << 4;

    __shared__ alignas(16) float sq[kHoistMax][kKeyDim];
    __shared__ alignas(16) float sk[kHoistMax][kKeyDim];
    __shared__ alignas(16) float sv[2][kHoistMax][kValueDim];
    __shared__ float s_norm_w[kValueDim];
    __shared__ float s_eg[2][kHoistMax];
    __shared__ float s_bt[2][kHoistMax];
    __shared__ float s_norm_qk[2][kHoistMax][4];
    __shared__ float s_norm_out[2][4];
    __shared__ float s_head_const[2][2];
    __shared__ elem_t s_out_raw[kHoistMax][kValueDim];
    __shared__ alignas(16) float s_red_k[kNormWarps][kValueDim];
    __shared__ union {
      alignas(16) elem_t conv_w[4][kKeyDim][4];
      alignas(16) float red_q[kNormWarps][kValueDim];
    } u_qr;
    __shared__ int64_t s_pages[2 + kHoistMax];
    __shared__ int32_t s_meta[4];

    if (half == 0) {
      s_norm_w[idx] = to_f32(norm_weight_ptr[idx]);
      copy_conv_taps4(u_qr.conv_w[0][idx], conv_weight_ptr, key_head * kKeyDim + idx);
      copy_conv_taps4(u_qr.conv_w[2][idx], conv_weight_ptr,
                      2 * kKeyWidth + (key_head * 2) * kValueDim + idx);
    } else {
      copy_conv_taps4(u_qr.conv_w[1][idx], conv_weight_ptr, kKeyWidth + key_head * kKeyDim + idx);
      copy_conv_taps4(u_qr.conv_w[3][idx], conv_weight_ptr,
                      2 * kKeyWidth + (key_head * 2 + 1) * kValueDim + idx);
    }
    if (tid < 2) {
      const int h = key_head * 2 + tid;
      s_head_const[tid][0] = -expf(to_f32(a_log_ptr[h]));
      s_head_const[tid][1] = to_f32(dt_bias_ptr[h]);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    // Zero tail padding tokens past `offsets_ptr[rows]` for both value heads.
    {
      const int32_t active = offsets_ptr[gridDim.z];
      if (active < tokens) {
        const elem_t zero = from_f32(0.0f);
        const int head = key_head * 2 + half;
        for (int32_t tok = active + row; tok < tokens; tok += static_cast<int32_t>(gridDim.z)) {
          out_ptr[(static_cast<int64_t>(tok) * kValueHeads + head) * kValueDim + idx] = zero;
        }
      }
    }

    const int32_t first = offsets_ptr[row];
    const int32_t count = queries_ptr[row];
    if (count > recurrent_tokens) return;

    {
      const elem_t zero = from_f32(0.0f);
      const int head = key_head * 2 + half;
      for (int32_t i = count; i < offsets_ptr[row + 1] - first; ++i) {
        out_ptr[(static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim + idx] = zero;
      }
    }
    if (count <= 0) return;

    const int64_t page = pages_ptr[row];
    const int64_t conv_page = conv_pages_ptr[row];
    if (page < 0) {
      const elem_t zero = from_f32(0.0f);
      const int head = key_head * 2 + half;
      for (int32_t i = 0; i < count; ++i) {
        out_ptr[(static_cast<int64_t>(first + i) * kValueHeads + head) * kValueDim + idx] = zero;
      }
      return;
    }

    const int32_t end = seq_lens_ptr[row];
    const int32_t start_init = end - count;
    const int32_t checkpoint = checkpoints_ptr[row];

    // Fire TMA bulk L2 prefetch for head 0's 64 KiB state while `conv1d` runs.
    if (start_init > 0 && tid == 0) {
      const state_t* psrc =
          state_ptr + static_cast<int64_t>(key_head * 2) * (kKeyDim * kValueDim) +
          page_elements(page);
      prefetch_l2_bulk(psrc, static_cast<uint32_t>(kKeyDim * kValueDim * sizeof(state_t)));
    }

    if (tid == 0) {
      s_pages[0] = page;
      s_pages[1] = conv_page;
      s_meta[1] = start_init;
      s_meta[2] = checkpoint;
      s_meta[3] = end;
    }

    const elem_t zero_e = from_f32(0.0f);
    const bool live_cs = (gridDim.z >= 16u);

    // Compile-time single-chunk specialization (`count <= 4`): single `conv1d` + pre-normalized
    // Q/K shared across both value heads, zero register spills, overlapped L2 prefetch of head 1.
    if constexpr (EVOSERVE_SINGLE_CHUNK != 0) {
      if (count > kHoistMax) return;
      if (tid < count * 2) {
        const int lh = tid / count;
        const int i = tid - lh * count;
        const int h = key_head * 2 + lh;
        const int64_t tok = static_cast<int64_t>(first + i);
        float eg, bt;
        decay_and_step(
            to_f32(a_ptr[tok * static_cast<int64_t>(gate_stride_i32) + h]),
            to_f32(b_ptr[tok * static_cast<int64_t>(gate_stride_i32) + h]),
            s_head_const[lh][0], s_head_const[lh][1], eg, bt);
        s_eg[lh][i] = eg;
        s_bt[lh][i] = bt;
        if (lh == 0) {
          s_pages[2 + i] = (per_token != 0) ? token_pages_ptr[tok] : -1;
        }
      }

      {
        const int32_t qk_ch = (half == 0 ? 0 : kKeyWidth) + key_head * kKeyDim + idx;
        const int32_t v_ch = 2 * kKeyWidth + (key_head * 2 + half) * kValueDim + idx;
        elem_t h0 = zero_e, h1 = zero_e, h2 = zero_e;
        elem_t hv0 = zero_e, hv1 = zero_e, hv2 = zero_e;
        if (start_init > 0 && conv_page >= 0) {
          const elem_t* cst = conv_state_ptr + conv_page_elements(conv_page);
          h0 = cst[0 * kChannels + qk_ch]; h1 = cst[1 * kChannels + qk_ch]; h2 = cst[2 * kChannels + qk_ch];
          hv0 = cst[0 * kChannels + v_ch]; hv1 = cst[1 * kChannels + v_ch]; hv2 = cst[2 * kChannels + v_ch];
        }
        // Every token's convolution inputs and token page, loaded together before the per-token
        // loop: the loop's named barriers would otherwise order each token's global loads behind
        // the previous token's reduction, one load latency per token.
        elem_t x_qk[kHoistMax], x_v[kHoistMax];
        int64_t c_tbs[kHoistMax];
#pragma unroll
        for (int i = 0; i < kHoistMax; ++i) {
          x_qk[i] = zero_e;
          x_v[i] = zero_e;
          c_tbs[i] = -1;
          if (i < count) {
            const elem_t* qkv_row = qkv_ptr + static_cast<int64_t>(first + i) *
                                                  static_cast<int64_t>(qkv_stride_i32);
            x_qk[i] = qkv_row[qk_ch];
            x_v[i] = qkv_row[v_ch];
            c_tbs[i] = (conv_per_token != 0) ? conv_token_pages_ptr[first + i] : -1;
          }
        }
        float w_qk[4], w_v[4];
        unpack_conv_taps4(u_qr.conv_w[half][idx], w_qk);
        unpack_conv_taps4(u_qr.conv_w[2 + half][idx], w_v);
#pragma unroll
        for (int32_t i = 0; i < kHoistMax; ++i) {
          if (i >= count) break;
          const elem_t xqk = x_qk[i];
          const float aqk = fmaf(
              w_qk[3], to_f32(xqk),
              fmaf(w_qk[2], to_f32(h2), fmaf(w_qk[1], to_f32(h1), w_qk[0] * to_f32(h0))));
          const float qke = to_f32(from_f32(aqk / (1.0f + __expf(-aqk))));
          h0 = h1; h1 = h2; h2 = xqk;

          const float ss = warp_sum(qke * qke);
          if (lane == 0) s_norm_qk[half][i][local_warp] = ss;
          if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
          else asm volatile("bar.sync 2, 128;" ::: "memory");
          const float inv = rsqrtf(
              (s_norm_qk[half][i][0] + s_norm_qk[half][i][1]) +
              (s_norm_qk[half][i][2] + s_norm_qk[half][i][3]) + kL2Eps);
          if (half == 0) sq[i][idx] = qke * (inv * scale);
          else sk[i][idx] = qke * inv;

          const elem_t xv = x_v[i];
          const float av = fmaf(
              w_v[3], to_f32(xv),
              fmaf(w_v[2], to_f32(hv2), fmaf(w_v[1], to_f32(hv1), w_v[0] * to_f32(hv0))));
          const float ve = to_f32(from_f32(av / (1.0f + __expf(-av))));
          hv0 = hv1; hv1 = hv2; hv2 = xv;
          sv[half][i][idx] = ve;

          if (conv_page >= 0) {
            const bool is_ckpt = (checkpoint == start_init + i + 1);
            const int64_t c_tb = c_tbs[i];
            const int64_t c_ck = is_ckpt ? conv_checkpoint_pages_ptr[row] : -1;
            const int64_t c_live =
                (i + 1 == count && c_tb != conv_page && c_ck != conv_page) ? conv_page : -1;
            const int64_t cp[3] = {c_tb, (c_ck != c_tb) ? c_ck : -1, c_live};
#pragma unroll
            for (int cb = 0; cb < 3; ++cb) {
              if (cp[cb] >= 0) {
                elem_t* cdst = conv_state_ptr + conv_page_elements(cp[cb]);
                cdst[0 * kChannels + qk_ch] = h0;
                cdst[1 * kChannels + qk_ch] = h1;
                cdst[2 * kChannels + qk_ch] = h2;
                cdst[0 * kChannels + v_ch] = hv0;
                cdst[1 * kChannels + v_ch] = hv1;
                cdst[2 * kChannels + v_ch] = hv2;
              }
            }
          }
        }
      }
      __syncthreads();

      const int64_t live_p = s_pages[0];
      const int64_t last_tb = s_pages[2 + count - 1];
      const int64_t ckpt_page = (s_meta[2] == s_meta[3]) ? checkpoint_pages_ptr[row] : -1;

      for (int lh = 0; lh < 2; ++lh) {
        const int head = key_head * 2 + lh;
        state_t* const head_base = state_ptr + static_cast<int64_t>(head) * (kKeyDim * kValueDim);
        float s_reg[kKPerWarp][4];
        if (start_init > 0) {
          const state_t* src = head_base + page_elements(live_p) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            const float4 v4 = load_state4(src + static_cast<int64_t>(k_start + ki) * kValueDim);
            s_reg[ki][0] = v4.x; s_reg[ki][1] = v4.y; s_reg[ki][2] = v4.z; s_reg[ki][3] = v4.w;
          }
        } else {
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            s_reg[ki][0] = 0.0f; s_reg[ki][1] = 0.0f; s_reg[ki][2] = 0.0f; s_reg[ki][3] = 0.0f;
          }
        }

      for (int32_t i = 0; i < count; ++i) {
          const float exp_g = s_eg[lh][i];
          float pk0 = 0.0f, pk1 = 0.0f, pk2 = 0.0f, pk3 = 0.0f;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            const float sk_val = sk[i][k_start + ki];
            s_reg[ki][0] *= exp_g; pk0 = fmaf(sk_val, s_reg[ki][0], pk0);
            s_reg[ki][1] *= exp_g; pk1 = fmaf(sk_val, s_reg[ki][1], pk1);
            s_reg[ki][2] *= exp_g; pk2 = fmaf(sk_val, s_reg[ki][2], pk2);
            s_reg[ki][3] *= exp_g; pk3 = fmaf(sk_val, s_reg[ki][3], pk3);
          }
          *reinterpret_cast<float4*>(&s_red_k[warp][v_col]) = make_float4(pk0, pk1, pk2, pk3);
          __syncthreads();

          float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) {
            const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_col]);
            r0 += pk.x; r1 += pk.y; r2 += pk.z; r3 += pk.w;
          }
          const float4 v4 = *reinterpret_cast<const float4*>(&sv[lh][i][v_col]);
          const float beta = s_bt[lh][i];
          const float d0 = (v4.x - r0) * beta;
          const float d1 = (v4.y - r1) * beta;
          const float d2 = (v4.z - r2) * beta;
          const float d3 = (v4.w - r3) * beta;

          float pq0 = 0.0f, pq1 = 0.0f, pq2 = 0.0f, pq3 = 0.0f;
          state_t* mid_tb_dst = nullptr;
          state_t* mid_ck_dst = nullptr;
          if (i + 1 < count) {
            const int64_t mid_tb = s_pages[2 + i];
            const int64_t mid_ck = (s_meta[2] == s_meta[1] + i + 1) ? checkpoint_pages_ptr[row] : -1;
            if (mid_tb >= 0) mid_tb_dst = state_ptr + static_cast<int64_t>(head) * (kKeyDim * kValueDim) + page_elements(mid_tb) + v_col;
            if (mid_ck >= 0 && mid_ck != mid_tb) mid_ck_dst = head_base + page_elements(mid_ck) + v_col;
          }
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            const float sk_val = sk[i][k_start + ki];
            const float sq_val = sq[i][k_start + ki];
            const float u0 = fmaf(sk_val, d0, s_reg[ki][0]); s_reg[ki][0] = u0; pq0 = fmaf(sq_val, u0, pq0);
            const float u1 = fmaf(sk_val, d1, s_reg[ki][1]); s_reg[ki][1] = u1; pq1 = fmaf(sq_val, u1, pq1);
            const float u2 = fmaf(sk_val, d2, s_reg[ki][2]); s_reg[ki][2] = u2; pq2 = fmaf(sq_val, u2, pq2);
            const float u3 = fmaf(sk_val, d3, s_reg[ki][3]); s_reg[ki][3] = u3; pq3 = fmaf(sq_val, u3, pq3);
            if (mid_tb_dst != nullptr) {
              store_state4_cs(mid_tb_dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                              make_float4(u0, u1, u2, u3));
            }
            if (mid_ck_dst != nullptr) {
              store_state4_cs(mid_ck_dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                              make_float4(u0, u1, u2, u3));
            }
          }
          *reinterpret_cast<float4*>(&u_qr.red_q[warp][v_col]) = make_float4(pq0, pq1, pq2, pq3);
          __syncthreads();
          if (tid < kValueDim) {
            float rv = 0.0f;
#pragma unroll
            for (int w = 0; w < kNormWarps; ++w) rv += u_qr.red_q[w][tid];
            s_out_raw[i][tid] = from_f32(rv);
          }
        }
        __syncthreads();

        // Fire TMA bulk L2 prefetch for head 1's 64 KiB state during head 0's norm & writeback.
        if (lh == 0 && s_meta[1] > 0 && tid == 0) {
          const state_t* psrc1 =
              state_ptr + static_cast<int64_t>(key_head * 2 + 1) * (kKeyDim * kValueDim) +
              page_elements(live_p);
          prefetch_l2_bulk(psrc1, static_cast<uint32_t>(kKeyDim * kValueDim * sizeof(state_t)));
        }

        {
          const float nw_val = s_norm_w[idx];
          for (int32_t i = half; i < count; i += 2) {
            const int64_t tok = static_cast<int64_t>(first + i);
            const float x_v = to_f32(s_out_raw[i][idx]);
            const float g_val =
                to_f32(z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + idx]);
            const float w_ss = warp_sum(x_v * x_v);
            if (lane == 0) s_norm_out[half][local_warp] = w_ss;
            if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
            else asm volatile("bar.sync 2, 128;" ::: "memory");
            const float total_ss = (s_norm_out[half][0] + s_norm_out[half][1]) +
                                   (s_norm_out[half][2] + s_norm_out[half][3]);
            const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + norm_eps);
            const float opened = 1.0f / (1.0f + __expf(-g_val));
            const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
            out_ptr[(tok * kValueHeads + head) * kValueDim + idx] =
                from_f32((x_v * inv_rms * nw_val) * gated);
          }
        }
        if (lh == 1) {
          __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        }
        const int64_t cs_pages[2] = {
            (ckpt_page >= 0 && ckpt_page != live_p && ckpt_page != last_tb) ? ckpt_page : -1,
            (last_tb >= 0 && last_tb != live_p) ? last_tb : -1,
        };
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          if (cs_pages[b] >= 0) {
            state_t* dst = head_base + page_elements(cs_pages[b]) + v_col;
#pragma unroll
            for (int ki = 0; ki < kKPerWarp; ++ki) {
              store_state4_cs(dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                              make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            }
          }
        }
        {
          state_t* dst = head_base + page_elements(live_p) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            state_t* d = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
            if (live_cs) {
              store_state4_cs(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            } else {
              store_state4(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
            }
          }
        }
        if (lh == 0) __syncthreads();
      }
      return;
    } else {
    // General multi-chunk path (arbitrary `count >= 1`): snapshot Q/K conv history in SMEM before
    // head 0 writes `conv_state`, then process both value heads cleanly across chunks of 4 tokens.
    __shared__ elem_t s_ha_init[256][3];
    {
      const int32_t qk_ch = (half == 0 ? 0 : kKeyWidth) + key_head * kKeyDim + idx;
      if (start_init > 0 && conv_page >= 0) {
        const elem_t* cst = conv_state_ptr + conv_page_elements(conv_page);
        s_ha_init[tid][0] = cst[0 * kChannels + qk_ch];
        s_ha_init[tid][1] = cst[1 * kChannels + qk_ch];
        s_ha_init[tid][2] = cst[2 * kChannels + qk_ch];
      } else {
        s_ha_init[tid][0] = zero_e;
        s_ha_init[tid][1] = zero_e;
        s_ha_init[tid][2] = zero_e;
      }
    }
    __syncthreads();

    const int64_t live_p = s_pages[0];
    const int64_t c_page = s_pages[1];
    const int32_t last_tok_i32 = first + count - 1;
    const bool at_ckpt = (s_meta[2] == s_meta[3]);
    const int64_t last_tb = (per_token != 0) ? token_pages_ptr[last_tok_i32] : -1;
    const int64_t ckpt_page = at_ckpt ? checkpoint_pages_ptr[row] : -1;

    for (int lh = 0; lh < 2; ++lh) {
      const int head = key_head * 2 + lh;
      state_t* const head_base = state_ptr + static_cast<int64_t>(head) * (kKeyDim * kValueDim);
      float s_reg[kKPerWarp][4];
      if (start_init > 0) {
        const state_t* src = head_base + page_elements(live_p) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          const float4 v4 = load_state4(src + static_cast<int64_t>(k_start + ki) * kValueDim);
          s_reg[ki][0] = v4.x; s_reg[ki][1] = v4.y; s_reg[ki][2] = v4.z; s_reg[ki][3] = v4.w;
        }
      } else {
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          s_reg[ki][0] = 0.0f; s_reg[ki][1] = 0.0f; s_reg[ki][2] = 0.0f; s_reg[ki][3] = 0.0f;
        }
      }

      elem_t ha0 = s_ha_init[tid][0], ha1 = s_ha_init[tid][1], ha2 = s_ha_init[tid][2];
      elem_t hv0 = zero_e, hv1 = zero_e, hv2 = zero_e;
      const int32_t v_ch_h = 2 * kKeyWidth + head * kValueDim + idx;
      if (half == 0 && start_init > 0 && c_page >= 0) {
        const elem_t* cst = conv_state_ptr + conv_page_elements(c_page);
        hv0 = cst[0 * kChannels + v_ch_h];
        hv1 = cst[1 * kChannels + v_ch_h];
        hv2 = cst[2 * kChannels + v_ch_h];
      }

      for (int32_t base = 0; base < count; base += kHoistMax) {
        const int32_t chunk = (count - base < kHoistMax) ? (count - base) : kHoistMax;
        if (base > 0) __syncthreads();
        if (tid < chunk) {
          const int64_t tok = static_cast<int64_t>(first + base + tid);
          float eg, bt;
          decay_and_step(
              to_f32(a_ptr[tok * static_cast<int64_t>(gate_stride_i32) + head]),
              to_f32(b_ptr[tok * static_cast<int64_t>(gate_stride_i32) + head]),
              s_head_const[lh][0], s_head_const[lh][1], eg, bt);
          s_eg[lh][tid] = eg;
          s_bt[lh][tid] = bt;
        }
        {
          const int32_t qk_ch = (half == 0 ? 0 : kKeyWidth) + key_head * kKeyDim + idx;
          float w_qk[4], w_v[4];
          unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(qk_ch) * 4, w_qk);
          if (half == 0) unpack_conv_taps4(conv_weight_ptr + static_cast<int64_t>(v_ch_h) * 4, w_v);
          for (int32_t i = 0; i < chunk; ++i) {
            const int32_t abs_i = base + i;
            const int32_t tok_i32 = first + abs_i;
            const elem_t* qkv_row =
                qkv_ptr + static_cast<int64_t>(tok_i32) * static_cast<int64_t>(qkv_stride_i32);
            const elem_t xqk = qkv_row[qk_ch];
            const float aqk = fmaf(
                w_qk[3], to_f32(xqk),
                fmaf(w_qk[2], to_f32(ha2), fmaf(w_qk[1], to_f32(ha1), w_qk[0] * to_f32(ha0))));
            const float qke = to_f32(from_f32(aqk / (1.0f + __expf(-aqk))));
            ha0 = ha1; ha1 = ha2; ha2 = xqk;
            const float ss = warp_sum(qke * qke);
            if (lane == 0) s_norm_qk[half][i][local_warp] = ss;
            if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
            else asm volatile("bar.sync 2, 128;" ::: "memory");
            const float inv = rsqrtf(
                (s_norm_qk[half][i][0] + s_norm_qk[half][i][1]) +
                (s_norm_qk[half][i][2] + s_norm_qk[half][i][3]) + kL2Eps);
            if (half == 0) {
              sq[i][idx] = qke * (inv * scale);
              const elem_t xv = qkv_row[v_ch_h];
              const float av = fmaf(
                  w_v[3], to_f32(xv),
                  fmaf(w_v[2], to_f32(hv2), fmaf(w_v[1], to_f32(hv1), w_v[0] * to_f32(hv0))));
              hv0 = hv1; hv1 = hv2; hv2 = xv;
              sv[lh][i][idx] = to_f32(from_f32(av / (1.0f + __expf(-av))));
            } else {
              sk[i][idx] = qke * inv;
            }
            if (c_page >= 0 && (half == 0 || lh == 0)) {
              const bool is_ckpt = (s_meta[2] == s_meta[1] + abs_i + 1);
              const int64_t c_tb = (conv_per_token != 0) ? conv_token_pages_ptr[tok_i32] : -1;
              const int64_t c_ck = is_ckpt ? conv_checkpoint_pages_ptr[row] : -1;
              const int64_t c_live =
                  (abs_i + 1 == count && c_tb != c_page && c_ck != c_page) ? c_page : -1;
              const int64_t cp[3] = {c_tb, (c_ck != c_tb) ? c_ck : -1, c_live};
#pragma unroll
              for (int cb = 0; cb < 3; ++cb) {
                if (cp[cb] >= 0) {
                  elem_t* cdst = conv_state_ptr + conv_page_elements(cp[cb]);
                  if (half == 0) {
                    cdst[0 * kChannels + v_ch_h] = hv0;
                    cdst[1 * kChannels + v_ch_h] = hv1;
                    cdst[2 * kChannels + v_ch_h] = hv2;
                  }
                  if (lh == 0) {
                    cdst[0 * kChannels + qk_ch] = ha0;
                    cdst[1 * kChannels + qk_ch] = ha1;
                    cdst[2 * kChannels + qk_ch] = ha2;
                  }
                }
              }
            }
          }
        }
        __syncthreads();

        for (int32_t i = 0; i < chunk; ++i) {
          const int32_t abs_i = base + i;
          const int32_t tok_i32 = first + abs_i;
          const float exp_g = s_eg[lh][i];
          float pk0 = 0.0f, pk1 = 0.0f, pk2 = 0.0f, pk3 = 0.0f;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            const float sk_val = sk[i][k_start + ki];
            s_reg[ki][0] *= exp_g; pk0 = fmaf(sk_val, s_reg[ki][0], pk0);
            s_reg[ki][1] *= exp_g; pk1 = fmaf(sk_val, s_reg[ki][1], pk1);
            s_reg[ki][2] *= exp_g; pk2 = fmaf(sk_val, s_reg[ki][2], pk2);
            s_reg[ki][3] *= exp_g; pk3 = fmaf(sk_val, s_reg[ki][3], pk3);
          }
          *reinterpret_cast<float4*>(&s_red_k[warp][v_col]) = make_float4(pk0, pk1, pk2, pk3);
          __syncthreads();
          float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
          for (int w = 0; w < kNormWarps; ++w) {
            const float4 pk = *reinterpret_cast<const float4*>(&s_red_k[w][v_col]);
            r0 += pk.x; r1 += pk.y; r2 += pk.z; r3 += pk.w;
          }
          const float4 v4 = *reinterpret_cast<const float4*>(&sv[lh][i][v_col]);
          const float beta = s_bt[lh][i];
          const float d0 = (v4.x - r0) * beta, d1 = (v4.y - r1) * beta, d2 = (v4.z - r2) * beta, d3 = (v4.w - r3) * beta;
          float pq0 = 0.0f, pq1 = 0.0f, pq2 = 0.0f, pq3 = 0.0f;
          state_t* mid_tb_dst = nullptr;
          state_t* mid_ck_dst = nullptr;
          if (abs_i + 1 < count) {
            const int64_t mid_tb = (per_token != 0) ? token_pages_ptr[tok_i32] : -1;
            const int64_t mid_ck = (s_meta[2] == s_meta[1] + abs_i + 1) ? checkpoint_pages_ptr[row] : -1;
            if (mid_tb >= 0) mid_tb_dst = state_ptr + static_cast<int64_t>(head) * (kKeyDim * kValueDim) + page_elements(mid_tb) + v_col;
            if (mid_ck >= 0 && mid_ck != mid_tb) mid_ck_dst = head_base + page_elements(mid_ck) + v_col;
          }
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            const float sk_val = sk[i][k_start + ki];
            const float sq_val = sq[i][k_start + ki];
            const float u0 = fmaf(sk_val, d0, s_reg[ki][0]); s_reg[ki][0] = u0; pq0 = fmaf(sq_val, u0, pq0);
            const float u1 = fmaf(sk_val, d1, s_reg[ki][1]); s_reg[ki][1] = u1; pq1 = fmaf(sq_val, u1, pq1);
            const float u2 = fmaf(sk_val, d2, s_reg[ki][2]); s_reg[ki][2] = u2; pq2 = fmaf(sq_val, u2, pq2);
            const float u3 = fmaf(sk_val, d3, s_reg[ki][3]); s_reg[ki][3] = u3; pq3 = fmaf(sq_val, u3, pq3);
            if (mid_tb_dst != nullptr) store_state4_cs(mid_tb_dst + static_cast<int64_t>(k_start + ki) * kValueDim, make_float4(u0, u1, u2, u3));
            if (mid_ck_dst != nullptr) store_state4_cs(mid_ck_dst + static_cast<int64_t>(k_start + ki) * kValueDim, make_float4(u0, u1, u2, u3));
          }
          *reinterpret_cast<float4*>(&u_qr.red_q[warp][v_col]) = make_float4(pq0, pq1, pq2, pq3);
          __syncthreads();
          if (tid < kValueDim) {
            float rv = 0.0f;
#pragma unroll
            for (int w = 0; w < kNormWarps; ++w) rv += u_qr.red_q[w][tid];
            s_out_raw[i][tid] = from_f32(rv);
          }
        }
        __syncthreads();
        {
          const float nw_val = s_norm_w[idx];
          for (int32_t i = half; i < chunk; i += 2) {
            const int64_t tok = static_cast<int64_t>(first + base + i);
            const float x_v = to_f32(s_out_raw[i][idx]);
            const float g_val = to_f32(z_ptr[tok * static_cast<int64_t>(z_stride_i32) + head * kValueDim + idx]);
            const float w_ss = warp_sum(x_v * x_v);
            if (lane == 0) s_norm_out[half][local_warp] = w_ss;
            if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
            else asm volatile("bar.sync 2, 128;" ::: "memory");
            const float total_ss = (s_norm_out[half][0] + s_norm_out[half][1]) + (s_norm_out[half][2] + s_norm_out[half][3]);
            const float inv_rms = rsqrtf(total_ss * (1.0f / 128.0f) + norm_eps);
            const float opened = 1.0f / (1.0f + __expf(-g_val));
            const float gated = (sigmoid_gate != 0) ? opened : (g_val * opened);
            out_ptr[(tok * kValueHeads + head) * kValueDim + idx] = from_f32((x_v * inv_rms * nw_val) * gated);
          }
        }
      }
      if (lh == 1) {
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
      }
      const int64_t cs_pages[2] = {
          (ckpt_page >= 0 && ckpt_page != live_p && ckpt_page != last_tb) ? ckpt_page : -1,
          (last_tb >= 0 && last_tb != live_p) ? last_tb : -1,
      };
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        if (cs_pages[b] >= 0) {
          state_t* dst = head_base + page_elements(cs_pages[b]) + v_col;
#pragma unroll
          for (int ki = 0; ki < kKPerWarp; ++ki) {
            store_state4_cs(dst + static_cast<int64_t>(k_start + ki) * kValueDim,
                            make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          }
        }
      }
      {
        state_t* dst = head_base + page_elements(live_p) + v_col;
#pragma unroll
        for (int ki = 0; ki < kKPerWarp; ++ki) {
          state_t* d = dst + static_cast<int64_t>(k_start + ki) * kValueDim;
          if (live_cs) store_state4_cs(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
          else store_state4(d, make_float4(s_reg[ki][0], s_reg[ki][1], s_reg[ki][2], s_reg[ki][3]));
        }
      }
      if (lh == 0) __syncthreads();
    }
    }
  }
}

// High-occupancy TMA SMEM-state fused conv1d + GDN + Gated RMSNorm (`4 blk/SM` for BF16 `32 KiB`,
// `3 blk/SM` for FP32 `64 KiB` dynamic SMEM).
extern "C" __global__ void __launch_bounds__(256, (EVOSERVE_STATE_DTYPE == 0) ? 3 : 4)
gdn_conv_recurrent_norm_smem_kernel(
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
