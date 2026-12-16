// SPDX-License-Identifier: Apache-2.0
//
// Blackwell `sm_100a` cuBLASLt-backed BF16 DSpark Markov chain helper kernels
// (`dspark_markov_bf16_sm100.cu`):
//   - Phase 0 (`dspark_markov_gather_embed_kernel`): gathers `[rows, 256]` BF16 anchor embeddings
//     before depth 0 (1 warp = 32 x 16 B coalesced loads per row).
//   - Phase 1 (after `layers::ops::Gemm` computes `bias = prev_embeds @ markov_weight^T` via
//     Blackwell 2SM cuBLASLt `nvjet`):
//       1. `dspark_markov_add_argmax_partial_kernel`: 2x-unrolled coalesced 128-bit streaming
//          `L1::no_allocate.L2::evict_first` BF16 `base + bias` partial argmax (`parts <= 128`
//          slices per row, keeping `markov_weight` L2-resident across all `drafts` depths).
//       2. `dspark_markov_reduce_write_gather_kernel`: single-pass 128-thread reduction writing
//          `Proposal::{tokens, parents}` directly and fusing next-depth `prev_embeds` gather for
//          `step + 1 < drafts` into warp 0.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_dspark_markov_bf16_call {
  const void* markov_embed_ptr;
  const void* anchors_ptr;
  const void* local_base_ptr;
  const void* bias_ptr;
  void* prev_embeds_ptr;
  void* partial_ptr;
  void* prop_tokens_ptr;
  void* prop_parents_ptr;
  int64_t rows;
  int64_t shard_stride;
  int64_t bias_stride;
  int64_t valid_cols;
  int64_t rank_base;
  int64_t step;
  int64_t drafts;
  int64_t vocab;
  int64_t parts;
  int64_t phase;
  char error[512];
} hlse_dspark_markov_bf16_call;

static_assert(offsetof(hlse_dspark_markov_bf16_call, error) == 144,
              "hlse_dspark_markov_bf16_call::error offset must match metadata.json");
static_assert(sizeof(hlse_dspark_markov_bf16_call) == 656,
              "hlse_dspark_markov_bf16_call size must match dspark_markov_bf16_build.py");

namespace {

static constexpr int kMarkovRank = 256;
static constexpr uint64_t kL2EvictFirst = 0x12F0000000000000ULL;

template <typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Args...),
    dim3 grid,
    int threads,
    cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

__device__ __forceinline__ bool better_pair(float av, uint32_t ai, float bv, uint32_t bi) {
  return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ uint32_t ld_global_u32(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 ld_global_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_global_nc_u4(const void* ptr) {
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint4 ld_global_stream_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr), "l"(kL2EvictFirst));
  return v;
}

__device__ __forceinline__ float ld_global_stream_bf16_as_f32(const __nv_bfloat16* ptr) {
  uint16_t raw;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
               : "=h"(raw)
               : "l"(ptr), "l"(kL2EvictFirst));
  return __bfloat162float(__ushort_as_bfloat16(raw));
}
#else
__device__ __forceinline__ uint4 ld_global_stream_u4(const void* ptr) {
  return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ float ld_global_stream_bf16_as_f32(const __nv_bfloat16* ptr) {
  return __bfloat162float(*ptr);
}
#endif

__device__ __forceinline__ void update_best_u4(
    uint4 b_raw,
    uint4 m_raw,
    uint32_t gcol_base,
    float& best_v,
    uint32_t& best_i) {
  const __nv_bfloat162* base2 = reinterpret_cast<const __nv_bfloat162*>(&b_raw);
  const __nv_bfloat162* bias2 = reinterpret_cast<const __nv_bfloat162*>(&m_raw);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 bf = __bfloat1622float2(base2[j]);
    const float2 mf = __bfloat1622float2(bias2[j]);
    const float s0 = bf.x + mf.x;
    const float s1 = bf.y + mf.y;
    const uint32_t i0 = gcol_base + static_cast<uint32_t>(j * 2);
    const uint32_t i1 = i0 + 1u;
    if (better_pair(s0, i0, best_v, best_i)) {
      best_v = s0;
      best_i = i0;
    }
    if (better_pair(s1, i1, best_v, best_i)) {
      best_v = s1;
      best_i = i1;
    }
  }
}

// Phase 0: Gather `[rows, 256]` BF16 anchor embeddings (4 warps/CTA, 1 warp = 512 B/row).
__global__ void __launch_bounds__(128, 4) dspark_markov_gather_embed_kernel(
    const __nv_bfloat16* __restrict__ markov_embed_ptr,
    const uint32_t* __restrict__ anchors_ptr,
    __nv_bfloat16* __restrict__ prev_embeds_ptr,
    int64_t rows,
    int64_t vocab) {
  HLSE_PDL_CONSTANT(markov_embed_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" : : : "memory");
#endif
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  if (row < rows) {
    uint32_t tok = 0u;
    if (lane == 0) {
      tok = ld_global_u32(anchors_ptr + row);
      const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
      if (tok >= vocab_u32) {
        tok = vocab_u32 - 1u;
      }
    }
    tok = __shfl_sync(0xFFFFFFFFu, tok, 0);
    const uint4 ev = ld_global_nc_u4(
        markov_embed_ptr + static_cast<int64_t>(tok) * kMarkovRank + lane * 8);
    *reinterpret_cast<uint4*>(prev_embeds_ptr + row * kMarkovRank + lane * 8) = ev;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#endif
}

// Phase 1a: Coalesced 2x-unrolled BF16 `base + bias` partial argmax.
// Grid: `(parts, rows, 1)`, Block: `(256, 1, 1)`.
__global__ void __launch_bounds__(256, 4) dspark_markov_add_argmax_partial_kernel(
    const __nv_bfloat16* __restrict__ local_base_ptr,
    const __nv_bfloat16* __restrict__ bias_ptr,
    int32_t* __restrict__ partial_ptr,
    int64_t shard_stride,
    int64_t bias_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts,
    int64_t parts,
    int64_t slice_cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" : : : "memory");
#endif
  const int64_t part = static_cast<int64_t>(blockIdx.x);
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t col_start = part * slice_cols;
  const int64_t col_end =
      (col_start + slice_cols < valid_cols) ? (col_start + slice_cols) : valid_cols;

  const float neg_inf = -__int_as_float(0x7F800000);
  float best_v = neg_inf;
  uint32_t best_i = 0xFFFFFFFFu;

  if (col_start < col_end) {
    const __nv_bfloat16* base_row = local_base_ptr + (row * drafts + step) * shard_stride;
    const __nv_bfloat16* bias_row = bias_ptr + row * bias_stride;
    const bool vec_ok =
        ((reinterpret_cast<uintptr_t>(base_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(bias_row) & 15u) == 0u);
    if (vec_ok) {
      const int64_t vec_end = col_start + ((col_end - col_start) & ~7LL);
      int64_t c = col_start + static_cast<int64_t>(tid) * 8;
      for (; c + 2048 < vec_end; c += 4096) {
        const uint4 b0 = ld_global_stream_u4(base_row + c);
        const uint4 m0 = ld_global_stream_u4(bias_row + c);
        const uint4 b1 = ld_global_stream_u4(base_row + c + 2048);
        const uint4 m1 = ld_global_stream_u4(bias_row + c + 2048);
        update_best_u4(b0, m0, static_cast<uint32_t>(rank_base + c), best_v, best_i);
        update_best_u4(b1, m1, static_cast<uint32_t>(rank_base + c + 2048), best_v, best_i);
      }
      for (; c < vec_end; c += 2048) {
        const uint4 b0 = ld_global_stream_u4(base_row + c);
        const uint4 m0 = ld_global_stream_u4(bias_row + c);
        update_best_u4(b0, m0, static_cast<uint32_t>(rank_base + c), best_v, best_i);
      }
      const int64_t tail_c = vec_end + tid;
      if (tail_c < col_end) {
        const float sum = ld_global_stream_bf16_as_f32(base_row + tail_c) +
                          ld_global_stream_bf16_as_f32(bias_row + tail_c);
        const uint32_t gcol = static_cast<uint32_t>(rank_base + tail_c);
        if (better_pair(sum, gcol, best_v, best_i)) {
          best_v = sum;
          best_i = gcol;
        }
      }
    } else {
      for (int64_t c = col_start + tid; c < col_end; c += 256) {
        const float sum = ld_global_stream_bf16_as_f32(base_row + c) +
                          ld_global_stream_bf16_as_f32(bias_row + c);
        const uint32_t gcol = static_cast<uint32_t>(rank_base + c);
        if (better_pair(sum, gcol, best_v, best_i)) {
          best_v = sum;
          best_i = gcol;
        }
      }
    }
  }

#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  if (lane == 0) {
    s_v[warp] = best_v;
    s_i[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float rv = (lane < 8) ? s_v[lane] : neg_inf;
    uint32_t ri = (lane < 8) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, d);
      const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, d);
      if (better_pair(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0) {
      const int64_t out_off = (row * parts + part) * 2;
      *reinterpret_cast<uint2*>(partial_ptr + out_off) = make_uint2(__float_as_uint(rv), ri);
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#endif
}

// Phase 1b: Single-pass reduction writing `Proposal::{tokens, parents}` and fusing next-step
// `prev_embeds` gather for `step + 1 < drafts`. Grid: `(rows, 1, 1)`, Block: `(128, 1, 1)`.
__global__ void __launch_bounds__(128, 4) dspark_markov_reduce_write_gather_kernel(
    const int32_t* __restrict__ partial_ptr,
    const __nv_bfloat16* __restrict__ markov_embed_ptr,
    __nv_bfloat16* __restrict__ prev_embeds_ptr,
    uint32_t* __restrict__ prop_tokens_ptr,
    int32_t* __restrict__ prop_parents_ptr,
    int64_t step,
    int64_t drafts,
    int64_t vocab,
    int64_t parts) {
  HLSE_PDL_CONSTANT(markov_embed_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" : : : "memory");
#endif
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float neg_inf = -__int_as_float(0x7F800000);
  float best_v = neg_inf;
  uint32_t best_i = 0xFFFFFFFFu;

  const uint2* __restrict__ row_part =
      reinterpret_cast<const uint2*>(partial_ptr + row * parts * 2);
  for (int64_t p = tid; p < parts; p += 128) {
    const uint2 pair = ld_global_u2(row_part + p);
    const float v = __uint_as_float(pair.x);
    const uint32_t idx = pair.y;
    if (better_pair(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float s_v[4];
  __shared__ uint32_t s_i[4];
  if (lane == 0) {
    s_v[warp] = best_v;
    s_i[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float rv = (lane < 4) ? s_v[lane] : neg_inf;
    uint32_t ri = (lane < 4) ? s_i[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int d = 2; d >= 1; d >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, rv, d);
      const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, ri, d);
      if (better_pair(ov, oi, rv, ri)) {
        rv = ov;
        ri = oi;
      }
    }
    uint32_t tok = 0u;
    if (lane == 0) {
      const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
      tok = (ri < vocab_u32) ? ri : 0u;
      const int64_t dst = row * drafts + step;
      prop_tokens_ptr[dst] = tok;
      prop_parents_ptr[dst] = static_cast<int32_t>(step) - 1;
    }
    if (step + 1 < drafts) {
      tok = __shfl_sync(0xFFFFFFFFu, tok, 0);
      const uint4 ev = ld_global_nc_u4(
          markov_embed_ptr + static_cast<int64_t>(tok) * kMarkovRank + lane * 8);
      *reinterpret_cast<uint4*>(prev_embeds_ptr + row * kMarkovRank + lane * 8) = ev;
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
#endif
}

int32_t fail_markov(hlse_dspark_markov_bf16_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

enum class Use { kPlan, kLaunch };

template <Use U>
int32_t use_markov_step(hlse_dspark_markov_bf16_call* call, cudaStream_t stream) {
  call->error[0] = '\0';
  if (call->rows <= 0 || call->valid_cols <= 0 || call->drafts <= 0) {
    return 0;
  }
  if (call->markov_embed_ptr == nullptr || call->prev_embeds_ptr == nullptr ||
      call->vocab <= 0) {
    return fail_markov(call, "dspark_markov_bf16: invalid embedding operand");
  }
  if ((reinterpret_cast<uintptr_t>(call->markov_embed_ptr) & 15u) != 0u ||
      (reinterpret_cast<uintptr_t>(call->prev_embeds_ptr) & 15u) != 0u) {
    return fail_markov(call, "dspark_markov_bf16: embedding pointer alignment violation");
  }

  if (call->phase == 0) {
    if (call->anchors_ptr == nullptr) {
      return fail_markov(call, "dspark_markov_bf16: null anchors_ptr");
    }
    if constexpr (U == Use::kPlan) {
      return 0;
    }
    const unsigned blocks = static_cast<unsigned>((call->rows + 3) / 4);
    const cudaError_t err = launch_pdl(
        dspark_markov_gather_embed_kernel,
        dim3(blocks, 1u, 1u),
        128,
        stream,
        static_cast<const __nv_bfloat16*>(call->markov_embed_ptr),
        static_cast<const uint32_t*>(call->anchors_ptr),
        static_cast<__nv_bfloat16*>(call->prev_embeds_ptr),
        call->rows,
        call->vocab);
    return (err == cudaSuccess) ? 0 : fail_markov(call, cudaGetErrorString(err));
  }

  if (call->phase != 1) {
    return fail_markov(call, "dspark_markov_bf16: invalid phase");
  }
  if (call->local_base_ptr == nullptr || call->bias_ptr == nullptr ||
      call->partial_ptr == nullptr || call->prop_tokens_ptr == nullptr ||
      call->prop_parents_ptr == nullptr) {
    return fail_markov(call, "dspark_markov_bf16: null operand pointer");
  }
  if (call->parts <= 0 || call->shard_stride < call->valid_cols ||
      call->bias_stride < call->valid_cols || call->step < 0 || call->step >= call->drafts) {
    return fail_markov(call, "dspark_markov_bf16: invalid shape parameters");
  }
  if ((reinterpret_cast<uintptr_t>(call->partial_ptr) & 7u) != 0u) {
    return fail_markov(call, "dspark_markov_bf16: partial_ptr alignment violation");
  }
  if constexpr (U == Use::kPlan) {
    return 0;
  }

  const int64_t raw_slice = (call->valid_cols + call->parts - 1) / call->parts;
  const int64_t slice_cols = (raw_slice + 7) & ~7LL;

  cudaError_t err = launch_pdl(
      dspark_markov_add_argmax_partial_kernel,
      dim3(static_cast<unsigned>(call->parts), static_cast<unsigned>(call->rows), 1u),
      256,
      stream,
      static_cast<const __nv_bfloat16*>(call->local_base_ptr),
      static_cast<const __nv_bfloat16*>(call->bias_ptr),
      static_cast<int32_t*>(call->partial_ptr),
      call->shard_stride,
      call->bias_stride,
      call->valid_cols,
      call->rank_base,
      call->step,
      call->drafts,
      call->parts,
      slice_cols);
  if (err != cudaSuccess) {
    return fail_markov(call, cudaGetErrorString(err));
  }

  err = launch_pdl(
      dspark_markov_reduce_write_gather_kernel,
      dim3(static_cast<unsigned>(call->rows), 1u, 1u),
      128,
      stream,
      static_cast<const int32_t*>(call->partial_ptr),
      static_cast<const __nv_bfloat16*>(call->markov_embed_ptr),
      static_cast<__nv_bfloat16*>(call->prev_embeds_ptr),
      static_cast<uint32_t*>(call->prop_tokens_ptr),
      static_cast<int32_t*>(call->prop_parents_ptr),
      call->step,
      call->drafts,
      call->vocab,
      call->parts);
  return (err == cudaSuccess) ? 0 : fail_markov(call, cudaGetErrorString(err));
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_dspark_markov_bf16_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  return use_markov_step<Use::kLaunch>(call, static_cast<cudaStream_t>(raw_stream));
}

extern "C" int32_t hlse_plan(
    const hlse_dspark_markov_bf16_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  auto* reported = const_cast<hlse_dspark_markov_bf16_call*>(call);
  return use_markov_step<Use::kPlan>(reported, static_cast<cudaStream_t>(raw_stream));
}
