// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a zero-SMEM, full-PDL native CUDA helpers for DeepSeek-V4.1 `TEP` and `DEP`
// (`ExpertUnion`) MoE execution:
// - `op = 0` (`unpack_routes_sm100`): unpacks `routes [tokens, 2*top]` I32 (applying optional
//   `slots [experts]` U32 permutation) into `ids [tokens, top]` U32 and `weights [tokens, top]`
//   F32 for `collective::dispatch(Axis::Experts, ...)`.
// - `op = 1` (`pack_dispatched_routes_sm100`): packs `dispatched.{ids, weights}` respecting
//   `dispatched.live [1]` U32 into `routes [received, 2*top]` I32 (writing `-1` expert ids for
//   padding rows `>= live` so `Align` skips them).
// - `op = 2` (`combine_masked_sm100`): sums local-shard BF16 `products [tokens*top, hidden]` in
//   exact route order `k = 0..top-1` where `first <= routes[t, k] < first + held`, adds optional
//   FP32 `shared_out [tokens, hidden]`, zeroes padding rows past optional `live [1]`, and rounds
//   once to BF16 `out [tokens, hidden]`. Serves both `TEP` (with `shared_out`) and `DEP` (with
//   `shared_out = null`, `live = dispatched.live` -> `dispatched.sums`).
// - `op = 3` (`add_bf16_f32_sm100`): single-rounding `out = bf16(float(routed) + shared_f32)`
//   after `collective::combine` under `DEP`.
// - `op = 4` (`remap_routes_sm100`): remaps `routes[:, 0..top]` in place via `slots [experts]`
//   when `expert_order` permutes checkpoint expert ids.

// - `op = 8/9` (`align_dispatched_sm100`): fused DEP post-dispatch pack + align (`block_m = 16/32`):
//   zeroes `work_ctr[32]`, packs only live rows (`tok < live`) of `(ids, weights)` into `routes`,
//   and computes `d_aligned` (`out_ptr`) in a single global pass via an SMEM local-expert cache,
//   zeroing only `order_ptr[0..live_blocks*block_m)`.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "hlse_pdl.h"
#include "hlse_plan.h"

typedef struct hlse_moe_exchange_call {
  void* routes_ptr;        // *i32  [tokens, 2*top] (read or write depending on op)
  const void* slots_ptr;   // *u32  [experts] (optional)
  void* ids_ptr;           // *u32  [tokens, top] (write for op=0, read for op=1)
  void* weights_ptr;       // *fp32 [tokens, top] (write for op=0, read for op=1)
  const void* live_ptr;    // *u32  [1] (optional)
  const void* products_ptr;  // *bf16 [tokens*top, hidden] (op=2) or [tokens, hidden] (op=3, op=7)
  const void* shared_ptr;    // *fp32 [tokens, hidden] (optional for op=2, required for op=3)
  void* out_ptr;             // *bf16 [tokens, hidden] (op=2,3,6) or *fp8 (op=7)
  void* scales_ptr;          // *u8   [tokens, hidden/32] (op=7)
  void* work_ctr_ptr;        // *u32  [>= 64] optional dynamic work counter (op=7 zeroes [32])
  int64_t tokens;
  int64_t hidden;
  int64_t top;
  int64_t first;
  int64_t held;
  int64_t experts;
  int64_t op;
  char error[512];
} hlse_moe_exchange_call;

static_assert(sizeof(hlse_moe_exchange_call) == 648,
              "hlse_moe_exchange_call size must match moe_exchange_build.py");
static_assert(offsetof(hlse_moe_exchange_call, error) == 136,
              "hlse_moe_exchange_call::error offset must match metadata.json");

namespace {

template <typename T>
__device__ __forceinline__ T* launder_after_wait(T* ptr) {
  asm volatile("" : "+l"(ptr) : : "memory");
  return ptr;
}

__device__ __forceinline__ int32_t ld_global_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_global_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ld_global_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint4 ld_global_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_global_f4(const void* ptr) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float4 ld_global_f4_cs(const void* ptr) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
  uint32_t bits = __float_as_uint(x);
  uint32_t exp = (bits >> 23) & 0xFFu;
  exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float a, float b) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

// Fused DEP post-dispatch kernel (`op = 7`): packs `(ids, weights)` -> `routes` (writing `-1` past
// `live`), zeroes `work_ctr[32]` for dynamic `ExpertUp`, and quantizes ONLY live rows
// (`tok < live`) of `hidden_ptr` into `(codes_ptr, scales_ptr)` with bit-exact `quantize_sm100`
// E4M3/UE8M0 rounding.
__global__ void __launch_bounds__(256) pack_quantize_dispatched_sm100(
    const uint32_t* __restrict__ ids_ptr,
    const float* __restrict__ weights_ptr,
    const uint32_t* __restrict__ live_ptr,
    const __nv_bfloat16* __restrict__ hidden_ptr,
    int32_t* __restrict__ routes_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    uint32_t* __restrict__ work_ctr_ptr,
    int64_t tokens,
    int64_t hidden,
    int64_t top) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  ids_ptr = launder_after_wait(ids_ptr);
  weights_ptr = launder_after_wait(weights_ptr);
  hidden_ptr = launder_after_wait(hidden_ptr);
  if (live_ptr != nullptr) {
    live_ptr = launder_after_wait(live_ptr);
  }

  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx == 0 && work_ctr_ptr != nullptr) {
    work_ctr_ptr[32] = 0u;
  }

  int64_t effective = tokens;
  if (live_ptr != nullptr) {
    const int64_t live = static_cast<int64_t>(ld_global_u32(live_ptr));
    if (live < effective) {
      effective = live;
    }
  }

  const int64_t total_routes = tokens * top;
  if (idx < total_routes) {
    const int64_t tok = idx / top;
    const int64_t k = idx - tok * top;
    const int64_t base = tok * (2 * top);
    if (tok < effective) {
      routes_ptr[base + k] = static_cast<int32_t>(ld_global_u32(ids_ptr + idx));
      routes_ptr[base + top + k] = __float_as_int(ld_global_f32(weights_ptr + idx));
    } else {
      routes_ptr[base + k] = -1;
      routes_ptr[base + top + k] = 0;
    }
  }

  const int64_t live_u4 = effective * (hidden >> 3);
  if (idx < live_u4) {
    const uint4 raw = ld_global_u4(hidden_ptr + idx * 8);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(&raw);
    float v[8];
    float amax = 1e-4f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p[k]));
      v[2 * k] = f.x;
      v[2 * k + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    const unsigned mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

    const uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      packed[k] = dsv41_pack_e4m3x2(v[2 * k] * inv_scale, v[2 * k + 1] * inv_scale);
    }
    reinterpret_cast<uint2*>(codes_ptr)[idx] = *reinterpret_cast<const uint2*>(packed);
    if ((threadIdx.x & 3) == 0) {
      scales_ptr[idx >> 2] = exp_code;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

__global__ void __launch_bounds__(256) unpack_routes_sm100(
    const int32_t* __restrict__ routes_ptr,
    const uint32_t* __restrict__ slots_ptr,
    uint32_t* __restrict__ ids_ptr,
    float* __restrict__ weights_ptr,
    int64_t tokens,
    int64_t top,
    int64_t experts) {
  HLSE_PDL_CONSTANT(slots_ptr);
  asm volatile("griddepcontrol.wait;" : : : "memory");
  routes_ptr = launder_after_wait(routes_ptr);

  const int64_t total = tokens * top;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < total) {
    const int64_t tok = idx / top;
    const int64_t k = idx - tok * top;
    const int64_t base = tok * (2 * top);
    const int32_t expert = ld_global_i32(routes_ptr + base + k);
    uint32_t slot = static_cast<uint32_t>(expert);
    if (slots_ptr != nullptr && expert >= 0 && static_cast<int64_t>(expert) < experts) {
      slot = __ldg(slots_ptr + expert);
    }
    const int32_t w_bits = ld_global_i32(routes_ptr + base + top + k);
    ids_ptr[idx] = slot;
    weights_ptr[idx] = __int_as_float(w_bits);
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

__global__ void __launch_bounds__(256) pack_dispatched_routes_sm100(
    const uint32_t* __restrict__ ids_ptr,
    const float* __restrict__ weights_ptr,
    const uint32_t* __restrict__ live_ptr,
    int32_t* __restrict__ routes_ptr,
    uint32_t* __restrict__ work_ctr_ptr,
    int64_t tokens,
    int64_t top) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  ids_ptr = launder_after_wait(ids_ptr);
  weights_ptr = launder_after_wait(weights_ptr);
  if (live_ptr != nullptr) {
    live_ptr = launder_after_wait(live_ptr);
  }

  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx == 0 && work_ctr_ptr != nullptr) {
    work_ctr_ptr[32] = 0u;
  }

  int64_t effective = tokens;
  if (live_ptr != nullptr) {
    const int64_t live = static_cast<int64_t>(ld_global_u32(live_ptr));
    if (live < effective) {
      effective = live;
    }
  }
  const int64_t total = tokens * top;
  if (idx < total) {
    const int64_t tok = idx / top;
    const int64_t k = idx - tok * top;
    const int64_t base = tok * (2 * top);
    if (tok < effective) {
      routes_ptr[base + k] = static_cast<int32_t>(ld_global_u32(ids_ptr + idx));
      routes_ptr[base + top + k] = __float_as_int(ld_global_f32(weights_ptr + idx));
    } else {
      routes_ptr[base + k] = -1;
      routes_ptr[base + top + k] = 0;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

__global__ void __launch_bounds__(256) remap_routes_sm100(
    int32_t* __restrict__ routes_ptr,
    const uint32_t* __restrict__ slots_ptr,
    int64_t tokens,
    int64_t top,
    int64_t experts) {
  HLSE_PDL_CONSTANT(slots_ptr);
  asm volatile("griddepcontrol.wait;" : : : "memory");
  routes_ptr = launder_after_wait(routes_ptr);

  const int64_t total = tokens * top;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < total) {
    const int64_t tok = idx / top;
    const int64_t k = idx - tok * top;
    int32_t* dst = routes_ptr + tok * (2 * top) + k;
    const int32_t expert = ld_global_i32(dst);
    if (expert >= 0 && static_cast<int64_t>(expert) < experts) {
      *dst = static_cast<int32_t>(__ldg(slots_ptr + expert));
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

template <int kTop>
__global__ void __launch_bounds__(128, 8) combine_masked_sm100(
    const __nv_bfloat16* __restrict__ products_ptr,
    const int32_t* __restrict__ routes_ptr,
    const float* __restrict__ shared_ptr,
    const uint32_t* __restrict__ live_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t tokens,
    int64_t hidden,
    int64_t first,
    int64_t held) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  products_ptr = launder_after_wait(products_ptr);
  routes_ptr = launder_after_wait(routes_ptr);
  if (shared_ptr != nullptr) {
    shared_ptr = launder_after_wait(shared_ptr);
  }
  if (live_ptr != nullptr) {
    live_ptr = launder_after_wait(live_ptr);
  }

  const int64_t tok = static_cast<int64_t>(blockIdx.y);
  const int64_t col8 = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
  const int64_t col = col8 * 8;
  if (tok >= tokens || col >= hidden) {
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  if (live_ptr != nullptr && tok >= static_cast<int64_t>(ld_global_u32(live_ptr))) {
    *reinterpret_cast<uint4*>(out_ptr + tok * hidden + col) = make_uint4(0u, 0u, 0u, 0u);
    asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
    return;
  }

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int32_t* tok_routes = routes_ptr + tok * (2 * kTop);
#pragma unroll
  for (int k = 0; k < kTop; ++k) {
    const int64_t local_e = static_cast<int64_t>(ld_global_i32(tok_routes + k)) - first;
    if (local_e >= 0 && local_e < held) {
      const uint4 raw = ld_global_u4(products_ptr + (tok * kTop + k) * hidden + col);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        acc[2 * i] += f.x;
        acc[2 * i + 1] += f.y;
      }
    }
  }

  if (shared_ptr != nullptr) {
    const float4 s0 = ld_global_f4(shared_ptr + tok * hidden + col);
    const float4 s1 = ld_global_f4(shared_ptr + tok * hidden + col + 4);
    acc[0] += s0.x;
    acc[1] += s0.y;
    acc[2] += s0.z;
    acc[3] += s0.w;
    acc[4] += s1.x;
    acc[5] += s1.y;
    acc[6] += s1.z;
    acc[7] += s1.w;
  }

  __nv_bfloat162 packed[4] = {
      __floats2bfloat162_rn(acc[0], acc[1]),
      __floats2bfloat162_rn(acc[2], acc[3]),
      __floats2bfloat162_rn(acc[4], acc[5]),
      __floats2bfloat162_rn(acc[6], acc[7]),
  };
  *reinterpret_cast<uint4*>(out_ptr + tok * hidden + col) =
      *reinterpret_cast<const uint4*>(packed);
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

template <int kTop, bool kOutF32>
__global__ void __launch_bounds__(320, 2) combine_masked_f32_sm100(
    const float* __restrict__ products_ptr,
    const int32_t* __restrict__ routes_ptr,
    const float* __restrict__ shared_ptr,
    const uint32_t* __restrict__ live_ptr,
    void* __restrict__ out_ptr,
    int64_t tokens,
    int64_t hidden,
    int64_t first,
    int64_t held) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  products_ptr = launder_after_wait(products_ptr);
  routes_ptr = launder_after_wait(routes_ptr);
  if (shared_ptr != nullptr) {
    shared_ptr = launder_after_wait(shared_ptr);
  }
  if (live_ptr != nullptr) {
    live_ptr = launder_after_wait(live_ptr);
  }

  int64_t effective = tokens;
  if (live_ptr != nullptr) {
    const int64_t live = static_cast<int64_t>(ld_global_u32(live_ptr));
    if (live < effective) {
      effective = live;
    }
  }

  const int64_t n_u4 = hidden >> 3;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  // Under DEP (`shared_ptr == nullptr && live_ptr != nullptr`), `out_ptr` is `dispatched.sums`
  // (`own->combined`), which `collective::combine` only reads at indices `< live`. Skipping
  // trailing padding rows `[effective .. tokens)` avoids ~80% dead writes on capacity-padded steps.
  const int64_t row_limit = (shared_ptr == nullptr && live_ptr != nullptr) ? effective : tokens;

  for (int64_t tok = static_cast<int64_t>(blockIdx.x); tok < row_limit;
       tok += static_cast<int64_t>(gridDim.x)) {
    if (tok >= effective) {
      for (int64_t col8 = tid; col8 < n_u4; col8 += 320) {
        const int64_t col = col8 * 8;
        if constexpr (kOutF32) {
          float* dst = static_cast<float*>(out_ptr) + tok * hidden + col;
          *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(dst + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
          *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out_ptr) + tok * hidden + col) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
      continue;
    }

    // Zero-SMEM, zero-`__syncthreads()` per-warp route bitmask: each warp reads only `kTop`
    // (`3`/`6`) L1-broadcast `int32_t` expert ids into a 1-register bitmask `mask`.
    bool hit = false;
    if (lane < kTop) {
      const int64_t local_e =
          static_cast<int64_t>(ld_global_i32(routes_ptr + tok * (2 * kTop) + lane)) - first;
      hit = (local_e >= 0 && local_e < held);
    }
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);

    if (mask == 0u && shared_ptr == nullptr) {
      for (int64_t col8 = tid; col8 < n_u4; col8 += 320) {
        const int64_t col = col8 * 8;
        if constexpr (kOutF32) {
          float* dst = static_cast<float*>(out_ptr) + tok * hidden + col;
          *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(dst + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
          *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out_ptr) + tok * hidden + col) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      for (int64_t col8 = tid; col8 < n_u4; col8 += 320) {
        const int64_t col = col8 * 8;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (shared_ptr != nullptr) {
          const float4 s0 = ld_global_f4_cs(shared_ptr + tok * hidden + col);
          const float4 s1 = ld_global_f4_cs(shared_ptr + tok * hidden + col + 4);
          acc[0] = s0.x;
          acc[1] = s0.y;
          acc[2] = s0.z;
          acc[3] = s0.w;
          acc[4] = s1.x;
          acc[5] = s1.y;
          acc[6] = s1.z;
          acc[7] = s1.w;
        }
        for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
          const int k = __ffs(static_cast<int>(m)) - 1;
          const float* row = products_ptr + (tok * kTop + k) * hidden + col;
          const float4 p0 = ld_global_f4_cs(row);
          const float4 p1 = ld_global_f4_cs(row + 4);
          acc[0] += p0.x;
          acc[1] += p0.y;
          acc[2] += p0.z;
          acc[3] += p0.w;
          acc[4] += p1.x;
          acc[5] += p1.y;
          acc[6] += p1.z;
          acc[7] += p1.w;
        }
        if constexpr (kOutF32) {
          float* dst = static_cast<float*>(out_ptr) + tok * hidden + col;
          *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
          *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        } else {
          __nv_bfloat162 packed[4] = {
              __floats2bfloat162_rn(acc[0], acc[1]),
              __floats2bfloat162_rn(acc[2], acc[3]),
              __floats2bfloat162_rn(acc[4], acc[5]),
              __floats2bfloat162_rn(acc[6], acc[7]),
          };
          *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out_ptr) + tok * hidden + col) =
              *reinterpret_cast<const uint4*>(packed);
        }
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

template <int kTop, int kBlockM>
__global__ void __launch_bounds__(512, 1) align_dispatched_sm100(
    const uint32_t* __restrict__ ids_ptr,
    const float* __restrict__ weights_ptr,
    const uint32_t* __restrict__ live_ptr,
    int32_t* __restrict__ routes_ptr,
    int32_t* __restrict__ out_ptr,
    uint32_t* __restrict__ work_ctr_ptr,
    int64_t tokens,
    int64_t capacity,
    int64_t block_count,
    int64_t first,
    int64_t held) {
  static constexpr int64_t kMaxCachedRoutes = 4096;
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_end[512];
  __shared__ int32_t s_cur[512];
  __shared__ int32_t s_wsum[16];
  __shared__ int32_t s_total_padded;
  __shared__ uint16_t s_local[kMaxCachedRoutes];

  asm volatile("griddepcontrol.wait;" : : : "memory");
  ids_ptr = launder_after_wait(ids_ptr);
  weights_ptr = launder_after_wait(weights_ptr);
  if (live_ptr != nullptr) {
    live_ptr = launder_after_wait(live_ptr);
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0 && work_ctr_ptr != nullptr) {
    work_ctr_ptr[32] = 0u;
  }
  if (tid < held) {
    s_cnt[tid] = 0;
  }
  __syncthreads();

  int64_t effective = tokens;
  if (live_ptr != nullptr) {
    const int64_t live = static_cast<int64_t>(ld_global_u32(live_ptr));
    if (live < effective) {
      effective = live;
    }
  }
  const int64_t live_routes = effective * kTop;

  for (int64_t at = tid; at < live_routes; at += 512) {
    const int64_t tok = at / kTop;
    const int64_t k = at - tok * kTop;
    const int32_t id = static_cast<int32_t>(ld_global_u32(ids_ptr + at));
    const int32_t wb = __float_as_int(ld_global_f32(weights_ptr + at));
    const int64_t rbase = tok * (2 * kTop);
    routes_ptr[rbase + k] = id;
    routes_ptr[rbase + kTop + k] = wb;
    const int32_t local = id - static_cast<int32_t>(first);
    const bool hit = static_cast<uint32_t>(local) < static_cast<uint32_t>(held);
    if (at < kMaxCachedRoutes) {
      s_local[at] = hit ? static_cast<uint16_t>(local) : static_cast<uint16_t>(0xFFFFu);
    }
    if (hit) {
      atomicAdd(&s_cnt[local], 1);
    }
  }
  __syncthreads();

  const int n_warps = static_cast<int>((held + 31) >> 5);
  const int c = (tid < held) ? s_cnt[tid] : 0;
  if (tid < held) {
    out_ptr[tid] = c;
  }
  const int padded = ((c + kBlockM - 1) / kBlockM) * kBlockM;
  int v = padded;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int u = __shfl_up_sync(0xFFFFFFFFu, v, d);
    if (lane >= d) v += u;
  }
  if (tid < held) {
    s_end[tid] = v;
    s_cur[tid] = v - padded;
  }
  if (lane == 31 && warp < n_warps) {
    s_wsum[warp] = v;
  }
  __syncthreads();

  if (warp == 0) {
    const int wv = (lane < n_warps) ? s_wsum[lane] : 0;
    int inc = wv;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int u = __shfl_up_sync(0xFFFFFFFFu, inc, d);
      if (lane >= d) inc += u;
    }
    if (lane < n_warps) {
      s_wsum[lane] = inc - wv;
    }
    if (lane == n_warps - 1) {
      s_total_padded = inc;
    }
  }
  __syncthreads();

  if (tid < held) {
    const int off = s_wsum[warp];
    s_cur[tid] += off;
    s_end[tid] += off;
  }
  __syncthreads();

  int32_t* order_ptr = out_ptr + held;
  int32_t* blocks_ptr = out_ptr + held + capacity;
  const int live_cap = s_total_padded;
  const int live_blocks = live_cap / kBlockM;

  for (int i = tid; i < live_cap; i += 512) {
    order_ptr[i] = -1;
  }
  for (int b = tid; b < block_count; b += 512) {
    if (b >= live_blocks) {
      blocks_ptr[b] = -1;
    } else {
      const int row = b * kBlockM;
      int lo = 0;
      int hi = static_cast<int>(held) - 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (row < s_end[mid]) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      blocks_ptr[b] = lo;
    }
  }
  __syncthreads();

  for (int64_t at = tid; at < live_routes; at += 512) {
    uint32_t local;
    if (at < kMaxCachedRoutes) {
      local = static_cast<uint32_t>(s_local[at]);
    } else {
      local = static_cast<uint32_t>(
          static_cast<int32_t>(ld_global_u32(ids_ptr + at)) - static_cast<int32_t>(first));
    }
    if (local < static_cast<uint32_t>(held)) {
      const int pos = atomicAdd(&s_cur[local], 1);
      order_ptr[pos] = static_cast<int32_t>(at);
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

__global__ void __launch_bounds__(128, 8) add_bf16_f32_sm100(
    const __nv_bfloat16* __restrict__ routed_ptr,
    const float* __restrict__ shared_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t tokens,
    int64_t hidden) {
  asm volatile("griddepcontrol.wait;" : : : "memory");
  routed_ptr = launder_after_wait(routed_ptr);
  shared_ptr = launder_after_wait(shared_ptr);

  const int64_t tok = static_cast<int64_t>(blockIdx.y);
  const int64_t col8 = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
  const int64_t col = col8 * 8;
  if (tok < tokens && col < hidden) {
    const int64_t off = tok * hidden + col;
    const uint4 raw = ld_global_u4(routed_ptr + off);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float4 s0 = ld_global_f4(shared_ptr + off);
    const float4 s1 = ld_global_f4(shared_ptr + off + 4);
    const float2 r0 = __bfloat1622float2(b2[0]);
    const float2 r1 = __bfloat1622float2(b2[1]);
    const float2 r2 = __bfloat1622float2(b2[2]);
    const float2 r3 = __bfloat1622float2(b2[3]);
    __nv_bfloat162 packed[4] = {
        __floats2bfloat162_rn(r0.x + s0.x, r0.y + s0.y),
        __floats2bfloat162_rn(r1.x + s0.z, r1.y + s0.w),
        __floats2bfloat162_rn(r2.x + s1.x, r2.y + s1.y),
        __floats2bfloat162_rn(r3.x + s1.z, r3.y + s1.w),
    };
    *reinterpret_cast<uint4*>(out_ptr + off) = *reinterpret_cast<const uint4*>(packed);
  }
  asm volatile("griddepcontrol.launch_dependents;" : : : "memory");
}

int32_t fail(hlse_moe_exchange_call* call, const char* msg) {
  std::snprintf(call->error, sizeof(call->error), "%s", msg);
  return 1;
}

template <typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Args...), dim3 grid, int threads, cudaStream_t stream, Args... args) {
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

int32_t validate(hlse_moe_exchange_call* call) {
  call->error[0] = '\0';
  if (call->tokens < 0) {
    return fail(call, "moe_exchange: negative tokens");
  }
  if (call->op < 0 || call->op > 9) {
    return fail(call, "moe_exchange: op must be 0..=9");
  }
  if (call->tokens == 0) {
    return 0;
  }
  if (call->op == 0) {
    if (call->top <= 0 || call->routes_ptr == nullptr || call->ids_ptr == nullptr ||
        call->weights_ptr == nullptr) {
      return fail(call, "moe_exchange op=0: invalid top or null pointers");
    }
  } else if (call->op == 1) {
    if (call->top <= 0 || call->routes_ptr == nullptr || call->ids_ptr == nullptr ||
        call->weights_ptr == nullptr) {
      return fail(call, "moe_exchange op=1: invalid top or null pointers");
    }
  } else if (call->op == 2 || call->op == 5 || call->op == 6) {
    if ((call->top != 3 && call->top != 6) || call->hidden <= 0 || (call->hidden & 7) != 0 ||
        call->products_ptr == nullptr || call->routes_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "moe_exchange combine_masked: requires top in {3,6}, hidden%8==0, non-null ptrs");
    }
    if ((reinterpret_cast<uintptr_t>(call->products_ptr) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(call->out_ptr) & 15u) != 0u ||
        (call->shared_ptr != nullptr &&
         (reinterpret_cast<uintptr_t>(call->shared_ptr) & 15u) != 0u)) {
      return fail(call, "moe_exchange combine_masked: 16B alignment violation");
    }
  } else if (call->op == 3) {
    if (call->hidden <= 0 || (call->hidden & 7) != 0 || call->products_ptr == nullptr ||
        call->shared_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "moe_exchange op=3: requires hidden%8==0 and non-null ptrs");
    }
    if (((reinterpret_cast<uintptr_t>(call->products_ptr) |
          reinterpret_cast<uintptr_t>(call->shared_ptr) |
          reinterpret_cast<uintptr_t>(call->out_ptr)) &
         15u) != 0u) {
      return fail(call, "moe_exchange op=3: 16B alignment violation");
    }
  } else if (call->op == 4) {
    if (call->top <= 0 || call->routes_ptr == nullptr || call->slots_ptr == nullptr) {
      return fail(call, "moe_exchange op=4: invalid top or null pointers");
    }
  } else if (call->op == 7) {
    if (call->top <= 0 || call->hidden <= 0 || (call->hidden & 31) != 0 ||
        (call->hidden >> 3) < call->top || call->routes_ptr == nullptr ||
        call->ids_ptr == nullptr || call->weights_ptr == nullptr ||
        call->products_ptr == nullptr || call->out_ptr == nullptr ||
        call->scales_ptr == nullptr) {
      return fail(call, "moe_exchange op=7: invalid shape or null pointers");
    }
    if ((reinterpret_cast<uintptr_t>(call->products_ptr) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(call->out_ptr) & 7u) != 0u) {
      return fail(call, "moe_exchange op=7: alignment violation");
    }
  } else if (call->op == 8 || call->op == 9) {
    if ((call->top != 3 && call->top != 6) || call->held <= 0 || call->held > 512 ||
        call->hidden < 0 || call->experts < 0 || call->routes_ptr == nullptr ||
        call->ids_ptr == nullptr || call->weights_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "moe_exchange op=8/9: invalid align_dispatched shape or null pointers");
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_moe_exchange_call* call, void* raw_stream) {
  if (call == nullptr) {
    return 1;
  }
  if (validate(call) != 0) {
    return 1;
  }
  if (call->tokens == 0) {
    return 0;
  }
  const cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
  cudaError_t err = cudaSuccess;

  if (call->op == 0) {
    const int64_t total = call->tokens * call->top;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256), 1, 1);
    err = launch_pdl(
        unpack_routes_sm100,
        grid,
        256,
        stream,
        static_cast<const int32_t*>(call->routes_ptr),
        static_cast<const uint32_t*>(call->slots_ptr),
        static_cast<uint32_t*>(call->ids_ptr),
        static_cast<float*>(call->weights_ptr),
        call->tokens,
        call->top,
        call->experts);
  } else if (call->op == 1) {
    const int64_t total = call->tokens * call->top;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256), 1, 1);
    err = launch_pdl(
        pack_dispatched_routes_sm100,
        grid,
        256,
        stream,
        static_cast<const uint32_t*>(call->ids_ptr),
        static_cast<const float*>(call->weights_ptr),
        static_cast<const uint32_t*>(call->live_ptr),
        static_cast<int32_t*>(call->routes_ptr),
        static_cast<uint32_t*>(call->work_ctr_ptr),
        call->tokens,
        call->top);
  } else if (call->op == 2) {
    const int64_t n_u4 = call->hidden >> 3;
    const dim3 grid(static_cast<unsigned>((n_u4 + 127) / 128), static_cast<unsigned>(call->tokens),
                    1);
    auto fn = (call->top == 6) ? combine_masked_sm100<6> : combine_masked_sm100<3>;
    err = launch_pdl(
        fn,
        grid,
        128,
        stream,
        static_cast<const __nv_bfloat16*>(call->products_ptr),
        static_cast<const int32_t*>(call->routes_ptr),
        static_cast<const float*>(call->shared_ptr),
        static_cast<const uint32_t*>(call->live_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        call->tokens,
        call->hidden,
        call->first,
        call->held);
  } else if (call->op == 3) {
    const int64_t n_u4 = call->hidden >> 3;
    const dim3 grid(static_cast<unsigned>((n_u4 + 127) / 128), static_cast<unsigned>(call->tokens),
                    1);
    err = launch_pdl(
        add_bf16_f32_sm100,
        grid,
        128,
        stream,
        static_cast<const __nv_bfloat16*>(call->products_ptr),
        static_cast<const float*>(call->shared_ptr),
        static_cast<__nv_bfloat16*>(call->out_ptr),
        call->tokens,
        call->hidden);
  } else if (call->op == 5 || call->op == 6) {
    const unsigned grid_x = static_cast<unsigned>(call->tokens < 296 ? call->tokens : 296);
    const dim3 grid(grid_x, 1, 1);
    const bool out_f32 = (call->op == 5);
    auto fn = out_f32
                  ? ((call->top == 6) ? combine_masked_f32_sm100<6, true>
                                      : combine_masked_f32_sm100<3, true>)
                  : ((call->top == 6) ? combine_masked_f32_sm100<6, false>
                                      : combine_masked_f32_sm100<3, false>);
    err = launch_pdl(
        fn,
        grid,
        320,
        stream,
        static_cast<const float*>(call->products_ptr),
        static_cast<const int32_t*>(call->routes_ptr),
        static_cast<const float*>(call->shared_ptr),
        static_cast<const uint32_t*>(call->live_ptr),
        call->out_ptr,
        call->tokens,
        call->hidden,
        call->first,
        call->held);
  } else if (call->op == 4) {
    const int64_t total = call->tokens * call->top;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256), 1, 1);
    err = launch_pdl(
        remap_routes_sm100,
        grid,
        256,
        stream,
        static_cast<int32_t*>(call->routes_ptr),
        static_cast<const uint32_t*>(call->slots_ptr),
        call->tokens,
        call->top,
        call->experts);
  } else if (call->op == 7) {
    const int64_t n_u4 = call->tokens * (call->hidden >> 3);
    const dim3 grid(static_cast<unsigned>((n_u4 + 255) / 256), 1, 1);
    err = launch_pdl(
        pack_quantize_dispatched_sm100,
        grid,
        256,
        stream,
        static_cast<const uint32_t*>(call->ids_ptr),
        static_cast<const float*>(call->weights_ptr),
        static_cast<const uint32_t*>(call->live_ptr),
        static_cast<const __nv_bfloat16*>(call->products_ptr),
        static_cast<int32_t*>(call->routes_ptr),
        static_cast<uint8_t*>(call->out_ptr),
        static_cast<uint8_t*>(call->scales_ptr),
        static_cast<uint32_t*>(call->work_ctr_ptr),
        call->tokens,
        call->hidden,
        call->top);
  } else if (call->op == 8 || call->op == 9) {
    const bool tile32 = (call->op == 9);
    auto fn = tile32
                  ? ((call->top == 6) ? align_dispatched_sm100<6, 32>
                                      : align_dispatched_sm100<3, 32>)
                  : ((call->top == 6) ? align_dispatched_sm100<6, 16>
                                      : align_dispatched_sm100<3, 16>);
    err = launch_pdl(
        fn,
        dim3(1, 1, 1),
        512,
        stream,
        static_cast<const uint32_t*>(call->ids_ptr),
        static_cast<const float*>(call->weights_ptr),
        static_cast<const uint32_t*>(call->live_ptr),
        static_cast<int32_t*>(call->routes_ptr),
        static_cast<int32_t*>(call->out_ptr),
        static_cast<uint32_t*>(call->work_ctr_ptr),
        call->tokens,
        call->hidden,
        call->experts,
        call->first,
        call->held);
  }

  if (err != cudaSuccess) {
    return fail(call, cudaGetErrorString(err));
  } else if (call->op == 8 || call->op == 9) {
    if ((call->top != 3 && call->top != 6) || call->held <= 0 || call->held > 512 ||
        call->hidden < 0 || call->experts < 0 || call->routes_ptr == nullptr ||
        call->ids_ptr == nullptr || call->weights_ptr == nullptr || call->out_ptr == nullptr) {
      return fail(call, "moe_exchange op=8/9: invalid align_dispatched shape or null pointers");
    }
  }
  return 0;
}

extern "C" int32_t hlse_plan(
    const hlse_moe_exchange_call* call, struct hlse_plan* plan, void* raw_stream) {
  (void)plan;
  (void)raw_stream;
  if (call == nullptr) {
    return 1;
  }
  auto* reported = const_cast<hlse_moe_exchange_call*>(call);
  return validate(reported);
}
