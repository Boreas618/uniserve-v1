// SPDX-License-Identifier: Apache-2.0

// Expert routing by sigmoid scores with a selection bias: the router of DeepSeek-V3's
// `noaux_tc` without expert groups and of Ergo's `sigmoid_topk`.
//
// The operator `topk_sigmoid` documents the arithmetic. One warp owns one token, in FP32:
//
// - each expert's probability is `p = 1 / (1 + exp(-score))`;
// - the k experts of the largest `p + bias` in descending order, equal ones in ascending expert
//   order, by repeated warp arg-max; the bias chooses the experts and enters no weight;
// - each pick's weight is its `p`, divided by the picks' sum of `p` (plus 1e-20) when
//   renormalizing, then multiplied by the routed scale, and rounded to BF16 when `rounded`
//   states the model reads its weights in BF16;
// - a route's expert is written as the slot the logical-to-physical map names, when there is a
//   map, and each route of a live token adds one to its logical expert's load counter, as
//   `topk_softmax` does.
//
// Launches synchronize nothing, so CUDA graphs capture them. The module is a cubin whose
// constants define the expert count (`HLSE_EXPERTS`), the top-k width (`HLSE_TOP`) and
// the warps of a block (`HLSE_WARPS`).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include "hlse_pdl.h"

#if !defined(HLSE_EXPERTS) || !defined(HLSE_TOP) || !defined(HLSE_WARPS)
#error "the kernel's constants define HLSE_EXPERTS, HLSE_TOP and HLSE_WARPS"
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = HLSE_WARPS;

/// The scores a lane traverses: the expert count in whole warps.
constexpr int kIterations = (HLSE_EXPERTS + kWarp - 1) / kWarp;

// Storage kinds of the scores.
constexpr int kFloat = 0;
constexpr int kBFloat16 = 1;

__device__ __forceinline__ float load_value(const void* data, int kind, int64_t index) {
  if (kind == kFloat) return static_cast<const float*>(data)[index];
  if (kind == kBFloat16) return __bfloat162float(static_cast<const __nv_bfloat16*>(data)[index]);
  return __half2float(static_cast<const __half*>(data)[index]);
}

/// Maps an FP32 value to a strictly order-preserving unsigned 32-bit key (`0u` reserved for NaN
/// and taken slots, strictly below `-inf` = `0x007fffff`) for single-instruction warp
/// `redux.sync.max.u32` argmax.
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
  if (isnan(v)) return 0u;
  if (v == 0.0f) v = 0.0f;
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

}  // namespace

// The arguments are the operator's packed launch parameters: the scores, their storage kind,
// the row stride in elements, the token count, the expert count, the top-k width, the
// renormalize flag, the routed scale, the BF16 rounding flag, the FP32 selection bias, the two
// outputs, the logical-to-physical expert map (null for none), the count of live token rows
// (null: every row is live) and the expert load (null for none).
//
// `scores`, `map`, and `live` are step-produced or dynamically bound without `__restrict__` so
// `ptxas` emits coherent loads strictly after `griddepcontrol.wait`. `bias` is a static model
// parameter prefetched via `__ldg` before the wait.
extern "C" __global__ void __launch_bounds__(kWarpsPerBlock * kWarp)
hlse_topk_sigmoid(const void* scores, int score_kind, int64_t row_stride, int rows,
                      int experts, int top, int renormalize, float scale, int rounded,
                      const float* __restrict__ bias, int32_t* ids, float* weights,
                      const int32_t* map, const int32_t* live, unsigned long long* load) {
  // The selection bias, a model parameter no kernel of a step writes: read before the wait.
  HLSE_PDL_CONSTANT(bias);
  // The iteration count is compiled in: a call of another expert count or a wider top-k would
  // reduce over part of the row or past the picks, so it traps rather than routing wrongly.
  if (experts != HLSE_EXPERTS || top > HLSE_TOP) {
    __trap();
  }

  const int row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;

  const bool fast_f32_256 =
      (HLSE_EXPERTS == 256) && (score_kind == kFloat) && ((row_stride & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);

  // Preload the static selection bias via `__ldg` before `griddepcontrol.wait` to overlap weight
  // fetch latency with the upstream router GEMM tail via Blackwell PDL.
  float b_vec[kIterations];
  if (fast_f32_256) {
    const float4* bias4 = reinterpret_cast<const float4*>(bias + lane * 8);
    const float4 b0 = __ldg(bias4);
    const float4 b1 = __ldg(bias4 + 1);
    b_vec[0] = b0.x; b_vec[1] = b0.y; b_vec[2] = b0.z; b_vec[3] = b0.w;
    b_vec[4] = b1.x; b_vec[5] = b1.y; b_vec[6] = b1.z; b_vec[7] = b1.w;
  } else {
#pragma unroll
    for (int it = 0; it < kIterations; ++it) {
      const int expert = lane + it * kWarp;
      b_vec[it] = expert < HLSE_EXPERTS ? __ldg(bias + expert) : 0.0f;
    }
  }

  // Dependency wait: every grid waits unconditionally before touching step-written buffers or
  // returning, so its completion implies all earlier kernels of the step have completed.
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  if (row < rows) {
    float my_probability = 0.f;
    int my_expert = 0;
    float sum = 0.f;

    if (fast_f32_256) {
      // Vectorized 128-bit coalesced load of 8 contiguous experts `[lane * 8 .. lane * 8 + 7]`
      // per lane, followed by single-instruction `redux.sync.max.u32` + `__ballot_sync` + `__ffs`
      // top-k extraction (exact ascending expert-id tie-breaking, zero local-memory spills).
      const float* row_ptr =
          static_cast<const float*>(scores) + static_cast<int64_t>(row) * row_stride + lane * 8;
      const float4 s0 = *reinterpret_cast<const float4*>(row_ptr);
      const float4 s1 = *reinterpret_cast<const float4*>(row_ptr + 4);
      const float s[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

      float prob[8];
      uint32_t key_u32[8];
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        prob[it] = 1.0f / (1.0f + expf(-s[it]));
        key_u32[it] = f32_to_ordered_u32(prob[it] + b_vec[it]);
      }

#pragma unroll
      for (int j = 0; j < HLSE_TOP; ++j) {
        if (j >= top) {
          continue;
        }
        uint32_t local_best = 0u;
        int local_it = 0;
        float local_prob = 0.f;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          if (key_u32[it] > local_best) {
            local_best = key_u32[it];
            local_it = it;
            local_prob = prob[it];
          }
        }
        uint32_t win_u32 = local_best;
#if __CUDA_ARCH__ >= 800
        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(win_u32) : "r"(local_best));
#else
#pragma unroll
        for (int step = kWarp / 2; step > 0; step /= 2) {
          const uint32_t other = __shfl_xor_sync(0xffffffffu, win_u32, step);
          if (other > win_u32) win_u32 = other;
        }
#endif
        int pick_expert = INT_MAX;
        float pick_prob = 0.f;
        if (win_u32 != 0u) {
          const unsigned tied = __ballot_sync(0xffffffffu, local_best == win_u32);
          const int win_lane = __ffs(tied) - 1;
          const int win_it = __shfl_sync(0xffffffffu, local_it, win_lane);
          pick_prob = __shfl_sync(0xffffffffu, local_prob, win_lane);
          pick_expert = win_lane * 8 + win_it;
          if (lane == win_lane) {
#pragma unroll
            for (int it = 0; it < 8; ++it) {
              if (it == local_it) {
                key_u32[it] = 0u;
              }
            }
          }
        }
        sum += pick_prob;
        if (lane == j) {
          my_probability = pick_prob;
          my_expert = pick_expert;
        }
      }
    } else {
      // General path for arbitrary expert counts, score dtypes, or alignments.
      float probability[kIterations];
      float key[kIterations];
      const int64_t offset = static_cast<int64_t>(row) * row_stride;
#pragma unroll
      for (int it = 0; it < kIterations; ++it) {
        const int expert = lane + it * kWarp;
        if (expert < experts) {
          const float score = load_value(scores, score_kind, offset + expert);
          probability[it] = 1.0f / (1.0f + expf(-score));
          key[it] = probability[it] + b_vec[it];
        } else {
          probability[it] = 0.f;
          key[it] = -INFINITY;
        }
      }

      unsigned taken = 0u;
      for (int j = 0; j < top; ++j) {
        float best = -INFINITY;
        float best_probability = 0.f;
        int best_expert = INT_MAX;
#pragma unroll
        for (int it = 0; it < kIterations; ++it) {
          const int expert = lane + it * kWarp;
          if (expert < experts && !(taken >> it & 1u) &&
              (key[it] > best || best_expert == INT_MAX)) {
            best = key[it];
            best_probability = probability[it];
            best_expert = expert;
          }
        }
#pragma unroll
        for (int step = kWarp / 2; step > 0; step /= 2) {
          const float other = __shfl_xor_sync(0xffffffffu, best, step);
          const float other_probability = __shfl_xor_sync(0xffffffffu, best_probability, step);
          const int other_expert = __shfl_xor_sync(0xffffffffu, best_expert, step);
          if (other > best || (other == best && other_expert < best_expert)) {
            best = other;
            best_probability = other_probability;
            best_expert = other_expert;
          }
        }
        if (best_expert % kWarp == lane && best_expert != INT_MAX) {
          taken |= 1u << (best_expert / kWarp);
        }
        sum += best_probability;
        if (lane == j) {
          my_probability = best_probability;
          my_expert = best_expert;
        }
      }
    }

    if (lane < top) {
      float weight = my_probability;
      if (renormalize) {
        weight = weight / (sum + 1e-20f);
      }
      weight = weight * scale;
      if (rounded) {
        weight = __bfloat162float(__float2bfloat16(weight));
      }
      // A padding row of a captured bucket may name no expert; the map is read for real ids alone.
      const bool named = my_expert >= 0 && my_expert < experts;
      const bool mapped = map != nullptr && named;
      ids[static_cast<int64_t>(row) * top + lane] = mapped ? map[my_expert] : my_expert;
      weights[static_cast<int64_t>(row) * top + lane] = weight;
      if (load != nullptr && named && (live == nullptr || row < live[0])) {
        atomicAdd(load + my_expert, 1ull);
      }
    }
  }
}
