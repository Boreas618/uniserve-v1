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
// constants define the expert count (`EVOSERVE_EXPERTS`), the top-k width (`EVOSERVE_TOP`) and
// the warps of a block (`EVOSERVE_WARPS`).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

#if !defined(EVOSERVE_EXPERTS) || !defined(EVOSERVE_TOP) || !defined(EVOSERVE_WARPS)
#error "the kernel's constants define EVOSERVE_EXPERTS, EVOSERVE_TOP and EVOSERVE_WARPS"
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = EVOSERVE_WARPS;

/// The scores a lane traverses: the expert count in whole warps.
constexpr int kIterations = (EVOSERVE_EXPERTS + kWarp - 1) / kWarp;

// Storage kinds of the scores.
constexpr int kFloat = 0;
constexpr int kBFloat16 = 1;

__device__ __forceinline__ float load_value(const void* data, int kind, int64_t index) {
  if (kind == kFloat) return static_cast<const float*>(data)[index];
  if (kind == kBFloat16) return __bfloat162float(static_cast<const __nv_bfloat16*>(data)[index]);
  return __half2float(static_cast<const __half*>(data)[index]);
}

}  // namespace

// The arguments are the operator's packed launch parameters: the scores, their storage kind,
// the row stride in elements, the token count, the expert count, the top-k width, the
// renormalize flag, the routed scale, the BF16 rounding flag, the FP32 selection bias, the two
// outputs, the logical-to-physical expert map (null for none), the count of live token rows
// (null: every row is live) and the expert load (null for none).
extern "C" __global__ void evoserve_topk_sigmoid(const void* scores, int score_kind,
                                                 int64_t row_stride, int rows, int experts,
                                                 int top, int renormalize, float scale,
                                                 int rounded, const float* bias, int32_t* ids,
                                                 float* weights, const int32_t* map,
                                                 const int32_t* live,
                                                 unsigned long long* load) {
  // The iteration count is compiled in: a call of another expert count or a wider top-k would
  // reduce over part of the row or past the picks, so it traps rather than routing wrongly.
  if (experts != EVOSERVE_EXPERTS || top > EVOSERVE_TOP) {
    __trap();
  }

  const int row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;

  // Dependency wait: every grid waits unconditionally before touching step-written buffers or
  // returning, so its completion implies all earlier kernels of the step have completed.
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  if (row < rows) {
    // Each lane's probabilities and biased selection keys. Experts past the count never win.
    float probability[kIterations];
    float key[kIterations];
    const int64_t offset = static_cast<int64_t>(row) * row_stride;
#pragma unroll
    for (int it = 0; it < kIterations; ++it) {
      const int expert = lane + it * kWarp;
      if (expert < experts) {
        const float score = load_value(scores, score_kind, offset + expert);
        probability[it] = 1.0f / (1.0f + expf(-score));
        key[it] = probability[it] + bias[expert];
      } else {
        probability[it] = 0.f;
        key[it] = -INFINITY;
      }
    }

    // Top-k by repeated warp arg-max over the keys; lane j keeps pick j's expert and probability.
    unsigned taken = 0u;
    float my_probability = 0.f;
    int my_expert = 0;
    float sum = 0.f;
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
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
