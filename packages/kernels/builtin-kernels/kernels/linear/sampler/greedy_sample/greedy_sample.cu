// Fused `greedy_sample` (`logits_shape` + `argmax`) CUDA kernel for `ops::sampler::GreedySample`.
//
// Computes one greedy token per row directly from `[rows, vocabulary]` raw logits without
// materializing the `[rows, vocabulary]` FP32 shaped logits buffer.
//
// Exact semantics matching `argmax(logits_shape(...))`:
//   - On neutral rows (`!biased && !banning && !penalizing`), streams vectorized 128-bit loads
//     directly from `logits` and reduces `(max_val, min_idx)` across the CTA in a single pass.
//   - On adjusted/penalized rows, applies bias -> ban -> counts + extras (or + the path's history)
//     -> repetition/frequency/presence penalties -> temperature division (divisor = temp > 0 ?
//     temp : 1) using identically rounded FP32 intrinsics (`__fadd_rn`, `__fsub_rn`, `__fmul_rn`,
//     `__fdiv_rn`).
//   - In a step of `EVOSERVE_HISTORY > 1` tokens a row, every token a row (row `r` is token `r`),
//     a row's counts add the proposed tokens on its path to its row's root through
//     `history_parents` (each token's parent among its row's tokens, -1 for the root and for a
//     column holding no proposal), the root excluded: the drafts its choice follows, which its
//     slot's counts hold only once they stand.
//   - Ties select the lowest vocabulary index; rows with no entry strictly greater than `-inf`
//     (all `-inf` or NaN) return `vocabulary`, matching `argmax`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#ifndef EVOSERVE_LOGITS_DTYPE
#define EVOSERVE_LOGITS_DTYPE 0
#endif
#ifndef EVOSERVE_EXTRAS
#define EVOSERVE_EXTRAS 0
#endif
#ifndef EVOSERVE_HISTORY
#define EVOSERVE_HISTORY 0
#endif
#ifndef EVOSERVE_WARPS
#define EVOSERVE_WARPS 16
#endif

namespace {

constexpr int kThreads = EVOSERVE_WARPS * 32;
constexpr float kNegInf = -__builtin_huge_valf();

#if EVOSERVE_LOGITS_DTYPE == 0
using LogitT = float;
__device__ __forceinline__ float to_f32(float v) { return v; }
#elif EVOSERVE_LOGITS_DTYPE == 1
using LogitT = __nv_bfloat16;
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
#elif EVOSERVE_LOGITS_DTYPE == 2
using LogitT = __half;
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
#else
#error "unsupported EVOSERVE_LOGITS_DTYPE"
#endif

__device__ __forceinline__ void update_best(
    float val, int32_t idx, float& best_val, int32_t& best_idx) {
  if (val > best_val || (val == best_val && idx < best_idx)) {
    best_val = val;
    best_idx = idx;
  }
}

__device__ __forceinline__ void warp_reduce_best(float& val, int32_t& idx) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    float other_val = __shfl_down_sync(0xffffffffu, val, offset);
    int32_t other_idx = __shfl_down_sync(0xffffffffu, idx, offset);
    update_best(other_val, other_idx, val, idx);
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads) evoserve_greedy_sample(
    const LogitT* __restrict__ logits,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ slots,
    const float* __restrict__ parameters,
    const int32_t* __restrict__ extras,
    const int32_t* __restrict__ history_ids,
    const int32_t* __restrict__ history_parents,
    const float* __restrict__ bias,
    const int32_t* __restrict__ adjustments,
    const int32_t* __restrict__ bans,
    int32_t* __restrict__ out,
    int64_t rows,
    int32_t vocabulary) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) return;

  const int tid = threadIdx.x;
  const int64_t vocab64 = static_cast<int64_t>(vocabulary);
  const LogitT* row_logits = logits + row * vocab64;

  const int64_t slot = static_cast<int64_t>(slots[row]);
  const float* params = parameters + row * 8;
  const float temperature = params[0];
  const float repetition = params[4];
  const float frequency = params[5];
  const float presence = params[6];
  const bool biased = (adjustments[row * 2] != 0) && (slot >= 0);
  const int64_t mask_row = static_cast<int64_t>(adjustments[row * 2 + 1]);
  const bool banning = mask_row >= 0;
  const bool penalizing = (repetition != 1.0f) || (frequency != 0.0f) || (presence != 0.0f);
  const float divisor = (temperature > 0.0f) ? temperature : 1.0f;

  float best_val = kNegInf;
  int32_t best_idx = vocabulary;

  if (!biased && !banning && !penalizing) {
    // Fast neutral path: vectorized 128-bit streaming reads directly from raw logits.
    // Dividing by a positive finite `divisor` preserves strict order and finite/inf/NaN class
    // except when overflow turns large finite logits into +inf; apply division only if != 1.0f.
    const bool divide = (divisor != 1.0f);
#if EVOSERVE_LOGITS_DTYPE == 0
    const bool vec_ok = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0;
    const int32_t vec_end = vec_ok ? (vocabulary & ~3) : 0;
    const float4* row4 = reinterpret_cast<const float4*>(row_logits);
    for (int32_t c4 = tid; c4 < (vec_end >> 2); c4 += kThreads) {
      const float4 v = __ldg(row4 + c4);
      const int32_t base = c4 << 2;
      float v0 = divide ? __fdiv_rn(v.x, divisor) : v.x;
      float v1 = divide ? __fdiv_rn(v.y, divisor) : v.y;
      float v2 = divide ? __fdiv_rn(v.z, divisor) : v.z;
      float v3 = divide ? __fdiv_rn(v.w, divisor) : v.w;
      update_best(v0, base + 0, best_val, best_idx);
      update_best(v1, base + 1, best_val, best_idx);
      update_best(v2, base + 2, best_val, best_idx);
      update_best(v3, base + 3, best_val, best_idx);
    }
    for (int32_t c = vec_end + tid; c < vocabulary; c += kThreads) {
      float v = __ldg(row_logits + c);
      if (divide) v = __fdiv_rn(v, divisor);
      update_best(v, c, best_val, best_idx);
    }
#else
    const bool vec_ok = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0;
    const int32_t vec_end = vec_ok ? (vocabulary & ~7) : 0;
    const uint4* row8 = reinterpret_cast<const uint4*>(row_logits);
    for (int32_t c8 = tid; c8 < (vec_end >> 3); c8 += kThreads) {
      const uint4 raw = __ldg(row8 + c8);
      const LogitT* vals = reinterpret_cast<const LogitT*>(&raw);
      const int32_t base = c8 << 3;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float v = to_f32(vals[i]);
        if (divide) v = __fdiv_rn(v, divisor);
        update_best(v, base + i, best_val, best_idx);
      }
    }
    for (int32_t c = vec_end + tid; c < vocabulary; c += kThreads) {
      float v = to_f32(__ldg(row_logits + c));
      if (divide) v = __fdiv_rn(v, divisor);
      update_best(v, c, best_val, best_idx);
    }
#endif
  } else {
    // Full shaping path: bias -> ban -> counts + extras -> penalties -> temperature.
    const int64_t words = (vocab64 + 31) >> 5;
    const float* row_bias = biased ? (bias + slot * vocab64) : nullptr;
    const int32_t* row_bans = banning ? (bans + mask_row * words) : nullptr;
    const int32_t* row_counts = (penalizing && slot >= 0) ? (counts + slot * vocab64) : nullptr;
    int32_t extra_ids[EVOSERVE_EXTRAS > 0 ? EVOSERVE_EXTRAS : 1];
    #pragma unroll
    for (int e = 0; e < EVOSERVE_EXTRAS; ++e) {
      extra_ids[e] = extras[row * EVOSERVE_EXTRAS + e];
    }
    // The proposed tokens on the row's path to its row's root, -1 past the path: a path is at most
    // the row's tokens long.
    constexpr int kHistory = EVOSERVE_HISTORY > 1 ? EVOSERVE_HISTORY - 1 : 1;
    int32_t history_tokens[kHistory];
    #pragma unroll
    for (int h = 0; h < kHistory; ++h) {
      history_tokens[h] = -1;
    }
    if (EVOSERVE_HISTORY > 1) {
      const int64_t first = row - row % EVOSERVE_HISTORY;
      int64_t at = row - first;
      #pragma unroll
      for (int h = 0; h < kHistory; ++h) {
        const int32_t parent = (at > 0) ? history_parents[first + at] : -1;
        if (parent < 0) {
          break;
        }
        history_tokens[h] = history_ids[first + at];
        at = parent;
      }
    }

    for (int32_t c = tid; c < vocabulary; c += kThreads) {
      float current = to_f32(__ldg(row_logits + c));
      if (biased) {
        current = __fadd_rn(current, __ldg(row_bias + c));
      }
      if (banning) {
        const uint32_t word = static_cast<uint32_t>(__ldg(row_bans + (c >> 5)));
        if (((word >> (c & 31)) & 1u) != 0u) {
          current = kNegInf;
        }
      }
      if (penalizing) {
        float cnt = (row_counts != nullptr) ? static_cast<float>(__ldg(row_counts + c)) : 0.0f;
        #pragma unroll
        for (int e = 0; e < EVOSERVE_EXTRAS; ++e) {
          if (c == extra_ids[e]) {
            cnt += 1.0f;
          }
        }
        #pragma unroll
        for (int h = 0; h < kHistory; ++h) {
          if (c == history_tokens[h]) {
            cnt += 1.0f;
          }
        }
        if (cnt > 0.0f && current != kNegInf) {
          const float repeated =
              (current > 0.0f) ? __fdiv_rn(current, repetition) : __fmul_rn(current, repetition);
          current = __fsub_rn(__fsub_rn(repeated, __fmul_rn(frequency, cnt)), presence);
        }
      }
      if (divisor != 1.0f) {
        current = __fdiv_rn(current, divisor);
      }
      update_best(current, c, best_val, best_idx);
    }
  }

  // CTA-wide reduction across warps.
  warp_reduce_best(best_val, best_idx);

  __shared__ float s_val[EVOSERVE_WARPS];
  __shared__ int32_t s_idx[EVOSERVE_WARPS];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
    s_val[warp] = best_val;
    s_idx[warp] = best_idx;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < EVOSERVE_WARPS) ? s_val[lane] : kNegInf;
    int32_t i = (lane < EVOSERVE_WARPS) ? s_idx[lane] : vocabulary;
    warp_reduce_best(v, i);
    if (lane == 0) {
      out[row] = (v > kNegInf) ? i : vocabulary;
    }
  }
}
