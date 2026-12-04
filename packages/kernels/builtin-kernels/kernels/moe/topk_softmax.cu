// SPDX-License-Identifier: Apache-2.0

// Expert routing: softmax over each token's router scores, the top-k experts and
// optional renormalization.
//
// The operator `topk_softmax` documents the arithmetic, and the numbers are the
// ones HLSE's tensor composition defined. One warp owns one token and
// reproduces that composition's FP32 arithmetic order:
//
// - softmax as PyTorch's warp softmax evaluates a row: lane l holds scores
//   l + 32 * i, the maximum and the sum of expf(score - max) reduce by xor
//   butterflies, and each probability is exp / sum;
// - the k largest probabilities in descending order, equal ones in ascending
//   expert order, by repeated warp arg-max;
// - their sum by the xor butterfly over k lanes that PyTorch's row sum of a
//   [tokens, k] tensor uses, clamped below by FLT_EPSILON, divides them;
// - a route's expert is written as the slot the logical-to-physical map names,
//   when there is a map. The selection above is over logical ids, so the picks
//   and the order of equal scores do not depend on where the experts lie;
// - with an expert load, each route of a live token (a row below the live
//   count, every row without one) adds one to its logical expert's 64-bit
//   counter, so the counters hold the tokens each expert took however the
//   experts are laid out.
//
// Launches synchronize nothing, so CUDA graphs capture them.
//
// The module is a cubin: the kernel's constants define the expert count
// (`HLSE_EXPERTS`) and top-k width (`HLSE_TOP`), from which the kernel
// derives the scores' per-lane iteration count (the expert count in whole
// warps) and the butterfly width (the top-k width rounded up to a power of
// two), and the warps of a block (`HLSE_WARPS`), so the kernel reads its
// arguments in the launch's order and nothing else. A block of
// `HLSE_WARPS` warps routes as many tokens, which is the grid the launch
// computes.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdint>

#if !defined(HLSE_EXPERTS) || !defined(HLSE_TOP) || !defined(HLSE_WARPS)
#error "the kernel's constants define HLSE_EXPERTS, HLSE_TOP and HLSE_WARPS"
#endif

namespace {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = HLSE_WARPS;

/// The smallest power of two at or above `top`: the width of the butterfly
/// that sums `top` picks.
constexpr int butterfly(int top) {
  int width = 1;
  while (width < top) width *= 2;
  return width;
}

/// The scores a lane traverses: the expert count in whole warps.
constexpr int kIterations = (HLSE_EXPERTS + kWarp - 1) / kWarp;
constexpr int kTop = butterfly(HLSE_TOP);

/// The 512-byte warp reads (32 lanes x 16 bytes) of a row's scores that the
/// vectorized paths take: one for 256 experts, two for 512, and none for any
/// other expert count, whose rows are read lane by lane.
constexpr int kVecChunks = (HLSE_EXPERTS == 256 && kIterations == 8)
                               ? 1
                               : ((HLSE_EXPERTS == 512 && kIterations == 16) ? 2 : 0);

/// The extent of a vectorized path's register array of `count` entries. The
/// kernel is no template, so `if constexpr` discards neither of its branches:
/// a vectorized path compiles for every expert count, also where it never
/// runs (`kVecChunks == 0`, `count == 0`), and an array of no entries is
/// ill-formed in device code.
__host__ __device__ constexpr int extent(int count) { return count > 0 ? count : 1; }

// Storage kinds of the scores.
constexpr int kFloat = 0;
constexpr int kBFloat16 = 1;
constexpr int kHalf = 2;

__device__ __forceinline__ float load_value(const void* data, int kind, int64_t index) {
  if (kind == kFloat) return static_cast<const float*>(data)[index];
  if (kind == kHalf) return __half2float(static_cast<const __half*>(data)[index]);
  return __bfloat162float(static_cast<const __nv_bfloat16*>(data)[index]);
}

/// Maps raw BF16 bits to an order-preserving unsigned 16-bit key (canonicalizing `-0.0` to `+0.0`
/// and mapping NaN to `0` below `-inf`) for single-instruction `redux.sync.max.u32` argmax.
__device__ __forceinline__ uint16_t bf16_to_ordered_u16(uint16_t raw) {
  if ((raw & 0x7fffu) > 0x7f80u) return 0u;
  if (raw == 0x8000u) raw = 0x0000u;
  return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw ^ 0x8000u);
}

__device__ __forceinline__ float ordered_u16_to_f32(uint16_t ord) {
  const uint16_t raw =
      (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u) : static_cast<uint16_t>(~ord);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
}


/// Maps IEEE-754 FP32 bits to an order-preserving unsigned 32-bit key (`0u` reserved for NaN /
/// taken slots; `-0.0` canonicalized to `+0.0`; finite and `±inf` strictly ordered in `>= 1u`).
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float x) {
  uint32_t raw = __float_as_uint(x);
  if ((raw & 0x7fffffffu) > 0x7f800000u) return 0u;  // NaN
  if (raw == 0x80000000u) raw = 0x00000000u;         // -0.0 -> +0.0
  return (raw & 0x80000000u) ? ~raw : (raw ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t ord) {
  const uint32_t raw = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
  return __uint_as_float(raw);
}

}  // namespace

// The arguments are the operator's packed launch parameters: the scores, their
// storage kind, the row stride in elements, the token count, the expert count,
// the top-k width, the renormalize flag, the two outputs, the logical-to-physical
// expert map (null for none), the count of live token rows (null: every row is
// live) and the expert load the live rows' routes add into (null for none).
extern "C" __global__ void hlse_topk_softmax(const void* scores, int score_kind,
                                                 int64_t row_stride, int rows, int experts,
                                                 int top, int renormalize, int32_t* ids,
                                                 float* weights, const int32_t* map,
                                                 const int32_t* live,
                                                 unsigned long long* load) {
  // `experts` and `top` arrive as launch arguments while the iteration count and
  // the butterfly width are compiled into this cubin. A call arriving with a
  // different expert count would reduce over part of the row and write
  // valid-looking ids; a wider top-k would read past the pick arrays. A cubin
  // has no error channel, so a mismatch traps and fails the launch loudly
  // rather than routing wrongly for the rest of the process's life.
  if (experts != HLSE_EXPERTS || top > HLSE_TOP) {
    __trap();
  }

  const int row = blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  if (row >= rows) return;  // uniform per warp

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  // When `renormalize != 0`, the full-row softmax normalizer `Z = sum_i exp(x_i - m)` cancels
  // algebraically out of `p_j / sum_{k in top} p_k`: top-k selection on raw logits `x_i` is
  // order-identical, so we avoid 256-way `expf` and evaluate `expf` only on the `top` picks.
  // Each lane captures only its own pick (`lane == j`) into scalar registers, avoiding any
  // dynamic array indexing or local-memory spills.
  //
  // The picks run as a rolled loop (`#pragma unroll 1`), the scores' registers unrolled inside
  // it. A launch is one warp a token, so a step of a few tokens runs this code on a few warps of
  // as many SMs, each fetching it once, cold behind the step's larger kernels: the instruction
  // fetch of a pick loop unrolled `kTop` times (about 2,500 instructions, 40 KB) is the kernel's
  // latency, where the rolled loop fetches one pick's body.
  if (renormalize) {
    float top_max = -INFINITY;
    float my_raw = 0.f;
    int my_expert = 0;

    const int64_t row_off = static_cast<int64_t>(row) * row_stride;
    const bool vec_bf16 = (kVecChunks > 0) && (score_kind == kBFloat16) && ((row_stride & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(scores) & 15) == 0);
    const bool vec_f32 = (kVecChunks > 0) && (score_kind == kFloat) && ((row_stride & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(scores) & 15) == 0);
    if (vec_f32) {
      if constexpr (kVecChunks > 0) {
        // Coalesced `float4` loads (`32 x 16B = 512B` per chunk) + two hardware `redux.sync`
        // instructions per pick (`max` on order-preserving FP32 key, `min` on expert index for
        // exact ascending-expert tie-breaking), bit-identical to the scalar path with zero spills.
        constexpr int kF4Chunks = kVecChunks * 2;
        constexpr int kF4Count = kF4Chunks * 4;
        const float4* row_f4 =
            reinterpret_cast<const float4*>(static_cast<const float*>(scores) + row_off);
        uint32_t ord[extent(kF4Count)];
#pragma unroll
        for (int chunk = 0; chunk < kF4Chunks; ++chunk) {
          const float4 raw = row_f4[chunk * kWarp + lane];
          ord[chunk * 4 + 0] = f32_to_ordered_u32(raw.x);
          ord[chunk * 4 + 1] = f32_to_ordered_u32(raw.y);
          ord[chunk * 4 + 2] = f32_to_ordered_u32(raw.z);
          ord[chunk * 4 + 3] = f32_to_ordered_u32(raw.w);
        }
#pragma unroll 1
        for (int j = 0; j < top; ++j) {
          uint32_t local_best = 0u;
          uint32_t local_exp = 0xffffffffu;
          int local_slot = -1;
#pragma unroll
          for (int chunk = 0; chunk < kF4Chunks; ++chunk) {
            const uint32_t base_e = static_cast<uint32_t>(chunk * 128 + lane * 4);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              const uint32_t k = ord[chunk * 4 + sub];
              if (k > local_best) {
                local_best = k;
                local_exp = base_e + static_cast<uint32_t>(sub);
                local_slot = chunk * 4 + sub;
              }
            }
          }
          uint32_t winner = local_best;
#if __CUDA_ARCH__ >= 800
          asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(winner) : "r"(local_best));
#else
#pragma unroll
          for (int offset = kWarp / 2; offset > 0; offset /= 2) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, winner, offset);
            winner = other > winner ? other : winner;
          }
#endif
          float pick_val = -INFINITY;
          int pick_expert = INT_MAX;
          if (winner != 0u) {
            const uint32_t cand_exp = (local_best == winner) ? local_exp : 0xffffffffu;
            uint32_t win_exp = cand_exp;
#if __CUDA_ARCH__ >= 800
            asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(win_exp) : "r"(cand_exp));
#else
#pragma unroll
            for (int offset = kWarp / 2; offset > 0; offset /= 2) {
              const uint32_t other = __shfl_xor_sync(0xffffffffu, win_exp, offset);
              win_exp = other < win_exp ? other : win_exp;
            }
#endif
            pick_val = ordered_u32_to_f32(winner);
            pick_expert = static_cast<int>(win_exp);
            if (local_best == winner && local_exp == win_exp && local_slot >= 0) {
#pragma unroll
              for (int s = 0; s < kF4Count; ++s) {
                if (s == local_slot) ord[s] = 0u;
              }
            }
          }
          if (j == 0) {
            top_max = pick_val;
          }
          if (lane == j) {
            my_raw = pick_val;
            my_expert = pick_expert;
          }
        }
      }
    } else if (vec_bf16) {
      if constexpr (kVecChunks > 0) {
        // Pack `(ordered_bf16 << 16) | (0xffff - expert)` into one `uint32_t` so ties break by
        // ascending expert id and each warp argmax executes in one `redux.sync.max.u32`
        // instruction. Each chunk loads one coalesced 512-byte warp transaction (`32 x uint4`).
        constexpr int kVecCount = kVecChunks * 8;
        const uint4* row_u4 =
            reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(scores) + row_off);
        uint32_t packed[extent(kVecCount)];
#pragma unroll
        for (int chunk = 0; chunk < kVecChunks; ++chunk) {
          const uint4 raw = row_u4[chunk * kWarp + lane];
          const uint16_t* raw16 = reinterpret_cast<const uint16_t*>(&raw);
          const int base = chunk * 256 + lane * 8;
#pragma unroll
          for (int it = 0; it < 8; ++it) {
            const uint16_t ord = bf16_to_ordered_u16(raw16[it]);
            packed[chunk * 8 + it] =
                (ord == 0u) ? 0u
                            : ((static_cast<uint32_t>(ord) << 16) |
                               static_cast<uint32_t>(0xffffu - static_cast<uint32_t>(base + it)));
          }
        }
#pragma unroll 1
        for (int j = 0; j < top; ++j) {
          uint32_t local_best = 0u;
#pragma unroll
          for (int it = 0; it < kVecCount; ++it) {
            local_best = packed[it] > local_best ? packed[it] : local_best;
          }
          uint32_t winner = local_best;
#if __CUDA_ARCH__ >= 800
          asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(winner) : "r"(local_best));
#else
#pragma unroll
          for (int offset = kWarp / 2; offset > 0; offset /= 2) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, winner, offset);
            winner = other > winner ? other : winner;
          }
#endif
          float pick_val = -INFINITY;
          int pick_expert = INT_MAX;
          if (winner != 0u) {
            pick_val = ordered_u16_to_f32(static_cast<uint16_t>(winner >> 16));
            pick_expert = static_cast<int>(0xffffu - (winner & 0xffffu));
            // A key holds its expert id, so at most one entry of one lane equals the winner.
#pragma unroll
            for (int it = 0; it < kVecCount; ++it) {
              packed[it] = packed[it] == winner ? 0u : packed[it];
            }
          }
          if (j == 0) {
            top_max = pick_val;
          }
          if (lane == j) {
            my_raw = pick_val;
            my_expert = pick_expert;
          }
        }
      }
    } else {
      float values[kIterations];
#pragma unroll
      for (int it = 0; it < kIterations; ++it) {
        const int expert = lane + it * kWarp;
        values[it] = expert < experts ? load_value(scores, score_kind, row_off + expert) : -INFINITY;
      }
      unsigned taken = 0u;
#pragma unroll 1
      for (int j = 0; j < top; ++j) {
        float best = -INFINITY;
        int best_expert = INT_MAX;
        int best_it = -1;
#pragma unroll
        for (int it = 0; it < kIterations; ++it) {
          const int expert = lane + it * kWarp;
          if (expert < experts && !(taken >> it & 1u)) {
            const float v = values[it];
            if (v > best || (v == best && expert < best_expert)) {
              best = v;
              best_expert = expert;
              best_it = it;
            }
          }
        }
#pragma unroll
        for (int offset = kWarp / 2; offset > 0; offset /= 2) {
          const float other = __shfl_xor_sync(0xffffffffu, best, offset);
          const int other_expert = __shfl_xor_sync(0xffffffffu, best_expert, offset);
          if (other > best || (other == best && other_expert < best_expert)) {
            best = other;
            best_expert = other_expert;
          }
        }
        if (j == 0) {
          top_max = best;
        }
        if (lane == j) {
          my_raw = best;
          my_expert = best_expert;
        }
        if (best_it >= 0 && (lane + best_it * kWarp) == best_expert) {
          taken |= 1u << best_it;
        }
      }
    }

    // Each lane in `0..kTop-1` evaluates `expf` once for its own pick and sums across `kTop`
    // lanes via the exact butterfly reduction (`lane ^ offset`).
    const bool max_finite = isfinite(top_max);
    float my_val = 0.f;
    if (lane < top) {
      const bool pick_valid = max_finite && (my_expert < experts) && isfinite(my_raw);
      my_val = pick_valid ? expf(my_raw - top_max) : -1.f;
    }
    float sum = (lane < kTop) ? my_val : 0.f;
#pragma unroll
    for (int offset = kTop / 2; offset > 0; offset /= 2) {
      sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane < top) {
      const float total = sum < FLT_EPSILON ? FLT_EPSILON : sum;
      const float weight = my_val / total;
      const bool named = my_expert >= 0 && my_expert < experts;
      const bool mapped = map != nullptr && named;
      ids[static_cast<int64_t>(row) * top + lane] = mapped ? map[my_expert] : my_expert;
      weights[static_cast<int64_t>(row) * top + lane] = weight;
    }
    __syncwarp();
    // Release downstream MoE routing/GEMM once `ids` and `weights` are written, overlapping the
    // optional expert-load counter atomics via Blackwell PDL.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    if (lane < top && load != nullptr && (live == nullptr || row < live[0])) {
      if (my_expert >= 0 && my_expert < experts) {
        atomicAdd(load + my_expert, 1ull);
      }
    }
    return;
  }

  float top_value[kTop];
  int top_expert[kTop];

  // Scores past the expert count are -inf, as PyTorch pads a row.
  float values[kIterations];
#pragma unroll
  for (int it = 0; it < kIterations; ++it) {
    const int expert = lane + it * kWarp;
    values[it] = expert < experts
                     ? load_value(scores, score_kind, static_cast<int64_t>(row) * row_stride + expert)
                     : -INFINITY;
  }

  float maximum = values[0];
#pragma unroll
  for (int it = 0; it < kIterations; ++it) maximum = maximum > values[it] ? maximum : values[it];
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    const float other = __shfl_xor_sync(0xffffffffu, maximum, offset);
    maximum = maximum < other ? other : maximum;
  }
  float sum = 0.f;
#pragma unroll
  for (int it = 0; it < kIterations; ++it) {
    values[it] = expf(values[it] - maximum);
    sum += values[it];
  }
#pragma unroll
  for (int offset = kWarp / 2; offset > 0; offset /= 2) {
    sum = sum + __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  const float inv_sum = 1.0f / sum;
#pragma unroll
  for (int it = 0; it < kIterations; ++it) values[it] = values[it] * inv_sum;

  // Top-k by repeated warp arg-max; every lane ends with all k picks, in
  // descending order with equal values in ascending expert order.
  unsigned taken = 0u;
#pragma unroll
  for (int j = 0; j < kTop; ++j) {
    if (j >= top) {
      top_value[j] = 0.f;
      top_expert[j] = 0;
      continue;
    }
    float best = -1.f;
    int best_expert = INT_MAX;
#pragma unroll
    for (int it = 0; it < kIterations; ++it) {
      const int expert = lane + it * kWarp;
      if (expert < experts && !(taken >> it & 1u) && values[it] > best) {
        best = values[it];
        best_expert = expert;
      }
    }
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
      const float other = __shfl_xor_sync(0xffffffffu, best, offset);
      const int other_expert = __shfl_xor_sync(0xffffffffu, best_expert, offset);
      if (other > best || (other == best && other_expert < best_expert)) {
        best = other;
        best_expert = other_expert;
      }
    }
    top_value[j] = best;
    top_expert[j] = best_expert;
    if (best_expert % kWarp == lane) taken |= 1u << (best_expert / kWarp);
  }

  // Lane j of the first k lanes stores pick j.
  if (lane >= top) return;
  float weight = 0.f;
  int expert = 0;
#pragma unroll
  for (int j = 0; j < kTop; ++j) {
    if (j == lane) {
      weight = top_value[j];
      expert = top_expert[j];
    }
  }
  if (renormalize) {
    // The butterfly over k lanes: at each step lane j adds lane j ^ offset.
    float partial[kTop];
#pragma unroll
    for (int j = 0; j < kTop; ++j) partial[j] = top_value[j];
#pragma unroll
    for (int offset = kTop / 2; offset > 0; offset /= 2) {
      float next[kTop];
#pragma unroll
      for (int j = 0; j < kTop; ++j) next[j] = partial[j] + partial[j ^ offset];
#pragma unroll
      for (int j = 0; j < kTop; ++j) partial[j] = next[j];
    }
    const float total = partial[0] < FLT_EPSILON ? FLT_EPSILON : partial[0];
    weight = weight / total;
  }
  // A padding row of a captured bucket holds no scores: its picks may name no
  // expert, and `moe_sort` drops such an id. The map is read for real ids alone.
  const bool named = expert >= 0 && expert < experts;
  const bool mapped = map != nullptr && named;
  ids[static_cast<int64_t>(row) * top + lane] = mapped ? map[expert] : expert;
  weights[static_cast<int64_t>(row) * top + lane] = weight;

  // The load counts the routes of the batch's own tokens: a captured bucket's
  // rows past the live count route nothing a forward keeps. The counter is the
  // logical expert's, read before the map, and the device-wide atomic keeps
  // every warp's and every replay's additions.
  if (load != nullptr && named && (live == nullptr || row < live[0])) {
    atomicAdd(load + expert, 1ull);
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
