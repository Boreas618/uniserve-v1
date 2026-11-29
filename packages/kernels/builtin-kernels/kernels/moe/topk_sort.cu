// SPDX-License-Identifier: Apache-2.0
//
// Fused `topk_softmax` + `sort_routing` single-CTA PDL CUDA kernel for BF16 MoE batches
// (`tokens <= 64`, `experts == 256`, `top == 8`, `renormalize == true`).
//
// Launches 32 warps (1024 threads) so each warp handles up to 2 tokens (`tokens <= 32` runs a
// single pass with zero extra work; `tokens <= 64` runs 2 passes): eliminates the intermediate
// `[tokens, top]` HBM write/read of expert ids, avoids launching a multi-CTA router that would
// compete for SMs with overlapped shared-expert MMA, and preserves bit-identical weights and
// ascending expanded-route order via single-cycle `__popc` bitmasks.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdint>

namespace {

constexpr int kWarps = 32;
constexpr int kExperts = 256;
constexpr int kTop = 8;
constexpr unsigned kAll = 0xffffffffu;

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

__device__ __forceinline__ int32_t tiles_of(int32_t count, int32_t tile_tokens) {
  return (count + tile_tokens - 1) / tile_tokens;
}

}  // namespace

// `scores`, `map` and `live` are read after `griddepcontrol.wait` with ordinary coherent loads, so
// they are not `__restrict__`: the compiler would otherwise turn their reads into read-only-path
// (`ld.global.nc`) loads, which may be served from a non-coherent line fetched before the
// predecessor's writes and which `ptxas` may move above the wait.
template <int kMaxWords>
__device__ __forceinline__ void topk_sort_bf16_impl(
    const __nv_bfloat16* scores,
    const int32_t* map,
    const int32_t* live,
    unsigned long long* __restrict__ load,
    float* __restrict__ weights,
    int32_t* __restrict__ tile_to_expert,
    int32_t* __restrict__ tile_to_limit,
    int32_t* __restrict__ expanded_to_permuted,
    int32_t* __restrict__ permuted_to_expanded,
    int32_t* __restrict__ permuted_to_token,
    int32_t* __restrict__ total_padded_tokens,
    int32_t* __restrict__ num_non_exiting_tiles,
    int64_t row_stride,
    int32_t tokens,
    int32_t local_experts,
    int32_t local_offset,
    int32_t tile_tokens) {
  static_assert(kMaxWords == 1 || kMaxWords == 2, "kMaxWords must be 1 or 2");
  if (tokens > kWarps * kMaxWords || local_experts <= 0 || local_experts > kExperts ||
      tile_tokens <= 0) {
    __trap();
  }

  // Each expert's presence across up to `32 * kMaxWords` tokens fits in `kMaxWords` `uint32_t`
  // bitmasks (`1` or `2 KiB` smem), turning Phase 2 counts and Phase 3 ranks into single-cycle
  // `__popc` instructions with zero bank-conflicted byte loops.
  __shared__ uint32_t expert_mask[kExperts][kMaxWords];
  __shared__ int32_t starts[kExperts];
  __shared__ int32_t warp_tile_sums[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // Phase 0: zero bitmask words per expert in 1 store/thread while overlapping router GEMM.
  if constexpr (kMaxWords == 1) {
    if (tid < local_experts) {
      expert_mask[tid][0] = 0u;
    }
  } else {
    if (tid < local_experts * 2) {
      expert_mask[tid >> 1][tid & 1] = 0u;
    }
  }
  __syncthreads();

  // A dependent launch may start while earlier kernels of the step still run; the wait makes all
  // their writes visible. Before it the kernel touches only its own shared memory: the scores,
  // the expert map, the live count and every output buffer are read or written after it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

  int32_t live_tok = (live != nullptr) ? live[0] : tokens;
  if (live_tok < 0) live_tok = 0;
  if (live_tok > tokens) live_tok = tokens;

  const bool vec_aligned =
      ((row_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);
  int32_t cached_local[kMaxWords];
#pragma unroll
  for (int w_idx = 0; w_idx < kMaxWords; ++w_idx) {
    cached_local[w_idx] = -2;
  }

#pragma unroll
  for (int32_t w_idx = 0; w_idx < kMaxWords; ++w_idx) {
    const int32_t row = w_idx * kWarps + warp;
    if (row >= tokens) {
      break;
    }
    const int64_t row_off = static_cast<int64_t>(row) * row_stride;
    uint32_t packed[8];
    const int32_t base = lane * 8;
    if (vec_aligned) {
      const uint4 raw = reinterpret_cast<const uint4*>(scores + row_off)[lane];
      const uint16_t* raw16 = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const uint16_t ord = bf16_to_ordered_u16(raw16[it]);
        packed[it] = (ord == 0u)
                         ? 0u
                         : ((static_cast<uint32_t>(ord) << 16) |
                            static_cast<uint32_t>(0xffffu - static_cast<uint32_t>(base + it)));
      }
    } else {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const uint16_t r16 = *reinterpret_cast<const uint16_t*>(scores + row_off + base + it);
        const uint16_t ord = bf16_to_ordered_u16(r16);
        packed[it] = (ord == 0u)
                         ? 0u
                         : ((static_cast<uint32_t>(ord) << 16) |
                            static_cast<uint32_t>(0xffffu - static_cast<uint32_t>(base + it)));
      }
    }

    float top_max = -INFINITY;
    float my_raw = 0.0f;
    int32_t my_expert = INT_MAX;

#pragma unroll
    for (int j = 0; j < kTop; ++j) {
      uint32_t local_best = 0u;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        local_best = packed[it] > local_best ? packed[it] : local_best;
      }
      uint32_t winner = local_best;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(winner) : "r"(local_best));
#else
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_xor_sync(kAll, winner, offset);
        winner = other > winner ? other : winner;
      }
#endif
      float pick_val = -INFINITY;
      int32_t pick_expert = INT_MAX;
      if (winner != 0u) {
        pick_val = ordered_u16_to_f32(static_cast<uint16_t>(winner >> 16));
        pick_expert = static_cast<int32_t>(0xffffu - (winner & 0xffffu));
        if (local_best == winner) {
#pragma unroll
          for (int it = 0; it < 8; ++it) {
            if (packed[it] == winner) {
              packed[it] = 0u;
              break;
            }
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

    const bool max_finite = isfinite(top_max);
    float my_val = 0.0f;
    if (lane < kTop) {
      const bool pick_valid = max_finite && (my_expert < kExperts) && isfinite(my_raw);
      my_val = pick_valid ? __expf(my_raw - top_max) : -1.0f;
    }
    float sum = (lane < kTop) ? my_val : 0.0f;
#pragma unroll
    for (int offset = kTop / 2; offset > 0; offset >>= 1) {
      sum += __shfl_xor_sync(kAll, sum, offset);
    }

    if (lane < kTop) {
      const float total = sum < FLT_EPSILON ? FLT_EPSILON : sum;
      weights[static_cast<int64_t>(row) * kTop + lane] = my_val / total;

      if (row < live_tok) {
        const bool named = (my_expert >= 0 && my_expert < kExperts);
        const int32_t slot = (map != nullptr && named) ? map[my_expert] : my_expert;
        const int32_t loc = slot - local_offset;
        const int32_t local_ex = (loc >= 0 && loc < local_experts) ? loc : -1;
        cached_local[w_idx] = local_ex;
        if (local_ex >= 0) {
          atomicOr(&expert_mask[local_ex][w_idx], 1u << warp);
        }
        if (load != nullptr && named) {
          atomicAdd(load + my_expert, 1ull);
        }
      }
    }
  }
  __syncthreads();

  auto count_expert = [&](int32_t ex) -> int32_t {
    int32_t cnt = __popc(expert_mask[ex][0]);
    if constexpr (kMaxWords > 1) {
      cnt += __popc(expert_mask[ex][1]);
    }
    return cnt;
  };

  // Phase 2: single-cycle `__popc` expert totals + intra-warp tile prefix scan in warps 0..7,
  // followed by cross-warp 3-shuffle scan (zero serial token loops or byte-bank conflicts).
  int32_t my_in_warp_start = 0;
  if (warp < 8) {
    const int32_t ex = tid;
    const int32_t my_total = (ex < local_experts) ? count_expert(ex) : 0;
    const int32_t t = (ex < local_experts) ? tiles_of(my_total, tile_tokens) : 0;
    int32_t inc = t;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int32_t below = __shfl_up_sync(kAll, inc, offset);
      if (lane >= offset) {
        inc += below;
      }
    }
    if (lane == 31) {
      warp_tile_sums[warp] = inc;
    }
    my_in_warp_start = inc - t;
  }
  __syncthreads();

  if (warp < 8) {
    // Every warp 0..7 scans the 8 warp totals in registers using 3 shuffles.
    const int32_t wsum = (lane < 8) ? warp_tile_sums[lane] : 0;
    int32_t winc = wsum;
#pragma unroll
    for (int offset = 1; offset < 8; offset <<= 1) {
      const int32_t below = __shfl_up_sync(kAll, winc, offset);
      if (lane >= offset) {
        winc += below;
      }
    }
    const int32_t warp_base = __shfl_sync(kAll, winc - wsum, warp);
    if (tid == 7) {
      total_padded_tokens[0] = winc * tile_tokens;
      num_non_exiting_tiles[0] = winc;
    }
    const int32_t ex = tid;
    if (ex < local_experts) {
      starts[ex] = warp_base + my_in_warp_start;
    }
  }
  __syncthreads();

  // Emit `tile_to_expert`, `tile_to_limit`, and `-1` padding for `r >= count` concurrently with
  // direct Phase 3 scatter for `r < count` (disjoint indices; no intermediate barrier needed).
  for (int32_t expert = warp; expert < local_experts; expert += kWarps) {
    const int32_t count = count_expert(expert);
    if (count == 0) {
      continue;
    }
    const int32_t first_tile = starts[expert];
    const int32_t tiles = tiles_of(count, tile_tokens);
    const int32_t first_row = first_tile * tile_tokens;
    const int32_t end_of_rows = first_row + count;
    for (int32_t tile = lane; tile < tiles; tile += 32) {
      const int32_t end_of_tile = (first_tile + tile + 1) * tile_tokens;
      tile_to_expert[first_tile + tile] = expert;
      tile_to_limit[first_tile + tile] =
          end_of_tile < end_of_rows ? end_of_tile : end_of_rows;
    }
    const int32_t total_rows = tiles * tile_tokens;
    for (int32_t r = count + lane; r < total_rows; r += 32) {
      permuted_to_expanded[first_row + r] = -1;
      permuted_to_token[first_row + r] = -1;
    }
  }

  // Phase 3: direct single-shot scatter using 1-cycle `__popc` prefix ranks across bitmask words
  // for bit-identical ascending token order within every expert's tile span.
  if (lane < kTop) {
    const uint32_t below_mask = (1u << warp) - 1u;
#pragma unroll
    for (int32_t w_idx = 0; w_idx < kMaxWords; ++w_idx) {
      const int32_t row = w_idx * kWarps + warp;
      if (row >= tokens) {
        break;
      }
      const int32_t route = row * kTop + lane;
      const int32_t loc = cached_local[w_idx];
      if (loc >= 0) {
        int32_t rank = __popc(expert_mask[loc][w_idx] & below_mask);
#pragma unroll
        for (int32_t pw = 0; pw < w_idx; ++pw) {
          rank += __popc(expert_mask[loc][pw]);
        }
        const int32_t dst_row = starts[loc] * tile_tokens + rank;
        expanded_to_permuted[route] = dst_row;
        permuted_to_expanded[dst_row] = route;
        permuted_to_token[dst_row] = row;
      } else {
        expanded_to_permuted[route] = loc;
      }
    }
  }

  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Grid: `(1, 1, 1)`, Block: `(1024, 1, 1)` (32 warps), `pdl = True`.
extern "C" __global__ void __launch_bounds__(1024) evoserve_topk_sort_32_bf16(
    const __nv_bfloat16* scores,
    const int32_t* map,
    const int32_t* live,
    unsigned long long* __restrict__ load,
    float* __restrict__ weights,
    int32_t* __restrict__ tile_to_expert,
    int32_t* __restrict__ tile_to_limit,
    int32_t* __restrict__ expanded_to_permuted,
    int32_t* __restrict__ permuted_to_expanded,
    int32_t* __restrict__ permuted_to_token,
    int32_t* __restrict__ total_padded_tokens,
    int32_t* __restrict__ num_non_exiting_tiles,
    int64_t row_stride,
    int32_t tokens,
    int32_t local_experts,
    int32_t local_offset,
    int32_t tile_tokens) {
  topk_sort_bf16_impl<1>(
      scores, map, live, load, weights, tile_to_expert, tile_to_limit, expanded_to_permuted,
      permuted_to_expanded, permuted_to_token, total_padded_tokens, num_non_exiting_tiles,
      row_stride, tokens, local_experts, local_offset, tile_tokens);
}

extern "C" __global__ void __launch_bounds__(1024) evoserve_topk_sort_64_bf16(
    const __nv_bfloat16* scores,
    const int32_t* map,
    const int32_t* live,
    unsigned long long* __restrict__ load,
    float* __restrict__ weights,
    int32_t* __restrict__ tile_to_expert,
    int32_t* __restrict__ tile_to_limit,
    int32_t* __restrict__ expanded_to_permuted,
    int32_t* __restrict__ permuted_to_expanded,
    int32_t* __restrict__ permuted_to_token,
    int32_t* __restrict__ total_padded_tokens,
    int32_t* __restrict__ num_non_exiting_tiles,
    int64_t row_stride,
    int32_t tokens,
    int32_t local_experts,
    int32_t local_offset,
    int32_t tile_tokens) {
  topk_sort_bf16_impl<2>(
      scores, map, live, load, weights, tile_to_expert, tile_to_limit, expanded_to_permuted,
      permuted_to_expanded, permuted_to_token, total_padded_tokens, num_non_exiting_tiles,
      row_stride, tokens, local_experts, local_offset, tile_tokens);
}
