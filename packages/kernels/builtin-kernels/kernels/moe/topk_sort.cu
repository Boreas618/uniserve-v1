// SPDX-License-Identifier: Apache-2.0
//
// Fused `topk_softmax` + `sort_routing` 8-CTA Blackwell/Hopper cluster PDL CUDA kernel for BF16
// MoE batches (`tokens <= 256`, `experts == 256`, `top == 8`, `renormalize == true`).
//
// Launches a portable 8-CTA thread-block cluster (`Grid::linear(8)`) across 8 SMs, leaving the
// rest of the GPU free for the overlapped shared-expert MMA on the side stream:
//
// - Each CTA owns a contiguous slice of `kCtaTok <= 32` tokens (`4/8/16/32` for `M <= 32/64/128/256`)
//   with 1 token per warp (1 pass across `8/8/16/32` warps/CTA), so every expert's presence in a
//   CTA fits in a single `uint32_t` bitmask (`1 KiB` smem).
// - Phase 1 runs warp-parallel `redux.sync.max.u32` top-8 selection + exact IEEE FP32 `expf`
//   renormalization (bit-identical to `topk_softmax.cu`), writing `weights` and updating local
//   `expert_mask` bitmasks without materializing an intermediate `ids` tensor in HBM.
// - After one hardware `barrier.cluster`, Phase 2 reads peer CTAs' `expert_mask` directly via
//   DSMEM (`mapa.shared::cluster` + `ld.shared::cluster`), computing each expert's global count,
//   each CTA's exclusive route prefix `cta_base`, and the 256-expert tile prefix scan in 8 warps.
// - Phase 3 overlaps `barrier.cluster.arrive` with 8-way parallel tile metadata emission, `-1`
//   padding writes, and single-shot `__popc` scatter in ascending expanded-route order.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cstdint>

namespace {

constexpr int kCluster = 8;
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

__device__ __forceinline__ uint32_t cluster_rank() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
#else
  return blockIdx.x;
#endif
}

__device__ __forceinline__ void cluster_barrier_arrive() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void cluster_barrier_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t ld_dsmem_u32(
    const uint32_t* local_smem_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(local_smem_ptr));
  uint32_t remote_addr;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
               : "=r"(remote_addr)
               : "r"(local_addr), "r"(peer_rank));
  uint32_t val;
  asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(val) : "r"(remote_addr));
  return val;
#else
  return *local_smem_ptr;
#endif
}

// `scores`, `map` and `live` are read after `griddepcontrol.wait` with ordinary coherent loads, so
// they are not `__restrict__`: the compiler would otherwise turn their reads into read-only-path
// (`ld.global.nc`) loads, which may be served from a non-coherent line fetched before the
// predecessor's writes and which `ptxas` may move above the wait.
template <int kWarps, int kCtaTok>
__device__ __forceinline__ void topk_sort_cluster_bf16_impl(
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
  static_assert(kCtaTok <= 32, "Each CTA slice must fit in one uint32_t expert bitmask");
  static_assert(kWarps >= 8 && kWarps >= kCtaTok, "Need >=8 warps for 256-expert scan and 1 pass");

  if (tokens > kCluster * kCtaTok || local_experts <= 0 || local_experts > kExperts ||
      tile_tokens <= 0) {
    __trap();
  }

  __shared__ uint32_t expert_mask[kExperts];
  __shared__ int32_t starts[kExperts];
  __shared__ int32_t cta_base[kExperts];
  __shared__ int32_t total_counts[kExperts];
  __shared__ int32_t warp_tile_sums[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const uint32_t c_rank = cluster_rank();

  // Phase 0: zero local expert bitmask in 1 store/thread while overlapping upstream GEMM via PDL.
  if (tid < kExperts) {
    expert_mask[tid] = 0u;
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

  const int32_t cta_tok_base = static_cast<int32_t>(c_rank) * kCtaTok;
  const int32_t local_tok = warp;
  const int32_t row = cta_tok_base + local_tok;
  int32_t cached_local = -2;

  // Phase 1: single-pass warp-per-token top-8 selection + exact FP32 softmax renormalization.
  if (local_tok < kCtaTok && row < tokens) {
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
      const uint32_t b0 = packed[0] > packed[1] ? packed[0] : packed[1];
      const uint32_t b1 = packed[2] > packed[3] ? packed[2] : packed[3];
      const uint32_t b2 = packed[4] > packed[5] ? packed[4] : packed[5];
      const uint32_t b3 = packed[6] > packed[7] ? packed[6] : packed[7];
      const uint32_t b01 = b0 > b1 ? b0 : b1;
      const uint32_t b23 = b2 > b3 ? b2 : b3;
      const uint32_t local_best = b01 > b23 ? b01 : b23;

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
      my_val = pick_valid ? expf(my_raw - top_max) : -1.0f;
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
        cached_local = local_ex;
        if (local_ex >= 0) {
          atomicOr(&expert_mask[local_ex], 1u << local_tok);
        }
        if (load != nullptr && named) {
          atomicAdd(load + my_expert, 1ull);
        }
      }
    }
  }

  // Publish every CTA's local `expert_mask[0..255]` across the cluster via DSMEM.
  cluster_barrier_arrive();
  cluster_barrier_wait();

  // Phase 2: first 256 threads read all 8 peer bitmasks via DSMEM, compute per-expert totals and
  // this CTA's exclusive route prefix `cta_base`, and run the 8-warp tile prefix scan.
  int32_t my_in_warp_start = 0;
  if (tid < kExperts) {
    const int32_t ex = tid;
    int32_t my_total = 0;
    int32_t my_prior = 0;
    if (ex < local_experts) {
#pragma unroll
      for (uint32_t peer = 0; peer < static_cast<uint32_t>(kCluster); ++peer) {
        const uint32_t m =
            (peer == c_rank) ? expert_mask[ex] : ld_dsmem_u32(&expert_mask[ex], peer);
        const int32_t c = __popc(m);
        if (peer < c_rank) {
          my_prior += c;
        }
        my_total += c;
      }
      cta_base[ex] = my_prior;
      total_counts[ex] = my_total;
    }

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
  // All DSMEM reads from peer CTAs are complete; arrive non-blockingly so Phase 3 HBM writes
  // overlap any peer finishing Phase 2 before the exit wait.
  cluster_barrier_arrive();

  if (tid < kExperts) {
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
    if (c_rank == 0 && tid == 7) {
      total_padded_tokens[0] = winc * tile_tokens;
      num_non_exiting_tiles[0] = winc;
    }
    if (tid < local_experts) {
      starts[tid] = warp_base + my_in_warp_start;
    }
  }
  __syncthreads();

  // Phase 3a: 8-way parallel emission of `tile_to_expert`, `tile_to_limit`, and `-1` padding.
  constexpr int32_t kExpPerCta = kExperts / kCluster;
  const int32_t exp_start = static_cast<int32_t>(c_rank) * kExpPerCta;
  const int32_t exp_end =
      (exp_start + kExpPerCta < local_experts) ? (exp_start + kExpPerCta) : local_experts;
  for (int32_t expert = exp_start + warp; expert < exp_end; expert += kWarps) {
    const int32_t count = total_counts[expert];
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

  // Phase 3b: 8-way parallel route scatter in ascending expanded-route order (disjoint from 3a).
  if (lane < kTop && local_tok < kCtaTok && row < tokens) {
    const int32_t route = row * kTop + lane;
    if (cached_local >= 0) {
      const uint32_t below_mask = (1u << local_tok) - 1u;
      const int32_t rank = cta_base[cached_local] + __popc(expert_mask[cached_local] & below_mask);
      const int32_t dst_row = starts[cached_local] * tile_tokens + rank;
      expanded_to_permuted[route] = dst_row;
      permuted_to_expanded[dst_row] = route;
      permuted_to_token[dst_row] = row;
    } else {
      expanded_to_permuted[route] = cached_local;
    }
  }

  cluster_barrier_wait();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

}  // namespace

#define DEFINE_TOPK_SORT_CLUSTER(NAME, WARPS, CTA_TOK)                                           \
  extern "C" __global__ void __launch_bounds__((WARPS) * 32) __cluster_dims__(kCluster, 1, 1)    \
      NAME(const __nv_bfloat16* scores, const int32_t* map, const int32_t* live,                 \
           unsigned long long* __restrict__ load,                                                 \
           float* __restrict__ weights, int32_t* __restrict__ tile_to_expert,                    \
           int32_t* __restrict__ tile_to_limit, int32_t* __restrict__ expanded_to_permuted,      \
           int32_t* __restrict__ permuted_to_expanded, int32_t* __restrict__ permuted_to_token,  \
           int32_t* __restrict__ total_padded_tokens,                                            \
           int32_t* __restrict__ num_non_exiting_tiles, int64_t row_stride, int32_t tokens,      \
           int32_t local_experts, int32_t local_offset, int32_t tile_tokens) {                   \
    topk_sort_cluster_bf16_impl<WARPS, CTA_TOK>(                                                 \
        scores, map, live, load, weights, tile_to_expert, tile_to_limit, expanded_to_permuted,   \
        permuted_to_expanded, permuted_to_token, total_padded_tokens, num_non_exiting_tiles,     \
        row_stride, tokens, local_experts, local_offset, tile_tokens);                           \
  }

// Grid: `(8, 1, 1)`, Cluster: `(8, 1, 1)`, `pdl = True`.
DEFINE_TOPK_SORT_CLUSTER(evoserve_topk_sort_32_bf16, 8, 4)
DEFINE_TOPK_SORT_CLUSTER(evoserve_topk_sort_64_bf16, 8, 8)
DEFINE_TOPK_SORT_CLUSTER(evoserve_topk_sort_128_bf16, 16, 16)
DEFINE_TOPK_SORT_CLUSTER(evoserve_topk_sort_256_bf16, 32, 32)
