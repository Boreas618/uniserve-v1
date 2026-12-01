// SPDX-License-Identifier: Apache-2.0
//
// Derived from TensorRT-LLM's routing pipeline,
// `cpp/tensorrt_llm/kernels/moe/trtllmGen/routing/RoutingKernel.cuh`:
//
//   Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
//   Licensed under the Apache License, Version 2.0.
//
// This file is a modified version of it (NOTICE). TensorRT-LLM counts the
// routes per local expert, turns the counts into tile offsets and per-tile live
// row limits, and writes the permutation maps; so does this file, with the same
// ordering: the permuted rows of one expert in ascending expanded-route order.
//
// The entry (`entry.cpp`) validates the call; this file only launches.
//
// The sort runs once per expert layer of every step, so a decode step pays for
// it dozens of times over and its cost is its latency. One block sorts a batch of
// up to `kChunk` routes in one launch:
//
//   1. Each warp owns one contiguous slice of the routes and counts them by
//      expert: `__match_any_sync` finds the lanes that name the same expert, and
//      one of them adds the group's size to the warp's own row of counts, so no
//      atomic is needed and a slice's order is kept.
//   2. A prefix over the warps turns each warp's counts into where its slice
//      starts inside each expert, which is what keeps the routes ascending.
//   3. A scan over the experts gives every expert its first tile.
//   4. Each warp traverses its slice again and places its routes.
//
// A larger batch needs more than one block, so the same steps are split over
// three launches: `sort_count_kernel` counts each chunk, `sort_tiles_kernel` turns
// the counts into each chunk's start in each expert and writes the tile metadata,
// and `sort_place_kernel` places each chunk. The chunks' counts travel in
// `expanded_to_permuted`, at the head of the chunk's own routes: the call has no
// scratch buffer, and a block overwrites that row only after reading it.
//
// So a route outside this rank's local window has an entry in neither permuted
// map, and no reader traverses one: the combine runs after the exchange, over the
// rows a rank was sent, and the GEMMs are bounded by `tile_to_limit`.

#include <cstdint>

#include <cuda_runtime.h>

#include "sort.h"

namespace {

/// The threads of one block (32 warps so BS=64/128 route counting and placement run 2x wider).
constexpr int kThreads = 1024;
/// The warps of one block, each owning a slice of a chunk's routes.
constexpr int kWarps = kThreads / 32;
/// The routes one block sorts: what one launch serves, and a chunk of a larger batch.
/// Since `kChunk = 8192 < 65535`, every per-warp count and intra-chunk prefix sum fits in
/// `uint16_t`, while keeping 1-launch single-block sorting through BS=64 speculative verification
/// (e.g. `576 * 8 = 4608 <= 8192`) without changing `kWarps * local_experts` shared memory.
constexpr int64_t kChunk = 8192;
constexpr unsigned kAll = 0xffffffffu;

/// Waits for the grid this launch depends on. A dependent launch may start while earlier kernels
/// of the step still run, and the wait makes all their writes visible. Before it a kernel may read
/// only what no kernel of the step writes, and may write no global memory: every kernel here only
/// zeroes its own shared memory before the wait, and reads the routes, the live count and the map
/// after it.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename... Args>
cudaError_t launch_pdl_threads(void (*kernel)(Args...), int grid, int threads, size_t shared,
                               cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(static_cast<unsigned>(threads), 1, 1);
  config.dynamicSmemBytes = shared;
  config.stream = stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

template <typename... Args>
cudaError_t launch_pdl(void (*kernel)(Args...), int grid, size_t shared, cudaStream_t stream,
                       Args... args) {
  return launch_pdl_threads(kernel, grid, kThreads, shared, stream, args...);
}

/// The tiles `count` rows of one expert occupy.
__device__ __forceinline__ int32_t tiles_of(int32_t count, int32_t tile_tokens) {
  return (count + tile_tokens - 1) / tile_tokens;
}

/// The routes the batch fills.
///
/// A captured bucket is wider than the batch that fills it, so a route of a row past the batch's
/// extent belongs to no token: it is not counted into a tile, it receives no permuted row, and the
/// map states it as `-2` rather than letting a reader dereference an index that names nothing.
/// A null count states no count, and every row is live.
__device__ __forceinline__ int64_t live_routes(const evoserve_moe_sort_call& call) {
  const int64_t expanded = call.tokens * call.top;
  return call.live_tokens == nullptr ? expanded : call.live_tokens[0] * call.top;
}

/// The local expert of one route of a live row, or -1 when this rank does not hold it.
__device__ __forceinline__ int32_t local_expert_of(const evoserve_moe_sort_call& call,
                                                   int64_t route) {
  const int64_t local = static_cast<int64_t>(call.ids[route]) - call.local_offset;
  return (local >= 0 && local < call.local_experts) ? static_cast<int32_t>(local) : -1;
}

/// The slice of `[first, past)` warp `warp` owns: whole groups of 32 routes, in order.
__device__ __forceinline__ void slice_of(int64_t first, int64_t past, int warp, int64_t* start,
                                         int64_t* end) {
  const int64_t groups = (past - first + 31) / 32;
  const int64_t own = (groups + kWarps - 1) / kWarps;
  *start = first + warp * own * 32;
  *end = *start + own * 32;
  if (*end > past) {
    *end = past;
  }
}

/// Row stride of `warp_counts` in `uint16_t` elements. Adding 1 for even `local_experts <= 256`
/// makes consecutive warp rows odd-aligned in 16-bit units (eliminating 2-way shared-memory bank
/// conflicts during column prefix sums) while staying well under 48 KiB.
__host__ __device__ __forceinline__ int warp_counts_stride(int local_experts) {
  return (local_experts <= 256 && (local_experts & 1) == 0) ? (local_experts + 1) : local_experts;
}

/// Even element count of `warp_counts` so the following `int32_t` arrays stay 4-byte aligned.
__host__ __device__ __forceinline__ int warp_counts_elems(int local_experts) {
  return ((kWarps * warp_counts_stride(local_experts)) + 1) & ~1;
}

/// Zeroes `elems` `uint16_t` counters using 32-bit stores (`elems` is even).
__device__ __forceinline__ void zero_warp_counts(uint16_t* warp_counts, int elems) {
  const int total_u32 = elems >> 1;
  uint32_t* wc_u32 = reinterpret_cast<uint32_t*>(warp_counts);
  for (int index = threadIdx.x; index < total_u32; index += blockDim.x) {
    wc_u32[index] = 0u;
  }
}

/// Counts the routes of `[first, past)` into each warp's row of `warp_counts`, then turns the rows
/// into where each warp's slice starts within the chunk, and leaves the chunk's counts in `totals`.
/// When `prezeroed` is true, `warp_counts` has already been zeroed and synchronized before `pdl_wait`.
__device__ __forceinline__ void count_chunk(const evoserve_moe_sort_call& call, int64_t first,
                                            int64_t past, int64_t live, uint16_t* warp_counts,
                                            int32_t* totals, bool prezeroed = false) {
  const int local_experts = static_cast<int>(call.local_experts);
  const int stride = warp_counts_stride(local_experts);
  if (!prezeroed) {
    zero_warp_counts(warp_counts, warp_counts_elems(local_experts));
    __syncthreads();
  }

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  uint16_t* counts = warp_counts + warp * stride;
  int64_t start;
  int64_t end;
  slice_of(first, past, warp, &start, &end);
  for (int64_t base = start; base < end; base += 32) {
    const int64_t route = base + lane;
    const int32_t local = (route < end && route < live) ? local_expert_of(call, route) : -1;
    const unsigned peers = __match_any_sync(kAll, local);
    if (local >= 0 && lane == __ffs(peers) - 1) {
      counts[local] = static_cast<uint16_t>(counts[local] + __popc(peers));
    }
  }
  __syncthreads();

  for (int expert = threadIdx.x; expert < local_experts; expert += blockDim.x) {
    int32_t running = 0;
    for (int one = 0; one < kWarps; ++one) {
      uint16_t* cell = &warp_counts[one * stride + expert];
      const int32_t count = static_cast<int32_t>(*cell);
      *cell = static_cast<uint16_t>(running);
      running += count;
    }
    totals[expert] = running;
  }
  __syncthreads();
}

/// Emits `tile_to_expert`, `tile_to_limit`, and `-1` padding for each expert's final partial tile
/// from already-populated `totals` and `bases` (first tile index per expert).
__device__ __forceinline__ void emit_tiles_and_padding(const evoserve_moe_sort_call& call,
                                                       const int32_t* totals,
                                                       const int32_t* bases) {
  const int local_experts = static_cast<int>(call.local_experts);
  const int32_t tile_tokens = static_cast<int32_t>(call.tile_tokens);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;

  for (int expert = warp; expert < local_experts; expert += kWarps) {
    const int32_t count = totals[expert];
    if (count == 0) {
      continue;
    }
    const int32_t first_tile = bases[expert];
    const int32_t tiles = tiles_of(count, tile_tokens);
    const int32_t first_row = first_tile * tile_tokens;
    for (int32_t tile = lane; tile < tiles; tile += 32) {
      const int32_t end_of_tile = (first_tile + tile + 1) * tile_tokens;
      const int32_t end_of_rows = first_row + count;
      call.tile_to_expert[first_tile + tile] = expert;
      call.tile_to_limit[first_tile + tile] =
          end_of_tile < end_of_rows ? end_of_tile : end_of_rows;
    }
    // The rows of the last tile past the live ones are padding: unread by the GEMMs, and -1 so a
    // reader that traverses the tile sees no route. Use 16-byte `int4` stores for the aligned
    // bulk to cut store transactions 4x when many experts hold sparse tiles.
    const int32_t total_rows = tiles * tile_tokens;
    const int32_t pad_start = (count + 3) & ~3;
    for (int32_t row = count + lane; row < pad_start && row < total_rows; row += 32) {
      call.permuted_to_expanded[first_row + row] = -1;
      call.permuted_to_token[first_row + row] = -1;
    }
    const int32_t vec_start = pad_start >> 2;
    const int32_t vec_end = total_rows >> 2;
    if ((((reinterpret_cast<std::uintptr_t>(call.permuted_to_expanded + first_row) |
           reinterpret_cast<std::uintptr_t>(call.permuted_to_token + first_row)) &
          15u) == 0)) {
      int4* dst_exp = reinterpret_cast<int4*>(call.permuted_to_expanded + first_row);
      int4* dst_tok = reinterpret_cast<int4*>(call.permuted_to_token + first_row);
      const int4 neg1 = make_int4(-1, -1, -1, -1);
      for (int32_t v = vec_start + lane; v < vec_end; v += 32) {
        dst_exp[v] = neg1;
        dst_tok[v] = neg1;
      }
      for (int32_t row = (vec_end << 2) + lane; row < total_rows; row += 32) {
        call.permuted_to_expanded[first_row + row] = -1;
        call.permuted_to_token[first_row + row] = -1;
      }
    } else {
      for (int32_t row = pad_start + lane; row < total_rows; row += 32) {
        call.permuted_to_expanded[first_row + row] = -1;
        call.permuted_to_token[first_row + row] = -1;
      }
    }
  }
}

/// Writes each expert's first tile into `bases` from the counts in `totals`, the tile metadata, the
/// two scalars and the padding rows of each expert's last tile.
__device__ __forceinline__ void write_tiles(const evoserve_moe_sort_call& call,
                                            const int32_t* totals, int32_t* bases) {
  const int local_experts = static_cast<int>(call.local_experts);
  const int32_t tile_tokens = static_cast<int32_t>(call.tile_tokens);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  __shared__ int32_t warp_tile_sums[8];
  if (local_experts <= 256) {
    // Parallel 8-warp scan across up to 256 local experts (1 warp per 32 experts), with every
    // warp 0..7 computing its own cross-warp offset via 3 shuffles (2 barriers instead of 3).
    int32_t my_in_warp_start = 0;
    if (warp < 8) {
      const int expert = warp * 32 + lane;
      const int32_t tiles = expert < local_experts ? tiles_of(totals[expert], tile_tokens) : 0;
      int32_t inclusive = tiles;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int32_t below = __shfl_up_sync(kAll, inclusive, offset);
        if (lane >= offset) {
          inclusive += below;
        }
      }
      if (lane == 31) {
        warp_tile_sums[warp] = inclusive;
      }
      my_in_warp_start = inclusive - tiles;
    }
    __syncthreads();
    if (warp < 8) {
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
      if (threadIdx.x == 7) {
        call.total_padded_tokens[0] = winc * tile_tokens;
        call.num_non_exiting_tiles[0] = winc;
      }
      const int expert = warp * 32 + lane;
      if (expert < local_experts) {
        bases[expert] = warp_base + my_in_warp_start;
      }
    }
  } else if (warp == 0) {
    // Fallback single-warp scan for `local_experts > 256`.
    int32_t carried = 0;
    for (int first = 0; first < local_experts; first += 32) {
      const int expert = first + lane;
      const int32_t tiles = expert < local_experts ? tiles_of(totals[expert], tile_tokens) : 0;
      int32_t inclusive = tiles;
      for (int offset = 1; offset < 32; offset *= 2) {
        const int32_t below = __shfl_up_sync(kAll, inclusive, offset);
        if (lane >= offset) {
          inclusive += below;
        }
      }
      if (expert < local_experts) {
        bases[expert] = carried + inclusive - tiles;
      }
      carried += __shfl_sync(kAll, inclusive, 31);
    }
    if (lane == 0) {
      call.total_padded_tokens[0] = carried * tile_tokens;
      call.num_non_exiting_tiles[0] = carried;
    }
  }
  __syncthreads();
  emit_tiles_and_padding(call, totals, bases);
}

/// Places the routes of `[first, past)`: `warp_counts` holds where each warp's slice starts within
/// the chunk, and `starts` holds either permuted row starts (`scale = 1`) or tile starts
/// (`scale = tile_tokens`).
__device__ __forceinline__ void place_chunk(const evoserve_moe_sort_call& call, int64_t first,
                                            int64_t past, int64_t live, uint16_t* warp_counts,
                                            const int32_t* starts, int32_t start_scale = 1) {
  const int local_experts = static_cast<int>(call.local_experts);
  const int stride = warp_counts_stride(local_experts);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  uint16_t* counts = warp_counts + warp * stride;
  const unsigned below = (1u << lane) - 1u;
  const bool pow2_top = (call.top & (call.top - 1)) == 0;
  const int top_shift = pow2_top ? (__ffsll(call.top) - 1) : 0;
  int64_t start;
  int64_t end;
  slice_of(first, past, warp, &start, &end);
  for (int64_t base = start; base < end; base += 32) {
    const int64_t route = base + lane;
    const bool inside = route < end;
    const bool filled = inside && route < live;
    const int32_t local = filled ? local_expert_of(call, route) : -1;
    const unsigned peers = __match_any_sync(kAll, local);
    if (local >= 0) {
      const int32_t row =
          starts[local] * start_scale + static_cast<int32_t>(counts[local]) + __popc(peers & below);
      call.expanded_to_permuted[route] = row;
      call.permuted_to_expanded[row] = static_cast<int32_t>(route);
      call.permuted_to_token[row] = pow2_top
                                        ? static_cast<int32_t>(route >> top_shift)
                                        : static_cast<int32_t>(route / call.top);
    } else if (inside) {
      // A route this rank does not hold is stated absent here, so no caller has to pre-fill the
      // map. A route of a token row the batch does not fill is a different absence and says so.
      call.expanded_to_permuted[route] = filled ? -1 : -2;
    }
    __syncwarp();
    if (local >= 0 && lane == __ffs(peers) - 1) {
      counts[local] = static_cast<uint16_t>(counts[local] + __popc(peers));
    }
    __syncwarp();
  }
}

/// Small-batch zero-sort bitmap fast path (`expanded <= 256`, `local_experts <= 256`, covering
/// `T <= 8` with `kMaskWords = 1` (`3.1 KiB` SMEM) and `T <= 32` with `kMaskWords = 4` (`9.1 KiB`
/// SMEM) at `top = 8`): 1 CTA of 256 threads with 0 B dynamic SMEM, per-expert route bitmasks
/// (`atomicOr`), `__popcll` counts & exact ascending-route scatter — eliminates the 1024-thread
/// CTA, `16.5 KiB` histogram zeroing, 32-warp column reduction, and `__match_any_sync` passes
/// while remaining bit-identical to `sort_block_kernel`.
constexpr int kSmallThreads = 256;
constexpr int64_t kSmallMaxExperts = 256;

template <int kMaskWords>
__global__ void __launch_bounds__(kSmallThreads)
    sort_small_bitmap_kernel(evoserve_moe_sort_call call) {
  static_assert(kMaskWords == 1 || kMaskWords == 4, "bitmap words must be 1 or 4");
  __shared__ uint64_t route_mask[kSmallMaxExperts][kMaskWords];
  __shared__ int32_t starts[kSmallMaxExperts];
  __shared__ int32_t warp_tile_sums[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Zero the 256-expert route bitmask (`kMaskWords` stores/thread) while the preceding kernel
  // finishes, then wait before reading `call.ids` or `call.live_tokens`.
#pragma unroll
  for (int w = 0; w < kMaskWords; ++w) {
    route_mask[tid][w] = 0ULL;
  }
  __syncthreads();
  pdl_wait();

  const int64_t expanded = call.tokens * call.top;
  const int64_t live = live_routes(call);
  const int local_experts = static_cast<int>(call.local_experts);
  const int32_t tile_tokens = static_cast<int32_t>(call.tile_tokens);

  int32_t my_local = -1;
  if (tid < expanded && tid < live) {
    my_local = local_expert_of(call, tid);
    if (my_local >= 0) {
      const int word = (kMaskWords == 1) ? 0 : (tid >> 6);
      const uint32_t bit = static_cast<uint32_t>(tid & 63);
      atomicOr(reinterpret_cast<unsigned long long*>(&route_mask[my_local][word]), 1ULL << bit);
    }
  }
  __syncthreads();

  int32_t my_count = 0;
  if (tid < local_experts) {
#pragma unroll
    for (int w = 0; w < kMaskWords; ++w) {
      my_count += __popcll(route_mask[tid][w]);
    }
  }
  const int32_t my_tiles = (my_count > 0) ? tiles_of(my_count, tile_tokens) : 0;

  if (local_experts <= 32) {
    if (warp == 0) {
      int32_t inc = my_tiles;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int32_t below = __shfl_up_sync(kAll, inc, offset);
        if (lane >= offset) {
          inc += below;
        }
      }
      if (lane < local_experts) {
        starts[lane] = inc - my_tiles;
      }
      if (lane == 31) {
        call.total_padded_tokens[0] = inc * tile_tokens;
        call.num_non_exiting_tiles[0] = inc;
      }
    }
    __syncthreads();
  } else {
    int32_t inc = my_tiles;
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
    const int32_t my_in_warp_start = inc - my_tiles;
    __syncthreads();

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
      call.total_padded_tokens[0] = winc * tile_tokens;
      call.num_non_exiting_tiles[0] = winc;
    }
    if (tid < local_experts) {
      starts[tid] = warp_base + my_in_warp_start;
    }
    __syncthreads();
  }

  // Disjoint global writes: active experts emit tile metadata + `-1` padding for `[my_count, total)`
  // while `tid < expanded` scatters live routes into `[0, my_count)` via `__popcll`.
  if (tid < local_experts && my_count > 0) {
    const int32_t first_tile = starts[tid];
    const int32_t first_row = first_tile * tile_tokens;
    const int32_t end_of_rows = first_row + my_count;
    for (int32_t t = 0; t < my_tiles; ++t) {
      const int32_t end_of_tile = (first_tile + t + 1) * tile_tokens;
      call.tile_to_expert[first_tile + t] = tid;
      call.tile_to_limit[first_tile + t] =
          end_of_tile < end_of_rows ? end_of_tile : end_of_rows;
    }
    const int32_t total_rows = my_tiles * tile_tokens;
    for (int32_t r = my_count; r < total_rows; ++r) {
      call.permuted_to_expanded[first_row + r] = -1;
      call.permuted_to_token[first_row + r] = -1;
    }
  }

  if (tid < expanded) {
    if (my_local >= 0) {
      int32_t rank = 0;
      const int my_word = (kMaskWords == 1) ? 0 : (tid >> 6);
      const uint64_t below = (1ULL << static_cast<uint32_t>(tid & 63)) - 1ULL;
#pragma unroll
      for (int w = 0; w < kMaskWords; ++w) {
        if (w < my_word) {
          rank += __popcll(route_mask[my_local][w]);
        } else if (w == my_word) {
          rank += __popcll(route_mask[my_local][w] & below);
        }
      }
      const int32_t dst_row = starts[my_local] * tile_tokens + rank;
      const bool pow2_top = (call.top & (call.top - 1)) == 0;
      const int top_shift = pow2_top ? (__ffsll(call.top) - 1) : 0;
      call.expanded_to_permuted[tid] = dst_row;
      call.permuted_to_expanded[dst_row] = tid;
      call.permuted_to_token[dst_row] =
          pow2_top ? (tid >> top_shift)
                   : static_cast<int32_t>(static_cast<uint32_t>(tid) /
                                          static_cast<uint32_t>(call.top));
    } else {
      call.expanded_to_permuted[tid] = (tid < live) ? -1 : -2;
    }
  }

  __syncthreads();
  pdl_trigger();
}

/// A whole batch of at most `kChunk` routes.
__global__ void __launch_bounds__(kThreads) sort_block_kernel(evoserve_moe_sort_call call) {
  extern __shared__ uint16_t shared_u16[];
  const int local_experts = static_cast<int>(call.local_experts);
  const int stride = warp_counts_stride(local_experts);
  const int wc_elems = warp_counts_elems(local_experts);
  const int32_t tile_tokens = static_cast<int32_t>(call.tile_tokens);
  uint16_t* warp_counts = shared_u16;
  int32_t* totals = reinterpret_cast<int32_t*>(warp_counts + wc_elems);
  int32_t* starts = totals + local_experts;
  const int64_t past = call.tokens * call.top;

  // Zero the shared histogram while the preceding kernel finishes, then wait before reading
  // `call.ids` or `call.live_tokens`, which the step produces.
  zero_warp_counts(warp_counts, wc_elems);
  __syncthreads();
  pdl_wait();

  const int64_t live = live_routes(call);
  if (local_experts <= 256) {
    // Fast single-load path: each thread caches its `<= kChunk / kThreads = 8` local expert ids in
    // registers across the count and place passes (zero second global load of `call.ids`), uses a
    // single-warp tile scan when `local_experts <= 32` (3 barriers total), and avoids 64-bit
    // division for power-of-2 `top`.
    constexpr int kCachedMax = static_cast<int>(kChunk / kThreads);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint16_t* counts = warp_counts + warp * stride;
    int64_t start;
    int64_t end;
    slice_of(0, past, warp, &start, &end);
    int16_t cached_local[kCachedMax];
    int it = 0;
    for (int64_t base = start; base < end; base += 32, ++it) {
      const int64_t route = base + lane;
      const int32_t local = (route < end && route < live) ? local_expert_of(call, route) : -1;
      if (it < kCachedMax) {
        cached_local[it] = static_cast<int16_t>(local);
      }
      const unsigned peers = __match_any_sync(kAll, local);
      if (local >= 0 && lane == __ffs(peers) - 1) {
        counts[local] = static_cast<uint16_t>(counts[local] + __popc(peers));
      }
    }
    __syncthreads();

    if (local_experts <= 32) {
      if (warp == 0) {
        int32_t my_total = 0;
        if (lane < local_experts) {
          int32_t running = 0;
#pragma unroll
          for (int one = 0; one < kWarps; ++one) {
            uint16_t* cell = &warp_counts[one * stride + lane];
            const int32_t c = static_cast<int32_t>(*cell);
            *cell = static_cast<uint16_t>(running);
            running += c;
          }
          my_total = running;
          totals[lane] = running;
        }
        const int32_t t = (lane < local_experts) ? tiles_of(my_total, tile_tokens) : 0;
        int32_t inc = t;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
          const int32_t below = __shfl_up_sync(kAll, inc, offset);
          if (lane >= offset) {
            inc += below;
          }
        }
        if (lane < local_experts) {
          starts[lane] = inc - t;
        }
        if (lane == 31) {
          call.total_padded_tokens[0] = inc * tile_tokens;
          call.num_non_exiting_tiles[0] = inc;
        }
      }
      __syncthreads();
    } else {
      __shared__ int32_t warp_tile_sums[8];
      int32_t my_in_warp_start = 0;
      if (warp < 8) {
        const int expert = static_cast<int>(threadIdx.x);
        int32_t my_total = 0;
        if (expert < local_experts) {
          int32_t running = 0;
          for (int one = 0; one < kWarps; ++one) {
            uint16_t* cell = &warp_counts[one * stride + expert];
            const int32_t c = static_cast<int32_t>(*cell);
            *cell = static_cast<uint16_t>(running);
            running += c;
          }
          my_total = running;
          totals[expert] = running;
        }
        const int32_t t = (expert < local_experts) ? tiles_of(my_total, tile_tokens) : 0;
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
        if (threadIdx.x == 7) {
          call.total_padded_tokens[0] = winc * tile_tokens;
          call.num_non_exiting_tiles[0] = winc;
        }
        const int expert = static_cast<int>(threadIdx.x);
        if (expert < local_experts) {
          starts[expert] = warp_base + my_in_warp_start;
        }
      }
      __syncthreads();
    }

    // Disjoint writes (`r >= count` padding vs `r < count` live routes) share no barrier.
    emit_tiles_and_padding(call, totals, starts);

    const unsigned below = (1u << lane) - 1u;
    const bool pow2_top = (call.top & (call.top - 1)) == 0;
    const int top_shift = pow2_top ? (__ffsll(call.top) - 1) : 0;
    int pit = 0;
    for (int64_t base = start; base < end; base += 32, ++pit) {
      const int64_t route = base + lane;
      const bool inside = route < end;
      const bool filled = inside && route < live;
      const int32_t local = (pit < kCachedMax)
                                ? static_cast<int32_t>(cached_local[pit])
                                : (filled ? local_expert_of(call, route) : -1);
      const unsigned peers = __match_any_sync(kAll, local);
      if (local >= 0) {
        const int32_t row =
            starts[local] * tile_tokens + static_cast<int32_t>(counts[local]) + __popc(peers & below);
        call.expanded_to_permuted[route] = row;
        call.permuted_to_expanded[row] = static_cast<int32_t>(route);
        call.permuted_to_token[row] =
            pow2_top ? static_cast<int32_t>(route >> top_shift)
                     : static_cast<int32_t>(static_cast<uint32_t>(route) /
                                            static_cast<uint32_t>(call.top));
      } else if (inside) {
        call.expanded_to_permuted[route] = filled ? -1 : -2;
      }
      __syncwarp();
      if (local >= 0 && lane == __ffs(peers) - 1) {
        counts[local] = static_cast<uint16_t>(counts[local] + __popc(peers));
      }
      __syncwarp();
    }
  } else {
    count_chunk(call, 0, past, live, warp_counts, totals, /*prezeroed=*/true);
    write_tiles(call, totals, starts);
    place_chunk(call, 0, past, live, warp_counts, starts, tile_tokens);
  }
  // Every warp must finish placing its routes before signaling dependent `gate_up`.
  __syncthreads();
  pdl_trigger();
}

/// The chunk `blockIdx.x` owns, as `[first, past)`.
__device__ __forceinline__ void chunk_of(const evoserve_moe_sort_call& call, int64_t* first,
                                         int64_t* past) {
  const int64_t expanded = call.tokens * call.top;
  *first = static_cast<int64_t>(blockIdx.x) * kChunk;
  *past = *first + kChunk < expanded ? *first + kChunk : expanded;
}

/// The first of three launches: each chunk's counts, at the head of its own routes in the map.
__global__ void __launch_bounds__(kThreads) sort_count_kernel(evoserve_moe_sort_call call) {
  extern __shared__ uint16_t shared_u16[];
  const int local_experts = static_cast<int>(call.local_experts);
  const int wc_elems = warp_counts_elems(local_experts);
  uint16_t* warp_counts = shared_u16;
  int32_t* totals = reinterpret_cast<int32_t*>(warp_counts + wc_elems);
  int64_t first;
  int64_t past;
  chunk_of(call, &first, &past);

  zero_warp_counts(warp_counts, wc_elems);
  __syncthreads();
  pdl_wait();

  count_chunk(call, first, past, live_routes(call), warp_counts, totals, /*prezeroed=*/true);
  for (int expert = threadIdx.x; expert < local_experts; expert += blockDim.x) {
    call.expanded_to_permuted[first + expert] = totals[expert];
  }
  __syncthreads();
  pdl_trigger();
}

/// The second: turns each chunk's counts into its first row in each expert, and writes the tiles.
__global__ void __launch_bounds__(kThreads) sort_tiles_kernel(evoserve_moe_sort_call call,
                                                              int chunks) {
  extern __shared__ int32_t shared[];
  const int local_experts = static_cast<int>(call.local_experts);
  int32_t* totals = shared;
  int32_t* bases = totals + local_experts;

  pdl_wait();
  for (int expert = threadIdx.x; expert < local_experts; expert += blockDim.x) {
    int32_t running = 0;
    for (int chunk = 0; chunk < chunks; ++chunk) {
      int32_t* slot = call.expanded_to_permuted + chunk * kChunk + expert;
      const int32_t count = *slot;
      *slot = running;
      running += count;
    }
    totals[expert] = running;
  }
  __syncthreads();
  write_tiles(call, totals, bases);
  __syncthreads();
  for (int expert = threadIdx.x; expert < local_experts; expert += blockDim.x) {
    const int32_t first_row = bases[expert] * static_cast<int32_t>(call.tile_tokens);
    for (int chunk = 0; chunk < chunks; ++chunk) {
      call.expanded_to_permuted[chunk * kChunk + expert] += first_row;
    }
  }
  __syncthreads();
  pdl_trigger();
}

/// The third: each chunk reads its row before it overwrites the routes that row sits in.
__global__ void __launch_bounds__(kThreads) sort_place_kernel(evoserve_moe_sort_call call) {
  extern __shared__ uint16_t shared_u16[];
  const int local_experts = static_cast<int>(call.local_experts);
  const int wc_elems = warp_counts_elems(local_experts);
  uint16_t* warp_counts = shared_u16;
  int32_t* totals = reinterpret_cast<int32_t*>(warp_counts + wc_elems);
  int32_t* starts = totals + local_experts;
  int64_t first;
  int64_t past;
  chunk_of(call, &first, &past);

  zero_warp_counts(warp_counts, wc_elems);
  __syncthreads();
  pdl_wait();

  for (int expert = threadIdx.x; expert < local_experts; expert += blockDim.x) {
    starts[expert] = call.expanded_to_permuted[first + expert];
  }
  const int64_t live = live_routes(call);
  count_chunk(call, first, past, live, warp_counts, totals, /*prezeroed=*/true);
  place_chunk(call, first, past, live, warp_counts, starts);
  __syncthreads();
  pdl_trigger();
}

}  // namespace

int32_t evoserve_moe_sort_launch(const evoserve_moe_sort_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  const int64_t local_experts = call->local_experts;
  const int64_t expanded = call->tokens * call->top;
  const int64_t wc_elems = warp_counts_elems(static_cast<int>(local_experts));
  const int64_t shared_bytes =
      wc_elems * static_cast<int64_t>(sizeof(uint16_t)) + 2 * local_experts * sizeof(int32_t);
  if (local_experts <= 0 || call->tile_tokens <= 0) {
    return 2;
  }
  // A block's counters live in the shared memory a block takes without opting in to more, the
  // limit of the device this launch runs on; and a chunk's counts sit at the head of its routes,
  // so an expert count past a chunk has no room.
  int device = 0;
  int shared_limit = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlock, device) !=
          cudaSuccess) {
    return 6;
  }
  if (shared_bytes > shared_limit || local_experts > kChunk) {
    return 3;
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  if (local_experts <= kSmallMaxExperts) {
    if (expanded <= 64) {
      return launch_pdl_threads(sort_small_bitmap_kernel<1>, 1, kSmallThreads, 0, cs, *call) ==
                     cudaSuccess
                 ? 0
                 : 4;
    }
    if (expanded <= 256) {
      return launch_pdl_threads(sort_small_bitmap_kernel<4>, 1, kSmallThreads, 0, cs, *call) ==
                     cudaSuccess
                 ? 0
                 : 4;
    }
  }
  const size_t shared = static_cast<size_t>(shared_bytes);
  if (expanded <= kChunk) {
    return launch_pdl(sort_block_kernel, 1, shared, cs, *call) == cudaSuccess ? 0 : 4;
  }
  const int chunks = static_cast<int>((expanded + kChunk - 1) / kChunk);
  if (launch_pdl(sort_count_kernel, chunks, shared, cs, *call) != cudaSuccess) {
    return 4;
  }
  if (launch_pdl(sort_tiles_kernel, 1, shared, cs, *call, chunks) != cudaSuccess) {
    return 4;
  }
  return launch_pdl(sort_place_kernel, chunks, shared, cs, *call) == cudaSuccess ? 0 : 5;
}
