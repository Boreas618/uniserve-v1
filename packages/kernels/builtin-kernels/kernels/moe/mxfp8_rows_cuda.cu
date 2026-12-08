// SPDX-License-Identifier: Apache-2.0
//
// Blackwell PDL BF16 -> MXFP8 row encoder and fused routing-sort + MXFP8 quantization kernels.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "hlse_pdl.h"

namespace {

// Encodes 8 BF16 elements (one 4-lane quarter of a 32-element MX block) to E4M3 codes and
// returns the block's UE8M0 biased exponent. Every lane of a warp must call this function
// uniformly so `__shfl_xor_sync` stays convergent when `columns` is not a multiple of 256.
__device__ __forceinline__ void mxfp8_encode_vec8_bf16(
    const __nv_bfloat16* x,
    uint8_t* codes,
    uint8_t* scales,
    int32_t row,
    int32_t col,
    int32_t columns,
    int64_t x_stride,
    bool active) {
    float xf[8];
    float local_max = 0.0f;
    if (active) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(row) * x_stride + col);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(x2[i]);
            xf[2 * i + 0] = pair.x;
            xf[2 * i + 1] = pair.y;
            local_max = fmaxf(local_max, fabsf(pair.x));
            local_max = fmaxf(local_max, fabsf(pair.y));
        }
    }

    float blk_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    blk_max = fmaxf(blk_max, __shfl_xor_sync(0xffffffffu, blk_max, 2));

    if (!active) {
        return;
    }

    const float s = blk_max * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(s);
    uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    exponent = (exponent > 0u) ? (exponent + (mantissa != 0u ? 1u : 0u))
                               : (mantissa > 0x400000u ? 1u : 0u);
    if (exponent > 254u) {
        exponent = 254u;
    }
    const float inv =
        (exponent > 0u) ? __uint_as_float((254u - exponent) << 23) : 0.0f;

    uint16_t fp8_pairs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 scaled = make_float2(xf[2 * i + 0] * inv, xf[2 * i + 1] * inv);
        fp8_pairs[i] = static_cast<uint16_t>(
            __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3));
    }
    uint2 out_u2;
    out_u2.x = static_cast<uint32_t>(fp8_pairs[0]) |
               (static_cast<uint32_t>(fp8_pairs[1]) << 16);
    out_u2.y = static_cast<uint32_t>(fp8_pairs[2]) |
               (static_cast<uint32_t>(fp8_pairs[3]) << 16);
    *reinterpret_cast<uint2*>(codes + static_cast<int64_t>(row) * columns + col) = out_u2;

    if ((static_cast<int32_t>(threadIdx.x) & 3) == 0) {
        scales[static_cast<int64_t>(row) * (columns >> 5) + (col >> 5)] =
            static_cast<uint8_t>(exponent);
    }
}

__device__ __forceinline__ int32_t sort_tiles_of(int32_t count, int32_t tile_tokens) {
    return (count + tile_tokens - 1) / tile_tokens;
}

}  // namespace

// Vectorized zero-barrier Blackwell PDL MXFP8 row encoder (4 lanes per 32-element MX block,
// 256 threads = 2048 BF16 elements per CTA).
extern "C" __global__ void __launch_bounds__(256) hlse_mxfp8_rows_bf16(
    const __nv_bfloat16* x,
    uint8_t* codes,
    uint8_t* scales,
    int32_t rows,
    int32_t columns,
    int32_t x_stride) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t col = static_cast<int32_t>(blockIdx.y) * 2048 +
                        static_cast<int32_t>(threadIdx.x) * 8;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    mxfp8_encode_vec8_bf16(
        x, codes, scales, row, col, columns, static_cast<int64_t>(x_stride),
        row < rows && col < columns);
}

// Fused 1-launch Blackwell PDL routing sort + BF16 -> MXFP8 row encoder (`grid = 1 + tokens`,
// `block = 1024`).
//
// - `blockIdx.x == 0`: runs the single-block routing sort (`tokens * top <= 8192`,
//   `local_experts <= 256`), caching each thread's `<= 8` local expert ids in registers across
//   the count and place passes, using odd-padded `warp_counts` rows (zero bank conflicts), a
//   single-warp tile scan when `local_experts <= 32`, and 16-byte `int4` padding stores.
// - `blockIdx.x = 1..tokens`: encodes live BF16 activation row `blockIdx.x - 1` into MXFP8
//   (`x_codes`, `x_scales`) in parallel on the SMs the single-block sort otherwise leaves idle.
extern "C" __global__ void __launch_bounds__(1024) hlse_sort_mxfp8_bf16(
    const int32_t* ids,
    const int32_t* live_tokens,
    const __nv_bfloat16* hidden,
    int32_t* tile_to_expert,
    int32_t* tile_to_limit,
    int32_t* expanded_to_permuted,
    int32_t* permuted_to_expanded,
    int32_t* permuted_to_token,
    int32_t* total_padded_tokens,
    int32_t* num_non_exiting_tiles,
    uint8_t* x_codes,
    uint8_t* x_scales,
    int32_t tokens,
    int32_t top,
    int32_t local_experts,
    int32_t local_offset,
    int32_t tile_tokens,
    int32_t columns,
    int64_t x_stride) {
    constexpr int kThreads = 1024;
    constexpr int kWarps = 32;
    constexpr int kCachedMax = 8;
    constexpr unsigned kAll = 0xffffffffu;

    extern __shared__ uint16_t shared_u16[];
    const int stride = ((local_experts & 1) == 0) ? (local_experts + 1) : local_experts;
    const int wc_elems = ((kWarps * stride) + 1) & ~1;
    uint16_t* warp_counts = shared_u16;
    int32_t* totals = reinterpret_cast<int32_t*>(warp_counts + wc_elems);
    int32_t* starts = totals + local_experts;
    const int32_t past = tokens * top;
    // Small-batch bitmap fast path: fits strictly inside `shared_u16` (`>= 72 * local_experts` B)
    // with zero extra dynamic SMEM:
    // - `past <= 256` (`local_experts <= 256`): 4 x u64/expert (`32 * E` B) + `starts`/`totals`
    // - `past <= 576` (`local_experts <= 32`, e.g. Ergo BS=1 `T=9` and BS=8 `T=72`): 9 x u64/expert
    //   (`72 * E` B) using static `bm_small` for `starts`/`totals`.
    const bool use_bm4 = (past <= 256) && (local_experts <= 256);
    const bool use_bm9 = !use_bm4 && (past <= 576) && (local_experts <= 32);
    const bool use_bitmap = use_bm4 || use_bm9;
    const int bm_words = use_bm4 ? 4 : 9;

    // Zero block 0's shared state while the preceding kernel finishes, before `wait`.
    if (blockIdx.x == 0) {
        if (use_bitmap) {
            uint64_t* route_mask = reinterpret_cast<uint64_t*>(shared_u16);
            const int total_u64 = local_experts * bm_words;
            for (int idx = static_cast<int>(threadIdx.x); idx < total_u64; idx += kThreads) {
                route_mask[idx] = 0ULL;
            }
        } else {
            const int total_u32 = wc_elems >> 1;
            uint32_t* wc_u32 = reinterpret_cast<uint32_t*>(warp_counts);
            for (int index = static_cast<int>(threadIdx.x); index < total_u32; index += kThreads) {
                wc_u32[index] = 0u;
            }
        }
        __syncthreads();
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (blockIdx.x == 0) {
        const int32_t live = (live_tokens == nullptr) ? past : (live_tokens[0] * top);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        if (use_bitmap) {
            __shared__ int32_t bm_small_totals[32];
            __shared__ int32_t bm_small_starts[32];
            __shared__ int32_t bm_warp_sums[8];
            uint64_t* route_mask = reinterpret_cast<uint64_t*>(shared_u16);
            int32_t* bm_totals = use_bm9
                                     ? bm_small_totals
                                     : reinterpret_cast<int32_t*>(route_mask + local_experts * 4);
            int32_t* bm_starts = use_bm9 ? bm_small_starts : (bm_totals + local_experts);

            int32_t my_local = -1;
            if (tid < past && tid < live) {
                const int32_t cand = ids[tid] - local_offset;
                if (cand >= 0 && cand < local_experts) {
                    my_local = cand;
                    atomicOr(reinterpret_cast<unsigned long long*>(
                                 &route_mask[my_local * bm_words + (tid >> 6)]),
                             1ULL << static_cast<uint32_t>(tid & 63));
                }
            }
            __syncthreads();

            if (local_experts <= 32) {
                if (warp == 0) {
                    int32_t my_count = 0;
                    if (lane < local_experts) {
                        const uint64_t* rm = route_mask + lane * bm_words;
                        for (int w = 0; w < bm_words; ++w) {
                            my_count += __popcll(rm[w]);
                        }
                        bm_totals[lane] = my_count;
                    }
                    const int32_t t =
                        (lane < local_experts) ? sort_tiles_of(my_count, tile_tokens) : 0;
                    int32_t inc = t;
#pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const int32_t below = __shfl_up_sync(kAll, inc, offset);
                        if (lane >= offset) {
                            inc += below;
                        }
                    }
                    if (lane < local_experts) {
                        bm_starts[lane] = inc - t;
                    }
                    if (lane == 31) {
                        total_padded_tokens[0] = inc * tile_tokens;
                        num_non_exiting_tiles[0] = inc;
                    }
                }
                __syncthreads();
            } else {
                int32_t my_in_warp_start = 0;
                if (warp < 8) {
                    int32_t my_count = 0;
                    if (tid < local_experts) {
                        const uint64_t* rm = route_mask + tid * 4;
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            my_count += __popcll(rm[w]);
                        }
                        bm_totals[tid] = my_count;
                    }
                    const int32_t t =
                        (tid < local_experts) ? sort_tiles_of(my_count, tile_tokens) : 0;
                    int32_t inc = t;
#pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const int32_t below = __shfl_up_sync(kAll, inc, offset);
                        if (lane >= offset) {
                            inc += below;
                        }
                    }
                    if (lane == 31) {
                        bm_warp_sums[warp] = inc;
                    }
                    my_in_warp_start = inc - t;
                }
                __syncthreads();

                if (warp < 8) {
                    const int32_t wsum = (lane < 8) ? bm_warp_sums[lane] : 0;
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
                    if (tid < local_experts) {
                        bm_starts[tid] = warp_base + my_in_warp_start;
                    }
                }
                __syncthreads();
            }

            // Emit tile metadata + `-1` padding in parallel across warps (disjoint from scatter).
            for (int expert = warp; expert < local_experts; expert += kWarps) {
                const int32_t count = bm_totals[expert];
                if (count == 0) {
                    continue;
                }
                const int32_t first_tile = bm_starts[expert];
                const int32_t tiles = sort_tiles_of(count, tile_tokens);
                const int32_t first_row = first_tile * tile_tokens;
                const int32_t end_of_rows = first_row + count;
                for (int32_t tile = lane; tile < tiles; tile += 32) {
                    const int32_t end_of_tile = (first_tile + tile + 1) * tile_tokens;
                    tile_to_expert[first_tile + tile] = expert;
                    tile_to_limit[first_tile + tile] =
                        (end_of_tile < end_of_rows) ? end_of_tile : end_of_rows;
                }
                const int32_t total_rows = tiles * tile_tokens;
                for (int32_t row = count + lane; row < total_rows; row += 32) {
                    permuted_to_expanded[first_row + row] = -1;
                    permuted_to_token[first_row + row] = -1;
                }
            }

            // Scatter live routes in exact ascending expanded-route order via `__popcll`.
            if (tid < past) {
                if (my_local >= 0) {
                    const uint64_t* rm = route_mask + my_local * bm_words;
                    const int my_word = tid >> 6;
                    const uint64_t below = (1ULL << static_cast<uint32_t>(tid & 63)) - 1ULL;
                    int32_t rank = 0;
                    for (int w = 0; w < my_word; ++w) {
                        rank += __popcll(rm[w]);
                    }
                    rank += __popcll(rm[my_word] & below);
                    const int32_t row = bm_starts[my_local] * tile_tokens + rank;
                    const bool pow2_top = (top & (top - 1)) == 0;
                    const int top_shift = pow2_top ? (__ffs(top) - 1) : 0;
                    expanded_to_permuted[tid] = row;
                    permuted_to_expanded[row] = tid;
                    permuted_to_token[row] =
                        pow2_top ? (tid >> top_shift)
                                 : static_cast<int32_t>(static_cast<uint32_t>(tid) /
                                                        static_cast<uint32_t>(top));
                } else {
                    expanded_to_permuted[tid] = (tid < live) ? -1 : -2;
                }
            }
        } else {
        uint16_t* counts = warp_counts + warp * stride;

        const int32_t groups = (past + 31) >> 5;
        const int32_t own = (groups + kWarps - 1) / kWarps;
        const int32_t start = warp * own * 32;
        const int32_t end_raw = start + own * 32;
        const int32_t end = (end_raw < past) ? end_raw : past;

        int16_t cached_local[kCachedMax];
        int it = 0;
        for (int32_t base = start; base < end; base += 32, ++it) {
            const int32_t route = base + lane;
            int32_t local = -1;
            if (route < end && route < live) {
                const int32_t cand = ids[route] - local_offset;
                if (cand >= 0 && cand < local_experts) {
                    local = cand;
                }
            }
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
                const int32_t t = (lane < local_experts) ? sort_tiles_of(my_total, tile_tokens) : 0;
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
                    total_padded_tokens[0] = inc * tile_tokens;
                    num_non_exiting_tiles[0] = inc;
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
                const int32_t t =
                    (expert < local_experts) ? sort_tiles_of(my_total, tile_tokens) : 0;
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
                    total_padded_tokens[0] = winc * tile_tokens;
                    num_non_exiting_tiles[0] = winc;
                }
                const int expert = static_cast<int>(threadIdx.x);
                if (expert < local_experts) {
                    starts[expert] = warp_base + my_in_warp_start;
                }
            }
            __syncthreads();
        }

        // Emit tile metadata and `-1` padding for each expert's final partial tile.
        for (int expert = warp; expert < local_experts; expert += kWarps) {
            const int32_t count = totals[expert];
            if (count == 0) {
                continue;
            }
            const int32_t first_tile = starts[expert];
            const int32_t tiles = sort_tiles_of(count, tile_tokens);
            const int32_t first_row = first_tile * tile_tokens;
            const int32_t end_of_rows = first_row + count;
            for (int32_t tile = lane; tile < tiles; tile += 32) {
                const int32_t end_of_tile = (first_tile + tile + 1) * tile_tokens;
                tile_to_expert[first_tile + tile] = expert;
                tile_to_limit[first_tile + tile] =
                    (end_of_tile < end_of_rows) ? end_of_tile : end_of_rows;
            }

            const int32_t total_rows = tiles * tile_tokens;
            const int32_t pad_start = (count + 3) & ~3;
            for (int32_t row = count + lane; row < pad_start && row < total_rows; row += 32) {
                permuted_to_expanded[first_row + row] = -1;
                permuted_to_token[first_row + row] = -1;
            }
            const int32_t vec_start = pad_start >> 2;
            const int32_t vec_end = total_rows >> 2;
            if ((((reinterpret_cast<uintptr_t>(permuted_to_expanded + first_row) |
                   reinterpret_cast<uintptr_t>(permuted_to_token + first_row)) &
                  15u) == 0u)) {
                int4* dst_exp = reinterpret_cast<int4*>(permuted_to_expanded + first_row);
                int4* dst_tok = reinterpret_cast<int4*>(permuted_to_token + first_row);
                const int4 neg1 = make_int4(-1, -1, -1, -1);
                for (int32_t v = vec_start + lane; v < vec_end; v += 32) {
                    dst_exp[v] = neg1;
                    dst_tok[v] = neg1;
                }
                for (int32_t row = (vec_end << 2) + lane; row < total_rows; row += 32) {
                    permuted_to_expanded[first_row + row] = -1;
                    permuted_to_token[first_row + row] = -1;
                }
            } else {
                for (int32_t row = pad_start + lane; row < total_rows; row += 32) {
                    permuted_to_expanded[first_row + row] = -1;
                    permuted_to_token[first_row + row] = -1;
                }
            }
        }

        // Place routes into permuted order (disjoint from the `r >= count` padding writes above).
        const unsigned below = (1u << lane) - 1u;
        const bool pow2_top = (top & (top - 1)) == 0;
        const int top_shift = pow2_top ? (__ffs(top) - 1) : 0;
        int pit = 0;
        for (int32_t base = start; base < end; base += 32, ++pit) {
            const int32_t route = base + lane;
            const bool inside = route < end;
            const bool filled = inside && route < live;
            int32_t local = -1;
            if (pit < kCachedMax) {
                local = static_cast<int32_t>(cached_local[pit]);
            } else if (filled) {
                const int32_t cand = ids[route] - local_offset;
                if (cand >= 0 && cand < local_experts) {
                    local = cand;
                }
            }
            const unsigned peers = __match_any_sync(kAll, local);
            if (local >= 0) {
                const int32_t row = starts[local] * tile_tokens +
                                    static_cast<int32_t>(counts[local]) + __popc(peers & below);
                expanded_to_permuted[route] = row;
                permuted_to_expanded[row] = route;
                permuted_to_token[row] =
                    pow2_top ? (route >> top_shift)
                             : static_cast<int32_t>(static_cast<uint32_t>(route) /
                                                    static_cast<uint32_t>(top));
            } else if (inside) {
                expanded_to_permuted[route] = filled ? -1 : -2;
            }
            __syncwarp();
            if (local >= 0 && lane == __ffs(peers) - 1) {
                counts[local] = static_cast<uint16_t>(counts[local] + __popc(peers));
            }
            __syncwarp();
        }
        }
    } else {
        const int32_t row = static_cast<int32_t>(blockIdx.x) - 1;
        const int32_t live_rows = (live_tokens == nullptr) ? tokens : live_tokens[0];
        if (row < live_rows) {
            for (int32_t base = 0; base < columns; base += kThreads * 8) {
                const int32_t col = base + static_cast<int32_t>(threadIdx.x) * 8;
                mxfp8_encode_vec8_bf16(
                    hidden, x_codes, x_scales, row, col, columns, x_stride, col < columns);
            }
        }
    }
}
