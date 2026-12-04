// SPDX-License-Identifier: Apache-2.0
//
// Engram n-gram hashing for DeepSeek-V4.1, shared by the main-stream hash kernel
// (`hc_rope_quant_sm100.cu`, `engram_hash_sm100`) and the hash + lookup launch that forks off the
// step start (`engram_overlap_sm100.cu`, `op = 0`). Both compile this one body, so the hashes are
// the same bits wherever they are computed.
//
// Layout: one warp per token, 4 tokens per 128-thread CTA (grid `ceil(tokens / 4)`). Each warp
// loads the token's `NGRAM` normalized ids once and evaluates all `LAYERS * (NGRAM - 1) * HEADS`
// hashes across its lanes, writing `out[token, layer, (ngram - 1) * HEADS]` I32.
//
// Caller obligation: the body reads step-written buffers (ids, positions, offsets, history), so it
// runs after the kernel's `griddepcontrol.wait`; the map, multipliers, primes and starts are model
// constants read through the read-only path.

#pragma once

#include <cstdint>

__device__ __forceinline__ int32_t dsv41_hash_ld_i32(const void* p) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t dsv41_hash_ld_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// The request whose `[offsets[r], offsets[r + 1])` range holds `token` (binary search over the
// `requests` U32 offsets).
__device__ __forceinline__ int32_t dsv41_find_request_u32(
    const uint32_t* __restrict__ offsets,
    int32_t requests,
    int32_t token) {
    if (requests <= 1) return 0;
    if (static_cast<int32_t>(dsv41_hash_ld_u32(offsets)) > token) return 0;
    int32_t lo = 0;
    int32_t hi = requests - 1;
    while (lo < hi) {
        const int32_t mid = (lo + hi + 1) >> 1;
        if (static_cast<int32_t>(dsv41_hash_ld_u32(offsets + mid)) <= token) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// The hashes of this warp's token. `PER_TOKEN_HISTORY`: verification steps lend each token's
// preceding ids (`[tokens, NGRAM - 1]`); otherwise each request's (`[requests, NGRAM - 1]`) and the
// ids inside the step come from `ids` by position.
template <int LAYERS, int NGRAM, int HEADS, bool PER_TOKEN_HISTORY>
__device__ __forceinline__ void dsv41_engram_hash(
    const uint32_t* __restrict__ ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const uint32_t* __restrict__ offsets_ptr,
    const uint32_t* __restrict__ history_ptr,
    const int32_t* __restrict__ map_ptr,
    const uint32_t* __restrict__ multipliers_ptr,
    const int32_t* __restrict__ primes_ptr,
    const int32_t* __restrict__ starts_ptr,
    int32_t* __restrict__ out_ptr,
    int64_t requests,
    int64_t tokens,
    int64_t vocabulary) {
    static constexpr int COLS = (NGRAM - 1) * HEADS;
    static constexpr int TOTAL_OUT = LAYERS * COLS;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t tok = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    if (tok >= static_cast<int32_t>(tokens)) {
        return;
    }

    const uint32_t* hist_row;
    int32_t position = 0;
    int32_t first = 0;
    if constexpr (PER_TOKEN_HISTORY) {
        hist_row = history_ptr + static_cast<int64_t>(tok) * (NGRAM - 1);
    } else {
        const int32_t req_i32 = static_cast<int32_t>(requests);
        const int32_t max_tok = static_cast<int32_t>(tokens - 1);
        int32_t req;
        int32_t start;
        if (req_i32 == static_cast<int32_t>(tokens) &&
            static_cast<int32_t>(dsv41_hash_ld_u32(offsets_ptr + tok)) == tok) {
            req = tok;
            start = tok;
        } else {
            req = dsv41_find_request_u32(offsets_ptr, req_i32, tok);
            int32_t off_r = static_cast<int32_t>(dsv41_hash_ld_u32(offsets_ptr + req));
            start = min(max(off_r, 0), max_tok);
        }
        position = max(dsv41_hash_ld_i32(positions_ptr + tok), 0);
        first = dsv41_hash_ld_i32(positions_ptr + start);
        hist_row = history_ptr + static_cast<int64_t>(req) * (NGRAM - 1);
    }

    // Load each token's `NGRAM` normalized IDs once (warp-uniform L1 broadcast).
    uint64_t norm_u[NGRAM];
#pragma unroll
    for (int shift = 0; shift < NGRAM; ++shift) {
        int64_t id;
        if constexpr (PER_TOKEN_HISTORY) {
            id = (shift == 0)
                ? static_cast<int64_t>(dsv41_hash_ld_u32(ids_ptr + tok))
                : static_cast<int64_t>(dsv41_hash_ld_u32(hist_row + (NGRAM - 1 - shift)));
        } else {
            const int32_t source = position - shift;
            const bool in_step = (source >= first);
            const int32_t back = min(max(first - source, 1), NGRAM - 1);
            const int64_t stepped =
                static_cast<int64_t>(dsv41_hash_ld_u32(ids_ptr + max(tok - shift, 0)));
            const int64_t earlier =
                static_cast<int64_t>(dsv41_hash_ld_u32(hist_row + (NGRAM - 1 - back)));
            id = in_step ? stepped : earlier;
        }
        const int64_t map_idx = (id >= 0 && id < vocabulary) ? id : 0;
        // Sign-extend I32 normalized ID to I64, then bit-preserve in U64 for wrapping mul/xor.
        norm_u[shift] = static_cast<uint64_t>(static_cast<int64_t>(__ldg(map_ptr + map_idx)));
    }

    int32_t* tok_out = out_ptr + static_cast<int64_t>(tok) * TOTAL_OUT;
    for (int idx = lane; idx < TOTAL_OUT; idx += 32) {
        const int layer = idx / COLS;
        const int c = idx - layer * COLS;
        const int target_shift = (c / HEADS) + 1;
        const uint32_t* mbase = multipliers_ptr + layer * NGRAM * 2;
        uint64_t m0 = static_cast<uint64_t>(__ldg(mbase + 0)) |
                      (static_cast<uint64_t>(__ldg(mbase + 1)) << 32);
        uint64_t rolling = norm_u[0] * m0;
#pragma unroll
        for (int shift = 1; shift < NGRAM; ++shift) {
            if (shift <= target_shift) {
                uint64_t ms = static_cast<uint64_t>(__ldg(mbase + shift * 2 + 0)) |
                              (static_cast<uint64_t>(__ldg(mbase + shift * 2 + 1)) << 32);
                rolling ^= (norm_u[shift] * ms);
            }
        }
        // Triton `%` on signed int64 lowers to LLVM `srem`, matching C++ `int64_t % int64_t`.
        const int64_t prime = static_cast<int64_t>(__ldg(primes_ptr + idx));
        const int64_t start_off = static_cast<int64_t>(__ldg(starts_ptr + idx));
        tok_out[idx] = static_cast<int32_t>((static_cast<int64_t>(rolling) % prime) + start_off);
    }
}
