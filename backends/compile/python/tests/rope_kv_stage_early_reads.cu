// SPDX-License-Identifier: Apache-2.0
//
// A fused rope/KV stage that breaks the dependency-wait contract of programmatic dependent
// launch: `evoserve_rope_kv_stage_256_bf16` of the built-in kernels' `fused_attention.cu`, with
// its signature, reading the step-produced `queries`, `slots` and `cos`/`sin` before
// `griddepcontrol.wait`, and Q/K/V through the read-only path after it. Launched behind the
// kernel that writes the slots, it may read a reused buffer's earlier contents as slots and
// store K/V far outside the cache.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "evoserve_pdl.h"

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Zero-smem specialized `head_dim == 256`, `pairs % 8 == 0`, 16-byte aligned warp helper for
// `rope_kv_stage`: prefetches `q_weight`/`k_weight`, `queries`, `slots`, and vectorized `float4`
// `cos`/`sin` BEFORE `griddepcontrol.wait` so the entire metadata + weight/RoPE setup overlaps
// upstream `qkv_gate` via Blackwell PDL.
__device__ __forceinline__ void rope_kv_stage_256_warp(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const uint32_t* __restrict__ queries,
    const uint32_t* __restrict__ slots,
    __nv_bfloat16* __restrict__ staged_q,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    uint8_t* __restrict__ key_written,
    uint8_t* __restrict__ value_written,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t v_token_stride,
    int64_t cache_page_stride,
    int64_t cache_pos_stride,
    int64_t cache_head_stride,
    int32_t q_heads,
    int32_t pairs,
    int32_t page,
    int32_t span,
    int32_t centred,
    float eps,
    int32_t slot_idx,
    int32_t head_idx,
    int32_t lane) {
    const int32_t col_base = lane << 3;
    const int32_t pair_lanes = pairs >> 3;
    const bool is_rot = lane < 2 * pair_lanes;
    const bool is_first = lane < pair_lanes;
    const int32_t partner =
        is_first ? (lane + pair_lanes) : (is_rot ? (lane - pair_lanes) : lane);
    const int32_t p_col = is_first ? col_base : (col_base - pairs);
    const bool aligned_cs = ((reinterpret_cast<uintptr_t>(cos) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(sin) & 15u) == 0u);

    const bool is_q = head_idx < q_heads;
    int32_t src_tok = slot_idx;
    bool is_pad = false;
    int32_t slot = -1;
    int32_t page_of = 0;
    int64_t cache_off = 0;

    if (is_q) {
        if (span > 1) {
            const int32_t row = slot_idx / span;
            const int32_t place = slot_idx - row * span;
            int32_t count = static_cast<int32_t>(queries[row]);
            if (count > span) count = span;
            if (count < 0) count = 0;
            const int32_t shift = span - count;
            if (place < shift) {
                is_pad = true;
            } else {
                src_tok = row * span + (place - shift);
            }
        }
    } else {
        const int32_t kv_h = head_idx - q_heads;
        slot = static_cast<int32_t>(slots[slot_idx]);
        if (slot >= 0) {
            page_of = slot / page;
            const int32_t offset_of = slot - page_of * page;
            cache_off = static_cast<int64_t>(page_of) * cache_page_stride +
                        static_cast<int64_t>(offset_of) * cache_pos_stride +
                        static_cast<int64_t>(kv_h) * cache_head_stride;
        }
    }

    const bool do_work = is_q ? (!is_pad) : (slot >= 0);

    // Preload RMSNorm weight and split-half RoPE factors BEFORE waiting on upstream `qkv_gate`.
    float w[8];
    float cs[8];
    float sn[8];
    if (do_work) {
        const __nv_bfloat16* w_ptr = is_q ? q_weight : k_weight;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[i]);
            w[2 * i + 0] = centred ? (wf.x + 1.0f) : wf.x;
            w[2 * i + 1] = centred ? (wf.y + 1.0f) : wf.y;
        }
        if (is_rot) {
            const float* cos_row = cos + static_cast<int64_t>(src_tok) * pairs + p_col;
            const float* sin_row = sin + static_cast<int64_t>(src_tok) * pairs + p_col;
            if (aligned_cs) {
                const float4 c0 = __ldg(reinterpret_cast<const float4*>(cos_row));
                const float4 c1 = __ldg(reinterpret_cast<const float4*>(cos_row + 4));
                const float4 s0 = __ldg(reinterpret_cast<const float4*>(sin_row));
                const float4 s1 = __ldg(reinterpret_cast<const float4*>(sin_row + 4));
                cs[0] = c0.x; cs[1] = c0.y; cs[2] = c0.z; cs[3] = c0.w;
                cs[4] = c1.x; cs[5] = c1.y; cs[6] = c1.z; cs[7] = c1.w;
                sn[0] = s0.x; sn[1] = s0.y; sn[2] = s0.z; sn[3] = s0.w;
                sn[4] = s1.x; sn[5] = s1.y; sn[6] = s1.z; sn[7] = s1.w;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    cs[j] = cos_row[j];
                    sn[j] = sin_row[j];
                }
            }
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    if (is_q) {
        __nv_bfloat16* dst_row =
            staged_q + (static_cast<int64_t>(slot_idx) * q_heads + head_idx) * 256;
        if (is_pad) {
            *reinterpret_cast<uint4*>(dst_row + col_base) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const __nv_bfloat16* src_row =
                query + static_cast<int64_t>(src_tok) * q_token_stride +
                static_cast<int64_t>(head_idx) * 256;
            const uint4 xv = *reinterpret_cast<const uint4*>(src_row + col_base);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float x[8];
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __bfloat1622float2(x2[i]);
                x[2 * i + 0] = xf.x;
                x[2 * i + 1] = xf.y;
                sq = fmaf(xf.x, xf.x, sq);
                sq = fmaf(xf.y, xf.y, sq);
            }
            const float inv = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + eps);
            float y[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                y[j] = x[j] * inv * w[j];
            }
            float p[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                p[j] = __shfl_sync(0xffffffffu, y[j], partner);
            }
            if (is_rot) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    y[j] = is_first ? (y[j] * cs[j] - p[j] * sn[j])
                                    : (y[j] * cs[j] + p[j] * sn[j]);
                }
            }
            uint4 out;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                o2[i] = __floats2bfloat162_rn(y[2 * i + 0], y[2 * i + 1]);
            }
            *reinterpret_cast<uint4*>(dst_row + col_base) = out;
        }
    } else if (slot >= 0) {
        const int32_t kv_h = head_idx - q_heads;
        const __nv_bfloat16* k_src =
            key + static_cast<int64_t>(slot_idx) * k_token_stride +
            static_cast<int64_t>(kv_h) * 256;
        const __nv_bfloat16* v_src =
            value + static_cast<int64_t>(slot_idx) * v_token_stride +
            static_cast<int64_t>(kv_h) * 256;
        // Issue both K and V loads immediately after `griddepcontrol.wait` to overlap V copy with
        // K's RMSNorm + RoPE math.
        const uint4 kv = *reinterpret_cast<const uint4*>(k_src + col_base);
        const uint4 vv = *reinterpret_cast<const uint4*>(v_src + col_base);
        *reinterpret_cast<uint4*>(value_cache + cache_off + col_base) = vv;

        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float x[8];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(x2[i]);
            x[2 * i + 0] = xf.x;
            x[2 * i + 1] = xf.y;
            sq = fmaf(xf.x, xf.x, sq);
            sq = fmaf(xf.y, xf.y, sq);
        }
        const float inv = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + eps);
        float y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            y[j] = x[j] * inv * w[j];
        }
        float p[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = __shfl_sync(0xffffffffu, y[j], partner);
        }
        if (is_rot) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                y[j] = is_first ? (y[j] * cs[j] - p[j] * sn[j])
                                : (y[j] * cs[j] + p[j] * sn[j]);
            }
        }
        uint4 out;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o2[i] = __floats2bfloat162_rn(y[2 * i + 0], y[2 * i + 1]);
        }
        *reinterpret_cast<uint4*>(key_cache + cache_off + col_base) = out;

        if (kv_h == 0 && lane == 0) {
            key_written[page_of] = 1;
            value_written[page_of] = 1;
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace

// Zero-smem specialized `head_dim == 256` 1-warp variant (for small batches `tokens < 64`).
// Grid: `(tokens, q_heads + kv_heads, 1)`, Block: `32` threads.
extern "C" __global__ void __launch_bounds__(32) evoserve_rope_kv_stage_256_bf16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* __restrict__ cos,
    const float* __restrict__ sin,
    const uint32_t* __restrict__ queries,
    const uint32_t* __restrict__ slots,
    __nv_bfloat16* __restrict__ staged_q,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    uint8_t* __restrict__ key_written,
    uint8_t* __restrict__ value_written,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t v_token_stride,
    int64_t cache_page_stride,
    int64_t cache_pos_stride,
    int64_t cache_head_stride,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t pairs,
    int32_t page,
    int32_t span,
    int32_t centred,
    float eps) {
    // The gains are model parameters, as the stage it copies declares them.
    EVOSERVE_PDL_CONSTANT(q_weight);
    EVOSERVE_PDL_CONSTANT(k_weight);
    (void)kv_heads;
    (void)head_dim;
    rope_kv_stage_256_warp(
        query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,
        value_cache, key_written, value_written, q_token_stride, k_token_stride, v_token_stride,
        cache_page_stride, cache_pos_stride, cache_head_stride, q_heads, pairs, page, span,
        centred, eps, static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        static_cast<int32_t>(threadIdx.x));
}
