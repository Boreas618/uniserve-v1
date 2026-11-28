// SPDX-License-Identifier: Apache-2.0
//
// Fused attention pre- and post-processing BF16 CUDA kernels:
//
// 1. `evoserve_rope_kv_stage_bf16`:
//    Fuses Q/K per-head RMSNorm + split-half partial/full RoPE + paged K/V cache write
//    (including page initialization flags) + verification query right-alignment staging
//    into a single launch (1 warp = 32 threads per `(token, head)`).
//
// 2. `evoserve_gated_scatter_bf16`:
//    Fuses verification output left-alignment un-staging (zeroing padding tokens past
//    `queries[row]`) + sigmoid output gating `attended * sigmoid(gate)` into a single
//    launch (1 warp = 32 threads per 256-element tile of one token).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Normalizes one BF16 head row (`head_dim` elements) in FP32 with optional zero-centred
// gain (`1 + w`), applies split-half RoPE to the leading `2 * pairs` channels, and rounds
// once to BF16 into `dst_row`. Must be called by all 32 lanes of a warp.
__device__ __forceinline__ void norm_rope_head_bf16(
    const __nv_bfloat16* __restrict__ src_row,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    __nv_bfloat16* __restrict__ dst_row,
    int32_t head_dim,
    int32_t pairs,
    int32_t centred,
    float eps,
    int32_t lane,
    float* __restrict__ s_norm) {
    // Fast 128-bit vectorized zero-smem path for `head_dim == 256`, `pairs % 8 == 0`:
    // each lane holds 8 consecutive channels (`col_base = lane * 8`), so split-half
    // partners live at `lane +/- (pairs / 8)` and exchange in registers via `__shfl_sync`.
    const bool fast_256 =
        (head_dim == 256) && ((pairs & 7) == 0) && (pairs <= 128) &&
        ((reinterpret_cast<uintptr_t>(src_row) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(weight) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst_row) & 15) == 0);

    if (fast_256) {
        const int32_t col_base = lane << 3;
        const uint4 xv = *reinterpret_cast<const uint4*>(src_row + col_base);
        const uint4 wv = *reinterpret_cast<const uint4*>(weight + col_base);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

        float x[8];
        float w[8];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(x2[i]);
            const float2 wf = __bfloat1622float2(w2[i]);
            x[2 * i] = xf.x;
            x[2 * i + 1] = xf.y;
            w[2 * i] = centred ? (wf.x + 1.0f) : wf.x;
            w[2 * i + 1] = centred ? (wf.y + 1.0f) : wf.y;
            sq = fmaf(xf.x, xf.x, sq);
            sq = fmaf(xf.y, xf.y, sq);
        }

        const float inv = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + eps);
        float y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            y[j] = x[j] * inv * w[j];
        }

        const int32_t pair_lanes = pairs >> 3;
        const int32_t partner = (lane < pair_lanes)
                                    ? (lane + pair_lanes)
                                    : ((lane < 2 * pair_lanes) ? (lane - pair_lanes) : lane);

        float p[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = __shfl_sync(0xffffffffu, y[j], partner);
        }

        if (lane < 2 * pair_lanes) {
            const bool is_first = lane < pair_lanes;
            const int32_t p_col = is_first ? col_base : (col_base - pairs);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float c = cos_row[p_col + j];
                const float s = sin_row[p_col + j];
                y[j] = is_first ? (y[j] * c - p[j] * s) : (y[j] * c + p[j] * s);
            }
        }

        uint4 out;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o2[i] = __floats2bfloat162_rn(y[2 * i], y[2 * i + 1]);
        }
        *reinterpret_cast<uint4*>(dst_row + col_base) = out;
        return;
    }

    // General path for arbitrary `head_dim <= 512` and arbitrary `pairs`.
    float sq = 0.0f;
    for (int32_t c = lane; c < head_dim; c += 32) {
        const float xf = __bfloat162float(src_row[c]);
        sq = fmaf(xf, xf, sq);
    }
    const float inv = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + eps);
    const int32_t rotated = pairs * 2;
    for (int32_t c = lane; c < head_dim; c += 32) {
        const float xf = __bfloat162float(src_row[c]);
        const float wf = __bfloat162float(weight[c]);
        const float gain = centred ? (wf + 1.0f) : wf;
        const float val = xf * inv * gain;
        if (c < rotated) {
            s_norm[c] = val;
        } else {
            dst_row[c] = __float2bfloat16(val);
        }
    }
    __syncwarp();
    for (int32_t p = lane; p < pairs; p += 32) {
        const float first = s_norm[p];
        const float second = s_norm[p + pairs];
        const float c = cos_row[p];
        const float s = sin_row[p];
        dst_row[p] = __float2bfloat16(first * c - second * s);
        dst_row[p + pairs] = __float2bfloat16(second * c + first * s);
    }
}

// Zero-smem specialized `head_dim == 256`, `pairs % 8 == 0`, 16-byte aligned warp helper for
// `rope_kv_stage`: prefetches the `q_weight`/`k_weight` gain before `griddepcontrol.wait` so the
// weight fetch overlaps the upstream `qkv_gate` tail via Blackwell PDL; all step-produced inputs
// (`queries`, `slots`, `cos`/`sin`, Q/K/V) are read after the wait.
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

    // Prefetch the RMSNorm gain before waiting on the upstream grid: `q_weight`/`k_weight` are
    // model parameters that no kernel of the step writes, and `col_base < 256` keeps the load in
    // bounds for every lane regardless of whether this `(token, head)` has work.
    float w[8];
    {
        const __nv_bfloat16* w_ptr = is_q ? q_weight : k_weight;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[i]);
            w[2 * i + 0] = centred ? (wf.x + 1.0f) : wf.x;
            w[2 * i + 1] = centred ? (wf.y + 1.0f) : wf.y;
        }
    }

    // Before `griddepcontrol.wait` this grid reads only model parameters and constants and writes
    // nothing: every buffer produced within the step (`queries`, `slots`, `cos`/`sin`, `query`,
    // `key`, `value`) is visible only after the wait, and the outputs may still be in use by a
    // predecessor until then.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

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

    // Split-half RoPE factors for this lane's rotated channels. `cos`/`sin` are produced within
    // the step, so they use coherent loads rather than the read-only path.
    float cs[8];
    float sn[8];
    if (do_work && is_rot) {
        const float* cos_row = cos + static_cast<int64_t>(src_tok) * pairs + p_col;
        const float* sin_row = sin + static_cast<int64_t>(src_tok) * pairs + p_col;
        if (aligned_cs) {
            const float4 c0 = *reinterpret_cast<const float4*>(cos_row);
            const float4 c1 = *reinterpret_cast<const float4*>(cos_row + 4);
            const float4 s0 = *reinterpret_cast<const float4*>(sin_row);
            const float4 s1 = *reinterpret_cast<const float4*>(sin_row + 4);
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
    (void)kv_heads;
    (void)head_dim;
    rope_kv_stage_256_warp(
        query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,
        value_cache, key_written, value_written, q_token_stride, k_token_stride, v_token_stride,
        cache_page_stride, cache_pos_stride, cache_head_stride, q_heads, pairs, page, span,
        centred, eps, static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        static_cast<int32_t>(threadIdx.x));
}

// Zero-smem specialized `head_dim == 256` 4-warp variant (`tokens % 4 == 0`, `tokens >= 64`):
// packs 4 consecutive tokens per CTA to unlock 100% SM warp occupancy and cut CTA launches 4x.
// Grid: `(tokens / 4, q_heads + kv_heads, 1)`, Block: `128` threads.
extern "C" __global__ void __launch_bounds__(128) evoserve_rope_kv_stage_256_w4_bf16(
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
    (void)kv_heads;
    (void)head_dim;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 2) + warp;
    rope_kv_stage_256_warp(
        query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,
        value_cache, key_written, value_written, q_token_stride, k_token_stride, v_token_stride,
        cache_page_stride, cache_pos_stride, cache_head_stride, q_heads, pairs, page, span,
        centred, eps, slot_idx, static_cast<int32_t>(blockIdx.y), lane);
}

// Grid: `(tokens, q_heads + kv_heads, 1)`, Block: `32` threads (1 warp).
extern "C" __global__ void __launch_bounds__(32) evoserve_rope_kv_stage_bf16(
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
    (void)kv_heads;
    __shared__ float s_norm[512];

    const int32_t slot_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t head_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);

    // Before `griddepcontrol.wait` this grid reads and writes nothing: `queries`, `slots`,
    // `cos`/`sin` and Q/K/V are produced within the step and become visible only after the wait.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    if (head_idx < q_heads) {
        __nv_bfloat16* dst_row =
            staged_q + (static_cast<int64_t>(slot_idx) * q_heads + head_idx) * head_dim;

        int32_t src_tok = slot_idx;
        if (span > 1) {
            const int32_t row = slot_idx / span;
            const int32_t place = slot_idx - row * span;
            int32_t count = static_cast<int32_t>(queries[row]);
            if (count > span) {
                count = span;
            }
            if (count < 0) {
                count = 0;
            }
            const int32_t shift = span - count;
            if (place < shift) {
                // Zero-fill leading padding slots before the row's staged queries.
                if (head_dim == 256 && ((reinterpret_cast<uintptr_t>(dst_row) & 15) == 0)) {
                    *reinterpret_cast<uint4*>(dst_row + (lane << 3)) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
                    for (int32_t c = lane; c < head_dim; c += 32) {
                        dst_row[c] = zero;
                    }
                }
                return;
            }
            src_tok = row * span + (place - shift);
        }

        const __nv_bfloat16* src_row =
            query + static_cast<int64_t>(src_tok) * q_token_stride +
            static_cast<int64_t>(head_idx) * head_dim;
        const float* cos_row = cos + static_cast<int64_t>(src_tok) * pairs;
        const float* sin_row = sin + static_cast<int64_t>(src_tok) * pairs;
        norm_rope_head_bf16(
            src_row,
            q_weight,
            cos_row,
            sin_row,
            dst_row,
            head_dim,
            pairs,
            centred,
            eps,
            lane,
            s_norm);
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    // KV head: normalize + rotate K and copy V directly into paged cache.
    const int32_t kv_h = head_idx - q_heads;
    const int32_t slot = static_cast<int32_t>(slots[slot_idx]);
    if (slot < 0) {
        return;
    }
    const int32_t page_of = slot / page;
    const int32_t offset_of = slot - page_of * page;
    const int64_t cache_off =
        static_cast<int64_t>(page_of) * cache_page_stride +
        static_cast<int64_t>(offset_of) * cache_pos_stride +
        static_cast<int64_t>(kv_h) * cache_head_stride;

    const __nv_bfloat16* k_src =
        key + static_cast<int64_t>(slot_idx) * k_token_stride +
        static_cast<int64_t>(kv_h) * head_dim;
    const __nv_bfloat16* v_src =
        value + static_cast<int64_t>(slot_idx) * v_token_stride +
        static_cast<int64_t>(kv_h) * head_dim;
    const float* cos_row = cos + static_cast<int64_t>(slot_idx) * pairs;
    const float* sin_row = sin + static_cast<int64_t>(slot_idx) * pairs;

    norm_rope_head_bf16(
        k_src,
        k_weight,
        cos_row,
        sin_row,
        key_cache + cache_off,
        head_dim,
        pairs,
        centred,
        eps,
        lane,
        s_norm);

    __nv_bfloat16* v_dst = value_cache + cache_off;
    if (head_dim == 256 && ((reinterpret_cast<uintptr_t>(v_src) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(v_dst) & 15) == 0)) {
        *reinterpret_cast<uint4*>(v_dst + (lane << 3)) =
            *reinterpret_cast<const uint4*>(v_src + (lane << 3));
    } else {
        for (int32_t c = lane; c < head_dim; c += 32) {
            v_dst[c] = v_src[c];
        }
    }

    if (kv_h == 0 && lane == 0) {
        key_written[page_of] = 1;
        value_written[page_of] = 1;
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Grid: `(tokens, ceil(width / 256), 1)`, Block: `32` threads (1 warp, 8 elements/lane).
extern "C" __global__ void __launch_bounds__(32) evoserve_gated_scatter_bf16(
    const __nv_bfloat16* __restrict__ attended,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ queries,
    __nv_bfloat16* __restrict__ out,
    int64_t gate_row_stride,
    int32_t width,
    int32_t span) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t col_base = static_cast<int32_t>(blockIdx.y) * 256 + (lane << 3);
    if (col_base >= width) {
        return;
    }

    // Before `griddepcontrol.wait` this grid reads only constants and writes nothing: `queries`,
    // `gate` (the `qkv_gate` output) and `attended` are all produced within the step and become
    // visible only after the wait, and `out` may still be in use by a predecessor until then.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    int32_t src_tok = tok;
    bool valid = true;
    if (span > 1) {
        const int32_t row = tok / span;
        const int32_t place = tok - row * span;
        int32_t count = static_cast<int32_t>(queries[row]);
        if (count > span) {
            count = span;
        }
        if (count < 0) {
            count = 0;
        }
        if (place >= count) {
            valid = false;
        } else {
            const int32_t shift = span - count;
            src_tok = row * span + place + shift;
        }
    }

    __nv_bfloat16* dst_row = out + static_cast<int64_t>(tok) * width;
    const bool vec8 =
        (col_base + 8 <= width) && ((width & 7) == 0) && ((gate_row_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(attended) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15) == 0);

    float sig[8];
    const __nv_bfloat16* gate_row = gate + static_cast<int64_t>(tok) * gate_row_stride;
    if (valid && vec8) {
        const uint4 gv = *reinterpret_cast<const uint4*>(gate_row + col_base);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(g2[i]);
            sig[2 * i] = sigmoid_f32(gf.x);
            sig[2 * i + 1] = sigmoid_f32(gf.y);
        }
    }

    if (!valid) {
        if (vec8) {
            *reinterpret_cast<uint4*>(dst_row + col_base) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const __nv_bfloat16 zero = __float2bfloat16(0.0f);
            for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
                dst_row[col_base + j] = zero;
            }
        }
        return;
    }

    const __nv_bfloat16* att_row = attended + static_cast<int64_t>(src_tok) * width;

    if (vec8) {
        const uint4 vv = *reinterpret_cast<const uint4*>(att_row + col_base);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        uint4 ov;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __bfloat1622float2(v2[i]);
            o2[i] = __floats2bfloat162_rn(sig[2 * i] * vf.x, sig[2 * i + 1] * vf.y);
        }
        *reinterpret_cast<uint4*>(dst_row + col_base) = ov;
    } else {
        for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
            const float v = __bfloat162float(att_row[col_base + j]);
            const float g = __bfloat162float(gate_row[col_base + j]);
            dst_row[col_base + j] = __float2bfloat16(sigmoid_f32(g) * v);
        }
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// 4-warp (`128`-thread = 1024 columns/CTA) variant of `evoserve_gated_scatter_bf16` for larger
// batches (`tokens >= 128`, `width >= 1024`), cutting CTA count 4x and doubling SM warp occupancy.
// Grid: `(tokens, ceil(width / 1024), 1)`, Block: `128` threads.
extern "C" __global__ void __launch_bounds__(128) evoserve_gated_scatter_w4_bf16(
    const __nv_bfloat16* __restrict__ attended,
    const __nv_bfloat16* __restrict__ gate,
    const uint32_t* __restrict__ queries,
    __nv_bfloat16* __restrict__ out,
    int64_t gate_row_stride,
    int32_t width,
    int32_t span) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col_base = static_cast<int32_t>(blockIdx.y) * 1024 + (tid << 3);
    const bool active = col_base < width;

    // Before `griddepcontrol.wait` this grid reads only constants and writes nothing: `queries`,
    // `gate` (the `qkv_gate` output) and `attended` are all produced within the step and become
    // visible only after the wait, and `out` may still be in use by a predecessor until then.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    int32_t src_tok = tok;
    bool valid = true;
    if (span > 1) {
        const int32_t row = tok / span;
        const int32_t place = tok - row * span;
        int32_t count = static_cast<int32_t>(queries[row]);
        if (count > span) count = span;
        if (count < 0) count = 0;
        if (place >= count) {
            valid = false;
        } else {
            const int32_t shift = span - count;
            src_tok = row * span + place + shift;
        }
    }

    __nv_bfloat16* dst_row = out + static_cast<int64_t>(tok) * width;
    const bool vec8 =
        active && (col_base + 8 <= width) && ((width & 7) == 0) && ((gate_row_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(attended) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out) & 15) == 0);

    float sig[8];
    const __nv_bfloat16* gate_row = gate + static_cast<int64_t>(tok) * gate_row_stride;
    if (valid && vec8) {
        const uint4 gv = *reinterpret_cast<const uint4*>(gate_row + col_base);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(g2[i]);
            sig[2 * i] = sigmoid_f32(gf.x);
            sig[2 * i + 1] = sigmoid_f32(gf.y);
        }
    }

    if (active) {
        if (!valid) {
            if (vec8) {
                *reinterpret_cast<uint4*>(dst_row + col_base) = make_uint4(0u, 0u, 0u, 0u);
            } else {
                const __nv_bfloat16 zero = __float2bfloat16(0.0f);
                for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
                    dst_row[col_base + j] = zero;
                }
            }
        } else {
            const __nv_bfloat16* att_row = attended + static_cast<int64_t>(src_tok) * width;
            if (vec8) {
                const uint4 vv = *reinterpret_cast<const uint4*>(att_row + col_base);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                uint4 ov;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 vf = __bfloat1622float2(v2[i]);
                    o2[i] = __floats2bfloat162_rn(sig[2 * i] * vf.x, sig[2 * i + 1] * vf.y);
                }
                *reinterpret_cast<uint4*>(dst_row + col_base) = ov;
            } else {
                for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
                    const float v = __bfloat162float(att_row[col_base + j]);
                    const float g = __bfloat162float(gate_row[col_base + j]);
                    dst_row[col_base + j] = __float2bfloat16(sigmoid_f32(g) * v);
                }
            }
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
