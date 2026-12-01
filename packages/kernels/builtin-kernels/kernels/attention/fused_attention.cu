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
//
// Every step-produced input (`queries`, `slots`, `cos`/`sin`, Q/K/V, `attended`, `gate`) is read
// only after `griddepcontrol.wait`, with ordinary coherent loads, so none is `__restrict__`: the
// compiler would otherwise turn their reads into read-only-path (`ld.global.nc`) loads, which may
// be served from a non-coherent line fetched before the predecessor's writes and which `ptxas` may
// move above the wait. The RMSNorm gains are model parameters and keep `__ldg`.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
    const __nv_bfloat16* src_row,
    const __nv_bfloat16* __restrict__ weight,
    const float* cos_row,
    const float* sin_row,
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
    const __nv_bfloat16* query,
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* cos,
    const float* sin,
    const uint32_t* queries,
    const uint32_t* slots,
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

__device__ __forceinline__ uint32_t pack_fp8_e4m3_4(float a, float b, float c, float d) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Applies optional RoPE (`rope_mode`: 0 = None, 1 = Halves, 2 = Pairs) in-place to a warp's
// `head_dim == 128` normalized head vector (4 elements/lane). All 32 lanes must enter together.
__device__ __forceinline__ void apply_rope_128(
    float (&y)[4],
    const float* cos,
    const float* sin,
    int32_t src_tok,
    int32_t pairs,
    int32_t rope_mode,
    int32_t lane) {
    if (rope_mode == 2) {
        // Adjacent-pair (interleaved) RoPE: lane owns pairs `2*lane` and `2*lane + 1`, so no
        // warp shuffle is needed.
        const int32_t pair_base = lane << 1;
        if (pair_base < pairs) {
            const float* cos_row = cos + static_cast<int64_t>(src_tok) * pairs + pair_base;
            const float* sin_row = sin + static_cast<int64_t>(src_tok) * pairs + pair_base;
            float c0, c1, s0, s1;
            if ((pair_base + 1 < pairs) &&
                ((reinterpret_cast<uintptr_t>(cos_row) & 7u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(sin_row) & 7u) == 0u)) {
                const float2 cv = *reinterpret_cast<const float2*>(cos_row);
                const float2 sv = *reinterpret_cast<const float2*>(sin_row);
                c0 = cv.x;
                c1 = cv.y;
                s0 = sv.x;
                s1 = sv.y;
            } else {
                c0 = cos_row[0];
                s0 = sin_row[0];
                c1 = (pair_base + 1 < pairs) ? cos_row[1] : 1.0f;
                s1 = (pair_base + 1 < pairs) ? sin_row[1] : 0.0f;
            }
            const float y0 = y[0];
            const float y1 = y[1];
            y[0] = y0 * c0 - y1 * s0;
            y[1] = y1 * c0 + y0 * s0;
            if (pair_base + 1 < pairs) {
                const float y2 = y[2];
                const float y3 = y[3];
                y[2] = y2 * c1 - y3 * s1;
                y[3] = y3 * c1 + y2 * s1;
            }
        }
    } else if (rope_mode == 1) {
        // Split-half RoPE (`pairs % 4 == 0`): lane holds 4 consecutive channels, so partners live
        // at `lane +/- (pairs / 4)` and exchange via `__shfl_sync`.
        const int32_t col_base = lane << 2;
        const int32_t pair_lanes = pairs >> 2;
        const bool is_rot = lane < 2 * pair_lanes;
        const bool is_first = lane < pair_lanes;
        const int32_t partner =
            is_first ? (lane + pair_lanes) : (is_rot ? (lane - pair_lanes) : lane);
        float p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = __shfl_sync(0xffffffffu, y[j], partner);
        }
        if (is_rot) {
            const int32_t p_col = is_first ? col_base : (col_base - pairs);
            const float* cos_row = cos + static_cast<int64_t>(src_tok) * pairs + p_col;
            const float* sin_row = sin + static_cast<int64_t>(src_tok) * pairs + p_col;
            float cs[4];
            float sn[4];
            if (((reinterpret_cast<uintptr_t>(cos_row) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(sin_row) & 15u) == 0u)) {
                const float4 cv = *reinterpret_cast<const float4*>(cos_row);
                const float4 sv = *reinterpret_cast<const float4*>(sin_row);
                cs[0] = cv.x;
                cs[1] = cv.y;
                cs[2] = cv.z;
                cs[3] = cv.w;
                sn[0] = sv.x;
                sn[1] = sv.y;
                sn[2] = sv.z;
                sn[3] = sv.w;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    cs[j] = cos_row[j];
                    sn[j] = sin_row[j];
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[j] = is_first ? (y[j] * cs[j] - p[j] * sn[j]) : (y[j] * cs[j] + p[j] * sn[j]);
            }
        }
    }
}

// Zero-smem specialized `head_dim == 128` warp helper (32 lanes x 4 elements/lane) for
// `rope_kv_stage`: supports F32/BF16 norm weights, BF16/unit-scale FP8 E4M3 KV caches,
// BF16/unit-scale FP8 E4M3 staged queries, and None/Halves/Pairs RoPE. Prefetches RMSNorm gains
// via `__ldg` before `griddepcontrol.wait`; every step-produced input (`queries`, `slots`,
// `cos`/`sin`, Q/K/V) is read after the wait.
template <bool kWeightF32, bool kCacheFp8, bool kQueryFp8>
__device__ __forceinline__ void rope_kv_stage_128_warp(
    const __nv_bfloat16* query,
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const uint8_t* __restrict__ q_weight,
    const uint8_t* __restrict__ k_weight,
    const float* cos,
    const float* sin,
    const uint32_t* queries,
    const uint32_t* slots,
    uint8_t* __restrict__ staged_q,
    uint8_t* __restrict__ key_cache,
    uint8_t* __restrict__ value_cache,
    uint8_t* __restrict__ key_written,
    uint8_t* __restrict__ value_written,
    float* __restrict__ key_scale,
    float* __restrict__ value_scale,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t v_token_stride,
    int64_t cache_page_stride,
    int64_t cache_pos_stride,
    int64_t cache_head_stride,
    int64_t num_pages,
    int32_t q_heads,
    int32_t pairs,
    int32_t page,
    int32_t span,
    int32_t rope_mode,
    int32_t centred,
    float eps,
    int32_t slot_idx,
    int32_t head_idx,
    int32_t lane) {
    const int32_t col_base = lane << 2;
    const bool is_q = head_idx < q_heads;

    // Prefetch model-parameter RMSNorm gains before waiting on upstream producers.
    float w[4];
    if constexpr (kWeightF32) {
        const float* wp = reinterpret_cast<const float*>(is_q ? q_weight : k_weight);
        if ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(wp + col_base));
            w[0] = centred ? (wv.x + 1.0f) : wv.x;
            w[1] = centred ? (wv.y + 1.0f) : wv.y;
            w[2] = centred ? (wv.z + 1.0f) : wv.z;
            w[3] = centred ? (wv.w + 1.0f) : wv.w;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float wf = __ldg(wp + col_base + j);
                w[j] = centred ? (wf + 1.0f) : wf;
            }
        }
    } else {
        const __nv_bfloat16* wp =
            reinterpret_cast<const __nv_bfloat16*>(is_q ? q_weight : k_weight);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wp + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(w2[0]);
        const float2 wf1 = __bfloat1622float2(w2[1]);
        w[0] = centred ? (wf0.x + 1.0f) : wf0.x;
        w[1] = centred ? (wf0.y + 1.0f) : wf0.y;
        w[2] = centred ? (wf1.x + 1.0f) : wf1.x;
        w[3] = centred ? (wf1.y + 1.0f) : wf1.y;
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    if (is_q) {
        int32_t src_tok = slot_idx;
        bool is_pad = false;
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

        const int64_t dst_off =
            (static_cast<int64_t>(slot_idx) * q_heads + head_idx) * 128 + col_base;
        if (is_pad) {
            if constexpr (kQueryFp8) {
                *reinterpret_cast<uint32_t*>(staged_q + dst_off) = 0u;
            } else {
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(staged_q) + dst_off) =
                    make_uint2(0u, 0u);
            }
        } else {
            const __nv_bfloat16* src_row =
                query + static_cast<int64_t>(src_tok) * q_token_stride +
                static_cast<int64_t>(head_idx) * 128;
            const uint2 xv = *reinterpret_cast<const uint2*>(src_row + col_base);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 xf0 = __bfloat1622float2(x2[0]);
            const float2 xf1 = __bfloat1622float2(x2[1]);
            float sq = fmaf(xf0.x, xf0.x, 0.0f);
            sq = fmaf(xf0.y, xf0.y, sq);
            sq = fmaf(xf1.x, xf1.x, sq);
            sq = fmaf(xf1.y, xf1.y, sq);
            const float inv = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
            float y[4] = {
                xf0.x * inv * w[0],
                xf0.y * inv * w[1],
                xf1.x * inv * w[2],
                xf1.y * inv * w[3],
            };
            apply_rope_128(y, cos, sin, src_tok, pairs, rope_mode, lane);
            if constexpr (kQueryFp8) {
                *reinterpret_cast<uint32_t*>(staged_q + dst_off) =
                    pack_fp8_e4m3_4(y[0], y[1], y[2], y[3]);
            } else {
                uint2 out;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
                o2[0] = __floats2bfloat162_rn(y[0], y[1]);
                o2[1] = __floats2bfloat162_rn(y[2], y[3]);
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(staged_q) + dst_off) =
                    out;
            }
        }
    } else {
        const uint32_t raw_slot = slots[slot_idx];
        const int64_t slot64 = static_cast<int64_t>(raw_slot);
        if (raw_slot != 0xffffffffu && slot64 < num_pages * static_cast<int64_t>(page)) {
            const int32_t kv_h = head_idx - q_heads;
            int64_t page_of;
            int64_t offset_of;
            if ((page & (page - 1)) == 0) {
                const int32_t page_shift = __ffs(page) - 1;
                page_of = slot64 >> page_shift;
                offset_of = slot64 & (static_cast<int64_t>(page) - 1);
            } else {
                page_of = slot64 / page;
                offset_of = slot64 - page_of * page;
            }
            const int64_t cache_off = page_of * cache_page_stride +
                                      offset_of * cache_pos_stride +
                                      static_cast<int64_t>(kv_h) * cache_head_stride;

            const __nv_bfloat16* k_src =
                key + static_cast<int64_t>(slot_idx) * k_token_stride +
                static_cast<int64_t>(kv_h) * 128;
            const __nv_bfloat16* v_src =
                value + static_cast<int64_t>(slot_idx) * v_token_stride +
                static_cast<int64_t>(kv_h) * 128;

            // Issue K and V loads back-to-back so V conversion/store overlaps K norm+RoPE.
            const uint2 kv = *reinterpret_cast<const uint2*>(k_src + col_base);
            const uint2 vv = *reinterpret_cast<const uint2*>(v_src + col_base);

            if constexpr (kCacheFp8) {
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                const float2 vf0 = __bfloat1622float2(v2[0]);
                const float2 vf1 = __bfloat1622float2(v2[1]);
                *reinterpret_cast<uint32_t*>(value_cache + cache_off + col_base) =
                    pack_fp8_e4m3_4(vf0.x, vf0.y, vf1.x, vf1.y);
            } else {
                __nv_bfloat16* v_dst = reinterpret_cast<__nv_bfloat16*>(value_cache) + cache_off;
                *reinterpret_cast<uint2*>(v_dst + col_base) = vv;
            }

            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const float2 xf0 = __bfloat1622float2(x2[0]);
            const float2 xf1 = __bfloat1622float2(x2[1]);
            float sq = fmaf(xf0.x, xf0.x, 0.0f);
            sq = fmaf(xf0.y, xf0.y, sq);
            sq = fmaf(xf1.x, xf1.x, sq);
            sq = fmaf(xf1.y, xf1.y, sq);
            const float inv = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
            float y[4] = {
                xf0.x * inv * w[0],
                xf0.y * inv * w[1],
                xf1.x * inv * w[2],
                xf1.y * inv * w[3],
            };
            apply_rope_128(y, cos, sin, slot_idx, pairs, rope_mode, lane);

            if constexpr (kCacheFp8) {
                *reinterpret_cast<uint32_t*>(key_cache + cache_off + col_base) =
                    pack_fp8_e4m3_4(y[0], y[1], y[2], y[3]);
            } else {
                __nv_bfloat16* k_dst = reinterpret_cast<__nv_bfloat16*>(key_cache) + cache_off;
                uint2 out;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
                o2[0] = __floats2bfloat162_rn(y[0], y[1]);
                o2[1] = __floats2bfloat162_rn(y[2], y[3]);
                *reinterpret_cast<uint2*>(k_dst + col_base) = out;
            }

            if (kv_h == 0 && lane == 0) {
                if constexpr (kCacheFp8) {
                    key_scale[page_of] = 1.0f;
                    value_scale[page_of] = 1.0f;
                }
                key_written[page_of] = 1;
                value_written[page_of] = 1;
            }
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <int kWarps>
__device__ __forceinline__ void unstage_bf16_impl(
    const __nv_bfloat16* attended,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t src_row_stride,
    int64_t dst_row_stride,
    int32_t width,
    int32_t span) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col_base = static_cast<int32_t>(blockIdx.y) * (kWarps * 256) + (tid << 3);
    const bool active = col_base < width;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    if (active) {
        const int32_t row = tok / span;
        const int32_t place = tok - row * span;
        int32_t count = static_cast<int32_t>(queries[row]);
        if (count > span) count = span;
        if (count < 0) count = 0;
        const bool valid = place < count;

        __nv_bfloat16* dst_row = out + static_cast<int64_t>(tok) * dst_row_stride;
        const bool vec8 =
            (col_base + 8 <= width) && ((src_row_stride & 7) == 0) && ((dst_row_stride & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(attended) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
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
            const int32_t src_tok = row * span + place + (span - count);
            const __nv_bfloat16* att_row =
                attended + static_cast<int64_t>(src_tok) * src_row_stride;
            if (vec8) {
                *reinterpret_cast<uint4*>(dst_row + col_base) =
                    *reinterpret_cast<const uint4*>(att_row + col_base);
            } else {
                for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
                    dst_row[col_base + j] = att_row[col_base + j];
                }
            }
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
    const __nv_bfloat16* query,
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* cos,
    const float* sin,
    const uint32_t* queries,
    const uint32_t* slots,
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
    const __nv_bfloat16* query,
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* cos,
    const float* sin,
    const uint32_t* queries,
    const uint32_t* slots,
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
    const __nv_bfloat16* query,
    const __nv_bfloat16* key,
    const __nv_bfloat16* value,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float* cos,
    const float* sin,
    const uint32_t* queries,
    const uint32_t* slots,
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
    const __nv_bfloat16* attended,
    const __nv_bfloat16* gate,
    const uint32_t* queries,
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
    const __nv_bfloat16* attended,
    const __nv_bfloat16* gate,
    const uint32_t* queries,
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

#define DEFINE_ROPE_KV_128_PAIR(SUFFIX, WEIGHT_F32, CACHE_FP8, QUERY_FP8)                          \
    extern "C" __global__ void __launch_bounds__(32) evoserve_rope_kv_stage_128_##SUFFIX(          \
        const __nv_bfloat16* query,                                                                \
        const __nv_bfloat16* key,                                                                  \
        const __nv_bfloat16* value,                                                                \
        const uint8_t* __restrict__ q_weight,                                                      \
        const uint8_t* __restrict__ k_weight,                                                      \
        const float* cos,                                                                          \
        const float* sin,                                                                          \
        const uint32_t* queries,                                                                   \
        const uint32_t* slots,                                                                     \
        uint8_t* __restrict__ staged_q,                                                            \
        uint8_t* __restrict__ key_cache,                                                           \
        uint8_t* __restrict__ value_cache,                                                         \
        uint8_t* __restrict__ key_written,                                                         \
        uint8_t* __restrict__ value_written,                                                       \
        float* __restrict__ key_scale,                                                             \
        float* __restrict__ value_scale,                                                           \
        int64_t q_token_stride,                                                                    \
        int64_t k_token_stride,                                                                    \
        int64_t v_token_stride,                                                                    \
        int64_t cache_page_stride,                                                                 \
        int64_t cache_pos_stride,                                                                  \
        int64_t cache_head_stride,                                                                 \
        int64_t num_pages,                                                                         \
        int32_t q_heads,                                                                           \
        int32_t pairs,                                                                             \
        int32_t page,                                                                              \
        int32_t span,                                                                              \
        int32_t rope_mode,                                                                         \
        int32_t centred,                                                                           \
        float eps) {                                                                               \
        rope_kv_stage_128_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8>(                                  \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, q_heads, pairs, page, span, rope_mode, centred, eps,     \
            static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),                    \
            static_cast<int32_t>(threadIdx.x));                                                    \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128) evoserve_rope_kv_stage_128_##SUFFIX##_w4(    \
        const __nv_bfloat16* query,                                                                \
        const __nv_bfloat16* key,                                                                  \
        const __nv_bfloat16* value,                                                                \
        const uint8_t* __restrict__ q_weight,                                                      \
        const uint8_t* __restrict__ k_weight,                                                      \
        const float* cos,                                                                          \
        const float* sin,                                                                          \
        const uint32_t* queries,                                                                   \
        const uint32_t* slots,                                                                     \
        uint8_t* __restrict__ staged_q,                                                            \
        uint8_t* __restrict__ key_cache,                                                           \
        uint8_t* __restrict__ value_cache,                                                         \
        uint8_t* __restrict__ key_written,                                                         \
        uint8_t* __restrict__ value_written,                                                       \
        float* __restrict__ key_scale,                                                             \
        float* __restrict__ value_scale,                                                           \
        int64_t q_token_stride,                                                                    \
        int64_t k_token_stride,                                                                    \
        int64_t v_token_stride,                                                                    \
        int64_t cache_page_stride,                                                                 \
        int64_t cache_pos_stride,                                                                  \
        int64_t cache_head_stride,                                                                 \
        int64_t num_pages,                                                                         \
        int32_t q_heads,                                                                           \
        int32_t pairs,                                                                             \
        int32_t page,                                                                              \
        int32_t span,                                                                              \
        int32_t rope_mode,                                                                         \
        int32_t centred,                                                                           \
        float eps) {                                                                               \
        const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;                               \
        const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;                               \
        const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 2) + warp;                   \
        rope_kv_stage_128_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8>(                                  \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, q_heads, pairs, page, span, rope_mode, centred, eps,     \
            slot_idx, static_cast<int32_t>(blockIdx.y), lane);                                     \
    }

DEFINE_ROPE_KV_128_PAIR(f32w_fp8kv_fp8q, true, true, true)
DEFINE_ROPE_KV_128_PAIR(f32w_fp8kv, true, true, false)
DEFINE_ROPE_KV_128_PAIR(f32w_bf16kv, true, false, false)
DEFINE_ROPE_KV_128_PAIR(bf16w_fp8kv_fp8q, false, true, true)
DEFINE_ROPE_KV_128_PAIR(bf16w_fp8kv, false, true, false)
DEFINE_ROPE_KV_128_PAIR(bf16w_bf16kv, false, false, false)

#undef DEFINE_ROPE_KV_128_PAIR

// Grid: `(tokens, ceil(width / 256), 1)`, Block: `32` threads (1 warp, 8 BF16 elements/lane).
extern "C" __global__ void __launch_bounds__(32) evoserve_unstage_bf16(
    const __nv_bfloat16* attended,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t src_row_stride,
    int64_t dst_row_stride,
    int32_t width,
    int32_t span) {
    unstage_bf16_impl<1>(attended, queries, out, src_row_stride, dst_row_stride, width, span);
}

// Grid: `(tokens, ceil(width / 1024), 1)`, Block: `128` threads (4 warps, 8 BF16 elements/lane).
extern "C" __global__ void __launch_bounds__(128) evoserve_unstage_w4_bf16(
    const __nv_bfloat16* attended,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t src_row_stride,
    int64_t dst_row_stride,
    int32_t width,
    int32_t span) {
    unstage_bf16_impl<4>(attended, queries, out, src_row_stride, dst_row_stride, width, span);
}

// Grid: `(rows, ceil(width / 1024), 1)`, Block: `128` threads (4 warps, 8 BF16 elements/lane).
// Shifts right-aligned staged attention outputs back to left-aligned token order in place,
// zeroing slots past `queries[row]`. Full-span rows (`queries[row] >= span`) are already aligned
// and return immediately without touching `out`, eliminating the intermediate copy and HBM traffic.
extern "C" __global__ void __launch_bounds__(128) evoserve_unstage_inplace_bf16(
    __nv_bfloat16* out,
    const uint32_t* queries,
    int64_t row_stride,
    int32_t width,
    int32_t span) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col_base = static_cast<int32_t>(blockIdx.y) * 1024 + (tid << 3);
    const bool active = col_base < width;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    if (active) {
        int32_t count = static_cast<int32_t>(queries[row]);
        if (count < 0) count = 0;
        if (count < span) {
            const int32_t shift = span - count;
            const int64_t base = static_cast<int64_t>(row) * span;
            const bool vec8 =
                (col_base + 8 <= width) && ((row_stride & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
            if (vec8) {
                for (int32_t place = 0; place < count; ++place) {
                    __nv_bfloat16* dst = out + (base + place) * row_stride + col_base;
                    const __nv_bfloat16* src = out + (base + place + shift) * row_stride + col_base;
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                }
                const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
                for (int32_t place = count; place < span; ++place) {
                    __nv_bfloat16* dst = out + (base + place) * row_stride + col_base;
                    *reinterpret_cast<uint4*>(dst) = zero4;
                }
            } else {
                for (int32_t place = 0; place < count; ++place) {
                    __nv_bfloat16* dst = out + (base + place) * row_stride + col_base;
                    const __nv_bfloat16* src = out + (base + place + shift) * row_stride + col_base;
                    for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
                        dst[j] = src[j];
                    }
                }
                const __nv_bfloat16 zero = __float2bfloat16(0.0f);
                for (int32_t place = count; place < span; ++place) {
                    __nv_bfloat16* dst = out + (base + place) * row_stride + col_base;
                    for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
                        dst[j] = zero;
                    }
                }
            }
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
