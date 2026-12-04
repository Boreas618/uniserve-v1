// SPDX-License-Identifier: Apache-2.0
//
// Fused attention pre- and post-processing BF16/FP8 CUDA kernels:
//
// 1. `hlse_rope_kv_stage_bf16` / `hlse_rope_kv_stage_256_*` / `hlse_rope_kv_stage_128_*`:
//    Fuses Q/K per-head RMSNorm + optional RoPE (split-half or adjacent-pair) + paged K/V cache
//    write (including page initialization flags and unit FP8 scales) + verification query
//    right-alignment staging into a single PDL launch.
//
// 2. `hlse_gated_scatter_bf16` / `hlse_gated_scatter_w4_bf16`:
//    Fuses verification output left-alignment un-staging (zeroing padding tokens past
//    `queries[row]`) + sigmoid output gating `attended * sigmoid(gate)` into a single PDL launch.
//
// 3. `hlse_unstage_bf16` / `hlse_unstage_w4_bf16` / `hlse_unstage_inplace_bf16`:
//    Left-aligns staged verification attention outputs back to token order.
//
// PDL contract:
// - Before `griddepcontrol.wait`, only model-parameter RMSNorm gains (`q_weight`, `k_weight`) are
//   loaded via read-only loads (`__ldg` / `ld.global.nc`), pinned above the wait with
//   `pin_before_wait` so `ptxas` never sinks the static weight fetch below `ACQBULK`.
// - Every step-produced input (`queries`, `slots`, `cos`/`sin`, Q/K/V, `attended`, `gate`) is read
//   strictly after `griddepcontrol.wait` through coherent `ld.global` instructions on laundered
//   addresses (`ld_global_*`), so `ptxas` emits global-space `LDG.E` (never generic `LD` and never
//   non-coherent `ld.global.nc`) and cannot hoist any step-data load above the wait.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "hlse_pdl.h"

#ifndef HLSE_ROPE_MODE
#define HLSE_ROPE_MODE -1
#endif

#ifndef HLSE_CENTRED
#define HLSE_CENTRED -1
#endif

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Forces `ptxas` to keep pre-wait read-only weight loads above `griddepcontrol.wait` (`ACQBULK`)
// via an impossible-trap data dependency (`never` is a guaranteed non-null weight base pointer).
__device__ __forceinline__ void pin_before_wait(uint32_t dep, uint64_t never) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
        "and.pred a, a, b; @a trap; }"
        :: "r"(dep), "l"(never)
        : "memory");
#else
    (void)dep;
    (void)never;
#endif
}

// Opaque post-wait address barrier: prevents `nvcc`/`ptxas` from hoisting dependent `ld.global`
// loads above `griddepcontrol.wait` while preserving register provenance for the PTX PDL verifier.
template <typename T>
__device__ __forceinline__ uint64_t launder_global_addr(const T* p) {
    uint64_t addr = reinterpret_cast<uint64_t>(p);
    asm volatile("" : "+l"(addr));
    return addr;
}

__device__ __forceinline__ uint32_t ld_global_u32(uint64_t addr) {
    uint32_t v;
    asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ float ld_global_f32(uint64_t addr) {
    float v;
    asm("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_v2(uint64_t addr) {
    uint2 v;
    asm("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(addr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_v4(uint64_t addr) {
    uint4 v;
    asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(addr));
    return v;
}

__device__ __forceinline__ float2 ld_global_f2(uint64_t addr) {
    float2 v;
    asm("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(addr));
    return v;
}

__device__ __forceinline__ float4 ld_global_f4(uint64_t addr) {
    float4 v;
    asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(addr));
    return v;
}

// Single-instruction 256-bit read-only preload on Blackwell (`sm_100a`) for 8 aligned F32 gains.
__device__ __forceinline__ void ld_nc_f32x8(const float* p, float (&out)[8]) {
#if __CUDA_ARCH__ >= 1000
    uint64_t q0, q1, q2, q3;
    asm("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
        : "l"(p));
    out[0] = __uint_as_float(static_cast<uint32_t>(q0));
    out[1] = __uint_as_float(static_cast<uint32_t>(q0 >> 32));
    out[2] = __uint_as_float(static_cast<uint32_t>(q1));
    out[3] = __uint_as_float(static_cast<uint32_t>(q1 >> 32));
    out[4] = __uint_as_float(static_cast<uint32_t>(q2));
    out[5] = __uint_as_float(static_cast<uint32_t>(q2 >> 32));
    out[6] = __uint_as_float(static_cast<uint32_t>(q3));
    out[7] = __uint_as_float(static_cast<uint32_t>(q3 >> 32));
#else
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
#endif
}

// Exact unsigned integer division `n / d` for `0 <= n < 2^31` and `d >= 2` using host-precomputed
// `(mul, shift)` (`l = ceil(log2(d))`, `mul = ceil(2^(31 + l) / d)`, `shift = l - 1`).
__device__ __forceinline__ int32_t fast_div_u31(int32_t n, uint32_t mul, uint32_t shift) {
    return static_cast<int32_t>(__umulhi(static_cast<uint32_t>(n), mul) >> shift);
}

__device__ __forceinline__ bool resolve_centred(int32_t centred) {
#if HLSE_CENTRED == 0
    (void)centred;
    return false;
#elif HLSE_CENTRED == 1
    (void)centred;
    return true;
#else
    return centred != 0;
#endif
}

__device__ __forceinline__ uint32_t pack_fp8_e4m3_4(float a, float b, float c, float d) {
    const __nv_fp8x2_storage_t lo =
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi =
        __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint2 pack_fp8_e4m3_8(const float y[8]) {
    return make_uint2(
        pack_fp8_e4m3_4(y[0], y[1], y[2], y[3]),
        pack_fp8_e4m3_4(y[4], y[5], y[6], y[7]));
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
        const uint4 xv = ld_global_v4(launder_global_addr(src_row + col_base));
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight + col_base));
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
                const float c = ld_global_f32(launder_global_addr(cos_row + p_col + j));
                const float s = ld_global_f32(launder_global_addr(sin_row + p_col + j));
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
        const float wf = __bfloat162float(__ldg(weight + c));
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
// `rope_kv_stage`: prefetches and pins the `q_weight`/`k_weight` gain BEFORE `griddepcontrol.wait`
// so the weight fetch overlaps the upstream `qkv_gate` tail via Blackwell PDL, and computes
// `(row, place)` before the wait with a power-of-2 shift fast path. All step-produced inputs
// (`queries`, `slots`, `cos`/`sin`, Q/K/V) are read strictly after the wait via coherent
// `ld_global_*`.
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
    // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(q_weight);
    HLSE_PDL_CONSTANT(k_weight);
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
    const bool is_centred = resolve_centred(centred);

    // Precompute `(row, place)` before the wait using a shift when `span` is a power of two.
    int32_t row = 0;
    int32_t place = 0;
    if (is_q && span > 1) {
        if ((span & (span - 1)) == 0) {
            const int32_t span_shift = __ffs(span) - 1;
            row = slot_idx >> span_shift;
            place = slot_idx & (span - 1);
        } else {
            row = slot_idx / span;
            place = slot_idx - row * span;
        }
    }

    // Prefetch and pin the RMSNorm gain before waiting on the upstream grid.
    float w[8];
    uint32_t pin_dep = 0u;
    {
        const __nv_bfloat16* w_ptr = is_q ? q_weight : k_weight;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[i]);
            w[2 * i + 0] = is_centred ? (wf.x + 1.0f) : wf.x;
            w[2 * i + 1] = is_centred ? (wf.y + 1.0f) : wf.y;
        }
        pin_dep = wv.x ^ wv.w;
    }
    pin_before_wait(pin_dep, reinterpret_cast<uint64_t>(k_weight));

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (is_q) {
        int32_t src_tok = slot_idx;
        bool is_pad = false;
        if (span > 1) {
            int32_t count =
                static_cast<int32_t>(ld_global_u32(launder_global_addr(queries + row)));
            if (count > span) count = span;
            if (count < 0) count = 0;
            const int32_t shift = span - count;
            if (place < shift) {
                is_pad = true;
            } else {
                src_tok = row * span + (place - shift);
            }
        }

        __nv_bfloat16* dst_row =
            staged_q + (static_cast<int64_t>(slot_idx) * q_heads + head_idx) * 256;
        if (is_pad) {
            *reinterpret_cast<uint4*>(dst_row + col_base) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const __nv_bfloat16* src_row =
                query + static_cast<int64_t>(src_tok) * q_token_stride +
                static_cast<int64_t>(head_idx) * 256;
            // Issue Q and cos/sin coherent loads back-to-back to overlap memory latency.
            const uint4 xv = ld_global_v4(launder_global_addr(src_row + col_base));
            float cs[8];
            float sn[8];
            if (is_rot) {
                const float* cos_row = cos + static_cast<int64_t>(src_tok) * pairs + p_col;
                const float* sin_row = sin + static_cast<int64_t>(src_tok) * pairs + p_col;
                if (aligned_cs) {
                    const float4 c0 = ld_global_f4(launder_global_addr(cos_row));
                    const float4 c1 = ld_global_f4(launder_global_addr(cos_row + 4));
                    const float4 s0 = ld_global_f4(launder_global_addr(sin_row));
                    const float4 s1 = ld_global_f4(launder_global_addr(sin_row + 4));
                    cs[0] = c0.x; cs[1] = c0.y; cs[2] = c0.z; cs[3] = c0.w;
                    cs[4] = c1.x; cs[5] = c1.y; cs[6] = c1.z; cs[7] = c1.w;
                    sn[0] = s0.x; sn[1] = s0.y; sn[2] = s0.z; sn[3] = s0.w;
                    sn[4] = s1.x; sn[5] = s1.y; sn[6] = s1.z; sn[7] = s1.w;
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        cs[j] = ld_global_f32(launder_global_addr(cos_row + j));
                        sn[j] = ld_global_f32(launder_global_addr(sin_row + j));
                    }
                }
            }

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
    } else {
        const int32_t slot =
            static_cast<int32_t>(ld_global_u32(launder_global_addr(slots + slot_idx)));
        if (slot >= 0) {
            const int32_t kv_h = head_idx - q_heads;
            int32_t page_of;
            int32_t offset_of;
            if ((page & (page - 1)) == 0) {
                const int32_t page_shift = __ffs(page) - 1;
                page_of = slot >> page_shift;
                offset_of = slot & (page - 1);
            } else {
                page_of = slot / page;
                offset_of = slot - page_of * page;
            }
            const int64_t cache_off = static_cast<int64_t>(page_of) * cache_page_stride +
                                      static_cast<int64_t>(offset_of) * cache_pos_stride +
                                      static_cast<int64_t>(kv_h) * cache_head_stride;
            const __nv_bfloat16* k_src =
                key + static_cast<int64_t>(slot_idx) * k_token_stride +
                static_cast<int64_t>(kv_h) * 256;
            const __nv_bfloat16* v_src =
                value + static_cast<int64_t>(slot_idx) * v_token_stride +
                static_cast<int64_t>(kv_h) * 256;

            // Issue K, V, and cos/sin loads back-to-back to overlap V copy + cos/sin fetch with
            // K's RMSNorm + RoPE math.
            const uint4 kv = ld_global_v4(launder_global_addr(k_src + col_base));
            const uint4 vv = ld_global_v4(launder_global_addr(v_src + col_base));
            float cs[8];
            float sn[8];
            if (is_rot) {
                const float* cos_row = cos + static_cast<int64_t>(slot_idx) * pairs + p_col;
                const float* sin_row = sin + static_cast<int64_t>(slot_idx) * pairs + p_col;
                if (aligned_cs) {
                    const float4 c0 = ld_global_f4(launder_global_addr(cos_row));
                    const float4 c1 = ld_global_f4(launder_global_addr(cos_row + 4));
                    const float4 s0 = ld_global_f4(launder_global_addr(sin_row));
                    const float4 s1 = ld_global_f4(launder_global_addr(sin_row + 4));
                    cs[0] = c0.x; cs[1] = c0.y; cs[2] = c0.z; cs[3] = c0.w;
                    cs[4] = c1.x; cs[5] = c1.y; cs[6] = c1.z; cs[7] = c1.w;
                    sn[0] = s0.x; sn[1] = s0.y; sn[2] = s0.z; sn[3] = s0.w;
                    sn[4] = s1.x; sn[5] = s1.y; sn[6] = s1.z; sn[7] = s1.w;
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        cs[j] = ld_global_f32(launder_global_addr(cos_row + j));
                        sn[j] = ld_global_f32(launder_global_addr(sin_row + j));
                    }
                }
            }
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
    }
}

// Coherent RoPE factor preload helper for `head_dim == 128`, 32 lanes/head (4 elements/lane).
// Issued immediately alongside the Q/K load so `cos`/`sin` latency overlaps RMSNorm reduction.
struct Rope32Factors {
    float cs[4];
    float sn[4];
};

template <int kRopeMode>
__device__ __forceinline__ Rope32Factors load_rope_128_v32(
    const float* cos,
    const float* sin,
    int32_t tok,
    int32_t pairs,
    int32_t rope_mode,
    int32_t lane) {
    Rope32Factors r;
    const int32_t mode = (kRopeMode >= 0) ? kRopeMode : rope_mode;
    if (mode == 2) {
        const int32_t pair_base = lane << 1;
        if (pair_base < pairs) {
            const float* cos_row = cos + static_cast<int64_t>(tok) * pairs + pair_base;
            const float* sin_row = sin + static_cast<int64_t>(tok) * pairs + pair_base;
            if ((pair_base + 1 < pairs) && ((pairs & 1) == 0)) {
                const float2 cv = ld_global_f2(launder_global_addr(cos_row));
                const float2 sv = ld_global_f2(launder_global_addr(sin_row));
                r.cs[0] = cv.x; r.cs[1] = cv.y;
                r.sn[0] = sv.x; r.sn[1] = sv.y;
            } else {
                r.cs[0] = ld_global_f32(launder_global_addr(cos_row));
                r.sn[0] = ld_global_f32(launder_global_addr(sin_row));
                r.cs[1] = (pair_base + 1 < pairs)
                              ? ld_global_f32(launder_global_addr(cos_row + 1))
                              : 1.0f;
                r.sn[1] = (pair_base + 1 < pairs)
                              ? ld_global_f32(launder_global_addr(sin_row + 1))
                              : 0.0f;
            }
        }
    } else if (mode == 1) {
        const int32_t col_base = lane << 2;
        const int32_t pair_lanes = pairs >> 2;
        if (lane < 2 * pair_lanes) {
            const bool is_first = lane < pair_lanes;
            const int32_t p_col = is_first ? col_base : (col_base - pairs);
            const float* cos_row = cos + static_cast<int64_t>(tok) * pairs + p_col;
            const float* sin_row = sin + static_cast<int64_t>(tok) * pairs + p_col;
            const float4 cv = ld_global_f4(launder_global_addr(cos_row));
            const float4 sv = ld_global_f4(launder_global_addr(sin_row));
            r.cs[0] = cv.x; r.cs[1] = cv.y; r.cs[2] = cv.z; r.cs[3] = cv.w;
            r.sn[0] = sv.x; r.sn[1] = sv.y; r.sn[2] = sv.z; r.sn[3] = sv.w;
        }
    }
    return r;
}

template <int kRopeMode>
__device__ __forceinline__ void apply_rope_128_v32(
    float (&y)[4],
    const Rope32Factors& r,
    int32_t pairs,
    int32_t rope_mode,
    int32_t lane) {
    const int32_t mode = (kRopeMode >= 0) ? kRopeMode : rope_mode;
    if (mode == 2) {
        const int32_t pair_base = lane << 1;
        if (pair_base < pairs) {
            const float y0 = y[0];
            const float y1 = y[1];
            y[0] = y0 * r.cs[0] - y1 * r.sn[0];
            y[1] = y1 * r.cs[0] + y0 * r.sn[0];
            if (pair_base + 1 < pairs) {
                const float y2 = y[2];
                const float y3 = y[3];
                y[2] = y2 * r.cs[1] - y3 * r.sn[1];
                y[3] = y3 * r.cs[1] + y2 * r.sn[1];
            }
        }
    } else if (mode == 1) {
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
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[j] = is_first ? (y[j] * r.cs[j] - p[j] * r.sn[j])
                                : (y[j] * r.cs[j] + p[j] * r.sn[j]);
            }
        }
    }
}

// Verifies that a caller-supplied write slot `raw_slot` matches token `tok`'s own writable slot
// in the layer's page table (`tables`, `writable`, `offsets`, `lengths`, `queries`), returning
// `0xffffffffu` otherwise. Bit-exact with `_own_slots_kernel` in `kv_write.py`, using an O(1)
// strided row lookup verified against `offsets[row] <= tok < offsets[row + 1]` with an exact
// bisection fallback for non-uniform packed steps.
__device__ __forceinline__ uint32_t verify_owned_slot(
    uint32_t raw_slot,
    int32_t tok,
    const uint32_t* tables,
    const uint32_t* writable,
    const uint32_t* offsets,
    const uint32_t* lengths,
    const uint32_t* queries,
    int32_t table_rows,
    int64_t table_width,
    int32_t page,
    uint32_t page_mul,
    uint32_t page_shift,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift) {
    if (raw_slot == 0xffffffffu || table_rows <= 0) {
        return 0xffffffffu;
    }
    const int64_t t64 = static_cast<int64_t>(tok);
    int32_t row = -1;
    if (span > 1) {
        const int32_t cand = fast_div_u31(tok, span_mul, span_shift);
        if (cand < table_rows) {
            const int64_t s0 =
                static_cast<int64_t>(ld_global_u32(launder_global_addr(offsets + cand)));
            const int64_t s1 =
                static_cast<int64_t>(ld_global_u32(launder_global_addr(offsets + cand + 1)));
            if (s0 <= t64 && t64 < s1) {
                row = cand;
            }
        }
    } else if (span == 1 && tok < table_rows) {
        const int64_t s0 =
            static_cast<int64_t>(ld_global_u32(launder_global_addr(offsets + tok)));
        const int64_t s1 =
            static_cast<int64_t>(ld_global_u32(launder_global_addr(offsets + tok + 1)));
        if (s0 <= t64 && t64 < s1) {
            row = tok;
        }
    }
    if (row < 0) {
        int32_t low = 0;
        int32_t high = table_rows - 1;
        while (low < high) {
            const int32_t mid = (low + high + 1) >> 1;
            const int64_t begins =
                static_cast<int64_t>(ld_global_u32(launder_global_addr(offsets + mid)));
            if (begins <= t64) {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        row = low;
    }

    const int64_t start =
        static_cast<int64_t>(ld_global_u32(launder_global_addr(offsets + row)));
    const int64_t q_cnt =
        static_cast<int64_t>(ld_global_u32(launder_global_addr(queries + row)));
    const int64_t len =
        static_cast<int64_t>(ld_global_u32(launder_global_addr(lengths + row)));
    const int64_t q = t64 - start;
    const int64_t pos = len - q_cnt + q;
    if (q < 0 || q >= q_cnt || pos < 0) {
        return 0xffffffffu;
    }
    const int32_t col =
        (page > 1) ? fast_div_u31(static_cast<int32_t>(pos), page_mul, page_shift)
                   : static_cast<int32_t>(pos);
    if (static_cast<int64_t>(col) >= table_width) {
        return 0xffffffffu;
    }
    const int64_t at = static_cast<int64_t>(row) * table_width + static_cast<int64_t>(col);
    const uint32_t entry = ld_global_u32(launder_global_addr(tables + at));
    const uint32_t allowed = ld_global_u32(launder_global_addr(writable + at));
    const int64_t own =
        static_cast<int64_t>(entry) * static_cast<int64_t>(page) +
        (pos - static_cast<int64_t>(col) * static_cast<int64_t>(page));
    if (entry != 0xffffffffu && allowed != 0u && static_cast<int64_t>(raw_slot) == own) {
        return raw_slot;
    }
    return 0xffffffffu;
}

// Zero-smem specialized `head_dim == 128` 32-lane/head helper (4 elements/lane, bit-exact
// reduction order for low-batch lossless speculation).
template <bool kWeightF32, bool kCacheFp8, bool kQueryFp8, int kRopeMode, bool kCheckSlots>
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
    int32_t tokens,
    int32_t q_heads,
    int32_t pairs,
    int32_t page,
    uint32_t page_mul,
    uint32_t page_shift,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift,
    int32_t rope_mode,
    int32_t centred,
    float eps,
    const uint32_t* tables,
    const uint32_t* writable,
    const uint32_t* offsets,
    const uint32_t* lengths,
    int32_t table_rows,
    int64_t table_width,
    int32_t slot_idx,
    int32_t head_idx,
    int32_t lane) {
    // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(q_weight);
    HLSE_PDL_CONSTANT(k_weight);
    const int32_t col_base = lane << 2;
    const bool is_q = head_idx < q_heads;
    const bool is_centred = resolve_centred(centred);

    // Precompute `(row, place)` before `griddepcontrol.wait` with 2-instruction `fast_div_u31`.
    int32_t row = 0;
    int32_t place = 0;
    if (is_q && span > 1) {
        row = fast_div_u31(slot_idx, span_mul, span_shift);
        place = slot_idx - row * span;
    }

    // Prefetch and pin model-parameter RMSNorm gains before waiting on upstream producers.
    float w[4];
    uint32_t pin_dep = 0u;
    if constexpr (kWeightF32) {
        const float* wp = reinterpret_cast<const float*>(is_q ? q_weight : k_weight);
        const float4 wv = __ldg(reinterpret_cast<const float4*>(wp + col_base));
        w[0] = is_centred ? (wv.x + 1.0f) : wv.x;
        w[1] = is_centred ? (wv.y + 1.0f) : wv.y;
        w[2] = is_centred ? (wv.z + 1.0f) : wv.z;
        w[3] = is_centred ? (wv.w + 1.0f) : wv.w;
        pin_dep = __float_as_uint(wv.x) ^ __float_as_uint(wv.w);
    } else {
        const __nv_bfloat16* wp =
            reinterpret_cast<const __nv_bfloat16*>(is_q ? q_weight : k_weight);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wp + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(w2[0]);
        const float2 wf1 = __bfloat1622float2(w2[1]);
        w[0] = is_centred ? (wf0.x + 1.0f) : wf0.x;
        w[1] = is_centred ? (wf0.y + 1.0f) : wf0.y;
        w[2] = is_centred ? (wf1.x + 1.0f) : wf1.x;
        w[3] = is_centred ? (wf1.y + 1.0f) : wf1.y;
        pin_dep = wv.x ^ wv.y;
    }
    pin_before_wait(pin_dep, reinterpret_cast<uint64_t>(k_weight));

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (slot_idx < tokens) {
        if (is_q) {
            int32_t src_tok = slot_idx;
            bool is_pad = false;
            if (span > 1) {
                int32_t count =
                    static_cast<int32_t>(ld_global_u32(launder_global_addr(queries + row)));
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
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<__nv_bfloat16*>(staged_q) + dst_off) =
                        make_uint2(0u, 0u);
                }
            } else {
                const __nv_bfloat16* src_row =
                    query + static_cast<int64_t>(src_tok) * q_token_stride +
                    static_cast<int64_t>(head_idx) * 128;
                const uint2 xv = ld_global_v2(launder_global_addr(src_row + col_base));
                const Rope32Factors rf =
                    load_rope_128_v32<kRopeMode>(cos, sin, src_tok, pairs, rope_mode, lane);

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
                apply_rope_128_v32<kRopeMode>(y, rf, pairs, rope_mode, lane);
                if constexpr (kQueryFp8) {
                    *reinterpret_cast<uint32_t*>(staged_q + dst_off) =
                        pack_fp8_e4m3_4(y[0], y[1], y[2], y[3]);
                } else {
                    uint2 out;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
                    o2[0] = __floats2bfloat162_rn(y[0], y[1]);
                    o2[1] = __floats2bfloat162_rn(y[2], y[3]);
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<__nv_bfloat16*>(staged_q) + dst_off) = out;
                }
            }
        } else {
            uint32_t raw_slot = ld_global_u32(launder_global_addr(slots + slot_idx));
            if constexpr (kCheckSlots) {
                raw_slot = verify_owned_slot(
                    raw_slot, slot_idx, tables, writable, offsets, lengths, queries, table_rows,
                    table_width, page, page_mul, page_shift, span, span_mul, span_shift);
            }
            const int64_t slot64 = static_cast<int64_t>(raw_slot);
            if (raw_slot != 0xffffffffu && slot64 < num_pages * static_cast<int64_t>(page)) {
                const int32_t kv_h = head_idx - q_heads;
                const int32_t slot32 = static_cast<int32_t>(raw_slot);
                const int32_t page_of =
                    (page > 1) ? fast_div_u31(slot32, page_mul, page_shift) : slot32;
                const int32_t offset_of = slot32 - page_of * page;
                const int64_t cache_off = static_cast<int64_t>(page_of) * cache_page_stride +
                                          static_cast<int64_t>(offset_of) * cache_pos_stride +
                                          static_cast<int64_t>(kv_h) * cache_head_stride;

                const __nv_bfloat16* k_src =
                    key + static_cast<int64_t>(slot_idx) * k_token_stride +
                    static_cast<int64_t>(kv_h) * 128;
                const __nv_bfloat16* v_src =
                    value + static_cast<int64_t>(slot_idx) * v_token_stride +
                    static_cast<int64_t>(kv_h) * 128;

                // Issue K, V, and cos/sin loads back-to-back to overlap latency.
                const uint2 kv = ld_global_v2(launder_global_addr(k_src + col_base));
                const uint2 vv = ld_global_v2(launder_global_addr(v_src + col_base));
                const Rope32Factors rf =
                    load_rope_128_v32<kRopeMode>(cos, sin, slot_idx, pairs, rope_mode, lane);

                if constexpr (kCacheFp8) {
                    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                    const float2 vf0 = __bfloat1622float2(v2[0]);
                    const float2 vf1 = __bfloat1622float2(v2[1]);
                    *reinterpret_cast<uint32_t*>(value_cache + cache_off + col_base) =
                        pack_fp8_e4m3_4(vf0.x, vf0.y, vf1.x, vf1.y);
                } else {
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<__nv_bfloat16*>(value_cache) + cache_off + col_base) = vv;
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
                apply_rope_128_v32<kRopeMode>(y, rf, pairs, rope_mode, lane);

                if constexpr (kCacheFp8) {
                    *reinterpret_cast<uint32_t*>(key_cache + cache_off + col_base) =
                        pack_fp8_e4m3_4(y[0], y[1], y[2], y[3]);
                } else {
                    uint2 out;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
                    o2[0] = __floats2bfloat162_rn(y[0], y[1]);
                    o2[1] = __floats2bfloat162_rn(y[2], y[3]);
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<__nv_bfloat16*>(key_cache) + cache_off + col_base) = out;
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
    }
}

// Coherent RoPE factor preload helper for `head_dim == 128`, 16 lanes/head (8 elements/lane).
// Caller guarantees `pairs % 4 == 0` for `Pairs` (`mode == 2`) and `pairs % 8 == 0` for
// `Halves` (`mode == 1`).
struct Rope16Factors {
    float cs[8];
    float sn[8];
};

template <int kRopeMode>
__device__ __forceinline__ Rope16Factors load_rope_128_v16(
    const float* cos,
    const float* sin,
    int32_t tok,
    int32_t pairs,
    int32_t rope_mode,
    int32_t lane) {
    Rope16Factors r;
    const int32_t mode = (kRopeMode >= 0) ? kRopeMode : rope_mode;
    if (mode == 2) {
        const int32_t pair_base = lane << 2;
        if (pair_base < pairs) {
            const float4 cv = ld_global_f4(
                launder_global_addr(cos + static_cast<int64_t>(tok) * pairs + pair_base));
            const float4 sv = ld_global_f4(
                launder_global_addr(sin + static_cast<int64_t>(tok) * pairs + pair_base));
            r.cs[0] = cv.x; r.cs[1] = cv.y; r.cs[2] = cv.z; r.cs[3] = cv.w;
            r.sn[0] = sv.x; r.sn[1] = sv.y; r.sn[2] = sv.z; r.sn[3] = sv.w;
        }
    } else if (mode == 1) {
        const int32_t col_base = lane << 3;
        const int32_t pair_lanes = pairs >> 3;
        if (lane < 2 * pair_lanes) {
            const bool is_first = lane < pair_lanes;
            const int32_t p_col = is_first ? col_base : (col_base - pairs);
            const float* cos_row = cos + static_cast<int64_t>(tok) * pairs + p_col;
            const float* sin_row = sin + static_cast<int64_t>(tok) * pairs + p_col;
            const float4 c0 = ld_global_f4(launder_global_addr(cos_row));
            const float4 c1 = ld_global_f4(launder_global_addr(cos_row + 4));
            const float4 s0 = ld_global_f4(launder_global_addr(sin_row));
            const float4 s1 = ld_global_f4(launder_global_addr(sin_row + 4));
            r.cs[0] = c0.x; r.cs[1] = c0.y; r.cs[2] = c0.z; r.cs[3] = c0.w;
            r.cs[4] = c1.x; r.cs[5] = c1.y; r.cs[6] = c1.z; r.cs[7] = c1.w;
            r.sn[0] = s0.x; r.sn[1] = s0.y; r.sn[2] = s0.z; r.sn[3] = s0.w;
            r.sn[4] = s1.x; r.sn[5] = s1.y; r.sn[6] = s1.z; r.sn[7] = s1.w;
        }
    }
    return r;
}

template <int kRopeMode>
__device__ __forceinline__ void apply_rope_128_v16(
    float (&y)[8],
    const Rope16Factors& r,
    int32_t pairs,
    int32_t rope_mode,
    int32_t lane,
    int32_t half_in_warp) {
    const int32_t mode = (kRopeMode >= 0) ? kRopeMode : rope_mode;
    if (mode == 2) {
        const int32_t pair_base = lane << 2;
        if (pair_base < pairs) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = y[2 * j];
                const float b = y[2 * j + 1];
                y[2 * j] = a * r.cs[j] - b * r.sn[j];
                y[2 * j + 1] = b * r.cs[j] + a * r.sn[j];
            }
        }
    } else if (mode == 1) {
        const int32_t pair_lanes = pairs >> 3;
        const bool is_rot = lane < 2 * pair_lanes;
        const bool is_first = lane < pair_lanes;
        const int32_t partner_local =
            is_first ? (lane + pair_lanes) : (is_rot ? (lane - pair_lanes) : lane);
        const int32_t partner_warp = (half_in_warp << 4) | partner_local;
        float p[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = __shfl_sync(0xffffffffu, y[j], partner_warp);
        }
        if (is_rot) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                y[j] = is_first ? (y[j] * r.cs[j] - p[j] * r.sn[j])
                                : (y[j] * r.cs[j] + p[j] * r.sn[j]);
            }
        }
    }
}

// High-throughput `head_dim == 128` 16-lane/head (8 elements/lane, 2 tokens/warp) helper for
// larger batches (`tokens >= 256`): uses 256-bit `ld.global.nc.v4.u64` F32 gain preload on
// Blackwell, 128-bit `LDG.E.128` activation/RoPE loads, 64-bit `STG.E.64` FP8 stores, and 4-step
// half-warp reduction, halving CTA/warp count and memory instructions.
template <bool kWeightF32, bool kCacheFp8, bool kQueryFp8, int kRopeMode, bool kCheckSlots>
__device__ __forceinline__ void rope_kv_stage_128_v16_warp(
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
    int32_t tokens,
    int32_t q_heads,
    int32_t pairs,
    int32_t page,
    uint32_t page_mul,
    uint32_t page_shift,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift,
    int32_t rope_mode,
    int32_t centred,
    float eps,
    const uint32_t* tables,
    const uint32_t* writable,
    const uint32_t* offsets,
    const uint32_t* lengths,
    int32_t table_rows,
    int64_t table_width,
    int32_t slot_idx,
    int32_t head_idx,
    int32_t lane,
    int32_t half_in_warp) {
    // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(q_weight);
    HLSE_PDL_CONSTANT(k_weight);
    const int32_t col_base = lane << 3;
    const bool is_q = head_idx < q_heads;
    const bool is_centred = resolve_centred(centred);

    int32_t row = 0;
    int32_t place = 0;
    if (is_q && span > 1) {
        row = fast_div_u31(slot_idx, span_mul, span_shift);
        place = slot_idx - row * span;
    }

    float w[8];
    uint32_t pin_dep = 0u;
    if constexpr (kWeightF32) {
        const float* wp = reinterpret_cast<const float*>(is_q ? q_weight : k_weight);
        ld_nc_f32x8(wp + col_base, w);
        if (is_centred) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] += 1.0f;
            }
        }
        pin_dep = __float_as_uint(w[0]) ^ __float_as_uint(w[7]);
    } else {
        const __nv_bfloat16* wp =
            reinterpret_cast<const __nv_bfloat16*>(is_q ? q_weight : k_weight);
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wp + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[i]);
            w[2 * i] = is_centred ? (wf.x + 1.0f) : wf.x;
            w[2 * i + 1] = is_centred ? (wf.y + 1.0f) : wf.y;
        }
        pin_dep = wv.x ^ wv.w;
    }
    pin_before_wait(pin_dep, reinterpret_cast<uint64_t>(k_weight));

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (slot_idx < tokens) {
        if (is_q) {
            int32_t src_tok = slot_idx;
            bool is_pad = false;
            if (span > 1) {
                int32_t count =
                    static_cast<int32_t>(ld_global_u32(launder_global_addr(queries + row)));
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
                    *reinterpret_cast<uint2*>(staged_q + dst_off) = make_uint2(0u, 0u);
                } else {
                    *reinterpret_cast<uint4*>(
                        reinterpret_cast<__nv_bfloat16*>(staged_q) + dst_off) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const __nv_bfloat16* src_row =
                    query + static_cast<int64_t>(src_tok) * q_token_stride +
                    static_cast<int64_t>(head_idx) * 128;
                const uint4 xv = ld_global_v4(launder_global_addr(src_row + col_base));
                const Rope16Factors rf =
                    load_rope_128_v16<kRopeMode>(cos, sin, src_tok, pairs, rope_mode, lane);

                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float x[8];
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(x2[i]);
                    x[2 * i] = xf.x;
                    x[2 * i + 1] = xf.y;
                    sq = fmaf(xf.x, xf.x, sq);
                    sq = fmaf(xf.y, xf.y, sq);
                }
                const float inv = rsqrtf(half_warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
                float y[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    y[j] = x[j] * inv * w[j];
                }
                apply_rope_128_v16<kRopeMode>(y, rf, pairs, rope_mode, lane, half_in_warp);
                if constexpr (kQueryFp8) {
                    *reinterpret_cast<uint2*>(staged_q + dst_off) = pack_fp8_e4m3_8(y);
                } else {
                    uint4 out;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        o2[i] = __floats2bfloat162_rn(y[2 * i], y[2 * i + 1]);
                    }
                    *reinterpret_cast<uint4*>(
                        reinterpret_cast<__nv_bfloat16*>(staged_q) + dst_off) = out;
                }
            }
        } else {
            uint32_t raw_slot = ld_global_u32(launder_global_addr(slots + slot_idx));
            if constexpr (kCheckSlots) {
                raw_slot = verify_owned_slot(
                    raw_slot, slot_idx, tables, writable, offsets, lengths, queries, table_rows,
                    table_width, page, page_mul, page_shift, span, span_mul, span_shift);
            }
            const int64_t slot64 = static_cast<int64_t>(raw_slot);
            if (raw_slot != 0xffffffffu && slot64 < num_pages * static_cast<int64_t>(page)) {
                const int32_t kv_h = head_idx - q_heads;
                const int32_t slot32 = static_cast<int32_t>(raw_slot);
                const int32_t page_of =
                    (page > 1) ? fast_div_u31(slot32, page_mul, page_shift) : slot32;
                const int32_t offset_of = slot32 - page_of * page;
                const int64_t cache_off = static_cast<int64_t>(page_of) * cache_page_stride +
                                          static_cast<int64_t>(offset_of) * cache_pos_stride +
                                          static_cast<int64_t>(kv_h) * cache_head_stride;

                const __nv_bfloat16* k_src =
                    key + static_cast<int64_t>(slot_idx) * k_token_stride +
                    static_cast<int64_t>(kv_h) * 128;
                const __nv_bfloat16* v_src =
                    value + static_cast<int64_t>(slot_idx) * v_token_stride +
                    static_cast<int64_t>(kv_h) * 128;

                const uint4 kv = ld_global_v4(launder_global_addr(k_src + col_base));
                const uint4 vv = ld_global_v4(launder_global_addr(v_src + col_base));
                const Rope16Factors rf =
                    load_rope_128_v16<kRopeMode>(cos, sin, slot_idx, pairs, rope_mode, lane);

                if constexpr (kCacheFp8) {
                    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                    float vf[8];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(v2[i]);
                        vf[2 * i] = f.x;
                        vf[2 * i + 1] = f.y;
                    }
                    *reinterpret_cast<uint2*>(value_cache + cache_off + col_base) =
                        pack_fp8_e4m3_8(vf);
                } else {
                    *reinterpret_cast<uint4*>(
                        reinterpret_cast<__nv_bfloat16*>(value_cache) + cache_off + col_base) = vv;
                }

                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float x[8];
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 xf = __bfloat1622float2(x2[i]);
                    x[2 * i] = xf.x;
                    x[2 * i + 1] = xf.y;
                    sq = fmaf(xf.x, xf.x, sq);
                    sq = fmaf(xf.y, xf.y, sq);
                }
                const float inv = rsqrtf(half_warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
                float y[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    y[j] = x[j] * inv * w[j];
                }
                apply_rope_128_v16<kRopeMode>(y, rf, pairs, rope_mode, lane, half_in_warp);

                if constexpr (kCacheFp8) {
                    *reinterpret_cast<uint2*>(key_cache + cache_off + col_base) =
                        pack_fp8_e4m3_8(y);
                } else {
                    uint4 out;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        o2[i] = __floats2bfloat162_rn(y[2 * i], y[2 * i + 1]);
                    }
                    *reinterpret_cast<uint4*>(
                        reinterpret_cast<__nv_bfloat16*>(key_cache) + cache_off + col_base) = out;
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
    }
}

struct LayerCacheSlice {
    uint8_t* key_cache;
    uint8_t* value_cache;
    uint8_t* key_written;
    uint8_t* value_written;
    float* key_scale;
    float* value_scale;
    const uint32_t* slots;
};

__device__ __forceinline__ LayerCacheSlice select_layer_cache(
    int32_t layer_idx,
    uint8_t* kc0, uint8_t* vc0, uint8_t* kw0, uint8_t* vw0, float* ks0, float* vs0,
    const uint32_t* sl0,
    uint8_t* kc1, uint8_t* vc1, uint8_t* kw1, uint8_t* vw1, float* ks1, float* vs1,
    const uint32_t* sl1,
    uint8_t* kc2, uint8_t* vc2, uint8_t* kw2, uint8_t* vw2, float* ks2, float* vs2,
    const uint32_t* sl2,
    uint8_t* kc3, uint8_t* vc3, uint8_t* kw3, uint8_t* vw3, float* ks3, float* vs3,
    const uint32_t* sl3,
    uint8_t* kc4, uint8_t* vc4, uint8_t* kw4, uint8_t* vw4, float* ks4, float* vs4,
    const uint32_t* sl4,
    uint8_t* kc5, uint8_t* vc5, uint8_t* kw5, uint8_t* vw5, float* ks5, float* vs5,
    const uint32_t* sl5,
    uint8_t* kc6, uint8_t* vc6, uint8_t* kw6, uint8_t* vw6, float* ks6, float* vs6,
    const uint32_t* sl6,
    uint8_t* kc7, uint8_t* vc7, uint8_t* kw7, uint8_t* vw7, float* ks7, float* vs7,
    const uint32_t* sl7) {
    switch (layer_idx) {
        case 0: return {kc0, vc0, kw0, vw0, ks0, vs0, sl0};
        case 1: return {kc1, vc1, kw1, vw1, ks1, vs1, sl1};
        case 2: return {kc2, vc2, kw2, vw2, ks2, vs2, sl2};
        case 3: return {kc3, vc3, kw3, vw3, ks3, vs3, sl3};
        case 4: return {kc4, vc4, kw4, vw4, ks4, vs4, sl4};
        case 5: return {kc5, vc5, kw5, vw5, ks5, vs5, sl5};
        case 6: return {kc6, vc6, kw6, vw6, ks6, vs6, sl6};
        default: return {kc7, vc7, kw7, vw7, ks7, vs7, sl7};
    }
}

// Zero-smem multi-layer `head_dim == 128` 32-lane/head KV-only writer: processes up to 8 layers
// from one stacked `[tokens, layers * 2 * kv_heads, 128]` projection in a single PDL launch.
template <bool kWeightF32, bool kCacheFp8, int kRopeMode>
__device__ __forceinline__ void rope_kv_write_multi_128_warp(
    const __nv_bfloat16* kv,
    const uint8_t* __restrict__ k_weights,
    const float* cos,
    const float* sin,
    const LayerCacheSlice& slice,
    int64_t kv_token_stride,
    int64_t cache_page_stride,
    int64_t cache_pos_stride,
    int64_t cache_head_stride,
    int64_t num_pages,
    int32_t tokens,
    int32_t kv_heads,
    int32_t layer_idx,
    int32_t kv_h,
    int32_t pairs,
    int32_t page,
    uint32_t page_mul,
    uint32_t page_shift,
    int32_t rope_mode,
    int32_t centred,
    float eps,
    int32_t slot_idx,
    int32_t lane) {
    // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(k_weights);
    const int32_t col_base = lane << 2;
    const bool is_centred = resolve_centred(centred);

    // Prefetch and pin this layer's RMSNorm gain before waiting on upstream producers.
    float w[4];
    uint32_t pin_dep = 0u;
    if constexpr (kWeightF32) {
        const float* wp =
            reinterpret_cast<const float*>(k_weights) + static_cast<int64_t>(layer_idx) * 128;
        const float4 wv = __ldg(reinterpret_cast<const float4*>(wp + col_base));
        w[0] = is_centred ? (wv.x + 1.0f) : wv.x;
        w[1] = is_centred ? (wv.y + 1.0f) : wv.y;
        w[2] = is_centred ? (wv.z + 1.0f) : wv.z;
        w[3] = is_centred ? (wv.w + 1.0f) : wv.w;
        pin_dep = __float_as_uint(wv.x) ^ __float_as_uint(wv.w);
    } else {
        const __nv_bfloat16* wp =
            reinterpret_cast<const __nv_bfloat16*>(k_weights) +
            static_cast<int64_t>(layer_idx) * 128;
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wp + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(w2[0]);
        const float2 wf1 = __bfloat1622float2(w2[1]);
        w[0] = is_centred ? (wf0.x + 1.0f) : wf0.x;
        w[1] = is_centred ? (wf0.y + 1.0f) : wf0.y;
        w[2] = is_centred ? (wf1.x + 1.0f) : wf1.x;
        w[3] = is_centred ? (wf1.y + 1.0f) : wf1.y;
        pin_dep = wv.x ^ wv.y;
    }
    pin_before_wait(pin_dep, reinterpret_cast<uint64_t>(k_weights));

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (slot_idx < tokens) {
        const uint32_t raw_slot = ld_global_u32(launder_global_addr(slice.slots + slot_idx));
        const int64_t slot64 = static_cast<int64_t>(raw_slot);
        if (raw_slot != 0xffffffffu && slot64 < num_pages * static_cast<int64_t>(page)) {
            uint8_t* key_cache = slice.key_cache;
            uint8_t* value_cache = slice.value_cache;
            uint8_t* key_written = slice.key_written;
            uint8_t* value_written = slice.value_written;
            float* key_scale = slice.key_scale;
            float* value_scale = slice.value_scale;

            const int32_t slot32 = static_cast<int32_t>(raw_slot);
            const int32_t page_of =
                (page > 1) ? fast_div_u31(slot32, page_mul, page_shift) : slot32;
            const int32_t offset_of = slot32 - page_of * page;
            const int64_t cache_off = static_cast<int64_t>(page_of) * cache_page_stride +
                                      static_cast<int64_t>(offset_of) * cache_pos_stride +
                                      static_cast<int64_t>(kv_h) * cache_head_stride;

            const int64_t k_head = static_cast<int64_t>(2 * layer_idx) * kv_heads + kv_h;
            const int64_t v_head = static_cast<int64_t>(2 * layer_idx + 1) * kv_heads + kv_h;
            const __nv_bfloat16* tok_base = kv + static_cast<int64_t>(slot_idx) * kv_token_stride;
            const __nv_bfloat16* k_src = tok_base + k_head * 128;
            const __nv_bfloat16* v_src = tok_base + v_head * 128;

            const uint2 kv_v = ld_global_v2(launder_global_addr(k_src + col_base));
            const uint2 vv_v = ld_global_v2(launder_global_addr(v_src + col_base));
            const Rope32Factors rf =
                load_rope_128_v32<kRopeMode>(cos, sin, slot_idx, pairs, rope_mode, lane);

            if constexpr (kCacheFp8) {
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_v);
                const float2 vf0 = __bfloat1622float2(v2[0]);
                const float2 vf1 = __bfloat1622float2(v2[1]);
                *reinterpret_cast<uint32_t*>(value_cache + cache_off + col_base) =
                    pack_fp8_e4m3_4(vf0.x, vf0.y, vf1.x, vf1.y);
            } else {
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<__nv_bfloat16*>(value_cache) + cache_off + col_base) = vv_v;
            }

            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&kv_v);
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
            apply_rope_128_v32<kRopeMode>(y, rf, pairs, rope_mode, lane);

            if constexpr (kCacheFp8) {
                *reinterpret_cast<uint32_t*>(key_cache + cache_off + col_base) =
                    pack_fp8_e4m3_4(y[0], y[1], y[2], y[3]);
            } else {
                uint2 out;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
                o2[0] = __floats2bfloat162_rn(y[0], y[1]);
                o2[1] = __floats2bfloat162_rn(y[2], y[3]);
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<__nv_bfloat16*>(key_cache) + cache_off + col_base) = out;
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
}

// High-throughput multi-layer `head_dim == 128` 16-lane/head (8 elements/lane, 2 tokens/warp)
// KV-only writer for larger batches (`tokens >= 256`).
template <bool kWeightF32, bool kCacheFp8, int kRopeMode>
__device__ __forceinline__ void rope_kv_write_multi_128_v16_warp(
    const __nv_bfloat16* kv,
    const uint8_t* __restrict__ k_weights,
    const float* cos,
    const float* sin,
    const LayerCacheSlice& slice,
    int64_t kv_token_stride,
    int64_t cache_page_stride,
    int64_t cache_pos_stride,
    int64_t cache_head_stride,
    int64_t num_pages,
    int32_t tokens,
    int32_t kv_heads,
    int32_t layer_idx,
    int32_t kv_h,
    int32_t pairs,
    int32_t page,
    uint32_t page_mul,
    uint32_t page_shift,
    int32_t rope_mode,
    int32_t centred,
    float eps,
    int32_t slot_idx,
    int32_t lane,
    int32_t half_in_warp) {
    // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(k_weights);
    const int32_t col_base = lane << 3;
    const bool is_centred = resolve_centred(centred);

    float w[8];
    uint32_t pin_dep = 0u;
    if constexpr (kWeightF32) {
        const float* wp =
            reinterpret_cast<const float*>(k_weights) + static_cast<int64_t>(layer_idx) * 128;
        ld_nc_f32x8(wp + col_base, w);
        if (is_centred) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                w[i] += 1.0f;
            }
        }
        pin_dep = __float_as_uint(w[0]) ^ __float_as_uint(w[7]);
    } else {
        const __nv_bfloat16* wp =
            reinterpret_cast<const __nv_bfloat16*>(k_weights) +
            static_cast<int64_t>(layer_idx) * 128;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wp + col_base));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[i]);
            w[2 * i] = is_centred ? (wf.x + 1.0f) : wf.x;
            w[2 * i + 1] = is_centred ? (wf.y + 1.0f) : wf.y;
        }
        pin_dep = wv.x ^ wv.w;
    }
    pin_before_wait(pin_dep, reinterpret_cast<uint64_t>(k_weights));

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (slot_idx < tokens) {
        const uint32_t raw_slot = ld_global_u32(launder_global_addr(slice.slots + slot_idx));
        const int64_t slot64 = static_cast<int64_t>(raw_slot);
        if (raw_slot != 0xffffffffu && slot64 < num_pages * static_cast<int64_t>(page)) {
            uint8_t* key_cache = slice.key_cache;
            uint8_t* value_cache = slice.value_cache;
            uint8_t* key_written = slice.key_written;
            uint8_t* value_written = slice.value_written;
            float* key_scale = slice.key_scale;
            float* value_scale = slice.value_scale;

            const int32_t slot32 = static_cast<int32_t>(raw_slot);
            const int32_t page_of =
                (page > 1) ? fast_div_u31(slot32, page_mul, page_shift) : slot32;
            const int32_t offset_of = slot32 - page_of * page;
            const int64_t cache_off = static_cast<int64_t>(page_of) * cache_page_stride +
                                      static_cast<int64_t>(offset_of) * cache_pos_stride +
                                      static_cast<int64_t>(kv_h) * cache_head_stride;

            const int64_t k_head = static_cast<int64_t>(2 * layer_idx) * kv_heads + kv_h;
            const int64_t v_head = static_cast<int64_t>(2 * layer_idx + 1) * kv_heads + kv_h;
            const __nv_bfloat16* tok_base = kv + static_cast<int64_t>(slot_idx) * kv_token_stride;
            const __nv_bfloat16* k_src = tok_base + k_head * 128;
            const __nv_bfloat16* v_src = tok_base + v_head * 128;

            const uint4 kv_v = ld_global_v4(launder_global_addr(k_src + col_base));
            const uint4 vv_v = ld_global_v4(launder_global_addr(v_src + col_base));
            const Rope16Factors rf =
                load_rope_128_v16<kRopeMode>(cos, sin, slot_idx, pairs, rope_mode, lane);

            if constexpr (kCacheFp8) {
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_v);
                float vf[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(v2[i]);
                    vf[2 * i] = f.x;
                    vf[2 * i + 1] = f.y;
                }
                *reinterpret_cast<uint2*>(value_cache + cache_off + col_base) =
                    pack_fp8_e4m3_8(vf);
            } else {
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<__nv_bfloat16*>(value_cache) + cache_off + col_base) = vv_v;
            }

            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&kv_v);
            float x[8];
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __bfloat1622float2(x2[i]);
                x[2 * i] = xf.x;
                x[2 * i + 1] = xf.y;
                sq = fmaf(xf.x, xf.x, sq);
                sq = fmaf(xf.y, xf.y, sq);
            }
            const float inv = rsqrtf(half_warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
            float y[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                y[j] = x[j] * inv * w[j];
            }
            apply_rope_128_v16<kRopeMode>(y, rf, pairs, rope_mode, lane, half_in_warp);

            if constexpr (kCacheFp8) {
                *reinterpret_cast<uint2*>(key_cache + cache_off + col_base) = pack_fp8_e4m3_8(y);
            } else {
                uint4 out;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    o2[i] = __floats2bfloat162_rn(y[2 * i], y[2 * i + 1]);
                }
                *reinterpret_cast<uint4*>(
                    reinterpret_cast<__nv_bfloat16*>(key_cache) + cache_off + col_base) = out;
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
}

template <int kWarps>
__device__ __forceinline__ void unstage_bf16_impl(
    const __nv_bfloat16* attended,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t src_row_stride,
    int64_t dst_row_stride,
    int32_t width,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col_base = static_cast<int32_t>(blockIdx.y) * (kWarps * 256) + (tid << 3);
    const bool active = col_base < width;
    const int32_t row = fast_div_u31(tok, span_mul, span_shift);
    const int32_t place = tok - row * span;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (active) {
        int32_t count = static_cast<int32_t>(ld_global_u32(launder_global_addr(queries + row)));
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
                    ld_global_v4(launder_global_addr(att_row + col_base));
            } else {
                for (int32_t j = 0; j < 8 && col_base + j < width; ++j) {
                    dst_row[col_base + j] = att_row[col_base + j];
                }
            }
        }
    }
}

template <int kWarps>
__device__ __forceinline__ void gated_scatter_bf16_impl(
    const __nv_bfloat16* attended,
    const __nv_bfloat16* gate,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t gate_row_stride,
    int32_t width,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t col_base = static_cast<int32_t>(blockIdx.y) * (kWarps * 256) + (tid << 3);
    const bool active = col_base < width;
    int32_t row = 0;
    int32_t place = 0;
    if (span > 1) {
        row = fast_div_u31(tok, span_mul, span_shift);
        place = tok - row * span;
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (active) {
        int32_t src_tok = tok;
        bool valid = true;
        if (span > 1) {
            int32_t count =
                static_cast<int32_t>(ld_global_u32(launder_global_addr(queries + row)));
            if (count > span) count = span;
            if (count < 0) count = 0;
            if (place >= count) {
                valid = false;
            } else {
                src_tok = row * span + place + (span - count);
            }
        }

        __nv_bfloat16* dst_row = out + static_cast<int64_t>(tok) * width;
        const bool vec8 =
            (col_base + 8 <= width) && ((width & 7) == 0) && ((gate_row_stride & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(attended) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(out) & 15) == 0);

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
            const __nv_bfloat16* gate_row = gate + static_cast<int64_t>(tok) * gate_row_stride;
            const __nv_bfloat16* att_row = attended + static_cast<int64_t>(src_tok) * width;
            if (vec8) {
                const uint4 gv = ld_global_v4(launder_global_addr(gate_row + col_base));
                const uint4 vv = ld_global_v4(launder_global_addr(att_row + col_base));
                const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
                uint4 ov;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 gf = __bfloat1622float2(g2[i]);
                    const float2 vf = __bfloat1622float2(v2[i]);
                    o2[i] = __floats2bfloat162_rn(
                        sigmoid_f32(gf.x) * vf.x, sigmoid_f32(gf.y) * vf.y);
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
}

}  // namespace

// Zero-smem specialized `head_dim == 256` 1-warp variant (for small batches `tokens < 64`).
// Grid: `(tokens, q_heads + kv_heads, 1)`, Block: `32` threads.
extern "C" __global__ void __launch_bounds__(32) hlse_rope_kv_stage_256_bf16(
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
extern "C" __global__ void __launch_bounds__(128) hlse_rope_kv_stage_256_w4_bf16(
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
extern "C" __global__ void __launch_bounds__(32) hlse_rope_kv_stage_bf16(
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
    // The RMSNorm gains, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(q_weight);
    HLSE_PDL_CONSTANT(k_weight);
    (void)kv_heads;
    __shared__ float s_norm[512];

    const int32_t slot_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t head_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);

    // Before `griddepcontrol.wait` this grid reads and writes nothing: `queries`, `slots`,
    // `cos`/`sin` and Q/K/V are produced within the step and become visible only after the wait.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (head_idx < q_heads) {
        __nv_bfloat16* dst_row =
            staged_q + (static_cast<int64_t>(slot_idx) * q_heads + head_idx) * head_dim;

        int32_t src_tok = slot_idx;
        if (span > 1) {
            const int32_t row = slot_idx / span;
            const int32_t place = slot_idx - row * span;
            int32_t count =
                static_cast<int32_t>(ld_global_u32(launder_global_addr(queries + row)));
            if (count > span) {
                count = span;
            }
            if (count < 0) {
                count = 0;
            }
            const int32_t shift = span - count;
            if (place < shift) {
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
        return;
    }

    // KV head: normalize + rotate K and copy V directly into paged cache.
    const int32_t kv_h = head_idx - q_heads;
    const int32_t slot =
        static_cast<int32_t>(ld_global_u32(launder_global_addr(slots + slot_idx)));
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
            ld_global_v4(launder_global_addr(v_src + (lane << 3)));
    } else {
        for (int32_t c = lane; c < head_dim; c += 32) {
            v_dst[c] = v_src[c];
        }
    }

    if (kv_h == 0 && lane == 0) {
        key_written[page_of] = 1;
        value_written[page_of] = 1;
    }
}

// Grid: `(tokens, ceil(width / 256), 1)`, Block: `32` threads (1 warp, 8 elements/lane).
extern "C" __global__ void __launch_bounds__(32) hlse_gated_scatter_bf16(
    const __nv_bfloat16* attended,
    const __nv_bfloat16* gate,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t gate_row_stride,
    int32_t width,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift) {
    gated_scatter_bf16_impl<1>(
        attended, gate, queries, out, gate_row_stride, width, span, span_mul, span_shift);
}

// 4-warp (`128`-thread = 1024 columns/CTA) variant of `hlse_gated_scatter_bf16`.
// Grid: `(tokens, ceil(width / 1024), 1)`, Block: `128` threads.
extern "C" __global__ void __launch_bounds__(128) hlse_gated_scatter_w4_bf16(
    const __nv_bfloat16* attended,
    const __nv_bfloat16* gate,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t gate_row_stride,
    int32_t width,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift) {
    gated_scatter_bf16_impl<4>(
        attended, gate, queries, out, gate_row_stride, width, span, span_mul, span_shift);
}

#define DEFINE_ROPE_KV_128_TRIPLE(SUFFIX, WEIGHT_F32, CACHE_FP8, QUERY_FP8)                        \
    extern "C" __global__ void __launch_bounds__(32) hlse_rope_kv_stage_128_##SUFFIX(          \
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
        int32_t tokens,                                                                            \
        int32_t q_heads,                                                                           \
        int32_t pairs,                                                                             \
        int32_t page,                                                                              \
        uint32_t page_mul,                                                                         \
        uint32_t page_shift,                                                                       \
        int32_t span,                                                                              \
        uint32_t span_mul,                                                                         \
        uint32_t span_shift,                                                                       \
        int32_t rope_mode,                                                                         \
        int32_t centred,                                                                           \
        float eps) {                                                                               \
        rope_kv_stage_128_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8, HLSE_ROPE_MODE, false>(       \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, tokens, q_heads, pairs, page, page_mul, page_shift,      \
            span, span_mul, span_shift, rope_mode, centred, eps,                                   \
            nullptr, nullptr, nullptr, nullptr, 0, 0,                                              \
            static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),                    \
            static_cast<int32_t>(threadIdx.x));                                                    \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128) hlse_rope_kv_stage_128_##SUFFIX##_w4(    \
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
        int32_t tokens,                                                                            \
        int32_t q_heads,                                                                           \
        int32_t pairs,                                                                             \
        int32_t page,                                                                              \
        uint32_t page_mul,                                                                         \
        uint32_t page_shift,                                                                       \
        int32_t span,                                                                              \
        uint32_t span_mul,                                                                         \
        uint32_t span_shift,                                                                       \
        int32_t rope_mode,                                                                         \
        int32_t centred,                                                                           \
        float eps) {                                                                               \
        const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;                               \
        const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;                               \
        const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 2) + warp;                   \
        rope_kv_stage_128_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8, HLSE_ROPE_MODE, false>(       \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, tokens, q_heads, pairs, page, page_mul, page_shift,      \
            span, span_mul, span_shift, rope_mode, centred, eps,                                   \
            nullptr, nullptr, nullptr, nullptr, 0, 0,                                              \
            slot_idx, static_cast<int32_t>(blockIdx.y), lane);                                     \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128)                                              \
        hlse_rope_kv_stage_128_##SUFFIX##_v16_w4(                                              \
            const __nv_bfloat16* query,                                                            \
            const __nv_bfloat16* key,                                                              \
            const __nv_bfloat16* value,                                                            \
            const uint8_t* __restrict__ q_weight,                                                  \
            const uint8_t* __restrict__ k_weight,                                                  \
            const float* cos,                                                                      \
            const float* sin,                                                                      \
            const uint32_t* queries,                                                               \
            const uint32_t* slots,                                                                 \
            uint8_t* __restrict__ staged_q,                                                        \
            uint8_t* __restrict__ key_cache,                                                       \
            uint8_t* __restrict__ value_cache,                                                     \
            uint8_t* __restrict__ key_written,                                                     \
            uint8_t* __restrict__ value_written,                                                   \
            float* __restrict__ key_scale,                                                         \
            float* __restrict__ value_scale,                                                       \
            int64_t q_token_stride,                                                                \
            int64_t k_token_stride,                                                                \
            int64_t v_token_stride,                                                                \
            int64_t cache_page_stride,                                                             \
            int64_t cache_pos_stride,                                                              \
            int64_t cache_head_stride,                                                             \
            int64_t num_pages,                                                                     \
            int32_t tokens,                                                                        \
            int32_t q_heads,                                                                       \
            int32_t pairs,                                                                         \
            int32_t page,                                                                          \
            uint32_t page_mul,                                                                     \
            uint32_t page_shift,                                                                   \
            int32_t span,                                                                          \
            uint32_t span_mul,                                                                     \
            uint32_t span_shift,                                                                   \
            int32_t rope_mode,                                                                     \
            int32_t centred,                                                                       \
            float eps) {                                                                           \
        const int32_t half_id = static_cast<int32_t>(threadIdx.x) >> 4;                            \
        const int32_t lane = static_cast<int32_t>(threadIdx.x) & 15;                               \
        const int32_t half_in_warp = half_id & 1;                                                  \
        const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 3) + half_id;                \
        rope_kv_stage_128_v16_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8, HLSE_ROPE_MODE, false>(   \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, tokens, q_heads, pairs, page, page_mul, page_shift,      \
            span, span_mul, span_shift, rope_mode, centred, eps,                                   \
            nullptr, nullptr, nullptr, nullptr, 0, 0,                                              \
            slot_idx, static_cast<int32_t>(blockIdx.y), lane, half_in_warp);                       \
    }

DEFINE_ROPE_KV_128_TRIPLE(f32w_fp8kv_fp8q, true, true, true)
DEFINE_ROPE_KV_128_TRIPLE(f32w_fp8kv, true, true, false)
DEFINE_ROPE_KV_128_TRIPLE(f32w_bf16kv, true, false, false)
DEFINE_ROPE_KV_128_TRIPLE(bf16w_fp8kv_fp8q, false, true, true)
DEFINE_ROPE_KV_128_TRIPLE(bf16w_fp8kv, false, true, false)
DEFINE_ROPE_KV_128_TRIPLE(bf16w_bf16kv, false, false, false)

#undef DEFINE_ROPE_KV_128_TRIPLE

#define DEFINE_ROPE_KV_128_OWNED_TRIPLE(SUFFIX, WEIGHT_F32, CACHE_FP8, QUERY_FP8)                  \
    extern "C" __global__ void __launch_bounds__(32)                                               \
        hlse_rope_kv_stage_128_owned_##SUFFIX(                                                 \
            const __nv_bfloat16* query,                                                            \
            const __nv_bfloat16* key,                                                              \
            const __nv_bfloat16* value,                                                            \
            const uint8_t* __restrict__ q_weight,                                                  \
            const uint8_t* __restrict__ k_weight,                                                  \
            const float* cos,                                                                      \
            const float* sin,                                                                      \
            const uint32_t* queries,                                                               \
            const uint32_t* slots,                                                                 \
            uint8_t* __restrict__ staged_q,                                                        \
            uint8_t* __restrict__ key_cache,                                                       \
            uint8_t* __restrict__ value_cache,                                                     \
            uint8_t* __restrict__ key_written,                                                     \
            uint8_t* __restrict__ value_written,                                                   \
            float* __restrict__ key_scale,                                                         \
            float* __restrict__ value_scale,                                                       \
            int64_t q_token_stride,                                                                \
            int64_t k_token_stride,                                                                \
            int64_t v_token_stride,                                                                \
            int64_t cache_page_stride,                                                             \
            int64_t cache_pos_stride,                                                              \
            int64_t cache_head_stride,                                                             \
            int64_t num_pages,                                                                     \
            int32_t tokens,                                                                        \
            int32_t q_heads,                                                                       \
            int32_t pairs,                                                                         \
            int32_t page,                                                                          \
            uint32_t page_mul,                                                                     \
            uint32_t page_shift,                                                                   \
            int32_t span,                                                                          \
            uint32_t span_mul,                                                                     \
            uint32_t span_shift,                                                                   \
            int32_t rope_mode,                                                                     \
            int32_t centred,                                                                       \
            float eps,                                                                             \
            const uint32_t* tables,                                                                \
            const uint32_t* writable,                                                              \
            const uint32_t* offsets,                                                               \
            const uint32_t* lengths,                                                               \
            int32_t table_rows,                                                                    \
            int64_t table_width) {                                                                 \
        rope_kv_stage_128_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8, HLSE_ROPE_MODE, true>(        \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, tokens, q_heads, pairs, page, page_mul, page_shift,      \
            span, span_mul, span_shift, rope_mode, centred, eps,                                   \
            tables, writable, offsets, lengths, table_rows, table_width,                           \
            static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),                    \
            static_cast<int32_t>(threadIdx.x));                                                    \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128)                                              \
        hlse_rope_kv_stage_128_owned_##SUFFIX##_w4(                                            \
            const __nv_bfloat16* query,                                                            \
            const __nv_bfloat16* key,                                                              \
            const __nv_bfloat16* value,                                                            \
            const uint8_t* __restrict__ q_weight,                                                  \
            const uint8_t* __restrict__ k_weight,                                                  \
            const float* cos,                                                                      \
            const float* sin,                                                                      \
            const uint32_t* queries,                                                               \
            const uint32_t* slots,                                                                 \
            uint8_t* __restrict__ staged_q,                                                        \
            uint8_t* __restrict__ key_cache,                                                       \
            uint8_t* __restrict__ value_cache,                                                     \
            uint8_t* __restrict__ key_written,                                                     \
            uint8_t* __restrict__ value_written,                                                   \
            float* __restrict__ key_scale,                                                         \
            float* __restrict__ value_scale,                                                       \
            int64_t q_token_stride,                                                                \
            int64_t k_token_stride,                                                                \
            int64_t v_token_stride,                                                                \
            int64_t cache_page_stride,                                                             \
            int64_t cache_pos_stride,                                                              \
            int64_t cache_head_stride,                                                             \
            int64_t num_pages,                                                                     \
            int32_t tokens,                                                                        \
            int32_t q_heads,                                                                       \
            int32_t pairs,                                                                         \
            int32_t page,                                                                          \
            uint32_t page_mul,                                                                     \
            uint32_t page_shift,                                                                   \
            int32_t span,                                                                          \
            uint32_t span_mul,                                                                     \
            uint32_t span_shift,                                                                   \
            int32_t rope_mode,                                                                     \
            int32_t centred,                                                                       \
            float eps,                                                                             \
            const uint32_t* tables,                                                                \
            const uint32_t* writable,                                                              \
            const uint32_t* offsets,                                                               \
            const uint32_t* lengths,                                                               \
            int32_t table_rows,                                                                    \
            int64_t table_width) {                                                                 \
        const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;                               \
        const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;                               \
        const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 2) + warp;                   \
        rope_kv_stage_128_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8, HLSE_ROPE_MODE, true>(        \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, tokens, q_heads, pairs, page, page_mul, page_shift,      \
            span, span_mul, span_shift, rope_mode, centred, eps,                                   \
            tables, writable, offsets, lengths, table_rows, table_width,                           \
            slot_idx, static_cast<int32_t>(blockIdx.y), lane);                                     \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128)                                              \
        hlse_rope_kv_stage_128_owned_##SUFFIX##_v16_w4(                                        \
            const __nv_bfloat16* query,                                                            \
            const __nv_bfloat16* key,                                                              \
            const __nv_bfloat16* value,                                                            \
            const uint8_t* __restrict__ q_weight,                                                  \
            const uint8_t* __restrict__ k_weight,                                                  \
            const float* cos,                                                                      \
            const float* sin,                                                                      \
            const uint32_t* queries,                                                               \
            const uint32_t* slots,                                                                 \
            uint8_t* __restrict__ staged_q,                                                        \
            uint8_t* __restrict__ key_cache,                                                       \
            uint8_t* __restrict__ value_cache,                                                     \
            uint8_t* __restrict__ key_written,                                                     \
            uint8_t* __restrict__ value_written,                                                   \
            float* __restrict__ key_scale,                                                         \
            float* __restrict__ value_scale,                                                       \
            int64_t q_token_stride,                                                                \
            int64_t k_token_stride,                                                                \
            int64_t v_token_stride,                                                                \
            int64_t cache_page_stride,                                                             \
            int64_t cache_pos_stride,                                                              \
            int64_t cache_head_stride,                                                             \
            int64_t num_pages,                                                                     \
            int32_t tokens,                                                                        \
            int32_t q_heads,                                                                       \
            int32_t pairs,                                                                         \
            int32_t page,                                                                          \
            uint32_t page_mul,                                                                     \
            uint32_t page_shift,                                                                   \
            int32_t span,                                                                          \
            uint32_t span_mul,                                                                     \
            uint32_t span_shift,                                                                   \
            int32_t rope_mode,                                                                     \
            int32_t centred,                                                                       \
            float eps,                                                                             \
            const uint32_t* tables,                                                                \
            const uint32_t* writable,                                                              \
            const uint32_t* offsets,                                                               \
            const uint32_t* lengths,                                                               \
            int32_t table_rows,                                                                    \
            int64_t table_width) {                                                                 \
        const int32_t half_id = static_cast<int32_t>(threadIdx.x) >> 4;                            \
        const int32_t lane = static_cast<int32_t>(threadIdx.x) & 15;                               \
        const int32_t half_in_warp = half_id & 1;                                                  \
        const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 3) + half_id;                \
        rope_kv_stage_128_v16_warp<WEIGHT_F32, CACHE_FP8, QUERY_FP8, HLSE_ROPE_MODE, true>(    \
            query, key, value, q_weight, k_weight, cos, sin, queries, slots, staged_q, key_cache,  \
            value_cache, key_written, value_written, key_scale, value_scale, q_token_stride,       \
            k_token_stride, v_token_stride, cache_page_stride, cache_pos_stride,                   \
            cache_head_stride, num_pages, tokens, q_heads, pairs, page, page_mul, page_shift,      \
            span, span_mul, span_shift, rope_mode, centred, eps,                                   \
            tables, writable, offsets, lengths, table_rows, table_width,                           \
            slot_idx, static_cast<int32_t>(blockIdx.y), lane, half_in_warp);                       \
    }

DEFINE_ROPE_KV_128_OWNED_TRIPLE(f32w_fp8kv_fp8q, true, true, true)
DEFINE_ROPE_KV_128_OWNED_TRIPLE(f32w_fp8kv, true, true, false)
DEFINE_ROPE_KV_128_OWNED_TRIPLE(f32w_bf16kv, true, false, false)
DEFINE_ROPE_KV_128_OWNED_TRIPLE(bf16w_fp8kv_fp8q, false, true, true)
DEFINE_ROPE_KV_128_OWNED_TRIPLE(bf16w_fp8kv, false, true, false)
DEFINE_ROPE_KV_128_OWNED_TRIPLE(bf16w_bf16kv, false, false, false)

#undef DEFINE_ROPE_KV_128_OWNED_TRIPLE

#define MULTI_CACHE_PARAMS                                                                         \
    uint8_t* kc0, uint8_t* vc0, uint8_t* kw0, uint8_t* vw0, float* ks0, float* vs0,                \
        const uint32_t* sl0,                                                                       \
    uint8_t* kc1, uint8_t* vc1, uint8_t* kw1, uint8_t* vw1, float* ks1, float* vs1,                \
        const uint32_t* sl1,                                                                       \
    uint8_t* kc2, uint8_t* vc2, uint8_t* kw2, uint8_t* vw2, float* ks2, float* vs2,                \
        const uint32_t* sl2,                                                                       \
    uint8_t* kc3, uint8_t* vc3, uint8_t* kw3, uint8_t* vw3, float* ks3, float* vs3,                \
        const uint32_t* sl3,                                                                       \
    uint8_t* kc4, uint8_t* vc4, uint8_t* kw4, uint8_t* vw4, float* ks4, float* vs4,                \
        const uint32_t* sl4,                                                                       \
    uint8_t* kc5, uint8_t* vc5, uint8_t* kw5, uint8_t* vw5, float* ks5, float* vs5,                \
        const uint32_t* sl5,                                                                       \
    uint8_t* kc6, uint8_t* vc6, uint8_t* kw6, uint8_t* vw6, float* ks6, float* vs6,                \
        const uint32_t* sl6,                                                                       \
    uint8_t* kc7, uint8_t* vc7, uint8_t* kw7, uint8_t* vw7, float* ks7, float* vs7,                \
        const uint32_t* sl7

#define SELECT_MULTI_CACHE()                                                                       \
    const int32_t head_idx = static_cast<int32_t>(blockIdx.y);                                     \
    const int32_t layer_idx =                                                                      \
        (kv_heads > 1) ? fast_div_u31(head_idx, kvh_mul, kvh_shift) : head_idx;                    \
    const int32_t kv_h = head_idx - layer_idx * kv_heads;                                          \
    const LayerCacheSlice slice = select_layer_cache(                                              \
        layer_idx,                                                                                 \
        kc0, vc0, kw0, vw0, ks0, vs0, sl0,                                                         \
        kc1, vc1, kw1, vw1, ks1, vs1, sl1,                                                         \
        kc2, vc2, kw2, vw2, ks2, vs2, sl2,                                                         \
        kc3, vc3, kw3, vw3, ks3, vs3, sl3,                                                         \
        kc4, vc4, kw4, vw4, ks4, vs4, sl4,                                                         \
        kc5, vc5, kw5, vw5, ks5, vs5, sl5,                                                         \
        kc6, vc6, kw6, vw6, ks6, vs6, sl6,                                                         \
        kc7, vc7, kw7, vw7, ks7, vs7, sl7)

#define DEFINE_ROPE_KV_WRITE_MULTI_128_TRIPLE(SUFFIX, WEIGHT_F32, CACHE_FP8)                       \
    extern "C" __global__ void __launch_bounds__(32)                                               \
        hlse_rope_kv_write_multi_128_##SUFFIX(                                                 \
            const __nv_bfloat16* kv,                                                               \
            const uint8_t* __restrict__ k_weights,                                                 \
            const float* cos,                                                                      \
            const float* sin,                                                                      \
            MULTI_CACHE_PARAMS,                                                                    \
            int64_t kv_token_stride,                                                               \
            int64_t cache_page_stride,                                                             \
            int64_t cache_pos_stride,                                                              \
            int64_t cache_head_stride,                                                             \
            int64_t num_pages,                                                                     \
            int32_t tokens,                                                                        \
            int32_t kv_heads,                                                                      \
            uint32_t kvh_mul,                                                                      \
            uint32_t kvh_shift,                                                                    \
            int32_t pairs,                                                                         \
            int32_t page,                                                                          \
            uint32_t page_mul,                                                                     \
            uint32_t page_shift,                                                                   \
            int32_t rope_mode,                                                                     \
            int32_t centred,                                                                       \
            float eps) {                                                                           \
        SELECT_MULTI_CACHE();                                                                      \
        rope_kv_write_multi_128_warp<WEIGHT_F32, CACHE_FP8, HLSE_ROPE_MODE>(                   \
            kv, k_weights, cos, sin, slice, kv_token_stride, cache_page_stride, cache_pos_stride,  \
            cache_head_stride, num_pages, tokens, kv_heads, layer_idx, kv_h, pairs, page,          \
            page_mul, page_shift, rope_mode, centred, eps, static_cast<int32_t>(blockIdx.x),       \
            static_cast<int32_t>(threadIdx.x));                                                    \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128)                                              \
        hlse_rope_kv_write_multi_128_##SUFFIX##_w4(                                            \
            const __nv_bfloat16* kv,                                                               \
            const uint8_t* __restrict__ k_weights,                                                 \
            const float* cos,                                                                      \
            const float* sin,                                                                      \
            MULTI_CACHE_PARAMS,                                                                    \
            int64_t kv_token_stride,                                                               \
            int64_t cache_page_stride,                                                             \
            int64_t cache_pos_stride,                                                              \
            int64_t cache_head_stride,                                                             \
            int64_t num_pages,                                                                     \
            int32_t tokens,                                                                        \
            int32_t kv_heads,                                                                      \
            uint32_t kvh_mul,                                                                      \
            uint32_t kvh_shift,                                                                    \
            int32_t pairs,                                                                         \
            int32_t page,                                                                          \
            uint32_t page_mul,                                                                     \
            uint32_t page_shift,                                                                   \
            int32_t rope_mode,                                                                     \
            int32_t centred,                                                                       \
            float eps) {                                                                           \
        SELECT_MULTI_CACHE();                                                                      \
        const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;                               \
        const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;                               \
        const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 2) + warp;                   \
        rope_kv_write_multi_128_warp<WEIGHT_F32, CACHE_FP8, HLSE_ROPE_MODE>(                   \
            kv, k_weights, cos, sin, slice, kv_token_stride, cache_page_stride, cache_pos_stride,  \
            cache_head_stride, num_pages, tokens, kv_heads, layer_idx, kv_h, pairs, page,          \
            page_mul, page_shift, rope_mode, centred, eps, slot_idx, lane);                        \
    }                                                                                              \
    extern "C" __global__ void __launch_bounds__(128)                                              \
        hlse_rope_kv_write_multi_128_##SUFFIX##_v16_w4(                                        \
            const __nv_bfloat16* kv,                                                               \
            const uint8_t* __restrict__ k_weights,                                                 \
            const float* cos,                                                                      \
            const float* sin,                                                                      \
            MULTI_CACHE_PARAMS,                                                                    \
            int64_t kv_token_stride,                                                               \
            int64_t cache_page_stride,                                                             \
            int64_t cache_pos_stride,                                                              \
            int64_t cache_head_stride,                                                             \
            int64_t num_pages,                                                                     \
            int32_t tokens,                                                                        \
            int32_t kv_heads,                                                                      \
            uint32_t kvh_mul,                                                                      \
            uint32_t kvh_shift,                                                                    \
            int32_t pairs,                                                                         \
            int32_t page,                                                                          \
            uint32_t page_mul,                                                                     \
            uint32_t page_shift,                                                                   \
            int32_t rope_mode,                                                                     \
            int32_t centred,                                                                       \
            float eps) {                                                                           \
        SELECT_MULTI_CACHE();                                                                      \
        const int32_t half_id = static_cast<int32_t>(threadIdx.x) >> 4;                            \
        const int32_t lane = static_cast<int32_t>(threadIdx.x) & 15;                               \
        const int32_t half_in_warp = half_id & 1;                                                  \
        const int32_t slot_idx = (static_cast<int32_t>(blockIdx.x) << 3) + half_id;                \
        rope_kv_write_multi_128_v16_warp<WEIGHT_F32, CACHE_FP8, HLSE_ROPE_MODE>(               \
            kv, k_weights, cos, sin, slice, kv_token_stride, cache_page_stride, cache_pos_stride,  \
            cache_head_stride, num_pages, tokens, kv_heads, layer_idx, kv_h, pairs, page,          \
            page_mul, page_shift, rope_mode, centred, eps, slot_idx, lane, half_in_warp);          \
    }

DEFINE_ROPE_KV_WRITE_MULTI_128_TRIPLE(f32w_fp8kv, true, true)
DEFINE_ROPE_KV_WRITE_MULTI_128_TRIPLE(f32w_bf16kv, true, false)
DEFINE_ROPE_KV_WRITE_MULTI_128_TRIPLE(bf16w_fp8kv, false, true)
DEFINE_ROPE_KV_WRITE_MULTI_128_TRIPLE(bf16w_bf16kv, false, false)

#undef DEFINE_ROPE_KV_WRITE_MULTI_128_TRIPLE
#undef SELECT_MULTI_CACHE
#undef MULTI_CACHE_PARAMS

// Grid: `(tokens, ceil(width / 256), 1)`, Block: `32` threads (1 warp, 8 BF16 elements/lane).
extern "C" __global__ void __launch_bounds__(32) hlse_unstage_bf16(
    const __nv_bfloat16* attended,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t src_row_stride,
    int64_t dst_row_stride,
    int32_t width,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift) {
    unstage_bf16_impl<1>(
        attended, queries, out, src_row_stride, dst_row_stride, width, span, span_mul, span_shift);
}

// Grid: `(tokens, ceil(width / 1024), 1)`, Block: `128` threads (4 warps, 8 BF16 elements/lane).
extern "C" __global__ void __launch_bounds__(128) hlse_unstage_w4_bf16(
    const __nv_bfloat16* attended,
    const uint32_t* queries,
    __nv_bfloat16* __restrict__ out,
    int64_t src_row_stride,
    int64_t dst_row_stride,
    int32_t width,
    int32_t span,
    uint32_t span_mul,
    uint32_t span_shift) {
    unstage_bf16_impl<4>(
        attended, queries, out, src_row_stride, dst_row_stride, width, span, span_mul, span_shift);
}

// Grid: `(rows, ceil(width / 1024), 1)`, Block: `128` threads (4 warps, 8 BF16 elements/lane).
// Shifts right-aligned staged attention outputs back to left-aligned token order in place,
// zeroing slots past `queries[row]`. Full-span rows (`queries[row] >= span`) are already aligned
// and return immediately without touching `out`, eliminating the intermediate copy and HBM traffic.
extern "C" __global__ void __launch_bounds__(128) hlse_unstage_inplace_bf16(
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

    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (active) {
        int32_t count = static_cast<int32_t>(ld_global_u32(launder_global_addr(queries + row)));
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
                    *reinterpret_cast<uint4*>(dst) = ld_global_v4(launder_global_addr(src));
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
}
