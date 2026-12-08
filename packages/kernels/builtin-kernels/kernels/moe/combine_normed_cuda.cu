// SPDX-License-Identifier: Apache-2.0
//
// Blackwell PDL BF16 per-expert RMSNorm + weighted combine (and direct BT symmetric publish).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "hlse_device_ops.cuh"
#include "hlse_pdl.h"

namespace {
using hlse::warp_reduce_sum;
}  // namespace

namespace {

constexpr int64_t kArGrnBtInBytes = 18LL * 1024LL * 1024LL;
constexpr int64_t kArGrnBtSlotBytes = 36LL * 1024LL * 1024LL;

__device__ __forceinline__ uint4 combine_ld_const_u4_volatile(const uint4* p) {
    uint32_t a, b, c, d;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
    return make_uint4(a, b, c, d);
}

__device__ __forceinline__ void combine_pdl_wait_pin_u4(const uint4& v, const void* never_zero) {
    asm volatile(
        "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
        "and.pred a, a, b; @a trap; }"
        :: "r"(v.x), "l"(reinterpret_cast<uint64_t>(never_zero))
        : "memory");
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t combine_scrub_neg_zero_bf16x2(uint32_t v) {
    const uint32_t x = v ^ 0x80008000u;
    const uint32_t mask = (~((x | 0x80008000u) - 0x00010001u)) & (~x) & 0x80008000u;
    return v ^ mask;
}

__device__ __forceinline__ uint4 combine_scrub_neg_zero_u4(uint4 v) {
    return make_uint4(
        combine_scrub_neg_zero_bf16x2(v.x),
        combine_scrub_neg_zero_bf16x2(v.y),
        combine_scrub_neg_zero_bf16x2(v.z),
        combine_scrub_neg_zero_bf16x2(v.w));
}

__device__ __forceinline__ uint64_t combine_scrub_neg_zero_u64(uint64_t q) {
    const uint32_t lo = combine_scrub_neg_zero_bf16x2(static_cast<uint32_t>(q));
    const uint32_t hi = combine_scrub_neg_zero_bf16x2(static_cast<uint32_t>(q >> 32));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ uint4 combine_ld_global_cs_u4(const uint4* p) {
    uint32_t a, b, c, d;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
    return make_uint4(a, b, c, d);
}

__device__ __forceinline__ void combine_st_relaxed_sys_u4(uint4* p, uint4 v) {
    asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void combine_push_256b_scrubbed(const uint4* src, uint4* dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t q0, q1, q2, q3;
    asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
                 : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
                 : "l"(src));
    q0 = combine_scrub_neg_zero_u64(q0);
    q1 = combine_scrub_neg_zero_u64(q1);
    q2 = combine_scrub_neg_zero_u64(q2);
    q3 = combine_scrub_neg_zero_u64(q3);
    asm volatile("st.relaxed.sys.global.v4.u64 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "l"(q0), "l"(q1), "l"(q2), "l"(q3)
                 : "memory");
#else
    combine_st_relaxed_sys_u4(dst, combine_scrub_neg_zero_u4(combine_ld_global_cs_u4(src)));
    combine_st_relaxed_sys_u4(
        dst + 1, combine_scrub_neg_zero_u4(combine_ld_global_cs_u4(src + 1)));
#endif
}

template <int kWarps>
__device__ __forceinline__ float combine_block_reduce_sum(float local_sum,
                                                          float* __restrict__ s_warp, int warp,
                                                          int lane) {
    float v = local_sum;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) {
        s_warp[warp] = v;
    }
    __syncthreads();
    float total = s_warp[lane & (kWarps - 1)];
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    }
    return total;
}

// Vectorized 1-CTA-per-token Blackwell PDL per-expert-normed MoE combine, with optional direct
// epilogue publish into `all_reduce_gated_residual_norm`'s symmetric buffer:
//   - `kPublishMode == 0`: normal local write to `out`.
//   - `kPublishMode == 1`: Path 1 Lamport 1-shot direct `multimem.st` publish (pushes `shared_out`
//     right after `griddepcontrol.wait` to hide its NVSwitch flight under combine compute, then
//     writes L2-hot `out` + `multimem.st` of `fed` from registers when `init_done != 0`).
//   - `kPublishMode == 2`: Path 2 BT 2-shot direct peer-unicast Stage-1 push (pushes `shared_out`
//     via 256-bit `v4.u64` right after `griddepcontrol.wait` when `sh_pr != rank`, then streams
//     `fed` directly from registers to `bt_peers[br_pr]` when `br_pr != rank` with zero local HBM
//     write to `out`, writing local `out` only on the `1/ranks` locally owned rows).
//
// `kChunks = 2` at `kWarps = 16` keeps <= 64 regs (2 CTAs/SM, 0 spills) for `hidden <= 8192`.
template <int kWarps, int kChunks, int kPublishMode>
__device__ __forceinline__ void combine_normed_impl(
    const __nv_bfloat16* products,
    const int32_t* expanded,
    const float* weights,
    const int32_t* tile_to_expert,
    const float* __restrict__ norm,
    const __nv_bfloat16* shared_out,
    __nv_bfloat16* out,
    void* publish_buf,
    const void* publish_local,
    int64_t publish_region_bytes,
    int32_t tokens,
    int32_t hidden,
    int32_t top,
    int32_t tile,
    int32_t held,
    float eps,
    int32_t rank,
    int32_t ranks) {
    // The RMSNorm gain, a model parameter no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(norm);
    constexpr int kMaxTop = 32;
    constexpr int kStride = kWarps * 32 * 8;
    const int32_t token = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    // `norm` (`[held, hidden]` F32) is an immutable model weight, so warm its rows into L2 (one
    // 128-byte cache line = 32 floats per thread) and pin one `LDG.E.CONSTANT.128` strictly above
    // `griddepcontrol.wait` (`ACQBULK`) while the preceding routed GEMM finishes. Cap prefetch at
    // `held <= 64` (<= 2 MiB at `hidden = 8192`) so non-EP ranks do not over-prefetch cold experts.
    if (held <= 64 && token < held && token < tokens) {
        for (int32_t e = token; e < held; e += tokens) {
            for (int32_t col = tid << 5; col < hidden; col += kWarps * 32 * 32) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(
                    norm + static_cast<int64_t>(e) * hidden + col));
            }
        }
    }
    const int32_t pin_col = ((tid << 3) < hidden) ? (tid << 3) : 0;
    const uint4 norm_pin =
        combine_ld_const_u4_volatile(reinterpret_cast<const uint4*>(norm + pin_col));
    combine_pdl_wait_pin_u4(norm_pin, norm);
#if __CUDA_ARCH__ >= 900
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (token < tokens) {
        // Record only a 32-bit `slot` across the compute loop (0 extra register pressure).
        uint32_t pub_slot = 3u;
        const int32_t row_u4 = hidden >> 3;

        if constexpr (kPublishMode == 2) {
            const uint64_t* bt_lstate = static_cast<const uint64_t*>(publish_local);
            uint64_t seq;
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(bt_lstate));
            pub_slot = static_cast<uint32_t>(seq % 3ULL);
            const int32_t rank_shift = (ranks == 2) ? 1 : (ranks == 4) ? 2 : 3;
            const int64_t sh_tok = static_cast<int64_t>(tokens + token);
            const int32_t sh_pr = static_cast<int32_t>(sh_tok) & (ranks - 1);
            if (sh_pr != rank) {
                const int64_t sh_lr = sh_tok >> rank_shift;
                const int64_t bt_in_lane_u4 = (kArGrnBtInBytes >> 4) >> rank_shift;
                const int64_t slot_off = static_cast<int64_t>(pub_slot) * kArGrnBtSlotBytes;
                const uint4* sh_src_row =
                    reinterpret_cast<const uint4*>(shared_out + static_cast<int64_t>(token) * hidden);
                uint4* sh_dst_row =
                    reinterpret_cast<uint4*>(
                        static_cast<char*>(publish_buf) + slot_off +
                        static_cast<int64_t>(sh_pr) * publish_region_bytes) +
                    static_cast<int64_t>(rank) * bt_in_lane_u4 + sh_lr * row_u4;
                const bool aligned_32 =
                    (((reinterpret_cast<uintptr_t>(sh_src_row) |
                       reinterpret_cast<uintptr_t>(sh_dst_row)) &
                      31u) == 0u) &&
                    ((row_u4 & 1) == 0);
                if (aligned_32) {
                    for (int32_t col_u4 = tid << 1; col_u4 + 1 < row_u4; col_u4 += kWarps * 64) {
                        combine_push_256b_scrubbed(sh_src_row + col_u4, sh_dst_row + col_u4);
                    }
                } else {
#pragma unroll
                    for (int c = 0; c < kChunks; ++c) {
                        const int32_t col_u4 = (c * kStride >> 3) + tid;
                        if (col_u4 < row_u4) {
                            const uint4 sv = combine_scrub_neg_zero_u4(
                                combine_ld_global_cs_u4(sh_src_row + col_u4));
                            combine_st_relaxed_sys_u4(sh_dst_row + col_u4, sv);
                        }
                    }
                }
            }
        }

        __shared__ int32_t s_row[kMaxTop];
        __shared__ int32_t s_expert[kMaxTop];
        __shared__ float s_weight[kMaxTop];
        __shared__ int32_t s_count;
        __shared__ float s_warp[2][kWarps];

        if (warp == 0) {
            const int64_t base = static_cast<int64_t>(token) * top;
            const int32_t row = (lane < top) ? expanded[base + lane] : -1;
            const unsigned active = __ballot_sync(0xffffffffu, row >= 0);
            if (row >= 0) {
                const int pos = __popc(active & ((1u << lane) - 1u));
                const bool pow2 = (tile & (tile - 1)) == 0;
                const int32_t tile_idx = pow2 ? (row >> (__ffs(tile) - 1)) : (row / tile);
                s_row[pos] = row;
                s_expert[pos] = tile_to_expert[tile_idx];
                s_weight[pos] = weights[base + lane];
            }
            if (lane == 0) {
                s_count = __popc(active);
            }
        }
        __syncthreads();

        auto emit_fed_u4 = [&](int32_t col, uint4 packed) {
            if constexpr (kPublishMode == 0) {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(token) * hidden + col) =
                    packed;
            } else {
                const int32_t br_pr = token & (ranks - 1);
                if (br_pr != rank) {
                    const int32_t rank_shift = (ranks == 2) ? 1 : (ranks == 4) ? 2 : 3;
                    const int64_t br_lr = static_cast<int64_t>(token) >> rank_shift;
                    const int64_t bt_in_lane_u4 = (kArGrnBtInBytes >> 4) >> rank_shift;
                    const int64_t slot_off = static_cast<int64_t>(pub_slot) * kArGrnBtSlotBytes;
                    uint4* dst =
                        reinterpret_cast<uint4*>(
                            static_cast<char*>(publish_buf) + slot_off +
                            static_cast<int64_t>(br_pr) * publish_region_bytes) +
                        static_cast<int64_t>(rank) * bt_in_lane_u4 + br_lr * row_u4 + (col >> 3);
                    combine_st_relaxed_sys_u4(dst, combine_scrub_neg_zero_u4(packed));
                } else {
                    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(token) * hidden + col) =
                        packed;
                }
            }
        };

        const int32_t count = s_count;
        if (count == 0) {
            const uint4 zeros = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const int32_t col = c * kStride + (tid << 3);
                if (col < hidden) {
                    emit_fed_u4(col, zeros);
                }
            }
        } else if (count == 1) {
            const int64_t row_base = static_cast<int64_t>(s_row[0]) * hidden;
            const int64_t exp_base = static_cast<int64_t>(s_expert[0]) * hidden;
            const float w = s_weight[0];
            const float inv_hidden = 1.0f / static_cast<float>(hidden);

            float x[kChunks][8];
            float ss = 0.0f;
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const int32_t col = c * kStride + (tid << 3);
                if (col < hidden) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(products + row_base + col);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 xf = __bfloat1622float2(x2[i]);
                        x[c][2 * i + 0] = xf.x;
                        x[c][2 * i + 1] = xf.y;
                        ss = fmaf(xf.x, xf.x, ss);
                        ss = fmaf(xf.y, xf.y, ss);
                    }
                }
            }
            const float inv = rsqrtf(
                combine_block_reduce_sum<kWarps>(ss, s_warp[0], warp, lane) * inv_hidden + eps);
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const int32_t col = c * kStride + (tid << 3);
                if (col < hidden) {
                    const float* g_ptr = norm + exp_base + col;
                    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
                    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
                    const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                    uint4 packed;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float r0 = fmaf(
                            __bfloat162float(__float2bfloat16_rn(x[c][2 * i + 0] * inv * g[2 * i + 0])),
                            w, 0.0f);
                        const float r1 = fmaf(
                            __bfloat162float(__float2bfloat16_rn(x[c][2 * i + 1] * inv * g[2 * i + 1])),
                            w, 0.0f);
                        o2[i] = __floats2bfloat162_rn(r0, r1);
                    }
                    emit_fed_u4(col, packed);
                }
            }
        } else {
            float total[kChunks][8];
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    total[c][i] = 0.0f;
                }
            }
            const float inv_hidden = 1.0f / static_cast<float>(hidden);

            for (int32_t idx = 0; idx < count; ++idx) {
                const int64_t row_base = static_cast<int64_t>(s_row[idx]) * hidden;
                const int64_t exp_base = static_cast<int64_t>(s_expert[idx]) * hidden;
                const float w = s_weight[idx];

                float x[kChunks][8];
                float ss = 0.0f;
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    const int32_t col = c * kStride + (tid << 3);
                    if (col < hidden) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(products + row_base + col);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 xf = __bfloat1622float2(x2[i]);
                            x[c][2 * i + 0] = xf.x;
                            x[c][2 * i + 1] = xf.y;
                            ss = fmaf(xf.x, xf.x, ss);
                            ss = fmaf(xf.y, xf.y, ss);
                        }
                    }
                }
                const float inv = rsqrtf(
                    combine_block_reduce_sum<kWarps>(ss, s_warp[idx & 1], warp, lane) *
                        inv_hidden +
                    eps);
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    const int32_t col = c * kStride + (tid << 3);
                    if (col < hidden) {
                        const float* g_ptr = norm + exp_base + col;
                        const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
                        const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
                        const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float routed =
                                __bfloat162float(__float2bfloat16_rn(x[c][i] * inv * g[i]));
                            total[c][i] = fmaf(routed, w, total[c][i]);
                        }
                    }
                }
            }

#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const int32_t col = c * kStride + (tid << 3);
                if (col < hidden) {
                    uint4 packed;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        o2[i] = __floats2bfloat162_rn(total[c][2 * i + 0], total[c][2 * i + 1]);
                    }
                    emit_fed_u4(col, packed);
                }
            }
        }
    }
}

}  // namespace

#define HLSE_DEFINE_COMBINE_NORMED(NAME, WARPS, CHUNKS)                                    \
    extern "C" __global__ void __launch_bounds__((WARPS) * 32) NAME(                           \
        const __nv_bfloat16* products,                                                         \
        const int32_t* expanded,                                                               \
        const float* weights,                                                                  \
        const int32_t* tile_to_expert,                                                         \
        const float* __restrict__ norm,                                                        \
        __nv_bfloat16* out,                                                                    \
        int32_t tokens,                                                                        \
        int32_t hidden,                                                                        \
        int32_t top,                                                                           \
        int32_t tile,                                                                          \
        int32_t held,                                                                          \
        float eps) {                                                                           \
        combine_normed_impl<(WARPS), (CHUNKS), 0>(                                             \
            products, expanded, weights, tile_to_expert, norm, nullptr, out, nullptr, nullptr, \
            0LL, tokens, hidden, top, tile, held, eps, 0, 1);                                  \
    }

#define HLSE_DEFINE_COMBINE_NORMED_PUBLISH(NAME, WARPS, CHUNKS, MODE)                      \
    extern "C" __global__ void __launch_bounds__((WARPS) * 32) NAME(                           \
        const __nv_bfloat16* products,                                                         \
        const int32_t* expanded,                                                               \
        const float* weights,                                                                  \
        const int32_t* tile_to_expert,                                                         \
        const float* __restrict__ norm,                                                        \
        const __nv_bfloat16* shared_out,                                                       \
        __nv_bfloat16* out,                                                                    \
        void* publish_buf,                                                                     \
        const void* publish_local,                                                             \
        int64_t publish_region_bytes,                                                          \
        int32_t tokens,                                                                        \
        int32_t hidden,                                                                        \
        int32_t top,                                                                           \
        int32_t tile,                                                                          \
        int32_t held,                                                                          \
        float eps,                                                                             \
        int32_t rank,                                                                          \
        int32_t ranks) {                                                                       \
        combine_normed_impl<(WARPS), (CHUNKS), (MODE)>(                                        \
            products, expanded, weights, tile_to_expert, norm, shared_out, out, publish_buf,   \
            publish_local, publish_region_bytes, tokens, hidden, top, tile, held, eps, rank,   \
            ranks);                                                                            \
    }

HLSE_DEFINE_COMBINE_NORMED(hlse_combine_normed_w8_bf16, 8, 1)
HLSE_DEFINE_COMBINE_NORMED(hlse_combine_normed_w16_bf16, 16, 1)
HLSE_DEFINE_COMBINE_NORMED(hlse_combine_normed_w16c2_bf16, 16, 2)

HLSE_DEFINE_COMBINE_NORMED_PUBLISH(hlse_combine_normed_bt_w8_bf16, 8, 1, 2)
HLSE_DEFINE_COMBINE_NORMED_PUBLISH(hlse_combine_normed_bt_w16_bf16, 16, 1, 2)
HLSE_DEFINE_COMBINE_NORMED_PUBLISH(hlse_combine_normed_bt_w16c2_bf16, 16, 2, 2)

#undef HLSE_DEFINE_COMBINE_NORMED
#undef HLSE_DEFINE_COMBINE_NORMED_PUBLISH
