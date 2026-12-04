// SPDX-License-Identifier: Apache-2.0
//
// Vectorized 1-CTA-per-row Blackwell PDL BF16 RMS normalization (`rms_norm_cuda.cu`):
//
//   y[r, c] = bf16_rn(x[r, c] * rsqrt(mean(x[r, :]^2) + eps) * (centred ? 1 + w[c] : w[c]))
//
// Preloads the gain vector `w` into registers before `griddepcontrol.wait` to overlap HBM
// latency with the upstream kernel, holds up to 8192 BF16 columns (`4 x uint4` per thread across
// 256 threads) in registers so `x` is read once (allowing in-place `y == x` aliasing), and
// releases downstream PDL kernels immediately after writing `y`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "hlse_pdl.h"

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint4 load_bf16x8(const __nv_bfloat16* ptr, bool aligned) {
    if (aligned) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    uint4 out;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = ptr[i];
    }
    return out;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, uint4 v, bool aligned) {
    if (aligned) {
        *reinterpret_cast<uint4*>(ptr) = v;
        return;
    }
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ptr[i] = src[i];
    }
}

}  // namespace

// Grid: `(rows, 1, 1)`, Block: `(256, 1, 1)` (8 warps).
// Requires `columns > 0`, `columns <= 8192`, `columns % 8 == 0`, contiguous rows.
extern "C" __global__ void __launch_bounds__(256) hlse_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int64_t rows,
    int32_t columns,
    float eps,
    int32_t centred) {
    // The gain, a model parameter no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(w);
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t tid = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t vecs = columns >> 3;  // <= 1024 -> at most 4 vecs per thread

    const bool aligned_w = ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    const bool aligned_x = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    const bool aligned_y = ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u);

    // Preload `w` before `griddepcontrol.wait` to overlap weight HBM fetch with the upstream tail.
    uint4 wv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int32_t v = tid + it * 256;
        if (v < vecs) {
            wv[it] = load_bf16x8(w + (v << 3), aligned_w);
        }
    }

    // Before `griddepcontrol.wait` this grid reads only the gain (a model parameter) and writes
    // nothing: `x` is produced within the step and `y` may still be in use by a predecessor until
    // the wait returns.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs, and their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const __nv_bfloat16* x_row = x + row * columns;
    __nv_bfloat16* y_row = y + row * columns;

    uint4 xv[4];
    float local_ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int32_t v = tid + it * 256;
        if (v < vecs) {
            const uint4 packed = load_bf16x8(x_row + (v << 3), aligned_x);
            xv[it] = packed;
            const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p2[j]);
                local_ss = fmaf(f.x, f.x, local_ss);
                local_ss = fmaf(f.y, f.y, local_ss);
            }
        }
    }

    __shared__ float s_warp[8];
    const float w_ss = warp_reduce_sum(local_ss);
    if (lane == 0) {
        s_warp[warp] = w_ss;
    }
    __syncthreads();

    float total_ss = s_warp[lane & 7];
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        total_ss += __shfl_xor_sync(0xffffffffu, total_ss, offset);
    }
    const float inv_rms = rsqrtf(total_ss / static_cast<float>(columns) + eps);
    const float bias = (centred != 0) ? 1.0f : 0.0f;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int32_t v = tid + it * 256;
        if (v < vecs) {
            const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv[it]);
            const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv[it]);
            uint4 out_packed;
            auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_packed);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(x2[j]);
                const float2 wf = __bfloat1622float2(w2[j]);
                const float y0 = xf.x * inv_rms * (wf.x + bias);
                const float y1 = xf.y * inv_rms * (wf.y + bias);
                o2[j] = __floats2bfloat162_rn(y0, y1);
            }
            store_bf16x8(y_row + (v << 3), out_packed, aligned_y);
        }
    }
}

namespace {

template <int kWarps>
__device__ __forceinline__ float block_reduce_sum_w(float local_sum, float* __restrict__ s_warp,
                                                    int warp, int lane) {
    const float w_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_warp[warp] = w_sum;
    }
    __syncthreads();
    float total = s_warp[lane & (kWarps - 1)];
#pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    }
    return total;
}

__device__ __forceinline__ void unpack_bf16x8_grn(uint4 packed, float out[8]) {
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p2[i]);
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8_grn(const float in[8]) {
    uint4 packed;
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p2[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
    }
    return packed;
}

__device__ __forceinline__ void ldg_f32x8_grn(const float* __restrict__ ptr, float out[8]) {
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(ptr));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __forceinline__ void load_f32x8_grn(const float* ptr, float out[8]) {
    const float4 v0 = *reinterpret_cast<const float4*>(ptr);
    const float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __forceinline__ void store_f32x8_grn(float* ptr, const float in[8]) {
    *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
    *reinterpret_cast<float4*>(ptr + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

// Vectorized 1-CTA-per-row Blackwell PDL gated residual + sandwich RMSNorm.
// Preloads static FP32 model parameters via `__ldg` and precomputes `sigmoid(gate)` and `r(gate)`
// before `griddepcontrol.wait`; step-produced buffers omit `__restrict__` and are touched strictly
// after the wait. Disjoint `s_warp[3][kWarps]` slots avoid extra barriers between norms.
template <bool kBranch, bool kShared, int kWarps>
__device__ __forceinline__ void gated_residual_norm_impl(
    const __nv_bfloat16* branch,
    const __nv_bfloat16* shared,
    const float* __restrict__ shared_weight,
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* residual,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next,
    int64_t rows,
    int32_t columns,
    float eps) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t col = tid << 3;
    const bool valid_col = col < columns;

    float coeff[8];
    float kept[8];
    float pre_w[8];
    if (valid_col) {
        if constexpr (kBranch) {
            float g[8];
            ldg_f32x8_grn(gate + col, g);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gi = g[i];
                const float c = 1.0f / (1.0f + expf(-gi));
                const float large = c * sqrtf(2.0f * expf(-gi) + expf(-2.0f * gi));
                const float small = sqrtf(fmaxf(0.0f, 1.0f - c * c));
                coeff[i] = c;
                kept[i] = (gi < 1.0f) ? small : large;
            }
            if constexpr (kShared) {
                ldg_f32x8_grn(shared_weight + col, pre_w);
            } else {
                ldg_f32x8_grn(post_weight + col, pre_w);
            }
        } else {
            ldg_f32x8_grn(next_weight + col, pre_w);
        }
    }

    // The gains and gates, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(next_weight);
    if constexpr (kBranch) {
        HLSE_PDL_CONSTANT(post_weight);
        HLSE_PDL_CONSTANT(gate);
    }
    if constexpr (kShared) {
        HLSE_PDL_CONSTANT(shared_weight);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (row < rows) {
        __shared__ float s_warp[3][kWarps];
        const int64_t row_off = row * static_cast<int64_t>(columns) + col;
        const float inv_cols = 1.0f / static_cast<float>(columns);

        float res[8];
        if constexpr (kBranch) {
            float br[8];
            if (valid_col) {
                unpack_bf16x8_grn(*reinterpret_cast<const uint4*>(branch + row_off), br);
            }
            if constexpr (kShared) {
                float sh[8];
                float sh_ss = 0.0f;
                if (valid_col) {
                    unpack_bf16x8_grn(*reinterpret_cast<const uint4*>(shared + row_off), sh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sh_ss = fmaf(sh[i], sh[i], sh_ss);
                    }
                }
                const float sh_rms =
                    sqrtf(block_reduce_sum_w<kWarps>(sh_ss, s_warp[0], warp, lane) * inv_cols + eps);
                if (valid_col) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float sh_norm =
                            __bfloat162float(__float2bfloat16_rn((sh[i] / sh_rms) * pre_w[i]));
                        br[i] = __bfloat162float(__float2bfloat16_rn(br[i] + sh_norm));
                    }
                    ldg_f32x8_grn(post_weight + col, pre_w);
                }
            }
            float br_ss = 0.0f;
            if (valid_col) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    br_ss = fmaf(br[i], br[i], br_ss);
                }
            }
            const float br_inv =
                rsqrtf(block_reduce_sum_w<kWarps>(br_ss, s_warp[1], warp, lane) * inv_cols + eps);
            if (valid_col) {
                load_f32x8_grn(residual + row_off, res);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float b_norm = br[i] * br_inv * pre_w[i];
                    res[i] = fmaf(coeff[i], b_norm, kept[i] * res[i]);
                }
                store_f32x8_grn(residual + row_off, res);
                ldg_f32x8_grn(next_weight + col, pre_w);
            }
        } else {
            if (valid_col) {
                load_f32x8_grn(residual + row_off, res);
            }
        }

        float res_ss = 0.0f;
        if (valid_col) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                res_ss = fmaf(res[i], res[i], res_ss);
            }
        }
        const float res_inv =
            rsqrtf(block_reduce_sum_w<kWarps>(res_ss, s_warp[2], warp, lane) * inv_cols + eps);
        if (valid_col) {
            float out_f[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                out_f[i] = res[i] * res_inv * pre_w[i];
            }
            *reinterpret_cast<uint4*>(next + row_off) = pack_bf16x8_grn(out_f);
        }
    }
}

// High-occupancy 2-chunk 16-warp variant (`columns <= 8192`, `num_rows > 148`): keeps register
// pressure <= 64 regs/thread at 512 threads/CTA so 2 CTAs/SM (296 concurrent CTAs across 148 SMs)
// eliminate multi-wave stalls at BS >= 32 while pre-fetching static weights into L2 before the
// PDL wait.
template <bool kBranch, bool kShared, int kWarps, int kChunks>
__device__ __forceinline__ void gated_residual_norm_chunked_impl(
    const __nv_bfloat16* branch,
    const __nv_bfloat16* shared,
    const float* __restrict__ shared_weight,
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* residual,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next,
    int64_t rows,
    int32_t columns,
    float eps) {
    constexpr int kStride = kWarps * 32 * 8;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    // Prefetch model-parameter weights into L2 before waiting on upstream producers (zero extra
    // register pressure, preserving 2 CTAs/SM occupancy).
    if ((tid & 3) == 0) {
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const int32_t col = c * kStride + (tid << 3);
            if (col < columns) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(next_weight + col));
                if constexpr (kBranch) {
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(post_weight + col));
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(gate + col));
                }
                if constexpr (kShared) {
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(shared_weight + col));
                }
            }
        }
    }

    // The gains and gates, model parameters no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(next_weight);
    if constexpr (kBranch) {
        HLSE_PDL_CONSTANT(post_weight);
        HLSE_PDL_CONSTANT(gate);
    }
    if constexpr (kShared) {
        HLSE_PDL_CONSTANT(shared_weight);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (row < rows) {
        __shared__ float s_warp[3][kWarps];
        __shared__ __nv_bfloat16 s_br[kShared ? 8192 : 1];
        const int64_t row_base = row * static_cast<int64_t>(columns);
        const float inv_cols = 1.0f / static_cast<float>(columns);

        float res_ss = 0.0f;
        if constexpr (kBranch) {
            float br_ss = 0.0f;
            if constexpr (kShared) {
                float sh_ss = 0.0f;
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    const int32_t col = c * kStride + (tid << 3);
                    if (col < columns) {
                        float sh[8];
                        unpack_bf16x8_grn(
                            *reinterpret_cast<const uint4*>(shared + row_base + col), sh);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            sh_ss = fmaf(sh[i], sh[i], sh_ss);
                        }
                    }
                }
                const float sh_rms =
                    sqrtf(block_reduce_sum_w<kWarps>(sh_ss, s_warp[0], warp, lane) * inv_cols + eps);
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    const int32_t col = c * kStride + (tid << 3);
                    if (col < columns) {
                        float sh[8];
                        float br[8];
                        float sw[8];
                        unpack_bf16x8_grn(
                            *reinterpret_cast<const uint4*>(shared + row_base + col), sh);
                        unpack_bf16x8_grn(
                            *reinterpret_cast<const uint4*>(branch + row_base + col), br);
                        ldg_f32x8_grn(shared_weight + col, sw);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float sh_norm =
                                __bfloat162float(__float2bfloat16_rn((sh[i] / sh_rms) * sw[i]));
                            br[i] = __bfloat162float(__float2bfloat16_rn(br[i] + sh_norm));
                            br_ss = fmaf(br[i], br[i], br_ss);
                        }
                        *reinterpret_cast<uint4*>(s_br + col) = pack_bf16x8_grn(br);
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    const int32_t col = c * kStride + (tid << 3);
                    if (col < columns) {
                        float br[8];
                        unpack_bf16x8_grn(
                            *reinterpret_cast<const uint4*>(branch + row_base + col), br);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            br_ss = fmaf(br[i], br[i], br_ss);
                        }
                    }
                }
            }
            const float br_inv =
                rsqrtf(block_reduce_sum_w<kWarps>(br_ss, s_warp[1], warp, lane) * inv_cols + eps);
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const int32_t col = c * kStride + (tid << 3);
                if (col < columns) {
                    float br[8];
                    if constexpr (kShared) {
                        unpack_bf16x8_grn(*reinterpret_cast<const uint4*>(s_br + col), br);
                    } else {
                        unpack_bf16x8_grn(
                            *reinterpret_cast<const uint4*>(branch + row_base + col), br);
                    }
                    float pw[8];
                    float g[8];
                    float r[8];
                    ldg_f32x8_grn(post_weight + col, pw);
                    ldg_f32x8_grn(gate + col, g);
                    load_f32x8_grn(residual + row_base + col, r);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float gi = g[i];
                        const float ci = 1.0f / (1.0f + expf(-gi));
                        const float large = ci * sqrtf(2.0f * expf(-gi) + expf(-2.0f * gi));
                        const float small = sqrtf(fmaxf(0.0f, 1.0f - ci * ci));
                        const float ki = (gi < 1.0f) ? small : large;
                        r[i] = fmaf(ci, br[i] * br_inv * pw[i], ki * r[i]);
                        res_ss = fmaf(r[i], r[i], res_ss);
                    }
                    store_f32x8_grn(residual + row_base + col, r);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const int32_t col = c * kStride + (tid << 3);
                if (col < columns) {
                    float r[8];
                    load_f32x8_grn(residual + row_base + col, r);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        res_ss = fmaf(r[i], r[i], res_ss);
                    }
                }
            }
        }

        const float res_inv =
            rsqrtf(block_reduce_sum_w<kWarps>(res_ss, s_warp[2], warp, lane) * inv_cols + eps);
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const int32_t col = c * kStride + (tid << 3);
            if (col < columns) {
                float r[8];
                float nw[8];
                float out_f[8];
                load_f32x8_grn(residual + row_base + col, r);
                ldg_f32x8_grn(next_weight + col, nw);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    out_f[i] = r[i] * res_inv * nw[i];
                }
                *reinterpret_cast<uint4*>(next + row_base + col) = pack_bf16x8_grn(out_f);
            }
        }
    }
}

}  // namespace

#define HLSE_DEFINE_GRN(NAME, BRANCH, SHARED, WARPS)                                        \
    extern "C" __global__ void __launch_bounds__((WARPS) * 32) NAME(                            \
        const __nv_bfloat16* branch,                                                            \
        const __nv_bfloat16* shared,                                                            \
        const float* __restrict__ shared_weight,                                                \
        const float* __restrict__ post_weight,                                                  \
        const float* __restrict__ gate,                                                         \
        float* residual,                                                                        \
        const float* __restrict__ next_weight,                                                  \
        __nv_bfloat16* next,                                                                    \
        int64_t rows,                                                                           \
        int32_t columns,                                                                        \
        float eps) {                                                                            \
        gated_residual_norm_impl<(BRANCH), (SHARED), (WARPS)>(                                  \
            branch, shared, shared_weight, post_weight, gate, residual, next_weight, next,      \
            rows, columns, eps);                                                                \
    }

#define HLSE_DEFINE_GRN_CHUNKED(NAME, BRANCH, SHARED, WARPS, CHUNKS)                        \
    extern "C" __global__ void __launch_bounds__((WARPS) * 32) NAME(                            \
        const __nv_bfloat16* branch,                                                            \
        const __nv_bfloat16* shared,                                                            \
        const float* __restrict__ shared_weight,                                                \
        const float* __restrict__ post_weight,                                                  \
        const float* __restrict__ gate,                                                         \
        float* residual,                                                                        \
        const float* __restrict__ next_weight,                                                  \
        __nv_bfloat16* next,                                                                    \
        int64_t rows,                                                                           \
        int32_t columns,                                                                        \
        float eps) {                                                                            \
        gated_residual_norm_chunked_impl<(BRANCH), (SHARED), (WARPS), (CHUNKS)>(                \
            branch, shared, shared_weight, post_weight, gate, residual, next_weight, next,      \
            rows, columns, eps);                                                                \
    }

HLSE_DEFINE_GRN(hlse_gated_residual_norm_plain_w8_bf16, false, false, 8)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_plain_w16_bf16, false, false, 16)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_plain_w32_bf16, false, false, 32)
HLSE_DEFINE_GRN_CHUNKED(hlse_gated_residual_norm_plain_w16c2_bf16, false, false, 16, 2)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_branch_w8_bf16, true, false, 8)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_branch_w16_bf16, true, false, 16)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_branch_w32_bf16, true, false, 32)
HLSE_DEFINE_GRN_CHUNKED(hlse_gated_residual_norm_branch_w16c2_bf16, true, false, 16, 2)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_shared_w8_bf16, true, true, 8)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_shared_w16_bf16, true, true, 16)
HLSE_DEFINE_GRN(hlse_gated_residual_norm_shared_w32_bf16, true, true, 32)
HLSE_DEFINE_GRN_CHUNKED(hlse_gated_residual_norm_shared_w16c2_bf16, true, true, 16, 2)

#undef HLSE_DEFINE_GRN
#undef HLSE_DEFINE_GRN_CHUNKED
