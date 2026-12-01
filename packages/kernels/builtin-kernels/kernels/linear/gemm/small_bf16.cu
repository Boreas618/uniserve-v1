// SPDX-License-Identifier: Apache-2.0
//
// Blackwell PDL-enabled small-M BF16 GEMV (`small_bf16.cu`):
//
//   out[m, n] = bf16_rn(alpha * sum_{k=0..K-1} float(input[m, k]) * float(weight[n, k]))
//
// Designed for narrow small-batch (`m <= 4`) linear projections where cuBLASLt's 128/256-column
// N-tiles under-fill the GPU and pay full CUDA grid barriers (no Blackwell Programmatic Dependent
// Launch): zero-smem-weight, L1-cached-input, 128-bit (`uint4`) warp-cooperative BF16 GEMV with
// FP32 accumulation (`fmaf`) and 2-deep register weight prefetching. Preloads the first two
// `uint4` weight tiles before `griddepcontrol.wait` (weights are the only operand no kernel of
// the step writes) and uses zero `__syncthreads()` when `kRowsPerCta == 4` (1 warp/row).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// Eight BF16 weights through the read-only path: the weights are model parameters no kernel of
// the step writes.
__device__ __forceinline__ uint4 load_weight_bf16x8(const __nv_bfloat16* ptr, bool aligned) {
    if (aligned) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    }
    uint4 v;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = ptr[i];
    }
    return v;
}

// Eight BF16 activations with an ordinary coherent load, after `griddepcontrol.wait`: a
// read-only-path (`__ldg` / `ld.global.nc`) load may be served from a non-coherent line fetched
// before the predecessor's writes, and `ptxas` may move it above the wait.
__device__ __forceinline__ uint4 load_input_bf16x8(const __nv_bfloat16* ptr, bool aligned) {
    if (aligned) {
        return *reinterpret_cast<const uint4*>(ptr);
    }
    uint4 v;
    auto* dst = reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = ptr[i];
    }
    return v;
}

__device__ __forceinline__ void decode_bf16x8(uint4 packed, float out[8]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.w));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
    out[4] = f2.x;
    out[5] = f2.y;
    out[6] = f3.x;
    out[7] = f3.y;
}

__device__ __forceinline__ float dot_bf16x8_f32(uint4 x_packed, const float w[8], float acc) {
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_packed.w));
    acc = fmaf(x0.x, w[0], acc);
    acc = fmaf(x0.y, w[1], acc);
    acc = fmaf(x1.x, w[2], acc);
    acc = fmaf(x1.y, w[3], acc);
    acc = fmaf(x2.x, w[4], acc);
    acc = fmaf(x2.y, w[5], acc);
    acc = fmaf(x3.x, w[6], acc);
    acc = fmaf(x3.y, w[7], acc);
    return acc;
}

// Bandwidth-optimal zero-smem-weight warp-cooperative BF16 GEMV + Blackwell PDL.
//
// - `kM`: compile-time M specialization (`1` or `4`), or `0` for runtime `1 <= m <= 8`.
// - `kRowsPerCta`: output rows per 4-warp (128-thread) CTA (`1`, `2`, or `4`):
//   - `1`: 4 warps/row (1024 BF16/iter), maximizes SM occupancy on narrow `n <= 1024, k >= 1024`.
//   - `2`: 2 warps/row (512 BF16/iter), balanced split-K on `n <= 1024, 512 <= k < 1024`.
//   - `4`: 1 warp/row (256 BF16/iter), zero `__syncthreads()` and zero shared memory.
//
// Requires `k % 8 == 0`, `in_stride % 8 == 0`, and `w_stride % 8 == 0`.
template <int kM, int kRowsPerCta>
__device__ __forceinline__ void gemv_bf16_impl(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t m,
    int32_t n,
    int32_t k,
    int64_t in_stride,
    int64_t w_stride,
    int64_t out_stride,
    float alpha) {
    static_assert(kM == 0 || kM == 1 || kM == 4, "kM must be 0, 1, or 4");
    static_assert(
        kRowsPerCta == 1 || kRowsPerCta == 2 || kRowsPerCta == 4,
        "kRowsPerCta must be 1, 2, or 4");
    constexpr int kWarps = 4;
    constexpr int kWarpsPerRow = kWarps / kRowsPerCta;
    constexpr int kStepK = kWarpsPerRow * 32 * 8;
    constexpr int kAccSize = (kM > 0) ? kM : 8;

    const int32_t tid = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t row_in_cta = warp / kWarpsPerRow;
    const int32_t sub_warp = warp - row_in_cta * kWarpsPerRow;
    const int32_t n_row = static_cast<int32_t>(blockIdx.x) * kRowsPerCta + row_in_cta;

    const bool aligned_w = ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);
    const bool aligned_x = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);

    const __nv_bfloat16* w_row = weight + static_cast<int64_t>(n_row) * w_stride;
    const int32_t col0 = (sub_warp * 32 + lane) * 8;
    const int32_t col1 = col0 + kStepK;
    const bool row_valid = n_row < n;

    // `weight` is loaded with the model, so the first two weight tiles load into registers while
    // the preceding kernel finishes.
    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (row_valid && col0 < k) {
        w_cur = load_weight_bf16x8(w_row + col0, aligned_w);
    }
    if (row_valid && col1 < k) {
        w_nxt = load_weight_bf16x8(w_row + col1, aligned_w);
    }

    // A dependent launch may start while earlier kernels of the step still run; the wait makes all
    // their writes visible. Before it the kernel may read only what no kernel of the step writes:
    // `input` is produced in the step and `out` may still be read by an earlier kernel, so both
    // are accessed after it.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    float acc[kAccSize];
#pragma unroll
    for (int mi = 0; mi < kAccSize; ++mi) {
        acc[mi] = 0.0f;
    }

    auto accum_tile = [&](int32_t col, uint4 w_packed) {
        float wf[8];
        decode_bf16x8(w_packed, wf);
        if constexpr (kM > 0) {
#pragma unroll
            for (int mi = 0; mi < kM; ++mi) {
                const uint4 x_packed =
                    load_input_bf16x8(input + static_cast<int64_t>(mi) * in_stride + col, aligned_x);
                acc[mi] = dot_bf16x8_f32(x_packed, wf, acc[mi]);
            }
        } else {
            for (int mi = 0; mi < m; ++mi) {
                const uint4 x_packed =
                    load_input_bf16x8(input + static_cast<int64_t>(mi) * in_stride + col, aligned_x);
                acc[mi] = dot_bf16x8_f32(x_packed, wf, acc[mi]);
            }
        }
    };

    if (row_valid && col0 < k) {
        accum_tile(col0, w_cur);
        for (int32_t col = col1; col < k; col += kStepK) {
            uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
            if (col + kStepK < k) {
                w_pref = load_weight_bf16x8(w_row + col + kStepK, aligned_w);
            }
            accum_tile(col, w_nxt);
            w_nxt = w_pref;
        }
    }

    // Intra-warp FP32 reduction.
    const int32_t m_eff = (kM > 0) ? kM : m;
#pragma unroll
    for (int mi = 0; mi < kAccSize; ++mi) {
        if (kM > 0 || mi < m_eff) {
            float v = acc[mi];
            v += __shfl_down_sync(0xffffffffu, v, 16);
            v += __shfl_down_sync(0xffffffffu, v, 8);
            v += __shfl_down_sync(0xffffffffu, v, 4);
            v += __shfl_down_sync(0xffffffffu, v, 2);
            v += __shfl_down_sync(0xffffffffu, v, 1);
            acc[mi] = v;
        }
    }

    if constexpr (kWarpsPerRow == 1) {
        if (lane == 0 && row_valid) {
#pragma unroll
            for (int mi = 0; mi < kAccSize; ++mi) {
                if (kM > 0 || mi < m_eff) {
                    out[static_cast<int64_t>(mi) * out_stride + n_row] =
                        __float2bfloat16_rn(acc[mi] * alpha);
                }
            }
        }
    } else {
        __shared__ float red[kRowsPerCta][kWarpsPerRow][kAccSize];
        if (lane == 0) {
#pragma unroll
            for (int mi = 0; mi < kAccSize; ++mi) {
                if (kM > 0 || mi < m_eff) {
                    red[row_in_cta][sub_warp][mi] = acc[mi];
                }
            }
        }
        __syncthreads();
        if (sub_warp == 0 && lane < m_eff && row_valid) {
            float sum = 0.0f;
#pragma unroll
            for (int sw = 0; sw < kWarpsPerRow; ++sw) {
                sum += red[row_in_cta][sw][lane];
            }
            out[static_cast<int64_t>(lane) * out_stride + n_row] =
                __float2bfloat16_rn(sum * alpha);
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace

#define DEFINE_GEMV_KERNEL(NAME, KM, KROWS)                                                     \
    extern "C" __global__ void __launch_bounds__(128, 8) NAME(                                  \
        const __nv_bfloat16* __restrict__ input,                                                \
        const __nv_bfloat16* __restrict__ weight,                                               \
        __nv_bfloat16* __restrict__ out,                                                        \
        int32_t m,                                                                              \
        int32_t n,                                                                              \
        int32_t k,                                                                              \
        int64_t in_stride,                                                                      \
        int64_t w_stride,                                                                       \
        int64_t out_stride,                                                                     \
        float alpha) {                                                                          \
        gemv_bf16_impl<KM, KROWS>(                                                              \
            input, weight, out, m, n, k, in_stride, w_stride, out_stride, alpha);               \
    }

DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m1_r1, 1, 1)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m1_r2, 1, 2)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m1_r4, 1, 4)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m4_r1, 4, 1)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m4_r2, 4, 2)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m4_r4, 4, 4)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m8_r1, 0, 1)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m8_r2, 0, 2)
DEFINE_GEMV_KERNEL(evoserve_gemv_bf16_m8_r4, 0, 4)

#undef DEFINE_GEMV_KERNEL
