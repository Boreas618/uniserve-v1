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
#include <stdint.h>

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
extern "C" __global__ void __launch_bounds__(256) evoserve_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int64_t rows,
    int32_t columns,
    float eps,
    int32_t centred) {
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

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
