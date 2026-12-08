// SPDX-License-Identifier: Apache-2.0
//
// Blackwell PDL BF16 elementwise activation kernels (`hlse_relu2_bf16`, `hlse_silu_mul_bf16`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "hlse_device_ops.cuh"
#include "hlse_pdl.h"

namespace {

using hlse::silu_f32;

__device__ __forceinline__ uint4 silu_mul_u4(uint4 gv, uint4 uv) {
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 out;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(g2[i]);
        float2 uf = __bfloat1622float2(u2[i]);
        o2[i] = __floats2bfloat162_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
    }
    return out;
}

__device__ __forceinline__ uint4 relu2_u4(uint4 uv) {
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 out;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 uf = __bfloat1622float2(u2[i]);
        const float r0 = uf.x > 0.0f ? uf.x : 0.0f;
        const float r1 = uf.y > 0.0f ? uf.y : 0.0f;
        o2[i] = __floats2bfloat162_rn(r0 * r0, r1 * r1);
    }
    return out;
}

}  // namespace

// Vectorized 128-bit Blackwell PDL BF16 element-wise `relu(x)^2` (8 BF16 elements per thread,
// 2048 elements per 256-thread CTA).
// Grid: `(ceil(elements / 2048), 1, 1)`, Block: `256` threads.
extern "C" __global__ void __launch_bounds__(256) hlse_relu2_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* __restrict__ out,
    int64_t elements) {
    const int64_t vec_idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + static_cast<int64_t>(threadIdx.x);
    const int64_t elem = vec_idx << 3;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (elem + 8 <= elements) {
        const uint4 v = *reinterpret_cast<const uint4*>(x + elem);
        *reinterpret_cast<uint4*>(out + elem) = relu2_u4(v);
    }
}

// Vectorized 128-bit Blackwell PDL BF16 gated SiLU (`bf16_rn(silu(gate) * up)`): 8 BF16 elements
// per thread (2048 elements per 256-thread CTA) over strided `[rows, cols]` BF16 inputs into
// contiguous `[rows, cols]` BF16 output.
//
// `gate` and `up` are step-produced and intentionally not `__restrict__` so `ptxas` emits coherent
// loads strictly after `griddepcontrol.wait`.
//
// Grid: `(rows, ceil(cols / 2048), 1)`, Block: `256` threads.
extern "C" __global__ void __launch_bounds__(256) hlse_silu_mul_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t cols,
    int64_t gate_stride,
    int64_t up_stride) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t col =
        (static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x)) * 8;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (row < rows && col < cols) {
        const __nv_bfloat16* g_row = gate + static_cast<int64_t>(row) * gate_stride;
        const __nv_bfloat16* u_row = up + static_cast<int64_t>(row) * up_stride;
        __nv_bfloat16* o_row = out + static_cast<int64_t>(row) * cols;
        const bool vec8 = ((cols & 7) == 0) && ((gate_stride & 7) == 0) &&
                          ((up_stride & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
        if (vec8) {
            const uint4 gv = *reinterpret_cast<const uint4*>(g_row + col);
            const uint4 uv = *reinterpret_cast<const uint4*>(u_row + col);
            *reinterpret_cast<uint4*>(o_row + col) = silu_mul_u4(gv, uv);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t c = col + i;
                if (c < cols) {
                    const float gf = __bfloat162float(g_row[c]);
                    const float uf = __bfloat162float(u_row[c]);
                    o_row[c] = __float2bfloat16_rn(silu_f32(gf) * uf);
                }
            }
        }
    }
}
