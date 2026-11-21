// SPDX-License-Identifier: Apache-2.0
//
// `fused_moe`'s per-route products: one block of warps computes each route's gated first
// product and each token's weighted sum of its routes' second products, reading the held
// experts' stacks in place, with no sort and no permuted rows. The kernel package launches them
// for steps whose routes are too few to fill the routed products' smallest tile (`moe.rs`,
// `Tactic::Routes`).
//
// The stacks are in the layout `fused_moe` reads them in (`checkpoint::Layout::BlockMajorK`, the
// arrangement trtllm-gen's routed BF16 products read): an expert's matrix `[rows, columns]` is
// stored as `[columns / 64, rows, 64]`, its columns in blocks of 64 elements, each block holding
// every row, and its rows permuted for the 128-row epilogue tile. A first product's rows
// `[up (width) | gate (width)]` are first interleaved (up row `c` at `2c`, gate row `c` at
// `2c + 1`); then within each block of 32 rows, row `r` moves to `(r % 4) · 8 + r / 4`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(a2[i]);
        float2 fb = __bfloat1622float2(b2[i]);
        acc = fmaf(fa.x, fb.x, acc);
        acc = fmaf(fa.y, fb.y, acc);
    }
    return acc;
}

/// The stored row of logical row `r` of an expert's matrix: its place after the epilogue
/// tile's permutation of each block of 32 rows (the module documentation).
__device__ __forceinline__ int32_t stored_row(int32_t r) {
    const int32_t within = r & 31;
    return (r & ~31) + ((within & 3) << 3) + (within >> 2);
}

/// The first product of every route, gated:
///
///   gated[route, c] = silu(gate_e[c] · x) · (up_e[c] · x),  x = hidden[route / top]
///
///   hidden:  [tokens, hidden] BF16
///   up_gate: [held, 2 · intermediate, hidden] BF16 in the stacks' layout
///   ids:     [tokens · top] U32 slots
///   gated:   [tokens · top, intermediate] BF16, zeros for a route whose slot is not held
///
/// Grid `(ceil(intermediate / 8), tokens · top)`, 256 threads: a warp an output column, the
/// token's row staged in shared memory (`hidden % 8 == 0`, `hidden · 2` bytes of it).
extern "C" __global__ void __launch_bounds__(256) uniserve_routes_up_gate_bf16(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ up_gate,
    const uint32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ gated,
    int32_t tokens,
    int32_t top,
    int32_t hidden_size,
    int32_t intermediate,
    int32_t first_expert,
    int32_t held_experts) {
    const int32_t route = blockIdx.y;
    const int32_t total_routes = tokens * top;
    if (route >= total_routes) {
        return;
    }

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t col = blockIdx.x * 8 + warp_id;

    const uint32_t expert = ids[route];
    const int32_t local_e = static_cast<int32_t>(expert) - first_expert;
    if (local_e < 0 || local_e >= held_experts) {
        if (lane == 0 && col < intermediate) {
            gated[static_cast<int64_t>(route) * intermediate + col] = __float2bfloat16(0.0f);
        }
        return;
    }

    extern __shared__ uint4 s_x[];
    const int32_t token = route / top;
    const int32_t vecs = hidden_size >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(
        hidden + static_cast<int64_t>(token) * hidden_size);
    for (int32_t i = threadIdx.x; i < vecs; i += 256) {
        s_x[i] = x_row[i];
    }
    __syncthreads();

    if (col >= intermediate) {
        return;
    }

    // Column block `kb` of the expert holds every row's 64 elements (8 vectors) of it.
    const int64_t expert_stride = static_cast<int64_t>(2 * intermediate) * hidden_size;
    const uint4* e_base = reinterpret_cast<const uint4*>(
        up_gate + static_cast<int64_t>(local_e) * expert_stride);
    const int64_t rows_m = static_cast<int64_t>(2 * intermediate);
    const int64_t r_up = stored_row(2 * col);
    const int64_t r_gate = stored_row(2 * col + 1);
    float up_acc = 0.0f;
    float gate_acc = 0.0f;
    for (int32_t i = lane; i < vecs; i += 32) {
        const int64_t kb = static_cast<int64_t>(i >> 3);
        const int64_t inner = static_cast<int64_t>(i & 7);
        uint4 xv = s_x[i];
        uint4 uv = __ldg(e_base + (kb * rows_m + r_up) * 8 + inner);
        uint4 gv = __ldg(e_base + (kb * rows_m + r_gate) * 8 + inner);
        up_acc += dot8_bf16(xv, uv);
        gate_acc += dot8_bf16(xv, gv);
    }

    up_acc = warp_reduce_sum(up_acc);
    gate_acc = warp_reduce_sum(gate_acc);

    if (lane == 0) {
        float silu_g = gate_acc / (1.0f + __expf(-gate_acc));
        gated[static_cast<int64_t>(route) * intermediate + col] =
            __float2bfloat16(silu_g * up_acc);
    }
}

/// The second product of every route, weighted and summed over each token's routes in route
/// order in FP32, rounded once:
///
///   out[t, h] = Σ_k weights[t, k] · down_e[h] · gated[t · top + k]
///
///   gated:   [tokens · top, intermediate] BF16
///   down:    [held, hidden, intermediate] BF16 in the stacks' layout
///   ids:     [tokens, top] U32 slots
///   weights: [tokens, top] F32
///   out:     [tokens, hidden] BF16
///
/// Grid `(ceil(hidden / 16), tokens)`, 256 threads: a half-warp an output channel, the token's
/// gated rows staged in shared memory (`top · intermediate · 2 + top · 8` bytes).
extern "C" __global__ void __launch_bounds__(256) uniserve_routes_down_bf16(
    const __nv_bfloat16* __restrict__ gated,
    const __nv_bfloat16* __restrict__ down,
    const uint32_t* __restrict__ ids,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t top,
    int32_t hidden_size,
    int32_t intermediate,
    int32_t first_expert,
    int32_t held_experts) {
    const int32_t token = blockIdx.y;
    if (token >= tokens) {
        return;
    }

    // Dynamic shared memory layout:
    //   uint4  s_gated[top * (intermediate / 8)]
    //   int32  s_local_e[top]
    //   float  s_weights[top]
    extern __shared__ uint8_t smem[];
    const int32_t i_vecs = intermediate >> 3;
    const int32_t total_g_vecs = top * i_vecs;
    uint4* s_gated = reinterpret_cast<uint4*>(smem);
    int32_t* s_local_e = reinterpret_cast<int32_t*>(s_gated + total_g_vecs);
    float* s_weights = reinterpret_cast<float*>(s_local_e + top);

    const uint4* g_base = reinterpret_cast<const uint4*>(
        gated + static_cast<int64_t>(token) * top * intermediate);
    for (int32_t i = threadIdx.x; i < total_g_vecs; i += 256) {
        s_gated[i] = g_base[i];
    }
    if (threadIdx.x < top) {
        const int32_t r = threadIdx.x;
        const int32_t local_e = static_cast<int32_t>(ids[token * top + r]) - first_expert;
        s_local_e[r] = (local_e >= 0 && local_e < held_experts) ? local_e : -1;
        s_weights[r] = weights[token * top + r];
    }
    __syncthreads();

    const int32_t group_id = threadIdx.x >> 4;   // 0..15
    const int32_t lane16 = threadIdx.x & 15;     // 0..15
    const int32_t h = blockIdx.x * 16 + group_id;
    if (h >= hidden_size) {
        return;
    }

    const int64_t expert_stride = static_cast<int64_t>(hidden_size) * intermediate;
    const int64_t r_down = stored_row(h);
    const int64_t rows_m = static_cast<int64_t>(hidden_size);
    float total = 0.0f;

    for (int32_t r = 0; r < top; ++r) {
        const int32_t local_e = s_local_e[r];
        if (local_e < 0) {
            continue;
        }
        const uint4* gr_ptr = s_gated + static_cast<int64_t>(r) * i_vecs;
        const uint4* e_base = reinterpret_cast<const uint4*>(
            down + static_cast<int64_t>(local_e) * expert_stride);
        float acc = 0.0f;
        for (int32_t i = lane16; i < i_vecs; i += 16) {
            const int64_t kb = static_cast<int64_t>(i >> 3);
            const int64_t inner = static_cast<int64_t>(i & 7);
            acc += dot8_bf16(gr_ptr[i], __ldg(e_base + (kb * rows_m + r_down) * 8 + inner));
        }
        acc = halfwarp_reduce_sum(acc);
        if (lane16 == 0) {
            total = fmaf(s_weights[r], acc, total);
        }
    }

    if (lane16 == 0) {
        out[static_cast<int64_t>(token) * hidden_size + h] = __float2bfloat16(total);
    }
}
