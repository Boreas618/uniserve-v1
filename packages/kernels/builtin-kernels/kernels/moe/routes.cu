// SPDX-License-Identifier: Apache-2.0
//
// `fused_moe`'s per-route products: one block of warps computes each route's gated first
// product and each token's weighted sum of its routes' second products, reading the held
// experts' stacks in place, with no sort and no permuted rows. The kernel package launches them
// for steps whose routes are too few to fill the routed products' smallest tile (`moe.rs`,
// `Tactic::Routes`).
//
// The products read BF16 or FP16 stacks and activations (the first and second products of each
// type are one template, `routes_up_gate` and `routes_down`); the down product fused with a
// shared expert is BF16 alone. The stacks are in the layout `fused_moe` reads them in
// (`checkpoint::Layout::BlockMajorK`, the arrangement trtllm-gen's routed BF16 products read):
// an expert's matrix `[rows, columns]` is stored as `[columns / 64, rows, 64]`, its columns in
// blocks of 64 elements, each block holding every row, and its rows permuted for the 128-row
// epilogue tile. A first product's rows `[up (width) | gate (width)]` are first interleaved (up
// row `c` at `2c`, gate row `c` at `2c + 1`); then within each block of 32 rows, row `r` moves to
// `(r % 4) · 8 + r / 4`.
//
// The step-produced operands (activations, slots, route weights, router gate) are read only after
// `griddepcontrol.wait`, with ordinary coherent loads, so they are not `__restrict__`: the compiler
// would otherwise turn their reads into read-only-path (`ld.global.nc`) loads, which may be served
// from a non-coherent line fetched before the predecessor's writes and which `ptxas` may move above
// the wait. The expert stacks are model weights and keep `__ldg`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "evoserve_pdl.h"

// Keep static weight loads pinned above `griddepcontrol.wait` (`ACQBULK`): without a
// never-taken trap depending on the loaded value and a non-null weight pointer, `ptxas` may sink
// `ld.global.nc` weight preloads below `ACQBULK`, defeating Blackwell PDL prologue overlap.
__device__ __forceinline__ void pin_before_wait(uint32_t dep, uint64_t never) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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

// Compiler barrier on a step-produced pointer after `griddepcontrol.wait`: prevents hoisting any
// coherent activation or routing load above `ACQBULK` without adding runtime instructions.
template <typename U>
__device__ __forceinline__ const U* launder_ptr(const U* p) {
    asm volatile("" : "+l"(p));
    return p;
}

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

/// The 16-bit element types the per-route products read and write: a pair's widening to FP32
/// and an FP32 value's rounding to nearest.
template <typename T>
struct Element;

template <>
struct Element<__nv_bfloat16> {
    using Pair = __nv_bfloat162;
    __device__ __forceinline__ static float2 widen(Pair v) { return __bfloat1622float2(v); }
    __device__ __forceinline__ static __nv_bfloat16 narrow(float v) { return __float2bfloat16(v); }
};

template <>
struct Element<__half> {
    using Pair = __half2;
    __device__ __forceinline__ static float2 widen(Pair v) { return __half22float2(v); }
    __device__ __forceinline__ static __half narrow(float v) { return __float2half_rn(v); }
};

/// The FP32 dot product of two vectors of eight `T` elements, summed in element order.
template <typename T>
__device__ __forceinline__ float dot8(uint4 a, uint4 b) {
    using Pair = typename Element<T>::Pair;
    const Pair* a2 = reinterpret_cast<const Pair*>(&a);
    const Pair* b2 = reinterpret_cast<const Pair*>(&b);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = Element<T>::widen(a2[i]);
        float2 fb = Element<T>::widen(b2[i]);
        acc = fmaf(fa.x, fb.x, acc);
        acc = fmaf(fa.y, fb.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) { return dot8<__nv_bfloat16>(a, b); }

/// 128-bit streaming global load bypassing L1 with 256B L2 sector prefetch on sm_100a+,
/// used strictly for single-use routed expert weight stacks (`up_gate`, `down`).
__device__ __forceinline__ uint4 ld128_weight_na(const uint4* ptr) {
#if __CUDA_ARCH__ >= 1000
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(ptr);
#endif
}

struct alignas(32) u64x4 {
    uint64_t a, b, c, d;
};

/// 256-bit streaming global load bypassing L1 with 256B L2 sector prefetch on sm_100a+,
/// requiring 32-byte alignment. Used for single-use routed `up_gate` weights.
__device__ __forceinline__ u64x4 ld256_weight_na(const u64x4* ptr) {
#if __CUDA_ARCH__ >= 1000
    u64x4 v;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
                 : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
                 : "l"(ptr));
    return v;
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    const uint4 lo = __ldg(p);
    const uint4 hi = __ldg(p + 1);
    u64x4 v;
    v.a = (static_cast<uint64_t>(lo.y) << 32) | lo.x;
    v.b = (static_cast<uint64_t>(lo.w) << 32) | lo.z;
    v.c = (static_cast<uint64_t>(hi.y) << 32) | hi.x;
    v.d = (static_cast<uint64_t>(hi.w) << 32) | hi.z;
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ float dot16_u64x4(u64x4 a, u64x4 b) {
    using Pair = typename Element<T>::Pair;
    const Pair* a2 = reinterpret_cast<const Pair*>(&a);
    const Pair* b2 = reinterpret_cast<const Pair*>(&b);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 fa = Element<T>::widen(a2[i]);
        float2 fb = Element<T>::widen(b2[i]);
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
///   hidden:  [tokens, hidden] T
///   up_gate: [held, 2 · intermediate, hidden] T in the stacks' layout
///   ids:     [tokens · top] U32 slots
///   gated:   [tokens · top, intermediate] T, zeros for a route whose slot is not held
///
/// `T` is BF16 or FP16 (`Element`); every product and sum is FP32.
///
/// Grid `(ceil(intermediate / 8), tokens · top)`, 256 threads: a warp an output column, the
/// token's row staged in shared memory (`hidden % 8 == 0`, `hidden · 2` bytes of it).
template <typename T>
__device__ __forceinline__ void routes_up_gate(
    const T* hidden,
    const T* __restrict__ up_gate,
    const uint32_t* ids,
    T* __restrict__ gated,
    int32_t tokens,
    int32_t top,
    int32_t hidden_size,
    int32_t intermediate,
    int32_t first_expert,
    int32_t held_experts) {
    // The expert weight stacks, model parameters no kernel of a step writes: read before the wait.
    EVOSERVE_PDL_CONSTANT(up_gate);
    const int32_t route = blockIdx.y;
    const int32_t total_routes = tokens * top;
    if (route >= total_routes) {
        return;
    }

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t col = blockIdx.x * 8 + warp_id;

    // A dependent launch may start while earlier kernels of the step still run; the wait makes all
    // their writes visible. `hidden` and `ids` are produced in the step and the expert weights read
    // depend on `ids`, so the kernel touches global memory only after it.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    hidden = launder_ptr(hidden);
    ids = launder_ptr(ids);

    extern __shared__ uint4 s_x[];
    const int32_t token = route / top;

    // Fast path for hidden_size == 2048 or 2560 (32-byte aligned, full 8-column CTA): stage 128 or
    // 160 x 256-bit vectors while resolving `ids[route]`, issue the first 2 streaming 256-bit
    // weight loads BEFORE `__syncthreads()` to overlap `s_x8` staging, then keep 4-6 LDG.256 in
    // flight within 64 registers (0 spills, 4 blocks/SM).
    if ((hidden_size == 2048 || hidden_size == 2560) &&
        (blockIdx.x * 8 + 8) <= intermediate &&
        (reinterpret_cast<uintptr_t>(hidden) & 31) == 0 &&
        (reinterpret_cast<uintptr_t>(up_gate) & 31) == 0) {
        const int32_t x_vecs8 = hidden_size >> 4;  // 128 or 160
        u64x4* s_x8 = reinterpret_cast<u64x4*>(s_x);
        const u64x4* x_row8 = reinterpret_cast<const u64x4*>(
            hidden + static_cast<int64_t>(token) * hidden_size);
        if (threadIdx.x < x_vecs8) {
            s_x8[threadIdx.x] = x_row8[threadIdx.x];
        }

        const int32_t local_e = static_cast<int32_t>(ids[route]) - first_expert;
        if (local_e < 0 || local_e >= held_experts) {
            if (lane == 0 && col < intermediate) {
                gated[static_cast<int64_t>(route) * intermediate + col] = Element<T>::narrow(0.0f);
            }
            return;
        }

        const int64_t rows_m = static_cast<int64_t>(2 * intermediate);
        const int64_t expert_stride = rows_m * hidden_size;
        const u64x4* e_base = reinterpret_cast<const u64x4*>(
            up_gate + static_cast<int64_t>(local_e) * expert_stride);
        const int64_t r_up = stored_row(2 * col);
        const int64_t r_gate = stored_row(2 * col + 1);
        const int64_t inner = static_cast<int64_t>(lane & 3);
        const int64_t kb_base = static_cast<int64_t>(lane >> 2);
        const int64_t kb_step = 8 * rows_m * 4;
        const u64x4* up_p = e_base + (kb_base * rows_m + r_up) * 4 + inner;
        const u64x4* gt_p = e_base + (kb_base * rows_m + r_gate) * 4 + inner;

        const u64x4 u0 = ld256_weight_na(up_p + 0 * kb_step);
        const u64x4 g0 = ld256_weight_na(gt_p + 0 * kb_step);
        __syncthreads();
        const u64x4 u1 = ld256_weight_na(up_p + 1 * kb_step);
        const u64x4 g1 = ld256_weight_na(gt_p + 1 * kb_step);
        const u64x4 x0 = s_x8[lane + 0];
        float up_acc = dot16_u64x4<T>(x0, u0);
        float gate_acc = dot16_u64x4<T>(x0, g0);

        const u64x4 u2 = ld256_weight_na(up_p + 2 * kb_step);
        const u64x4 g2 = ld256_weight_na(gt_p + 2 * kb_step);
        const u64x4 x1 = s_x8[lane + 32];
        up_acc += dot16_u64x4<T>(x1, u1);
        gate_acc += dot16_u64x4<T>(x1, g1);

        const u64x4 u3 = ld256_weight_na(up_p + 3 * kb_step);
        const u64x4 g3 = ld256_weight_na(gt_p + 3 * kb_step);
        const u64x4 x2 = s_x8[lane + 64];
        up_acc += dot16_u64x4<T>(x2, u2);
        gate_acc += dot16_u64x4<T>(x2, g2);

        if (hidden_size == 2560) {
            const u64x4 u4 = ld256_weight_na(up_p + 4 * kb_step);
            const u64x4 g4 = ld256_weight_na(gt_p + 4 * kb_step);
            const u64x4 x3 = s_x8[lane + 96];
            up_acc += dot16_u64x4<T>(x3, u3);
            gate_acc += dot16_u64x4<T>(x3, g3);

            const u64x4 x4 = s_x8[lane + 128];
            up_acc += dot16_u64x4<T>(x4, u4);
            gate_acc += dot16_u64x4<T>(x4, g4);
        } else {
            const u64x4 x3 = s_x8[lane + 96];
            up_acc += dot16_u64x4<T>(x3, u3);
            gate_acc += dot16_u64x4<T>(x3, g3);
        }
        up_acc = warp_reduce_sum(up_acc);
        gate_acc = warp_reduce_sum(gate_acc);

        if (lane == 0) {
            float silu_g = gate_acc / (1.0f + __expf(-gate_acc));
            gated[static_cast<int64_t>(route) * intermediate + col] =
                Element<T>::narrow(silu_g * up_acc);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    const int32_t vecs = hidden_size >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(
        hidden + static_cast<int64_t>(token) * hidden_size);
    for (int32_t i = threadIdx.x; i < vecs; i += 256) {
        s_x[i] = x_row[i];
    }

    const uint32_t expert = ids[route];
    const int32_t local_e = static_cast<int32_t>(expert) - first_expert;
    if (local_e < 0 || local_e >= held_experts) {
        if (lane == 0 && col < intermediate) {
            gated[static_cast<int64_t>(route) * intermediate + col] = Element<T>::narrow(0.0f);
        }
        return;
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

    int32_t i = lane;
    for (; i + 32 < vecs; i += 64) {
        const int64_t kb0 = static_cast<int64_t>(i >> 3);
        const int64_t inner0 = static_cast<int64_t>(i & 7);
        const int32_t i1 = i + 32;
        const int64_t kb1 = static_cast<int64_t>(i1 >> 3);
        const int64_t inner1 = static_cast<int64_t>(i1 & 7);

        const uint4 xv0 = s_x[i];
        const uint4 xv1 = s_x[i1];
        const uint4 uv0 = __ldg(e_base + (kb0 * rows_m + r_up) * 8 + inner0);
        const uint4 gv0 = __ldg(e_base + (kb0 * rows_m + r_gate) * 8 + inner0);
        const uint4 uv1 = __ldg(e_base + (kb1 * rows_m + r_up) * 8 + inner1);
        const uint4 gv1 = __ldg(e_base + (kb1 * rows_m + r_gate) * 8 + inner1);

        up_acc += dot8<T>(xv0, uv0);
        gate_acc += dot8<T>(xv0, gv0);
        up_acc += dot8<T>(xv1, uv1);
        gate_acc += dot8<T>(xv1, gv1);
    }
    if (i < vecs) {
        const int64_t kb = static_cast<int64_t>(i >> 3);
        const int64_t inner = static_cast<int64_t>(i & 7);
        const uint4 xv = s_x[i];
        const uint4 uv = __ldg(e_base + (kb * rows_m + r_up) * 8 + inner);
        const uint4 gv = __ldg(e_base + (kb * rows_m + r_gate) * 8 + inner);
        up_acc += dot8<T>(xv, uv);
        gate_acc += dot8<T>(xv, gv);
    }

    up_acc = warp_reduce_sum(up_acc);
    gate_acc = warp_reduce_sum(gate_acc);

    if (lane == 0) {
        float silu_g = gate_acc / (1.0f + __expf(-gate_acc));
        gated[static_cast<int64_t>(route) * intermediate + col] =
            Element<T>::narrow(silu_g * up_acc);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

/// The second product of every route, weighted and summed over each token's routes in route
/// order in FP32, rounded once:
///
///   out[t, h] = Σ_k weights[t, k] · down_e[h] · gated[t · top + k]
///
///   gated:   [tokens · top, intermediate] T
///   down:    [held, hidden, intermediate] T in the stacks' layout
///   ids:     [tokens, top] U32 slots
///   weights: [tokens, top] F32
///   out:     [tokens, hidden] T
///
/// Grid `(ceil(hidden / 16), tokens)`, 256 threads: a half-warp an output channel, the token's
/// gated rows staged in shared memory (`top · intermediate · 2 + top · 8` bytes).
template <typename T>
__device__ __forceinline__ void routes_down(
    const T* gated,
    const T* __restrict__ down,
    const uint32_t* ids,
    const float* weights,
    T* __restrict__ out,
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
    extern __shared__ uint8_t s_down[];
    const int32_t i_vecs = intermediate >> 3;
    const int32_t total_g_vecs = top * i_vecs;
    uint4* s_gated = reinterpret_cast<uint4*>(s_down);
    int32_t* s_local_e = reinterpret_cast<int32_t*>(s_gated + total_g_vecs);
    float* s_weights = reinterpret_cast<float*>(s_local_e + top);

    const uint4* g_base = reinterpret_cast<const uint4*>(
        gated + static_cast<int64_t>(token) * top * intermediate);

    // A dependent launch may start while earlier kernels of the step still run; the wait makes all
    // their writes visible. `gated`, `ids` and `weights` are produced in the step, so every global
    // read follows it. The expert weight stack `down`, a model parameter no kernel of a step
    // writes, is the one pointer the kernel may read before the wait.
    EVOSERVE_PDL_CONSTANT(down);
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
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

    // Fast path for the common `i_vecs == 16` (`intermediate == 128`, 1 vector per half-warp lane):
    // issue weight loads across batches of 4 routes before computing and run ONE half-warp
    // reduction over the weighted sum instead of `top` serialized reductions.
    if (i_vecs == 16) {
        const int64_t kb = static_cast<int64_t>(lane16 >> 3);
        const int64_t inner = static_cast<int64_t>(lane16 & 7);
        const int64_t col_off = (kb * rows_m + r_down) * 8 + inner;
        const uint4* down4 = reinterpret_cast<const uint4*>(down);
        const int64_t expert_u4 = expert_stride >> 3;
        float lane_total = 0.0f;

        int32_t r = 0;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        for (; r + 7 < top; r += 8) {
            const int32_t e0 = s_local_e[r + 0];
            const int32_t e1 = s_local_e[r + 1];
            const int32_t e2 = s_local_e[r + 2];
            const int32_t e3 = s_local_e[r + 3];
            const int32_t e4 = s_local_e[r + 4];
            const int32_t e5 = s_local_e[r + 5];
            const int32_t e6 = s_local_e[r + 6];
            const int32_t e7 = s_local_e[r + 7];
            const uint4 w0 = (e0 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e0) * expert_u4 + col_off) : zero4;
            const uint4 w1 = (e1 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e1) * expert_u4 + col_off) : zero4;
            const uint4 w2 = (e2 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e2) * expert_u4 + col_off) : zero4;
            const uint4 w3 = (e3 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e3) * expert_u4 + col_off) : zero4;
            const uint4 w4 = (e4 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e4) * expert_u4 + col_off) : zero4;
            const uint4 w5 = (e5 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e5) * expert_u4 + col_off) : zero4;
            const uint4 w6 = (e6 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e6) * expert_u4 + col_off) : zero4;
            const uint4 w7 = (e7 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e7) * expert_u4 + col_off) : zero4;
            if (e0 >= 0) lane_total = fmaf(s_weights[r + 0], dot8<T>(s_gated[(r + 0) * 16 + lane16], w0), lane_total);
            if (e1 >= 0) lane_total = fmaf(s_weights[r + 1], dot8<T>(s_gated[(r + 1) * 16 + lane16], w1), lane_total);
            if (e2 >= 0) lane_total = fmaf(s_weights[r + 2], dot8<T>(s_gated[(r + 2) * 16 + lane16], w2), lane_total);
            if (e3 >= 0) lane_total = fmaf(s_weights[r + 3], dot8<T>(s_gated[(r + 3) * 16 + lane16], w3), lane_total);
            if (e4 >= 0) lane_total = fmaf(s_weights[r + 4], dot8<T>(s_gated[(r + 4) * 16 + lane16], w4), lane_total);
            if (e5 >= 0) lane_total = fmaf(s_weights[r + 5], dot8<T>(s_gated[(r + 5) * 16 + lane16], w5), lane_total);
            if (e6 >= 0) lane_total = fmaf(s_weights[r + 6], dot8<T>(s_gated[(r + 6) * 16 + lane16], w6), lane_total);
            if (e7 >= 0) lane_total = fmaf(s_weights[r + 7], dot8<T>(s_gated[(r + 7) * 16 + lane16], w7), lane_total);
        }
        for (; r + 3 < top; r += 4) {
            const int32_t e0 = s_local_e[r + 0];
            const int32_t e1 = s_local_e[r + 1];
            const int32_t e2 = s_local_e[r + 2];
            const int32_t e3 = s_local_e[r + 3];
            const uint4 w0 = (e0 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e0) * expert_u4 + col_off) : zero4;
            const uint4 w1 = (e1 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e1) * expert_u4 + col_off) : zero4;
            const uint4 w2 = (e2 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e2) * expert_u4 + col_off) : zero4;
            const uint4 w3 = (e3 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e3) * expert_u4 + col_off) : zero4;
            if (e0 >= 0) lane_total = fmaf(s_weights[r + 0], dot8<T>(s_gated[(r + 0) * 16 + lane16], w0), lane_total);
            if (e1 >= 0) lane_total = fmaf(s_weights[r + 1], dot8<T>(s_gated[(r + 1) * 16 + lane16], w1), lane_total);
            if (e2 >= 0) lane_total = fmaf(s_weights[r + 2], dot8<T>(s_gated[(r + 2) * 16 + lane16], w2), lane_total);
            if (e3 >= 0) lane_total = fmaf(s_weights[r + 3], dot8<T>(s_gated[(r + 3) * 16 + lane16], w3), lane_total);
        }
        for (; r < top; ++r) {
            const int32_t e = s_local_e[r];
            if (e >= 0) {
                const uint4 wv = __ldg(down4 + static_cast<int64_t>(e) * expert_u4 + col_off);
                lane_total = fmaf(s_weights[r], dot8<T>(s_gated[r * 16 + lane16], wv), lane_total);
            }
        }
        const float total = halfwarp_reduce_sum(lane_total);
        if (lane16 == 0) {
            out[static_cast<int64_t>(token) * hidden_size + h] = Element<T>::narrow(total);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    float lane_total = 0.0f;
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
            acc += dot8<T>(gr_ptr[i], __ldg(e_base + (kb * rows_m + r_down) * 8 + inner));
        }
        lane_total = fmaf(s_weights[r], acc, lane_total);
    }

    const float total = halfwarp_reduce_sum(lane_total);
    if (lane16 == 0) {
        out[static_cast<int64_t>(token) * hidden_size + h] = Element<T>::narrow(total);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// The per-route products' entries, one for each element type of the stacks and activations.

#define EVOSERVE_ROUTES_UP_GATE(name, T)                                                        \
    extern "C" __global__ void __launch_bounds__(256, 4) name(                                \
        const T* hidden, const T* __restrict__ up_gate, const uint32_t* ids,                  \
        T* __restrict__ gated, int32_t tokens, int32_t top,                                   \
        int32_t hidden_size, int32_t intermediate, int32_t first_expert,                      \
        int32_t held_experts) {                                                               \
        routes_up_gate<T>(hidden, up_gate, ids, gated, tokens, top, hidden_size,              \
                          intermediate, first_expert, held_experts);                          \
    }

#define EVOSERVE_ROUTES_DOWN(name, T)                                                           \
    extern "C" __global__ void __launch_bounds__(256, 4) name(                                \
        const T* gated, const T* __restrict__ down, const uint32_t* ids,                      \
        const float* weights,                                                                 \
        T* __restrict__ out, int32_t tokens, int32_t top, int32_t hidden_size,                \
        int32_t intermediate, int32_t first_expert, int32_t held_experts) {                   \
        routes_down<T>(gated, down, ids, weights, out, tokens, top, hidden_size,              \
                       intermediate, first_expert, held_experts);                             \
    }

EVOSERVE_ROUTES_UP_GATE(evoserve_routes_up_gate_bf16, __nv_bfloat16)
EVOSERVE_ROUTES_UP_GATE(evoserve_routes_up_gate_f16, __half)
EVOSERVE_ROUTES_DOWN(evoserve_routes_down_bf16, __nv_bfloat16)
EVOSERVE_ROUTES_DOWN(evoserve_routes_down_f16, __half)

__device__ __forceinline__ float silu_f32_r(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32_r(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint4 silu_mul_u4_r(uint4 gv, uint4 uv) {
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 out;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(g2[i]);
        float2 uf = __bfloat1622float2(u2[i]);
        o2[i] = __floats2bfloat162_rn(silu_f32_r(gf.x) * uf.x, silu_f32_r(gf.y) * uf.y);
    }
    return out;
}

/// Fused per-route second product plus sigmoid-gated shared expert down projection:
///
///   out[t, h] = Σ_k weights[t, k] · (down_e[h] · gated[t · top + k])
///             + sigmoid(router_gate[t]) · (shared_down[h] · (silu(shared_gate[t]) ⊙ shared_up[t]))
///
/// Eliminates the separate `shared_expert_add` kernel launch and output round-trip on small
/// decode/verify batches. Only the shared down projection's weight row is fetched (into L2) before
/// `griddepcontrol.wait`; every activation and routing operand is read after it.
///
/// Grid `(ceil(hidden / 16), tokens)`, 256 threads. Dynamic shared memory:
/// `(top * intermediate + shared_k) * 2 + top * 8 + 4` bytes (rounded up to 16 bytes).
extern "C" __global__ void __launch_bounds__(256, 4) evoserve_routes_down_shared_bf16(
    const __nv_bfloat16* gated,
    const __nv_bfloat16* __restrict__ down,
    const uint32_t* ids,
    const float* weights,
    const __nv_bfloat16* shared_gate,
    const __nv_bfloat16* shared_up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ shared_down,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t top,
    int32_t hidden_size,
    int32_t intermediate,
    int32_t shared_k,
    int32_t first_expert,
    int32_t held_experts,
    int64_t shared_gate_stride,
    int64_t shared_up_stride,
    int64_t router_gate_stride) {
    // The expert weight stacks, model parameters no kernel of a step writes: read before the wait.
    EVOSERVE_PDL_CONSTANT(down);
    EVOSERVE_PDL_CONSTANT(shared_down);
    const int32_t token = blockIdx.y;
    if (token >= tokens) {
        return;
    }

    extern __shared__ uint8_t smem[];
    const int32_t i_vecs = intermediate >> 3;
    const int32_t total_g_vecs = top * i_vecs;
    const int32_t shared_vecs = shared_k >> 3;
    uint4* s_gated = reinterpret_cast<uint4*>(smem);
    uint4* s_shared_h = s_gated + total_g_vecs;
    int32_t* s_local_e = reinterpret_cast<int32_t*>(s_shared_h + shared_vecs);
    float* s_weights = reinterpret_cast<float*>(s_local_e + top);
    float* s_router_sig = s_weights + top;

    const int32_t group_id = threadIdx.x >> 4;   // 0..15
    const int32_t lane16 = threadIdx.x & 15;     // 0..15
    const int32_t h = blockIdx.x * 16 + group_id;
    const bool valid_h = (h < hidden_size);
    const uint4* sw_row = reinterpret_cast<const uint4*>(
        shared_down + static_cast<int64_t>(h) * shared_k);

    // The shared down projection's weights are immutable model parameters (`constant`). For
    // `shared_k == 128` (16 uint4s) or `shared_k == 160` (20 uint4s), preload directly into
    // registers with `__ldg` while the preceding kernel finishes (reused across tokens at T > 1,
    // so L1/L2 caching helps); for other widths prefetch into L2.
    uint4 sw_preloaded = make_uint4(0u, 0u, 0u, 0u);
    uint4 sw_preloaded_hi = make_uint4(0u, 0u, 0u, 0u);
    if (valid_h) {
        if (shared_vecs == 16) {
            sw_preloaded = __ldg(sw_row + lane16);
        } else if (shared_vecs == 20) {
            sw_preloaded = __ldg(sw_row + lane16);
            if (lane16 < 4) {
                sw_preloaded_hi = __ldg(sw_row + 16 + lane16);
            }
        } else {
            for (int32_t i = lane16 * 8; i < shared_vecs; i += 16 * 8) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(sw_row + i));
            }
        }
    }
    pin_before_wait(
        sw_preloaded.x ^ sw_preloaded.w ^ sw_preloaded_hi.x ^ sw_preloaded_hi.w,
        reinterpret_cast<uint64_t>(shared_down));

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    gated = launder_ptr(gated);
    ids = launder_ptr(ids);
    weights = launder_ptr(weights);
    shared_gate = launder_ptr(shared_gate);
    shared_up = launder_ptr(shared_up);
    router_gate = launder_ptr(router_gate);

    const bool aligned_gu =
        ((shared_gate_stride & 7) == 0) && ((shared_up_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(shared_gate) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(shared_up) & 15) == 0);

    // Fast path for the common Qwen3.6 shape (`top == 8`, `intermediate == 128`, `shared_k == 128`,
    // 16B-aligned shared activations and routing ids, 32B-aligned `down`): split each output row's
    // 16-lane half-warp into two 8-lane groups (routes 0..3 and 4..7), issuing 4 streaming 256-bit
    // Blackwell weight loads (`LDG.E.NA.ENL2.LTC256B.256`) BEFORE `__syncthreads()` so their HBM
    // latency overlaps `silu_mul` + `s_gated` staging + CTA barrier, then reduce both halves in
    // `halfwarp_reduce_sum`. Invariant across all `tokens >= 1` (`m=1..4` lossless speculation).
    if (top == 8 && i_vecs == 16 && shared_vecs == 16 && aligned_gu &&
        (reinterpret_cast<uintptr_t>(down) & 31) == 0 &&
        (reinterpret_cast<uintptr_t>(ids) & 15) == 0) {
        if (threadIdx.x < 16) {
            const uint4* sg4 = reinterpret_cast<const uint4*>(
                shared_gate + static_cast<int64_t>(token) * shared_gate_stride);
            const uint4* su4 = reinterpret_cast<const uint4*>(
                shared_up + static_cast<int64_t>(token) * shared_up_stride);
            s_shared_h[threadIdx.x] = silu_mul_u4_r(sg4[threadIdx.x], su4[threadIdx.x]);
        }
        const uint4* g_base = reinterpret_cast<const uint4*>(
            gated + static_cast<int64_t>(token) * 8 * 128);
        if (threadIdx.x < 128) {
            s_gated[threadIdx.x] = g_base[threadIdx.x];
        }
        if (threadIdx.x < 8) {
            s_weights[threadIdx.x] = weights[token * 8 + threadIdx.x];
        }
        if (threadIdx.x == 0) {
            s_router_sig[0] = sigmoid_f32_r(
                __bfloat162float(router_gate[static_cast<int64_t>(token) * router_gate_stride]));
        }

        const int32_t half = lane16 >> 3;
        const int32_t lane8 = lane16 & 7;
        const int32_t r_base = half << 2;
        const uint4 id4 = *reinterpret_cast<const uint4*>(ids + static_cast<int64_t>(token) * 8 + r_base);
        auto resolve_e = [&](uint32_t raw) -> int32_t {
            const int32_t le = static_cast<int32_t>(raw) - first_expert;
            return (le >= 0 && le < held_experts) ? le : -1;
        };
        const int32_t e0 = resolve_e(id4.x);
        const int32_t e1 = resolve_e(id4.y);
        const int32_t e2 = resolve_e(id4.z);
        const int32_t e3 = resolve_e(id4.w);

        const u64x4 zero8 = {0, 0, 0, 0};
        u64x4 w0 = zero8, w1 = zero8, w2 = zero8, w3 = zero8;
        if (valid_h) {
            const int64_t rows_m = static_cast<int64_t>(hidden_size);
            const int64_t r_down = stored_row(h);
            const int64_t col_off8 =
                ((static_cast<int64_t>(lane8 >> 2)) * rows_m + r_down) * 4 + (lane8 & 3);
            const u64x4* down8 = reinterpret_cast<const u64x4*>(down);
            const int64_t expert_u8 = (rows_m * 128) >> 4;
            if (e0 >= 0) w0 = ld256_weight_na(down8 + static_cast<int64_t>(e0) * expert_u8 + col_off8);
            if (e1 >= 0) w1 = ld256_weight_na(down8 + static_cast<int64_t>(e1) * expert_u8 + col_off8);
            if (e2 >= 0) w2 = ld256_weight_na(down8 + static_cast<int64_t>(e2) * expert_u8 + col_off8);
            if (e3 >= 0) w3 = ld256_weight_na(down8 + static_cast<int64_t>(e3) * expert_u8 + col_off8);
        }
        __syncthreads();
        if (!valid_h) {
            return;
        }

        const u64x4* s_gated8 = reinterpret_cast<const u64x4*>(s_gated);
        float lane_total = s_router_sig[0] * dot8_bf16(s_shared_h[lane16], sw_preloaded);
        if (e0 >= 0) lane_total = fmaf(s_weights[r_base + 0], dot16_u64x4<__nv_bfloat16>(s_gated8[(r_base + 0) * 8 + lane8], w0), lane_total);
        if (e1 >= 0) lane_total = fmaf(s_weights[r_base + 1], dot16_u64x4<__nv_bfloat16>(s_gated8[(r_base + 1) * 8 + lane8], w1), lane_total);
        if (e2 >= 0) lane_total = fmaf(s_weights[r_base + 2], dot16_u64x4<__nv_bfloat16>(s_gated8[(r_base + 2) * 8 + lane8], w2), lane_total);
        if (e3 >= 0) lane_total = fmaf(s_weights[r_base + 3], dot16_u64x4<__nv_bfloat16>(s_gated8[(r_base + 3) * 8 + lane8], w3), lane_total);

        const float total = halfwarp_reduce_sum(lane_total);
        if (lane16 == 0) {
            out[static_cast<int64_t>(token) * hidden_size + h] = __float2bfloat16(total);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    // Fast path for the 10-route width-192 shape (`top == 10`, `intermediate == 192` -> 12 x 256-bit
    // vectors across 3 BlockMajorK slabs, `shared_k == 160` -> 20 uint4s, 32B-aligned `down` &
    // `gated`): single-pass staging, 4-way batched 256-bit streaming weight loads (`ld256_weight_na`)
    // overlapped with preloaded `shared_down` arithmetic, staying within 64 registers (0 spills).
    if (top == 10 && i_vecs == 24 && shared_vecs == 20 && aligned_gu &&
        (reinterpret_cast<uintptr_t>(down) & 31) == 0 &&
        (reinterpret_cast<uintptr_t>(gated) & 31) == 0) {
        if (threadIdx.x < 20) {
            const uint4* sg4 = reinterpret_cast<const uint4*>(
                shared_gate + static_cast<int64_t>(token) * shared_gate_stride);
            const uint4* su4 = reinterpret_cast<const uint4*>(
                shared_up + static_cast<int64_t>(token) * shared_up_stride);
            s_shared_h[threadIdx.x] = silu_mul_u4_r(sg4[threadIdx.x], su4[threadIdx.x]);
        }
        if (threadIdx.x < 10) {
            const int32_t r = threadIdx.x;
            const int32_t local_e = static_cast<int32_t>(ids[token * 10 + r]) - first_expert;
            s_local_e[r] = (local_e >= 0 && local_e < held_experts) ? local_e : -1;
            s_weights[r] = weights[token * 10 + r];
        }
        if (threadIdx.x == 0) {
            s_router_sig[0] = sigmoid_f32_r(
                __bfloat162float(router_gate[static_cast<int64_t>(token) * router_gate_stride]));
        }
        u64x4* s_gated8 = reinterpret_cast<u64x4*>(s_gated);
        const u64x4* g_base8 = reinterpret_cast<const u64x4*>(
            gated + static_cast<int64_t>(token) * 10 * 192);
        if (threadIdx.x < 120) {
            s_gated8[threadIdx.x] = g_base8[threadIdx.x];
        }
        __syncthreads();
        if (!valid_h) {
            return;
        }

        const int64_t rows_m = static_cast<int64_t>(hidden_size);
        const int64_t r_down = stored_row(h);
        const int64_t col_off12 =
            ((static_cast<int64_t>(lane16 >> 2)) * rows_m + r_down) * 4 + (lane16 & 3);
        const u64x4* down8 = reinterpret_cast<const u64x4*>(down);
        const int64_t expert_u8 = rows_m * 12;
        const u64x4 zero8{0ULL, 0ULL, 0ULL, 0ULL};
        const bool active12 = (lane16 < 12);

        // Two 5-way batches of 256-bit streaming weight loads (5 LDG.256 in flight simultaneously,
        // freeing `sw_preloaded` during Batch 0 so both batches stay within 64 registers / 0 spills).
        const int32_t e0 = s_local_e[0], e1 = s_local_e[1], e2 = s_local_e[2], e3 = s_local_e[3], e4 = s_local_e[4];
        const u64x4 w0 = (active12 && e0 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e0) * expert_u8 + col_off12) : zero8;
        const u64x4 w1 = (active12 && e1 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e1) * expert_u8 + col_off12) : zero8;
        const u64x4 w2 = (active12 && e2 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e2) * expert_u8 + col_off12) : zero8;
        const u64x4 w3 = (active12 && e3 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e3) * expert_u8 + col_off12) : zero8;
        const u64x4 w4 = (active12 && e4 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e4) * expert_u8 + col_off12) : zero8;

        float sh_acc = dot8_bf16(s_shared_h[lane16], sw_preloaded);
        if (lane16 < 4) {
            sh_acc += dot8_bf16(s_shared_h[16 + lane16], sw_preloaded_hi);
        }
        float lane_total = s_router_sig[0] * sh_acc;

        if (active12) {
            if (e0 >= 0) lane_total = fmaf(s_weights[0], dot16_u64x4<__nv_bfloat16>(s_gated8[0 * 12 + lane16], w0), lane_total);
            if (e1 >= 0) lane_total = fmaf(s_weights[1], dot16_u64x4<__nv_bfloat16>(s_gated8[1 * 12 + lane16], w1), lane_total);
            if (e2 >= 0) lane_total = fmaf(s_weights[2], dot16_u64x4<__nv_bfloat16>(s_gated8[2 * 12 + lane16], w2), lane_total);
            if (e3 >= 0) lane_total = fmaf(s_weights[3], dot16_u64x4<__nv_bfloat16>(s_gated8[3 * 12 + lane16], w3), lane_total);
            if (e4 >= 0) lane_total = fmaf(s_weights[4], dot16_u64x4<__nv_bfloat16>(s_gated8[4 * 12 + lane16], w4), lane_total);
        }

        const int32_t e5 = s_local_e[5], e6 = s_local_e[6], e7 = s_local_e[7], e8 = s_local_e[8], e9 = s_local_e[9];
        const u64x4 w5 = (active12 && e5 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e5) * expert_u8 + col_off12) : zero8;
        const u64x4 w6 = (active12 && e6 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e6) * expert_u8 + col_off12) : zero8;
        const u64x4 w7 = (active12 && e7 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e7) * expert_u8 + col_off12) : zero8;
        const u64x4 w8 = (active12 && e8 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e8) * expert_u8 + col_off12) : zero8;
        const u64x4 w9 = (active12 && e9 >= 0) ? ld256_weight_na(down8 + static_cast<int64_t>(e9) * expert_u8 + col_off12) : zero8;
        if (active12) {
            if (e5 >= 0) lane_total = fmaf(s_weights[5], dot16_u64x4<__nv_bfloat16>(s_gated8[5 * 12 + lane16], w5), lane_total);
            if (e6 >= 0) lane_total = fmaf(s_weights[6], dot16_u64x4<__nv_bfloat16>(s_gated8[6 * 12 + lane16], w6), lane_total);
            if (e7 >= 0) lane_total = fmaf(s_weights[7], dot16_u64x4<__nv_bfloat16>(s_gated8[7 * 12 + lane16], w7), lane_total);
            if (e8 >= 0) lane_total = fmaf(s_weights[8], dot16_u64x4<__nv_bfloat16>(s_gated8[8 * 12 + lane16], w8), lane_total);
            if (e9 >= 0) lane_total = fmaf(s_weights[9], dot16_u64x4<__nv_bfloat16>(s_gated8[9 * 12 + lane16], w9), lane_total);
        }

        const float total = halfwarp_reduce_sum(lane_total);
        if (lane16 == 0) {
            out[static_cast<int64_t>(token) * hidden_size + h] = __float2bfloat16(total);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        return;
    }

    if (aligned_gu) {
        const uint4* sg4 = reinterpret_cast<const uint4*>(
            shared_gate + static_cast<int64_t>(token) * shared_gate_stride);
        const uint4* su4 = reinterpret_cast<const uint4*>(
            shared_up + static_cast<int64_t>(token) * shared_up_stride);
        for (int32_t i = threadIdx.x; i < shared_vecs; i += 256) {
            s_shared_h[i] = silu_mul_u4_r(sg4[i], su4[i]);
        }
    } else {
        __nv_bfloat16* s_sh_bf16 = reinterpret_cast<__nv_bfloat16*>(s_shared_h);
        const __nv_bfloat16* sg = shared_gate + static_cast<int64_t>(token) * shared_gate_stride;
        const __nv_bfloat16* su = shared_up + static_cast<int64_t>(token) * shared_up_stride;
        for (int32_t i = threadIdx.x; i < shared_k; i += 256) {
            s_sh_bf16[i] = __float2bfloat16(silu_f32_r(__bfloat162float(sg[i])) * __bfloat162float(su[i]));
        }
    }
    if (threadIdx.x < top) {
        const int32_t r = threadIdx.x;
        const int32_t local_e = static_cast<int32_t>(ids[token * top + r]) - first_expert;
        s_local_e[r] = (local_e >= 0 && local_e < held_experts) ? local_e : -1;
        s_weights[r] = weights[token * top + r];
    }
    if (threadIdx.x == 0) {
        s_router_sig[0] = sigmoid_f32_r(
            __bfloat162float(router_gate[static_cast<int64_t>(token) * router_gate_stride]));
    }
    const uint4* g_base = reinterpret_cast<const uint4*>(
        gated + static_cast<int64_t>(token) * top * intermediate);
    for (int32_t i = threadIdx.x; i < total_g_vecs; i += 256) {
        s_gated[i] = g_base[i];
    }
    __syncthreads();

    // The sigmoid-gated shared expert down projection.
    float lane_total = 0.0f;
    if (valid_h) {
        float sh_acc = 0.0f;
        if (shared_vecs == 16) {
            sh_acc = dot8_bf16(s_shared_h[lane16], sw_preloaded);
        } else if (shared_vecs == 20) {
            sh_acc = dot8_bf16(s_shared_h[lane16], sw_preloaded);
            if (lane16 < 4) {
                sh_acc += dot8_bf16(s_shared_h[16 + lane16], sw_preloaded_hi);
            }
        } else {
            for (int32_t i = lane16; i < shared_vecs; i += 16) {
                sh_acc += dot8_bf16(s_shared_h[i], __ldg(sw_row + i));
            }
        }
        lane_total = s_router_sig[0] * sh_acc;
    }

    const int64_t expert_stride = static_cast<int64_t>(hidden_size) * intermediate;
    const int64_t r_down = valid_h ? stored_row(h) : 0;
    const int64_t rows_m = static_cast<int64_t>(hidden_size);
    const int64_t kb16 = static_cast<int64_t>(lane16 >> 3);
    const int64_t inner16 = static_cast<int64_t>(lane16 & 7);
    const int64_t col_off16 = (kb16 * rows_m + r_down) * 8 + inner16;
    const uint4* down4 = reinterpret_cast<const uint4*>(down);
    const int64_t expert_u4 = expert_stride >> 3;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    if (!valid_h) {
        return;
    }

    if (i_vecs == 16) {
        // Issue all 8 single-use routed weight loads back-to-back with L1 bypass + 256B L2
        // prefetch, then accumulate in exact route order for bit-exact parity.
        int32_t r = 0;
        for (; r + 7 < top; r += 8) {
            const int32_t e0 = s_local_e[r + 0];
            const int32_t e1 = s_local_e[r + 1];
            const int32_t e2 = s_local_e[r + 2];
            const int32_t e3 = s_local_e[r + 3];
            const int32_t e4 = s_local_e[r + 4];
            const int32_t e5 = s_local_e[r + 5];
            const int32_t e6 = s_local_e[r + 6];
            const int32_t e7 = s_local_e[r + 7];
            const uint4 w0 = (e0 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e0) * expert_u4 + col_off16) : zero4;
            const uint4 w1 = (e1 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e1) * expert_u4 + col_off16) : zero4;
            const uint4 w2 = (e2 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e2) * expert_u4 + col_off16) : zero4;
            const uint4 w3 = (e3 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e3) * expert_u4 + col_off16) : zero4;
            const uint4 w4 = (e4 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e4) * expert_u4 + col_off16) : zero4;
            const uint4 w5 = (e5 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e5) * expert_u4 + col_off16) : zero4;
            const uint4 w6 = (e6 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e6) * expert_u4 + col_off16) : zero4;
            const uint4 w7 = (e7 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e7) * expert_u4 + col_off16) : zero4;
            if (e0 >= 0) lane_total = fmaf(s_weights[r + 0], dot8_bf16(s_gated[(r + 0) * 16 + lane16], w0), lane_total);
            if (e1 >= 0) lane_total = fmaf(s_weights[r + 1], dot8_bf16(s_gated[(r + 1) * 16 + lane16], w1), lane_total);
            if (e2 >= 0) lane_total = fmaf(s_weights[r + 2], dot8_bf16(s_gated[(r + 2) * 16 + lane16], w2), lane_total);
            if (e3 >= 0) lane_total = fmaf(s_weights[r + 3], dot8_bf16(s_gated[(r + 3) * 16 + lane16], w3), lane_total);
            if (e4 >= 0) lane_total = fmaf(s_weights[r + 4], dot8_bf16(s_gated[(r + 4) * 16 + lane16], w4), lane_total);
            if (e5 >= 0) lane_total = fmaf(s_weights[r + 5], dot8_bf16(s_gated[(r + 5) * 16 + lane16], w5), lane_total);
            if (e6 >= 0) lane_total = fmaf(s_weights[r + 6], dot8_bf16(s_gated[(r + 6) * 16 + lane16], w6), lane_total);
            if (e7 >= 0) lane_total = fmaf(s_weights[r + 7], dot8_bf16(s_gated[(r + 7) * 16 + lane16], w7), lane_total);
        }
        for (; r + 3 < top; r += 4) {
            const int32_t e0 = s_local_e[r + 0];
            const int32_t e1 = s_local_e[r + 1];
            const int32_t e2 = s_local_e[r + 2];
            const int32_t e3 = s_local_e[r + 3];
            const uint4 w0 = (e0 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e0) * expert_u4 + col_off16) : zero4;
            const uint4 w1 = (e1 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e1) * expert_u4 + col_off16) : zero4;
            const uint4 w2 = (e2 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e2) * expert_u4 + col_off16) : zero4;
            const uint4 w3 = (e3 >= 0) ? ld128_weight_na(down4 + static_cast<int64_t>(e3) * expert_u4 + col_off16) : zero4;
            if (e0 >= 0) lane_total = fmaf(s_weights[r + 0], dot8_bf16(s_gated[(r + 0) * 16 + lane16], w0), lane_total);
            if (e1 >= 0) lane_total = fmaf(s_weights[r + 1], dot8_bf16(s_gated[(r + 1) * 16 + lane16], w1), lane_total);
            if (e2 >= 0) lane_total = fmaf(s_weights[r + 2], dot8_bf16(s_gated[(r + 2) * 16 + lane16], w2), lane_total);
            if (e3 >= 0) lane_total = fmaf(s_weights[r + 3], dot8_bf16(s_gated[(r + 3) * 16 + lane16], w3), lane_total);
        }
        for (; r < top; ++r) {
            const int32_t e = s_local_e[r];
            if (e >= 0) {
                const uint4 wv = __ldg(down4 + static_cast<int64_t>(e) * expert_u4 + col_off16);
                lane_total = fmaf(s_weights[r], dot8_bf16(s_gated[r * 16 + lane16], wv), lane_total);
            }
        }
    } else {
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
            lane_total = fmaf(s_weights[r], acc, lane_total);
        }
    }

    const float total = halfwarp_reduce_sum(lane_total);
    if (lane16 == 0) {
        out[static_cast<int64_t>(token) * hidden_size + h] = __float2bfloat16(total);
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
