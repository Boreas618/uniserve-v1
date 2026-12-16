// SPDX-License-Identifier: Apache-2.0
//
// Fused shared-expert MLP + sigmoid-gated residual add (`shared_expert_add`):
//
//   h[t, k]      = bf16_rn(silu(gate[t, k]) * up[t, k])
//   target[t, n] = bf16_rn(float(target[t, n]) + sigmoid(router_gate[t]) * (h[t] · weight[n]))
//
// Replaces three separate launches (`silu_and_mul`, `down_proj` GEMM, `sigmoid_gated_add`)
// and two intermediate tensors with one kernel across all batch sizes:
// - `hlse_shared_expert_small_bf16` (`tokens <= 8`): stages all `tokens` gated activations
//   in shared memory and streams `weight` once across all tokens (1 warp per output row).
// - `hlse_shared_expert_narrow_bf16` (`8 < tokens <= 32`): 32x16x64 4-warp `cp.async`
//   double-buffered BF16 tensor-core kernel doubling CTA occupancy on small batches.
// - `hlse_shared_expert_med_bf16` (`32 < tokens <= 512`): 32x32x64 4-warp `cp.async`
//   double-buffered BF16 tensor-core kernel (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`).
// - `hlse_shared_expert_large_bf16` (`tokens > 512`): 64x64x64 4-warp `cp.async`
//   double-buffered BF16 tensor-core kernel cutting weight HBM reads 4x vs 32x16.
//
// The step-produced operands (`gate`, `up`, `router_gate`, the routed products and their routing)
// are read only after `griddepcontrol.wait`, with ordinary coherent loads, so they are not
// `__restrict__`: the compiler would otherwise turn their reads into read-only-path
// (`ld.global.nc`) loads, which may be served from a non-coherent line fetched before the
// predecessor's writes and which `ptxas` may move above the wait. `weight` is a model weight and
// keeps `__ldg`.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "hlse_device_ops.cuh"
#include "hlse_pdl.h"

namespace {

using hlse::sigmoid_f32;
using hlse::silu_f32;
using hlse::warp_reduce_sum;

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

}  // namespace

// Small-batch fused shared expert (`tokens <= 8`, `k % 8 == 0`).
// Grid: `(ceil(n / 8), 1, 1)`, Block: `256` threads (8 warps, 1 warp per output channel).
// Dynamic shared memory: `tokens * k * 2 + tokens * 4` bytes.
extern "C" __global__ void __launch_bounds__(256) hlse_shared_expert_small_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ target,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    // The weight, a model parameter no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(weight);
    constexpr int kMaxSmallTokens = 8;
    extern __shared__ uint8_t smem[];
    __nv_bfloat16* s_h = reinterpret_cast<__nv_bfloat16*>(smem);
    float* s_sig = reinterpret_cast<float*>(s_h + static_cast<int64_t>(tokens) * k);

    const int32_t warp_id = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t col_n = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;

    // `weight` is loaded with the model, so each warp prefetches its row into L2 (one 128-byte
    // line, 64 elements, per lane and step) while the preceding kernel finishes.
    if (col_n < n) {
        const __nv_bfloat16* w_line = weight + static_cast<int64_t>(col_n) * k;
        for (int32_t e = lane * 64; e < k; e += 32 * 64) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(w_line + e));
        }
    }

    // A dependent launch may start while earlier kernels of the step still run; the wait makes all
    // their writes visible. `gate`, `up`, `router_gate` and `target` are produced in the step, so
    // every access to them follows it.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    // Cooperatively compute gated activations `silu(gate) * up` into shared memory.
    const int32_t k_u4 = k >> 3;
    const int32_t total_u4 = tokens * k_u4;
    const bool aligned_gu =
        ((gate_stride & 7) == 0) && ((up_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(up) & 15) == 0);

    if (aligned_gu) {
        uint4* s_h4 = reinterpret_cast<uint4*>(s_h);
        for (int32_t idx = threadIdx.x; idx < total_u4; idx += 256) {
            const int32_t t = idx / k_u4;
            const int32_t kv = idx - t * k_u4;
            const uint4 gv = reinterpret_cast<const uint4*>(gate + t * gate_stride)[kv];
            const uint4 uv = reinterpret_cast<const uint4*>(up + t * up_stride)[kv];
            s_h4[idx] = silu_mul_u4(gv, uv);
        }
    } else {
        const int32_t total = tokens * k;
        for (int32_t idx = threadIdx.x; idx < total; idx += 256) {
            const int32_t t = idx / k;
            const int32_t col = idx - t * k;
            const float g = __bfloat162float(gate[t * gate_stride + col]);
            const float u = __bfloat162float(up[t * up_stride + col]);
            s_h[idx] = __float2bfloat16(silu_f32(g) * u);
        }
    }

    if (threadIdx.x < tokens) {
        s_sig[threadIdx.x] =
            sigmoid_f32(__bfloat162float(router_gate[threadIdx.x * router_gate_stride]));
    }
    __syncthreads();

    if (col_n >= n) {
        return;
    }

    // Stream `weight[col_n, 0..k)` once across all `tokens` with compile-time unrolled
    // accumulators so `acc` remains 100% register-resident (zero local-memory spills).
    float acc[kMaxSmallTokens];
#pragma unroll
    for (int t = 0; t < kMaxSmallTokens; ++t) {
        acc[t] = 0.0f;
    }

    const int32_t k_u2 = k >> 2;
    const uint2* w_row = reinterpret_cast<const uint2*>(
        weight + static_cast<int64_t>(col_n) * k);
    const uint2* h_u2 = reinterpret_cast<const uint2*>(s_h);

    for (int32_t kv = lane; kv < k_u2; kv += 32) {
        const uint2 wv = __ldg(w_row + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(w2[0]);
        const float2 wf1 = __bfloat1622float2(w2[1]);

#pragma unroll
        for (int t = 0; t < kMaxSmallTokens; ++t) {
            if (t < tokens) {
                const uint2 hv = h_u2[t * k_u2 + kv];
                const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
                const float2 hf0 = __bfloat1622float2(h2[0]);
                const float2 hf1 = __bfloat1622float2(h2[1]);
                acc[t] = fmaf(hf0.x, wf0.x, acc[t]);
                acc[t] = fmaf(hf0.y, wf0.y, acc[t]);
                acc[t] = fmaf(hf1.x, wf1.x, acc[t]);
                acc[t] = fmaf(hf1.y, wf1.y, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < kMaxSmallTokens; ++t) {
        if (t < tokens) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const int64_t idx = static_cast<int64_t>(t) * n + col_n;
                const float cur = __bfloat162float(target[idx]);
                target[idx] = __float2bfloat16(fmaf(s_sig[t], sum, cur));
            }
        }
    }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

// 4-warp (128-thread, 2x2 warp grid) double-buffered `cp.async` BF16 Tensor-Core fused shared
// expert (`(kBM/2) x (kBN/2)` per warp).
// `kBK = 64` with `kSmemStride = 72` BF16 (36 words, 36 mod 32 = 4) guarantees 16-byte alignment
// and zero bank conflicts across all 32 lanes of `mma.sync.aligned.m16n8k16`.
template <int kBM, int kBN>
__device__ __forceinline__ void shared_expert_mma_impl(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ target,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    // The weight, a model parameter no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(weight);
    constexpr int kBK = 64;
    constexpr int kSmemStride = kBK + 8;  // 72 BF16 = 144 B (16-byte aligned, bank-conflict free)
    constexpr int kThreads = 128;
    constexpr int kWarpM = kBM / 2;
    constexpr int kWarpN = kBN / 2;
    constexpr int kMmaM = kWarpM / 16;
    constexpr int kMmaN = kWarpN / 8;
    constexpr int kVecA = (kBM * (kBK / 8)) / kThreads;
    constexpr int kVecB = (kBN * (kBK / 8)) / kThreads;

    __shared__ alignas(16) __nv_bfloat16 s_a[2][kBM][kSmemStride];
    __shared__ alignas(16) __nv_bfloat16 s_b[2][kBN][kSmemStride];
    __shared__ float s_sig[kBM];

    const int32_t tid = threadIdx.x;
    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;

    const int32_t warp_id = tid >> 5;            // 0..3
    const int32_t lane = tid & 31;
    const int32_t warp_m = (warp_id >> 1) * kWarpM;
    const int32_t warp_n = (warp_id & 1) * kWarpN;
    const int32_t group_id = lane >> 2;          // 0..7
    const int32_t tid4 = lane & 3;               // 0..3

    float d[kMmaM][kMmaN][4];
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            d[mi][ni][0] = 0.0f;
            d[mi][ni][1] = 0.0f;
            d[mi][ni][2] = 0.0f;
            d[mi][ni][3] = 0.0f;
        }
    }

    const bool aligned_gu =
        ((gate_stride & 7) == 0) && ((up_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(up) & 15) == 0);
    const bool aligned_w =
        ((k & 7) == 0) && ((reinterpret_cast<uintptr_t>(weight) & 15) == 0);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto load_weight = [&](int stage, int32_t k0) {
        // Issue async HBM -> smem copies for `weight` first so they overlap with `silu_mul` + MMA.
#pragma unroll
        for (int u = 0; u < kVecB; ++u) {
            const int32_t idx = tid + u * kThreads;
            const int32_t row = idx >> 3;
            const int32_t col = (idx & 7) << 3;
            const int32_t k_idx = k0 + col;
            const int32_t col_n = n_base + row;
            if (col_n < n && k_idx + 8 <= k) {
                if (aligned_w) {
                    cp_async_cg_16(
                        &s_b[stage][row][col],
                        weight + static_cast<int64_t>(col_n) * k + k_idx);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_b[stage][row][col + j] =
                            weight[static_cast<int64_t>(col_n) * k + k_idx + j];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_b[stage][row][col]) = zero4;
            }
        }
        if (aligned_w) {
            cp_async_commit();
        }
    };

    auto load_activation = [&](int stage, int32_t k0) {
        // Compute `silu(gate) * up` into `s_a[stage]` while `weight` streams via `cp.async`.
#pragma unroll
        for (int u = 0; u < kVecA; ++u) {
            const int32_t idx = tid + u * kThreads;
            const int32_t row = idx >> 3;
            const int32_t col = (idx & 7) << 3;
            const int32_t k_idx = k0 + col;
            const int32_t m = m_base + row;
            if (m < tokens && k_idx + 8 <= k) {
                if (aligned_gu) {
                    const uint4 gv = *reinterpret_cast<const uint4*>(
                        gate + static_cast<int64_t>(m) * gate_stride + k_idx);
                    const uint4 uv = *reinterpret_cast<const uint4*>(
                        up + static_cast<int64_t>(m) * up_stride + k_idx);
                    *reinterpret_cast<uint4*>(&s_a[stage][row][col]) = silu_mul_u4(gv, uv);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float g = __bfloat162float(
                            gate[static_cast<int64_t>(m) * gate_stride + k_idx + j]);
                        const float upv = __bfloat162float(
                            up[static_cast<int64_t>(m) * up_stride + k_idx + j]);
                        s_a[stage][row][col + j] = __float2bfloat16(silu_f32(g) * upv);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_a[stage][row][col]) = zero4;
            }
        }
    };

    auto load_stage = [&](int stage, int32_t k0) {
        load_weight(stage, k0);
        load_activation(stage, k0);
    };

    // Prologue: load tile 0 into stage 0.
    int stage = 0;
    load_weight(0, 0);

    // A dependent launch may start while earlier kernels of the step still run; the wait makes all
    // their writes visible. Before it the kernel may read only what no kernel of the step writes,
    // so only the weight tile of stage 0 streams in while the preceding kernel finishes. The gated
    // activations, the router gate and `target` are produced in the step and are accessed after it.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (tid < kBM) {
        const int32_t m = m_base + tid;
        s_sig[tid] = (m < tokens)
                         ? sigmoid_f32(__bfloat162float(router_gate[m * router_gate_stride]))
                         : 0.0f;
    }
    load_activation(0, 0);
    if (aligned_w) {
        cp_async_wait_all();
    }
    __syncthreads();

    for (int32_t k0 = 0; k0 < k; k0 += kBK) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const bool has_next = (k0 + kBK) < k;

        if (has_next) {
            load_stage(nxt, k0 + kBK);
        }

        // 4 steps of `mma.sync.aligned.m16n8k16` across BK=64 on stage `cur` via `ldmatrix`.
#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            uint32_t a_frag[kMmaM][4];
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                const int32_t a_row = warp_m + mi * 16 + (lane & 15);
                const int32_t a_col = kk + ((lane >> 4) << 3);
                ldmatrix_x4(
                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    &s_a[cur][a_row][a_col]);
            }

            if constexpr (kMmaN % 2 == 0) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ni += 2) {
                    const int32_t b_row = warp_n + (ni + (lane >> 4)) * 8 + (lane & 7);
                    const int32_t b_col = kk + (((lane >> 3) & 1) << 3);
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, &s_b[cur][b_row][b_col]);
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]),
                              "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b00), "r"(b01));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d[mi][ni + 1][0]), "+f"(d[mi][ni + 1][1]),
                              "+f"(d[mi][ni + 1][2]), "+f"(d[mi][ni + 1][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b10), "r"(b11));
                    }
                }
            } else {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    const int32_t b_row = warp_n + ni * 8 + (lane & 7);
                    const int32_t b_col = kk + (((lane >> 3) & 1) << 3);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &s_b[cur][b_row][b_col]);
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]),
                              "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b0), "r"(b1));
                    }
                }
            }
        }

        if (has_next) {
            if (aligned_w) {
                cp_async_wait_all();
            }
            __syncthreads();
            stage = nxt;
        }
    }

    // Epilogue: `target[m, col_n..+1] += s_sig[m] * acc[m, col_n..+1]`.
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int32_t row0 = warp_m + mi * 16 + group_id;
        const int32_t row1 = row0 + 8;
        const int32_t m0 = m_base + row0;
        const int32_t m1 = m_base + row1;
        const float sig0 = s_sig[row0];
        const float sig1 = s_sig[row1];

#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int32_t col_n = n_base + warp_n + ni * 8 + tid4 * 2;
            if (col_n + 1 < n) {
                if (m0 < tokens) {
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
                        target + static_cast<int64_t>(m0) * n + col_n);
                    const float2 cur = __bfloat1622float2(*dst);
                    *dst = __floats2bfloat162_rn(
                        fmaf(sig0, d[mi][ni][0], cur.x), fmaf(sig0, d[mi][ni][1], cur.y));
                }
                if (m1 < tokens) {
                    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(
                        target + static_cast<int64_t>(m1) * n + col_n);
                    const float2 cur = __bfloat1622float2(*dst);
                    *dst = __floats2bfloat162_rn(
                        fmaf(sig1, d[mi][ni][2], cur.x), fmaf(sig1, d[mi][ni][3], cur.y));
                }
            }
        }
    }
}

// Narrow-batch (`8 < tokens <= 32`) 32x16x64 4-warp BF16 Tensor-Core fused shared expert.
// Doubles CTA count vs 32x32 (`128` vs `64` CTAs at `n = 2048, tokens = 32`) to saturate B200 SMs.
// Grid: `(ceil(n / 16), ceil(tokens / 32), 1)`, Block: `128` threads.
extern "C" __global__ void __launch_bounds__(128) hlse_shared_expert_narrow_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ target,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    shared_expert_mma_impl<32, 16>(
        gate, up, router_gate, weight, target,
        tokens, k, n, gate_stride, up_stride, router_gate_stride);
}

// Medium-batch (`32 < tokens <= 512`) 32x32x64 4-warp BF16 Tensor-Core fused shared expert.
// Grid: `(ceil(n / 32), ceil(tokens / 32), 1)`, Block: `128` threads.
extern "C" __global__ void __launch_bounds__(128) hlse_shared_expert_med_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ target,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    shared_expert_mma_impl<32, 32>(
        gate, up, router_gate, weight, target,
        tokens, k, n, gate_stride, up_stride, router_gate_stride);
}

// Large-batch (`tokens > 512`) 64x64x64 4-warp BF16 Tensor-Core fused shared expert.
// Grid: `(ceil(n / 64), ceil(tokens / 64), 1)`, Block: `128` threads.
extern "C" __global__ void __launch_bounds__(128) hlse_shared_expert_large_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ target,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    shared_expert_mma_impl<64, 64>(
        gate, up, router_gate, weight, target,
        tokens, k, n, gate_stride, up_stride, router_gate_stride);
}

namespace {

__device__ __forceinline__ void accumulate_routed_pair(
    uint32_t raw_bf16x2,
    float w,
    float& acc_x,
    float& acc_y) {
    const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_bf16x2));
    acc_x = fmaf(w, fv.x, acc_x);
    acc_y = fmaf(w, fv.y, acc_y);
}

__device__ __forceinline__ void accumulate_routed_vec8(
    uint4 raw_vec,
    float w,
    float (&acc)[8]) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw_vec);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fv = __bfloat1622float2(pairs[i]);
        acc[2 * i + 0] = fmaf(w, fv.x, acc[2 * i + 0]);
        acc[2 * i + 1] = fmaf(w, fv.y, acc[2 * i + 1]);
    }
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16(const float (&acc)[8]) {
    uint4 out;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        pairs[i] = __floats2bfloat162_rn(acc[2 * i + 0], acc[2 * i + 1]);
    }
    return out;
}

// 4-warp BF16 Tensor-Core fused `moeUnpermute` + `shared_expert_add`:
//
//   out[m, n] = bf16_rn(
//       sum_{r=0..top-1, perm[m, r] >= 0} route_weights[m, r] * products[perm[m, r], n]
//     + sigmoid(router_gate[m]) * ((silu(gate[m]) * up[m]) · weight[n]))
//
// Streams the first weight tile before `griddepcontrol.wait`, then runs the shared-expert
// `cp.async` + `mma.sync` mainloop and stages the scaled MMA tile, `expanded_to_permuted`, and
// `route_weights` into shared memory (reusing the finished `s_a`/`s_b` buffers). Keeping static
// smem <= 14 KiB lets both narrow (`BS=8`) and medium (`BS=16`) tiles co-reside on the same SMs as
// `FC2 s6` (215.7 KiB) under Blackwell SM100's 227 KiB dynamic smem limit.
template <int kBM, int kBN, int kBK>
__device__ __forceinline__ void combine_shared_expert_mma_impl(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* products,
    const int32_t* expanded_to_permuted,
    const float* route_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int32_t top,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    // The weight, a model parameter no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(weight);
    static_assert(kBK == 32 || kBK == 64, "kBK must be 32 or 64");
    constexpr int kSmemStride = kBK + 8;
    constexpr int kOutStride = kBN + 4;
    constexpr int kThreads = 128;
    constexpr int kMaxTop = 16;
    constexpr int kWarpM = kBM / 2;
    constexpr int kWarpN = kBN / 2;
    constexpr int kMmaM = kWarpM / 16;
    constexpr int kMmaN = kWarpN / 8;
    constexpr int kColsU4 = kBK / 8;
    constexpr int kColShift = (kBK == 64) ? 3 : 2;
    constexpr int kVecA = (kBM * kColsU4) / kThreads;
    constexpr int kVecB = (kBN * kColsU4) / kThreads;

    union SharedBuf {
        struct {
            alignas(16) __nv_bfloat16 a[2][kBM][kSmemStride];
            alignas(16) __nv_bfloat16 b[2][kBN][kSmemStride];
        } mma;
        struct {
            alignas(16) float out[kBM][kOutStride];
            alignas(16) int32_t perm[kBM][kMaxTop];
            alignas(16) float rw[kBM][kMaxTop];
        } epilogue;
    };
    __shared__ SharedBuf smem;
    __shared__ float s_sig[kBM];
    auto& s_a = smem.mma.a;
    auto& s_b = smem.mma.b;
    auto& s_out = smem.epilogue.out;
    auto& s_perm = smem.epilogue.perm;
    auto& s_rw = smem.epilogue.rw;

    const int32_t tid = threadIdx.x;
    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;

    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t warp_m = (warp_id >> 1) * kWarpM;
    const int32_t warp_n = (warp_id & 1) * kWarpN;
    const int32_t group_id = lane >> 2;
    const int32_t tid4 = lane & 3;

    float d[kMmaM][kMmaN][4];
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            d[mi][ni][0] = 0.0f;
            d[mi][ni][1] = 0.0f;
            d[mi][ni][2] = 0.0f;
            d[mi][ni][3] = 0.0f;
        }
    }

    const bool aligned_gu =
        ((gate_stride & 7) == 0) && ((up_stride & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(up) & 15) == 0);
    const bool aligned_w =
        ((k & 7) == 0) && ((reinterpret_cast<uintptr_t>(weight) & 15) == 0);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    auto load_weight = [&](int stage, int32_t k0) {
#pragma unroll
        for (int u = 0; u < kVecB; ++u) {
            const int32_t idx = tid + u * kThreads;
            const int32_t row = idx >> kColShift;
            const int32_t col = (idx & (kColsU4 - 1)) << 3;
            const int32_t k_idx = k0 + col;
            const int32_t col_n = n_base + row;
            if (col_n < n && k_idx + 8 <= k) {
                if (aligned_w) {
                    cp_async_cg_16(
                        &s_b[stage][row][col],
                        weight + static_cast<int64_t>(col_n) * k + k_idx);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_b[stage][row][col + j] =
                            weight[static_cast<int64_t>(col_n) * k + k_idx + j];
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_b[stage][row][col]) = zero4;
            }
        }
        if (aligned_w) {
            cp_async_commit();
        }
    };

    auto load_activation = [&](int stage, int32_t k0) {
#pragma unroll
        for (int u = 0; u < kVecA; ++u) {
            const int32_t idx = tid + u * kThreads;
            const int32_t row = idx >> kColShift;
            const int32_t col = (idx & (kColsU4 - 1)) << 3;
            const int32_t k_idx = k0 + col;
            const int32_t m = m_base + row;
            if (m < tokens && k_idx + 8 <= k) {
                if (aligned_gu) {
                    const uint4 gv = *reinterpret_cast<const uint4*>(
                        gate + static_cast<int64_t>(m) * gate_stride + k_idx);
                    const uint4 uv = *reinterpret_cast<const uint4*>(
                        up + static_cast<int64_t>(m) * up_stride + k_idx);
                    *reinterpret_cast<uint4*>(&s_a[stage][row][col]) = silu_mul_u4(gv, uv);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float g = __bfloat162float(
                            gate[static_cast<int64_t>(m) * gate_stride + k_idx + j]);
                        const float upv = __bfloat162float(
                            up[static_cast<int64_t>(m) * up_stride + k_idx + j]);
                        s_a[stage][row][col + j] = __float2bfloat16(silu_f32(g) * upv);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_a[stage][row][col]) = zero4;
            }
        }
    };

    auto load_stage = [&](int stage, int32_t k0) {
        load_weight(stage, k0);
        load_activation(stage, k0);
    };

    int stage = 0;
    load_weight(0, 0);

    // A dependent launch may start while earlier kernels of the step still run; the wait makes all
    // their writes visible. Before it the kernel may read only what no kernel of the step writes,
    // so only the weight tile of stage 0 streams in while the preceding kernel finishes. The gated
    // activations, the router gate, the routing map and weights, and `products` are produced in
    // the step and are read after it.
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (tid < kBM) {
        const int32_t m = m_base + tid;
        s_sig[tid] = (m < tokens)
                         ? sigmoid_f32(__bfloat162float(router_gate[m * router_gate_stride]))
                         : 0.0f;
    }
    load_activation(0, 0);
    if (aligned_w) {
        cp_async_wait_all();
    }
    __syncthreads();

    for (int32_t k0 = 0; k0 < k; k0 += kBK) {
        const int cur = stage;
        const int nxt = stage ^ 1;
        const bool has_next = (k0 + kBK) < k;

        if (has_next) {
            load_stage(nxt, k0 + kBK);
        }

#pragma unroll
        for (int kk = 0; kk < kBK; kk += 16) {
            uint32_t a_frag[kMmaM][4];
#pragma unroll
            for (int mi = 0; mi < kMmaM; ++mi) {
                const int32_t a_row = warp_m + mi * 16 + (lane & 15);
                const int32_t a_col = kk + ((lane >> 4) << 3);
                ldmatrix_x4(
                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    &s_a[cur][a_row][a_col]);
            }

            if constexpr (kMmaN % 2 == 0) {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ni += 2) {
                    const int32_t b_row = warp_n + (ni + (lane >> 4)) * 8 + (lane & 7);
                    const int32_t b_col = kk + (((lane >> 3) & 1) << 3);
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, &s_b[cur][b_row][b_col]);
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]),
                              "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b00), "r"(b01));
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d[mi][ni + 1][0]), "+f"(d[mi][ni + 1][1]),
                              "+f"(d[mi][ni + 1][2]), "+f"(d[mi][ni + 1][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b10), "r"(b11));
                    }
                }
            } else {
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    const int32_t b_row = warp_n + ni * 8 + (lane & 7);
                    const int32_t b_col = kk + (((lane >> 3) & 1) << 3);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &s_b[cur][b_row][b_col]);
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d[mi][ni][0]), "+f"(d[mi][ni][1]),
                              "+f"(d[mi][ni][2]), "+f"(d[mi][ni][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]),
                              "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b0), "r"(b1));
                    }
                }
            }
        }

        if (has_next) {
            if (aligned_w) {
                cp_async_wait_all();
            }
            __syncthreads();
            stage = nxt;
        }
    }

    // Stage the scaled shared-expert MMA tile into shared memory (reusing the finished `smem.mma`
    // buffers) together with each row's `expanded_to_permuted` / `route_weights`.
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int32_t row0 = warp_m + mi * 16 + group_id;
        const int32_t row1 = row0 + 8;
        const float sig0 = s_sig[row0];
        const float sig1 = s_sig[row1];
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int32_t col = warp_n + ni * 8 + tid4 * 2;
            s_out[row0][col + 0] = sig0 * d[mi][ni][0];
            s_out[row0][col + 1] = sig0 * d[mi][ni][1];
            s_out[row1][col + 0] = sig1 * d[mi][ni][2];
            s_out[row1][col + 1] = sig1 * d[mi][ni][3];
        }
    }

    const int32_t total_routes = kBM * top;
    for (int32_t idx = tid; idx < total_routes; idx += kThreads) {
        const int32_t row = idx / top;
        const int32_t r = idx - row * top;
        const int32_t m = m_base + row;
        if (m < tokens) {
            const int64_t off = static_cast<int64_t>(m) * top + r;
            s_perm[row][r] = expanded_to_permuted[off];
            s_rw[row][r] = route_weights[off];
        } else {
            s_perm[row][r] = -1;
            s_rw[row][r] = 0.0f;
        }
    }
    __syncthreads();

    const bool aligned_io =
        ((n & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(products) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    if constexpr (kBM * (kBN / 8) < kThreads) {
        // Narrow tile (`kBM = 32, kBN = 16`, BS=8): use 64-bit `uint2` (4 BF16/thread) so all
        // 128 threads participate simultaneously (`32 * 4 = 128` vectors, 1 vector/thread, full
        // 32-byte coalesced L2 sectors per row) instead of leaving warps 2..3 idle.
        if (aligned_io) {
            constexpr int32_t kVec4Cols = kBN / 4;
            constexpr int32_t kTotalVec4 = kBM * kVec4Cols;
            const int64_t n_u2 = static_cast<int64_t>(n >> 2);
            const uint2* prod_u2 = reinterpret_cast<const uint2*>(products);
            uint2* out_u2 = reinterpret_cast<uint2*>(out);
            const uint2 zero2 = make_uint2(0u, 0u);

            for (int32_t idx = tid; idx < kTotalVec4; idx += kThreads) {
                const int32_t row = idx / kVec4Cols;
                const int32_t vc = idx - row * kVec4Cols;
                const int32_t m = m_base + row;
                const int32_t col_n = n_base + (vc << 2);
                if (m >= tokens || col_n + 4 > n) {
                    continue;
                }
                const int32_t col_u2 = col_n >> 2;
                float a0 = s_out[row][(vc << 2) + 0];
                float a1 = s_out[row][(vc << 2) + 1];
                float a2 = s_out[row][(vc << 2) + 2];
                float a3 = s_out[row][(vc << 2) + 3];

                auto acc4 = [&](const uint2& v, float w) {
                    accumulate_routed_pair(v.x, w, a0, a1);
                    accumulate_routed_pair(v.y, w, a2, a3);
                };
                int32_t r = 0;
                for (; r + 7 < top; r += 8) {
                    const int32_t p0 = s_perm[row][r + 0];
                    const int32_t p1 = s_perm[row][r + 1];
                    const int32_t p2 = s_perm[row][r + 2];
                    const int32_t p3 = s_perm[row][r + 3];
                    const int32_t p4 = s_perm[row][r + 4];
                    const int32_t p5 = s_perm[row][r + 5];
                    const int32_t p6 = s_perm[row][r + 6];
                    const int32_t p7 = s_perm[row][r + 7];
                    const uint2 v0 = (p0 >= 0) ? prod_u2[static_cast<int64_t>(p0) * n_u2 + col_u2] : zero2;
                    const uint2 v1 = (p1 >= 0) ? prod_u2[static_cast<int64_t>(p1) * n_u2 + col_u2] : zero2;
                    const uint2 v2 = (p2 >= 0) ? prod_u2[static_cast<int64_t>(p2) * n_u2 + col_u2] : zero2;
                    const uint2 v3 = (p3 >= 0) ? prod_u2[static_cast<int64_t>(p3) * n_u2 + col_u2] : zero2;
                    const uint2 v4 = (p4 >= 0) ? prod_u2[static_cast<int64_t>(p4) * n_u2 + col_u2] : zero2;
                    const uint2 v5 = (p5 >= 0) ? prod_u2[static_cast<int64_t>(p5) * n_u2 + col_u2] : zero2;
                    const uint2 v6 = (p6 >= 0) ? prod_u2[static_cast<int64_t>(p6) * n_u2 + col_u2] : zero2;
                    const uint2 v7 = (p7 >= 0) ? prod_u2[static_cast<int64_t>(p7) * n_u2 + col_u2] : zero2;
                    if (p0 >= 0) acc4(v0, s_rw[row][r + 0]);
                    if (p1 >= 0) acc4(v1, s_rw[row][r + 1]);
                    if (p2 >= 0) acc4(v2, s_rw[row][r + 2]);
                    if (p3 >= 0) acc4(v3, s_rw[row][r + 3]);
                    if (p4 >= 0) acc4(v4, s_rw[row][r + 4]);
                    if (p5 >= 0) acc4(v5, s_rw[row][r + 5]);
                    if (p6 >= 0) acc4(v6, s_rw[row][r + 6]);
                    if (p7 >= 0) acc4(v7, s_rw[row][r + 7]);
                }
                for (; r + 3 < top; r += 4) {
                    const int32_t p0 = s_perm[row][r + 0];
                    const int32_t p1 = s_perm[row][r + 1];
                    const int32_t p2 = s_perm[row][r + 2];
                    const int32_t p3 = s_perm[row][r + 3];
                    const uint2 v0 = (p0 >= 0) ? prod_u2[static_cast<int64_t>(p0) * n_u2 + col_u2] : zero2;
                    const uint2 v1 = (p1 >= 0) ? prod_u2[static_cast<int64_t>(p1) * n_u2 + col_u2] : zero2;
                    const uint2 v2 = (p2 >= 0) ? prod_u2[static_cast<int64_t>(p2) * n_u2 + col_u2] : zero2;
                    const uint2 v3 = (p3 >= 0) ? prod_u2[static_cast<int64_t>(p3) * n_u2 + col_u2] : zero2;
                    if (p0 >= 0) acc4(v0, s_rw[row][r + 0]);
                    if (p1 >= 0) acc4(v1, s_rw[row][r + 1]);
                    if (p2 >= 0) acc4(v2, s_rw[row][r + 2]);
                    if (p3 >= 0) acc4(v3, s_rw[row][r + 3]);
                }
                for (; r < top; ++r) {
                    const int32_t p = s_perm[row][r];
                    if (p >= 0) {
                        acc4(prod_u2[static_cast<int64_t>(p) * n_u2 + col_u2], s_rw[row][r]);
                    }
                }
                const __nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1);
                const __nv_bfloat162 hi = __floats2bfloat162_rn(a2, a3);
                out_u2[static_cast<int64_t>(m) * n_u2 + col_u2] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi));
            }
            return;
        }
    }

    if (aligned_io) {
        // 128-bit (`uint4`, 8 BF16) coalesced gather from `products` and coalesced store to `out`:
        // consecutive threads span `kBN * 2` contiguous bytes per row (32/64/128 B sectors).
        constexpr int32_t kVecCols = kBN / 8;
        constexpr int32_t kTotalVecs = kBM * kVecCols;
        const int64_t n_u4 = static_cast<int64_t>(n >> 3);
        const uint4* prod_u4 = reinterpret_cast<const uint4*>(products);
        uint4* out_u4 = reinterpret_cast<uint4*>(out);

        for (int32_t idx = tid; idx < kTotalVecs; idx += kThreads) {
            const int32_t row = idx / kVecCols;
            const int32_t vc = idx - row * kVecCols;
            const int32_t m = m_base + row;
            const int32_t col_n = n_base + (vc << 3);
            if (m >= tokens || col_n + 8 > n) {
                continue;
            }
            const int32_t col_u4 = col_n >> 3;
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = s_out[row][(vc << 3) + j];
            }

            int32_t r = 0;
            for (; r + 7 < top; r += 8) {
                const int32_t p0 = s_perm[row][r + 0];
                const int32_t p1 = s_perm[row][r + 1];
                const int32_t p2 = s_perm[row][r + 2];
                const int32_t p3 = s_perm[row][r + 3];
                const int32_t p4 = s_perm[row][r + 4];
                const int32_t p5 = s_perm[row][r + 5];
                const int32_t p6 = s_perm[row][r + 6];
                const int32_t p7 = s_perm[row][r + 7];
                const uint4 v0 = (p0 >= 0) ? prod_u4[static_cast<int64_t>(p0) * n_u4 + col_u4] : zero4;
                const uint4 v1 = (p1 >= 0) ? prod_u4[static_cast<int64_t>(p1) * n_u4 + col_u4] : zero4;
                const uint4 v2 = (p2 >= 0) ? prod_u4[static_cast<int64_t>(p2) * n_u4 + col_u4] : zero4;
                const uint4 v3 = (p3 >= 0) ? prod_u4[static_cast<int64_t>(p3) * n_u4 + col_u4] : zero4;
                const uint4 v4 = (p4 >= 0) ? prod_u4[static_cast<int64_t>(p4) * n_u4 + col_u4] : zero4;
                const uint4 v5 = (p5 >= 0) ? prod_u4[static_cast<int64_t>(p5) * n_u4 + col_u4] : zero4;
                const uint4 v6 = (p6 >= 0) ? prod_u4[static_cast<int64_t>(p6) * n_u4 + col_u4] : zero4;
                const uint4 v7 = (p7 >= 0) ? prod_u4[static_cast<int64_t>(p7) * n_u4 + col_u4] : zero4;
                if (p0 >= 0) accumulate_routed_vec8(v0, s_rw[row][r + 0], acc);
                if (p1 >= 0) accumulate_routed_vec8(v1, s_rw[row][r + 1], acc);
                if (p2 >= 0) accumulate_routed_vec8(v2, s_rw[row][r + 2], acc);
                if (p3 >= 0) accumulate_routed_vec8(v3, s_rw[row][r + 3], acc);
                if (p4 >= 0) accumulate_routed_vec8(v4, s_rw[row][r + 4], acc);
                if (p5 >= 0) accumulate_routed_vec8(v5, s_rw[row][r + 5], acc);
                if (p6 >= 0) accumulate_routed_vec8(v6, s_rw[row][r + 6], acc);
                if (p7 >= 0) accumulate_routed_vec8(v7, s_rw[row][r + 7], acc);
            }
            for (; r + 3 < top; r += 4) {
                const int32_t p0 = s_perm[row][r + 0];
                const int32_t p1 = s_perm[row][r + 1];
                const int32_t p2 = s_perm[row][r + 2];
                const int32_t p3 = s_perm[row][r + 3];
                const uint4 v0 = (p0 >= 0) ? prod_u4[static_cast<int64_t>(p0) * n_u4 + col_u4] : zero4;
                const uint4 v1 = (p1 >= 0) ? prod_u4[static_cast<int64_t>(p1) * n_u4 + col_u4] : zero4;
                const uint4 v2 = (p2 >= 0) ? prod_u4[static_cast<int64_t>(p2) * n_u4 + col_u4] : zero4;
                const uint4 v3 = (p3 >= 0) ? prod_u4[static_cast<int64_t>(p3) * n_u4 + col_u4] : zero4;
                if (p0 >= 0) accumulate_routed_vec8(v0, s_rw[row][r + 0], acc);
                if (p1 >= 0) accumulate_routed_vec8(v1, s_rw[row][r + 1], acc);
                if (p2 >= 0) accumulate_routed_vec8(v2, s_rw[row][r + 2], acc);
                if (p3 >= 0) accumulate_routed_vec8(v3, s_rw[row][r + 3], acc);
            }
            for (; r < top; ++r) {
                const int32_t p = s_perm[row][r];
                if (p >= 0) {
                    const uint4 v = prod_u4[static_cast<int64_t>(p) * n_u4 + col_u4];
                    accumulate_routed_vec8(v, s_rw[row][r], acc);
                }
            }

            out_u4[static_cast<int64_t>(m) * n_u4 + col_u4] = pack_f32x8_to_bf16(acc);
        }
    } else {
        const int64_t n_u32 = static_cast<int64_t>(n >> 1);
        const uint32_t* prod2 = reinterpret_cast<const uint32_t*>(products);
        uint32_t* out2 = reinterpret_cast<uint32_t*>(out);
        constexpr int32_t kPairCols = kBN / 2;
        constexpr int32_t kTotalPairs = kBM * kPairCols;

        for (int32_t idx = tid; idx < kTotalPairs; idx += kThreads) {
            const int32_t row = idx / kPairCols;
            const int32_t pc = idx - row * kPairCols;
            const int32_t m = m_base + row;
            const int32_t col_n = n_base + (pc << 1);
            if (m >= tokens || col_n + 1 >= n) {
                continue;
            }
            const int32_t col_u32 = col_n >> 1;
            float rx = s_out[row][(pc << 1) + 0];
            float ry = s_out[row][(pc << 1) + 1];
            for (int32_t r = 0; r < top; ++r) {
                const int32_t p = s_perm[row][r];
                if (p >= 0) {
                    const uint32_t v = prod2[static_cast<int64_t>(p) * n_u32 + col_u32];
                    accumulate_routed_pair(v, s_rw[row][r], rx, ry);
                }
            }
            const __nv_bfloat162 packed = __floats2bfloat162_rn(rx, ry);
            out2[static_cast<int64_t>(m) * n_u32 + col_u32] = *reinterpret_cast<const uint32_t*>(&packed);
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128) hlse_combine_shared_expert_narrow_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* products,
    const int32_t* expanded_to_permuted,
    const float* route_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int32_t top,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    combine_shared_expert_mma_impl<32, 16, 64>(
        gate, up, router_gate, weight, products, expanded_to_permuted, route_weights, out,
        tokens, k, n, top, gate_stride, up_stride, router_gate_stride);
}

extern "C" __global__ void __launch_bounds__(128) hlse_combine_shared_expert_med_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* products,
    const int32_t* expanded_to_permuted,
    const float* route_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int32_t top,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    combine_shared_expert_mma_impl<32, 32, 64>(
        gate, up, router_gate, weight, products, expanded_to_permuted, route_weights, out,
        tokens, k, n, top, gate_stride, up_stride, router_gate_stride);
}

extern "C" __global__ void __launch_bounds__(128) hlse_combine_shared_expert_large_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    const __nv_bfloat16* router_gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* products,
    const int32_t* expanded_to_permuted,
    const float* route_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t k,
    int32_t n,
    int32_t top,
    int64_t gate_stride,
    int64_t up_stride,
    int64_t router_gate_stride) {
    combine_shared_expert_mma_impl<64, 64, 64>(
        gate, up, router_gate, weight, products, expanded_to_permuted, route_weights, out,
        tokens, k, n, top, gate_stride, up_stride, router_gate_stride);
}
