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
#include "hlse_pdl.h"

namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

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

                if (top == 8) {
                    const int32_t p0 = s_perm[row][0];
                    const int32_t p1 = s_perm[row][1];
                    const int32_t p2 = s_perm[row][2];
                    const int32_t p3 = s_perm[row][3];
                    const int32_t p4 = s_perm[row][4];
                    const int32_t p5 = s_perm[row][5];
                    const int32_t p6 = s_perm[row][6];
                    const int32_t p7 = s_perm[row][7];
                    const uint2 v0 = (p0 >= 0) ? prod_u2[static_cast<int64_t>(p0) * n_u2 + col_u2] : zero2;
                    const uint2 v1 = (p1 >= 0) ? prod_u2[static_cast<int64_t>(p1) * n_u2 + col_u2] : zero2;
                    const uint2 v2 = (p2 >= 0) ? prod_u2[static_cast<int64_t>(p2) * n_u2 + col_u2] : zero2;
                    const uint2 v3 = (p3 >= 0) ? prod_u2[static_cast<int64_t>(p3) * n_u2 + col_u2] : zero2;
                    const uint2 v4 = (p4 >= 0) ? prod_u2[static_cast<int64_t>(p4) * n_u2 + col_u2] : zero2;
                    const uint2 v5 = (p5 >= 0) ? prod_u2[static_cast<int64_t>(p5) * n_u2 + col_u2] : zero2;
                    const uint2 v6 = (p6 >= 0) ? prod_u2[static_cast<int64_t>(p6) * n_u2 + col_u2] : zero2;
                    const uint2 v7 = (p7 >= 0) ? prod_u2[static_cast<int64_t>(p7) * n_u2 + col_u2] : zero2;
                    auto acc4 = [&](const uint2& v, float w) {
                        accumulate_routed_pair(v.x, w, a0, a1);
                        accumulate_routed_pair(v.y, w, a2, a3);
                    };
                    if (p0 >= 0) acc4(v0, s_rw[row][0]);
                    if (p1 >= 0) acc4(v1, s_rw[row][1]);
                    if (p2 >= 0) acc4(v2, s_rw[row][2]);
                    if (p3 >= 0) acc4(v3, s_rw[row][3]);
                    if (p4 >= 0) acc4(v4, s_rw[row][4]);
                    if (p5 >= 0) acc4(v5, s_rw[row][5]);
                    if (p6 >= 0) acc4(v6, s_rw[row][6]);
                    if (p7 >= 0) acc4(v7, s_rw[row][7]);
                } else {
                    for (int32_t r = 0; r < top; ++r) {
                        const int32_t p = s_perm[row][r];
                        if (p >= 0) {
                            const uint2 v = prod_u2[static_cast<int64_t>(p) * n_u2 + col_u2];
                            const float w = s_rw[row][r];
                            accumulate_routed_pair(v.x, w, a0, a1);
                            accumulate_routed_pair(v.y, w, a2, a3);
                        }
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

            if (top == 8) {
                const int32_t p0 = s_perm[row][0];
                const int32_t p1 = s_perm[row][1];
                const int32_t p2 = s_perm[row][2];
                const int32_t p3 = s_perm[row][3];
                const int32_t p4 = s_perm[row][4];
                const int32_t p5 = s_perm[row][5];
                const int32_t p6 = s_perm[row][6];
                const int32_t p7 = s_perm[row][7];
                const uint4 v0 = (p0 >= 0) ? prod_u4[static_cast<int64_t>(p0) * n_u4 + col_u4] : zero4;
                const uint4 v1 = (p1 >= 0) ? prod_u4[static_cast<int64_t>(p1) * n_u4 + col_u4] : zero4;
                const uint4 v2 = (p2 >= 0) ? prod_u4[static_cast<int64_t>(p2) * n_u4 + col_u4] : zero4;
                const uint4 v3 = (p3 >= 0) ? prod_u4[static_cast<int64_t>(p3) * n_u4 + col_u4] : zero4;
                const uint4 v4 = (p4 >= 0) ? prod_u4[static_cast<int64_t>(p4) * n_u4 + col_u4] : zero4;
                const uint4 v5 = (p5 >= 0) ? prod_u4[static_cast<int64_t>(p5) * n_u4 + col_u4] : zero4;
                const uint4 v6 = (p6 >= 0) ? prod_u4[static_cast<int64_t>(p6) * n_u4 + col_u4] : zero4;
                const uint4 v7 = (p7 >= 0) ? prod_u4[static_cast<int64_t>(p7) * n_u4 + col_u4] : zero4;
                if (p0 >= 0) accumulate_routed_vec8(v0, s_rw[row][0], acc);
                if (p1 >= 0) accumulate_routed_vec8(v1, s_rw[row][1], acc);
                if (p2 >= 0) accumulate_routed_vec8(v2, s_rw[row][2], acc);
                if (p3 >= 0) accumulate_routed_vec8(v3, s_rw[row][3], acc);
                if (p4 >= 0) accumulate_routed_vec8(v4, s_rw[row][4], acc);
                if (p5 >= 0) accumulate_routed_vec8(v5, s_rw[row][5], acc);
                if (p6 >= 0) accumulate_routed_vec8(v6, s_rw[row][6], acc);
                if (p7 >= 0) accumulate_routed_vec8(v7, s_rw[row][7], acc);
            } else {
                for (int32_t r = 0; r < top; ++r) {
                    const int32_t p = s_perm[row][r];
                    if (p >= 0) {
                        const uint4 v = prod_u4[static_cast<int64_t>(p) * n_u4 + col_u4];
                        accumulate_routed_vec8(v, s_rw[row][r], acc);
                    }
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

namespace {

// Encodes 8 BF16 elements (one 4-lane quarter of a 32-element MX block) to E4M3 codes and
// returns the block's UE8M0 biased exponent. Every lane of a warp must call this function
// uniformly so `__shfl_xor_sync` stays convergent when `columns` is not a multiple of 256.
__device__ __forceinline__ void mxfp8_encode_vec8_bf16(
    const __nv_bfloat16* x,
    uint8_t* codes,
    uint8_t* scales,
    int32_t row,
    int32_t col,
    int32_t columns,
    int64_t x_stride,
    bool active) {
    float xf[8];
    float local_max = 0.0f;
    if (active) {
        const uint4 xv = *reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(row) * x_stride + col);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 pair = __bfloat1622float2(x2[i]);
            xf[2 * i + 0] = pair.x;
            xf[2 * i + 1] = pair.y;
            local_max = fmaxf(local_max, fabsf(pair.x));
            local_max = fmaxf(local_max, fabsf(pair.y));
        }
    }

    float blk_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    blk_max = fmaxf(blk_max, __shfl_xor_sync(0xffffffffu, blk_max, 2));

    if (!active) {
        return;
    }

    const float s = blk_max * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(s);
    uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    exponent = (exponent > 0u) ? (exponent + (mantissa != 0u ? 1u : 0u))
                               : (mantissa > 0x400000u ? 1u : 0u);
    if (exponent > 254u) {
        exponent = 254u;
    }
    const float inv =
        (exponent > 0u) ? __uint_as_float((254u - exponent) << 23) : 0.0f;

    uint16_t fp8_pairs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 scaled = make_float2(xf[2 * i + 0] * inv, xf[2 * i + 1] * inv);
        fp8_pairs[i] = static_cast<uint16_t>(
            __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3));
    }
    uint2 out_u2;
    out_u2.x = static_cast<uint32_t>(fp8_pairs[0]) |
               (static_cast<uint32_t>(fp8_pairs[1]) << 16);
    out_u2.y = static_cast<uint32_t>(fp8_pairs[2]) |
               (static_cast<uint32_t>(fp8_pairs[3]) << 16);
    *reinterpret_cast<uint2*>(codes + static_cast<int64_t>(row) * columns + col) = out_u2;

    if ((static_cast<int32_t>(threadIdx.x) & 3) == 0) {
        scales[static_cast<int64_t>(row) * (columns >> 5) + (col >> 5)] =
            static_cast<uint8_t>(exponent);
    }
}

__device__ __forceinline__ int32_t sort_tiles_of(int32_t count, int32_t tile_tokens) {
    return (count + tile_tokens - 1) / tile_tokens;
}

}  // namespace

// Vectorized zero-barrier Blackwell PDL MXFP8 row encoder (4 lanes per 32-element MX block,
// 256 threads = 2048 BF16 elements per CTA).
extern "C" __global__ void __launch_bounds__(256) hlse_mxfp8_rows_bf16(
    const __nv_bfloat16* x,
    uint8_t* codes,
    uint8_t* scales,
    int32_t rows,
    int32_t columns,
    int32_t x_stride) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t col = static_cast<int32_t>(blockIdx.y) * 2048 +
                        static_cast<int32_t>(threadIdx.x) * 8;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    mxfp8_encode_vec8_bf16(
        x, codes, scales, row, col, columns, static_cast<int64_t>(x_stride),
        row < rows && col < columns);
}

// Fused 1-launch Blackwell PDL routing sort + BF16 -> MXFP8 row encoder (`grid = 1 + tokens`,
// `block = 1024`).
//
// - `blockIdx.x == 0`: runs the single-block routing sort (`tokens * top <= 8192`,
//   `local_experts <= 256`), caching each thread's `<= 8` local expert ids in registers across
//   the count and place passes, using odd-padded `warp_counts` rows (zero bank conflicts), a
//   single-warp tile scan when `local_experts <= 32`, and 16-byte `int4` padding stores.
// - `blockIdx.x = 1..tokens`: encodes live BF16 activation row `blockIdx.x - 1` into MXFP8
//   (`x_codes`, `x_scales`) in parallel on the SMs the single-block sort otherwise leaves idle.
extern "C" __global__ void __launch_bounds__(1024) hlse_sort_mxfp8_bf16(
    const int32_t* ids,
    const int32_t* live_tokens,
    const __nv_bfloat16* hidden,
    int32_t* tile_to_expert,
    int32_t* tile_to_limit,
    int32_t* expanded_to_permuted,
    int32_t* permuted_to_expanded,
    int32_t* permuted_to_token,
    int32_t* total_padded_tokens,
    int32_t* num_non_exiting_tiles,
    uint8_t* x_codes,
    uint8_t* x_scales,
    int32_t tokens,
    int32_t top,
    int32_t local_experts,
    int32_t local_offset,
    int32_t tile_tokens,
    int32_t columns,
    int64_t x_stride) {
    constexpr int kThreads = 1024;
    constexpr int kWarps = 32;
    constexpr int kCachedMax = 8;
    constexpr unsigned kAll = 0xffffffffu;

    extern __shared__ uint16_t shared_u16[];
    const int stride = ((local_experts & 1) == 0) ? (local_experts + 1) : local_experts;
    const int wc_elems = ((kWarps * stride) + 1) & ~1;
    uint16_t* warp_counts = shared_u16;
    int32_t* totals = reinterpret_cast<int32_t*>(warp_counts + wc_elems);
    int32_t* starts = totals + local_experts;
    const int32_t past = tokens * top;
    // Small-batch bitmap fast path: fits strictly inside `shared_u16` (`>= 72 * local_experts` B)
    // with zero extra dynamic SMEM:
    // - `past <= 256` (`local_experts <= 256`): 4 x u64/expert (`32 * E` B) + `starts`/`totals`
    // - `past <= 576` (`local_experts <= 32`, e.g. Ergo BS=1 `T=9` and BS=8 `T=72`): 9 x u64/expert
    //   (`72 * E` B) using static `bm_small` for `starts`/`totals`.
    const bool use_bm4 = (past <= 256) && (local_experts <= 256);
    const bool use_bm9 = !use_bm4 && (past <= 576) && (local_experts <= 32);
    const bool use_bitmap = use_bm4 || use_bm9;
    const int bm_words = use_bm4 ? 4 : 9;

    // Zero block 0's shared state while the preceding kernel finishes, before `wait`.
    if (blockIdx.x == 0) {
        if (use_bitmap) {
            uint64_t* route_mask = reinterpret_cast<uint64_t*>(shared_u16);
            const int total_u64 = local_experts * bm_words;
            for (int idx = static_cast<int>(threadIdx.x); idx < total_u64; idx += kThreads) {
                route_mask[idx] = 0ULL;
            }
        } else {
            const int total_u32 = wc_elems >> 1;
            uint32_t* wc_u32 = reinterpret_cast<uint32_t*>(warp_counts);
            for (int index = static_cast<int>(threadIdx.x); index < total_u32; index += kThreads) {
                wc_u32[index] = 0u;
            }
        }
        __syncthreads();
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    if (blockIdx.x == 0) {
        const int32_t live = (live_tokens == nullptr) ? past : (live_tokens[0] * top);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;

        if (use_bitmap) {
            __shared__ int32_t bm_small_totals[32];
            __shared__ int32_t bm_small_starts[32];
            __shared__ int32_t bm_warp_sums[8];
            uint64_t* route_mask = reinterpret_cast<uint64_t*>(shared_u16);
            int32_t* bm_totals = use_bm9
                                     ? bm_small_totals
                                     : reinterpret_cast<int32_t*>(route_mask + local_experts * 4);
            int32_t* bm_starts = use_bm9 ? bm_small_starts : (bm_totals + local_experts);

            int32_t my_local = -1;
            if (tid < past && tid < live) {
                const int32_t cand = ids[tid] - local_offset;
                if (cand >= 0 && cand < local_experts) {
                    my_local = cand;
                    atomicOr(reinterpret_cast<unsigned long long*>(
                                 &route_mask[my_local * bm_words + (tid >> 6)]),
                             1ULL << static_cast<uint32_t>(tid & 63));
                }
            }
            __syncthreads();

            if (local_experts <= 32) {
                if (warp == 0) {
                    int32_t my_count = 0;
                    if (lane < local_experts) {
                        const uint64_t* rm = route_mask + lane * bm_words;
                        for (int w = 0; w < bm_words; ++w) {
                            my_count += __popcll(rm[w]);
                        }
                        bm_totals[lane] = my_count;
                    }
                    const int32_t t =
                        (lane < local_experts) ? sort_tiles_of(my_count, tile_tokens) : 0;
                    int32_t inc = t;
#pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const int32_t below = __shfl_up_sync(kAll, inc, offset);
                        if (lane >= offset) {
                            inc += below;
                        }
                    }
                    if (lane < local_experts) {
                        bm_starts[lane] = inc - t;
                    }
                    if (lane == 31) {
                        total_padded_tokens[0] = inc * tile_tokens;
                        num_non_exiting_tiles[0] = inc;
                    }
                }
                __syncthreads();
            } else {
                int32_t my_in_warp_start = 0;
                if (warp < 8) {
                    int32_t my_count = 0;
                    if (tid < local_experts) {
                        const uint64_t* rm = route_mask + tid * 4;
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            my_count += __popcll(rm[w]);
                        }
                        bm_totals[tid] = my_count;
                    }
                    const int32_t t =
                        (tid < local_experts) ? sort_tiles_of(my_count, tile_tokens) : 0;
                    int32_t inc = t;
#pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const int32_t below = __shfl_up_sync(kAll, inc, offset);
                        if (lane >= offset) {
                            inc += below;
                        }
                    }
                    if (lane == 31) {
                        bm_warp_sums[warp] = inc;
                    }
                    my_in_warp_start = inc - t;
                }
                __syncthreads();

                if (warp < 8) {
                    const int32_t wsum = (lane < 8) ? bm_warp_sums[lane] : 0;
                    int32_t winc = wsum;
#pragma unroll
                    for (int offset = 1; offset < 8; offset <<= 1) {
                        const int32_t below = __shfl_up_sync(kAll, winc, offset);
                        if (lane >= offset) {
                            winc += below;
                        }
                    }
                    const int32_t warp_base = __shfl_sync(kAll, winc - wsum, warp);
                    if (tid == 7) {
                        total_padded_tokens[0] = winc * tile_tokens;
                        num_non_exiting_tiles[0] = winc;
                    }
                    if (tid < local_experts) {
                        bm_starts[tid] = warp_base + my_in_warp_start;
                    }
                }
                __syncthreads();
            }

            // Emit tile metadata + `-1` padding in parallel across warps (disjoint from scatter).
            for (int expert = warp; expert < local_experts; expert += kWarps) {
                const int32_t count = bm_totals[expert];
                if (count == 0) {
                    continue;
                }
                const int32_t first_tile = bm_starts[expert];
                const int32_t tiles = sort_tiles_of(count, tile_tokens);
                const int32_t first_row = first_tile * tile_tokens;
                const int32_t end_of_rows = first_row + count;
                for (int32_t tile = lane; tile < tiles; tile += 32) {
                    const int32_t end_of_tile = (first_tile + tile + 1) * tile_tokens;
                    tile_to_expert[first_tile + tile] = expert;
                    tile_to_limit[first_tile + tile] =
                        (end_of_tile < end_of_rows) ? end_of_tile : end_of_rows;
                }
                const int32_t total_rows = tiles * tile_tokens;
                for (int32_t row = count + lane; row < total_rows; row += 32) {
                    permuted_to_expanded[first_row + row] = -1;
                    permuted_to_token[first_row + row] = -1;
                }
            }

            // Scatter live routes in exact ascending expanded-route order via `__popcll`.
            if (tid < past) {
                if (my_local >= 0) {
                    const uint64_t* rm = route_mask + my_local * bm_words;
                    const int my_word = tid >> 6;
                    const uint64_t below = (1ULL << static_cast<uint32_t>(tid & 63)) - 1ULL;
                    int32_t rank = 0;
                    for (int w = 0; w < my_word; ++w) {
                        rank += __popcll(rm[w]);
                    }
                    rank += __popcll(rm[my_word] & below);
                    const int32_t row = bm_starts[my_local] * tile_tokens + rank;
                    const bool pow2_top = (top & (top - 1)) == 0;
                    const int top_shift = pow2_top ? (__ffs(top) - 1) : 0;
                    expanded_to_permuted[tid] = row;
                    permuted_to_expanded[row] = tid;
                    permuted_to_token[row] =
                        pow2_top ? (tid >> top_shift)
                                 : static_cast<int32_t>(static_cast<uint32_t>(tid) /
                                                        static_cast<uint32_t>(top));
                } else {
                    expanded_to_permuted[tid] = (tid < live) ? -1 : -2;
                }
            }
        } else {
        uint16_t* counts = warp_counts + warp * stride;

        const int32_t groups = (past + 31) >> 5;
        const int32_t own = (groups + kWarps - 1) / kWarps;
        const int32_t start = warp * own * 32;
        const int32_t end_raw = start + own * 32;
        const int32_t end = (end_raw < past) ? end_raw : past;

        int16_t cached_local[kCachedMax];
        int it = 0;
        for (int32_t base = start; base < end; base += 32, ++it) {
            const int32_t route = base + lane;
            int32_t local = -1;
            if (route < end && route < live) {
                const int32_t cand = ids[route] - local_offset;
                if (cand >= 0 && cand < local_experts) {
                    local = cand;
                }
            }
            if (it < kCachedMax) {
                cached_local[it] = static_cast<int16_t>(local);
            }
            const unsigned peers = __match_any_sync(kAll, local);
            if (local >= 0 && lane == __ffs(peers) - 1) {
                counts[local] = static_cast<uint16_t>(counts[local] + __popc(peers));
            }
        }
        __syncthreads();

        if (local_experts <= 32) {
            if (warp == 0) {
                int32_t my_total = 0;
                if (lane < local_experts) {
                    int32_t running = 0;
#pragma unroll
                    for (int one = 0; one < kWarps; ++one) {
                        uint16_t* cell = &warp_counts[one * stride + lane];
                        const int32_t c = static_cast<int32_t>(*cell);
                        *cell = static_cast<uint16_t>(running);
                        running += c;
                    }
                    my_total = running;
                    totals[lane] = running;
                }
                const int32_t t = (lane < local_experts) ? sort_tiles_of(my_total, tile_tokens) : 0;
                int32_t inc = t;
#pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const int32_t below = __shfl_up_sync(kAll, inc, offset);
                    if (lane >= offset) {
                        inc += below;
                    }
                }
                if (lane < local_experts) {
                    starts[lane] = inc - t;
                }
                if (lane == 31) {
                    total_padded_tokens[0] = inc * tile_tokens;
                    num_non_exiting_tiles[0] = inc;
                }
            }
            __syncthreads();
        } else {
            __shared__ int32_t warp_tile_sums[8];
            int32_t my_in_warp_start = 0;
            if (warp < 8) {
                const int expert = static_cast<int>(threadIdx.x);
                int32_t my_total = 0;
                if (expert < local_experts) {
                    int32_t running = 0;
                    for (int one = 0; one < kWarps; ++one) {
                        uint16_t* cell = &warp_counts[one * stride + expert];
                        const int32_t c = static_cast<int32_t>(*cell);
                        *cell = static_cast<uint16_t>(running);
                        running += c;
                    }
                    my_total = running;
                    totals[expert] = running;
                }
                const int32_t t =
                    (expert < local_experts) ? sort_tiles_of(my_total, tile_tokens) : 0;
                int32_t inc = t;
#pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const int32_t below = __shfl_up_sync(kAll, inc, offset);
                    if (lane >= offset) {
                        inc += below;
                    }
                }
                if (lane == 31) {
                    warp_tile_sums[warp] = inc;
                }
                my_in_warp_start = inc - t;
            }
            __syncthreads();

            if (warp < 8) {
                const int32_t wsum = (lane < 8) ? warp_tile_sums[lane] : 0;
                int32_t winc = wsum;
#pragma unroll
                for (int offset = 1; offset < 8; offset <<= 1) {
                    const int32_t below = __shfl_up_sync(kAll, winc, offset);
                    if (lane >= offset) {
                        winc += below;
                    }
                }
                const int32_t warp_base = __shfl_sync(kAll, winc - wsum, warp);
                if (threadIdx.x == 7) {
                    total_padded_tokens[0] = winc * tile_tokens;
                    num_non_exiting_tiles[0] = winc;
                }
                const int expert = static_cast<int>(threadIdx.x);
                if (expert < local_experts) {
                    starts[expert] = warp_base + my_in_warp_start;
                }
            }
            __syncthreads();
        }

        // Emit tile metadata and `-1` padding for each expert's final partial tile.
        for (int expert = warp; expert < local_experts; expert += kWarps) {
            const int32_t count = totals[expert];
            if (count == 0) {
                continue;
            }
            const int32_t first_tile = starts[expert];
            const int32_t tiles = sort_tiles_of(count, tile_tokens);
            const int32_t first_row = first_tile * tile_tokens;
            const int32_t end_of_rows = first_row + count;
            for (int32_t tile = lane; tile < tiles; tile += 32) {
                const int32_t end_of_tile = (first_tile + tile + 1) * tile_tokens;
                tile_to_expert[first_tile + tile] = expert;
                tile_to_limit[first_tile + tile] =
                    (end_of_tile < end_of_rows) ? end_of_tile : end_of_rows;
            }

            const int32_t total_rows = tiles * tile_tokens;
            const int32_t pad_start = (count + 3) & ~3;
            for (int32_t row = count + lane; row < pad_start && row < total_rows; row += 32) {
                permuted_to_expanded[first_row + row] = -1;
                permuted_to_token[first_row + row] = -1;
            }
            const int32_t vec_start = pad_start >> 2;
            const int32_t vec_end = total_rows >> 2;
            if ((((reinterpret_cast<uintptr_t>(permuted_to_expanded + first_row) |
                   reinterpret_cast<uintptr_t>(permuted_to_token + first_row)) &
                  15u) == 0u)) {
                int4* dst_exp = reinterpret_cast<int4*>(permuted_to_expanded + first_row);
                int4* dst_tok = reinterpret_cast<int4*>(permuted_to_token + first_row);
                const int4 neg1 = make_int4(-1, -1, -1, -1);
                for (int32_t v = vec_start + lane; v < vec_end; v += 32) {
                    dst_exp[v] = neg1;
                    dst_tok[v] = neg1;
                }
                for (int32_t row = (vec_end << 2) + lane; row < total_rows; row += 32) {
                    permuted_to_expanded[first_row + row] = -1;
                    permuted_to_token[first_row + row] = -1;
                }
            } else {
                for (int32_t row = pad_start + lane; row < total_rows; row += 32) {
                    permuted_to_expanded[first_row + row] = -1;
                    permuted_to_token[first_row + row] = -1;
                }
            }
        }

        // Place routes into permuted order (disjoint from the `r >= count` padding writes above).
        const unsigned below = (1u << lane) - 1u;
        const bool pow2_top = (top & (top - 1)) == 0;
        const int top_shift = pow2_top ? (__ffs(top) - 1) : 0;
        int pit = 0;
        for (int32_t base = start; base < end; base += 32, ++pit) {
            const int32_t route = base + lane;
            const bool inside = route < end;
            const bool filled = inside && route < live;
            int32_t local = -1;
            if (pit < kCachedMax) {
                local = static_cast<int32_t>(cached_local[pit]);
            } else if (filled) {
                const int32_t cand = ids[route] - local_offset;
                if (cand >= 0 && cand < local_experts) {
                    local = cand;
                }
            }
            const unsigned peers = __match_any_sync(kAll, local);
            if (local >= 0) {
                const int32_t row = starts[local] * tile_tokens +
                                    static_cast<int32_t>(counts[local]) + __popc(peers & below);
                expanded_to_permuted[route] = row;
                permuted_to_expanded[row] = route;
                permuted_to_token[row] =
                    pow2_top ? (route >> top_shift)
                             : static_cast<int32_t>(static_cast<uint32_t>(route) /
                                                    static_cast<uint32_t>(top));
            } else if (inside) {
                expanded_to_permuted[route] = filled ? -1 : -2;
            }
            __syncwarp();
            if (local >= 0 && lane == __ffs(peers) - 1) {
                counts[local] = static_cast<uint16_t>(counts[local] + __popc(peers));
            }
            __syncwarp();
        }
        }
    } else {
        const int32_t row = static_cast<int32_t>(blockIdx.x) - 1;
        const int32_t live_rows = (live_tokens == nullptr) ? tokens : live_tokens[0];
        if (row < live_rows) {
            for (int32_t base = 0; base < columns; base += kThreads * 8) {
                const int32_t col = base + static_cast<int32_t>(threadIdx.x) * 8;
                mxfp8_encode_vec8_bf16(
                    hidden, x_codes, x_scales, row, col, columns, x_stride, col < columns);
            }
        }
    }
}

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
