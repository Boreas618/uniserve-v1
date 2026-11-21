// SPDX-License-Identifier: Apache-2.0
//
// Blackwell PDL-enabled small-M BF16 Tensor-Core GEMM (`small_bf16.cu`):
//
//   out[m, n] = bf16_rn(alpha * sum_{k=0..K-1} float(input[m, k]) * float(weight[n, k]))
//
// Designed for decode / speculative-verification small-batch linear projections where cuBLASLt
// pays full CUDA grid barriers (no Blackwell Programmatic Dependent Launch) and launch/tile
// overhead far above the weight HBM floor:
// - 4-warp (`128`-thread) intra-CTA split-K (`kBK = 32`, `128` K-elements per CTA iteration) with
//   zero `__syncthreads()` in the mainloop (each warp owns an independent 3-stage `cp.async`
//   ring with `kSmemStride = 40` BF16 = bank-conflict-free for both `cp.async` and `ldmatrix`).
// - Preloads stage 0 of `weight` BEFORE `griddepcontrol.wait`, overlapping weight HBM fetches with
//   the preceding kernel's tail (e.g. `gdn_recurrent_norm`'s deferred state writeback or
//   `all_reduce_add_rms_norm`), and emits `griddepcontrol.launch_dependents` immediately after
//   writing `out` so downstream PDL kernels launch without a full grid drain.
// - Reuses each warp's finished shared-memory stage buffer for the single-barrier 4-warp FP32
//   epilogue reduction and writes coalesced `__nv_bfloat162` pairs to `out`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kRemain>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(kRemain) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Zero-mainloop-barrier 4-warp split-K 3-stage `cp.async` + `ldmatrix` + `mma.sync` BF16 GEMM.
// Requires `k % 32 == 0`, `in_stride % 8 == 0`, `w_stride % 8 == 0`, and 16-byte aligned
// `input` and `weight` pointers.
template <int kBM, int kBN>
__device__ __forceinline__ void gemm_small_bf16_impl(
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
    static_assert(kBM == 16 || kBM == 32, "kBM must be 16 or 32");
    static_assert(kBN == 8 || kBN == 16, "kBN must be 8 or 16");
    constexpr int kWarps = 4;
    constexpr int kStages = 3;
    constexpr int kBK = 32;
    // 40 BF16 = 80 B = 20 32-bit words; `(r * 20) % 32` covers all 32 smem banks across 8 rows
    // with zero bank conflicts for both 16-byte `cp.async` writes and `ldmatrix.m8n8` reads.
    constexpr int kSmemStride = 40;
    constexpr int kStepK = kWarps * kBK;  // 128
    constexpr int kMmaM = kBM / 16;
    constexpr int kMmaN = kBN / 8;
    constexpr int kRowsA8 = kBM / 8;
    constexpr int kRowsB8 = kBN / 8;

    union alignas(16) WarpSmem {
        struct {
            __nv_bfloat16 x[kStages][kBM][kSmemStride];
            __nv_bfloat16 w[kStages][kBN][kSmemStride];
        } pipes;
        float red[kBM][kBN];
    };
    static_assert(sizeof(WarpSmem) * kWarps <= 48 * 1024, "static smem must fit in 48 KiB");

    __shared__ WarpSmem smem[kWarps];

    const int32_t tid = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kBM;
    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * kBN;

    const int32_t cp_row = lane >> 2;         // 0..7
    const int32_t cp_col = (lane & 3) << 3;   // 0, 8, 16, 24
    const int32_t a_ld_row = lane & 15;       // 0..15 for ldmatrix.x4
    const int32_t a_ld_col = (lane >> 1) & 8; // 0 or 8
    const int32_t b_ld_row = lane & 7;        // 0..7 for ldmatrix.x2
    const int32_t b_ld_col = lane & 8;        // 0 or 8
    const int32_t group_id = lane >> 2;       // 0..7
    const int32_t tid4 = lane & 3;            // 0..3

    WarpSmem& ws = smem[warp];
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // Zero any out-of-bounds rows in all 3 stages once so the mainloop never writes OOB padding.
#pragma unroll
    for (int rb = 0; rb < kRowsB8; ++rb) {
        const int32_t r = rb * 8 + cp_row;
        if (n_base + r >= n) {
#pragma unroll
            for (int st = 0; st < kStages; ++st) {
                *reinterpret_cast<uint4*>(&ws.pipes.w[st][r][cp_col]) = zero4;
            }
        }
    }
#pragma unroll
    for (int ra = 0; ra < kRowsA8; ++ra) {
        const int32_t r = ra * 8 + cp_row;
        if (m_base + r >= m) {
#pragma unroll
            for (int st = 0; st < kStages; ++st) {
                *reinterpret_cast<uint4*>(&ws.pipes.x[st][r][cp_col]) = zero4;
            }
        }
    }

    const bool aligned_w = ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);
    const bool aligned_x = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);

    auto load_w = [&](int st, int32_t k0) {
#pragma unroll
        for (int rb = 0; rb < kRowsB8; ++rb) {
            const int32_t r = rb * 8 + cp_row;
            const int32_t gn = n_base + r;
            if (gn < n) {
                const __nv_bfloat16* src = weight + static_cast<int64_t>(gn) * w_stride + k0 + cp_col;
                if (aligned_w) {
                    cp_async_cg_16(&ws.pipes.w[st][r][cp_col], src);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ws.pipes.w[st][r][cp_col + j] = src[j];
                    }
                }
            }
        }
    };

    auto load_x = [&](int st, int32_t k0) {
#pragma unroll
        for (int ra = 0; ra < kRowsA8; ++ra) {
            const int32_t r = ra * 8 + cp_row;
            const int32_t gm = m_base + r;
            if (gm < m) {
                const __nv_bfloat16* src = input + static_cast<int64_t>(gm) * in_stride + k0 + cp_col;
                if (aligned_x) {
                    cp_async_cg_16(&ws.pipes.x[st][r][cp_col], src);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        ws.pipes.x[st][r][cp_col + j] = src[j];
                    }
                }
            }
        }
    };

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

    const int32_t k_start = warp * kBK;
    const int32_t n_iters = (k > k_start) ? ((k - k_start + kStepK - 1) / kStepK) : 0;

    // Overlap `weight` stage-0 fetch with the upstream kernel's tail via Blackwell PDL:
    // `weight` is invariant across steps and does not depend on the preceding kernel.
    if (n_iters > 0) {
        load_w(0, k_start);
        cp_async_commit();
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    if (n_iters > 0) {
        load_x(0, k_start);
        cp_async_commit();
        if (n_iters > 1) {
            load_w(1, k_start + kStepK);
            load_x(1, k_start + kStepK);
            cp_async_commit();
        }

        for (int32_t iter = 0; iter < n_iters; ++iter) {
            const int cur = iter % kStages;
            if (iter + 1 < n_iters) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();

            if (iter + 2 < n_iters) {
                const int nxt = (iter + 2) % kStages;
                const int32_t k_nxt = k_start + (iter + 2) * kStepK;
                load_w(nxt, k_nxt);
                load_x(nxt, k_nxt);
                cp_async_commit();
            }

            // Two `m16n8k16` steps across `kBK = 32` (`kk = 0` and `kk = 16`).
#pragma unroll
            for (int kk = 0; kk < kBK; kk += 16) {
                uint32_t a_frag[kMmaM][4];
#pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    ldmatrix_x4(
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        &ws.pipes.x[cur][mi * 16 + a_ld_row][kk + a_ld_col]);
                }
#pragma unroll
                for (int ni = 0; ni < kMmaN; ++ni) {
                    uint32_t b0, b1;
                    ldmatrix_x2(
                        b0, b1,
                        &ws.pipes.w[cur][ni * 8 + b_ld_row][kk + b_ld_col]);
#pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        mma_m16n8k16_bf16(
                            d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                            a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            b0, b1);
                    }
                }
            }
        }
        // Ensure every lane finishes reading `ws.pipes` before overwriting `ws.red`.
        __syncwarp();
    }

    // Write each warp's partial FP32 tile into its own union slot (`ws.red`), then synchronize
    // the 4 warps once for the cooperative epilogue reduction.
#pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        const int32_t row0 = mi * 16 + group_id;
        const int32_t row1 = row0 + 8;
#pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            const int32_t col = ni * 8 + tid4 * 2;
            ws.red[row0][col + 0] = d[mi][ni][0];
            ws.red[row0][col + 1] = d[mi][ni][1];
            ws.red[row1][col + 0] = d[mi][ni][2];
            ws.red[row1][col + 1] = d[mi][ni][3];
        }
    }
    __syncthreads();

    // All 128 threads cooperatively reduce across the 4 K-warps in BF16x2 pairs and write `out`.
    constexpr int kPairs = kBM * (kBN / 2);
    constexpr int kCols2 = kBN / 2;
    for (int32_t idx = tid; idx < kPairs; idx += 128) {
        const int32_t r = idx / kCols2;
        const int32_t c2 = (idx - r * kCols2) << 1;
        const int32_t gm = m_base + r;
        const int32_t gn = n_base + c2;
        if (gm < m && gn < n) {
            const float s0 = (smem[0].red[r][c2 + 0] + smem[1].red[r][c2 + 0] +
                              smem[2].red[r][c2 + 0] + smem[3].red[r][c2 + 0]) *
                             alpha;
            const float s1 = (smem[0].red[r][c2 + 1] + smem[1].red[r][c2 + 1] +
                              smem[2].red[r][c2 + 1] + smem[3].red[r][c2 + 1]) *
                             alpha;
            __nv_bfloat16* dst = out + static_cast<int64_t>(gm) * out_stride + gn;
            if (gn + 1 < n && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
                *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(s0, s1);
            } else {
                dst[0] = __float2bfloat16_rn(s0);
                if (gn + 1 < n) {
                    dst[1] = __float2bfloat16_rn(s1);
                }
            }
        }
    }

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 4) evoserve_gemm_bf16_m16n8(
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
    gemm_small_bf16_impl<16, 8>(input, weight, out, m, n, k, in_stride, w_stride, out_stride, alpha);
}

extern "C" __global__ void __launch_bounds__(128, 4) evoserve_gemm_bf16_m16n16(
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
    gemm_small_bf16_impl<16, 16>(input, weight, out, m, n, k, in_stride, w_stride, out_stride, alpha);
}
