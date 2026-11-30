// SPDX-License-Identifier: Apache-2.0
//
// Blackwell PDL-enabled small-M BF16 GEMV / Tensor-Core GEMM (`small_bf16.cu`):
//
//   out[m, n] = bf16_rn(alpha * sum_{k=0..K-1} float(input[m, k]) * float(weight[n, k]))
//
// Designed for decode / speculative-verification small-batch linear projections where cuBLASLt
// pays full CUDA grid barriers (no Blackwell Programmatic Dependent Launch) and tile overhead
// above the weight HBM floor:
//
// 1. `m <= 8` (`gemv_bf16_impl<kM, kRowsPerCta>`): zero-smem-weight, L1-cached-input, 128-bit
//    (`uint4`) warp-cooperative BF16 GEMV with FP32 accumulation (`fmaf`) and 2-deep register
//    weight prefetching. Preloads the first two `uint4` weight tiles before `griddepcontrol.wait`
//    (weights are the only operand no kernel of the step writes), avoids MMA zero-row waste and
//    smem staging, and uses zero `__syncthreads()` when `kRowsPerCta == 4` (1 warp/row).
// 2. `5 <= m <= 16` (`gemm_small_bf16_impl<16, 8|16>`): 4-warp (`128`-thread) intra-CTA split-K
//    3-stage `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` BF16 Tensor-Core GEMM with PDL and
//    zero mainloop barriers.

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
    static_assert(kBM == 16, "kBM must be 16");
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

    // `weight` is loaded with the model, so its stage-0 tile streams in while the preceding kernel
    // finishes.
    if (n_iters > 0) {
        load_w(0, k_start);
        cp_async_commit();
    }

    // A dependent launch may start while earlier kernels of the step still run; the wait makes all
    // their writes visible. Before it the kernel may read only what no kernel of the step writes:
    // `input` is produced in the step and `out` may still be read by an earlier kernel, so both
    // are accessed after it.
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) bf16x16_raw {
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint64_t d;
};

// Sixteen BF16 weights through a streaming 256-bit load (`L1::no_allocate.L2::256B`): weights are
// model parameters no kernel of the step writes and are streamed once per projection, so bypassing
// L1 keeps the shared activation rows resident in L1 across all CTAs on the SM.
__device__ __forceinline__ bf16x16_raw load_weight_bf16x16(const __nv_bfloat16* ptr) {
    bf16x16_raw v;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
                 : "l"(ptr));
    return v;
}

// Sixteen BF16 activations with an ordinary coherent 256-bit load, strictly after
// `griddepcontrol.wait` so predecessor writes in the step are visible.
__device__ __forceinline__ bf16x16_raw load_input_bf16x16(const __nv_bfloat16* ptr) {
    bf16x16_raw v;
    asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];"
                 : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void dot_bf16x4_packed_dual(
    uint64_t x64, uint64_t w64, float& acc0, float& acc1) {
    const uint32_t x_lo = static_cast<uint32_t>(x64);
    const uint32_t x_hi = static_cast<uint32_t>(x64 >> 32);
    const uint32_t w_lo = static_cast<uint32_t>(w64);
    const uint32_t w_hi = static_cast<uint32_t>(w64 >> 32);
    const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_lo));
    const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_lo));
    acc0 = fmaf(fx0.x, fw0.x, acc0);
    acc1 = fmaf(fx0.y, fw0.y, acc1);
    const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_hi));
    const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_hi));
    acc0 = fmaf(fx1.x, fw1.x, acc0);
    acc1 = fmaf(fx1.y, fw1.y, acc1);
}

__device__ __forceinline__ float dot_bf16x16_packed(
    bf16x16_raw x_packed, bf16x16_raw w_packed, float acc) {
    float a0 = acc;
    float a1 = 0.0f;
    dot_bf16x4_packed_dual(x_packed.a, w_packed.a, a0, a1);
    dot_bf16x4_packed_dual(x_packed.b, w_packed.b, a0, a1);
    dot_bf16x4_packed_dual(x_packed.c, w_packed.c, a0, a1);
    dot_bf16x4_packed_dual(x_packed.d, w_packed.d, a0, a1);
    return a0 + a1;
}
#endif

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
//   - `1`: 4 warps/row (2048 BF16/iter on sm_100+ 256-bit path, 1024 on 128-bit), maximizes SM
//     occupancy on narrow `n <= 1024, k >= 1024`.
//   - `2`: 2 warps/row (1024 BF16/iter on sm_100+, 512 on 128-bit), balanced split-K on
//     `n <= 1024, 512 <= k < 1024`.
//   - `4`: 1 warp/row (512 BF16/iter on sm_100+, 256 on 128-bit), zero `__syncthreads()` and
//     zero shared memory.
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

    const __nv_bfloat16* w_row = weight + static_cast<int64_t>(n_row) * w_stride;
    const bool row_valid = n_row < n;

    float acc[kAccSize];
#pragma unroll
    for (int mi = 0; mi < kAccSize; ++mi) {
        acc[mi] = 0.0f;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    // On Blackwell (`sm_100a+`), 32-byte aligned operands with `k`, `in_stride`, and `w_stride`
    // multiples of 16 BF16 elements use 256-bit streaming weight loads (`L1::no_allocate.L2::256B`)
    // software-pipelined 2 tiles ahead, keeping weights packed in 8 registers so all `m <= 4`
    // shapes stay within 64 registers (`8` CTAs/SM) without spilling.
    const bool use_256 =
        ((reinterpret_cast<uintptr_t>(weight) & 31u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(input) & 31u) == 0u) &&
        ((k & 15) == 0) &&
        ((in_stride & 15) == 0) &&
        ((w_stride & 15) == 0);
    if (use_256) {
        constexpr int kStepK16 = kWarpsPerRow * 32 * 16;
        const int32_t col0 = (sub_warp * 32 + lane) * 16;
        const int32_t col1 = col0 + kStepK16;

        bf16x16_raw w_cur = {0ULL, 0ULL, 0ULL, 0ULL};
        bf16x16_raw w_nxt = {0ULL, 0ULL, 0ULL, 0ULL};
        if (row_valid && col0 < k) {
            w_cur = load_weight_bf16x16(w_row + col0);
        }
        if (row_valid && col1 < k) {
            w_nxt = load_weight_bf16x16(w_row + col1);
        }

        // A dependent launch may start while earlier kernels of the step still run; the wait makes
        // all their writes visible. Before it the kernel reads only `weight` (immutable).
        asm volatile("griddepcontrol.wait;" ::: "memory");

        auto accum_tile16 = [&](int32_t col, const bf16x16_raw& w_packed) {
            if constexpr (kM == 1) {
                const bf16x16_raw x0 = load_input_bf16x16(input + col);
                acc[0] = dot_bf16x16_packed(x0, w_packed, acc[0]);
            } else if constexpr (kM == 4) {
                // Software-pipeline 256-bit activation loads 1 row ahead so L1 latency overlaps
                // the previous row's FP32 FMAs instead of stalling serially on `asm volatile`.
                const bf16x16_raw x0 = load_input_bf16x16(input + col);
                const bf16x16_raw x1 = load_input_bf16x16(input + in_stride + col);
                acc[0] = dot_bf16x16_packed(x0, w_packed, acc[0]);
                const bf16x16_raw x2 = load_input_bf16x16(input + 2 * in_stride + col);
                acc[1] = dot_bf16x16_packed(x1, w_packed, acc[1]);
                const bf16x16_raw x3 = load_input_bf16x16(input + 3 * in_stride + col);
                acc[2] = dot_bf16x16_packed(x2, w_packed, acc[2]);
                acc[3] = dot_bf16x16_packed(x3, w_packed, acc[3]);
            } else {
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const bf16x16_raw x_packed =
                            load_input_bf16x16(input + static_cast<int64_t>(mi) * in_stride + col);
                        acc[mi] = dot_bf16x16_packed(x_packed, w_packed, acc[mi]);
                    }
                }
            }
        };

        if (row_valid) {
            for (int32_t col = col0; col < k; col += kStepK16) {
                bf16x16_raw w_pref = {0ULL, 0ULL, 0ULL, 0ULL};
                const int32_t col_pref = col + 2 * kStepK16;
                if (col_pref < k) {
                    w_pref = load_weight_bf16x16(w_row + col_pref);
                }
                accum_tile16(col, w_cur);
                w_cur = w_nxt;
                w_nxt = w_pref;
            }
        }
    } else
#endif
    {
        const bool aligned_w = ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);
        const bool aligned_x = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0u);
        const int32_t col0 = (sub_warp * 32 + lane) * 8;
        const int32_t col1 = col0 + kStepK;

        // `weight` is loaded with the model, so the first two weight tiles load into registers
        // while the preceding kernel finishes.
        uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (row_valid && col0 < k) {
            w_cur = load_weight_bf16x8(w_row + col0, aligned_w);
        }
        if (row_valid && col1 < k) {
            w_nxt = load_weight_bf16x8(w_row + col1, aligned_w);
        }

        // A dependent launch may start while earlier kernels of the step still run; the wait makes
        // all their writes visible. Before it the kernel may read only what no kernel of the step
        // writes: `input` is produced in the step and `out` may still be read by an earlier
        // kernel, so both are accessed after it.
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

        auto accum_tile = [&](int32_t col, uint4 w_packed) {
            float wf[8];
            decode_bf16x8(w_packed, wf);
            if constexpr (kM > 0) {
#pragma unroll
                for (int mi = 0; mi < kM; ++mi) {
                    const uint4 x_packed = load_input_bf16x8(
                        input + static_cast<int64_t>(mi) * in_stride + col, aligned_x);
                    acc[mi] = dot_bf16x8_f32(x_packed, wf, acc[mi]);
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi < m) {
                        const uint4 x_packed = load_input_bf16x8(
                            input + static_cast<int64_t>(mi) * in_stride + col, aligned_x);
                        acc[mi] = dot_bf16x8_f32(x_packed, wf, acc[mi]);
                    }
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
