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
// 1. `m <= 4, n <= 1024` (`gemv_bf16_impl<kM, kRowsPerCta>`): zero-smem-weight, L1-cached-input,
//    256-bit (`v4.u64` on `sm_100a`) / 128-bit (`uint4`) warp-cooperative BF16 GEMV with FP32
//    accumulation (`fmaf`) and 2-deep register weight prefetching.
// 2. `m <= 8` (`gemm_lowm8_bf16_impl<kWarps, kMinBlocks>`): zero-SMEM-mainloop, 2-stage register
//    ping-pong `mma.sync.m16n8k16` BF16 Tensor-Core GEMM with 256-bit streaming weight prefetch
//    pinned above `griddepcontrol.wait` (`pin_before_wait`) and `launder`-guarded activation loads.
//    Every `m` in `1..=8` runs the exact same MMA sequence and warp reduction order so single-token
//    decode (`m = 1`) and speculative verification (`m = 4`) are bit-identical.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "hlse_pdl.h"

namespace {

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

// Keep preloaded immutable weight loads above `griddepcontrol.wait` (`ACQBULK`): without a data
// dependency before the wait, `ptxas` can sink read-only weight loads below `ACQBULK`. `never` is
// a non-null weight base pointer, so the trap predicate is statically unreachable at runtime.
__device__ __forceinline__ void pin_before_wait(uint32_t dep, uint64_t never) {
    asm volatile(
        "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
        "and.pred a, a, b; @a trap; }"
        :: "r"(dep), "l"(never)
        : "memory");
}

template <class T>
__device__ __forceinline__ T* launder_ptr(T* p) {
    asm volatile("" : "+l"(p));
    return p;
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
    // The weight, a model parameter no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(weight);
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
        // Release the dependents as soon as this grid's own wait returns: they become resident and
        // load their weights while it runs; their wait still orders every read of what it writes.
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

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
        // Release the dependents as soon as this grid's own wait returns: they become resident and
        // load their weights while it runs; their wait still orders every read of what it writes.
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
}

// Zero-SMEM-mainloop, 2-stage register ping-pong BF16 warp-MMA GEMM for `1 <= m <= 8`.
//
// Each CTA computes 8 contiguous output columns (`blockIdx.x * 8 + [0..7]`) and splits `K`
// across `kWarps` warps in 64-BF16 (128-byte) chunks. Each lane loads 16 BF16 weights per chunk
// via one 256-bit streaming `L1::no_allocate.L2::256B.v4.u64` load on SM100 (or two 128-bit
// `__ldg` loads when unaligned / pre-SM100). Two chunks per warp are preloaded and pinned above
// `griddepcontrol.wait` (`pin_before_wait`) so `ptxas` never sinks them below `ACQBULK`, and
// `input` is laundered after the wait with ordinary coherent 128-bit loads.
//
// Because every `m` in `1..=8` runs the exact same `mma.sync.m16n8k16` instructions and warp
// reduction order, single-token decode (`m = 1`) and speculative verification (`m = 4`) are
// bit-identical for lossless speculative decoding.
template <int kWarps>
__device__ __forceinline__ void gemm_lowm8_bf16_impl(
    const __nv_bfloat16* input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t m,
    int32_t n,
    int32_t k,
    int64_t in_stride,
    int64_t w_stride,
    int64_t out_stride,
    float alpha) {
    // The weight, a model parameter no kernel of a step writes: read before the wait.
    HLSE_PDL_CONSTANT(weight);
    if (m <= 0 || n <= 0 || k <= 0) {
        return;
    }

    __shared__ float red[kWarps][8][8];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7: row within 8-row tile (output col for B, token row for A)
    const int q = lane & 3;   // 0..3: 16-BF16 (32-byte) slice within 64-BF16 chunk

    const int n0 = static_cast<int>(blockIdx.x) * 8;
    const int row_n = n0 + g;
    const int total_chunks = k >> 6;  // k % 64 == 0
    const bool w_row_valid = row_n < n;

    struct alignas(32) WTile {
        uint64_t a, b, c, d;
    };

    const bool w_aligned32 =
        ((reinterpret_cast<uintptr_t>(weight) & 31u) == 0u) && ((w_stride & 15) == 0);
    const bool w_aligned16 =
        ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) && ((w_stride & 7) == 0);

    auto load_w = [&](int chunk) -> WTile {
        if (chunk >= total_chunks || !w_row_valid) {
            return {0ull, 0ull, 0ull, 0ull};
        }
        const __nv_bfloat16* p =
            weight + static_cast<int64_t>(row_n) * w_stride + ((chunk << 6) + (q << 4));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        if (w_aligned32) {
            bf16x16_raw r = load_weight_bf16x16(p);
            return {r.a, r.b, r.c, r.d};
        }
#endif
        const uint4 lo = load_weight_bf16x8(p, w_aligned16);
        const uint4 hi = load_weight_bf16x8(p + 8, w_aligned16);
        return {
            static_cast<uint64_t>(lo.x) | (static_cast<uint64_t>(lo.y) << 32),
            static_cast<uint64_t>(lo.z) | (static_cast<uint64_t>(lo.w) << 32),
            static_cast<uint64_t>(hi.x) | (static_cast<uint64_t>(hi.y) << 32),
            static_cast<uint64_t>(hi.z) | (static_cast<uint64_t>(hi.w) << 32),
        };
    };

    WTile w0_buf = load_w(warp);
    WTile w1_buf = load_w(warp + kWarps);
    const uint32_t dep = static_cast<uint32_t>(w0_buf.a) ^ static_cast<uint32_t>(w1_buf.a);
    pin_before_wait(dep, reinterpret_cast<uint64_t>(weight));

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // Release the dependents as soon as this grid's own wait returns: they become resident and
    // load their weights while it runs; their wait still orders every read of what it writes.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

    const __nv_bfloat16* x_cur = launder_ptr(input);
    const bool x_aligned16 =
        ((reinterpret_cast<uintptr_t>(x_cur) & 15u) == 0u) && ((in_stride & 7) == 0);
    const int r0_c = (g < m) ? g : (m - 1);
    const __nv_bfloat16* x_row = x_cur + static_cast<int64_t>(r0_c) * in_stride;

    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;

    auto mma_chunk = [&](int chunk, const WTile& wv) {
        const int k_off = (chunk << 6) + (q << 4);
        const uint4 a0 = load_input_bf16x8(x_row + k_off, x_aligned16);
        const uint4 a1 = load_input_bf16x8(x_row + k_off + 8, x_aligned16);
        mma_m16n8k16_bf16(
            d0, d1, d2, d3, a0.x, 0u, a0.y, 0u,
            static_cast<uint32_t>(wv.a), static_cast<uint32_t>(wv.a >> 32));
        mma_m16n8k16_bf16(
            d0, d1, d2, d3, a0.z, 0u, a0.w, 0u,
            static_cast<uint32_t>(wv.b), static_cast<uint32_t>(wv.b >> 32));
        mma_m16n8k16_bf16(
            d0, d1, d2, d3, a1.x, 0u, a1.y, 0u,
            static_cast<uint32_t>(wv.c), static_cast<uint32_t>(wv.c >> 32));
        mma_m16n8k16_bf16(
            d0, d1, d2, d3, a1.z, 0u, a1.w, 0u,
            static_cast<uint32_t>(wv.d), static_cast<uint32_t>(wv.d >> 32));
    };

    int chunk = warp;
    while (chunk < total_chunks) {
        const WTile cur0 = w0_buf;
        if (chunk + 2 * kWarps < total_chunks) {
            w0_buf = load_w(chunk + 2 * kWarps);
        }
        mma_chunk(chunk, cur0);
        chunk += kWarps;
        if (chunk >= total_chunks) {
            break;
        }

        const WTile cur1 = w1_buf;
        if (chunk + 2 * kWarps < total_chunks) {
            w1_buf = load_w(chunk + 2 * kWarps);
        }
        mma_chunk(chunk, cur1);
        chunk += kWarps;
    }

    red[warp][g][2 * q] = d0;
    red[warp][g][2 * q + 1] = d1;
    __syncthreads();

    const int total_out = m * 8;
    for (int i = tid; i < total_out; i += kWarps * 32) {
        const int row = i >> 3;
        const int col = i & 7;
        const int col_g = n0 + col;
        if (col_g < n) {
            float sum = red[0][row][col];
#pragma unroll
            for (int ww = 1; ww < kWarps; ++ww) {
                sum += red[ww][row][col];
            }
            out[static_cast<int64_t>(row) * out_stride + col_g] =
                __float2bfloat16_rn(sum * alpha);
        }
    }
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

DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m1_r1, 1, 1)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m1_r2, 1, 2)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m1_r4, 1, 4)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m4_r1, 4, 1)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m4_r2, 4, 2)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m4_r4, 4, 4)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m8_r1, 0, 1)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m8_r2, 0, 2)
DEFINE_GEMV_KERNEL(hlse_gemv_bf16_m8_r4, 0, 4)

#undef DEFINE_GEMV_KERNEL

extern "C" __global__ void __launch_bounds__(256, 4) hlse_gemm_bf16_m8_kw8(
    const __nv_bfloat16* input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t m,
    int32_t n,
    int32_t k,
    int64_t in_stride,
    int64_t w_stride,
    int64_t out_stride,
    float alpha) {
    gemm_lowm8_bf16_impl<8>(input, weight, out, m, n, k, in_stride, w_stride, out_stride, alpha);
}

extern "C" __global__ void __launch_bounds__(512, 2) hlse_gemm_bf16_m8_kw16(
    const __nv_bfloat16* input,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int32_t m,
    int32_t n,
    int32_t k,
    int64_t in_stride,
    int64_t w_stride,
    int64_t out_stride,
    float alpha) {
    gemm_lowm8_bf16_impl<16>(input, weight, out, m, n, k, in_stride, w_stride, out_stride, alpha);
}
