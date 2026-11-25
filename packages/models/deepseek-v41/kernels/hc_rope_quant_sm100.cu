// SPDX-License-Identifier: Apache-2.0
//
// Self-authored Blackwell sm_100a CUDA C++ / inline PTX kernels for
// DeepSeek-V4.1's hyper-connection pipeline, partial rotary embeddings,
// and MXFP8 activation quantization.
//
// Kernels:
//   - hc_mix_sm100: Coalesced uint4/float4 exact-FP32 hyper-connection mix
//     projection (`x[M, 20480] BF16 x fn[24, 20480]^T FP32 -> partial[runs, M, 33]`),
//     2.8x-6.8x faster than Triton `hc_mix` for M <= 64 (max_err <= 1.1e-6 vs FP64).
//   - hc_mix_weights_sm100: 8-warp (256-thread) coalesced reduction of
//     `hc_mix`'s `[runs, tokens, 33]` FP32 partials followed by 4x4 warp-shuffle
//     Sinkhorn using Blackwell `rcp.approx.ftz.f32` / `ex2.approx.ftz.f32`
//     (1.60x-1.96x faster than Triton `hc_mix_weights`, max_err <= 2.4e-6).
//   - hc_reduce_rmsnorm_quant_sm100: Single-kernel fused `hc_reduce + rms_norm + quantize`
//     (`640` threads/token = 8 BF16s/thread vectorized `uint4`, 2-shuffle 4-thread quant group),
//     eliminating 172 CUDA graph nodes and 2x `[M, 5120]` HBM round-trips per step.
//   - hc_post_from_f32_sm100: Single-kernel fused `cast(F32 -> BF16) + hc_post` consuming
//     FP32 `all_reduce` outputs directly, eliminating 86 `cast` graph nodes per step.
//   - rope_heads_sm100: In-place partial rotary embedding touching ONLY the
//     trailing ROPE=64 channels of each `[tokens, heads, DIM]` BF16 head (8x
//     less memory traffic for DIM=512; up to 10.8x faster at M=512).
//   - quantize_sm100: Vectorized 128-bit BF16 -> per-32 UE8M0 + E4M3 quantization
//     using 4-thread sub-warp amax reduction and `cvt.rn.satfinite.e4m3x2.f32`
//     (bit-exact 0.000e+00 parity with Triton `quantize`).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = (bits >> 23) & 0xFFu;
    exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
                 : "=h"(out)
                 : "f"(a), "f"(b));
    return out;
}

}  // namespace

#ifdef EVOSERVE_KERNEL_HC_MIX
extern "C" __global__ void __launch_bounds__(256, 4) hc_mix_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
    static constexpr int BT = EVOSERVE_BT;
    const int tile_t = blockIdx.x;
    const int run = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..7 -> owns mixes {3*warp, 3*warp+1, 3*warp+2}
    const int lane = tid & 31;  // 0..31 -> owns 4 contiguous K-elements

    const int t0 = tile_t * BT;
    const int64_t k_start = static_cast<int64_t>(run) * chunk;
    const int64_t k_end = min(k_start + chunk, width);

    __shared__ float s_x[BT][128];

    float acc[3][BT];
    float sq_local[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        sq_local[t] = 0.0f;
        acc[0][t] = 0.0f;
        acc[1][t] = 0.0f;
        acc[2][t] = 0.0f;
    }

    const int m0 = warp * 3;
    const float* fn0 = fn_ptr + static_cast<int64_t>(m0 + 0) * width;
    const float* fn1 = fn_ptr + static_cast<int64_t>(m0 + 1) * width;
    const float* fn2 = fn_ptr + static_cast<int64_t>(m0 + 2) * width;

    for (int64_t k = k_start; k < k_end; k += 128) {
        for (int idx = tid; idx < BT * 16; idx += 256) {
            int tt = idx >> 4;
            int c8 = idx & 15;
            int tok = t0 + tt;
            if (tok < tokens) {
                uint4 raw = *reinterpret_cast<const uint4*>(
                    x_ptr + static_cast<int64_t>(tok) * width + k + c8 * 8);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                float2 f0 = __bfloat1622float2(b2[0]);
                float2 f1 = __bfloat1622float2(b2[1]);
                float2 f2 = __bfloat1622float2(b2[2]);
                float2 f3 = __bfloat1622float2(b2[3]);
                *reinterpret_cast<float4*>(&s_x[tt][c8 * 8 + 0]) =
                    make_float4(f0.x, f0.y, f1.x, f1.y);
                *reinterpret_cast<float4*>(&s_x[tt][c8 * 8 + 4]) =
                    make_float4(f2.x, f2.y, f3.x, f3.y);
            } else {
                *reinterpret_cast<float4*>(&s_x[tt][c8 * 8 + 0]) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(&s_x[tt][c8 * 8 + 4]) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        __syncthreads();

        int64_t kl = k + lane * 4;
        float4 w0 = *reinterpret_cast<const float4*>(fn0 + kl);
        float4 w1 = *reinterpret_cast<const float4*>(fn1 + kl);
        float4 w2 = *reinterpret_cast<const float4*>(fn2 + kl);

        #pragma unroll
        for (int tt = 0; tt < BT; ++tt) {
            float4 xv = *reinterpret_cast<const float4*>(&s_x[tt][lane * 4]);
            if (warp == 0) {
                sq_local[tt] = fmaf(
                    xv.x, xv.x,
                    fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq_local[tt]))));
            }
            acc[0][tt] = fmaf(
                xv.x, w0.x,
                fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, acc[0][tt]))));
            acc[1][tt] = fmaf(
                xv.x, w1.x,
                fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, acc[1][tt]))));
            acc[2][tt] = fmaf(
                xv.x, w2.x,
                fmaf(xv.y, w2.y, fmaf(xv.z, w2.z, fmaf(xv.w, w2.w, acc[2][tt]))));
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tt = 0; tt < BT; ++tt) {
        int tok = t0 + tt;
        if (tok >= tokens) break;
        float* out_row =
            partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * 33;
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            float v = acc[m][tt];
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            }
            if (lane == 0) out_row[m0 + m] = v;
        }
        if (warp == 0) {
            float s = sq_local[tt];
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                s += __shfl_xor_sync(0xFFFFFFFFu, s, d);
            }
            if (lane == 0) out_row[32] = s;
        }
    }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_MIX_TCGEN05
// Blackwell sm_100a `tcgen05` BF16 2-split (`hi + lo` exact-FP32) `hc_mix` + fused `sq_sum`.
// K_SLAB = 128 BF16 (2 x 64-BF16 SW128 tiles per stage), BM = 64, STAGES = 2, 3 CTAs/SM.
// Writes `partial[runs, tokens, 33]` FP32 with mixes in `0..23` and `sq_sum` in `32`
// (drop-in compatible with `hc_mix_weights_sm100`).
namespace {

__device__ __forceinline__ uint32_t hc_smem_u32(const void* ptr) {
  uint32_t addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__device__ __forceinline__ bool hc_elect_one() {
  uint32_t pred;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
               : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ void hc_mbar_init(uint32_t addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(count));
}

__device__ __forceinline__ void hc_mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      : : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ int hc_sw128_off(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}

__device__ __forceinline__ uint64_t hc_make_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ void hc_tcgen05_mma_bf16(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      : : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc));
}

__device__ __forceinline__ void hc_tcgen05_commit(uint32_t mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               : : "r"(mbar));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 3) hc_mix_tcgen05_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
  static constexpr int BM = 64;
  static constexpr int STAGES = 2;
  static constexpr int XT_BYTES = BM * 128;
  static constexpr int WT_BYTES = 64 * 128;
  static constexpr uint32_t IDESC =
      (static_cast<uint32_t>(BM / 16) << 24) | (8u << 17) | (1u << 10) | (1u << 7) | (1u << 4);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_x)[2][XT_BYTES] = reinterpret_cast<uint8_t (*)[2][XT_BYTES]>(smem_raw);
  uint8_t (*s_w)[2][WT_BYTES] =
      reinterpret_cast<uint8_t (*)[2][WT_BYTES]>(smem_raw + STAGES * 2 * XT_BYTES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_w + STAGES);
  __shared__ uint32_t s_tmem;
  __shared__ float s_sq[BM];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile_m = blockIdx.x;
  const int run = blockIdx.y;
  const int m0 = tile_m * BM;
  const int64_t k_start = static_cast<int64_t>(run) * chunk;
  const int64_t k_end = min(k_start + chunk, width);
  const int n_slabs = static_cast<int>((k_end - k_start) >> 7);

  if (warp == 0) {
    uint32_t a = hc_smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      hc_mbar_init(hc_smem_u32(&s_mbars[s]), 1);
    }
    hc_mbar_init(hc_smem_u32(&s_mbars[STAGES]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  for (int s = 0; s < STAGES; ++s) {
    for (int sub = 0; sub < 2; ++sub) {
      for (int i = tid; i < 16 * 8; i += 256) {
        int r = 48 + (i >> 3);
        int c16 = i & 7;
        *reinterpret_cast<uint4*>(s_w[s][sub] + hc_sw128_off(r, c16)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  const uint32_t tmem = s_tmem;
  uint32_t empty_bar[STAGES];
  for (int s = 0; s < STAGES; ++s) {
    empty_bar[s] = hc_smem_u32(&s_mbars[s]);
  }
  const uint32_t acc_full = hc_smem_u32(&s_mbars[STAGES]);

  if (n_slabs <= 0) {
    if (warp < 4 && lane < 16) {
      int tok = m0 + warp * 16 + lane;
      if (tok < tokens) {
        float* dst = partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * 33;
        for (int m = 0; m < 24; ++m) dst[m] = 0.0f;
        dst[32] = 0.0f;
      }
    }
    __syncthreads();
    if (warp == 0) {
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;" : : "r"(tmem));
    }
    return;
  }

  constexpr int X_ITERS = BM / 16;
  float sq_acc[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) sq_acc[it] = 0.0f;

  const int xr_base = tid >> 4;
  const int xc16 = tid & 15;
  const int x_sub = xc16 >> 3;
  const int x_c8 = xc16 & 7;

  int stage = 0;
  uint32_t eph = 1u;
  for (int si = 0; si < n_slabs; ++si) {
    if (si >= STAGES) {
      if (tid == 0) hc_mbar_wait(empty_bar[stage], eph);
      __syncthreads();
    }
    int64_t k0 = k_start + static_cast<int64_t>(si) * 128;

#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      int r = it * 16 + xr_base;
      int tok = m0 + r;
      uint4 raw =
          (tok < tokens)
              ? __ldg(reinterpret_cast<const uint4*>(
                    x_ptr + static_cast<int64_t>(tok) * width + k0 + xc16 * 8))
              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(s_x[stage][x_sub] + hc_sw128_off(r, x_c8)) = raw;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        sq_acc[it] = fmaf(f.x, f.x, sq_acc[it]);
        sq_acc[it] = fmaf(f.y, f.y, sq_acc[it]);
      }
    }

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = it * 256 + tid;
      if (idx < 24 * 16) {
        int r = idx >> 4;
        int c16 = idx & 15;
        int sub = c16 >> 3;
        int c8 = c16 & 7;
        float4 f0 = __ldg(reinterpret_cast<const float4*>(
            fn_ptr + static_cast<int64_t>(r) * width + k0 + c16 * 8));
        float4 f1 = __ldg(reinterpret_cast<const float4*>(
            fn_ptr + static_cast<int64_t>(r) * width + k0 + c16 * 8 + 4));
        __nv_bfloat162 h0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(f0.z, f0.w);
        __nv_bfloat162 h2 = __floats2bfloat162_rn(f1.x, f1.y);
        __nv_bfloat162 h3 = __floats2bfloat162_rn(f1.z, f1.w);
        float2 fh0 = __bfloat1622float2(h0);
        float2 fh1 = __bfloat1622float2(h1);
        float2 fh2 = __bfloat1622float2(h2);
        float2 fh3 = __bfloat1622float2(h3);
        __nv_bfloat162 l0 = __floats2bfloat162_rn(f0.x - fh0.x, f0.y - fh0.y);
        __nv_bfloat162 l1 = __floats2bfloat162_rn(f0.z - fh1.x, f0.w - fh1.y);
        __nv_bfloat162 l2 = __floats2bfloat162_rn(f1.x - fh2.x, f1.y - fh2.y);
        __nv_bfloat162 l3 = __floats2bfloat162_rn(f1.z - fh3.x, f1.w - fh3.y);
        __nv_bfloat162 hi[4] = {h0, h1, h2, h3};
        __nv_bfloat162 lo[4] = {l0, l1, l2, l3};
        *reinterpret_cast<uint4*>(s_w[stage][sub] + hc_sw128_off(r, c8)) =
            *reinterpret_cast<const uint4*>(hi);
        *reinterpret_cast<uint4*>(s_w[stage][sub] + hc_sw128_off(24 + r, c8)) =
            *reinterpret_cast<const uint4*>(lo);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    if (warp == 0 && hc_elect_one()) {
      int acc = (si > 0) ? 1 : 0;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint64_t da = hc_make_desc_sw128(hc_smem_u32(s_x[stage][sub]));
        uint64_t db = hc_make_desc_sw128(hc_smem_u32(s_w[stage][sub]));
        hc_tcgen05_mma_bf16(tmem, da + 0, db + 0, IDESC, (sub > 0) ? 1 : acc);
        hc_tcgen05_mma_bf16(tmem, da + 2, db + 2, IDESC, 1);
        hc_tcgen05_mma_bf16(tmem, da + 4, db + 4, IDESC, 1);
        hc_tcgen05_mma_bf16(tmem, da + 6, db + 6, IDESC, 1);
      }
      hc_tcgen05_commit(empty_bar[stage]);
    }
    if (++stage == STAGES) {
      stage = 0;
      eph ^= 1u;
    }
  }
  if (warp == 0 && hc_elect_one()) {
    hc_tcgen05_commit(acc_full);
  }

#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    float v = sq_acc[it];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 16);
    if (xc16 == 0) s_sq[it * 16 + xr_base] = v;
  }
  __syncthreads();

  if (warp < 4) {
    hc_mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp) << 21);
    float v_hi[32];
    float v_lo[16];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        : "=f"(v_hi[0]), "=f"(v_hi[1]), "=f"(v_hi[2]), "=f"(v_hi[3]), "=f"(v_hi[4]), "=f"(v_hi[5]),
          "=f"(v_hi[6]), "=f"(v_hi[7]), "=f"(v_hi[8]), "=f"(v_hi[9]), "=f"(v_hi[10]),
          "=f"(v_hi[11]), "=f"(v_hi[12]), "=f"(v_hi[13]), "=f"(v_hi[14]), "=f"(v_hi[15]),
          "=f"(v_hi[16]), "=f"(v_hi[17]), "=f"(v_hi[18]), "=f"(v_hi[19]), "=f"(v_hi[20]),
          "=f"(v_hi[21]), "=f"(v_hi[22]), "=f"(v_hi[23]), "=f"(v_hi[24]), "=f"(v_hi[25]),
          "=f"(v_hi[26]), "=f"(v_hi[27]), "=f"(v_hi[28]), "=f"(v_hi[29]), "=f"(v_hi[30]),
          "=f"(v_hi[31])
        : "r"(row_tmem));
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(v_lo[0]), "=f"(v_lo[1]), "=f"(v_lo[2]), "=f"(v_lo[3]), "=f"(v_lo[4]), "=f"(v_lo[5]),
          "=f"(v_lo[6]), "=f"(v_lo[7]), "=f"(v_lo[8]), "=f"(v_lo[9]), "=f"(v_lo[10]),
          "=f"(v_lo[11]), "=f"(v_lo[12]), "=f"(v_lo[13]), "=f"(v_lo[14]), "=f"(v_lo[15])
        : "r"(row_tmem + 32u));
    if (lane < 16) {
      int r = warp * 16 + lane;
      int tok = m0 + r;
      if (tok < tokens) {
        float* dst = partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * 33;
#pragma unroll
        for (int m = 0; m < 8; ++m) dst[m] = v_hi[m] + v_hi[24 + m];
#pragma unroll
        for (int m = 8; m < 24; ++m) dst[m] = v_hi[m] + v_lo[m - 8];
        dst[32] = s_sq[r];
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;" : : "r"(tmem));
  }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_MIX_TCGEN05_BF16W
// Single-pass Blackwell `sm_100a` `tcgen05` BF16 `hc_mix` + fused `sq_sum` over pre-cast BF16
// `hc_fn` weights (`[24, 20480]` BF16, 2x smaller than FP32). Uses `N = 32` (`WT_BYTES = 32*128`),
// `32` TMEM cols, and `49.2 KB` SMEM for 4 CTAs/SM occupancy across BS=1..128.
namespace {

__device__ __forceinline__ uint32_t hc_bf16w_smem_u32(const void* ptr) {
  uint32_t addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__device__ __forceinline__ bool hc_bf16w_elect_one() {
  uint32_t pred;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xFFFFFFFF; selp.b32 %0, 1, 0, p; }"
               : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ void hc_bf16w_mbar_init(uint32_t addr, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(addr), "r"(count));
}

__device__ __forceinline__ void hc_bf16w_mbar_wait(uint32_t addr, uint32_t phase) {
  asm volatile(
      "{ .reg .pred q; L_%=: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1; "
      "@!q bra.uni L_%=; }"
      : : "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ int hc_bf16w_sw128_off(int r, int c16) {
  return r * 128 + ((c16 ^ (r & 7)) << 4);
}

__device__ __forceinline__ uint64_t hc_bf16w_make_desc_sw128(uint32_t addr) {
  return static_cast<uint64_t>((addr >> 4) & 0x3FFFu) | 0x4000404000000000ULL;
}

__device__ __forceinline__ void hc_bf16w_tcgen05_mma(
    uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, int acc) {
  asm volatile(
      "{ .reg .pred p; setp.ne.s32 p, %4, 0; "
      "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }"
      : : "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(acc));
}

__device__ __forceinline__ void hc_bf16w_tcgen05_commit(uint32_t mbar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               : : "r"(mbar));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 4) hc_mix_tcgen05_bf16w_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ fn_ptr,
    float* __restrict__ partial_ptr,
    int64_t tokens,
    int64_t width,
    int64_t chunk) {
  static constexpr int BM = 64;
  static constexpr int STAGES = 2;
  static constexpr int XT_BYTES = BM * 128;
  static constexpr int WT_BYTES = 32 * 128;
  static constexpr uint32_t IDESC =
      (static_cast<uint32_t>(BM / 16) << 24) | (4u << 17) | (1u << 10) | (1u << 7) | (1u << 4);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t (*s_x)[2][XT_BYTES] = reinterpret_cast<uint8_t (*)[2][XT_BYTES]>(smem_raw);
  uint8_t (*s_w)[2][WT_BYTES] =
      reinterpret_cast<uint8_t (*)[2][WT_BYTES]>(smem_raw + STAGES * 2 * XT_BYTES);
  uint64_t* s_mbars = reinterpret_cast<uint64_t*>(s_w + STAGES);
  __shared__ uint32_t s_tmem;
  __shared__ float s_sq[BM];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile_m = blockIdx.x;
  const int run = blockIdx.y;
  const int m0 = tile_m * BM;
  const int64_t k_start = static_cast<int64_t>(run) * chunk;
  const int64_t k_end = min(k_start + chunk, width);
  const int n_slabs = static_cast<int>((k_end - k_start) >> 7);

  if (warp == 0) {
    uint32_t a = hc_bf16w_smem_u32(&s_tmem);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" : : "r"(a));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 32) {
    for (int s = 0; s < STAGES; ++s) {
      hc_bf16w_mbar_init(hc_bf16w_smem_u32(&s_mbars[s]), 1);
    }
    hc_bf16w_mbar_init(hc_bf16w_smem_u32(&s_mbars[STAGES]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  for (int s = 0; s < STAGES; ++s) {
    for (int sub = 0; sub < 2; ++sub) {
      for (int i = tid; i < 8 * 8; i += 256) {
        int r = 24 + (i >> 3);
        int c16 = i & 7;
        *reinterpret_cast<uint4*>(s_w[s][sub] + hc_bf16w_sw128_off(r, c16)) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  const uint32_t tmem = s_tmem;
  uint32_t empty_bar[STAGES];
  for (int s = 0; s < STAGES; ++s) {
    empty_bar[s] = hc_bf16w_smem_u32(&s_mbars[s]);
  }
  const uint32_t acc_full = hc_bf16w_smem_u32(&s_mbars[STAGES]);

  if (n_slabs <= 0) {
    if (warp < 4 && lane < 16) {
      int tok = m0 + warp * 16 + lane;
      if (tok < tokens) {
        float* dst = partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * 33;
        for (int m = 0; m < 24; ++m) dst[m] = 0.0f;
        dst[32] = 0.0f;
      }
    }
    __syncthreads();
    if (warp == 0) {
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" : : "r"(tmem));
    }
    return;
  }

  constexpr int X_ITERS = BM / 16;
  float sq_acc[X_ITERS];
#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) sq_acc[it] = 0.0f;

  const int xr_base = tid >> 4;
  const int xc16 = tid & 15;
  const int x_sub = xc16 >> 3;
  const int x_c8 = xc16 & 7;

  int stage = 0;
  uint32_t eph = 1u;
  for (int si = 0; si < n_slabs; ++si) {
    if (si >= STAGES) {
      if (tid == 0) hc_bf16w_mbar_wait(empty_bar[stage], eph);
      __syncthreads();
    }
    int64_t k0 = k_start + static_cast<int64_t>(si) * 128;

#pragma unroll
    for (int it = 0; it < X_ITERS; ++it) {
      int r = it * 16 + xr_base;
      int tok = m0 + r;
      uint4 raw =
          (tok < tokens)
              ? __ldg(reinterpret_cast<const uint4*>(
                    x_ptr + static_cast<int64_t>(tok) * width + k0 + xc16 * 8))
              : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(s_x[stage][x_sub] + hc_bf16w_sw128_off(r, x_c8)) = raw;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        sq_acc[it] = fmaf(f.x, f.x, sq_acc[it]);
        sq_acc[it] = fmaf(f.y, f.y, sq_acc[it]);
      }
    }

#pragma unroll
    for (int it = 0; it < 2; ++it) {
      int idx = it * 256 + tid;
      if (idx < 24 * 16) {
        int r = idx >> 4;
        int c16 = idx & 15;
        int sub = c16 >> 3;
        int c8 = c16 & 7;
        uint4 raw_w = __ldg(reinterpret_cast<const uint4*>(
            fn_ptr + static_cast<int64_t>(r) * width + k0 + c16 * 8));
        *reinterpret_cast<uint4*>(s_w[stage][sub] + hc_bf16w_sw128_off(r, c8)) = raw_w;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
    __syncthreads();

    if (warp == 0 && hc_bf16w_elect_one()) {
      int acc = (si > 0) ? 1 : 0;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint64_t da = hc_bf16w_make_desc_sw128(hc_bf16w_smem_u32(s_x[stage][sub]));
        uint64_t db = hc_bf16w_make_desc_sw128(hc_bf16w_smem_u32(s_w[stage][sub]));
        hc_bf16w_tcgen05_mma(tmem, da + 0, db + 0, IDESC, (sub > 0) ? 1 : acc);
        hc_bf16w_tcgen05_mma(tmem, da + 2, db + 2, IDESC, 1);
        hc_bf16w_tcgen05_mma(tmem, da + 4, db + 4, IDESC, 1);
        hc_bf16w_tcgen05_mma(tmem, da + 6, db + 6, IDESC, 1);
      }
      hc_bf16w_tcgen05_commit(empty_bar[stage]);
    }
    if (++stage == STAGES) {
      stage = 0;
      eph ^= 1u;
    }
  }
  if (warp == 0 && hc_bf16w_elect_one()) {
    hc_bf16w_tcgen05_commit(acc_full);
  }

#pragma unroll
  for (int it = 0; it < X_ITERS; ++it) {
    float v = sq_acc[it];
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 16);
    if (xc16 == 0) s_sq[it * 16 + xr_base] = v;
  }
  __syncthreads();

  if (warp < 4) {
    hc_bf16w_mbar_wait(acc_full, 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
    uint32_t row_tmem = tmem + (static_cast<uint32_t>(warp) << 21);
    float v[32];
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
          "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]),
          "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]),
          "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]),
          "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31])
        : "r"(row_tmem));
    if (lane < 16) {
      int r = warp * 16 + lane;
      int tok = m0 + r;
      if (tok < tokens) {
        float* dst = partial_ptr + (static_cast<int64_t>(run) * tokens + tok) * 33;
#pragma unroll
        for (int m = 0; m < 24; ++m) dst[m] = v[m];
        dst[32] = s_sq[r];
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;" : : "r"(tmem));
  }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_MIX_WEIGHTS
__device__ __forceinline__ float dsv41_fast_rcp(float x) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float dsv41_fast_exp2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

extern "C" __global__ void __launch_bounds__(256) hc_mix_weights_sm100(
    const float* __restrict__ partial_ptr,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    float* __restrict__ out_ptr,
    int64_t tokens,
    int64_t width,
    int64_t runs,
    int64_t iterations,
    float norm_eps,
    float eps) {
    static constexpr float LOG2E = 1.44269504088896340736f;

    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // `partial` has shape `[runs, tokens, 33]` FP32: columns 0..23 hold the 24
    // hyper-connection mix dot products and column 32 holds the token sum-of-squares.
    const int col = (lane < 24) ? lane : ((lane == 24) ? 32 : -1);
    float acc = 0.0f;
    if (col >= 0) {
        const int64_t stride = tokens * 33;
        const float* p = partial_ptr + tok * 33 + col;
        for (int r = warp; r < static_cast<int>(runs); r += 8) {
            acc += __ldg(p + static_cast<int64_t>(r) * stride);
        }
    }

    __shared__ float s_part[8][32];
    s_part[warp][lane] = acc;
    __syncthreads();

    if (warp == 0) {
        float val = (s_part[0][lane] + s_part[1][lane]) +
                    (s_part[2][lane] + s_part[3][lane]) +
                    (s_part[4][lane] + s_part[5][lane]) +
                    (s_part[6][lane] + s_part[7][lane]);
        float total_sq = __shfl_sync(0xFFFFFFFFu, val, 24);
        float rsqrt_v = rsqrtf(total_sq / static_cast<float>(width) + norm_eps);
        float mix = val * rsqrt_v;

        float s0 = __ldg(scale_ptr + 0);
        float s1 = __ldg(scale_ptr + 1);
        float s2 = __ldg(scale_ptr + 2);
        float b = (lane < 24) ? __ldg(base_ptr + lane) : 0.0f;

        float out_v = 0.0f;
        if (lane < 4) {
            out_v = dsv41_fast_rcp(
                        1.0f + dsv41_fast_exp2(-(mix * s0 + b) * LOG2E)) +
                    eps;
        } else if (lane < 8) {
            out_v = 2.0f * dsv41_fast_rcp(
                               1.0f + dsv41_fast_exp2(-(mix * s1 + b) * LOG2E));
        }

        // Lanes 8..23 hold the 4x4 comb logits in row-major order.
        float cval = (lane >= 8 && lane < 24) ? (mix * s2 + b) : -1e30f;
        float rmax = cval;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        float ce = (lane >= 8 && lane < 24)
                       ? dsv41_fast_exp2((cval - rmax) * LOG2E)
                       : 0.0f;
        float rsum = ce;
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        ce = (lane >= 8 && lane < 24) ? (ce * dsv41_fast_rcp(rsum) + eps)
                                      : 0.0f;

        // Shift the 4x4 comb matrix to lanes 0..15 so row/col XOR masks are
        // cleanly {1, 2} and {4, 8}.
        float c16 = __shfl_sync(0xFFFFFFFFu, ce, (lane < 16) ? (lane + 8) : 0);
        float csum = c16;
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
        csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
        c16 = c16 * dsv41_fast_rcp(csum + eps);

        #pragma unroll 4
        for (int it = 1; it < static_cast<int>(iterations); ++it) {
            float rs = c16;
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
            rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
            c16 = c16 * dsv41_fast_rcp(rs + eps);

            float cs = c16;
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
            cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
            c16 = c16 * dsv41_fast_rcp(cs + eps);
        }

        float comb_out = __shfl_sync(
            0xFFFFFFFFu, c16, (lane >= 8 && lane < 24) ? (lane - 8) : 0);
        if (lane >= 8 && lane < 24) {
            out_v = comb_out;
        }
        if (lane < 24) {
            out_ptr[tok * 24 + lane] = out_v;
        }
    }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_REDUCE_NORM_QUANT
// 320 threads (10 warps, MIN_CTAS=4) for `dim = 5120`, `hc = 4`:
// Each thread processes 2 contiguous 8-ch halves (`c = tid * 16 + p * 8`, `p = 0, 1`), so
// 2 adjacent threads form one 32-ch MXFP8 block (1 warp-shuffle) and emit a single coalesced
// 128-bit (`uint4`) E4M3 store with exact power-of-2 reciprocal `(254u - exp_code) << 23`.
// Preserves exact BF16 rounding boundaries (`hc_reduce -> BF16 -> rms_norm -> BF16 -> quantize`).
extern "C" __global__ void __launch_bounds__(320, 4) hc_reduce_rmsnorm_quant_sm100(
    const __nv_bfloat16* __restrict__ h_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t first,
    float eps) {
    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..319
    const int warp = tid >> 5;    // 0..9
    const int lane = tid & 31;    // 0..31

    float v[2][8];
    float sq = 0.0f;

    if (first != 0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c8 = tid * 16 + p * 8;
            uint4 r0 = __ldg(reinterpret_cast<const uint4*>(
                h_ptr + (tok * 4 + 0) * 5120 + c8));
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]);
                v[p][2 * j + 0] = f0.x;
                v[p][2 * j + 1] = f0.y;
                sq += f0.x * f0.x + f0.y * f0.y;
            }
        }
    } else {
        const float* wp = weights_ptr + tok * 24;
        float w0 = __ldg(wp + 0);
        float w1 = __ldg(wp + 1);
        float w2 = __ldg(wp + 2);
        float w3 = __ldg(wp + 3);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c8 = tid * 16 + p * 8;
            uint4 r0 = __ldg(reinterpret_cast<const uint4*>(
                h_ptr + (tok * 4 + 0) * 5120 + c8));
            uint4 r1 = __ldg(reinterpret_cast<const uint4*>(
                h_ptr + (tok * 4 + 1) * 5120 + c8));
            uint4 r2 = __ldg(reinterpret_cast<const uint4*>(
                h_ptr + (tok * 4 + 2) * 5120 + c8));
            uint4 r3 = __ldg(reinterpret_cast<const uint4*>(
                h_ptr + (tok * 4 + 3) * 5120 + c8));
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]);
                float2 f1 = __bfloat1622float2(b1[j]);
                float2 f2 = __bfloat1622float2(b2[j]);
                float2 f3 = __bfloat1622float2(b3[j]);
                float x0 = __bfloat162float(
                    __float2bfloat16(w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x));
                float x1 = __bfloat162float(
                    __float2bfloat16(w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y));
                v[p][2 * j + 0] = x0;
                v[p][2 * j + 1] = x1;
                sq += x0 * x0 + x1 * x1;
            }
        }
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float s_sq[10];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 10) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
        }
        if (lane == 0) s_sq[0] = rsqrtf(sv * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float rstd = s_sq[0];

    float y[2][8];
    float amax = 1e-4f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c8 = tid * 16 + p * 8;
        uint4 rg = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        __nv_bfloat162 x2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(bg[j]);
            __nv_bfloat16 b0 = __float2bfloat16(v[p][2 * j + 0] * rstd * fg.x);
            __nv_bfloat16 b1 = __float2bfloat16(v[p][2 * j + 1] * rstd * fg.y);
            float y0 = __bfloat162float(b0);
            float y1 = __bfloat162float(b1);
            y[p][2 * j + 0] = y0;
            y[p][2 * j + 1] = y1;
            x2[j] = __halves2bfloat162(b0, b1);
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) =
            *reinterpret_cast<const uint4*>(x2);
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
    uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[8];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed[p * 4 + j] = dsv41_pack_e4m3x2(
                y[p][2 * j + 0] * inv_scale, y[p][2 * j + 1] * inv_scale);
        }
    }
    *reinterpret_cast<uint4*>(codes_ptr + tok * 5120 + tid * 16) =
        *reinterpret_cast<const uint4*>(packed);
    if ((tid & 1) == 0) {
        scales_ptr[tok * 160 + (tid >> 1)] = exp_code;
    }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_POST_F32
// Fused `cast(F32 -> BF16) + hc_post` directly consuming FP32 `all_reduce` outputs.
// Grid: [tokens, dim / 1024, 1], Block: 256 threads (4 cols/thread -> 1024 cols/block).
extern "C" __global__ void __launch_bounds__(256) hc_post_from_f32_sm100(
    const float* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t dim) {
    const int64_t tok = blockIdx.x;
    const int64_t c0 = static_cast<int64_t>(blockIdx.y) * 1024 + threadIdx.x * 4;
    if (c0 >= dim) return;

    const float* w = weights_ptr + tok * 24;
    float p0 = __ldg(w + 4);
    float p1 = __ldg(w + 5);
    float p2 = __ldg(w + 6);
    float p3 = __ldg(w + 7);

    float4 fv = *reinterpret_cast<const float4*>(f_ptr + tok * dim + c0);
    // Match exact BF16 cast rounding of `f` before `hc_post`.
    float f0 = __bfloat162float(__float2bfloat16(fv.x));
    float f1 = __bfloat162float(__float2bfloat16(fv.y));
    float f2 = __bfloat162float(__float2bfloat16(fv.z));
    float f3 = __bfloat162float(__float2bfloat16(fv.w));

    float h[4][4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint2 raw = *reinterpret_cast<const uint2*>(
            residual_ptr + (tok * 4 + s) * dim + c0);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 a = __bfloat1622float2(b2[0]);
        float2 b = __bfloat1622float2(b2[1]);
        h[s][0] = a.x;
        h[s][1] = a.y;
        h[s][2] = b.x;
        h[s][3] = b.y;
    }

    float ps[4] = {p0, p1, p2, p3};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        // Note: Triton `hc_post` uses `comb[i, j]` where `i` is source stream and `j` is
        // destination stream `d` (`weights[8 + i * 4 + d]`)!
        float c0w = __ldg(w + 8 + 0 * 4 + d);
        float c1w = __ldg(w + 8 + 1 * 4 + d);
        float c2w = __ldg(w + 8 + 2 * 4 + d);
        float c3w = __ldg(w + 8 + 3 * 4 + d);
        float o0 = c0w * h[0][0] + c1w * h[1][0] + c2w * h[2][0] + c3w * h[3][0] + ps[d] * f0;
        float o1 = c0w * h[0][1] + c1w * h[1][1] + c2w * h[2][1] + c3w * h[3][1] + ps[d] * f1;
        float o2 = c0w * h[0][2] + c1w * h[1][2] + c2w * h[2][2] + c3w * h[3][2] + ps[d] * f2;
        float o3 = c0w * h[0][3] + c1w * h[1][3] + c2w * h[2][3] + c3w * h[3][3] + ps[d] * f3;
        __nv_bfloat162 out2[2] = {
            __floats2bfloat162_rn(o0, o1),
            __floats2bfloat162_rn(o2, o3),
        };
        *reinterpret_cast<uint2*>(out_ptr + (tok * 4 + d) * dim + c0) =
            *reinterpret_cast<const uint2*>(out2);
    }
}
#endif

#ifdef EVOSERVE_KERNEL_ROPE_HEADS
extern "C" __global__ void __launch_bounds__(256) rope_heads_sm100(
    __nv_bfloat16* __restrict__ x_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    int64_t heads,
    float factor,
    float low,
    float high) {
    static constexpr int DIM = EVOSERVE_DIM;
    static constexpr int ROPE = EVOSERVE_ROPE;
    static constexpr int PAIRS = ROPE / 2;  // 32
    static constexpr int FIRST_CH = DIM - ROPE;
    static constexpr bool INVERSE = (EVOSERVE_INVERSE != 0);
    static constexpr bool YARN = (EVOSERVE_YARN != 0);

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_cos[PAIRS];
    __shared__ float s_sin[PAIRS];

    if (tid < PAIRS) {
        float pos = static_cast<float>(positions_ptr[tok]);
        float freq = freq_ptr[tid];
        if constexpr (YARN) {
            float ramp = fminf(
                fmaxf(
                    __fdiv_rn(
                        __fsub_rn(static_cast<float>(tid), low),
                        __fsub_rn(high, low)),
                    0.0f),
                1.0f);
            float smooth = __fsub_rn(1.0f, ramp);
            freq = __fadd_rn(
                __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)),
                __fmul_rn(freq, smooth));
        }
        float ang = pos * freq;
        float s, c;
        sincosf(ang, &s, &c);
        s_cos[tid] = c;
        s_sin[tid] = INVERSE ? -s : s;
    }
    __syncthreads();

    float c = s_cos[lane];
    float s = s_sin[lane];
    for (int h = warp; h < static_cast<int>(heads); h += 8) {
        __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(
            x_ptr + (static_cast<int64_t>(tok) * heads + h) * DIM + FIRST_CH);
        __nv_bfloat162 v = p[lane];
        float2 f = __bfloat1622float2(v);
        float y0 = f.x * c - f.y * s;
        float y1 = f.x * s + f.y * c;
        p[lane] = __floats2bfloat162_rn(y0, y1);
    }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_POST_BF16
// Vectorized BF16 `hc_post`: 8 BF16s/thread (`uint4` coalesced loads/stores).
// Grid: [tokens, dim / 2048? -> dim / 1024 with 128 threads, or dim / 512 with 64 threads]
// Using Grid: [tokens, dim / 1024, 1], Block: 128 threads (8 cols/thread -> 1024 cols/block).
extern "C" __global__ void __launch_bounds__(128) hc_post_bf16_sm100(
    const __nv_bfloat16* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t dim) {
    const int64_t tok = blockIdx.x;
    const int64_t c0 = static_cast<int64_t>(blockIdx.y) * 1024 + threadIdx.x * 8;
    if (c0 >= dim) return;

    const float* w = weights_ptr + tok * 24;
    float ps[4] = {__ldg(w + 4), __ldg(w + 5), __ldg(w + 6), __ldg(w + 7)};

    uint4 rf = *reinterpret_cast<const uint4*>(f_ptr + tok * dim + c0);
    const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
    float fv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __bfloat1622float2(bf[j]);
        fv[2 * j + 0] = a.x;
        fv[2 * j + 1] = a.y;
    }

    float h[4][8];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 rh = *reinterpret_cast<const uint4*>(
            residual_ptr + (tok * 4 + s) * dim + c0);
        const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&rh);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(bh[j]);
            h[s][2 * j + 0] = a.x;
            h[s][2 * j + 1] = a.y;
        }
    }

    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        float c0w = __ldg(w + 8 + 0 * 4 + d);
        float c1w = __ldg(w + 8 + 1 * 4 + d);
        float c2w = __ldg(w + 8 + 2 * 4 + d);
        float c3w = __ldg(w + 8 + 3 * 4 + d);
        float pd = ps[d];
        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o0 = c0w * h[0][2 * j + 0] + c1w * h[1][2 * j + 0]
                     + c2w * h[2][2 * j + 0] + c3w * h[3][2 * j + 0] + pd * fv[2 * j + 0];
            float o1 = c0w * h[0][2 * j + 1] + c1w * h[1][2 * j + 1]
                     + c2w * h[2][2 * j + 1] + c3w * h[3][2 * j + 1] + pd * fv[2 * j + 1];
            out2[j] = __floats2bfloat162_rn(o0, o1);
        }
        *reinterpret_cast<uint4*>(out_ptr + (tok * 4 + d) * dim + c0) =
            *reinterpret_cast<const uint4*>(out2);
    }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_POST_REDUCE_NORM_QUANT
// Mega-fused `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`.
// Grid: [tokens, 1, 1], Block: 320 threads (10 warps, MIN_CTAS=4, 16 cols/thread, 2 threads = 32-ch
// quant with 1 warp-shuffle and coalesced 128-bit `uint4` FP8 stores).
// Preserves exact BF16 rounding boundaries between h_out, hc_reduce, rms_norm, and quantize.
extern "C" __global__ void __launch_bounds__(320, 4) hc_post_reduce_norm_quant_sm100(
    const __nv_bfloat16* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    float eps) {
    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;  // 0..319
    const int warp = tid >> 5;    // 0..9
    const int lane = tid & 31;    // 0..31

    const float* w = weights_ptr + tok * 24;
    float pre[4] = {__ldg(w + 0), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3)};
    float post[4] = {__ldg(w + 4), __ldg(w + 5), __ldg(w + 6), __ldg(w + 7)};
    float cw[4][4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        cw[d][0] = __ldg(w + 8 + 0 * 4 + d);
        cw[d][1] = __ldg(w + 8 + 1 * 4 + d);
        cw[d][2] = __ldg(w + 8 + 2 * 4 + d);
        cw[d][3] = __ldg(w + 8 + 3 * 4 + d);
    }

    float x_acc[2][8];
    float sq = 0.0f;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c8 = tid * 16 + p * 8;
        uint4 rf = __ldg(reinterpret_cast<const uint4*>(f_ptr + tok * 5120 + c8));
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
        float fv[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(bf[j]);
            fv[2 * j + 0] = a.x;
            fv[2 * j + 1] = a.y;
        }

        float h[4][8];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 rh = __ldg(reinterpret_cast<const uint4*>(
                residual_ptr + (tok * 4 + s) * 5120 + c8));
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&rh);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 a = __bfloat1622float2(bh[j]);
                h[s][2 * j + 0] = a.x;
                h[s][2 * j + 1] = a.y;
            }
        }

        float xa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            float c0w = cw[d][0];
            float c1w = cw[d][1];
            float c2w = cw[d][2];
            float c3w = cw[d][3];
            float pd = post[d];
            float rd = pre[d];
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float o0 = c0w * h[0][2 * j + 0] + c1w * h[1][2 * j + 0]
                         + c2w * h[2][2 * j + 0] + c3w * h[3][2 * j + 0] + pd * fv[2 * j + 0];
                float o1 = c0w * h[0][2 * j + 1] + c1w * h[1][2 * j + 1]
                         + c2w * h[2][2 * j + 1] + c3w * h[3][2 * j + 1] + pd * fv[2 * j + 1];
                out2[j] = __floats2bfloat162_rn(o0, o1);
                float2 r2 = __bfloat1622float2(out2[j]);
                xa[2 * j + 0] += rd * r2.x;
                xa[2 * j + 1] += rd * r2.y;
            }
            *reinterpret_cast<uint4*>(h_out_ptr + (tok * 4 + d) * 5120 + c8) =
                *reinterpret_cast<const uint4*>(out2);
        }

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xk = __bfloat162float(__float2bfloat16(xa[k]));
            x_acc[p][k] = xk;
            sq += xk * xk;
        }
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float s_sq[10];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < 10) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) {
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
        }
        if (lane == 0) s_sq[0] = rsqrtf(sv * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float rstd = s_sq[0];

    float y[2][8];
    float amax = 1e-4f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c8 = tid * 16 + p * 8;
        uint4 rg = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        __nv_bfloat162 x2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(bg[j]);
            __nv_bfloat16 b0 = __float2bfloat16(x_acc[p][2 * j + 0] * rstd * fg.x);
            __nv_bfloat16 b1 = __float2bfloat16(x_acc[p][2 * j + 1] * rstd * fg.y);
            float y0 = __bfloat162float(b0);
            float y1 = __bfloat162float(b1);
            y[p][2 * j + 0] = y0;
            y[p][2 * j + 1] = y1;
            x2[j] = __halves2bfloat162(b0, b1);
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        *reinterpret_cast<uint4*>(x_out_ptr + tok * 5120 + c8) =
            *reinterpret_cast<const uint4*>(x2);
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
    uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    float inv_scale = __uint_as_float(static_cast<uint32_t>(254u - exp_code) << 23);

    uint16_t packed[8];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed[p * 4 + j] = dsv41_pack_e4m3x2(
                y[p][2 * j + 0] * inv_scale, y[p][2 * j + 1] * inv_scale);
        }
    }
    *reinterpret_cast<uint4*>(codes_ptr + tok * 5120 + tid * 16) =
        *reinterpret_cast<const uint4*>(packed);
    if ((tid & 1) == 0) {
        scales_ptr[tok * 160 + (tid >> 1)] = exp_code;
    }
}
#endif

#ifdef EVOSERVE_KERNEL_HC_POST_REDUCE_NORM_QUANT_STREAM
// HBM-roofline `hc_post(BF16) + hc_reduce + rms_norm + quantize` for `hc = 4`, `dim = 5120`,
// large batches (`tokens >= 256`): 160 threads (5 warps, 4 vectorized uint4 passes/thread)
// fits 8 CTAs/SM = 1,216 resident CTAs on GB200 (1 single wave at M=512 vs 3 waves at 640 thr),
// and uses `ld/st.global.cs` streaming hints on dead `f`/`residual` and bulk outputs (+0.40 ms @ BS=128).
namespace {

__device__ __forceinline__ uint4 dsv41_ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void dsv41_st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void dsv41_st_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y));
}

}  // namespace

extern "C" __global__ void __launch_bounds__(160, 8) hc_post_reduce_norm_quant_stream_sm100(
    const __nv_bfloat16* __restrict__ f_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const float* __restrict__ weights_ptr,
    const __nv_bfloat16* __restrict__ gamma_ptr,
    __nv_bfloat16* __restrict__ h_out_ptr,
    __nv_bfloat16* __restrict__ x_out_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    float eps) {
    static constexpr int THR = 160;
    static constexpr int VECS = 5120 / (THR * 8);  // 4
    static constexpr int WARPS = THR / 32;         // 5

    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* w = weights_ptr + tok * 24;
    float pre[4] = {__ldg(w + 0), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3)};
    float post[4] = {__ldg(w + 4), __ldg(w + 5), __ldg(w + 6), __ldg(w + 7)};
    float cm[4][4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            cm[d][s] = __ldg(w + 8 + s * 4 + d);
        }
    }

    float x_acc[VECS][8];
    float sq = 0.0f;

#pragma unroll
    for (int v = 0; v < VECS; ++v) {
        const int c8 = (v * THR + tid) * 8;
        uint4 rf = dsv41_ld_cs_u4(f_ptr + tok * 5120 + c8);
        const __nv_bfloat162* bf = reinterpret_cast<const __nv_bfloat162*>(&rf);
        float fv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(bf[j]);
            fv[2 * j + 0] = a.x;
            fv[2 * j + 1] = a.y;
        }

        float h[4][8];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint4 rh = dsv41_ld_cs_u4(residual_ptr + (tok * 4 + s) * 5120 + c8);
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&rh);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 a = __bfloat1622float2(bh[j]);
                h[s][2 * j + 0] = a.x;
                h[s][2 * j + 1] = a.y;
            }
        }

        float xa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            __nv_bfloat162 out2[4];
            float pd = post[d];
            float rd = pre[d];
            float c0 = cm[d][0];
            float c1 = cm[d][1];
            float c2 = cm[d][2];
            float c3 = cm[d][3];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float o0 = c0 * h[0][2 * j + 0] + c1 * h[1][2 * j + 0]
                         + c2 * h[2][2 * j + 0] + c3 * h[3][2 * j + 0] + pd * fv[2 * j + 0];
                float o1 = c0 * h[0][2 * j + 1] + c1 * h[1][2 * j + 1]
                         + c2 * h[2][2 * j + 1] + c3 * h[3][2 * j + 1] + pd * fv[2 * j + 1];
                out2[j] = __floats2bfloat162_rn(o0, o1);
                float2 r2 = __bfloat1622float2(out2[j]);
                xa[2 * j + 0] += rd * r2.x;
                xa[2 * j + 1] += rd * r2.y;
            }
            dsv41_st_cs_u4(
                h_out_ptr + (tok * 4 + d) * 5120 + c8, *reinterpret_cast<const uint4*>(out2));
        }

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xk = __bfloat162float(__float2bfloat16(xa[k]));
            x_acc[v][k] = xk;
            sq += xk * xk;
        }
    }

#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    __shared__ float s_sq[WARPS];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sv = (lane < WARPS) ? s_sq[lane] : 0.0f;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            sv += __shfl_xor_sync(0xFFFFFFFFu, sv, d);
        }
        if (lane == 0) s_sq[0] = rsqrtf(sv * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float rstd = s_sq[0];

#pragma unroll
    for (int v = 0; v < VECS; ++v) {
        const int c8 = (v * THR + tid) * 8;
        uint4 rg = __ldg(reinterpret_cast<const uint4*>(gamma_ptr + c8));
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        __nv_bfloat162 x2[4];
        float y[8];
        float amax = 1e-4f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __bfloat1622float2(bg[j]);
            __nv_bfloat16 b0 = __float2bfloat16(x_acc[v][2 * j + 0] * rstd * fg.x);
            __nv_bfloat16 b1 = __float2bfloat16(x_acc[v][2 * j + 1] * rstd * fg.y);
            float y0 = __bfloat162float(b0);
            float y1 = __bfloat162float(b1);
            y[2 * j + 0] = y0;
            y[2 * j + 1] = y1;
            x2[j] = __halves2bfloat162(b0, b1);
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        dsv41_st_cs_u4(x_out_ptr + tok * 5120 + c8, *reinterpret_cast<const uint4*>(x2));

        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        float inv_scale = 1.0f / __uint_as_float(static_cast<uint32_t>(exp_code) << 23);
        uint16_t packed[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            packed[j] = dsv41_pack_e4m3x2(
                y[2 * j + 0] * inv_scale, y[2 * j + 1] * inv_scale);
        }
        dsv41_st_cs_u2(codes_ptr + tok * 5120 + c8, *reinterpret_cast<const uint2*>(packed));
        if ((tid & 3) == 0) {
            scales_ptr[tok * 160 + (c8 >> 5)] = exp_code;
        }
    }
}
#endif

#ifdef EVOSERVE_KERNEL_ROPE_HEADS_INV_QUANT
// Zero-SMEM fused `rope_heads(inverse=true) + quantize` for `DIM = 512`, `ROPE = 64`.
// Grid: [tokens * heads, 1, 1], Block: 64 threads (2 warps, 8 channels/thread -> 512 ch/head).
extern "C" __global__ void __launch_bounds__(64) rope_heads_inv_quant_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t heads,
    float factor,
    float low,
    float high) {
    static constexpr bool YARN = (EVOSERVE_YARN != 0);
    const int64_t blk = blockIdx.x;  // tok * heads + head
    const int64_t tok = blk / heads;
    const int tid = threadIdx.x;     // 0..63 -> 8 channels each = 512
    const int64_t vec_idx = blk * 64 + tid;

    uint4 raw = reinterpret_cast<const uint4*>(x_ptr)[vec_idx];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float v[8];
    float amax = 1e-4f;
    if (tid >= 56) {
        // Trailing 64 channels (32 pairs); 8 threads handle 4 pairs each.
        float pos = static_cast<float>(__ldg(positions_ptr + tok));
        int pair_base = (tid - 56) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int p = pair_base + j;
            float freq = __ldg(freq_ptr + p);
            if constexpr (YARN) {
                float ramp = fminf(
                    fmaxf(
                        __fdiv_rn(
                            __fsub_rn(static_cast<float>(p), low),
                            __fsub_rn(high, low)),
                        0.0f),
                    1.0f);
                float smooth = __fsub_rn(1.0f, ramp);
                freq = __fadd_rn(
                    __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)),
                    __fmul_rn(freq, smooth));
            }
            float s, c;
            sincosf(pos * freq, &s, &c);
            float neg_s = -s;
            float2 f = __bfloat1622float2(b2[j]);
            float y0 = f.x * c - f.y * neg_s;
            float y1 = f.x * neg_s + f.y * c;
            __nv_bfloat162 r2 = __floats2bfloat162_rn(y0, y1);
            float2 rf = __bfloat1622float2(r2);
            v[2 * j + 0] = rf.x;
            v[2 * j + 1] = rf.y;
            amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            v[2 * j + 0] = f.x;
            v[2 * j + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    float inv_scale =
        1.0f / __uint_as_float(static_cast<uint32_t>(exp_code) << 23);

    uint16_t packed[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        packed[j] = dsv41_pack_e4m3x2(
            v[2 * j + 0] * inv_scale, v[2 * j + 1] * inv_scale);
    }
    reinterpret_cast<uint2*>(codes_ptr)[vec_idx] =
        *reinterpret_cast<const uint2*>(packed);
    if ((tid & 3) == 0) {
        scales_ptr[vec_idx >> 2] = exp_code;
    }
}
#endif

#ifdef EVOSERVE_KERNEL_QUANTIZE
extern "C" __global__ void __launch_bounds__(256) quantize_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t rows,
    int64_t width) {
    // 1 thread = 8 BF16 (1 uint4 = 16 B); 4 consecutive lanes = 32 channels (1 scale block).
    const int64_t n_u4 = rows * (width >> 3);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n_u4) {
        return;
    }

    uint4 raw = reinterpret_cast<const uint4*>(x_ptr)[idx];
    uint32_t* p = reinterpret_cast<uint32_t*>(&raw);
    float v[8];
    float amax = 1e-4f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f =
            __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&p[k]));
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    unsigned mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));

    uint8_t exp_code = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    float inv_scale =
        1.0f / __uint_as_float(static_cast<uint32_t>(exp_code) << 23);

    uint16_t packed[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        packed[k] = dsv41_pack_e4m3x2(
            v[2 * k] * inv_scale, v[2 * k + 1] * inv_scale);
    }
    reinterpret_cast<uint2*>(codes_ptr)[idx] =
        *reinterpret_cast<uint2*>(packed);
    if ((threadIdx.x & 3) == 0) {
        scales_ptr[idx >> 2] = exp_code;
    }
}
#endif

#ifdef EVOSERVE_KERNEL_SPLIT_Q_KV_NORM_COMMIT
__device__ __forceinline__ int32_t dsv41_find_request(
    const int32_t* __restrict__ offsets,
    int32_t requests,
    int32_t token) {
    int32_t lo = 0;
    int32_t hi = requests - 1;
    while (lo < hi) {
        const int32_t mid = (lo + hi + 1) >> 1;
        if (offsets[mid] <= token) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// Fused `split_q_kv_norm` + `commit` (Q_DIM = 1280, KV_DIM = 512, ROPE = 64).
// Grid: [tokens, 1, 1], Block: 224 threads (warps 0..4 = Q norm+quant, warps 5..6 = KV norm+RoPE+commit).
extern "C" __global__ void __launch_bounds__(224) split_q_kv_norm_commit_sm100(
    const __nv_bfloat16* __restrict__ q_kv_ptr,
    const __nv_bfloat16* __restrict__ q_norm_ptr,
    const __nv_bfloat16* __restrict__ kv_norm_ptr,
    const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ offsets_ptr,
    const int32_t* __restrict__ slots_ptr,
    const int32_t* __restrict__ tables_ptr,
    const float* __restrict__ freq_ptr,
    const float* __restrict__ proj_ptr,
    uint8_t* __restrict__ qr_codes_ptr,
    uint8_t* __restrict__ qr_scales_ptr,
    __nv_bfloat16* __restrict__ win_plane_ptr,
    __nv_bfloat16* __restrict__ pool_kv_plane_ptr,
    __nv_bfloat16* __restrict__ pool_sc_plane_ptr,
    int64_t requests,
    int64_t width,
    int64_t pitch,
    int64_t page_size,
    int64_t page_stride,
    int64_t window_off,
    float eps,
    float factor,
    float low,
    float high) {
    static constexpr bool YARN = (EVOSERVE_YARN != 0);
    static constexpr int RATIO = EVOSERVE_RATIO;
    const int64_t tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = q_kv_ptr + tok * 1792;

    __shared__ float s_qsq[5];
    __shared__ float s_ksq[2];

    if (warp < 5) {
        const int c8 = tid * 8;
        const uint4 rx = *reinterpret_cast<const uint4*>(row + c8);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
        float v[8];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bx[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
        }
        if (lane == 0) s_qsq[warp] = sq;
        asm volatile("bar.sync 1, 160;");
        const float tot = s_qsq[0] + s_qsq[1] + s_qsq[2] + s_qsq[3] + s_qsq[4];
        const float rms = rsqrtf(tot * (1.0f / 1280.0f) + eps);

        const uint4 rg = __ldg(reinterpret_cast<const uint4*>(q_norm_ptr + c8));
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        float y[8];
        float amax = 1e-4f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 fg = __bfloat1622float2(bg[j]);
            const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
            const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
            y[2 * j] = y0;
            y[2 * j + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
        uint16_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
        }
        *reinterpret_cast<uint2*>(qr_codes_ptr + tok * 1280 + c8) =
            *reinterpret_cast<const uint2*>(pk);
        if ((tid & 3) == 0) {
            qr_scales_ptr[tok * 40 + (tid >> 2)] = ec;
        }
    } else {
        const int ktid = tid - 160;
        const int kw = ktid >> 5;
        const int c8 = ktid * 8;
        if (__ldg(slots_ptr + tok) < 0) return;

        const uint4 rx = *reinterpret_cast<const uint4*>(row + 1280 + c8);
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
        float v[8];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bx[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
        }
        if (lane == 0) s_ksq[kw] = sq;
        asm volatile("bar.sync 2, 64;");
        const float rms = rsqrtf((s_ksq[0] + s_ksq[1]) * (1.0f / 512.0f) + eps);

        const uint4 rg = __ldg(reinterpret_cast<const uint4*>(kv_norm_ptr + c8));
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
        const int32_t raw_pos = __ldg(positions_ptr + tok);
        const int32_t pos = max(raw_pos, 0);
        float y[8];
        float amax = 1e-4f;
        if (ktid >= 56) {
            const int pair_base = (ktid - 56) * 4;
            const float fpos = static_cast<float>(raw_pos);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fg = __bfloat1622float2(bg[j]);
                const float x0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
                const float x1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
                const int p = pair_base + j;
                float freq = __ldg(freq_ptr + p);
                if constexpr (YARN) {
                    const float ramp = fminf(
                        fmaxf(
                            __fdiv_rn(
                                __fsub_rn(static_cast<float>(p), low),
                                __fsub_rn(high, low)),
                            0.0f),
                        1.0f);
                    const float smooth = __fsub_rn(1.0f, ramp);
                    freq = __fadd_rn(
                        __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)),
                        __fmul_rn(freq, smooth));
                }
                float s, c;
                sincosf(fpos * freq, &s, &c);
                const float r0 = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
                const float r1 = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
                y[2 * j] = r0;
                y[2 * j + 1] = r1;
                amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fg = __bfloat1622float2(bg[j]);
                const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
                const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
                y[2 * j] = y0;
                y[2 * j + 1] = y1;
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
        const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
        const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
        uint16_t pk[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
        }

        const int32_t req =
            dsv41_find_request(offsets_ptr, static_cast<int32_t>(requests), static_cast<int32_t>(tok));
        const int64_t pg_idx = (page_size == 64) ? (pos >> 6) : (pos / static_cast<int32_t>(page_size));
        const int64_t pg_off = (page_size == 64) ? (pos & 63) : (pos % static_cast<int32_t>(page_size));
        const int32_t pg = __ldg(tables_ptr + static_cast<int64_t>(req) * pitch + pg_idx);
        // The row's element in each plane: pages lie `page_stride` apart (a field of the
        // context's pages in the device arena), a page's rows `width` apart.
        const int64_t row_idx = static_cast<int64_t>(pg) * page_stride + pg_off * width;
        uint8_t* win_base = reinterpret_cast<uint8_t*>(win_plane_ptr + row_idx + window_off);
        *reinterpret_cast<uint2*>(win_base + c8) = *reinterpret_cast<const uint2*>(pk);
        if ((ktid & 3) == 0) {
            win_base[512 + (ktid >> 2)] = ec;
        }

        if constexpr (RATIO > 1) {
            float* kv_dst = reinterpret_cast<float*>(pool_kv_plane_ptr + row_idx);
            float* sc_dst = reinterpret_cast<float*>(pool_sc_plane_ptr + row_idx);
            const float* pbase = proj_ptr + tok * 1024;
            *reinterpret_cast<float4*>(kv_dst + c8 + 0) =
                *reinterpret_cast<const float4*>(pbase + c8 + 0);
            *reinterpret_cast<float4*>(kv_dst + c8 + 4) =
                *reinterpret_cast<const float4*>(pbase + c8 + 4);
            *reinterpret_cast<float4*>(sc_dst + c8 + 0) =
                *reinterpret_cast<const float4*>(pbase + 512 + c8 + 0);
            *reinterpret_cast<float4*>(sc_dst + c8 + 4) =
                *reinterpret_cast<const float4*>(pbase + 512 + c8 + 4);
        }
    }
}
#endif

#ifdef EVOSERVE_KERNEL_ROPE_HEADS_INDEX
__device__ __forceinline__ float dsv41_fp4_round(float x) {
    const float a = fabsf(x);
    const float m = (a <= 0.25f) ? 0.0f
                    : (a < 0.75f) ? 0.5f
                    : (a <= 1.25f) ? 1.0f
                    : (a < 1.75f) ? 1.5f
                    : (a <= 2.5f) ? 2.0f
                    : (a < 3.5f) ? 3.0f
                    : (a <= 5.0f) ? 4.0f
                    : 6.0f;
    return (m == 0.0f) ? 0.0f : copysignf(m, x);
}

// Zero-SMEM vectorized `rope_heads_index` (heads=32, dim=128, rope=64 -> E2M1-in-E4M3 + UE8M0).
// Grid: [ceil(tokens * 512 / 256), 1, 1], Block: 256 threads.
extern "C" __global__ void __launch_bounds__(256) rope_heads_index_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t tokens,
    float factor,
    float low,
    float high) {
    static constexpr bool YARN = (EVOSERVE_YARN != 0);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= tokens * 512) return;
    const int64_t tok = idx >> 9;
    const int h_t = static_cast<int>(idx & 15);

    const uint4 raw = reinterpret_cast<const uint4*>(x_ptr)[idx];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float amax = 6.0f * 1.1754943508222875e-38f;
    if (h_t >= 8) {
        const float fpos = static_cast<float>(__ldg(positions_ptr + tok));
        const int pair_base = (h_t - 8) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            const int p = pair_base + j;
            float freq = __ldg(freq_ptr + p);
            if constexpr (YARN) {
                const float ramp = fminf(
                    fmaxf(
                        __fdiv_rn(
                            __fsub_rn(static_cast<float>(p), low),
                            __fsub_rn(high, low)),
                        0.0f),
                    1.0f);
                const float smooth = __fsub_rn(1.0f, ramp);
                freq = __fadd_rn(
                    __fmul_rn(__fdiv_rn(freq, factor), __fsub_rn(1.0f, smooth)),
                    __fmul_rn(freq, smooth));
            }
            float s, c;
            sincosf(fpos * freq, &s, &c);
            const float r0 = __bfloat162float(__float2bfloat16(f.x * c - f.y * s));
            const float r1 = __bfloat162float(__float2bfloat16(f.x * s + f.y * c));
            v[2 * j] = r0;
            v[2 * j + 1] = r1;
            amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 6.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
    uint16_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pk[j] = dsv41_pack_e4m3x2(
            dsv41_fp4_round(v[2 * j] * inv), dsv41_fp4_round(v[2 * j + 1] * inv));
    }
    reinterpret_cast<uint2*>(codes_ptr)[idx] = *reinterpret_cast<const uint2*>(pk);
    if ((threadIdx.x & 3) == 0) {
        scales_ptr[idx >> 2] = ec;
    }
}
#endif

#ifdef EVOSERVE_KERNEL_SWIGLU_QUANT
__device__ __forceinline__ float dsv41_silu_fast(float x) {
    float neg_e;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(neg_e) : "f"(-x * 1.4426950408889634f));
    float inv;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + neg_e));
    return x * inv;
}

// Zero-SMEM vectorized `swiglu_quant` (1 thread = 8 elements; 4 lanes = 32-ch scale block).
// Grid: [ceil(tokens * (width / 8) / 256), 1, 1], Block: 256 threads. Requires `width % 32 == 0`.
extern "C" __global__ void __launch_bounds__(256) swiglu_quant_sm100(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t tokens,
    int64_t width,
    float limit) {
    const int64_t g_vec = width >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= tokens * g_vec) return;
    const int64_t tok = idx / g_vec;
    const int64_t c8 = (idx - tok * g_vec) << 3;

    const __nv_bfloat16* row = x_ptr + tok * (2 * width);
    const uint4 rg = *reinterpret_cast<const uint4*>(row + c8);
    const uint4 ru = *reinterpret_cast<const uint4*>(row + width + c8);
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&ru);

    float h[8];
    float amax = 1e-4f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(bg[j]);
        const float2 fu = __bfloat1622float2(bu[j]);
        const float g0 = fminf(fg.x, limit);
        const float g1 = fminf(fg.y, limit);
        const float u0 = fminf(fmaxf(fu.x, -limit), limit);
        const float u1 = fminf(fmaxf(fu.y, -limit), limit);
        const float h0 = __bfloat162float(__float2bfloat16(dsv41_silu_fast(g0) * u0));
        const float h1 = __bfloat162float(__float2bfloat16(dsv41_silu_fast(g1) * u1));
        h[2 * j] = h0;
        h[2 * j + 1] = h1;
        amax = fmaxf(amax, fmaxf(fabsf(h0), fabsf(h1)));
    }
    const unsigned mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 4));
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
    uint16_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        pk[j] = dsv41_pack_e4m3x2(h[2 * j] * inv, h[2 * j + 1] * inv);
    }
    *reinterpret_cast<uint2*>(codes_ptr + tok * width + c8) = *reinterpret_cast<const uint2*>(pk);
    if ((threadIdx.x & 3) == 0) {
        scales_ptr[idx >> 2] = ec;
    }
}
#endif
