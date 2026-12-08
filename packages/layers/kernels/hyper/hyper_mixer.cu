// SPDX-License-Identifier: Apache-2.0
//
// Fused 1-kernel cooperative PDL `hyper_connection_mixer` for readout mixers (`injects == false`,
// `C = 4, H = 2560, rank = 320`, BF16, `1 <= tokens <= 128`).
//
// Replaces 5 sequential launches (`RmsNorm` -> cuBLASLt `down` -> `low_act` -> cuBLASLt `up` ->
// `mix_gate`) and eliminates the `[tokens, 10240]` BF16 `gate` HBM round-trip and both non-PDL
// cuBLASLt grid drains, while consuming raw checkpoint weights directly (zero repacking):
//
//   normed = bf16(S_c * rsqrt(mean_H(S_c^2) + eps) * (1 + norm_w_c))
//   low    = bf16(silu(bf16(normed * down_w^T) / 4))
//   out    = bf16(mean_c(sigmoid(bf16(low * up_w^T)_c) * normed_c))
//
// Two cooperative PDL specializations cover the bandwidth-bound regime:
// - `tokens == 1` (`small<1>`) and `2 <= tokens <= 4` (`small<4>`): 320 CTAs x 128 threads, 0 B
//   dynamic SMEM, preloading all 6.55 MB of `down_w` strictly before `griddepcontrol.wait`.
// - `5 <= tokens <= 128` (`large`): 160 CTAs x 256 threads, 63 KiB dynamic SMEM, preloading all
//   40 KiB/CTA of `down_w` into SMEM strictly before `griddepcontrol.wait`, split-K MMA `down`,
//   and persistent SMEM-resident `up_w` MMA + fused sigmoid/mean epilogue.
//
// Step-produced tensors (`streams`, `norm_buf`, `partial_buf`, `low_buf`) carry no `__restrict__`
// and are touched strictly after `griddepcontrol.wait`.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "hyper_mixer.h"
#include "hlse_pdl.h"
#include "hlse_plan.h"

namespace {

constexpr int kStreams = 4;
constexpr int kHidden = 2560;
constexpr int kWidth = kStreams * kHidden;  // 10240
constexpr int kRank = 320;
constexpr int kSmallGrid = kRank;  // 320
constexpr int kLargeGrid = 160;
constexpr int kMaxFusedTokens = 128;
// Large kernel dynamic SMEM: `dw_smem` (64 * 320 * 2 = 40 KiB, aliases `16 * 1280 * 2`) +
// `low_smem` (32 * (320 + 16) * 2 = 21.5 KiB) = 62,464 B (rounded up to 64 KiB alignment).
constexpr int kLargeSmemBytes = (64 * kRank + 32 * (kRank + 16)) * static_cast<int>(sizeof(__nv_bfloat16));

struct alignas(32) u64x4 {
  uint64_t a;
  uint64_t b;
  uint64_t c;
  uint64_t d;
};

__device__ __forceinline__ u64x4 load_w256(const void* ptr) {
  u64x4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
               : "l"(ptr));
#else
  const uint4* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 q0 = __ldg(p);
  const uint4 q1 = __ldg(p + 1);
  v.a = (static_cast<uint64_t>(q0.y) << 32) | q0.x;
  v.b = (static_cast<uint64_t>(q0.w) << 32) | q0.z;
  v.c = (static_cast<uint64_t>(q1.y) << 32) | q1.x;
  v.d = (static_cast<uint64_t>(q1.w) << 32) | q1.z;
#endif
  return v;
}

__device__ __forceinline__ u64x4 load_g256(const void* ptr) {
  u64x4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
               : "l"(ptr));
#else
  const uint4* p = reinterpret_cast<const uint4*>(ptr);
  const uint4 q0 = p[0];
  const uint4 q1 = p[1];
  v.a = (static_cast<uint64_t>(q0.y) << 32) | q0.x;
  v.b = (static_cast<uint64_t>(q0.w) << 32) | q0.z;
  v.c = (static_cast<uint64_t>(q1.y) << 32) | q1.x;
  v.d = (static_cast<uint64_t>(q1.w) << 32) | q1.z;
#endif
  return v;
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&c)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float sigmoid_exact(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float silu_exact(float x) {
  return __fmul_rn(x, sigmoid_exact(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
  }
  return v;
}

// =========================================================================
// Kernel 1: Small-batch (`tokens <= 4`) 1-kernel cooperative PDL mixer.
// Grid: 320 CTAs x 128 threads (4 warps), 0 B dynamic SMEM.
// =========================================================================
template <int kMaxTokens>
__global__ void __launch_bounds__(128, 3) hlse_hyper_mixer_small_kernel(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ up_w,
    __nv_bfloat16* norm_buf,
    __nv_bfloat16* low_buf,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    float eps) {
  // The norm and down weights, model parameters: read before the dependency wait.
  HLSE_PDL_CONSTANT(norm_w);
  HLSE_PDL_CONSTANT(down_w);
  constexpr int kNormTiles = kHidden / (128 * 4);  // 5

  auto grid = cooperative_groups::this_grid();
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  // Prologue BEFORE `griddepcontrol.wait`: preload all 5 x 256-bit chunks of `down_w[bid, :]`
  // (6.55 MB across 320 CTAs) and `norm_w` on active norm CTAs.
  uint2 nw[kNormTiles];
  if (bid < tokens * kStreams) {
    const int part = bid & 3;
#pragma unroll
    for (int i = 0; i < kNormTiles; ++i) {
      const int d = (i * 128 + tid) * 4;
      nw[i] = __ldg(reinterpret_cast<const uint2*>(norm_w + part * kHidden + d));
    }
  }
  u64x4 dw[5];
  const __nv_bfloat16* dwp = down_w + static_cast<int64_t>(bid) * kWidth;
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    dw[i] = load_w256(dwp + (i * 128 + tid) * 16);
  }
  asm volatile("" : "+l"(dw[0].a), "+l"(dw[1].a), "+l"(dw[2].a), "+l"(dw[3].a), "+l"(dw[4].a));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents (the LM head) as soon as this grid's own wait returns: every CTA of
  // this cooperative grid is already resident, so they take only the room it leaves and load
  // their first weight chunks while it runs; their wait still orders every read of its output.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  // Stage 0: per-stream zero-centred RMSNorm -> `norm_buf[tokens, 10240]`.
  if (bid < tokens * kStreams) {
    const __nv_bfloat16* s_row = streams + static_cast<int64_t>(bid) * kHidden;
    __nv_bfloat16* n_row = norm_buf + static_cast<int64_t>(bid) * kHidden;
    float vals[kNormTiles][4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormTiles; ++i) {
      const int d = (i * 128 + tid) * 4;
      const uint2 raw = *reinterpret_cast<const uint2*>(s_row + d);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      vals[i][0] = f0.x;
      vals[i][1] = f0.y;
      vals[i][2] = f1.x;
      vals[i][3] = f1.y;
      ss = fmaf(f0.x, f0.x, ss);
      ss = fmaf(f0.y, f0.y, ss);
      ss = fmaf(f1.x, f1.x, ss);
      ss = fmaf(f1.y, f1.y, ss);
    }
    __shared__ float wsums[4];
    const float ws = warp_sum(ss);
    if (lane == 0) {
      wsums[warp] = ws;
    }
    __syncthreads();
    const float total = (wsums[0] + wsums[1]) + (wsums[2] + wsums[3]);
    const float inv = rsqrtf(total / static_cast<float>(kHidden) + eps);
#pragma unroll
    for (int i = 0; i < kNormTiles; ++i) {
      const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[i].x));
      const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[i].y));
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(
          vals[i][0] * inv * (1.0f + w0.x), vals[i][1] * inv * (1.0f + w0.y));
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(
          vals[i][2] * inv * (1.0f + w1.x), vals[i][3] * inv * (1.0f + w1.y));
      const uint2 packed = make_uint2(
          *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
      const int d = (i * 128 + tid) * 4;
      *reinterpret_cast<uint2*>(n_row + d) = packed;
    }
  }
  grid.sync();

  // Stage 1: down projection + `silu(bf16(val) / 4)` -> `low_buf[tokens, 320]` (1 CTA per rank).
  float even[kMaxTokens];
  float odd[kMaxTokens];
#pragma unroll
  for (int r = 0; r < kMaxTokens; ++r) {
    even[r] = 0.0f;
    odd[r] = 0.0f;
  }

#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int k = (i * 128 + tid) * 16;
    const uint32_t w8[8] = {
        static_cast<uint32_t>(dw[i].a),
        static_cast<uint32_t>(dw[i].a >> 32),
        static_cast<uint32_t>(dw[i].b),
        static_cast<uint32_t>(dw[i].b >> 32),
        static_cast<uint32_t>(dw[i].c),
        static_cast<uint32_t>(dw[i].c >> 32),
        static_cast<uint32_t>(dw[i].d),
        static_cast<uint32_t>(dw[i].d >> 32),
    };
    float2 wf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      wf[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w8[j]));
    }
#pragma unroll
    for (int r = 0; r < kMaxTokens; ++r) {
      if (r < tokens) {
        const u64x4 xv = load_g256(norm_buf + static_cast<int64_t>(r) * kWidth + k);
        const uint32_t x8[8] = {
            static_cast<uint32_t>(xv.a),
            static_cast<uint32_t>(xv.a >> 32),
            static_cast<uint32_t>(xv.b),
            static_cast<uint32_t>(xv.b >> 32),
            static_cast<uint32_t>(xv.c),
            static_cast<uint32_t>(xv.c >> 32),
            static_cast<uint32_t>(xv.d),
            static_cast<uint32_t>(xv.d >> 32),
        };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x8[j]));
          even[r] = fmaf(xf.x, wf[j].x, even[r]);
          odd[r] = fmaf(xf.y, wf[j].y, odd[r]);
        }
      }
    }
  }

  __shared__ float dsums[kMaxTokens][4];
#pragma unroll
  for (int r = 0; r < kMaxTokens; ++r) {
    if (r < tokens) {
      const float s = warp_sum(even[r] + odd[r]);
      if (lane == 0) {
        dsums[r][warp] = s;
      }
    }
  }
  __syncthreads();
  if (tid < tokens) {
    const float val = (dsums[tid][0] + dsums[tid][1]) + (dsums[tid][2] + dsums[tid][3]);
    const float bf_val = __bfloat162float(__float2bfloat16_rn(val));
    const float scaled = __fmul_rn(bf_val, 0.25f);
    low_buf[static_cast<int64_t>(tid) * kRank + bid] = __float2bfloat16_rn(silu_exact(scaled));
  }
  grid.sync();

  // Stage 2: up projection (`up_w [10240, 320]`) + sigmoid + 4-stream mean -> `out[tokens, 2560]`.
  // 320 CTAs, 8 output channels each (`bid * 8 .. bid * 8 + 7`), split into two 4-channel x
  // 4-stream = 16-row MMA tiles with 2-way K-split across all 4 warps.
  __shared__ __align__(32) __nv_bfloat16 s_low[8][kRank + 16];
  const int low_vecs = tokens * (kRank / 16);
  for (int idx = tid; idx < low_vecs; idx += 128) {
    const int r = idx / (kRank / 16);
    const int v = idx % (kRank / 16);
    *reinterpret_cast<u64x4*>(&s_low[r][v * 16]) =
        load_g256(low_buf + static_cast<int64_t>(r) * kRank + v * 16);
  }
  for (int idx = tid + low_vecs; idx < 8 * (kRank / 16); idx += 128) {
    const int r = idx / (kRank / 16);
    const int v = idx % (kRank / 16);
    *reinterpret_cast<u64x4*>(&s_low[r][v * 16]) = {0ULL, 0ULL, 0ULL, 0ULL};
  }
  __syncthreads();

  const int tile_id = warp >> 1;  // 0 or 1
  const int kpart = warp & 1;     // 0 -> chunks 0..2, 1 -> chunks 3..4
  const int ch_base = bid * 8 + tile_id * 4;
  const int ch0 = ch_base + (g >> 2);
  const int ch1 = ch_base + 2 + (g >> 2);
  const int st = g & 3;
  const __nv_bfloat16* u0 = up_w + (static_cast<int64_t>(st) * kHidden + ch0) * kRank + t * 16;
  const __nv_bfloat16* u1 = up_w + (static_cast<int64_t>(st) * kHidden + ch1) * kRank + t * 16;

  const int c_start = (kpart == 0) ? 0 : 3;
  const int c_end = (kpart == 0) ? 3 : 5;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = c_start; c < c_end; ++c) {
    const u64x4 w0 = load_w256(u0 + c * 64);
    const u64x4 w1 = load_w256(u1 + c * 64);
    const u64x4 xv = *reinterpret_cast<const u64x4*>(&s_low[g][c * 64 + t * 16]);
    mma_m16n8k16(
        acc, static_cast<uint32_t>(w0.a), static_cast<uint32_t>(w1.a),
        static_cast<uint32_t>(w0.a >> 32), static_cast<uint32_t>(w1.a >> 32),
        static_cast<uint32_t>(xv.a), static_cast<uint32_t>(xv.a >> 32));
    mma_m16n8k16(
        acc, static_cast<uint32_t>(w0.b), static_cast<uint32_t>(w1.b),
        static_cast<uint32_t>(w0.b >> 32), static_cast<uint32_t>(w1.b >> 32),
        static_cast<uint32_t>(xv.b), static_cast<uint32_t>(xv.b >> 32));
    mma_m16n8k16(
        acc, static_cast<uint32_t>(w0.c), static_cast<uint32_t>(w1.c),
        static_cast<uint32_t>(w0.c >> 32), static_cast<uint32_t>(w1.c >> 32),
        static_cast<uint32_t>(xv.c), static_cast<uint32_t>(xv.c >> 32));
    mma_m16n8k16(
        acc, static_cast<uint32_t>(w0.d), static_cast<uint32_t>(w1.d),
        static_cast<uint32_t>(w0.d >> 32), static_cast<uint32_t>(w1.d >> 32),
        static_cast<uint32_t>(xv.d), static_cast<uint32_t>(xv.d >> 32));
  }

  __shared__ float kpart_buf[2][32][4];
  if (kpart == 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      kpart_buf[tile_id][lane][j] = acc[j];
    }
  }
  __syncthreads();

  if (kpart == 0) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[j] += kpart_buf[tile_id][lane][j];
    }
    const int r_even = 2 * t;
    const int r_odd = 2 * t + 1;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int ch = (half == 0) ? ch0 : ch1;
      const int base_j = half * 2;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int r = (s == 0) ? r_even : r_odd;
        float prod = 0.0f;
        if (r < tokens) {
          const float gval = __bfloat162float(__float2bfloat16_rn(acc[base_j + s]));
          const float opened = sigmoid_exact(gval);
          const float nval =
              __bfloat162float(norm_buf[(static_cast<int64_t>(r) * kStreams + st) * kHidden + ch]);
          prod = __fmul_rn(opened, nval);
        }
        // Pairwise non-FMA reduction across `st = 0..3` matches `hlse_hyper_mix_gate_bf16`.
        const float p01 = __fadd_rn(prod, __shfl_xor_sync(0xFFFFFFFFu, prod, 4));
        const float p0123 = __fadd_rn(p01, __shfl_xor_sync(0xFFFFFFFFu, p01, 8));
        if (st == 0 && r < tokens) {
          out[static_cast<int64_t>(r) * kHidden + ch] =
              __float2bfloat16_rn(__fmul_rn(p0123, 0.25f));
        }
      }
    }
  }

}

// =========================================================================
// Kernel 2: Medium/Large-batch (`5 <= tokens <= 128`) 1-kernel cooperative PDL mixer.
// Grid: 160 CTAs x 256 threads (8 warps), 62,464 B dynamic SMEM.
// =========================================================================
__global__ void __launch_bounds__(256, 2) hlse_hyper_mixer_large_kernel(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ up_w,
    __nv_bfloat16* norm_buf,
    float* partial_buf,
    __nv_bfloat16* low_buf,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    float eps) {
  // The norm and down weights, model parameters: read before the dependency wait.
  HLSE_PDL_CONSTANT(norm_w);
  HLSE_PDL_CONSTANT(down_w);
  constexpr int kSplits = 8;
  constexpr int kPerCta = kWidth / kSplits;  // 1280 = 20 chunks of 64
  constexpr int kLowStride = kRank + 16;

  extern __shared__ __align__(32) uint8_t smem_raw[];

  auto grid = cooperative_groups::this_grid();
  const int bid = blockIdx.x;   // 0..159
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  // Prologue BEFORE `griddepcontrol.wait`: preload all 16 x 1280 BF16 (40 KiB) of this CTA's
  // `down_w` slice into SMEM (`bid = m_tile * 8 + k_split`).
  const int m_tile = bid >> 3;
  const int k_split = bid & 7;
  const int k_base = k_split * kPerCta;
  __nv_bfloat16* dw_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  {
    constexpr int kVecsPerRow = kPerCta >> 4;  // 80
    constexpr int kTotalVecs = 16 * kVecsPerRow;
    for (int idx = tid; idx < kTotalVecs; idx += 256) {
      const int r = idx / kVecsPerRow;
      const int v = idx % kVecsPerRow;
      const u64x4 wv =
          load_w256(down_w + static_cast<int64_t>(m_tile * 16 + r) * kWidth + k_base + (v << 4));
      *reinterpret_cast<u64x4*>(dw_smem + r * kPerCta + (v << 4)) = wv;
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  __syncthreads();

  // Stage 0: per-stream zero-centred RMSNorm over `tokens * 4` stream rows.
  const int total_srows = tokens * kStreams;
  for (int sr = bid; sr < total_srows; sr += kLargeGrid) {
    const int part = sr & 3;
    const __nv_bfloat16* s_row = streams + static_cast<int64_t>(sr) * kHidden;
    __nv_bfloat16* n_row = norm_buf + static_cast<int64_t>(sr) * kHidden;
    const __nv_bfloat16* nw_row = norm_w + static_cast<int64_t>(part) * kHidden;
    uint32_t s_u[5];
    uint32_t w_u[5];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const int d = (i * 256 + tid) * 2;
      s_u[i] = *reinterpret_cast<const uint32_t*>(s_row + d);
      w_u[i] = __ldg(reinterpret_cast<const uint32_t*>(nw_row + d));
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_u[i]));
      ss = fmaf(f.x, f.x, ss);
      ss = fmaf(f.y, f.y, ss);
    }
    __shared__ float wsums[8];
    const float ws = warp_sum(ss);
    if (lane == 0) {
      wsums[warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < 8) ? wsums[lane] : 0.0f;
      tot = warp_sum(tot);
      if (lane == 0) {
        wsums[0] = rsqrtf(tot / static_cast<float>(kHidden) + eps);
      }
    }
    __syncthreads();
    const float inv = wsums[0];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_u[i]));
      const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_u[i]));
      const __nv_bfloat162 o =
          __floats2bfloat162_rn(f.x * inv * (1.0f + w.x), f.y * inv * (1.0f + w.y));
      const int d = (i * 256 + tid) * 2;
      *reinterpret_cast<uint32_t*>(n_row + d) = *reinterpret_cast<const uint32_t*>(&o);
    }
    __syncthreads();
  }
  grid.sync();

  // Stage 1: split-K MMA down projection using SMEM-resident `dw_smem[16, 1280]`.
  // Both `rgroup` halves execute every outer `rb` iteration so CTA barriers never diverge.
  {
    const int rgroup = warp >> 2;  // 0 or 1
    const int kwarp = warp & 3;    // 0..3 (5 chunks of 64 = 320 cols each)
    const int c_start = kwarp * 5;
    __shared__ float kbuf[2][4][32][4];
    for (int rb = 0; rb < tokens; rb += 16) {
      const int r0 = rb + rgroup * 8;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (r0 < tokens) {
        const int xr = r0 + g;
        const __nv_bfloat16* x_row =
            norm_buf + static_cast<int64_t>(xr < tokens ? xr : 0) * kWidth + k_base;
#pragma unroll
        for (int c = 0; c < 5; ++c) {
          const int col = (c_start + c) * 64 + t * 16;
          const u64x4 w0 = *reinterpret_cast<const u64x4*>(dw_smem + g * kPerCta + col);
          const u64x4 w1 = *reinterpret_cast<const u64x4*>(dw_smem + (g + 8) * kPerCta + col);
          u64x4 xv = {0ULL, 0ULL, 0ULL, 0ULL};
          if (xr < tokens) {
            xv = load_g256(x_row + col);
          }
          mma_m16n8k16(
              acc, static_cast<uint32_t>(w0.a), static_cast<uint32_t>(w1.a),
              static_cast<uint32_t>(w0.a >> 32), static_cast<uint32_t>(w1.a >> 32),
              static_cast<uint32_t>(xv.a), static_cast<uint32_t>(xv.a >> 32));
          mma_m16n8k16(
              acc, static_cast<uint32_t>(w0.b), static_cast<uint32_t>(w1.b),
              static_cast<uint32_t>(w0.b >> 32), static_cast<uint32_t>(w1.b >> 32),
              static_cast<uint32_t>(xv.b), static_cast<uint32_t>(xv.b >> 32));
          mma_m16n8k16(
              acc, static_cast<uint32_t>(w0.c), static_cast<uint32_t>(w1.c),
              static_cast<uint32_t>(w0.c >> 32), static_cast<uint32_t>(w1.c >> 32),
              static_cast<uint32_t>(xv.c), static_cast<uint32_t>(xv.c >> 32));
          mma_m16n8k16(
              acc, static_cast<uint32_t>(w0.d), static_cast<uint32_t>(w1.d),
              static_cast<uint32_t>(w0.d >> 32), static_cast<uint32_t>(w1.d >> 32),
              static_cast<uint32_t>(xv.d), static_cast<uint32_t>(xv.d >> 32));
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        kbuf[rgroup][kwarp][lane][j] = acc[j];
      }
      __syncthreads();
      if (kwarp == 0 && r0 < tokens) {
        float sum[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sum[j] = (kbuf[rgroup][0][lane][j] + kbuf[rgroup][1][lane][j]) +
                   (kbuf[rgroup][2][lane][j] + kbuf[rgroup][3][lane][j]);
        }
        const int m0 = m_tile * 16 + g;
        const int m1 = m0 + 8;
        const int re = r0 + 2 * t;
        const int ro = re + 1;
        if (re < tokens) {
          partial_buf[(static_cast<int64_t>(re) * kSplits + k_split) * kRank + m0] = sum[0];
          partial_buf[(static_cast<int64_t>(re) * kSplits + k_split) * kRank + m1] = sum[2];
        }
        if (ro < tokens) {
          partial_buf[(static_cast<int64_t>(ro) * kSplits + k_split) * kRank + m0] = sum[1];
          partial_buf[(static_cast<int64_t>(ro) * kSplits + k_split) * kRank + m1] = sum[3];
        }
      }
      __syncthreads();
    }
  }
  grid.sync();

  // Stage 1b: reduce 8 split-K partials + `silu(bf16(val) / 4)` -> `low_buf[tokens, 320]`.
  for (int row = bid; row < tokens; row += kLargeGrid) {
    const float* pbase = partial_buf + static_cast<int64_t>(row) * kSplits * kRank;
    for (int col = tid; col < kRank; col += 256) {
      const float s0 = pbase[0 * kRank + col] + pbase[1 * kRank + col];
      const float s1 = pbase[2 * kRank + col] + pbase[3 * kRank + col];
      const float s2 = pbase[4 * kRank + col] + pbase[5 * kRank + col];
      const float s3 = pbase[6 * kRank + col] + pbase[7 * kRank + col];
      const float val = (s0 + s1) + (s2 + s3);
      const float bf_val = __bfloat162float(__float2bfloat16_rn(val));
      low_buf[static_cast<int64_t>(row) * kRank + col] =
          __float2bfloat16_rn(silu_exact(__fmul_rn(bf_val, 0.25f)));
    }
  }
  grid.sync();

  // Stage 2: 160 CTAs (16 output channels each -> 64 rows of `up_w` = 40 KiB in SMEM once),
  // persistent MMA over 32-token chunks + fused sigmoid + 4-stream mean -> `out[tokens, 2560]`.
  const int ch_base = bid * 16;
  for (int idx = tid; idx < 64 * 20; idx += 256) {
    const int r = idx / 20;
    const int v = idx % 20;
    const int ch_local = r >> 2;
    const int st = r & 3;
    const u64x4 wv =
        load_w256(up_w + (static_cast<int64_t>(st) * kHidden + ch_base + ch_local) * kRank + (v << 4));
    *reinterpret_cast<u64x4*>(dw_smem + r * kRank + (v << 4)) = wv;
  }
  __nv_bfloat16* low_smem = dw_smem + 64 * kRank;
  __syncthreads();

  const int ctile = warp >> 1;  // 0..3 (4 channels each)
  const int thalf = warp & 1;   // 0..1 (16 tokens each = 32 tokens/chunk)
  const int ch0 = ch_base + ctile * 4 + (g >> 2);
  const int ch1 = ch_base + ctile * 4 + 2 + (g >> 2);
  const int st = g & 3;
  const int row_s0 = ctile * 16 + g;
  const int row_s1 = row_s0 + 8;

  for (int r_base = 0; r_base < tokens; r_base += 32) {
    const int active = min(32, tokens - r_base);
    for (int idx = tid; idx < active * 20; idx += 256) {
      const int r = idx / 20;
      const int v = idx % 20;
      *reinterpret_cast<u64x4*>(low_smem + r * kLowStride + (v << 4)) =
          load_g256(low_buf + static_cast<int64_t>(r_base + r) * kRank + (v << 4));
    }
    if (active < 32) {
      for (int idx = tid + active * 20; idx < 32 * 20; idx += 256) {
        const int r = idx / 20;
        const int v = idx % 20;
        *reinterpret_cast<u64x4*>(low_smem + r * kLowStride + (v << 4)) = {0ULL, 0ULL, 0ULL, 0ULL};
      }
    }
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (int c = 0; c < 5; ++c) {
      const int col = c * 64 + t * 16;
      const u64x4 w0 = *reinterpret_cast<const u64x4*>(dw_smem + row_s0 * kRank + col);
      const u64x4 w1 = *reinterpret_cast<const u64x4*>(dw_smem + row_s1 * kRank + col);
#pragma unroll
      for (int rg = 0; rg < 2; ++rg) {
        const int xr = thalf * 16 + rg * 8 + g;
        const u64x4 xv = *reinterpret_cast<const u64x4*>(low_smem + xr * kLowStride + col);
        mma_m16n8k16(
            acc[rg], static_cast<uint32_t>(w0.a), static_cast<uint32_t>(w1.a),
            static_cast<uint32_t>(w0.a >> 32), static_cast<uint32_t>(w1.a >> 32),
            static_cast<uint32_t>(xv.a), static_cast<uint32_t>(xv.a >> 32));
        mma_m16n8k16(
            acc[rg], static_cast<uint32_t>(w0.b), static_cast<uint32_t>(w1.b),
            static_cast<uint32_t>(w0.b >> 32), static_cast<uint32_t>(w1.b >> 32),
            static_cast<uint32_t>(xv.b), static_cast<uint32_t>(xv.b >> 32));
        mma_m16n8k16(
            acc[rg], static_cast<uint32_t>(w0.c), static_cast<uint32_t>(w1.c),
            static_cast<uint32_t>(w0.c >> 32), static_cast<uint32_t>(w1.c >> 32),
            static_cast<uint32_t>(xv.c), static_cast<uint32_t>(xv.c >> 32));
        mma_m16n8k16(
            acc[rg], static_cast<uint32_t>(w0.d), static_cast<uint32_t>(w1.d),
            static_cast<uint32_t>(w0.d >> 32), static_cast<uint32_t>(w1.d >> 32),
            static_cast<uint32_t>(xv.d), static_cast<uint32_t>(xv.d >> 32));
      }
    }

#pragma unroll
    for (int rg = 0; rg < 2; ++rg) {
      const int r_even = r_base + thalf * 16 + rg * 8 + 2 * t;
      const int r_odd = r_even + 1;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int ch = (half == 0) ? ch0 : ch1;
        const int base_j = half * 2;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int r = (s == 0) ? r_even : r_odd;
          float prod = 0.0f;
          if (r < tokens) {
            const float gval = __bfloat162float(__float2bfloat16_rn(acc[rg][base_j + s]));
            const float opened = sigmoid_exact(gval);
            const float nval = __bfloat162float(
                norm_buf[(static_cast<int64_t>(r) * kStreams + st) * kHidden + ch]);
            prod = __fmul_rn(opened, nval);
          }
          const float p01 = __fadd_rn(prod, __shfl_xor_sync(0xFFFFFFFFu, prod, 4));
          const float p0123 = __fadd_rn(p01, __shfl_xor_sync(0xFFFFFFFFu, p01, 8));
          if (st == 0 && r < tokens) {
            out[static_cast<int64_t>(r) * kHidden + ch] =
                __float2bfloat16_rn(__fmul_rn(p0123, 0.25f));
          }
        }
      }
    }
    __syncthreads();
  }
}

int refuse(hlse_hyper_mixer_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

constexpr int kMaxDevices = 64;

// Raises the large kernel's dynamic shared memory to `kLargeSmemBytes` on the current device, once
// per device; the plan entry raises it before any capture of a launch. Returns
// `cudaErrorInvalidDevice` if the active device ordinal is outside `[0, kMaxDevices)`.
cudaError_t ensure_large_smem() {
  static std::atomic<uint64_t> configured{0ULL};
  int dev = 0;
  const cudaError_t dev_err = cudaGetDevice(&dev);
  if (dev_err != cudaSuccess) {
    return dev_err;
  }
  if (dev < 0 || dev >= kMaxDevices) {
    return cudaErrorInvalidDevice;
  }
  const uint64_t bit = 1ULL << static_cast<unsigned int>(dev);
  if ((configured.load(std::memory_order_acquire) & bit) != 0ULL) {
    return cudaSuccess;
  }
  const cudaError_t attr_err = cudaFuncSetAttribute(
      hlse_hyper_mixer_large_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      kLargeSmemBytes);
  if (attr_err != cudaSuccess) {
    return attr_err;
  }
  configured.fetch_or(bit, std::memory_order_release);
  return cudaSuccess;
}

// Whether a cooperative launch of `kernel` over `grid` CTAs of `block` threads and `smem_bytes`
// of dynamic shared memory fits the current device: whether the device holds that many resident
// at once (its multiprocessors times the kernel's occupancy). The resident CTAs are a pure
// function of the kernel and the device, read once per device into `resident`, the kernel's own
// cache, which the plan entry fills before any capture of a launch; a device whose count or
// occupancy cannot be read fits no grid.
template <typename KernelFn>
bool fits_cooperative_grid(
    std::atomic<int> (&resident)[kMaxDevices],
    KernelFn kernel,
    int grid,
    int block,
    int smem_bytes) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
    return false;
  }
  int ctas = resident[dev].load(std::memory_order_relaxed);
  if (ctas == 0) {
    int sms = 0;
    int bpsm = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kernel, block, smem_bytes) !=
            cudaSuccess) {
      return false;
    }
    ctas = sms * bpsm;
    resident[dev].store(ctas, std::memory_order_relaxed);
  }
  return ctas >= grid;
}

// The resident-CTA caches of the module's three kernels (`fits_cooperative_grid`).
std::atomic<int> small_one_resident[kMaxDevices]{};
std::atomic<int> small_four_resident[kMaxDevices]{};
std::atomic<int> large_resident[kMaxDevices]{};

// What `use_impl` does with the kernel the call selects: the plan entry's host work alone
// (the attribute and the occupancy reads the selection makes), or that work and the launch.
enum class Use { kPlan, kLaunch };

// Checks the call and selects its kernel by its tokens and the device's occupancy, which `U`
// plans or launches.
template <Use U>
int use_impl(hlse_hyper_mixer_call* call, void* stream) {
  call->error[0] = '\0';
  if (call->tokens <= 0) {
    return 0;
  }
  if (call->tokens > kMaxFusedTokens) {
    return refuse(call, "hyper_mixer supports at most 128 tokens");
  }
  if (call->streams == nullptr || call->norm_w == nullptr || call->down_w == nullptr ||
      call->up_w == nullptr || call->norm_buf == nullptr || call->low_buf == nullptr ||
      call->out == nullptr) {
    return refuse(call, "hyper_mixer received a null tensor pointer");
  }
  if (((reinterpret_cast<uintptr_t>(call->streams) |
        reinterpret_cast<uintptr_t>(call->norm_w) |
        reinterpret_cast<uintptr_t>(call->down_w) |
        reinterpret_cast<uintptr_t>(call->up_w) |
        reinterpret_cast<uintptr_t>(call->norm_buf) |
        reinterpret_cast<uintptr_t>(call->low_buf)) &
       31u) != 0u) {
    return refuse(call, "hyper_mixer requires 32-byte aligned buffers");
  }

  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;

  cudaLaunchConfig_t config{};
  config.stream = cs;
  config.attrs = attrs;
  config.numAttrs = 2;

  cudaError_t err = cudaSuccess;
  const int32_t tokens = static_cast<int32_t>(call->tokens);

  if (tokens == 1 &&
      fits_cooperative_grid(
          small_one_resident, hlse_hyper_mixer_small_kernel<1>, kSmallGrid, 128, 0)) {
    if (U == Use::kPlan) {
      return 0;
    }
    config.gridDim = dim3(kSmallGrid);
    config.blockDim = dim3(128);
    config.dynamicSmemBytes = 0;
    err = cudaLaunchKernelEx(
        &config,
        hlse_hyper_mixer_small_kernel<1>,
        static_cast<const __nv_bfloat16*>(call->streams),
        static_cast<const __nv_bfloat16*>(call->norm_w),
        static_cast<const __nv_bfloat16*>(call->down_w),
        static_cast<const __nv_bfloat16*>(call->up_w),
        static_cast<__nv_bfloat16*>(call->norm_buf),
        static_cast<__nv_bfloat16*>(call->low_buf),
        static_cast<__nv_bfloat16*>(call->out),
        tokens,
        call->eps);
  } else if (
      tokens <= 4 &&
      fits_cooperative_grid(
          small_four_resident, hlse_hyper_mixer_small_kernel<4>, kSmallGrid, 128, 0)) {
    if (U == Use::kPlan) {
      return 0;
    }
    config.gridDim = dim3(kSmallGrid);
    config.blockDim = dim3(128);
    config.dynamicSmemBytes = 0;
    err = cudaLaunchKernelEx(
        &config,
        hlse_hyper_mixer_small_kernel<4>,
        static_cast<const __nv_bfloat16*>(call->streams),
        static_cast<const __nv_bfloat16*>(call->norm_w),
        static_cast<const __nv_bfloat16*>(call->down_w),
        static_cast<const __nv_bfloat16*>(call->up_w),
        static_cast<__nv_bfloat16*>(call->norm_buf),
        static_cast<__nv_bfloat16*>(call->low_buf),
        static_cast<__nv_bfloat16*>(call->out),
        tokens,
        call->eps);
  } else {
    if (call->partial_buf == nullptr) {
      return refuse(call, "hyper_mixer requires partial_buf for large cooperative launch");
    }
    const cudaError_t smem_err = ensure_large_smem();
    if (smem_err != cudaSuccess) {
      return refuse(call, cudaGetErrorString(smem_err));
    }
    if (!fits_cooperative_grid(
            large_resident, hlse_hyper_mixer_large_kernel, kLargeGrid, 256, kLargeSmemBytes)) {
      return refuse(call, "hyper_mixer cooperative large grid exceeds device occupancy");
    }
    if (U == Use::kPlan) {
      return 0;
    }
    config.gridDim = dim3(kLargeGrid);
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = kLargeSmemBytes;
    err = cudaLaunchKernelEx(
        &config,
        hlse_hyper_mixer_large_kernel,
        static_cast<const __nv_bfloat16*>(call->streams),
        static_cast<const __nv_bfloat16*>(call->norm_w),
        static_cast<const __nv_bfloat16*>(call->down_w),
        static_cast<const __nv_bfloat16*>(call->up_w),
        static_cast<__nv_bfloat16*>(call->norm_buf),
        static_cast<float*>(call->partial_buf),
        static_cast<__nv_bfloat16*>(call->low_buf),
        static_cast<__nv_bfloat16*>(call->out),
        tokens,
        call->eps);
  }

  if (err != cudaSuccess) {
    return refuse(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int hlse_launch(hlse_hyper_mixer_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return use_impl<Use::kLaunch>(call, stream);
  } catch (const std::exception& e) {
    return refuse(call, e.what());
  } catch (...) {
    return refuse(call, "hyper_mixer threw an unknown exception");
  }
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch of the call does first on the
/// current device, done before any capture of a launch. It makes the selection the launch makes
/// (raising the large kernel's shared memory where the call takes it) and so reads the selected
/// kernels' resident CTAs into their per-device caches, refusing the calls the launch refuses.
/// It runs nothing on the device (`plan->runs` stays 0).
extern "C" int hlse_plan(const hlse_hyper_mixer_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_hyper_mixer_call*>(call);
  try {
    return use_impl<Use::kPlan>(reported, stream);
  } catch (const std::exception& e) {
    return refuse(reported, e.what());
  } catch (...) {
    return refuse(reported, "hyper_mixer's plan threw an unknown exception");
  }
}
