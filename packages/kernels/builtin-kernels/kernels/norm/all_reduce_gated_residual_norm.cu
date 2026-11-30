// SPDX-License-Identifier: Apache-2.0
//
// `all_reduce_gated_residual_norm`'s module: fuses the TP all-reduce of a sublayer's BF16
// partial output (and optional shared-expert BF16 partial output packed as `[branch; shared]`)
// with the gated FP32 residual update and next-sublayer RMSNorm in one NVSwitch `multimem` PDL
// kernel, eliminating the intermediate reduced-output HBM round-trip and kernel launch boundary.
//
//   branch   = Σ_ranks partial[0 .. rows)
//   if has_shared:
//     shared = Σ_ranks partial[rows .. 2 * rows)
//     branch = bf16_rn(branch + bf16_rn(rms_norm(shared) * shared_weight))
//   b_norm   = rms_norm(branch) * post_weight
//   c        = sigmoid(gate),  k = (gate < 1) ? sqrt(max(0, 1 - c²)) : c * sqrt(2e^-g + e^-2g)
//   residual = c * b_norm + k * residual          (F32, updated in place)
//   next     = bf16_rn(rms_norm(residual) * next_weight)
//
// Symmetric buffer layout (`builtin-kernels/all_reduce_gated_residual_norm`, reserved via
// `collective::symmetric`, zero-filled, `kRegionBytes` = 40 MiB + 384 B, `kLocalBytes` = 768 B):
//
//   region  [0, 1 MiB)        one-shot slot 0        ping-pong by call sequence number
//           [1 MiB, 2 MiB)    one-shot slot 1
//           [4 MiB, 28 MiB)   two-shot window        whole rows of a chunk (24 MiB)
//           [28 MiB, 40 MiB)  3-ring zero-barrier Lamport one-shot slots (3 x 4 MiB)
//           [40 MiB, +384)    flags (+0 one-shot, +128 two-shot, +256 Lamport init)
//   local   [0, 256)          one-shot state         [0] seq, [8] gpu_done, [16] CTA arrivals
//           [256, 512)        two-shot state         [0] seq, [8] gpu_done, [16] CTA arrivals
//           [512, 768)        Lamport state          [0] init, [8] seq, [16] arrivals,
//                                                    [24..32] init barrier, [40..56] slot_n_u4[3]
//
// SM100a full-occupancy design (<= 64 regs/thread, 0 spills on two-shot paths):
// - Path 1 (Lamport, `NRanks * total_bytes <= 4 MiB`, e.g. BS=1): 1024 threads/CTA (1 CTA/SM,
//   0 dynamic SMEM for full Blackwell PDL co-residency), branchless SWAR `-0.0bf16`, fused
//   `v2.u64` `(init_done, seq)` load, 256-bit `v4.u64` ring clears, and non-blocking round-robin
//   peer polling.
// - Path 2 (One-shot, `total_bytes <= 1 MiB`): 1024 threads/CTA (0 dynamic SMEM), 256-bit
//   staging, single NVSwitch barrier, fused `multimem.ld_reduce` + GatedResidualNorm.
// - Path 3a (`rows <= sms`, e.g. BS=8/16): 1024 threads/CTA across all `sms` SMs (0 dynamic SMEM
//   -> full PDL co-residency, 0 spills), register-precomputed gate before `wait`, 256-bit staging
//   (zero-copy skipped when caller wrote directly into `uc_buf`), and all-SM coalesced Step 2.
// - Path 3b (`rows > sms`, e.g. BS=32/64/prefill): 512 threads/CTA × 2 CTAs/SM = 296 concurrent
//   CTAs on GB200, 64 KiB dynamic SMEM gate precomputed before `wait`, 0 spills, 256-bit staging
//   (zero-copy skipped when caller wrote directly into `uc_buf`), all-SM coalesced Step 2, and
//   `row_v[2]` register-cached `sh`/`br`.
//
// PDL safety: every step-produced and collective buffer pointer omits `__restrict__` so `ptxas`
// never emits read-only-cache (`ld.global.nc`) loads or hoists step reads above
// `griddepcontrol.wait`. Only static model parameter weights carry `const float* __restrict__`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "all_reduce_gated_residual_norm.h"

namespace {

constexpr int64_t kMiB = 1024LL * 1024LL;
constexpr int64_t kSlotBytes = 1LL * kMiB;  // Keep <= 1 MiB: 8-rank one-shot amplifies BW 8x above 1 MiB
constexpr int64_t kTwoShotOffset = 4LL * kMiB;
constexpr int64_t kTwoShotBytes = 24LL * kMiB;  // Covers full BS=64 FFN (18 MiB) in one chunk
constexpr int64_t kLamportOffset = 28LL * kMiB;  // Preserved across hot generations
constexpr int64_t kLamportSlotBytes = 4LL * kMiB;
constexpr int64_t kFlagOffset = kLamportOffset + 3LL * kLamportSlotBytes;
constexpr int64_t kTwoShotFlagOffset = 128;
constexpr int64_t kLamportInitFlagOffset = 256;
constexpr int64_t kRegionBytes = kFlagOffset + 384;
constexpr int64_t kStateBytes = 256;
constexpr int64_t kLamportLocalOffset = 2LL * kStateBytes;
constexpr int64_t kLocalBytes = kLamportLocalOffset + kStateBytes;

constexpr int kWideThreads = 1024;
constexpr int kWideWarps = kWideThreads / 32;  // 32 warps (1 CTA/SM = 1024 threads/SM)
constexpr int kDualThreads = 512;
constexpr int kDualWarps = kDualThreads / 32;  // 16 warps (2 CTAs/SM = 1024 threads/SM)
constexpr int64_t kMaxHidden = 8192;
constexpr int kMaxSms = 256;

// GPU-wide + NVSwitch single-packet barrier.
__device__ __forceinline__ void gpu_mc_barrier(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t arrive_inc,
    uint64_t target_arrive,
    uint64_t target_flag) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(prev)
                 : "l"(local_arrive), "l"(arrive_inc)
                 : "memory");
    if (prev + arrive_inc == target_arrive) {
      if (seq_update_ptr != nullptr) {
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                     ::"l"(seq_update_ptr), "l"(new_seq)
                     : "memory");
      }
      asm volatile("multimem.red.release.sys.global.add.u64 [%0], 1;"
                   :
                   : "l"(mc_flag)
                   : "memory");
      uint64_t v = 0;
      do {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(local_flag)
                     : "memory");
      } while (v < target_flag);
      asm volatile("st.release.gpu.global.u64 [%0], %1;"
                   :
                   : "l"(gpu_done), "l"(target_flag)
                   : "memory");
    } else {
      uint64_t d = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                     : "=l"(d)
                     : "l"(gpu_done)
                     : "memory");
      } while (d < target_flag);
      uint64_t sink;
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(sink)
                   : "l"(local_flag)
                   : "memory");
      if (sink == 0xffffffffffffffffULL) {
        *gpu_done = sink;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

template <int kWarps>
__device__ __forceinline__ float block_reduce_sum(float val, float* slot, int warp, int lane) {
  const float w = warp_reduce_sum_f32(val);
  if (lane == 0) {
    slot[warp] = w;
  }
  __syncthreads();
  float total = slot[lane & (kWarps - 1)];
#pragma unroll
  for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  return total;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 packed, float out[8]) {
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p2[i]);
    out[2 * i + 0] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
  uint4 packed;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p2[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
  }
  return packed;
}

__device__ __forceinline__ void ldg_f32x8(const float* __restrict__ ptr, float out[8]) {
  const float4 v0 = __ldg(reinterpret_cast<const float4*>(ptr));
  const float4 v1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
  out[0] = v0.x;
  out[1] = v0.y;
  out[2] = v0.z;
  out[3] = v0.w;
  out[4] = v1.x;
  out[5] = v1.y;
  out[6] = v1.z;
  out[7] = v1.w;
}

__device__ __forceinline__ void load_f32x8(const float* ptr, float out[8]) {
  const float4 v0 = *reinterpret_cast<const float4*>(ptr);
  const float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
  out[0] = v0.x;
  out[1] = v0.y;
  out[2] = v0.z;
  out[3] = v0.w;
  out[4] = v1.x;
  out[5] = v1.y;
  out[6] = v1.z;
  out[7] = v1.w;
}

__device__ __forceinline__ void store_f32x8(float* ptr, const float in[8]) {
  *reinterpret_cast<float4*>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
  *reinterpret_cast<float4*>(ptr + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

// Branchless SWAR `-0.0bf16` (`0x8000`) detection and scrubbing (zero cross-lane borrow).
__device__ __forceinline__ uint32_t neg_zero_mask_u32(uint32_t v) {
  const uint32_t x = v ^ 0x80008000u;
  return (~((x | 0x80008000u) - 0x00010001u)) & (~x) & 0x80008000u;
}

__device__ __forceinline__ uint32_t scrub_neg_zero_bf16x2(uint32_t v) {
  return v ^ neg_zero_mask_u32(v);
}

__device__ __forceinline__ uint4 scrub_neg_zero_u4(uint4 v) {
  return make_uint4(
      scrub_neg_zero_bf16x2(v.x),
      scrub_neg_zero_bf16x2(v.y),
      scrub_neg_zero_bf16x2(v.z),
      scrub_neg_zero_bf16x2(v.w));
}

__device__ __forceinline__ bool has_neg_zero_u4(uint4 v) {
  return (neg_zero_mask_u32(v.x) | neg_zero_mask_u32(v.y) |
          neg_zero_mask_u32(v.z) | neg_zero_mask_u32(v.w)) != 0u;
}

__device__ __forceinline__ uint4 multimem_ld_reduce_u4(const uint4* mc_addr) {
  uint32_t a, b, c, d;
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(mc_addr));
  return make_uint4(a, b, c, d);
}

// Stable single-`expf`, single-`sqrtf` evaluation of `c = sigmoid(g)` and `k = sqrt(1 - c^2)`
// without overflow (g << 0) or cancellation (g >> 0).
__device__ __forceinline__ void eval_gate_pair(float g, float& ci, float& ki) {
  const float abs_g = fabsf(g);
  const float e = expf(-abs_g);
  const float inv = __frcp_rn(1.0f + e);
  ci = (g >= 0.0f) ? inv : (e * inv);
  const float rad = (g >= 0.0f) ? fmaf(e, e, 2.0f * e) : fmaf(2.0f, e, 1.0f);
  ki = inv * sqrtf(rad);
}

__device__ __forceinline__ void eval_gate_coeffs_8(
    const float g[8], float coeff[8], float kept[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    eval_gate_pair(g[i], coeff[i], kept[i]);
  }
}

// Precomputes `s_pw_ci[col..col+7] = post_weight * sigmoid(gate)` and `s_ki[col..col+7]` into
// dynamic shared memory before `griddepcontrol.wait` (static weights only).
__device__ __forceinline__ void precompute_gate_smem_8(
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* s_pw_ci,
    float* s_ki,
    int32_t col) {
  const float4 pw0 = __ldg(reinterpret_cast<const float4*>(post_weight + col));
  const float4 pw1 = __ldg(reinterpret_cast<const float4*>(post_weight + col + 4));
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(gate + col));
  const float4 g1 = __ldg(reinterpret_cast<const float4*>(gate + col + 4));
  const float pw[8] = {pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w};
  const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  float pw_ci[8];
  float ki[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float c_i, k_i;
    eval_gate_pair(g[i], c_i, k_i);
    pw_ci[i] = pw[i] * c_i;
    ki[i] = k_i;
  }
  *reinterpret_cast<float4*>(s_pw_ci + col) = make_float4(pw_ci[0], pw_ci[1], pw_ci[2], pw_ci[3]);
  *reinterpret_cast<float4*>(s_pw_ci + col + 4) =
      make_float4(pw_ci[4], pw_ci[5], pw_ci[6], pw_ci[7]);
  *reinterpret_cast<float4*>(s_ki + col) = make_float4(ki[0], ki[1], ki[2], ki[3]);
  *reinterpret_cast<float4*>(s_ki + col + 4) = make_float4(ki[4], ki[5], ki[6], ki[7]);
}

// Vectorized 256-bit (`v4.u64` on sm_100+) or 128-bit (`uint4`) staging copy `dst[0..n_u4) = src`.
// `kUnroll2 = false` keeps live registers low when `coeff/kept` remain live across staging.
template <int kThreads, bool kUnroll2 = true>
__device__ __forceinline__ void stage_copy_u4(
    uint4* dst, const uint4* src, int64_t n_u4, int32_t bid, int32_t tid, int32_t grid_x) {
  const int64_t stride = static_cast<int64_t>(grid_x) * kThreads;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0u) &&
      ((n_u4 & 1LL) == 0LL)) {
    const int64_t n_u8 = n_u4 >> 1;
    int64_t v = static_cast<int64_t>(bid) * kThreads + tid;
    if constexpr (kUnroll2) {
      for (; v + stride < n_u8; v += 2 * stride) {
        const uint4* s0 = src + (v << 1);
        const uint4* s1 = src + ((v + stride) << 1);
        uint64_t a0, b0, c0, d0, a1, b1, c1, d1;
        asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                     : "=l"(a0), "=l"(b0), "=l"(c0), "=l"(d0)
                     : "l"(s0));
        asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                     : "=l"(a1), "=l"(b1), "=l"(c1), "=l"(d1)
                     : "l"(s1));
        asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                     ::"l"(dst + (v << 1)), "l"(a0), "l"(b0), "l"(c0), "l"(d0)
                     : "memory");
        asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                     ::"l"(dst + ((v + stride) << 1)), "l"(a1), "l"(b1), "l"(c1), "l"(d1)
                     : "memory");
      }
    }
    for (; v < n_u8; v += stride) {
      uint64_t a0, b0, c0, d0;
      asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                   : "=l"(a0), "=l"(b0), "=l"(c0), "=l"(d0)
                   : "l"(src + (v << 1)));
      asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                   ::"l"(dst + (v << 1)), "l"(a0), "l"(b0), "l"(c0), "l"(d0)
                   : "memory");
    }
    return;
  }
#endif
  int64_t v = static_cast<int64_t>(bid) * kThreads + tid;
  if constexpr (kUnroll2) {
    for (; v + stride < n_u4; v += 2 * stride) {
      uint4 x0 = src[v];
      uint4 x1 = src[v + stride];
      dst[v] = x0;
      dst[v + stride] = x1;
    }
  }
  for (; v < n_u4; v += stride) {
    dst[v] = src[v];
  }
}

// All-SM coalesced Step-2 NVSwitch scatter-reduce + broadcast over `[r_base, r_end)`.
// Distributes 32-uint4 (512B, 1-warp) chunks evenly across every CTA in the grid so all SMs
// drive NVSwitch concurrently at BS=8/16/32/64 instead of concentrating work on CTAs 0..N/8.
template <int kThreads, bool kUnroll2 = true>
__device__ __forceinline__ void twoshot_reduce_broadcast(
    uint32_t* mc_u32,
    int64_t r_base,
    int64_t r_end,
    int32_t bid,
    int32_t tid,
    int32_t grid_x) {
  const int64_t r_len = r_end - r_base;
  if (r_len <= 0) {
    return;
  }
  const int64_t per_cta_u4 =
      (((r_len + static_cast<int64_t>(grid_x) - 1) / static_cast<int64_t>(grid_x)) + 31LL) & ~31LL;
  const int64_t c_start = r_base + static_cast<int64_t>(bid) * per_cta_u4;
  if (c_start >= r_end) {
    return;
  }
  const int64_t c_end = (c_start + per_cta_u4 < r_end) ? (c_start + per_cta_u4) : r_end;
  int64_t v = c_start + tid;
  if constexpr (kUnroll2) {
    for (; v + kThreads < c_end; v += 2 * kThreads) {
      uint32_t* p0 = mc_u32 + v * 4;
      uint32_t* p1 = mc_u32 + (v + kThreads) * 4;
      uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                   : "l"(p0));
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                   : "l"(p1));
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   ::"l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   ::"l"(p1), "r"(a1), "r"(b1), "r"(c1), "r"(d1));
    }
  }
  for (; v < c_end; v += kThreads) {
    uint32_t* p0 = mc_u32 + v * 4;
    uint32_t a0, b0, c0, d0;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(p0));
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 ::"l"(p0), "r"(a0), "r"(b0), "r"(c0), "r"(d0));
  }
}

// Clears `[0, clear_n_u4)` of each remote peer lane to `-0.0bf16` via GPU-scope 256-bit stores
// on sm_100+ (halving clear store traffic during NVSwitch flight).
template <int NRanks, int kThreads>
__device__ __forceinline__ void clear_lamport_peers(
    uint4* uc_clear,
    int32_t rank,
    int64_t kLaneU4,
    int64_t clear_n_u4,
    int32_t bid,
    int32_t tid,
    int32_t grid_x) {
  const int64_t cstride = static_cast<int64_t>(grid_x) * kThreads;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t nz64 = 0x8000800080008000ULL;
  const int64_t clear_n_u8 = clear_n_u4 >> 1;
  for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < clear_n_u8; v += cstride) {
#pragma unroll 1
    for (int i = 0; i < NRanks - 1; ++i) {
      const int pr = (rank + 1 + i) & (NRanks - 1);
      uint4* p = uc_clear + static_cast<int64_t>(pr) * kLaneU4 + (v << 1);
      asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                   ::"l"(p), "l"(nz64)
                   : "memory");
    }
  }
  if ((clear_n_u4 & 1LL) != 0LL && bid == 0 && tid == 0) {
    const uint32_t nz = 0x80008000u;
    const int64_t last = clear_n_u4 - 1;
#pragma unroll 1
    for (int i = 0; i < NRanks - 1; ++i) {
      const int pr = (rank + 1 + i) & (NRanks - 1);
      uint4* p = uc_clear + static_cast<int64_t>(pr) * kLaneU4 + last;
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
                   ::"l"(p), "r"(nz)
                   : "memory");
    }
  }
#else
  const uint32_t nz = 0x80008000u;
  for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < clear_n_u4; v += cstride) {
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      const int pr = (rank + 1 + i) & (NRanks - 1);
      uint4* p = uc_clear + static_cast<int64_t>(pr) * kLaneU4 + v;
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
                   ::"l"(p), "r"(nz)
                   : "memory");
    }
  }
#endif
}

// Non-blocking round-robin Lamport peer polling: accumulates each remote rank into `acc[8]`
// as soon as it arrives (never stalls behind a slower peer; 0 spills at 1024 threads, NRanks=8).
template <int NRanks>
__device__ __forceinline__ uint4 poll_and_reduce_lamport_u4(
    uint4 x_self,
    uint4* uc_slot,
    int32_t rank,
    int64_t kLaneU4,
    int64_t idx) {
  float acc[8];
  unpack_bf16x8(x_self, acc);
  uint32_t pending = (1u << (NRanks - 1)) - 1u;
  while (pending != 0u) {
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      if ((pending & (1u << i)) != 0u) {
        const int pr = (rank + 1 + i) & (NRanks - 1);
        const uint4* p = uc_slot + static_cast<int64_t>(pr) * kLaneU4 + idx;
        uint32_t a, b, c, d;
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(p));
        const uint4 v = make_uint4(a, b, c, d);
        if (!has_neg_zero_u4(v)) {
          float pf[8];
          unpack_bf16x8(v, pf);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[j] += pf[j];
          }
          pending &= ~(1u << i);
        }
      }
    }
  }
  return pack_bf16x8(acc);
}

// Inline single-chunk (1024 threads, 1 uint4/thread) gated residual norm using register-resident
// `coeff[8]`/`kept[8]` and `pre_w[8]` (0 dynamic SMEM -> full Blackwell PDL co-residency).
template <bool kShared>
__device__ __forceinline__ void grn_single_row_1024(
    uint4 br_u4,
    uint4 sh_u4,
    const float coeff[8],
    const float kept[8],
    float pre_w[8],
    const float* __restrict__ post_weight,
    float* residual_row,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_row,
    bool active,
    int32_t col,
    int32_t warp,
    int32_t lane,
    float inv_hidden,
    float eps,
    float s_warp[3][kWideWarps]) {
  float br[8];
  float br_ss = 0.0f;
  if constexpr (kShared) {
    float sh[8];
    float sh_ss = 0.0f;
    if (active) {
      unpack_bf16x8(sh_u4, sh);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_ss = fmaf(sh[i], sh[i], sh_ss);
      }
    }
    const float sh_inv =
        rsqrtf(block_reduce_sum<kWideWarps>(sh_ss, s_warp[0], warp, lane) * inv_hidden + eps);
    if (active) {
      unpack_bf16x8(br_u4, br);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sh_norm =
            __bfloat162float(__float2bfloat16_rn((sh[i] * sh_inv) * pre_w[i]));
        br[i] = __bfloat162float(__float2bfloat16_rn(br[i] + sh_norm));
        br_ss = fmaf(br[i], br[i], br_ss);
      }
      ldg_f32x8(post_weight + col, pre_w);
    }
  } else {
    if (active) {
      unpack_bf16x8(br_u4, br);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        br_ss = fmaf(br[i], br[i], br_ss);
      }
    }
  }
  const float br_inv =
      rsqrtf(block_reduce_sum<kWideWarps>(br_ss, s_warp[1], warp, lane) * inv_hidden + eps);
  float res[8];
  float res_ss = 0.0f;
  if (active) {
    load_f32x8(residual_row + col, res);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      res[i] = fmaf(coeff[i], br[i] * br_inv * pre_w[i], kept[i] * res[i]);
      res_ss = fmaf(res[i], res[i], res_ss);
    }
    store_f32x8(residual_row + col, res);
    ldg_f32x8(next_weight + col, pre_w);
  }
  const float res_inv =
      rsqrtf(block_reduce_sum<kWideWarps>(res_ss, s_warp[2], warp, lane) * inv_hidden + eps);
  if (active) {
    float out_f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_f[i] = res[i] * res_inv * pre_w[i];
    }
    *reinterpret_cast<uint4*>(next_row + col) = pack_bf16x8(out_f);
  }
}

}  // namespace

// Path 1: Zero-barrier 3-ring Multimem Lamport All-Reduce + GatedResidualNorm (1024 threads/CTA,
// 1 uint4/thread across hidden <= 8192).
template <int NRanks, bool kShared>
__global__ void __launch_bounds__(kWideThreads, 1) evoserve_ar_grn_lamport_bf16(
    const void* branch_ptr,
    const void* shared_ptr,
    const float* __restrict__ shared_weight,
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* residual_ptr,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_ptr,
    void* uc_lamport_base,
    void* mc_lamport_base,
    uint64_t* mc_init_flag,
    uint64_t* uc_init_flag,
    uint64_t* lstate,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t arrival_stride) {
  constexpr int64_t kLaneU4 = (kLamportSlotBytes / NRanks) >> 4;
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
  const int64_t total_u4 = (kShared ? 2LL * rows : rows) * static_cast<int64_t>(row_u4);
  const bool valid_col = tid < row_u4;
  const int32_t col = tid << 3;
  const bool active = (bid < rows) && valid_col;

  // Prefetch static model weights into L2 before `griddepcontrol.wait` with 0 dynamic SMEM so
  // Lamport stays 100% PDL co-resident with upstream `o_proj`/`mxfp4_fused_moe` and downstream
  // projections at BS=1.
  if (valid_col && (tid & 3) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gate + col));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(post_weight + col));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(next_weight + col));
    if constexpr (kShared) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(shared_weight + col));
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const int64_t br_idx = static_cast<int64_t>(bid) * row_u4 + tid;
  const int64_t sh_lane_idx = (rows + static_cast<int64_t>(bid)) * row_u4 + tid;
  const uint4* br_src = reinterpret_cast<const uint4*>(branch_ptr);
  const uint4* sh_src = reinterpret_cast<const uint4*>(shared_ptr);

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;

  uint64_t init_done, seq;
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];"
               : "=l"(init_done), "=l"(seq)
               : "l"(lstate + 0));
  if (init_done == 0ULL) {
    const int64_t fill_u4 = (3LL * kLamportSlotBytes) >> 4;
    const int64_t fstride = static_cast<int64_t>(gridDim.x) * kWideThreads;
    const uint32_t nz = 0x80008000u;
    uint4* base4 = reinterpret_cast<uint4*>(uc_lamport_base);
    for (int64_t v = static_cast<int64_t>(bid) * kWideThreads + tid; v < fill_u4; v += fstride) {
      uint4* p = base4 + v;
      asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};"
                   ::"l"(p), "r"(nz), "r"(nz), "r"(nz), "r"(nz)
                   : "memory");
    }
    gpu_mc_barrier(
        lstate + 3,
        lstate + 4,
        mc_init_flag,
        uc_init_flag,
        lstate + 0,
        1ULL,
        arrive_inc,
        static_cast<uint64_t>(arrival_stride),
        static_cast<uint64_t>(NRanks));
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  }

  const int slot = static_cast<int>(seq % 3ULL);
  const int clear_slot = (slot == 0) ? 2 : (slot - 1);

  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(mc_lamport_base) + static_cast<int64_t>(slot) * kLamportSlotBytes);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(slot) * kLamportSlotBytes);
  uint4* uc_clear = reinterpret_cast<uint4*>(
      static_cast<char*>(uc_lamport_base) + static_cast<int64_t>(clear_slot) * kLamportSlotBytes);

  uint4 br_self = make_uint4(0u, 0u, 0u, 0u);
  uint4 sh_self = make_uint4(0u, 0u, 0u, 0u);
  if (active) {
    br_self = scrub_neg_zero_u4(br_src[br_idx]);
    uint4* dst_mc = mc_slot + rank * kLaneU4 + br_idx;
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 ::"l"(dst_mc), "r"(br_self.x), "r"(br_self.y), "r"(br_self.z), "r"(br_self.w)
                 : "memory");
    if constexpr (kShared) {
      sh_self = scrub_neg_zero_u4(sh_src[br_idx]);
      uint4* dst_sh = mc_slot + rank * kLaneU4 + sh_lane_idx;
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   ::"l"(dst_sh), "r"(sh_self.x), "r"(sh_self.y), "r"(sh_self.z), "r"(sh_self.w)
                   : "memory");
    }
  }

  const int32_t rank32 = static_cast<int32_t>(rank);

  // Prefetch this row's FP32 residual into L2 and clear `(seq + 2) % 3` local receive lanes
  // via 256-bit GPU-scope stores while peers' NVSwitch writes are in flight.
  const int64_t row_off = static_cast<int64_t>(bid) * hidden + col;
  if (active && (tid & 3) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(residual_ptr + row_off));
  }

  uint64_t clear_n_u4_raw;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_n_u4_raw)
               : "l"(lstate + 5 + clear_slot));
  const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
  if (clear_n_u4 > 0) {
    clear_lamport_peers<NRanks, kWideThreads>(
        uc_clear, rank32, kLaneU4, clear_n_u4, bid, tid, static_cast<int32_t>(gridDim.x));
  }

  __shared__ float s_warp[3][kWideWarps];
  const float inv_hidden = 1.0f / static_cast<float>(hidden);

  uint4 br_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sh_u4 = make_uint4(0u, 0u, 0u, 0u);
  if (active) {
    if constexpr (kShared) {
      sh_u4 = poll_and_reduce_lamport_u4<NRanks>(sh_self, uc_slot, rank32, kLaneU4, sh_lane_idx);
    }
    br_u4 = poll_and_reduce_lamport_u4<NRanks>(br_self, uc_slot, rank32, kLaneU4, br_idx);
  }

  float br[8];
  float br_ss = 0.0f;
  if constexpr (kShared) {
    float sh[8];
    float sh_ss = 0.0f;
    if (active) {
      unpack_bf16x8(sh_u4, sh);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_ss = fmaf(sh[i], sh[i], sh_ss);
      }
    }
    const float sh_inv =
        rsqrtf(block_reduce_sum<kWideWarps>(sh_ss, s_warp[0], warp, lane) * inv_hidden + eps);
    if (active) {
      float sw[8];
      unpack_bf16x8(br_u4, br);
      ldg_f32x8(shared_weight + col, sw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sh_norm =
            __bfloat162float(__float2bfloat16_rn((sh[i] * sh_inv) * sw[i]));
        br[i] = __bfloat162float(__float2bfloat16_rn(br[i] + sh_norm));
        br_ss = fmaf(br[i], br[i], br_ss);
      }
    }
  } else {
    if (active) {
      unpack_bf16x8(br_u4, br);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        br_ss = fmaf(br[i], br[i], br_ss);
      }
    }
  }

  const float br_inv =
      rsqrtf(block_reduce_sum<kWideWarps>(br_ss, s_warp[1], warp, lane) * inv_hidden + eps);

  float res[8];
  float res_ss = 0.0f;
  if (active) {
    float pw[8];
    float g[8];
    float coeff[8];
    float kept[8];
    ldg_f32x8(post_weight + col, pw);
    ldg_f32x8(gate + col, g);
    eval_gate_coeffs_8(g, coeff, kept);
    load_f32x8(residual_ptr + row_off, res);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      res[i] = fmaf(coeff[i], br[i] * br_inv * pw[i], kept[i] * res[i]);
      res_ss = fmaf(res[i], res[i], res_ss);
    }
    store_f32x8(residual_ptr + row_off, res);
  }

  const float res_inv =
      rsqrtf(block_reduce_sum<kWideWarps>(res_ss, s_warp[2], warp, lane) * inv_hidden + eps);

  // Overlap the relaxed arrival atomic with final `next` writes.
  uint64_t arrive_prev = 0ULL;
  if (tid == 0) {
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
  }
  if (active) {
    float nw[8];
    float out_f[8];
    ldg_f32x8(next_weight + col, nw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_f[i] = res[i] * res_inv * nw[i];
    }
    *reinterpret_cast<uint4*>(next_ptr + row_off) = pack_bf16x8(out_f);
  }
  if (tid == 0 &&
      arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(arrival_stride)) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 ::"l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(total_u4))
                 : "memory");
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 ::"l"(lstate + 1), "l"(seq + 1ULL)
                 : "memory");
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Path 2: One-shot NVSwitch `multimem.ld_reduce` All-Reduce + GatedResidualNorm (`<= 2.5 MiB`).
// 1024 threads/CTA with SMEM-precomputed gate coefficients before `griddepcontrol.wait` and
// 256-bit staging copy.
template <bool kShared>
__global__ void __launch_bounds__(kWideThreads, 1) evoserve_ar_grn_oneshot_bf16(
    const void* branch_ptr,
    const void* shared_ptr,
    const float* __restrict__ shared_weight,
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* residual_ptr,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_ptr,
    void* uc_slot0,
    void* uc_slot1,
    void* mc_slot0,
    void* mc_slot1,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t arrival_stride) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
  const int64_t branch_u4 = rows * static_cast<int64_t>(row_u4);
  const bool valid_col = tid < row_u4;
  const int32_t col = tid << 3;

  if (valid_col && (tid & 3) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gate + col));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(post_weight + col));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(next_weight + col));
    if constexpr (kShared) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(shared_weight + col));
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;
  const int slot = static_cast<int>(seq & 1ULL);
  uint4* uc_buf = reinterpret_cast<uint4*>(slot == 0 ? uc_slot0 : uc_slot1);
  const uint4* mc_buf = reinterpret_cast<const uint4*>(slot == 0 ? mc_slot0 : mc_slot1);

  const uint4* br_src = reinterpret_cast<const uint4*>(branch_ptr);
  const uint4* sh_src = reinterpret_cast<const uint4*>(shared_ptr);
  stage_copy_u4<kWideThreads>(uc_buf, br_src, branch_u4, bid, tid, static_cast<int32_t>(gridDim.x));
  if constexpr (kShared) {
    stage_copy_u4<kWideThreads>(
        uc_buf + branch_u4, sh_src, branch_u4, bid, tid, static_cast<int32_t>(gridDim.x));
  }

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;
  gpu_mc_barrier(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      arrive_inc,
      seq * static_cast<uint64_t>(arrival_stride),
      seq * static_cast<uint64_t>(nranks));

  __shared__ float s_warp[3][kWideWarps];
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  for (int64_t r = bid; r < rows; r += gridDim.x) {
    uint4 br_u4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sh_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (valid_col) {
      if constexpr (kShared) {
        sh_u4 = multimem_ld_reduce_u4(mc_buf + (rows + r) * row_u4 + tid);
      }
      br_u4 = multimem_ld_reduce_u4(mc_buf + r * row_u4 + tid);
    }
    float coeff[8];
    float kept[8];
    float row_w[8];
    if (valid_col) {
      float g[8];
      ldg_f32x8(gate + col, g);
      eval_gate_coeffs_8(g, coeff, kept);
      if constexpr (kShared) {
        ldg_f32x8(shared_weight + col, row_w);
      } else {
        ldg_f32x8(post_weight + col, row_w);
      }
    }
    const int64_t row_off = r * hidden;
    grn_single_row_1024<kShared>(
        br_u4, sh_u4, coeff, kept, row_w, post_weight, residual_ptr + row_off, next_weight,
        next_ptr + row_off, valid_col, col, warp, lane, inv_hidden, eps, s_warp);
    if (r + gridDim.x < rows) {
      __syncthreads();
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Path 3a: Two-shot NVSwitch scatter-reduce + all-gather + GatedResidualNorm for `rows <= sms`
// (e.g. BS=16 FFN). Runs 1024 threads/CTA (1 CTA/SM), precomputing static gate coefficients into
// SMEM before `griddepcontrol.wait`, 256-bit staging, and all-SM coalesced Step 2.
template <bool kShared>
__global__ void __launch_bounds__(kWideThreads, 1) evoserve_ar_grn_twoshot_w32_bf16(
    const void* branch_ptr,
    const void* shared_ptr,
    const float* __restrict__ shared_weight,
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* residual_ptr,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_ptr,
    void* uc_buf_ptr,
    void* mc_buf_ptr,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t arrival_stride) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
  const int64_t branch_u4 = rows * static_cast<int64_t>(row_u4);
  const int64_t total_u4 = kShared ? (2LL * branch_u4) : branch_u4;
  const bool valid_col = tid < row_u4;
  const int32_t col = tid << 3;

  // Precompute static gate coefficients & initial norm weight into registers before `wait`
  // with 0 dynamic SMEM (full Blackwell PDL co-residency at BS=8/16).
  float coeff[8];
  float kept[8];
  float pre_w[8];
  if (valid_col && bid < rows) {
    float g[8];
    ldg_f32x8(gate + col, g);
    eval_gate_coeffs_8(g, coeff, kept);
    if constexpr (kShared) {
      ldg_f32x8(shared_weight + col, pre_w);
    } else {
      ldg_f32x8(post_weight + col, pre_w);
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;

  // Step 1: 256-bit vectorized staging (skipped zero-copy when caller wrote directly into `uc_buf`).
  const uint4* br_src = reinterpret_cast<const uint4*>(branch_ptr);
  const uint4* sh_src = reinterpret_cast<const uint4*>(shared_ptr);
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf_ptr);
  if (br_src != u4) {
    stage_copy_u4<kWideThreads, false>(
        u4, br_src, branch_u4, bid, tid, static_cast<int32_t>(gridDim.x));
  }
  if constexpr (kShared) {
    if (sh_src != u4 + branch_u4) {
      stage_copy_u4<kWideThreads, false>(
          u4 + branch_u4, sh_src, branch_u4, bid, tid, static_cast<int32_t>(gridDim.x));
    }
  }

  gpu_mc_barrier(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      arrive_inc,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(arrival_stride),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

  // Step 2: All-SM coalesced NVSwitch scatter-reduce + broadcast of this rank's `1 / nranks` shard.
  const int64_t r_base = (rank * total_u4) / nranks;
  const int64_t r_end = ((rank + 1) * total_u4) / nranks;
  twoshot_reduce_broadcast<kWideThreads, false>(
      reinterpret_cast<uint32_t*>(mc_buf_ptr), r_base, r_end, bid, tid,
      static_cast<int32_t>(gridDim.x));

  gpu_mc_barrier(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      nullptr,
      0,
      arrive_inc,
      (seq * 2ULL) * static_cast<uint64_t>(arrival_stride),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  // Step 3: 1 row per CTA (zero loop), reading directly from L2-hot `uc_buf`.
  if (bid < rows) {
    __shared__ float s_warp[3][kWideWarps];
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    const int64_t br_idx = static_cast<int64_t>(bid) * row_u4 + tid;
    uint4 br_u4 = valid_col ? u4[br_idx] : make_uint4(0u, 0u, 0u, 0u);
    uint4 sh_u4 = (kShared && valid_col) ? u4[branch_u4 + br_idx] : make_uint4(0u, 0u, 0u, 0u);
    const int64_t row_off = static_cast<int64_t>(bid) * hidden;
    grn_single_row_1024<kShared>(
        br_u4, sh_u4, coeff, kept, pre_w, post_weight, residual_ptr + row_off, next_weight,
        next_ptr + row_off, valid_col, col, warp, lane, inv_hidden, eps, s_warp);
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Path 3b: Two-shot NVSwitch scatter-reduce + all-gather + GatedResidualNorm for `rows > sms`
// (BS=32, BS=64, prefill). 512 threads/CTA × 2 CTAs/SM = 296 concurrent CTAs on 148-SM GB200,
// 64 KiB SMEM/CTA, <= 64 regs, 0 spills, zero-copy Step-1 skip when caller writes into `uc_buf`.
template <bool kShared>
__global__ void __launch_bounds__(kDualThreads, 2) evoserve_ar_grn_twoshot_w16c2_bf16(
    const void* branch_ptr,
    const void* shared_ptr,
    const float* __restrict__ shared_weight,
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* residual_ptr,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_ptr,
    void* uc_buf_ptr,
    void* mc_buf_ptr,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t arrival_stride) {
  extern __shared__ float dyn_smem[];
  float* s_pw_ci = dyn_smem;
  float* s_ki = dyn_smem + hidden;

  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
  const int64_t branch_u4 = rows * static_cast<int64_t>(row_u4);
  const int64_t total_u4 = kShared ? (2LL * branch_u4) : branch_u4;

#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int32_t col_u4 = tid + c * kDualThreads;
    if (col_u4 < row_u4) {
      const int32_t col = col_u4 << 3;
      precompute_gate_smem_8(post_weight, gate, s_pw_ci, s_ki, col);
      if ((tid & 3) == 0) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(next_weight + col));
        if constexpr (kShared) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(shared_weight + col));
        }
      }
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
                 : 1ULL;

  // Step 1: 256-bit vectorized staging (skipped zero-copy when caller wrote directly into `uc_buf`).
  const uint4* br_src = reinterpret_cast<const uint4*>(branch_ptr);
  const uint4* sh_src = reinterpret_cast<const uint4*>(shared_ptr);
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf_ptr);
  if (br_src != u4) {
    stage_copy_u4<kDualThreads>(u4, br_src, branch_u4, bid, tid, static_cast<int32_t>(gridDim.x));
  }
  if constexpr (kShared) {
    if (sh_src != u4 + branch_u4) {
      stage_copy_u4<kDualThreads>(
          u4 + branch_u4, sh_src, branch_u4, bid, tid, static_cast<int32_t>(gridDim.x));
    }
  }

  gpu_mc_barrier(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      arrive_inc,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(arrival_stride),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

  // Step 2: All-SM coalesced NVSwitch scatter-reduce + broadcast of this rank's `1 / nranks` shard.
  const int64_t r_base = (rank * total_u4) / nranks;
  const int64_t r_end = ((rank + 1) * total_u4) / nranks;
  twoshot_reduce_broadcast<kDualThreads>(
      reinterpret_cast<uint32_t*>(mc_buf_ptr), r_base, r_end, bid, tid,
      static_cast<int32_t>(gridDim.x));

  gpu_mc_barrier(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      nullptr,
      0,
      arrive_inc,
      (seq * 2ULL) * static_cast<uint64_t>(arrival_stride),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  // Step 3: Zero-spill gated residual norm reading precomputed `s_pw_ci`/`s_ki` from SMEM and
  // caching `sh`/`br` in `uint4 row_v[2]` (8 regs) to eliminate duplicate `uc_buf` reads.
  __shared__ float s_warp[3][kDualWarps];
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  for (int64_t r = bid; r < rows; r += gridDim.x) {
    const int64_t br_base = r * row_u4;
    const int64_t sh_base = branch_u4 + br_base;
    const int64_t row_off = r * hidden;

    uint4 row_v[2];
    float br_ss = 0.0f;
    if constexpr (kShared) {
      float sh_ss = 0.0f;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int32_t col_u4 = tid + c * kDualThreads;
        if (col_u4 < row_u4) {
          row_v[c] = u4[sh_base + col_u4];
          float sh[8];
          unpack_bf16x8(row_v[c], sh);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            sh_ss = fmaf(sh[i], sh[i], sh_ss);
          }
        }
      }
      const float sh_inv =
          rsqrtf(block_reduce_sum<kDualWarps>(sh_ss, s_warp[0], warp, lane) * inv_hidden + eps);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int32_t col_u4 = tid + c * kDualThreads;
        if (col_u4 < row_u4) {
          const int32_t col = col_u4 << 3;
          float sh[8];
          float br[8];
          unpack_bf16x8(row_v[c], sh);
          unpack_bf16x8(u4[br_base + col_u4], br);
          const float4 sw0 = __ldg(reinterpret_cast<const float4*>(shared_weight + col));
          const float4 sw1 = __ldg(reinterpret_cast<const float4*>(shared_weight + col + 4));
          const float sw[8] = {sw0.x, sw0.y, sw0.z, sw0.w, sw1.x, sw1.y, sw1.z, sw1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float sh_norm =
                __bfloat162float(__float2bfloat16_rn((sh[i] * sh_inv) * sw[i]));
            br[i] = __bfloat162float(__float2bfloat16_rn(br[i] + sh_norm));
            br_ss = fmaf(br[i], br[i], br_ss);
          }
          row_v[c] = pack_bf16x8(br);
        }
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int32_t col_u4 = tid + c * kDualThreads;
        if (col_u4 < row_u4) {
          row_v[c] = u4[br_base + col_u4];
          float br[8];
          unpack_bf16x8(row_v[c], br);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            br_ss = fmaf(br[i], br[i], br_ss);
          }
        }
      }
    }

    const float br_inv =
        rsqrtf(block_reduce_sum<kDualWarps>(br_ss, s_warp[1], warp, lane) * inv_hidden + eps);

    float res_ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int32_t col_u4 = tid + c * kDualThreads;
      if (col_u4 < row_u4) {
        const int32_t col = col_u4 << 3;
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&row_v[c]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int32_t hc = col + h * 4;
          const float2 bf0 = __bfloat1622float2(b2[h * 2 + 0]);
          const float2 bf1 = __bfloat1622float2(b2[h * 2 + 1]);
          const float4 pwc4 = *reinterpret_cast<const float4*>(s_pw_ci + hc);
          const float4 ki4 = *reinterpret_cast<const float4*>(s_ki + hc);
          const float4 r4 = *reinterpret_cast<const float4*>(residual_ptr + row_off + hc);
          const float rv0 = fmaf(bf0.x * br_inv, pwc4.x, ki4.x * r4.x);
          const float rv1 = fmaf(bf0.y * br_inv, pwc4.y, ki4.y * r4.y);
          const float rv2 = fmaf(bf1.x * br_inv, pwc4.z, ki4.z * r4.z);
          const float rv3 = fmaf(bf1.y * br_inv, pwc4.w, ki4.w * r4.w);
          res_ss = fmaf(rv0, rv0, res_ss);
          res_ss = fmaf(rv1, rv1, res_ss);
          res_ss = fmaf(rv2, rv2, res_ss);
          res_ss = fmaf(rv3, rv3, res_ss);
          *reinterpret_cast<float4*>(residual_ptr + row_off + hc) =
              make_float4(rv0, rv1, rv2, rv3);
        }
      }
    }

    const float res_inv =
        rsqrtf(block_reduce_sum<kDualWarps>(res_ss, s_warp[2], warp, lane) * inv_hidden + eps);

#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int32_t col_u4 = tid + c * kDualThreads;
      if (col_u4 < row_u4) {
        const int32_t col = col_u4 << 3;
        float r_val[8];
        float nw[8];
        float out_f[8];
        load_f32x8(residual_ptr + row_off + col, r_val);
        ldg_f32x8(next_weight + col, nw);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_f[i] = r_val[i] * res_inv * nw[i];
        }
        *reinterpret_cast<uint4*>(next_ptr + row_off + col) = pack_bf16x8(out_f);
      }
    }
    if (r + gridDim.x < rows) {
      __syncthreads();
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

namespace {

int32_t refuse(evoserve_all_reduce_gated_residual_norm_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

bool aligned(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; }

int sms_count() {
  static std::atomic<int> counts[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return 0;
  }
  int cached = counts[device].load(std::memory_order_relaxed);
  if (cached == 0) {
    int multiprocessors = 0;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) !=
        cudaSuccess) {
      return 0;
    }
    cached = multiprocessors < kMaxSms ? multiprocessors : kMaxSms;
    counts[device].store(cached, std::memory_order_relaxed);
  }
  return cached;
}

// Configures 64 KiB max dynamic SMEM once per device for every kernel entry point before
// graph capture; subsequent calls hit the per-device atomic flag with zero overhead.
cudaError_t ensure_all_dynamic_smem() {
  static constexpr int kMaxDynSmem = static_cast<int>(2 * kMaxHidden * sizeof(float));
  static std::atomic<bool> configured[64]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
    return cudaErrorInvalidDevice;
  }
  if (configured[device].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  const void* kernels[] = {
      reinterpret_cast<const void*>(evoserve_ar_grn_twoshot_w16c2_bf16<false>),
      reinterpret_cast<const void*>(evoserve_ar_grn_twoshot_w16c2_bf16<true>),
  };
  for (const void* fn : kernels) {
    cudaError_t err =
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxDynSmem);
    if (err != cudaSuccess) {
      return err;
    }
  }
  configured[device].store(true, std::memory_order_release);
  return cudaSuccess;
}

template <typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Args...),
    int grid,
    int block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    Args... args) {
  if (dynamic_smem_bytes > 48 * 1024) {
    cudaError_t attr_err = ensure_all_dynamic_smem();
    if (attr_err != cudaSuccess) {
      return attr_err;
    }
  }
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(static_cast<unsigned>(block), 1, 1);
  config.dynamicSmemBytes = dynamic_smem_bytes;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t launch(evoserve_all_reduce_gated_residual_norm_call* call, cudaStream_t stream) {
  if (call->rows <= 0) {
    return 0;
  }
  if (call->hidden <= 0 || call->hidden > kMaxHidden || call->hidden % 8 != 0) {
    return refuse(
        call,
        "all_reduce_gated_residual_norm requires rows of a multiple of 8 BF16 features, up to 8192");
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(
        call,
        "all_reduce_gated_residual_norm requires 40 MiB + 384 B symmetric region and 768 B local state");
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "all_reduce_gated_residual_norm requires two or more ranks");
  }
  const bool has_shared = call->has_shared != 0;
  if (!aligned(call->partial) || !aligned(call->post_weight) || !aligned(call->gate) ||
      !aligned(call->residual) || !aligned(call->next_weight) || !aligned(call->next) ||
      (has_shared && !aligned(call->shared_weight))) {
    return refuse(call, "all_reduce_gated_residual_norm requires 16-byte aligned operands");
  }
  const int sms = sms_count();
  if (sms <= 0) {
    return refuse(call, "all_reduce_gated_residual_norm cannot query device multiprocessors");
  }

  char* uc = static_cast<char*>(call->unicast);
  char* mc = static_cast<char*>(call->multicast);
  char* local = static_cast<char*>(call->local);
  auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagOffset);
  auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagOffset);
  auto* state1 = reinterpret_cast<uint64_t*>(local);
  auto* state2 = reinterpret_cast<uint64_t*>(local + kStateBytes);

  const int64_t row_bytes_bf16 = call->hidden * 2;
  const int64_t row_bytes_f32 = call->hidden * 4;
  const int64_t total_rows = has_shared ? (2LL * call->rows) : call->rows;
  const int64_t total_bytes = total_rows * row_bytes_bf16;
  const size_t gate_smem_bytes = static_cast<size_t>(2LL * call->hidden * 4LL);

  const auto* shared_w = static_cast<const float*>(call->shared_weight);
  const auto* post_w = static_cast<const float*>(call->post_weight);
  const auto* gate_w = static_cast<const float*>(call->gate);
  auto* res_f32 = static_cast<float*>(call->residual);
  const auto* next_w = static_cast<const float*>(call->next_weight);
  auto* next_bf16 = static_cast<__nv_bfloat16*>(call->next);
  const char* branch_base = static_cast<const char*>(call->partial);
  const char* shared_base = has_shared ? (branch_base + call->rows * row_bytes_bf16) : nullptr;

  // Path 1: Zero-barrier 3-ring Multimem Lamport (covers BS=1 attn & routed FFN on 8 ranks;
  // 0 dynamic SMEM for full Blackwell PDL co-residency).
  if ((call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
      call->rows <= sms &&
      total_bytes * call->ranks <= kLamportSlotBytes) {
    const int lamport_grid = static_cast<int>(call->rows);
    void* uc_lamport = static_cast<void*>(uc + kLamportOffset);
    void* mc_lamport = static_cast<void*>(mc + kLamportOffset);
    auto* mc_init_flag = reinterpret_cast<uint64_t*>(mc + kFlagOffset + kLamportInitFlagOffset);
    auto* uc_init_flag = reinterpret_cast<uint64_t*>(uc + kFlagOffset + kLamportInitFlagOffset);
    auto* lstate = reinterpret_cast<uint64_t*>(local + kLamportLocalOffset);
    auto kernel = has_shared
                      ? (call->ranks == 2
                             ? evoserve_ar_grn_lamport_bf16<2, true>
                             : (call->ranks == 4 ? evoserve_ar_grn_lamport_bf16<4, true>
                                                 : evoserve_ar_grn_lamport_bf16<8, true>))
                      : (call->ranks == 2
                             ? evoserve_ar_grn_lamport_bf16<2, false>
                             : (call->ranks == 4 ? evoserve_ar_grn_lamport_bf16<4, false>
                                                 : evoserve_ar_grn_lamport_bf16<8, false>));
    cudaError_t status = launch_pdl(
        kernel, lamport_grid, kWideThreads, 0, stream,
        static_cast<const void*>(branch_base), static_cast<const void*>(shared_base), shared_w,
        post_w, gate_w, res_f32, next_w, next_bf16, uc_lamport, mc_lamport, mc_init_flag,
        uc_init_flag, lstate, call->rank, call->rows, call->hidden, call->eps,
        static_cast<int32_t>(sms));
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Path 2: One-shot NVSwitch `multimem.ld_reduce` (`total_bytes <= 1 MiB`, 0 dynamic SMEM).
  if (total_bytes <= kSlotBytes) {
    const int oneshot_grid = call->rows < sms ? static_cast<int>(call->rows) : sms;
    auto kernel = has_shared ? evoserve_ar_grn_oneshot_bf16<true>
                             : evoserve_ar_grn_oneshot_bf16<false>;
    cudaError_t status = launch_pdl(
        kernel, oneshot_grid, kWideThreads, 0, stream,
        static_cast<const void*>(branch_base), static_cast<const void*>(shared_base), shared_w,
        post_w, gate_w, res_f32, next_w, next_bf16, static_cast<void*>(uc),
        static_cast<void*>(uc + kSlotBytes), static_cast<void*>(mc),
        static_cast<void*>(mc + kSlotBytes), mc_flag, uc_flag, state1, call->ranks, call->rows,
        call->hidden, call->eps, static_cast<int32_t>(sms));
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Path 3: Two-shot NVSwitch scatter-reduce + all-gather, chunked in whole rows up to 24 MiB.
  // Path 3a (`rows <= sms`: BS=8/16) keeps 0 dynamic SMEM for full PDL co-residency; Path 3b
  // (`rows > sms`: BS=32/64/prefill) precomputes SMEM gate tables before `wait` (0 spills).
  const int max_two_ctas = 2 * sms;
  const int64_t per_row_slot_bytes = row_bytes_bf16 * (has_shared ? 2LL : 1LL);
  const int64_t chunk_rows =
      kTwoShotBytes / per_row_slot_bytes > 0 ? kTwoShotBytes / per_row_slot_bytes : 1;
  auto* mc_flag2 = reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(mc_flag) + kTwoShotFlagOffset);
  auto* uc_flag2 = reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(uc_flag) + kTwoShotFlagOffset);
  for (int64_t first = 0; first < call->rows; first += chunk_rows) {
    const int64_t rows = call->rows - first < chunk_rows ? call->rows - first : chunk_rows;
    const void* b_ptr = static_cast<const void*>(branch_base + first * row_bytes_bf16);
    const void* s_ptr =
        has_shared ? static_cast<const void*>(shared_base + first * row_bytes_bf16) : nullptr;
    auto* r_ptr = reinterpret_cast<float*>(reinterpret_cast<char*>(res_f32) + first * row_bytes_f32);
    auto* n_ptr = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<char*>(next_bf16) + first * row_bytes_bf16);
    cudaError_t status;
    if (rows <= sms) {
      // Launch across all `sms` SMs so Step 1 staging and Step 2 NVSwitch reduce-broadcast run at
      // full bandwidth even when `rows < sms` (e.g. BS=8 `rows=72`), while CTAs >= rows exit right
      // after barrier 2, releasing half the GPU early for downstream PDL kernels.
      const int w32_grid = sms;
      auto kernel = has_shared ? evoserve_ar_grn_twoshot_w32_bf16<true>
                               : evoserve_ar_grn_twoshot_w32_bf16<false>;
      status = launch_pdl(
          kernel, w32_grid, kWideThreads, 0, stream, b_ptr, s_ptr, shared_w, post_w,
          gate_w, r_ptr, next_w, n_ptr, static_cast<void*>(uc + kTwoShotOffset),
          static_cast<void*>(mc + kTwoShotOffset), mc_flag2, uc_flag2, state2, call->rank,
          call->ranks, rows, call->hidden, call->eps, static_cast<int32_t>(max_two_ctas));
    } else {
      const int two_grid = rows < max_two_ctas ? static_cast<int>(rows) : max_two_ctas;
      auto kernel = has_shared ? evoserve_ar_grn_twoshot_w16c2_bf16<true>
                               : evoserve_ar_grn_twoshot_w16c2_bf16<false>;
      status = launch_pdl(
          kernel, two_grid, kDualThreads, gate_smem_bytes, stream, b_ptr, s_ptr, shared_w, post_w,
          gate_w, r_ptr, next_w, n_ptr, static_cast<void*>(uc + kTwoShotOffset),
          static_cast<void*>(mc + kTwoShotOffset), mc_flag2, uc_flag2, state2, call->rank,
          call->ranks, rows, call->hidden, call->eps, static_cast<int32_t>(max_two_ctas));
    }
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t evoserve_launch(
    evoserve_all_reduce_gated_residual_norm_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch(call, static_cast<cudaStream_t>(stream));
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "all_reduce_gated_residual_norm's launch failed without stating why");
  }
}
