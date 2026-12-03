// SPDX-License-Identifier: Apache-2.0
//
// `all_reduce_gated_residual_norm`'s module: fuses the TP all-reduce of a sublayer's BF16
// partial output (and optional shared-expert BF16 partial output packed as `[branch; shared]`)
// with the gated FP32 residual update, optional BF16 residual capture (for drafter target layers),
// and next-sublayer RMSNorm in one NVSwitch `multimem` PDL kernel.
//
//   branch   = Σ_ranks partial[0 .. rows)
//   if has_shared:
//     shared = Σ_ranks partial[rows .. 2 * rows)
//     branch = bf16_rn(branch + bf16_rn(rms_norm(shared) * shared_weight))
//   b_norm   = rms_norm(branch) * post_weight
//   c        = sigmoid(gate),  k = (gate < 1) ? sqrt(max(0, 1 - c²)) : c * sqrt(2e^-g + e^-2g)
//   residual = c * b_norm + k * residual          (F32, updated in place)
//   if captured != nullptr:
//     captured[r, col] = bf16_rn(residual)        (strided BF16 capture, zero extra launches)
//   next     = bf16_rn(rms_norm(residual) * next_weight)
//
// Symmetric buffer layouts:
//   1. `builtin-kernels/all_reduce_gated_residual_norm` (`Fill::Zero`, `kRegionBytes` = 40 MiB + 384 B,
//      `kLocalBytes` = 768 B):
//        region  [0, 1 MiB)        one-shot slot 0        ping-pong by call sequence number
//                [1 MiB, 2 MiB)    one-shot slot 1
//                [4 MiB, 28 MiB)   two-shot window        whole rows of a chunk (24 MiB)
//                [28 MiB, 40 MiB)  3-ring zero-barrier Lamport one-shot slots (3 x 4 MiB)
//                [40 MiB, +384)    flags (+0 one-shot, +128 two-shot, +256 Lamport init)
//        local   [0, 256)          one-shot state         [0] seq, [8] gpu_done, [16] CTA arrivals
//                [256, 512)        two-shot state         [0] seq, [8] gpu_done, [16] CTA arrivals,
//                                                         [24] exit arrivals (64B-aligned cache lines)
//                [512, 768)        Lamport state          [0] init, [8] seq, [16] arrivals,
//                                                         [24..32] init barrier, [40..56] slot_n_u4[3]
//   2. `builtin-kernels/all_reduce_gated_residual_norm_bt` (`Fill::Bits16(0x8000)`,
//      `kBtRegionBytes` = 108 MiB, `kBtLocalBytes` = 256 B):
//        region  3 x 36 MiB ring slots (`slot = seq % 3`):
//                  [0, 18 MiB)     Stage-1 peer-unicast mailboxes (`NRanks` lanes of `18 MiB / NRanks`)
//                  [18 MiB, 36 MiB) Stage-2 `multimem.st` broadcast reduced sums (up to 18 MiB/call)
//        local   [0, 256)          BT state               [0] seq, [1] exit arrivals
//
// SM100a full-occupancy design (<= 64 regs/thread, 0 dynamic SMEM across ALL paths for 100%
// Blackwell PDL co-residency, 0 register spills):
// - Path 1 (Lamport 1-shot, `NRanks * total_bytes <= 4 MiB`, e.g. BS=1): 1024 threads/CTA (1 CTA/SM),
//   branchless SWAR `-0.0bf16`, early `launch_dependents`, 256-bit `v4.u64` clears, non-blocking poll.
// - Path 2 (Zero-barrier Peer-Unicast BT Two-Shot, `NRanks in {2, 4, 8}`, `total_bytes <= 18 MiB`,
//   covering BS=8/16/32/64 Attn & FFN): 0 global NVSwitch barriers, early `launch_dependents`,
//   256-bit `v4.u64` Stage-1 peer-unicast pushes into `bt_peers`, owner canonical 0..NRanks-1 FP32
//   reduce + `multimem.st` Stage-2 broadcast, pipelined zero-barrier GRN with inline L1/L2-hot clears.
//   With a shared expert, `rows % NRanks == 0` and pairs enough to fill the multiprocessors, each
//   owner adds its token's normalized shared sum into the branch sum before Stage 2
//   (`kCombine`), which then broadcasts one row a token.
// - Path 3/4 (Fallback One-Shot `<= 1 MiB` / Barrier Two-Shot `> 18 MiB` or non-pow2 ranks):
//   unchanged fallback preserving full prefill and arbitrary rank-count coverage.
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
#include <type_traits>

#include "all_reduce_gated_residual_norm.h"
#include "evoserve_pdl.h"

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

// 3-ring zero-barrier peer-unicast BT two-shot layout (`Fill::Bits16(0x8000)`).
constexpr int64_t kBtInBytes = 18LL * kMiB;
constexpr int64_t kBtOutBytes = 18LL * kMiB;
constexpr int64_t kBtSlotBytes = kBtInBytes + kBtOutBytes;  // 36 MiB
constexpr int64_t kBtOutOffsetU4 = kBtInBytes >> 4;
constexpr int64_t kBtRegionBytes = 3LL * kBtSlotBytes;      // 108 MiB
constexpr int64_t kBtLocalBytes = 256;
constexpr uint32_t kNegZero2 = 0x80008000u;

constexpr int kWideThreads = 1024;
constexpr int kWideWarps = kWideThreads / 32;  // 32 warps (1 CTA/SM = 1024 threads/SM)
constexpr int64_t kMaxHidden = 8192;
constexpr int kMaxSms = 256;

// GPU-wide + NVSwitch single-packet barrier (all arriving CTAs participate in `local_arrive`).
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

// Zero-copy Barrier 1: when upstream `o_proj`/`mxfp4_fused_moe` wrote directly into `uc_buf`,
// `griddepcontrol.wait` already guarantees all predecessor writes are GPU-visible in L2.
// CTA 0 immediately advances `local_arrive` and emits `multimem.red.release.sys` without
// waiting for 148-CTA atomic serialization; active Step-2 peers (`1..act-1`) wait on `gpu_done`.
__device__ __forceinline__ void gpu_mc_barrier_cta0(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t target_arrive,
    uint64_t target_flag) {
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) {
      // Advance `local_arrive` before releasing `gpu_done` so Barrier 2's active subset sees
      // the exact monotonic counter value even across mixed copy / zero-copy calls.
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(local_arrive), "l"(target_arrive)
                   : "memory");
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

// Subset Barrier 2: only the `act` CTAs (`0..act-1`) that executed Step 2 arrive on
// `local_arrive` (`6..12` atomics instead of `148+`); all remaining CTAs wait on `gpu_done`
// and perform one `ld.acquire.sys` on `local_flag` to establish visibility of peers' broadcasts.
__device__ __forceinline__ void gpu_mc_barrier_subset(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    int32_t act,
    uint64_t arrive_inc,
    uint64_t target_arrive,
    uint64_t target_flag) {
  if (static_cast<int32_t>(blockIdx.x) < act) {
    gpu_mc_barrier(
        local_arrive, gpu_done, mc_flag, local_flag, nullptr, 0ULL,
        arrive_inc, target_arrive, target_flag);
  } else {
    if (threadIdx.x == 0) {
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
    __syncthreads();
  }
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

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* p) {
  uint32_t a, b, c, d;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(p));
  return make_uint4(a, b, c, d);
}

__device__ __forceinline__ uint4 ld_relaxed_sys_u4(const uint4* p) {
  uint32_t a, b, c, d;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(p));
  return make_uint4(a, b, c, d);
}

__device__ __forceinline__ void st_relaxed_sys_u4(uint4* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_gpu_nz_u4(uint4* p) {
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
               ::"l"(p), "r"(kNegZero2)
               : "memory");
}

__device__ __forceinline__ void st_relaxed_gpu_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_relaxed_gpu_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void multimem_st_u4(uint4* p, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint64_t scrub_neg_zero_u64(uint64_t q) {
  const uint32_t lo = static_cast<uint32_t>(q);
  const uint32_t hi = static_cast<uint32_t>(q >> 32);
  const uint32_t slo = scrub_neg_zero_bf16x2(lo);
  const uint32_t shi = scrub_neg_zero_bf16x2(hi);
  return static_cast<uint64_t>(slo) | (static_cast<uint64_t>(shi) << 32);
}

__device__ __forceinline__ void push_256b_scrubbed(const uint4* src, uint4* dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
               : "l"(src));
  q0 = scrub_neg_zero_u64(q0);
  q1 = scrub_neg_zero_u64(q1);
  q2 = scrub_neg_zero_u64(q2);
  q3 = scrub_neg_zero_u64(q3);
  asm volatile("st.relaxed.sys.global.v4.u64 [%0], {%1,%2,%3,%4};"
               ::"l"(dst), "l"(q0), "l"(q1), "l"(q2), "l"(q3)
               : "memory");
#else
  st_relaxed_sys_u4(dst, scrub_neg_zero_u4(ld_global_cs_u4(src)));
  st_relaxed_sys_u4(dst + 1, scrub_neg_zero_u4(ld_global_cs_u4(src + 1)));
#endif
}

__device__ __forceinline__ void add_bf16x8_to_f32(uint4 packed, float acc[8]) {
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p2[i]);
    acc[2 * i + 0] += f.x;
    acc[2 * i + 1] += f.y;
  }
}

__device__ __forceinline__ uint32_t ld_const_u32_volatile(const void* p) {
  uint32_t a;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(a) : "l"(p));
  return a;
}

// Pins a pre-wait immutable-weight `LDG.E.CONSTANT` load strictly above `griddepcontrol.wait`
// (`ACQBULK`) via a never-taken side-effecting dependency on `never_zero` (`weight_ptr != nullptr`),
// using only 1 temporary register so all 1024-thread paths stay at 0 B spills.
__device__ __forceinline__ void pdl_wait_pin_u32(uint32_t v, const void* never_zero) {
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      ::"r"(v), "l"(reinterpret_cast<uint64_t>(never_zero))
      : "memory");
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 poll_stage2_u4(const uint4* p) {
  uint4 v = ld_relaxed_sys_u4(p);
  while (has_neg_zero_u4(v)) {
    v = ld_relaxed_sys_u4(p);
  }
  return v;
}

// Canonical rank-order `0..NRanks-1` peer poll & FP32 sum (bit-identical across ranks, 0 spills
// at 1024 threads for NRanks=2, 4, 8). For `NRanks == 8`, prefetches all 7 peer lines into L2
// then polls each peer once in canonical order (halving `ld.relaxed.sys` traffic vs 2-pass).
template <int NRanks>
__device__ __forceinline__ uint4 bt_poll_reduce_canonical(
    uint4 x_self,
    const uint4* uc_slot,
    int32_t rank,
    int64_t lane_u4,
    int64_t row_col_off) {
  if constexpr (NRanks <= 4) {
    uint4 peers[NRanks - 1];
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      const int pr = (rank + 1 + i) & (NRanks - 1);
      peers[i] = ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(pr) * lane_u4 + row_col_off);
      if (has_neg_zero_u4(peers[i])) {
        pending |= (1u << i);
      }
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          const int pr = (rank + 1 + i) & (NRanks - 1);
          peers[i] = ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(pr) * lane_u4 + row_col_off);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !has_neg_zero_u4(peers[i])) {
          pending &= ~(1u << i);
        }
      }
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      uint4 v = x_self;
      if (r != rank) {
        const int idx = (r - rank - 1) & (NRanks - 1);
#pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
          if (i == idx) {
            v = peers[i];
          }
        }
      }
      add_bf16x8_to_f32(v, acc);
    }
    return scrub_neg_zero_u4(pack_bf16x8(acc));
  } else {
    // Poll 8 ranks in 2 concurrent 4-rank waves (ranks 0..3 then 4..7): keeps live peer regs at
    // 16 (0 B spills at 1024 thr/CTA), preserves 4-way concurrent NVLink/L2 MLP, halves
    // ld.relaxed.sys traffic vs 2-pass polling, and sums strictly in canonical 0..7 FP32 order.
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int base = 0; base < NRanks; base += 4) {
      uint4 grp[4];
      uint32_t pending = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = base + j;
        if (r == rank) {
          grp[j] = x_self;
        } else {
          grp[j] = ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(r) * lane_u4 + row_col_off);
          if (has_neg_zero_u4(grp[j])) {
            pending |= (1u << j);
          }
        }
      }
      while (pending != 0u) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (pending & (1u << j)) {
            const int r = base + j;
            grp[j] = ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(r) * lane_u4 + row_col_off);
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if ((pending & (1u << j)) && !has_neg_zero_u4(grp[j])) {
            pending &= ~(1u << j);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        add_bf16x8_to_f32(grp[j], acc);
      }
    }
    return scrub_neg_zero_u4(pack_bf16x8(acc));
  }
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

// Vectorized 256-bit (`v4.u64` on sm_100+) or 128-bit (`uint4`) staging copy `dst[0..n_u4) = src`.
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

// Wave-balanced coalesced Step-2 NVSwitch scatter-reduce + broadcast over `[r_base, r_end)`
// executed by `act` active CTAs (`passes = ceil(waves / 48)`, `act = ceil(waves / passes)`):
// guarantees zero tail imbalance across `[288 KiB .. 2.25 MiB]` per-rank shards while keeping
// Step 2 register usage minimal (0 spills across all paths).
template <int kThreads>
__device__ __forceinline__ void twoshot_reduce_broadcast(
    uint32_t* mc_u32,
    int64_t r_base,
    int64_t r_end,
    int32_t bid,
    int32_t tid,
    int32_t act) {
  if (bid >= act) {
    return;
  }
  const int64_t stride = static_cast<int64_t>(act) * kThreads;
  for (int64_t v = r_base + static_cast<int64_t>(bid) * kThreads + tid; v < r_end; v += stride) {
    uint32_t* p = mc_u32 + v * 4;
    uint32_t a, b, c, d;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                 ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d));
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
// `pw_ci[8]` (`post_weight * sigmoid(gate)`) and `ki[8]` (`sqrt(1 - c^2)`), keeping `res[8]` in
// registers straight into `next_row` (zero `residual_row` re-read, optional fused BF16 capture).
// Loads `br_ptr` after `sh_inv` so `br_u4` is not live across the shared-branch reduction (0 spills).
template <bool kShared, bool kMultimem>
__device__ __forceinline__ void grn_row_1024(
    const uint4* br_ptr,
    const uint4* sh_ptr,
    const float pw_ci[8],
    const float ki[8],
    const float* __restrict__ shared_weight,
    float* residual_row,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_row,
    __nv_bfloat16* captured_row,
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
    // Reuse `br[8]` in place for `sh[8]` -> `br[8]` and stream `br_u4` + `shared_weight`
    // pair-by-pair so `kShared=true` stays strictly <= 64 regs with 0 bytes stack spill.
    float sh_ss = 0.0f;
    if (active) {
      const uint4 sh_u4 = kMultimem ? multimem_ld_reduce_u4(sh_ptr) : *sh_ptr;
      unpack_bf16x8(sh_u4, br);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_ss = fmaf(br[i], br[i], sh_ss);
      }
    }
    const float sh_inv =
        rsqrtf(block_reduce_sum<kWideWarps>(sh_ss, s_warp[0], warp, lane) * inv_hidden + eps);
    if (active) {
      const uint4 br_u4 = kMultimem ? multimem_ld_reduce_u4(br_ptr) : *br_ptr;
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&br_u4);
      const float2* sw2 = reinterpret_cast<const float2*>(shared_weight + col);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 bf = __bfloat1622float2(b2[i]);
        const float2 sw = __ldg(sw2 + i);
        const float sh_n0 =
            __bfloat162float(__float2bfloat16_rn((br[2 * i + 0] * sh_inv) * sw.x));
        const float sh_n1 =
            __bfloat162float(__float2bfloat16_rn((br[2 * i + 1] * sh_inv) * sw.y));
        const float b0 = __bfloat162float(__float2bfloat16_rn(bf.x + sh_n0));
        const float b1 = __bfloat162float(__float2bfloat16_rn(bf.y + sh_n1));
        br[2 * i + 0] = b0;
        br[2 * i + 1] = b1;
        br_ss = fmaf(b0, b0, br_ss);
        br_ss = fmaf(b1, b1, br_ss);
      }
    }
  } else {
    if (active) {
      const uint4 br_u4 = kMultimem ? multimem_ld_reduce_u4(br_ptr) : *br_ptr;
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
      res[i] = fmaf(br[i] * br_inv, pw_ci[i], ki[i] * res[i]);
      res_ss = fmaf(res[i], res[i], res_ss);
    }
    store_f32x8(residual_row + col, res);
    if (captured_row != nullptr) {
      *reinterpret_cast<uint4*>(captured_row + col) = pack_bf16x8(res);
    }
  }
  const float res_inv =
      rsqrtf(block_reduce_sum<kWideWarps>(res_ss, s_warp[2], warp, lane) * inv_hidden + eps);
  if (active) {
    float nw[8];
    float out_f[8];
    ldg_f32x8(next_weight + col, nw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_f[i] = res[i] * res_inv * nw[i];
    }
    *reinterpret_cast<uint4*>(next_row + col) = pack_bf16x8(out_f);
  }
}

// Inline single-chunk GRN consumer for Path 2 (Zero-Barrier Peer-Unicast BT Two-Shot): polls
// Stage-2 broadcast rows and clears each consumed entry to `-0.0bf16` while hot in L1/L2.
template <bool kShared>
__device__ __forceinline__ void grn_row_bt_1024(
    uint4* br_stage2_ptr,
    uint4* sh_stage2_ptr,
    const float pw_ci[8],
    const float ki[8],
    const float* __restrict__ shared_weight,
    float* residual_row,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_row,
    __nv_bfloat16* captured_row,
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
    float sh_ss = 0.0f;
    if (active) {
      const uint4 sh_u4 = poll_stage2_u4(sh_stage2_ptr);
      st_relaxed_gpu_nz_u4(sh_stage2_ptr);
      unpack_bf16x8(sh_u4, br);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_ss = fmaf(br[i], br[i], sh_ss);
      }
    }
    const float sh_inv =
        rsqrtf(block_reduce_sum<kWideWarps>(sh_ss, s_warp[0], warp, lane) * inv_hidden + eps);
    if (active) {
      const uint4 br_u4 = poll_stage2_u4(br_stage2_ptr);
      st_relaxed_gpu_nz_u4(br_stage2_ptr);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&br_u4);
      const float2* sw2 = reinterpret_cast<const float2*>(shared_weight + col);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 bf = __bfloat1622float2(b2[i]);
        const float2 sw = __ldg(sw2 + i);
        const float sh_n0 =
            __bfloat162float(__float2bfloat16_rn((br[2 * i + 0] * sh_inv) * sw.x));
        const float sh_n1 =
            __bfloat162float(__float2bfloat16_rn((br[2 * i + 1] * sh_inv) * sw.y));
        const float b0 = __bfloat162float(__float2bfloat16_rn(bf.x + sh_n0));
        const float b1 = __bfloat162float(__float2bfloat16_rn(bf.y + sh_n1));
        br[2 * i + 0] = b0;
        br[2 * i + 1] = b1;
        br_ss = fmaf(b0, b0, br_ss);
        br_ss = fmaf(b1, b1, br_ss);
      }
    }
  } else {
    if (active) {
      const uint4 br_u4 = poll_stage2_u4(br_stage2_ptr);
      st_relaxed_gpu_nz_u4(br_stage2_ptr);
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
      res[i] = fmaf(br[i] * br_inv, pw_ci[i], ki[i] * res[i]);
      res_ss = fmaf(res[i], res[i], res_ss);
    }
    store_f32x8(residual_row + col, res);
    if (captured_row != nullptr) {
      *reinterpret_cast<uint4*>(captured_row + col) = pack_bf16x8(res);
    }
  }
  const float res_inv =
      rsqrtf(block_reduce_sum<kWideWarps>(res_ss, s_warp[2], warp, lane) * inv_hidden + eps);
  if (active) {
    float nw[8];
    float out_f[8];
    ldg_f32x8(next_weight + col, nw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      out_f[i] = res[i] * res_inv * nw[i];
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
    __nv_bfloat16* captured_ptr,
    int64_t captured_row_stride,
    void* uc_lamport_base,
    void* mc_lamport_base,
    uint64_t* mc_init_flag,
    uint64_t* uc_init_flag,
    uint64_t* lstate,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t arrival_stride,
    int32_t skip_publish) {
  // Model parameters, which no kernel of a step writes: read before the wait and through the
  // read-only path.
  EVOSERVE_PDL_CONSTANT(shared_weight);
  EVOSERVE_PDL_CONSTANT(post_weight);
  EVOSERVE_PDL_CONSTANT(gate);
  EVOSERVE_PDL_CONSTANT(next_weight);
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

  if (valid_col && (tid & 3) == 0) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gate + col));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(post_weight + col));
    asm volatile("prefetch.global.L2 [%0];" ::"l"(next_weight + col));
    if constexpr (kShared) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(shared_weight + col));
    }
  }
  const int32_t pin_col = valid_col ? col : 0;
  const uint32_t pw_pin = ld_const_u32_volatile(post_weight + pin_col);
  pdl_wait_pin_u32(pw_pin, post_weight);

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
  const bool need_publish = (skip_publish == 0) || (init_done == 0ULL);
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
    if (need_publish) {
      uint4* dst_mc = mc_slot + rank * kLaneU4 + br_idx;
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   ::"l"(dst_mc), "r"(br_self.x), "r"(br_self.y), "r"(br_self.z), "r"(br_self.w)
                   : "memory");
    }
    if constexpr (kShared) {
      sh_self = scrub_neg_zero_u4(sh_src[br_idx]);
      if (need_publish) {
        uint4* dst_sh = mc_slot + rank * kLaneU4 + sh_lane_idx;
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                     ::"l"(dst_sh), "r"(sh_self.x), "r"(sh_self.y), "r"(sh_self.z), "r"(sh_self.w)
                     : "memory");
      }
    }
  }

  const int32_t rank32 = static_cast<int32_t>(rank);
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
    float sh_ss = 0.0f;
    if (active) {
      unpack_bf16x8(sh_u4, br);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_ss = fmaf(br[i], br[i], sh_ss);
      }
    }
    const float sh_inv =
        rsqrtf(block_reduce_sum<kWideWarps>(sh_ss, s_warp[0], warp, lane) * inv_hidden + eps);
    if (active) {
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&br_u4);
      const float2* sw2 = reinterpret_cast<const float2*>(shared_weight + col);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 bf = __bfloat1622float2(b2[i]);
        const float2 sw = __ldg(sw2 + i);
        const float sh_n0 =
            __bfloat162float(__float2bfloat16_rn((br[2 * i + 0] * sh_inv) * sw.x));
        const float sh_n1 =
            __bfloat162float(__float2bfloat16_rn((br[2 * i + 1] * sh_inv) * sw.y));
        const float b0 = __bfloat162float(__float2bfloat16_rn(bf.x + sh_n0));
        const float b1 = __bfloat162float(__float2bfloat16_rn(bf.y + sh_n1));
        br[2 * i + 0] = b0;
        br[2 * i + 1] = b1;
        br_ss = fmaf(b0, b0, br_ss);
        br_ss = fmaf(b1, b1, br_ss);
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
    load_f32x8(residual_ptr + row_off, res);
    const float4 pw0 = __ldg(reinterpret_cast<const float4*>(post_weight + col));
    const float4 pw1 = __ldg(reinterpret_cast<const float4*>(post_weight + col + 4));
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(gate + col));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(gate + col + 4));
    const float pw[8] = {pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w};
    const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float ci, ki;
      eval_gate_pair(g[i], ci, ki);
      res[i] = fmaf(br[i] * br_inv, pw[i] * ci, ki * res[i]);
      res_ss = fmaf(res[i], res[i], res_ss);
    }
    store_f32x8(residual_ptr + row_off, res);
    if (captured_ptr != nullptr) {
      *reinterpret_cast<uint4*>(
          captured_ptr + static_cast<int64_t>(bid) * captured_row_stride + col) =
          pack_bf16x8(res);
    }
  }

  const float res_inv =
      rsqrtf(block_reduce_sum<kWideWarps>(res_ss, s_warp[2], warp, lane) * inv_hidden + eps);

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

// Path 2: Zero-barrier 3-ring Peer-Unicast BT Two-Shot All-Reduce + GatedResidualNorm.
// Eliminates both global NVSwitch barriers of Path 4, emits early `launch_dependents`, uses
// 256-bit `v4.u64` Stage-1 peer-unicast pushes into `bt_peers` (skipped completely when
// `skip_publish != 0` because the preceding `combine_normed_bt` pushed peer rows directly from
// registers), owner canonical `0..NRanks-1` FP32 reduce + `multimem.st` Stage-2 broadcast, and
// pipelined zero-barrier GRN with inline L1/L2-hot clears.
template <int NRanks, bool kShared, bool kSkipPublish, bool kCombine>
__global__ void __launch_bounds__(kWideThreads, 1) evoserve_ar_grn_bt_twoshot_bf16(
    const void* partial_ptr,
    const float* __restrict__ shared_weight,
    const float* __restrict__ post_weight,
    const float* __restrict__ gate,
    float* residual_ptr,
    const float* __restrict__ next_weight,
    __nv_bfloat16* next_ptr,
    __nv_bfloat16* captured_ptr,
    int64_t captured_row_stride,
    void* bt_unicast,
    void* bt_multicast,
    void* bt_peers,
    uint64_t* bt_lstate,
    int64_t bt_region_bytes,
    int64_t rank,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t split_shift,
    int32_t chunk_shift) {
  // Model parameters, which no kernel of a step writes: read before the wait and through the
  // read-only path.
  EVOSERVE_PDL_CONSTANT(shared_weight);
  EVOSERVE_PDL_CONSTANT(post_weight);
  EVOSERVE_PDL_CONSTANT(gate);
  EVOSERVE_PDL_CONSTANT(next_weight);
  constexpr int kRankShift = (NRanks == 2) ? 1 : (NRanks == 4) ? 2 : 3;
  constexpr int64_t kBtInLaneU4 = (kBtInBytes / NRanks) >> 4;
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
  const int64_t total_rows = kShared ? (2LL * rows) : rows;
  const int64_t owned_rows = (total_rows + NRanks - 1) >> kRankShift;
  const int32_t split_x = 1 << split_shift;
  const int32_t chunk_u4 = 1 << chunk_shift;
  const int32_t rank32 = static_cast<int32_t>(rank);
  const bool valid_col = tid < row_u4;
  const int32_t col = tid << 3;

  // Address-only L2 prefetches + pinned `LDG.E.CONSTANT.128` on `post_weight` before
  // `griddepcontrol.wait` (0 live regs across Stage 1+2, coherent L2).
  if (valid_col && (tid & 3) == 0) {
    if (bid < 8) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gate + col));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(post_weight + col));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(next_weight + col));
      if constexpr (kShared) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(shared_weight + col));
      }
    }
    if (bid < rows) {
      asm volatile("prefetch.global.L2 [%0];" ::"l"(
          residual_ptr + static_cast<int64_t>(bid) * hidden + col));
    }
  }
  const uint32_t pw_pin = ld_const_u32_volatile(post_weight);
  pdl_wait_pin_u32(pw_pin, post_weight);
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(bt_lstate + 0));
  const int slot = static_cast<int>(seq % 3ULL);
  const int64_t slot_off = static_cast<int64_t>(slot) * kBtSlotBytes;

  // Stage 1 + Stage 2 in a lexical block so their registers are dead before Stage 3 GRN.
  //
  // `kCombine`: a boundary with a shared expert whose rows fill whole rank groups (`rows %
  // NRanks == 0`, the host's choice) owns the branch row `t` and the shared row `rows + t` of
  // each token on one rank, `pairs = rows / NRanks` local rows apart. Its owner then reduces
  // both, normalizes the shared sum, adds it into the branch sum exactly as Stage 3 would
  // (`branch = bf16_rn(branch + bf16_rn(rms_norm(shared) * shared_weight))`) and broadcasts that
  // one row, so Stage 2 moves half the bytes and Stage 3 reads one row a token. The host splits
  // the pairs, not the rows, over the CTAs (`launch`).
  static_assert(kShared || !kCombine, "an owner-combined boundary has a shared expert");
  {
    uint4* uc_slot = reinterpret_cast<uint4*>(static_cast<char*>(bt_unicast) + slot_off);
    uint4* mc_stage2 =
        reinterpret_cast<uint4*>(static_cast<char*>(bt_multicast) + slot_off) + kBtOutOffsetU4;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(partial_ptr);
    const int32_t pairs = static_cast<int32_t>(rows >> kRankShift);
    const int64_t bt_ctas = (kCombine ? static_cast<int64_t>(pairs) : owned_rows) << split_shift;
    const int32_t sx = bid & (split_x - 1);
    const int32_t col_base = sx << chunk_shift;
    const int32_t lr_step = static_cast<int32_t>(gridDim.x) >> split_shift;
    const int32_t lr_start = bid >> split_shift;
    const int32_t owned_rows32 = static_cast<int32_t>(owned_rows);
    if (bid < bt_ctas) {
      // Phase 1: Push all `lr` iterations first via 256-bit `v4.u64` peer-unicast stores
      // (compiled out completely when `kSkipPublish` because the producer already pushed peers).
      if constexpr (!kSkipPublish) {
        char* peers_slot = static_cast<char*>(bt_peers) + slot_off;
        const bool aligned_32 =
            ((reinterpret_cast<uintptr_t>(src_u4) & 31u) == 0u) && ((row_u4 & 1) == 0);
        auto push_lr = [&](int32_t lr) {
          if (aligned_32 && chunk_shift >= 1) {
            const int32_t chunk_u8_shift = chunk_shift - 1;
            const int32_t chunk_u8 = 1 << chunk_u8_shift;
            const int32_t total_pushes_u8 = (NRanks - 1) << chunk_u8_shift;
            for (int idx = tid; idx < total_pushes_u8; idx += kWideThreads) {
              const int p_i = idx >> chunk_u8_shift;
              const int col_u4 = col_base + ((idx & (chunk_u8 - 1)) << 1);
              if (col_u4 + 1 < row_u4) {
                const int pr = (rank32 + 1 + p_i) & (NRanks - 1);
                const int64_t tok_p = (static_cast<int64_t>(lr) << kRankShift) |
                                      static_cast<int64_t>(pr);
                if (tok_p < total_rows) {
                  const uint4* sp = src_u4 + tok_p * row_u4 + col_u4;
                  uint4* dst = reinterpret_cast<uint4*>(
                                   peers_slot + static_cast<int64_t>(pr) * bt_region_bytes) +
                               rank * kBtInLaneU4 + static_cast<int64_t>(lr) * row_u4 + col_u4;
                  push_256b_scrubbed(sp, dst);
                }
              }
            }
          } else {
            const int32_t total_pushes = (NRanks - 1) << chunk_shift;
            for (int idx = tid; idx < total_pushes; idx += kWideThreads) {
              const int p_i = idx >> chunk_shift;
              const int col_u4 = col_base + (idx & (chunk_u4 - 1));
              if (col_u4 < row_u4) {
                const int pr = (rank32 + 1 + p_i) & (NRanks - 1);
                const int64_t tok_p = (static_cast<int64_t>(lr) << kRankShift) |
                                      static_cast<int64_t>(pr);
                if (tok_p < total_rows) {
                  const uint4 vp =
                      scrub_neg_zero_u4(ld_global_cs_u4(src_u4 + tok_p * row_u4 + col_u4));
                  uint4* dst = reinterpret_cast<uint4*>(
                                   peers_slot + static_cast<int64_t>(pr) * bt_region_bytes) +
                               rank * kBtInLaneU4 + static_cast<int64_t>(lr) * row_u4 + col_u4;
                  st_relaxed_sys_u4(dst, vp);
                }
              }
            }
          }
        };
        if constexpr (kCombine) {
          // Both local rows of each pair: its shared row first, then its branch row.
          for (int32_t p = lr_start; p < pairs; p += lr_step) {
            push_lr(pairs + p);
            push_lr(p);
          }
        } else {
          for (int32_t lr = lr_start; lr < owned_rows32; lr += lr_step) {
            push_lr(lr);
          }
        }
      }

      // Phase 2: Poll incoming peer lanes, canonical FP32 reduce, `multimem.st` Stage-2 broadcast,
      // and clear consumed Stage-1 slots inline while hot in L1/L2 (zero `__syncthreads()` needed
      // because only `tid` reads and clears this `(lr, col_u4)`).
      const int32_t col_u4 = col_base + tid;
      const bool active = tid < chunk_u4 && col_u4 < row_u4;
      // The local row `lr`'s canonical sum over the ranks, its consumed Stage-1 entries cleared.
      auto reduce_lr = [&](int32_t lr) {
        const int64_t tok_self = (static_cast<int64_t>(lr) << kRankShift) | rank;
        const uint4 x_self =
            scrub_neg_zero_u4(ld_global_cs_u4(src_u4 + tok_self * row_u4 + col_u4));
        const uint4 rf = bt_poll_reduce_canonical<NRanks>(
            x_self, uc_slot, rank32, kBtInLaneU4, static_cast<int64_t>(lr) * row_u4 + col_u4);
#pragma unroll
        for (int i = 0; i < NRanks - 1; ++i) {
          const int pr = (rank32 + 1 + i) & (NRanks - 1);
          st_relaxed_gpu_nz_u4(
              uc_slot + static_cast<int64_t>(pr) * kBtInLaneU4 +
              static_cast<int64_t>(lr) * row_u4 + col_u4);
        }
        return rf;
      };
      if constexpr (kCombine) {
        __shared__ float s_sum[kWideWarps];
        __shared__ float s_total;
        // The `split_x` CTAs of a pair exchange their shares of the shared row's sum of squares
        // through this rank's own Stage-1 lane, which no peer writes: `[pair][split]` words of
        // `(seq << 32) | f32 bits`, the sequence telling this call's words from those an earlier
        // call left in the ring slot and from the buffer's `0x8000` fill.
        uint64_t* sums =
            reinterpret_cast<uint64_t*>(uc_slot + static_cast<int64_t>(rank32) * kBtInLaneU4);
        const uint32_t tag = static_cast<uint32_t>(seq);
        const float inv_hidden = 1.0f / static_cast<float>(hidden);
        for (int32_t p = lr_start; p < pairs; p += lr_step) {
          // The shared row (pushed first by its producer) and its share of the sum of squares,
          // summed over the CTA as Stage 3 sums a whole row: one CTA a row is Stage 3's order.
          // Held packed (4 registers) across the pair's exchange.
          uint4 rs = make_uint4(0u, 0u, 0u, 0u);
          float ss = 0.0f;
          if (active) {
            rs = reduce_lr(pairs + p);
            float sh[8];
            unpack_bf16x8(rs, sh);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              ss = fmaf(sh[i], sh[i], ss);
            }
          }
          float total = block_reduce_sum<kWideWarps>(ss, s_sum, warp, lane);
          if (split_x > 1) {
            if (tid == 0) {
              uint64_t* pair_sums = sums + static_cast<int64_t>(p) * split_x;
              st_relaxed_gpu_u64(
                  pair_sums + sx,
                  (static_cast<uint64_t>(tag) << 32) | __float_as_uint(total));
              // Every CTA of the pair adds the shares in split order: one sum on all of them.
              float sum = 0.0f;
              for (int32_t j = 0; j < split_x; ++j) {
                uint64_t word = ld_relaxed_gpu_u64(pair_sums + j);
                while (static_cast<uint32_t>(word >> 32) != tag) {
                  word = ld_relaxed_gpu_u64(pair_sums + j);
                }
                sum += __uint_as_float(static_cast<uint32_t>(word));
              }
              s_total = sum;
            }
            __syncthreads();
            total = s_total;
          }
          const float sh_inv = rsqrtf(total * inv_hidden + eps);
          if (active) {
            const uint4 rb = reduce_lr(p);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rb);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&rs);
            const float2* sw2 = reinterpret_cast<const float2*>(shared_weight + (col_u4 << 3));
            float fed[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 bf = __bfloat1622float2(b2[i]);
              const float2 sf = __bfloat1622float2(s2[i]);
              const float2 sw = __ldg(sw2 + i);
              const float sh_n0 = __bfloat162float(__float2bfloat16_rn((sf.x * sh_inv) * sw.x));
              const float sh_n1 = __bfloat162float(__float2bfloat16_rn((sf.y * sh_inv) * sw.y));
              fed[2 * i + 0] = __bfloat162float(__float2bfloat16_rn(bf.x + sh_n0));
              fed[2 * i + 1] = __bfloat162float(__float2bfloat16_rn(bf.y + sh_n1));
            }
            const int64_t tok_br = (static_cast<int64_t>(p) << kRankShift) | rank;
            multimem_st_u4(
                mc_stage2 + tok_br * row_u4 + col_u4, scrub_neg_zero_u4(pack_bf16x8(fed)));
          }
          // `s_sum` and `s_total` serve the next pair.
          __syncthreads();
        }
      } else if (active && lr_start < owned_rows32) {
        // When `kShared && kSkipPublish`, iterate `lr` from high to low so shared rows
        // (pre-pushed before routed combine) broadcast first, matching `grn_row_bt_1024<true>`
        // polling `sh_stage2` first.
        auto broadcast_lr = [&](int32_t lr) {
          const int64_t tok_self = (static_cast<int64_t>(lr) << kRankShift) | rank;
          if (tok_self < total_rows) {
            multimem_st_u4(mc_stage2 + tok_self * row_u4 + col_u4, reduce_lr(lr));
          }
        };
        if constexpr (kShared && kSkipPublish) {
          int32_t lr_last = lr_start;
          while (lr_last + lr_step < owned_rows32) {
            lr_last += lr_step;
          }
          for (int32_t lr = lr_last; lr >= lr_start; lr -= lr_step) {
            broadcast_lr(lr);
          }
        } else {
          for (int32_t lr = lr_start; lr < owned_rows32; lr += lr_step) {
            broadcast_lr(lr);
          }
        }
      }
    }
  }
  uint4* uc_stage2 =
      reinterpret_cast<uint4*>(static_cast<char*>(bt_unicast) + slot_off) + kBtOutOffsetU4;

  // Stage 3: Zero-barrier GRN consuming Stage-2 rows as they arrive (with inline Stage-2 clears).
  if (bid < rows) {
    float pw_ci[8];
    float ki[8];
    if (valid_col) {
      float pw[8];
      float g[8];
      ldg_f32x8(post_weight + col, pw);
      ldg_f32x8(gate + col, g);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float ci;
        eval_gate_pair(g[i], ci, ki[i]);
        pw_ci[i] = pw[i] * ci;
      }
    }
    __shared__ float s_warp[3][kWideWarps];
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    for (int64_t r = bid; r < rows; r += gridDim.x) {
      const int64_t br_idx = r * row_u4 + tid;
      const int64_t row_off = r * hidden;
      __nv_bfloat16* cap_row =
          captured_ptr != nullptr ? (captured_ptr + r * captured_row_stride) : nullptr;
      // An owner-combined boundary broadcasts each token's branch row with its shared row added.
      if constexpr (kCombine) {
        grn_row_bt_1024<false>(
            uc_stage2 + br_idx, nullptr, pw_ci, ki, shared_weight, residual_ptr + row_off,
            next_weight, next_ptr + row_off, cap_row, valid_col, col, warp, lane, inv_hidden, eps,
            s_warp);
      } else {
        grn_row_bt_1024<kShared>(
            uc_stage2 + br_idx, uc_stage2 + (rows + r) * row_u4 + tid, pw_ci, ki, shared_weight,
            residual_ptr + row_off, next_weight, next_ptr + row_off, cap_row, valid_col, col,
            warp, lane, inv_hidden, eps, s_warp);
      }
      if (r + gridDim.x < rows) {
        __syncthreads();
      }
    }
  }

  // Retire sequence `bt_lstate[0] = seq + 1` once every CTA has read `seq` and finished self-clean.
  __syncthreads();
  if (tid == 0) {
    uint64_t prev;
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(prev)
                 : "l"(bt_lstate + 1)
                 : "memory");
    if (prev + 1ULL == static_cast<uint64_t>(gridDim.x)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(bt_lstate + 1) : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(bt_lstate + 0), "l"(seq + 1ULL)
                   : "memory");
    }
  }
}

// Path 2: One-shot NVSwitch `multimem.ld_reduce` All-Reduce + GatedResidualNorm (`<= 1 MiB`).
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
    __nv_bfloat16* captured_ptr,
    int64_t captured_row_stride,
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
  // Model parameters, which no kernel of a step writes: read before the wait and through the
  // read-only path.
  EVOSERVE_PDL_CONSTANT(shared_weight);
  EVOSERVE_PDL_CONSTANT(post_weight);
  EVOSERVE_PDL_CONSTANT(gate);
  EVOSERVE_PDL_CONSTANT(next_weight);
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

  float pw_ci[8];
  float ki[8];
  if (valid_col && bid < rows) {
    float pw[8];
    float g[8];
    ldg_f32x8(post_weight + col, pw);
    ldg_f32x8(gate + col, g);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float ci;
      eval_gate_pair(g[i], ci, ki[i]);
      pw_ci[i] = pw[i] * ci;
    }
  }

  __shared__ float s_warp[3][kWideWarps];
  const float inv_hidden = 1.0f / static_cast<float>(hidden);
  for (int64_t r = bid; r < rows; r += gridDim.x) {
    const int64_t row_off = r * hidden;
    __nv_bfloat16* cap_row =
        captured_ptr != nullptr ? (captured_ptr + r * captured_row_stride) : nullptr;
    grn_row_1024<kShared, true>(
        mc_buf + r * row_u4 + tid, mc_buf + (rows + r) * row_u4 + tid, pw_ci, ki, shared_weight,
        residual_ptr + row_off, next_weight, next_ptr + row_off, cap_row, valid_col, col, warp,
        lane, inv_hidden, eps, s_warp);
    if (r + gridDim.x < rows) {
      __syncthreads();
    }
  }

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Path 3: Unified Two-Shot NVSwitch scatter-reduce + all-gather + GatedResidualNorm for all
// payloads > 1 MiB (BS=8/16/32/64/prefill).
// - 1024 threads/CTA across `sms` SMs, 0 dynamic SMEM (100% Blackwell PDL co-residency),
//   <= 64 regs, 0 spills (disjoint register lifetimes between Step 2 and Step 3).
// - Zero-copy CTA-0 immediate Barrier 1 when caller wrote directly into `uc_buf`.
// - Full-duplex ping-pong `pipe2 u2` Step 2 over `act in [6, 12]` active CTAs + `act`-subset
//   Barrier 2.
// - Single-pass Step 3 keeping `pw_ci[8]`, `ki[8]`, and `res[8]` in registers (zero `residual`
//   re-reads) with optional fused BF16 residual capture.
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
    __nv_bfloat16* captured_ptr,
    int64_t captured_row_stride,
    void* uc_buf_ptr,
    void* mc_buf_ptr,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t r_base,
    int64_t r_end,
    int64_t nranks,
    int64_t rows,
    int64_t hidden,
    float eps,
    int32_t arrival_stride,
    int32_t act) {
  // Model parameters, which no kernel of a step writes: read before the wait and through the
  // read-only path.
  EVOSERVE_PDL_CONSTANT(shared_weight);
  EVOSERVE_PDL_CONSTANT(post_weight);
  EVOSERVE_PDL_CONSTANT(gate);
  EVOSERVE_PDL_CONSTANT(next_weight);
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_u4 = static_cast<int32_t>(hidden >> 3);
  const int64_t branch_u4 = rows * static_cast<int64_t>(row_u4);
  const bool valid_col = tid < row_u4;
  const int32_t col = tid << 3;

  // Prefetch static model weights into L2 before `griddepcontrol.wait` with 0 live registers so
  // Step 2 and Step 3 compile with 0 spills and 0 dynamic SMEM.
  if (bid < 8 && valid_col && (tid & 3) == 0) {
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

  const uint4* br_src = reinterpret_cast<const uint4*>(branch_ptr);
  const uint4* sh_src = reinterpret_cast<const uint4*>(shared_ptr);
  uint4* u4 = reinterpret_cast<uint4*>(uc_buf_ptr);
  const bool zero_copy = (br_src == u4) && (!kShared || sh_src == u4 + branch_u4);

  const uint64_t target_arr1 = (seq * 2ULL - 1ULL) * static_cast<uint64_t>(arrival_stride);
  const uint64_t target_flag1 = (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks);

  if (zero_copy) {
    // Only CTAs `0..act-1` participate in Barrier 1 and Step 2; CTAs `act..grid-1` go straight
    // to waiting on Barrier 2's `gpu_done`.
    if (bid < act) {
      gpu_mc_barrier_cta0(
          state_ptr + 16, state_ptr + 8, mc_flag, local_flag, target_arr1, target_flag1);
    }
  } else {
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
    const uint64_t arrive_inc1 =
        (bid == 0)
            ? (static_cast<uint64_t>(arrival_stride - static_cast<int32_t>(gridDim.x)) + 1ULL)
            : 1ULL;
    gpu_mc_barrier(
        state_ptr + 16, state_ptr + 8, mc_flag, local_flag, nullptr, 0ULL,
        arrive_inc1, target_arr1, target_flag1);
  }

  // Step 2: Wave-balanced coalesced NVSwitch scatter-reduce + broadcast by CTAs `0..act-1`.
  twoshot_reduce_broadcast<kWideThreads>(
      reinterpret_cast<uint32_t*>(mc_buf_ptr), r_base, r_end, bid, tid, act);

  // Barrier 2: Only CTAs `0..act-1` arrive; all CTAs release on `gpu_done`.
  const uint64_t arrive_inc2 =
      (bid == 0) ? (static_cast<uint64_t>(arrival_stride - act) + 1ULL) : 1ULL;
  gpu_mc_barrier_subset(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      act,
      arrive_inc2,
      (seq * 2ULL) * static_cast<uint64_t>(arrival_stride),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  // Step 3: Step-2 registers are now dead. Precompute `pw_ci[8]`/`ki[8]` once per CTA and loop
  // over assigned rows with `res[8]` kept in registers (zero `residual` re-reads).
  if (bid < rows) {
    float pw_ci[8];
    float ki[8];
    if (valid_col) {
      float pw[8];
      float g[8];
      ldg_f32x8(post_weight + col, pw);
      ldg_f32x8(gate + col, g);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float ci;
        eval_gate_pair(g[i], ci, ki[i]);
        pw_ci[i] = pw[i] * ci;
      }
    }
    __shared__ float s_warp[3][kWideWarps];
    const float inv_hidden = 1.0f / static_cast<float>(hidden);
    for (int64_t r = bid; r < rows; r += gridDim.x) {
      const int64_t br_idx = r * row_u4 + tid;
      const int64_t row_off = r * hidden;
      __nv_bfloat16* cap_row =
          captured_ptr != nullptr ? (captured_ptr + r * captured_row_stride) : nullptr;
      grn_row_1024<kShared, false>(
          u4 + br_idx, u4 + branch_u4 + br_idx, pw_ci, ki, shared_weight, residual_ptr + row_off,
          next_weight, next_ptr + row_off, cap_row, valid_col, col, warp, lane, inv_hidden, eps,
          s_warp);
      if (r + gridDim.x < rows) {
        __syncthreads();
      }
    }
  }

  // Advance `state_ptr[0] = seq` only after ALL `gridDim.x` CTAs have read `state_ptr[0]` and
  // passed Barrier 2 (so late-launching CTAs never observe an updated `seq`). `state_ptr[24]`
  // starts at 0 and is reset to 0 by the last exiting CTA, keeping `state2` hot-update safe.
  if (tid == 0) {
    uint64_t exit_prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(exit_prev)
                 : "l"(state_ptr + 24)
                 : "memory");
    if (exit_prev + 1ULL == static_cast<uint64_t>(gridDim.x)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(state_ptr + 24) : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(state_ptr + 0), "l"(seq)
                   : "memory");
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

template <typename... Args>
cudaError_t launch_pdl(
    void (*kernel)(Args...),
    int grid,
    int block,
    cudaStream_t stream,
    Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(static_cast<unsigned>(block), 1, 1);
  config.dynamicSmemBytes = 0;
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
  if (call->captured != nullptr) {
    if (!aligned(call->captured) ||
        (call->rows > 1 &&
         (call->captured_row_stride < call->hidden || call->captured_row_stride % 8 != 0))) {
      return refuse(
          call,
          "all_reduce_gated_residual_norm requires 16-byte aligned captured BF16 rows with stride >= hidden");
    }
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

  const auto* shared_w = static_cast<const float*>(call->shared_weight);
  const auto* post_w = static_cast<const float*>(call->post_weight);
  const auto* gate_w = static_cast<const float*>(call->gate);
  auto* res_f32 = static_cast<float*>(call->residual);
  const auto* next_w = static_cast<const float*>(call->next_weight);
  auto* next_bf16 = static_cast<__nv_bfloat16*>(call->next);
  auto* cap_bf16 = static_cast<__nv_bfloat16*>(call->captured);
  const int64_t cap_stride = call->captured_row_stride;
  const char* branch_base = static_cast<const char*>(call->partial);
  const char* shared_base = has_shared ? (branch_base + call->rows * row_bytes_bf16) : nullptr;

  if (call->skip_publish < 0 || call->skip_publish > 2) {
    return refuse(
        call, "all_reduce_gated_residual_norm requires skip_publish in {0, 1, 2}");
  }
  const int32_t skip_publish = static_cast<int32_t>(call->skip_publish);

  // Path 1: Zero-barrier 3-ring Multimem Lamport (covers BS=1 attn & routed FFN on 8 ranks).
  const bool lamport_eligible = (call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
                                call->rows <= sms &&
                                total_bytes * call->ranks <= kLamportSlotBytes;
  if (skip_publish == 1 && !lamport_eligible) {
    return refuse(
        call,
        "all_reduce_gated_residual_norm skip_publish=1 requires an eligible Lamport 1-shot shape");
  }
  if ((skip_publish == 0 || skip_publish == 1) && lamport_eligible) {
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
        kernel, lamport_grid, kWideThreads, stream,
        static_cast<const void*>(branch_base), static_cast<const void*>(shared_base), shared_w,
        post_w, gate_w, res_f32, next_w, next_bf16, cap_bf16, cap_stride, uc_lamport, mc_lamport,
        mc_init_flag, uc_init_flag, lstate, call->rank, call->rows, call->hidden, call->eps,
        static_cast<int32_t>(sms), skip_publish == 1 ? 1 : 0);
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Path 2: Zero-barrier 3-ring Peer-Unicast BT Two-Shot (covers BS=8..64 Attn & FFN up to 18 MiB).
  const int64_t owned_rows = (total_rows + call->ranks - 1) / call->ranks;
  const bool bt_eligible = (call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
                           call->bt_unicast != nullptr &&
                           call->bt_multicast != nullptr &&
                           call->bt_peers != nullptr &&
                           call->bt_local != nullptr &&
                           call->bt_region_bytes >= kBtRegionBytes &&
                           call->bt_local_bytes >= kBtLocalBytes &&
                           total_bytes <= kBtOutBytes &&
                           owned_rows * row_bytes_bf16 <= (kBtInBytes / call->ranks);
  if (skip_publish == 2 && !bt_eligible) {
    return refuse(
        call,
        "all_reduce_gated_residual_norm skip_publish=2 requires an eligible BT two-shot shape and buffer");
  }
  if (bt_eligible) {
    const int32_t row_u4 = static_cast<int32_t>(call->hidden >> 3);
    // The owner-combined boundary (`kCombine`) splits each pair of a token's branch and
    // shared rows over the CTAs, every other boundary each owned row. It halves the Stage-2
    // bytes but runs each pair's two reductions in turn on its CTAs, so it serves only pairs
    // that fill the multiprocessors with at most two CTAs a pair, where the broadcast's bytes
    // bound the call; fewer pairs keep the shorter latency of reducing both rows side by side.
    const int64_t pairs = call->rows / call->ranks;
    const bool combine = has_shared && call->rows % call->ranks == 0 && (pairs << 2) > sms;
    const int64_t units = combine ? pairs : owned_rows;
    int32_t split_shift = 0;
    while (split_shift < 3 && (units << (split_shift + 1)) <= sms &&
           (row_u4 >> (split_shift + 1)) >= 64) {
      ++split_shift;
    }
    const int32_t split_x = 1 << split_shift;
    const int32_t min_chunk = (row_u4 + split_x - 1) / split_x;
    int32_t chunk_shift = 0;
    while ((1 << chunk_shift) < min_chunk) {
      ++chunk_shift;
    }
    int64_t grid_need = units << split_shift;
    if (call->rows > grid_need) {
      grid_need = call->rows;
    }
    const int bt_grid = grid_need < sms ? static_cast<int>(grid_need) : sms;
    const bool bt_skip = (skip_publish == 2);
    // The kernel for the call's ranks, its producer's publish and its boundary.
    auto pick = [&](auto shared, auto skip, auto combined) {
      constexpr bool kS = decltype(shared)::value;
      constexpr bool kP = decltype(skip)::value;
      constexpr bool kC = decltype(combined)::value;
      return call->ranks == 2   ? evoserve_ar_grn_bt_twoshot_bf16<2, kS, kP, kC>
             : call->ranks == 4 ? evoserve_ar_grn_bt_twoshot_bf16<4, kS, kP, kC>
                                : evoserve_ar_grn_bt_twoshot_bf16<8, kS, kP, kC>;
    };
    using Yes = std::true_type;
    using No = std::false_type;
    auto kernel = combine  ? (bt_skip ? pick(Yes{}, Yes{}, Yes{}) : pick(Yes{}, No{}, Yes{}))
                  : has_shared ? (bt_skip ? pick(Yes{}, Yes{}, No{}) : pick(Yes{}, No{}, No{}))
                               : (bt_skip ? pick(No{}, Yes{}, No{}) : pick(No{}, No{}, No{}));
    cudaError_t status = launch_pdl(
        kernel, bt_grid, kWideThreads, stream,
        static_cast<const void*>(branch_base), shared_w, post_w, gate_w, res_f32, next_w,
        next_bf16, cap_bf16, cap_stride, call->bt_unicast, call->bt_multicast, call->bt_peers,
        static_cast<uint64_t*>(call->bt_local), call->bt_region_bytes, call->rank, call->rows,
        call->hidden, call->eps, split_shift, chunk_shift);
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Path 3: One-shot NVSwitch `multimem.ld_reduce` fallback (`total_bytes <= 1 MiB`).
  if (total_bytes <= kSlotBytes) {
    const int oneshot_grid = call->rows < sms ? static_cast<int>(call->rows) : sms;
    auto kernel = has_shared ? evoserve_ar_grn_oneshot_bf16<true>
                             : evoserve_ar_grn_oneshot_bf16<false>;
    cudaError_t status = launch_pdl(
        kernel, oneshot_grid, kWideThreads, stream,
        static_cast<const void*>(branch_base), static_cast<const void*>(shared_base), shared_w,
        post_w, gate_w, res_f32, next_w, next_bf16, cap_bf16, cap_stride, static_cast<void*>(uc),
        static_cast<void*>(uc + kSlotBytes), static_cast<void*>(mc),
        static_cast<void*>(mc + kSlotBytes), mc_flag, uc_flag, state1, call->ranks, call->rows,
        call->hidden, call->eps, static_cast<int32_t>(sms));
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  // Path 3: Unified 0-SMEM Two-Shot NVSwitch scatter-reduce + all-gather + GatedResidualNorm,
  // chunked in whole rows up to 24 MiB. Preserves `arrival_stride = 2 * sms` compatibility with
  // persisted `state2` across zero-restart `effect generation` hot-updates.
  const int arrival_stride = 2 * sms;
  const int64_t per_row_slot_bytes = row_bytes_bf16 * (has_shared ? 2LL : 1LL);
  const int64_t chunk_rows =
      kTwoShotBytes / per_row_slot_bytes > 0 ? kTwoShotBytes / per_row_slot_bytes : 1;
  auto* mc_flag2 = reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(mc_flag) + kTwoShotFlagOffset);
  auto* uc_flag2 = reinterpret_cast<uint64_t*>(reinterpret_cast<char*>(uc_flag) + kTwoShotFlagOffset);
  auto kernel = has_shared ? evoserve_ar_grn_twoshot_w32_bf16<true>
                           : evoserve_ar_grn_twoshot_w32_bf16<false>;
  for (int64_t first = 0; first < call->rows; first += chunk_rows) {
    const int64_t rows = call->rows - first < chunk_rows ? call->rows - first : chunk_rows;
    const int64_t chunk_u4 = rows * (call->hidden >> 3) * (has_shared ? 2LL : 1LL);
    const int64_t r_base = (call->rank * chunk_u4) / call->ranks;
    const int64_t r_end = ((call->rank + 1) * chunk_u4) / call->ranks;
    const int64_t max_len = (chunk_u4 + call->ranks - 1) / call->ranks;
    const int64_t waves = (max_len + kWideThreads - 1) / kWideThreads;
    const int32_t max_act = 48 < sms ? 48 : sms;
    int32_t act = 1;
    if (waves > 0) {
      const int64_t passes = (waves + max_act - 1) / max_act;
      act = static_cast<int32_t>((waves + passes - 1) / passes);
      if (act < 1) {
        act = 1;
      }
      if (act > max_act) {
        act = max_act;
      }
    }
    const void* b_ptr = static_cast<const void*>(branch_base + first * row_bytes_bf16);
    const void* s_ptr =
        has_shared ? static_cast<const void*>(shared_base + first * row_bytes_bf16) : nullptr;
    auto* r_ptr = reinterpret_cast<float*>(reinterpret_cast<char*>(res_f32) + first * row_bytes_f32);
    auto* n_ptr = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<char*>(next_bf16) + first * row_bytes_bf16);
    auto* c_ptr = cap_bf16 != nullptr ? (cap_bf16 + first * cap_stride) : nullptr;
    cudaError_t status = launch_pdl(
        kernel, sms, kWideThreads, stream, b_ptr, s_ptr, shared_w, post_w, gate_w, r_ptr, next_w,
        n_ptr, c_ptr, cap_stride, static_cast<void*>(uc + kTwoShotOffset),
        static_cast<void*>(mc + kTwoShotOffset), mc_flag2, uc_flag2, state2, r_base, r_end,
        call->ranks, rows, call->hidden, call->eps, static_cast<int32_t>(arrival_stride), act);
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
