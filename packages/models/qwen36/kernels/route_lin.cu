// SPDX-License-Identifier: Apache-2.0
//
// Fused `out_proj` + algebraic `route_lin` + `shared_gu` linear projection with direct 3-ring
// zero-barrier Lamport NVSwitch publish & RMSNorm epilogue for Qwen3.6-35B-A3B TP4 (`tokens <= 128`).
//
// Algebraic identity (post-attention / post-GDN TP4 residual + centred RMSNorm + MoE input):
//   Unfused (3 launches/layer):
//     1. out_r      = z_r @ W_out_r^T                            [T, 2048] BF16 (direct publish)
//     2. h1, x_norm = all_reduce_add_rms_norm(out_r, h0, w_norm) [T, 2048] BF16
//     3. combined   = x_norm @ W_fused_in^T                      [T,  520] BF16
//   Fused (2 launches/layer, ZERO `fused_in` GEMM launch, 1x weight read across T=1..16):
//     Load-time pre-fold (FP32 -> BF16, once per layer per rank):
//       W_lin = [router (256) | sg_pad (8) | shared_gu_r0..r3 (4 * 256)]   [1288, 2048]
//       A     = W_lin * diag(1 + w_norm)                                   [1288, 2048]
//       B_r   = A @ W_out_r^T                                              [1288, 1024]
//       C_r   = A[:, 512*r : 512*(r+1)]                                    [1288,  512]
//       W_rlin_r = [B_r | C_r]                                             [1288, 1536]
//     Step-time (2 kernels, direct Lamport publish, 0 extra barriers):
//       1. `hlse_oproj_rlin_publish_bf16` (grid `(256 + 161, 1, 1)` = `(417, 1, 1)`, 256 thr):
//          Uses Tensor Core `mma.sync.aligned.m16n8k16` (8 rows/CTA, 8 warps split K) so all
//          `T = 1..16` tokens share ONE weight load with exact `m=1..16` 0-ULP bit invariance.
//          CTAs 0..255 compute `out_r` (`K=1024`, 2 chunks/warp, 100% preloaded before ACQBULK)
//          and publish BF16 via `multimem.st.v4.bf16x2`. CTAs 256..288 compute `router+sg` (33
//          CTAs) and publish FP32 via `multimem.st.v4.f32`. CTAs 289..416 compute each peer rank
//          `q`'s `shared_gu` (32 CTAs/rank) and publish FP32 via peer-unicast `st` to `peers[q]`.
//          Publishing `rlin` partials in FP32 avoids 7-bit BF16 rounding before the 4-rank sum
//          and `1 / RMS` division (algebraically `sum_r p_r` can cancel across ranks before scaling).
//       2. `hlse_lamport_ar_norm_rlin_bf16` (grid `(T, 1, 1)`, 384 thr = 12 warps):
//          Single-phase pipelined parallel polling (warps 0..7 poll BF16 `out_proj`, warps 8..10
//          concurrently poll FP32 `router+sg+own_shared_gu`, 1 single `__syncthreads()`!), updates
//          `residual`, writes normalized `out_norm [T, 2048]` and `combined [T, 520]`, clears
//          `(seq + 2) % 3` in unicast L2, and releases `griddepcontrol.launch_dependents`.
//          With the MoE block's routes to write, warp 8, which holds the token's 256 router
//          logits exactly as `combined` stores them, also chooses the token's routes
//          (`route_select.cuh`), so no router launch follows the kernel.
//
// Symmetric buffer layout (`qwen36/route_lin_ar_norm_f32_t128`, `Fill::Bits32(0x8000_8000)`):
//   - 3 ring slots x 4 rank lanes x 49408 uint4 (772 KiB/lane) = 9.05 MiB.
//   - Per token inside a rank lane: 386 uint4 = 256 (`out_proj` BF16) + 66 (`router+sg` FP32)
//     + 64 (`own_shared_gu` FP32). Already even for 256-bit v4.u64 clear. Max 128 tokens ->
//     128 * 386 = 49408 uint4/lane.
//   - Sentinel `0x8000_8000` serves both BF16 (`-0.0bf16` in both halfwords) and FP32 (subnormal
//     `-4.59177e-41f`), allowing one uniform fill and clear loop across the whole token record.
//   - Local state (`256 B`, zeroed):
//     `lstate[0]` = `seq`, `lstate[1]` = `arrive`, `lstate[2..4]` = `slot_clear_tokens[3]`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "hlse_pdl.h"
#include "route_select.cuh"

namespace {

constexpr int32_t kNRanks = 4;
constexpr int32_t kHidden = 2048;
constexpr int32_t kCoreK = 1024;
constexpr int32_t kSliceK = 512;
constexpr int32_t kRlinK = kCoreK + kSliceK;  // 1536
constexpr int32_t kRlinRows = 1288;           // 256 router + 8 sg pad + 4 * 256 shared_gu
constexpr int32_t kCombinedCols = 520;        // 256 router + 8 sg pad + 256 local shared_gu

constexpr int32_t kOutU4 = 256;            // 2048 BF16 / 8
constexpr int32_t kRouterGroups = 33;      // 264 cols / 8 (256 router + 1 sg + 7 zero pad)
constexpr int32_t kSharedGuGroups = 32;    // 256 cols / 8 (128 shared_gate + 128 shared_up)
constexpr int32_t kActiveRlinGroups = kRouterGroups + kSharedGuGroups;  // 65 (520 cols / 8)
constexpr int32_t kRouterF32U4 = kRouterGroups * 2;      // 66 uint4 (264 FP32 / 4)
constexpr int32_t kSharedGuF32U4 = kSharedGuGroups * 2;  // 64 uint4 (256 FP32 / 4)
constexpr int32_t kActiveRlinF32U4 = kRouterF32U4 + kSharedGuF32U4;  // 130 uint4
constexpr int32_t kTokU4 = kOutU4 + kActiveRlinF32U4;    // 386 uint4 (even for 256-bit v4.u64 clear)
constexpr int64_t kLaneU4 = 128 * kTokU4;                // 49408 uint4 = 772 KiB/rank lane
constexpr int64_t kSlotU4 = kNRanks * kLaneU4;           // 197632 uint4 = 3088 KiB/slot
// Shared 32-bit Lamport sentinel (`Fill::Bits32(0x8000_8000)`): `-0.0bf16` in each halfword and
// subnormal `-4.59177e-41f` in FP32.
constexpr uint32_t kF32Sentinel = 0x80008000u;
// At least the most consumer CTAs (one per token) that arrive on one ring slot.
constexpr uint64_t kArrivalStride = 128ULL;
constexpr int32_t kRouterN16Ctas = 17;  // ceil(33 / 2): CTAs 0..15 have 2 groups, CTA 16 has group 32
constexpr int32_t kSharedN16Ctas = 64;  // 4 ranks x 16 CTAs/rank (2 groups each, same dst_rank)
constexpr int32_t kRlinN16Ctas = kRouterN16Ctas + kSharedN16Ctas;  // 81

struct alignas(32) u64x4 {
  uint64_t a, b, c, d;
};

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

template <typename U>
__device__ __forceinline__ const U* launder_ptr(const U* p) {
  asm volatile("" : "+l"(p));
  return p;
}

template <typename U>
__device__ __forceinline__ U* launder_mut_ptr(U* p) {
  asm volatile("" : "+l"(p));
  return p;
}

__device__ __forceinline__ u64x4 ld256_const(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  u64x4 v;
  asm volatile("ld.global.nc.L2::256B.v4.b64 {%0, %1, %2, %3}, [%4];"
               : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
               : "l"(p));
  return v;
#else
  return *reinterpret_cast<const u64x4*>(p);
#endif
}

__device__ __forceinline__ u64x4 ld256_na(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  u64x4 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.b64 {%0, %1, %2, %3}, [%4];"
               : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
               : "l"(p));
  return v;
#else
  return *reinterpret_cast<const u64x4*>(p);
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, d);
  }
  return v;
}

// Replaces any `-0.0bf16` (0x8000) halfword in a uint4 with `+0.0bf16` (0x0000).
__device__ __forceinline__ uint32_t scrub_neg_zero_u32(uint32_t w) {
  const uint32_t lo = ((w & 0xffffu) == 0x8000u) ? 0u : (w & 0xffffu);
  const uint32_t hi = ((w & 0xffff0000u) == 0x80000000u) ? 0u : (w & 0xffff0000u);
  return lo | hi;
}

__device__ __forceinline__ uint4 scrub_neg_zero_u4(uint4 v) {
  return make_uint4(
      scrub_neg_zero_u32(v.x),
      scrub_neg_zero_u32(v.y),
      scrub_neg_zero_u32(v.z),
      scrub_neg_zero_u32(v.w));
}

__device__ __forceinline__ bool has_neg_zero_u32(uint32_t w) {
  // Branchless check for either 16-bit halfword == 0x8000: flip bit 15 and test for zero halfword.
  const uint32_t x = w ^ 0x80008000u;
  return (((x - 0x00010001u) & ~x & 0x80008000u) != 0u);
}

__device__ __forceinline__ bool has_neg_zero_u4(uint4 v) {
  return has_neg_zero_u32(v.x) || has_neg_zero_u32(v.y) ||
         has_neg_zero_u32(v.z) || has_neg_zero_u32(v.w);
}

// Replaces the FP32 Lamport sentinel (`0x80008000`) with `+0.0f` (`0x00000000`), leaving every
// other bit pattern (including `-0.0f` = `0x80000000` and all normal FP32 values) untouched.
__device__ __forceinline__ uint32_t scrub_f32_sentinel(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits == kF32Sentinel) ? 0u : bits;
}

__device__ __forceinline__ bool has_f32_sentinel_u4(uint4 v) {
  return (v.x == kF32Sentinel) || (v.y == kF32Sentinel) ||
         (v.z == kF32Sentinel) || (v.w == kF32Sentinel);
}

__device__ __forceinline__ void multimem_st_f32_u4(uint4* dst, uint4 packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const float fx = __uint_as_float(packed.x);
  const float fy = __uint_as_float(packed.y);
  const float fz = __uint_as_float(packed.z);
  const float fw = __uint_as_float(packed.w);
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(dst), "f"(fx), "f"(fy), "f"(fz), "f"(fw)
               : "memory");
#else
  *dst = packed;
#endif
}

// Pipelined 4-rank Lamport poll for a contiguous pair of FP32 `uint4`s (8 FP32 columns): issues
// all 8 `.sys` loads back-to-back and re-polls only pending loads until no `kF32Sentinel` remains.
__device__ __forceinline__ void poll_4ranks_f32_u4x2(
    const uint4* uc_slot,
    int64_t tok_elem_off_u4,
    uint4 (&lo_vals)[kNRanks],
    uint4 (&hi_vals)[kNRanks]) {
  const uint4* lo_ptrs[kNRanks];
#pragma unroll
  for (int r = 0; r < kNRanks; ++r) {
    lo_ptrs[r] = uc_slot + static_cast<int64_t>(r) * kLaneU4 + tok_elem_off_u4;
  }
#pragma unroll
  for (int r = 0; r < kNRanks; ++r) {
    uint32_t a, b, c, d;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(lo_ptrs[r]));
    lo_vals[r] = make_uint4(a, b, c, d);
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(lo_ptrs[r] + 1));
    hi_vals[r] = make_uint4(a, b, c, d);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int r = 0; r < kNRanks; ++r) {
    if (has_f32_sentinel_u4(lo_vals[r])) {
      pending |= (1u << r);
    }
    if (has_f32_sentinel_u4(hi_vals[r])) {
      pending |= (1u << (r + kNRanks));
    }
  }
  while (pending != 0u) {
#pragma unroll
    for (int r = 0; r < kNRanks; ++r) {
      if (pending & (1u << r)) {
        uint32_t a, b, c, d;
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(lo_ptrs[r]));
        lo_vals[r] = make_uint4(a, b, c, d);
      }
      if (pending & (1u << (r + kNRanks))) {
        uint32_t a, b, c, d;
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(lo_ptrs[r] + 1));
        hi_vals[r] = make_uint4(a, b, c, d);
      }
    }
#pragma unroll
    for (int r = 0; r < kNRanks; ++r) {
      if ((pending & (1u << r)) && !has_f32_sentinel_u4(lo_vals[r])) {
        pending &= ~(1u << r);
      }
      if ((pending & (1u << (r + kNRanks))) && !has_f32_sentinel_u4(hi_vals[r])) {
        pending &= ~(1u << (r + kNRanks));
      }
    }
  }
}

// Pipelined 4-rank Lamport poll: issues all 4 rank `.sys` loads back-to-back and re-polls only
// pending ranks until no `-0.0bf16` sentinel remains.
__device__ __forceinline__ void poll_4ranks_u4(
    const uint4* uc_slot,
    int64_t tok_elem_off_u4,
    uint4 (&vals)[kNRanks]) {
  const uint4* ptrs[kNRanks];
#pragma unroll
  for (int r = 0; r < kNRanks; ++r) {
    ptrs[r] = uc_slot + static_cast<int64_t>(r) * kLaneU4 + tok_elem_off_u4;
  }
#pragma unroll
  for (int r = 0; r < kNRanks; ++r) {
    uint32_t a, b, c, d;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(ptrs[r]));
    vals[r] = make_uint4(a, b, c, d);
  }
  uint32_t pending = 0u;
#pragma unroll
  for (int r = 0; r < kNRanks; ++r) {
    if (has_neg_zero_u4(vals[r])) {
      pending |= (1u << r);
    }
  }
  while (pending != 0u) {
#pragma unroll
    for (int r = 0; r < kNRanks; ++r) {
      if (pending & (1u << r)) {
        uint32_t a, b, c, d;
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "l"(ptrs[r]));
        vals[r] = make_uint4(a, b, c, d);
      }
    }
#pragma unroll
    for (int r = 0; r < kNRanks; ++r) {
      if ((pending & (1u << r)) && !has_neg_zero_u4(vals[r])) {
        pending &= ~(1u << r);
      }
    }
  }
}

__device__ __forceinline__ uint32_t norm_scale_bf16x2(
    float c0,
    float c1,
    uint32_t w_raw,
    float inv_rms) {
  const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw));
  const __nv_bfloat162 packed =
      __floats2bfloat162_rn(c0 * inv_rms * (wf.x + 1.0f), c1 * inv_rms * (wf.y + 1.0f));
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t scale_bf16x2(float c0, float c1, float inv_rms) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(c0 * inv_rms, c1 * inv_rms);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

}  // namespace

// Load-time pre-fold kernel (runs once per layer at model open, ~0.08 ms/layer):
//   A[row, h]             = W_lin[row, h] * (1 + w_norm[h])                 (FP32)
//   W_rlin[row, k]        = bf16_rn(sum_{h=0..2047} A[row, h] * W_out[h, k]) for k in 0..1024
//   W_rlin[row, 1024 + j] = bf16_rn(A[row, h0_slice_offset + j])             for j in 0..512
// Grid: `(1288, 6, 1)`, Block: `(256, 1, 1)` (8 warps).
extern "C" __global__ void __launch_bounds__(256) hlse_fold_route_lin_bf16(
    const __nv_bfloat16* __restrict__ w_lin,
    const __nv_bfloat16* __restrict__ w_norm,
    const __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ w_rlin,
    int32_t h0_slice_offset) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tile = static_cast<int32_t>(blockIdx.y);  // 0..3 -> B_r cols, 4..5 -> C_r cols
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (row >= kRlinRows) {
    return;
  }

  if (tile >= 4) {
    const int32_t j = (tile - 4) * 256 + tid;
    const int32_t h = h0_slice_offset + j;
    const float a = __bfloat162float(w_lin[static_cast<int64_t>(row) * kHidden + h]) *
                    (1.0f + __bfloat162float(w_norm[h]));
    w_rlin[static_cast<int64_t>(row) * kRlinK + kCoreK + j] = __float2bfloat16_rn(a);
    return;
  }

  __shared__ float s_a[kHidden];
  const __nv_bfloat16* lin_row = w_lin + static_cast<int64_t>(row) * kHidden;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int32_t h = i * 256 + tid;
    s_a[h] = __bfloat162float(lin_row[h]) * (1.0f + __bfloat162float(w_norm[h]));
  }
  __syncthreads();

  const int32_t col = tile * 256 + tid;
  float acc = 0.0f;
  for (int32_t h = 0; h < kHidden; ++h) {
    acc = fmaf(s_a[h], __bfloat162float(w_out[static_cast<int64_t>(h) * kCoreK + col]), acc);
  }
  w_rlin[static_cast<int64_t>(row) * kRlinK + col] = __float2bfloat16_rn(acc);
}

// Fused Tensor-Core (`mma.m16n8k16`) `out_proj` (256 CTAs) + `route_lin + shared_gu` (161 CTAs)
// with direct 3-ring Lamport NVSwitch/NVLink publish for `1 <= tokens <= 16` (1x weight read!).
// Grid: `(417, 1, 1)`, Block: `(256, 1, 1)` (8 warps).
extern "C" __global__ void __launch_bounds__(256, 4) hlse_oproj_rlin_publish_bf16(
    const __nv_bfloat16* z_r,
    const __nv_bfloat16* h0_r,
    const __nv_bfloat16* __restrict__ w_out,
    const __nv_bfloat16* __restrict__ w_rlin,
    uint8_t* __restrict__ mc_buf,
    uint8_t* __restrict__ peers_buf,
    uint64_t* lstate,
    int64_t region_bytes,
    int32_t tokens,
    int32_t my_rank) {
  // The projection weights, model parameters no kernel of a step writes: read before the wait.
  HLSE_PDL_CONSTANT(w_out);
  HLSE_PDL_CONSTANT(w_rlin);
  constexpr int32_t kWarps = 8;
  __shared__ float red[kWarps][16][8];

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;  // 0..7
  const int32_t q = lane & 3;   // 0..3

  // Schedule `rlin` (161 CTAs, 3 K-chunks + peer-unicast NVLink stores) FIRST in Wave 1 so
  // peer-unicast flight starts earliest and the final Wave 3 tail is short 2-chunk `out_proj` CTAs.
  const bool is_rlin = (bx < 161);
  const int32_t row_n = (is_rlin ? bx : (bx - 161)) * 8 + g;
  const int64_t w_stride = is_rlin ? kRlinK : kCoreK;  // 1536 or 1024
  const __nv_bfloat16* w_base = is_rlin ? w_rlin : w_out;

  // Preload 2 weight chunks BEFORE `griddepcontrol.wait`:
  //   - `out_proj` (`K=1024` = 16 chunks = 2 * 8 warps): 100% of weights preloaded before ACQBULK!
  //   - `rlin` (`K=1536` = 24 chunks = 3 * 8 warps): chunks 0..15 preloaded, chunk 16..23 overlaps MMA!
  const __nv_bfloat16* w_row = w_base + static_cast<int64_t>(row_n) * w_stride;
  const u64x4 w0_buf = ld256_const(w_row + ((warp << 6) + (q << 4)));
  const u64x4 w1_buf = ld256_const(w_row + (((warp + kWarps) << 6) + (q << 4)));
  pin_before_wait(
      static_cast<uint32_t>(w0_buf.a ^ w1_buf.a),
      reinterpret_cast<uint64_t>(w_base));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  z_r = launder_ptr(z_r);
  h0_r = launder_ptr(h0_r);
  lstate = launder_mut_ptr(lstate);

  const int32_t r0 = (g < tokens) ? g : (tokens - 1);
  const int32_t r1 = (g + 8 < tokens) ? (g + 8) : (tokens - 1);
  const bool hi_active = (tokens > 8);

  const __nv_bfloat16* z_row0 = z_r + static_cast<int64_t>(r0) * kCoreK;
  const __nv_bfloat16* z_row1 = z_r + static_cast<int64_t>(r1) * kCoreK;

  float d0 = 0.0f;
  float d1 = 0.0f;
  float d2 = 0.0f;
  float d3 = 0.0f;

  auto mma_chunk = [&](const __nv_bfloat16* x_row0,
                       const __nv_bfloat16* x_row1,
                       int32_t k_off,
                       const u64x4& wv) {
    const uint4 a0 = *reinterpret_cast<const uint4*>(x_row0 + k_off);
    const uint4 a1 = *reinterpret_cast<const uint4*>(x_row0 + k_off + 8);
    uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
    if (hi_active) {
      b0 = *reinterpret_cast<const uint4*>(x_row1 + k_off);
      b1 = *reinterpret_cast<const uint4*>(x_row1 + k_off + 8);
    }
    mma_m16n8k16_bf16(
        d0, d1, d2, d3, a0.x, b0.x, a0.y, b0.y,
        static_cast<uint32_t>(wv.a), static_cast<uint32_t>(wv.a >> 32));
    mma_m16n8k16_bf16(
        d0, d1, d2, d3, a0.z, b0.z, a0.w, b0.w,
        static_cast<uint32_t>(wv.b), static_cast<uint32_t>(wv.b >> 32));
    mma_m16n8k16_bf16(
        d0, d1, d2, d3, a1.x, b1.x, a1.y, b1.y,
        static_cast<uint32_t>(wv.c), static_cast<uint32_t>(wv.c >> 32));
    mma_m16n8k16_bf16(
        d0, d1, d2, d3, a1.z, b1.z, a1.w, b1.w,
        static_cast<uint32_t>(wv.d), static_cast<uint32_t>(wv.d >> 32));
  };

  if (is_rlin) {
    // Overlap chunk 2 (C_r slice, K = 1024..1536) weight load with chunks 0 & 1 MMA.
    const u64x4 w2_buf = ld256_na(w_row + (((warp + 2 * kWarps) << 6) + (q << 4)));
    mma_chunk(z_row0, z_row1, (warp << 6) + (q << 4), w0_buf);
    mma_chunk(z_row0, z_row1, ((warp + kWarps) << 6) + (q << 4), w1_buf);
    const __nv_bfloat16* h_row0 = h0_r + static_cast<int64_t>(r0) * kHidden + my_rank * kSliceK;
    const __nv_bfloat16* h_row1 = h0_r + static_cast<int64_t>(r1) * kHidden + my_rank * kSliceK;
    mma_chunk(h_row0, h_row1, (warp << 6) + (q << 4), w2_buf);
  } else {
    mma_chunk(z_row0, z_row1, (warp << 6) + (q << 4), w0_buf);
    mma_chunk(z_row0, z_row1, ((warp + kWarps) << 6) + (q << 4), w1_buf);
  }

  red[warp][g][2 * q] = d0;
  red[warp][g][2 * q + 1] = d1;
  if (hi_active) {
    red[warp][g + 8][2 * q] = d2;
    red[warp][g + 8][2 * q + 1] = d3;
  }
  __syncthreads();

  // Epilogue: threads `0 .. tokens*8 - 1` (warps 0..3) reduce all 8 output rows per token and
  // publish directly into the active Lamport slot:
  //   - `out_proj` (`!is_rlin`): 8 BF16 packed into one `uint4` (`col == 0`), scrubbed for `-0.0bf16`.
  //   - `rlin` (`is_rlin`): 8 FP32 packed into two `uint4`s (`col == 0` and `col == 4`), scrubbed
  //     for `kF32Sentinel`, preserving full FP32 precision across the 4-rank reduction.
  const int32_t epilogue_threads = hi_active ? 128 : 64;
  if (tid < epilogue_threads) {
    const int32_t tok = tid >> 3;
    const int32_t col = tid & 7;
    float sum = 0.0f;
    if (tok < tokens) {
      sum = red[0][tok][col];
#pragma unroll
      for (int ww = 1; ww < kWarps; ++ww) {
        sum += red[ww][tok][col];
      }
    }
    if (!is_rlin) {
      const uint32_t b16 =
          (tok < tokens) ? static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(sum))) : 0u;
      const int32_t base_lane = lane & ~7;
      const uint32_t v0 = __shfl_sync(0xffffffffu, b16, base_lane + 0);
      const uint32_t v1 = __shfl_sync(0xffffffffu, b16, base_lane + 1);
      const uint32_t v2 = __shfl_sync(0xffffffffu, b16, base_lane + 2);
      const uint32_t v3 = __shfl_sync(0xffffffffu, b16, base_lane + 3);
      const uint32_t v4 = __shfl_sync(0xffffffffu, b16, base_lane + 4);
      const uint32_t v5 = __shfl_sync(0xffffffffu, b16, base_lane + 5);
      const uint32_t v6 = __shfl_sync(0xffffffffu, b16, base_lane + 6);
      const uint32_t v7 = __shfl_sync(0xffffffffu, b16, base_lane + 7);
      if (col == 0 && tok < tokens) {
        const uint4 packed = scrub_neg_zero_u4(make_uint4(
            v0 | (v1 << 16), v2 | (v3 << 16), v4 | (v5 << 16), v6 | (v7 << 16)));
        uint64_t seq;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate));
        const int64_t slot = static_cast<int64_t>(seq % 3ULL);
        const int64_t tok_base_u4 =
            slot * kSlotU4 + static_cast<int64_t>(my_rank) * kLaneU4 + static_cast<int64_t>(tok) * kTokU4;
        // `out_proj` (bx = 161..416 -> u4 index 0..255): multicast to all 4 ranks.
        uint4* dst = reinterpret_cast<uint4*>(mc_buf) + tok_base_u4 + (bx - 161);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                     :: "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                     : "memory");
#else
        *dst = packed;
#endif
      }
    } else {
      const uint32_t f32 = (tok < tokens) ? scrub_f32_sentinel(sum) : 0u;
      const int32_t half_base = lane & ~3;
      const uint32_t f0 = __shfl_sync(0xffffffffu, f32, half_base + 0);
      const uint32_t f1 = __shfl_sync(0xffffffffu, f32, half_base + 1);
      const uint32_t f2 = __shfl_sync(0xffffffffu, f32, half_base + 2);
      const uint32_t f3 = __shfl_sync(0xffffffffu, f32, half_base + 3);
      if ((col & 3) == 0 && tok < tokens) {
        const uint4 packed = make_uint4(f0, f1, f2, f3);
        const int32_t half = col >> 2;
        uint64_t seq;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate));
        const int64_t slot = static_cast<int64_t>(seq % 3ULL);
        const int64_t tok_base_u4 =
            slot * kSlotU4 + static_cast<int64_t>(my_rank) * kLaneU4 + static_cast<int64_t>(tok) * kTokU4;
        if (bx < kRouterGroups) {
          // `router & sg` (bx = 0..32 -> FP32 u4 index 256..321): multicast to all 4 ranks.
          uint4* dst = reinterpret_cast<uint4*>(mc_buf) + tok_base_u4 + kOutU4 + (bx << 1) + half;
          multimem_st_f32_u4(dst, packed);
        } else {
          // `shared_gu` (bx = 33..160): 32 CTAs per destination rank -> peer-unicast to `peers[q]`.
          const int32_t s_idx = bx - kRouterGroups;
          const int32_t dst_rank = s_idx >> 5;
          const int32_t local_group = s_idx & 31;
          uint4* dst =
              reinterpret_cast<uint4*>(peers_buf + static_cast<int64_t>(dst_rank) * region_bytes) +
              tok_base_u4 + (kOutU4 + kRouterF32U4) + (local_group << 1) + half;
          if (dst_rank == my_rank) {
            asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                         : "memory");
          } else {
            asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                         : "memory");
          }
        }
      }
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

namespace {

// Publishes one packed BF16 `uint4` for an N=16 `out_proj` CTA (`bx in 81..208`, `ns in 0..1`).
__device__ __forceinline__ void publish_n16_out_u4(
    uint8_t* __restrict__ mc_buf,
    int64_t tok_base_u4,
    int32_t bx,
    int32_t ns,
    uint4 packed) {
  const int32_t u4 = ((bx - kRlinN16Ctas) << 1) + ns;
  uint4* dst = reinterpret_cast<uint4*>(mc_buf) + tok_base_u4 + u4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
               :: "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
               : "memory");
#else
  *dst = packed;
#endif
}

// Publishes one packed FP32 `uint4` (4 columns, `half in 0..1`) for an N=16 `rlin` CTA
// (`bx in 0..80`, `ns in 0..1`).
__device__ __forceinline__ void publish_n16_rlin_f32_u4(
    uint8_t* __restrict__ mc_buf,
    uint8_t* __restrict__ peers_buf,
    int64_t region_bytes,
    int64_t tok_base_u4,
    int32_t bx,
    int32_t ns,
    int32_t half,
    int32_t my_rank,
    uint4 packed) {
  if (bx < kRouterN16Ctas) {
    // `router & sg` (`bx = 0..16`, `group = bx*2 + ns`): multicast FP32 to all 4 ranks.
    const int32_t group = (bx << 1) + ns;
    uint4* dst = reinterpret_cast<uint4*>(mc_buf) + tok_base_u4 + kOutU4 + (group << 1) + half;
    multimem_st_f32_u4(dst, packed);
  } else {
    // `shared_gu` (`bx = 17..80`, 16 CTAs per destination rank -> peer-unicast FP32 to `peers[q]`).
    const int32_t s_blk = bx - kRouterN16Ctas;
    const int32_t dst_rank = s_blk >> 4;
    const int32_t local_group = ((s_blk & 15) << 1) + ns;
    uint4* dst =
        reinterpret_cast<uint4*>(peers_buf + static_cast<int64_t>(dst_rank) * region_bytes) +
        tok_base_u4 + (kOutU4 + kRouterF32U4) + (local_group << 1) + half;
    if (dst_rank == my_rank) {
      asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};"
                   :: "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                   : "memory");
    } else {
      asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
                   :: "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                   : "memory");
    }
  }
}

}  // namespace

// N=16 (`209` CTAs, 2x activation reuse, 8-way split-K -> 0-bit exact with `publish_bf16`!)
// fused `out_proj` + `route_lin + shared_gu` direct Lamport publish for `17 <= tokens <= 32`.
// Grid: `(209, 1, 1)`, Block: `(256, 1, 1)` (8 warps, 0 B spills).
extern "C" __global__ void __launch_bounds__(256, 2) hlse_oproj_rlin_publish_32_bf16(
    const __nv_bfloat16* z_r,
    const __nv_bfloat16* h0_r,
    const __nv_bfloat16* __restrict__ w_out,
    const __nv_bfloat16* __restrict__ w_rlin,
    uint8_t* __restrict__ mc_buf,
    uint8_t* __restrict__ peers_buf,
    uint64_t* lstate,
    int64_t region_bytes,
    int32_t tokens,
    int32_t my_rank) {
  // The projection weights, model parameters no kernel of a step writes: read before the wait.
  HLSE_PDL_CONSTANT(w_out);
  HLSE_PDL_CONSTANT(w_rlin);
  constexpr int32_t kWarps = 8;
  __shared__ float red[kWarps][32][8];

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t q = lane & 3;

  const bool is_rlin = (bx < kRlinN16Ctas);
  const bool has_n1 = (bx != (kRouterN16Ctas - 1));
  int32_t group_base;
  if (bx < kRouterN16Ctas) {
    group_base = bx << 1;
  } else if (bx < kRlinN16Ctas) {
    group_base = kRouterGroups + ((bx - kRouterN16Ctas) << 1);
  } else {
    group_base = (bx - kRlinN16Ctas) << 1;
  }
  const int32_t row_n0 = group_base * 8 + g;
  const int32_t row_n1 = (has_n1 ? (group_base + 1) : group_base) * 8 + g;
  const int64_t w_stride = is_rlin ? kRlinK : kCoreK;
  const __nv_bfloat16* w_base = is_rlin ? w_rlin : w_out;
  const __nv_bfloat16* w_row0 = w_base + static_cast<int64_t>(row_n0) * w_stride;
  const __nv_bfloat16* w_row1 = w_base + static_cast<int64_t>(row_n1) * w_stride;

  const u64x4 w0_n0 = ld256_const(w_row0 + ((warp << 6) + (q << 4)));
  const u64x4 w0_n1 = ld256_const(w_row1 + ((warp << 6) + (q << 4)));
  pin_before_wait(
      static_cast<uint32_t>(w0_n0.a ^ w0_n1.a),
      reinterpret_cast<uint64_t>(w_base));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  z_r = launder_ptr(z_r);
  h0_r = launder_ptr(h0_r);
  lstate = launder_mut_ptr(lstate);

  float d[2][2][4];
#pragma unroll
  for (int ns = 0; ns < 2; ++ns) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      d[ns][mt][0] = 0.0f;
      d[ns][mt][1] = 0.0f;
      d[ns][mt][2] = 0.0f;
      d[ns][mt][3] = 0.0f;
    }
  }

  auto mma_step = [&](const __nv_bfloat16* x_base,
                      int64_t x_stride,
                      int32_t x_col_off,
                      int32_t k_off,
                      const u64x4& wn0,
                      const u64x4& wn1) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int32_t bt = mt * 16;
      const int32_t r0 = (bt + g < tokens) ? (bt + g) : (tokens - 1);
      const int32_t r1 = (bt + g + 8 < tokens) ? (bt + g + 8) : (tokens - 1);
      const __nv_bfloat16* p0 = x_base + static_cast<int64_t>(r0) * x_stride + x_col_off + k_off;
      const __nv_bfloat16* p1 = x_base + static_cast<int64_t>(r1) * x_stride + x_col_off + k_off;
      const uint4 a0 = *reinterpret_cast<const uint4*>(p0);
      const uint4 a1 = *reinterpret_cast<const uint4*>(p0 + 8);
      uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
      if (bt + 8 < tokens) {
        b0 = *reinterpret_cast<const uint4*>(p1);
        b1 = *reinterpret_cast<const uint4*>(p1 + 8);
      }
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a0.x, b0.x, a0.y, b0.y,
          static_cast<uint32_t>(wn0.a), static_cast<uint32_t>(wn0.a >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a0.x, b0.x, a0.y, b0.y,
          static_cast<uint32_t>(wn1.a), static_cast<uint32_t>(wn1.a >> 32));
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a0.z, b0.z, a0.w, b0.w,
          static_cast<uint32_t>(wn0.b), static_cast<uint32_t>(wn0.b >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a0.z, b0.z, a0.w, b0.w,
          static_cast<uint32_t>(wn1.b), static_cast<uint32_t>(wn1.b >> 32));
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a1.x, b1.x, a1.y, b1.y,
          static_cast<uint32_t>(wn0.c), static_cast<uint32_t>(wn0.c >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a1.x, b1.x, a1.y, b1.y,
          static_cast<uint32_t>(wn1.c), static_cast<uint32_t>(wn1.c >> 32));
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a1.z, b1.z, a1.w, b1.w,
          static_cast<uint32_t>(wn0.d), static_cast<uint32_t>(wn0.d >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a1.z, b1.z, a1.w, b1.w,
          static_cast<uint32_t>(wn1.d), static_cast<uint32_t>(wn1.d >> 32));
    }
  };

  const u64x4 w1_n0 = ld256_const(w_row0 + (((warp + kWarps) << 6) + (q << 4)));
  const u64x4 w1_n1 = ld256_const(w_row1 + (((warp + kWarps) << 6) + (q << 4)));
  mma_step(z_r, kCoreK, 0, (warp << 6) + (q << 4), w0_n0, w0_n1);
  if (is_rlin) {
    const u64x4 w2_n0 = ld256_na(w_row0 + (((warp + 2 * kWarps) << 6) + (q << 4)));
    const u64x4 w2_n1 = ld256_na(w_row1 + (((warp + 2 * kWarps) << 6) + (q << 4)));
    mma_step(z_r, kCoreK, 0, ((warp + kWarps) << 6) + (q << 4), w1_n0, w1_n1);
    mma_step(h0_r, kHidden, my_rank * kSliceK, (warp << 6) + (q << 4), w2_n0, w2_n1);
  } else {
    mma_step(z_r, kCoreK, 0, ((warp + kWarps) << 6) + (q << 4), w1_n0, w1_n1);
  }

  uint64_t seq;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate));
  const int64_t slot_rank_u4 =
      static_cast<int64_t>(seq % 3ULL) * kSlotU4 + static_cast<int64_t>(my_rank) * kLaneU4;

#pragma unroll
  for (int ns = 0; ns < 2; ++ns) {
    if (ns == 1 && !has_n1) {
      break;
    }
    if (ns > 0) {
      __syncthreads();
    }
    red[warp][g][2 * q] = d[ns][0][0];
    red[warp][g][2 * q + 1] = d[ns][0][1];
    red[warp][g + 8][2 * q] = d[ns][0][2];
    red[warp][g + 8][2 * q + 1] = d[ns][0][3];
    red[warp][16 + g][2 * q] = d[ns][1][0];
    red[warp][16 + g][2 * q + 1] = d[ns][1][1];
    red[warp][24 + g][2 * q] = d[ns][1][2];
    red[warp][24 + g][2 * q + 1] = d[ns][1][3];
    __syncthreads();

    const int32_t tok = tid >> 3;
    const int32_t col = tid & 7;
    float sum = 0.0f;
    if (tok < tokens) {
      sum = red[0][tok][col];
#pragma unroll
      for (int ww = 1; ww < kWarps; ++ww) {
        sum += red[ww][tok][col];
      }
    }
    if (!is_rlin) {
      const uint32_t b16 =
          (tok < tokens) ? static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(sum))) : 0u;
      const int32_t base_lane = lane & ~7;
      const uint32_t v0 = __shfl_sync(0xffffffffu, b16, base_lane + 0);
      const uint32_t v1 = __shfl_sync(0xffffffffu, b16, base_lane + 1);
      const uint32_t v2 = __shfl_sync(0xffffffffu, b16, base_lane + 2);
      const uint32_t v3 = __shfl_sync(0xffffffffu, b16, base_lane + 3);
      const uint32_t v4 = __shfl_sync(0xffffffffu, b16, base_lane + 4);
      const uint32_t v5 = __shfl_sync(0xffffffffu, b16, base_lane + 5);
      const uint32_t v6 = __shfl_sync(0xffffffffu, b16, base_lane + 6);
      const uint32_t v7 = __shfl_sync(0xffffffffu, b16, base_lane + 7);
      if (col == 0 && tok < tokens) {
        const uint4 packed = scrub_neg_zero_u4(make_uint4(
            v0 | (v1 << 16), v2 | (v3 << 16), v4 | (v5 << 16), v6 | (v7 << 16)));
        publish_n16_out_u4(
            mc_buf, slot_rank_u4 + static_cast<int64_t>(tok) * kTokU4, bx, ns, packed);
      }
    } else {
      const uint32_t f32 = (tok < tokens) ? scrub_f32_sentinel(sum) : 0u;
      const int32_t half_base = lane & ~3;
      const uint32_t f0 = __shfl_sync(0xffffffffu, f32, half_base + 0);
      const uint32_t f1 = __shfl_sync(0xffffffffu, f32, half_base + 1);
      const uint32_t f2 = __shfl_sync(0xffffffffu, f32, half_base + 2);
      const uint32_t f3 = __shfl_sync(0xffffffffu, f32, half_base + 3);
      if ((col & 3) == 0 && tok < tokens) {
        const uint4 packed = make_uint4(f0, f1, f2, f3);
        publish_n16_rlin_f32_u4(
            mc_buf, peers_buf, region_bytes, slot_rank_u4 + static_cast<int64_t>(tok) * kTokU4,
            bx, ns, col >> 2, my_rank, packed);
      }
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// N=16 (`209` CTAs, 2 warp-groups x 32 tokens = 64 tokens, 4-way split-K) fused `out_proj` +
// `route_lin + shared_gu` direct Lamport publish of up to 64 tokens, at ring positions
// `first_token ..` (a step of 65..=128 tokens launches it twice, rows 64.. second, re-reading the
// weights from L2): a token's published value is the same whichever launch carries it.
// Grid: `(209, 1, 1)`, Block: `(256, 1, 1)` (8 warps, 0 B spills).
extern "C" __global__ void __launch_bounds__(256, 2) hlse_oproj_rlin_publish_64_bf16(
    const __nv_bfloat16* z_r,
    const __nv_bfloat16* h0_r,
    const __nv_bfloat16* __restrict__ w_out,
    const __nv_bfloat16* __restrict__ w_rlin,
    uint8_t* __restrict__ mc_buf,
    uint8_t* __restrict__ peers_buf,
    uint64_t* lstate,
    int64_t region_bytes,
    int32_t tokens,
    int32_t my_rank,
    int32_t first_token) {
  // The projection weights, model parameters no kernel of a step writes: read before the wait.
  HLSE_PDL_CONSTANT(w_out);
  HLSE_PDL_CONSTANT(w_rlin);
  constexpr int32_t kWarpsK = 4;
  __shared__ float red[kWarpsK][64][8];

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t wg = warp >> 2;
  const int32_t wk = warp & 3;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t q = lane & 3;

  const bool is_rlin = (bx < kRlinN16Ctas);
  const bool has_n1 = (bx != (kRouterN16Ctas - 1));
  int32_t group_base;
  if (bx < kRouterN16Ctas) {
    group_base = bx << 1;
  } else if (bx < kRlinN16Ctas) {
    group_base = kRouterGroups + ((bx - kRouterN16Ctas) << 1);
  } else {
    group_base = (bx - kRlinN16Ctas) << 1;
  }
  const int32_t row_n0 = group_base * 8 + g;
  const int32_t row_n1 = (has_n1 ? (group_base + 1) : group_base) * 8 + g;
  const int64_t w_stride = is_rlin ? kRlinK : kCoreK;
  const __nv_bfloat16* w_base = is_rlin ? w_rlin : w_out;
  const __nv_bfloat16* w_row0 = w_base + static_cast<int64_t>(row_n0) * w_stride;
  const __nv_bfloat16* w_row1 = w_base + static_cast<int64_t>(row_n1) * w_stride;

  const u64x4 w0_n0 = ld256_const(w_row0 + ((wk << 6) + (q << 4)));
  const u64x4 w0_n1 = ld256_const(w_row1 + ((wk << 6) + (q << 4)));
  pin_before_wait(
      static_cast<uint32_t>(w0_n0.a ^ w0_n1.a),
      reinterpret_cast<uint64_t>(w_base));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  z_r = launder_ptr(z_r);
  h0_r = launder_ptr(h0_r);
  lstate = launder_mut_ptr(lstate);

  float d[2][2][4];
#pragma unroll
  for (int ns = 0; ns < 2; ++ns) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      d[ns][mt][0] = 0.0f;
      d[ns][mt][1] = 0.0f;
      d[ns][mt][2] = 0.0f;
      d[ns][mt][3] = 0.0f;
    }
  }

  const int32_t tok_base = wg * 32;
  auto mma_step = [&](const __nv_bfloat16* x_base,
                      int64_t x_stride,
                      int32_t x_col_off,
                      int32_t k_off,
                      const u64x4& wn0,
                      const u64x4& wn1) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int32_t bt = tok_base + mt * 16;
      const int32_t r0 = (bt + g < tokens) ? (bt + g) : (tokens - 1);
      const int32_t r1 = (bt + g + 8 < tokens) ? (bt + g + 8) : (tokens - 1);
      const __nv_bfloat16* p0 = x_base + static_cast<int64_t>(r0) * x_stride + x_col_off + k_off;
      const __nv_bfloat16* p1 = x_base + static_cast<int64_t>(r1) * x_stride + x_col_off + k_off;
      const uint4 a0 = *reinterpret_cast<const uint4*>(p0);
      const uint4 a1 = *reinterpret_cast<const uint4*>(p0 + 8);
      uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
      if (bt + 8 < tokens) {
        b0 = *reinterpret_cast<const uint4*>(p1);
        b1 = *reinterpret_cast<const uint4*>(p1 + 8);
      }
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a0.x, b0.x, a0.y, b0.y,
          static_cast<uint32_t>(wn0.a), static_cast<uint32_t>(wn0.a >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a0.x, b0.x, a0.y, b0.y,
          static_cast<uint32_t>(wn1.a), static_cast<uint32_t>(wn1.a >> 32));
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a0.z, b0.z, a0.w, b0.w,
          static_cast<uint32_t>(wn0.b), static_cast<uint32_t>(wn0.b >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a0.z, b0.z, a0.w, b0.w,
          static_cast<uint32_t>(wn1.b), static_cast<uint32_t>(wn1.b >> 32));
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a1.x, b1.x, a1.y, b1.y,
          static_cast<uint32_t>(wn0.c), static_cast<uint32_t>(wn0.c >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a1.x, b1.x, a1.y, b1.y,
          static_cast<uint32_t>(wn1.c), static_cast<uint32_t>(wn1.c >> 32));
      mma_m16n8k16_bf16(
          d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3], a1.z, b1.z, a1.w, b1.w,
          static_cast<uint32_t>(wn0.d), static_cast<uint32_t>(wn0.d >> 32));
      mma_m16n8k16_bf16(
          d[1][mt][0], d[1][mt][1], d[1][mt][2], d[1][mt][3], a1.z, b1.z, a1.w, b1.w,
          static_cast<uint32_t>(wn1.d), static_cast<uint32_t>(wn1.d >> 32));
    }
  };

  u64x4 wc0 = w0_n0;
  u64x4 wc1 = w0_n1;
  for (int ch = 0; ch < 4; ++ch) {
    u64x4 nx0, nx1;
    if (ch + 1 < 4) {
      const int32_t nk = ((wk + (ch + 1) * kWarpsK) << 6) + (q << 4);
      nx0 = ld256_const(w_row0 + nk);
      nx1 = ld256_const(w_row1 + nk);
    } else if (is_rlin) {
      const int32_t nk = ((wk + 4 * kWarpsK) << 6) + (q << 4);
      nx0 = ld256_na(w_row0 + nk);
      nx1 = ld256_na(w_row1 + nk);
    }
    mma_step(z_r, kCoreK, 0, ((wk + ch * kWarpsK) << 6) + (q << 4), wc0, wc1);
    wc0 = nx0;
    wc1 = nx1;
  }
  if (is_rlin) {
    const int32_t nk5 = ((wk + 5 * kWarpsK) << 6) + (q << 4);
    const u64x4 nx0 = ld256_na(w_row0 + nk5);
    const u64x4 nx1 = ld256_na(w_row1 + nk5);
    mma_step(h0_r, kHidden, my_rank * kSliceK, (wk << 6) + (q << 4), wc0, wc1);
    mma_step(h0_r, kHidden, my_rank * kSliceK, ((wk + kWarpsK) << 6) + (q << 4), nx0, nx1);
  }

  uint64_t seq;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate));
  const int64_t slot_rank_u4 =
      static_cast<int64_t>(seq % 3ULL) * kSlotU4 + static_cast<int64_t>(my_rank) * kLaneU4;

#pragma unroll
  for (int ns = 0; ns < 2; ++ns) {
    if (ns == 1 && !has_n1) {
      break;
    }
    if (ns > 0) {
      __syncthreads();
    }
    red[wk][tok_base + g][2 * q] = d[ns][0][0];
    red[wk][tok_base + g][2 * q + 1] = d[ns][0][1];
    red[wk][tok_base + g + 8][2 * q] = d[ns][0][2];
    red[wk][tok_base + g + 8][2 * q + 1] = d[ns][0][3];
    red[wk][tok_base + 16 + g][2 * q] = d[ns][1][0];
    red[wk][tok_base + 16 + g][2 * q + 1] = d[ns][1][1];
    red[wk][tok_base + 24 + g][2 * q] = d[ns][1][2];
    red[wk][tok_base + 24 + g][2 * q + 1] = d[ns][1][3];
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int32_t tok = pass * 32 + (tid >> 3);
      const int32_t col = tid & 7;
      float sum = 0.0f;
      if (tok < tokens) {
        sum = red[0][tok][col] + red[1][tok][col] + red[2][tok][col] + red[3][tok][col];
      }
      if (!is_rlin) {
        const uint32_t b16 =
            (tok < tokens) ? static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(sum))) : 0u;
        const int32_t base_lane = lane & ~7;
        const uint32_t v0 = __shfl_sync(0xffffffffu, b16, base_lane + 0);
        const uint32_t v1 = __shfl_sync(0xffffffffu, b16, base_lane + 1);
        const uint32_t v2 = __shfl_sync(0xffffffffu, b16, base_lane + 2);
        const uint32_t v3 = __shfl_sync(0xffffffffu, b16, base_lane + 3);
        const uint32_t v4 = __shfl_sync(0xffffffffu, b16, base_lane + 4);
        const uint32_t v5 = __shfl_sync(0xffffffffu, b16, base_lane + 5);
        const uint32_t v6 = __shfl_sync(0xffffffffu, b16, base_lane + 6);
        const uint32_t v7 = __shfl_sync(0xffffffffu, b16, base_lane + 7);
        if (col == 0 && tok < tokens) {
          const uint4 packed = scrub_neg_zero_u4(make_uint4(
              v0 | (v1 << 16), v2 | (v3 << 16), v4 | (v5 << 16), v6 | (v7 << 16)));
          publish_n16_out_u4(
              mc_buf, slot_rank_u4 + static_cast<int64_t>(first_token + tok) * kTokU4,
              bx, ns, packed);
        }
      } else {
        const uint32_t f32 = (tok < tokens) ? scrub_f32_sentinel(sum) : 0u;
        const int32_t half_base = lane & ~3;
        const uint32_t f0 = __shfl_sync(0xffffffffu, f32, half_base + 0);
        const uint32_t f1 = __shfl_sync(0xffffffffu, f32, half_base + 1);
        const uint32_t f2 = __shfl_sync(0xffffffffu, f32, half_base + 2);
        const uint32_t f3 = __shfl_sync(0xffffffffu, f32, half_base + 3);
        if ((col & 3) == 0 && tok < tokens) {
          const uint4 packed = make_uint4(f0, f1, f2, f3);
          publish_n16_rlin_f32_u4(
              mc_buf, peers_buf, region_bytes,
              slot_rank_u4 + static_cast<int64_t>(first_token + tok) * kTokU4,
              bx, ns, col >> 2, my_rank, packed);
        }
      }
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Single-phase zero-barrier 3-ring Lamport AllReduce + AddRmsNorm + `route_lin` + `shared_gu`,
// and the choice of the MoE block's routes.
// Grid: `(T, 1, 1)` (`1 <= T <= 128`), Block: `(384, 1, 1)` (12 warps: 8 warps `out_proj` + 4 warps `rlin`).
// Produces updated `residual [T, 2048]`, normalized `out_norm [T, 2048]`, and `combined [T, 520]`
// (`[router (256) | sg_pad (8) | own_shared_gate (128) | own_shared_up (128)]`) with ONE barrier!
//
// With `weights` non-null the kernel also writes the step's routes (`layers::nn::ChosenRoutes`,
// `route_select.cuh`): each token's router warp chooses its 8 routes from the BF16 logits it
// writes into `combined` and writes them into `weights` and `ids` as `topk_softmax` does. `map`
// is the block's `[256]` slot of each expert (null for none), `live` the step's `[1]` live rows
// (null: every row) and `load` its expert load (null for none). The routes are data the MoE
// block's products bound on the rank by the slots it holds, never an index they trust.
extern "C" __global__ void __launch_bounds__(384) hlse_lamport_ar_norm_rlin_bf16(
    __nv_bfloat16* residual_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ out_norm_ptr,
    __nv_bfloat16* __restrict__ combined_ptr,
    uint8_t* uc_buf,
    uint64_t* lstate,
    int32_t tokens,
    float eps,
    const int32_t* map,
    const int32_t* live,
    unsigned long long* load,
    float* weights,
    int32_t* ids) {
  // The RMSNorm gain, a model parameter no kernel of a step writes: read before the wait.
  HLSE_PDL_CONSTANT(weight_ptr);
  // The warp whose 32 lanes hold `combined`'s 32 router `uint4`s (logits `8 · lane ..`).
  constexpr int32_t kRouterWarp = kOutU4 / 32;
  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (tok >= tokens) {
    return;
  }

  // Preload static RMSNorm weights BEFORE `griddepcontrol.wait` and pin above ACQBULK.
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight_ptr) + (tid & 255));
  pin_before_wait(wv.x ^ wv.w, reinterpret_cast<uint64_t>(weight_ptr));

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  residual_ptr = launder_mut_ptr(residual_ptr);
  uc_buf = launder_mut_ptr(uc_buf);
  lstate = launder_mut_ptr(lstate);

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate));
  const int64_t slot = static_cast<int64_t>(seq % 3ULL);
  const int64_t clear_slot = static_cast<int64_t>((seq + 2ULL) % 3ULL);

  // Phase 1: all 384 threads clear `(seq + 2) % 3` in local unicast L2 while NVSwitch flight drains.
  uint64_t clear_tokens_u64;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_tokens_u64)
               : "l"(lstate + 2 + clear_slot));
  const int64_t clear_n_u8 = (static_cast<int64_t>(clear_tokens_u64) * kTokU4) >> 1;
  if (clear_n_u8 > 0) {
    uint4* uc_clear = reinterpret_cast<uint4*>(uc_buf) + clear_slot * kSlotU4;
    const uint64_t nz64 = 0x8000800080008000ULL;
    const int64_t stride = static_cast<int64_t>(tokens) * 384;
    for (int64_t v = static_cast<int64_t>(tok) * 384 + tid; v < clear_n_u8; v += stride) {
#pragma unroll
      for (int r = 0; r < kNRanks; ++r) {
        uint4* p = uc_clear + static_cast<int64_t>(r) * kLaneU4 + (v << 1);
        asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1, %1, %1, %1};"
                     :: "l"(p), "l"(nz64)
                     : "memory");
      }
    }
  }

  // Phase 2: single-phase pipelined 4-rank polling!
  //   - Threads 0..255 poll BF16 `out_proj` [0..255], update `residual`, compute warp sum-of-squares.
  //   - Threads 256..320 concurrently poll FP32 `router+sg` [256..321] and `own_shared_gu` [322..385]
  //     (two contiguous `uint4`s per thread = 8 FP32 columns) and reduce all 4 ranks in FP32.
  const uint4* uc_slot = reinterpret_cast<const uint4*>(uc_buf) + slot * kSlotU4;
  const int64_t tok_off_u4 = static_cast<int64_t>(tok) * kTokU4;
  __shared__ float s_warp_ss[8];

  float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (tid < kOutU4) {
    uint4 r_vals[kNRanks];
    poll_4ranks_u4(uc_slot, tok_off_u4 + tid, r_vals);

#pragma unroll
    for (int r = 0; r < kNRanks; ++r) {
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r_vals[r]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 vf = __bfloat1622float2(p2[i]);
        c[2 * i + 0] += vf.x;
        c[2 * i + 1] += vf.y;
      }
    }

    uint4* res_u4 = reinterpret_cast<uint4*>(residual_ptr) + static_cast<int64_t>(tok) * kOutU4;
    const uint4 rv = res_u4[tid];
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    uint4 new_r;
    __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&new_r);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 rf = __bfloat1622float2(r2[i]);
      c[2 * i + 0] += rf.x;
      c[2 * i + 1] += rf.y;
      ss = fmaf(c[2 * i + 0], c[2 * i + 0], ss);
      ss = fmaf(c[2 * i + 1], c[2 * i + 1], ss);
      nr2[i] = __floats2bfloat162_rn(c[2 * i + 0], c[2 * i + 1]);
    }
    res_u4[tid] = new_r;

    const float w_ss = warp_sum(ss);
    if (lane == 0) {
      s_warp_ss[warp] = w_ss;
    }
  } else if (tid < kOutU4 + kActiveRlinGroups) {
    const int32_t j = tid - kOutU4;  // 0..64 -> 65 groups of 8 FP32 columns
    const int64_t rlin_off_u4 = tok_off_u4 + kOutU4 + (static_cast<int64_t>(j) << 1);
    uint4 lo_vals[kNRanks];
    uint4 hi_vals[kNRanks];
    poll_4ranks_f32_u4x2(uc_slot, rlin_off_u4, lo_vals, hi_vals);

#pragma unroll
    for (int r = 0; r < kNRanks; ++r) {
      c[0] += __uint_as_float(lo_vals[r].x);
      c[1] += __uint_as_float(lo_vals[r].y);
      c[2] += __uint_as_float(lo_vals[r].z);
      c[3] += __uint_as_float(lo_vals[r].w);
      c[4] += __uint_as_float(hi_vals[r].x);
      c[5] += __uint_as_float(hi_vals[r].y);
      c[6] += __uint_as_float(hi_vals[r].z);
      c[7] += __uint_as_float(hi_vals[r].w);
    }
  }
  __syncthreads();

  // All warps compute identical `inv_rms` from `s_warp_ss[0..7]` and emit both `out_norm` and
  // `combined` in parallel (coalesced 128-bit stores!).
  float total_ss = s_warp_ss[lane & 7];
#pragma unroll
  for (int d = 4; d > 0; d >>= 1) {
    total_ss += __shfl_xor_sync(0xffffffffu, total_ss, d);
  }
  const float inv_rms = rsqrtf(total_ss * (1.0f / static_cast<float>(kHidden)) + eps);

  if (tid < kOutU4) {
    uint4 ov;
    ov.x = norm_scale_bf16x2(c[0], c[1], wv.x, inv_rms);
    ov.y = norm_scale_bf16x2(c[2], c[3], wv.y, inv_rms);
    ov.z = norm_scale_bf16x2(c[4], c[5], wv.z, inv_rms);
    ov.w = norm_scale_bf16x2(c[6], c[7], wv.w, inv_rms);
    reinterpret_cast<uint4*>(out_norm_ptr)[static_cast<int64_t>(tok) * kOutU4 + tid] = ov;
  } else if (tid < kOutU4 + kActiveRlinGroups) {
    const int32_t j = tid - kOutU4;  // 0..64 -> 520 BF16 columns (`combined`)
    uint4 cv;
    cv.x = scale_bf16x2(c[0], c[1], inv_rms);
    cv.y = scale_bf16x2(c[2], c[3], inv_rms);
    cv.z = scale_bf16x2(c[4], c[5], inv_rms);
    cv.w = scale_bf16x2(c[6], c[7], inv_rms);
    reinterpret_cast<uint4*>(
        combined_ptr + static_cast<int64_t>(tok) * kCombinedCols)[j] = cv;

    // The router warp chooses the token's routes from the very BF16 logits it stored above,
    // lane `l` holding logits `8 · l .. 8 · l + 7`, as `topk_sort.cu` and `topk_softmax.cu`
    // read a row of `combined` (every lane of the warp takes this branch: tids 256..287).
    if (warp == kRouterWarp && weights != nullptr) {
      int32_t expert;
      float weight;
      hlse_route::select_top8_bf16(cv, lane, expert, weight);
      hlse_route::write_token_routes(
          tok, lane, expert, weight, hlse_route::live_rows(live, tokens), map, load,
          weights, ids);
    }
  }

  // Phase 3: CTA arrival counter (orders all CTAs' clear_slot + output stores before advancing seq).
  __syncthreads();
  if (tid == 0) {
    const uint64_t arrive_inc =
        (tok == 0) ? (kArrivalStride - static_cast<uint64_t>(tokens) + 1ULL) : 1ULL;
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(prev)
                 : "l"(lstate + 1), "l"(arrive_inc)
                 : "memory");
    if (prev + arrive_inc == (seq + 1ULL) * kArrivalStride) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   :: "l"(lstate + 2 + slot), "l"(static_cast<uint64_t>(tokens))
                   : "memory");
      asm volatile("st.release.gpu.global.u64 [%0], %1;"
                   :: "l"(lstate + 0), "l"(seq + 1ULL)
                   : "memory");
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
