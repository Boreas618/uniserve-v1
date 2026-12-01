// SPDX-License-Identifier: Apache-2.0
//
// Fused vocabulary-parallel greedy argmax across TP ranks via NVSwitch `multimem`:
// replaces `LocalArgmax` + NCCL `all_gather` + `ReduceArgmax` (3 launches, 2 temp tensors, and an
// NCCL collective per head call) with one PDL-enabled kernel launch.
//
// Each rank scans its `[rows, valid_cols]` logit shard (optionally split across `splits` CTAs per
// row on small decode/MTP batches to saturate Blackwell SMs), packs `(max_val, min_global_idx)`
// into an order-preserving `uint64_t` key:
//
//   ordered_val = (bits == 0x80000000 ? 0 : bits) mapped monotonically to uint32_t
//   key         = (uint64_t(ordered_val) << 32) | uint64_t(~global_idx)
//
// so `key_a > key_b` iff `(v_a > v_b) || (v_a == v_b && idx_a < idx_b)` (canonicalizing `-0.0` to
// `+0.0` and ignoring NaNs), stores into its ping-pong unicast multicast slot, runs one
// single-packet GPU-aggregated NVSwitch barrier, and reduces across all ranks via hardware
// `multimem.ld_reduce.relaxed.sys.global.max.u64`.
//
// The module's own symmetric buffer (`builtin-kernels/all_reduce_argmax`, which `core.rs`
// reserves zero-filled with `kMinRegionBytes` of every rank's memory and `kMinLocalBytes` of the
// rank's own), laid out as:
//   region  [0, 512 KiB)          ping-pong slot 0 (65,536 u64 keys)
//           [512 KiB, 1 MiB)      ping-pong slot 1 (65,536 u64 keys)
//           [1 MiB, 2.5 MiB)      3-ring zero-barrier Lamport slots (3 x 512 KiB, fixed per-rank lanes)
//           [2.5 MiB, +128)       barrier flag
//           [2.5 MiB + 128, +256) one-time Lamport initialization barrier flag
//   local   [0, 256)              state ([0] seq, [8] gpu_done, [16] arrivals)
//           [256, 512)            Lamport state ([0] init, [8] seq, [16] arrivals, [24..32] init
//                                 barrier, [40..56] slot_n_keys[3])
//
// The Lamport slots start zeroed; the first Lamport launch fills them with the not-ready key
// (`kNotReady`) on every rank behind the one-time barrier (`init`).
//
// The logits are read only after `griddepcontrol.wait`, with ordinary coherent loads, so they are
// not `__restrict__`: a read-only-path (`__ldg` / `ld.global.nc`) load, which the compiler would
// otherwise emit for them, may be served from a non-coherent line fetched before the predecessor's
// writes, and `ptxas` may move it above the wait.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "all_reduce_argmax.h"

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256
constexpr int kMaxSplits = 32;
constexpr int32_t kArrivalStride = 256;

constexpr size_t kSlot0Offset = 0u;
constexpr size_t kSlotBytes = 512u * 1024u;
constexpr size_t kSlot1Offset = kSlot0Offset + kSlotBytes;
constexpr int64_t kMaxSlotKeys = static_cast<int64_t>(kSlotBytes / sizeof(uint64_t));  // 65,536
constexpr size_t kLamportOffset = kSlot1Offset + kSlotBytes;
constexpr size_t kLamportSlotBytes = 512u * 1024u;
constexpr size_t kFlagOffset = kLamportOffset + 3u * kLamportSlotBytes;
constexpr size_t kLamportInitFlagOffset = kFlagOffset + 128u;
// The bytes of every rank's memory and of the rank's own the layout takes
// (`ALL_REDUCE_ARGMAX_BUFFER` in `core.rs`).
constexpr size_t kMinRegionBytes = kFlagOffset + 256u;
constexpr size_t kLocalStateOffset = 0u;
constexpr size_t kLamportLocalOffset = 256u;
constexpr size_t kMinLocalBytes = kLamportLocalOffset + 256u;
// Sentinel impossible for `pack_argmax_key`: max non-NaN ordered float is `+inf` (`0xFF800000`),
// so the high 32 bits of any valid or empty key are strictly `< 0xFFFFFFFFu`.
constexpr uint64_t kNotReady = 0xFFFFFFFFFFFFFFFFULL;

__device__ __forceinline__ bool better_pair(float v_a, uint32_t i_a, float v_b, uint32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

// Encodes `(best_v, best_i)` into an order-preserving `uint64_t` key where larger keys win
// strictly according to `better_pair` (higher float value, ties broken by smaller `best_i`).
// Canonicalizes `-0.0f` to `+0.0f` so `-0.0f == +0.0f` respects index tie-breaking.
// Returns `0ULL` for the empty/all-NaN sentinel (`best_i == 0xFFFFFFFFu`), which is strictly
// smaller than any valid `(-inf, idx < vocab)` key (`0x007FFFFF_xxxxxxxx`).
__device__ __forceinline__ uint64_t pack_argmax_key(float best_v, uint32_t best_i) {
  if (best_i == 0xFFFFFFFFu || isnan(best_v)) {
    return 0ULL;
  }
  const float canon = best_v + 0.0f;  // maps -0.0f -> +0.0f under IEEE-754 RN
  const uint32_t bits = __float_as_uint(canon);
  const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(~best_i);
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t val, int lane_mask) {
  uint32_t lo = static_cast<uint32_t>(val);
  uint32_t hi = static_cast<uint32_t>(val >> 32);
  lo = __shfl_xor_sync(0xFFFFFFFFu, lo, lane_mask);
  hi = __shfl_xor_sync(0xFFFFFFFFu, hi, lane_mask);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// Single-packet GPU-aggregated NVSwitch barrier with local L2 wake-up broadcast.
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
        asm volatile("st.release.gpu.global.u64 [%0], %1;"
                     :
                     : "l"(seq_update_ptr), "l"(new_seq)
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
      // Single `.sys` acquire establishes formal PTX system-scope visibility of peers'
      // unicast writes before `multimem.ld_reduce`.
      uint64_t v;
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(v)
                   : "l"(local_flag)
                   : "memory");
      (void)v;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint64_t block_reduce_key(float best_v, uint32_t best_i) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float s_val[kWarps];
  __shared__ uint32_t s_idx[kWarps];
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  uint64_t out_key = 0ULL;
  if (warp == 0) {
    best_v = (lane < kWarps) ? s_val[lane] : -__int_as_float(0x7F800000);
    best_i = (lane < kWarps) ? s_idx[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int d = kWarps >> 1; d >= 1; d >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
      const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
      if (better_pair(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      out_key = pack_argmax_key(best_v, best_i);
    }
  }
  // Ensure warp 0 finishes reading `s_val`/`s_idx` before any subsequent grid-stride iteration.
  __syncthreads();
  return out_key;
}

template <typename T>
__device__ __forceinline__ void scan_slice(
    const T* row_ptr,
    int64_t col_start,
    int64_t col_end,
    int64_t rank_base,
    float& best_v,
    uint32_t& best_i);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) u64x4 {
  uint64_t a;
  uint64_t b;
  uint64_t c;
  uint64_t d;
};

__device__ __forceinline__ u64x4 load_256_nalloc(const u64x4* p) {
  u64x4 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
               : "l"(p));
  return v;
}
#endif

__device__ __forceinline__ void update_bf16_pairs(
    const __nv_bfloat162* pairs,
    int num_pairs,
    uint32_t col_base,
    float& best_v,
    uint32_t& best_i) {
#pragma unroll
  for (int p = 0; p < num_pairs; ++p) {
    const float2 fv = __bfloat1622float2(pairs[p]);
    const uint32_t i0 = col_base + static_cast<uint32_t>(p * 2);
    if (better_pair(fv.x, i0, best_v, best_i)) {
      best_v = fv.x;
      best_i = i0;
    }
    if (better_pair(fv.y, i0 + 1u, best_v, best_i)) {
      best_v = fv.y;
      best_i = i0 + 1u;
    }
  }
}

__device__ __forceinline__ void scan_bf16x16_fast(
    const __nv_bfloat162* p,
    uint32_t col_base,
    float& best_v,
    uint32_t& best_i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 m0 = __hmax2(__hmax2(p[0], p[1]), __hmax2(p[2], p[3]));
  const __nv_bfloat162 m1 = __hmax2(__hmax2(p[4], p[5]), __hmax2(p[6], p[7]));
  const float2 mf = __bfloat1622float2(__hmax2(m0, m1));
  const float vmax = fmaxf(mf.x, mf.y);
  // Each thread visits columns in strictly increasing order, so equal values in a later vector
  // can never win the smaller-index tie-break once any valid element has been observed.
  if (vmax > best_v || (best_i == 0xFFFFFFFFu && !isnan(vmax))) {
    update_bf16_pairs(p, 8, col_base, best_v, best_i);
  }
#else
  update_bf16_pairs(p, 8, col_base, best_v, best_i);
#endif
}

template <>
__device__ __forceinline__ void scan_slice<__nv_bfloat16>(
    const __nv_bfloat16* row_ptr,
    int64_t col_start,
    int64_t col_end,
    int64_t rank_base,
    float& best_v,
    uint32_t& best_i) {
  const int tid = threadIdx.x;
  int64_t c = col_start;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if (((reinterpret_cast<uintptr_t>(row_ptr + col_start) & 31u) == 0u) &&
      ((col_start & 15) == 0)) {
    const int64_t vec16_count = (col_end - col_start) >> 4;
    const u64x4* r16 = reinterpret_cast<const u64x4*>(row_ptr + col_start);
    int64_t vi = tid;
    for (; vi + kThreads < vec16_count; vi += 2 * kThreads) {
      const u64x4 raw0 = load_256_nalloc(r16 + vi);
      const u64x4 raw1 = load_256_nalloc(r16 + vi + kThreads);
      scan_bf16x16_fast(
          reinterpret_cast<const __nv_bfloat162*>(&raw0),
          static_cast<uint32_t>(rank_base + col_start + (vi << 4)),
          best_v,
          best_i);
      scan_bf16x16_fast(
          reinterpret_cast<const __nv_bfloat162*>(&raw1),
          static_cast<uint32_t>(rank_base + col_start + ((vi + kThreads) << 4)),
          best_v,
          best_i);
    }
    if (vi < vec16_count) {
      const u64x4 raw = load_256_nalloc(r16 + vi);
      scan_bf16x16_fast(
          reinterpret_cast<const __nv_bfloat162*>(&raw),
          static_cast<uint32_t>(rank_base + col_start + (vi << 4)),
          best_v,
          best_i);
    }
    c = col_start + (vec16_count << 4);
  }
#endif
  if (((reinterpret_cast<uintptr_t>(row_ptr + c) & 15u) == 0u) && ((c & 7) == 0)) {
    const int64_t vec_count = (col_end - c) >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row_ptr + c);
    for (int64_t vi = tid; vi < vec_count; vi += kThreads) {
      const uint4 raw = r8[vi];
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const __nv_bfloat162 m = __hmax2(__hmax2(pairs[0], pairs[1]), __hmax2(pairs[2], pairs[3]));
      const float2 mf = __bfloat1622float2(m);
      const float vmax = fmaxf(mf.x, mf.y);
      if (vmax > best_v || (best_i == 0xFFFFFFFFu && !isnan(vmax))) {
        update_bf16_pairs(
            pairs, 4, static_cast<uint32_t>(rank_base + c + (vi << 3)), best_v, best_i);
      }
#else
      update_bf16_pairs(
          pairs, 4, static_cast<uint32_t>(rank_base + c + (vi << 3)), best_v, best_i);
#endif
    }
    c += (vec_count << 3);
  }
  for (int64_t col = c + tid; col < col_end; col += kThreads) {
    const float v = __bfloat162float(row_ptr[col]);
    const uint32_t gi = static_cast<uint32_t>(rank_base + col);
    if (better_pair(v, gi, best_v, best_i)) {
      best_v = v;
      best_i = gi;
    }
  }
}

template <>
__device__ __forceinline__ void scan_slice<__half>(
    const __half* row_ptr,
    int64_t col_start,
    int64_t col_end,
    int64_t rank_base,
    float& best_v,
    uint32_t& best_i) {
  const int tid = threadIdx.x;
  int64_t c = col_start;
  if (((reinterpret_cast<uintptr_t>(row_ptr + col_start) & 15u) == 0u) && ((col_start & 7) == 0)) {
    const int64_t vec_count = (col_end - col_start) >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row_ptr + col_start);
    for (int64_t vi = tid; vi < vec_count; vi += kThreads) {
      const uint4 raw = r8[vi];
      const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
      const uint32_t c0 = static_cast<uint32_t>(rank_base + col_start + (vi << 3));
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 fv = __half22float2(pairs[p]);
        const uint32_t i0 = c0 + static_cast<uint32_t>(p * 2);
        if (better_pair(fv.x, i0, best_v, best_i)) {
          best_v = fv.x;
          best_i = i0;
        }
        if (better_pair(fv.y, i0 + 1u, best_v, best_i)) {
          best_v = fv.y;
          best_i = i0 + 1u;
        }
      }
    }
    c = col_start + (vec_count << 3);
  }
  for (int64_t col = c + tid; col < col_end; col += kThreads) {
    const float v = __half2float(row_ptr[col]);
    const uint32_t gi = static_cast<uint32_t>(rank_base + col);
    if (better_pair(v, gi, best_v, best_i)) {
      best_v = v;
      best_i = gi;
    }
  }
}

__device__ __forceinline__ void update_f32x8(
    const float* vals,
    uint32_t col_base,
    float& best_v,
    uint32_t& best_i) {
  const float m0 = fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3]));
  const float m1 = fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7]));
  const float vmax = fmaxf(m0, m1);
  if (vmax > best_v || (best_i == 0xFFFFFFFFu && !isnan(vmax))) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = vals[j];
      const uint32_t gi = col_base + static_cast<uint32_t>(j);
      if (better_pair(v, gi, best_v, best_i)) {
        best_v = v;
        best_i = gi;
      }
    }
  }
}

template <>
__device__ __forceinline__ void scan_slice<float>(
    const float* row_ptr,
    int64_t col_start,
    int64_t col_end,
    int64_t rank_base,
    float& best_v,
    uint32_t& best_i) {
  const int tid = threadIdx.x;
  int64_t c = col_start;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if (((reinterpret_cast<uintptr_t>(row_ptr + col_start) & 31u) == 0u) &&
      ((col_start & 7) == 0)) {
    const int64_t vec8_count = (col_end - col_start) >> 3;
    const u64x4* r8 = reinterpret_cast<const u64x4*>(row_ptr + col_start);
    int64_t vi = tid;
    for (; vi + kThreads < vec8_count; vi += 2 * kThreads) {
      const u64x4 raw0 = load_256_nalloc(r8 + vi);
      const u64x4 raw1 = load_256_nalloc(r8 + vi + kThreads);
      update_f32x8(
          reinterpret_cast<const float*>(&raw0),
          static_cast<uint32_t>(rank_base + col_start + (vi << 3)),
          best_v,
          best_i);
      update_f32x8(
          reinterpret_cast<const float*>(&raw1),
          static_cast<uint32_t>(rank_base + col_start + ((vi + kThreads) << 3)),
          best_v,
          best_i);
    }
    if (vi < vec8_count) {
      const u64x4 raw = load_256_nalloc(r8 + vi);
      update_f32x8(
          reinterpret_cast<const float*>(&raw),
          static_cast<uint32_t>(rank_base + col_start + (vi << 3)),
          best_v,
          best_i);
    }
    c = col_start + (vec8_count << 3);
  }
#endif
  if (((reinterpret_cast<uintptr_t>(row_ptr + c) & 15u) == 0u) && ((c & 3) == 0)) {
    const int64_t vec_count = (col_end - c) >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(row_ptr + c);
    for (int64_t vi = tid; vi < vec_count; vi += kThreads) {
      const float4 v = r4[vi];
      const uint32_t c0 = static_cast<uint32_t>(rank_base + c + (vi << 2));
      const float vmax = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
      if (vmax > best_v || (best_i == 0xFFFFFFFFu && !isnan(vmax))) {
        if (better_pair(v.x, c0 + 0u, best_v, best_i)) { best_v = v.x; best_i = c0 + 0u; }
        if (better_pair(v.y, c0 + 1u, best_v, best_i)) { best_v = v.y; best_i = c0 + 1u; }
        if (better_pair(v.z, c0 + 2u, best_v, best_i)) { best_v = v.z; best_i = c0 + 2u; }
        if (better_pair(v.w, c0 + 3u, best_v, best_i)) { best_v = v.w; best_i = c0 + 3u; }
      }
    }
    c += (vec_count << 2);
  }
  for (int64_t col = c + tid; col < col_end; col += kThreads) {
    const float v = row_ptr[col];
    const uint32_t gi = static_cast<uint32_t>(rank_base + col);
    if (better_pair(v, gi, best_v, best_i)) {
      best_v = v;
      best_i = gi;
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(kThreads) evoserve_all_reduce_argmax_kernel(
    const T* local_logits,
    uint32_t* __restrict__ out_tok,
    uint64_t* __restrict__ uc_slot0,
    uint64_t* __restrict__ uc_slot1,
    uint64_t* __restrict__ mc_slot0,
    uint64_t* __restrict__ mc_slot1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t rows,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t vocab,
    int32_t splits) {
  // Before `griddepcontrol.wait` this grid reads and writes nothing: the logits and the module's
  // sequence state are written within the step and become visible only after the wait, and the
  // ping-pong slots and `out_tok` may still be in use by a predecessor until then.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  uint64_t prev_seq = 0;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
               : "=l"(prev_seq)
               : "l"(state_ptr)
               : "memory");
  const uint64_t seq = prev_seq + 1ULL;
  uint64_t* uc_slot = (seq & 1ULL) ? uc_slot1 : uc_slot0;
  uint64_t* mc_slot = (seq & 1ULL) ? mc_slot1 : mc_slot0;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int nctas = static_cast<int>(gridDim.x);
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);

  if (splits > 1) {
    // Small-batch split-K mode: `gridDim.x == rows * splits` (1 CTA per `(row, slice)`).
    const int64_t row = static_cast<int64_t>(bid / splits);
    const int s = bid - static_cast<int>(row) * splits;
    // Align chunk boundaries to 8 elements so BF16/FP16/FP32 vectorized loads stay 16-byte aligned.
    const int64_t chunk = (((valid_cols + splits - 1) / splits) + 15) & ~15LL;
    const int64_t col_start = static_cast<int64_t>(s) * chunk;
    const int64_t col_end = (col_start + chunk < valid_cols) ? (col_start + chunk) : valid_cols;

    float best_v = -__int_as_float(0x7F800000);
    uint32_t best_i = 0xFFFFFFFFu;
    if (col_start < col_end) {
      scan_slice<T>(local_logits + row * shard_stride, col_start, col_end, rank_base, best_v, best_i);
    }
    const uint64_t local_key = block_reduce_key(best_v, best_i);
    if (tid == 0) {
      uc_slot[row * splits + s] = local_key;
    }

    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(kArrivalStride - nctas) + 1ULL) : 1ULL;
    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        arrive_inc,
        seq * static_cast<uint64_t>(kArrivalStride),
        seq * static_cast<uint64_t>(nranks));

    if (s == 0 && tid < 32) {
      uint64_t key = 0ULL;
      if (tid < splits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("multimem.ld_reduce.relaxed.sys.global.max.u64 %0, [%1];"
                     : "=l"(key)
                     : "l"(mc_slot + row * splits + tid)
                     : "memory");
#endif
      }
#pragma unroll
      for (int d = kMaxSplits >> 1; d >= 1; d >>= 1) {
        const uint64_t other = shfl_xor_u64(key, d);
        if (other > key) {
          key = other;
        }
      }
      if (tid == 0) {
        const uint32_t winner = (key == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(key);
        out_tok[row] = (winner < vocab_u32) ? winner : 0u;
      }
    }
  } else {
    // Standard mode (`splits == 1`): grid-stride over `rows` (1 CTA scans an entire row).
    for (int64_t row = bid; row < rows; row += nctas) {
      float best_v = -__int_as_float(0x7F800000);
      uint32_t best_i = 0xFFFFFFFFu;
      if (valid_cols > 0) {
        scan_slice<T>(local_logits + row * shard_stride, 0, valid_cols, rank_base, best_v, best_i);
      }
      const uint64_t local_key = block_reduce_key(best_v, best_i);
      if (tid == 0) {
        uc_slot[row] = local_key;
      }
    }

    const uint64_t arrive_inc =
        (bid == 0) ? (static_cast<uint64_t>(kArrivalStride - nctas) + 1ULL) : 1ULL;
    gpu_mc_barrier(
        state_ptr + 16,
        state_ptr + 8,
        mc_flag,
        local_flag,
        state_ptr,
        seq,
        arrive_inc,
        seq * static_cast<uint64_t>(kArrivalStride),
        seq * static_cast<uint64_t>(nranks));

    if (tid == 0) {
      for (int64_t row = bid; row < rows; row += nctas) {
        uint64_t key = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("multimem.ld_reduce.relaxed.sys.global.max.u64 %0, [%1];"
                     : "=l"(key)
                     : "l"(mc_slot + row)
                     : "memory");
#endif
        const uint32_t winner = (key == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(key);
        out_tok[row] = (winner < vocab_u32) ? winner : 0u;
      }
    }
  }
  // No `griddepcontrol.launch_dependents`: a dependent launches only once every CTA has exited.
  // The `out_tok` consumers that overlap through PDL (`mtp_prepare`, `dual_norm_cat`, the
  // embedding row gather) read it only after their own `griddepcontrol.wait`; the others are
  // stream-ordered.
}

// Zero-barrier 3-ring Multimem Lamport vocabulary-parallel greedy argmax:
// eliminates the GPU-wide arrival barrier, NVSwitch flag round-trip, and second `multimem.ld_reduce`
// round-trip in favor of a single one-way 8-byte `multimem.st` per `(row, split)` plus local L2
// polling across the `NRanks` fixed lanes of `slot = seq % 3`.
template <typename T, int NRanks>
__global__ void __launch_bounds__(kThreads) evoserve_all_reduce_argmax_lamport_kernel(
    const T* local_logits,
    uint32_t* __restrict__ out_tok,
    uint64_t* __restrict__ uc_lamport_base,
    uint64_t* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t vocab,
    int32_t splits) {
  constexpr int64_t kSlotKeys = static_cast<int64_t>(kLamportSlotBytes / sizeof(uint64_t));
  constexpr int64_t kLaneKeys = kSlotKeys / NRanks;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int nctas = static_cast<int>(gridDim.x);
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(kArrivalStride - nctas) + 1ULL) : 1ULL;

  // Before `griddepcontrol.wait` this grid reads and writes nothing: the logits and the module's
  // Lamport state are written within the step and become visible only after the wait, and the
  // Lamport lanes and `out_tok` may still be in use by a predecessor until then.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  uint64_t init_done;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(init_done) : "l"(lstate + 0));
  if (init_done == 0ULL) {
    const int64_t total_keys = 3LL * kSlotKeys;
    const int64_t fstride = static_cast<int64_t>(nctas) * kThreads;
    for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < total_keys; v += fstride) {
      uint64_t* p = uc_lamport_base + v;
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(kNotReady) : "memory");
    }
    gpu_mc_barrier(
        lstate + 3,
        lstate + 4,
        mc_init_flag,
        uc_init_flag,
        lstate + 0,
        1ULL,
        arrive_inc,
        static_cast<uint64_t>(kArrivalStride),
        static_cast<uint64_t>(NRanks));
  }

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  const int clear_slot = static_cast<int>((seq + 2ULL) % 3ULL);

  uint64_t* uc_slot = uc_lamport_base + static_cast<int64_t>(slot) * kSlotKeys;
  uint64_t* mc_slot = mc_lamport_base + static_cast<int64_t>(slot) * kSlotKeys;
  uint64_t* uc_clear = uc_lamport_base + static_cast<int64_t>(clear_slot) * kSlotKeys;

  const int64_t n_keys = (splits > 1) ? (rows * static_cast<int64_t>(splits)) : rows;

  // Step 1: scan local shard and broadcast each `(row, split)` key once over NVSwitch.
  if (splits > 1) {
    const int64_t row = static_cast<int64_t>(bid / splits);
    const int s = bid - static_cast<int>(row) * splits;
    const int64_t chunk = (((valid_cols + splits - 1) / splits) + 15) & ~15LL;
    const int64_t col_start = static_cast<int64_t>(s) * chunk;
    const int64_t col_end = (col_start + chunk < valid_cols) ? (col_start + chunk) : valid_cols;

    float best_v = -__int_as_float(0x7F800000);
    uint32_t best_i = 0xFFFFFFFFu;
    if (col_start < col_end) {
      scan_slice<T>(local_logits + row * shard_stride, col_start, col_end, rank_base, best_v, best_i);
    }
    const uint64_t local_key = block_reduce_key(best_v, best_i);
    if (tid == 0) {
      uint64_t* dst_mc = mc_slot + rank * kLaneKeys + row * splits + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;"
                   :: "l"(dst_mc), "l"(local_key)
                   : "memory");
#endif
    }
  } else {
    for (int64_t row = bid; row < rows; row += nctas) {
      float best_v = -__int_as_float(0x7F800000);
      uint32_t best_i = 0xFFFFFFFFu;
      if (valid_cols > 0) {
        scan_slice<T>(local_logits + row * shard_stride, 0, valid_cols, rank_base, best_v, best_i);
      }
      const uint64_t local_key = block_reduce_key(best_v, best_i);
      if (tid == 0) {
        uint64_t* dst_mc = mc_slot + rank * kLaneKeys + row;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;"
                     :: "l"(dst_mc), "l"(local_key)
                     : "memory");
#endif
      }
    }
  }

  // Step 2: clear `(seq + 2) % 3` across all `NRanks` lanes during NVSwitch flight time, then
  // advance the ring sequence once every warp has read `lstate` (zero atomic stall before clear).
  uint64_t clear_n_keys_raw;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_n_keys_raw)
               : "l"(lstate + 5 + clear_slot));
  const int64_t clear_n_keys = static_cast<int64_t>(clear_n_keys_raw);
  if (clear_n_keys > 0) {
    const int64_t cstride = static_cast<int64_t>(nctas) * kThreads;
    for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < clear_n_keys; v += cstride) {
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        uint64_t* p = uc_clear + static_cast<int64_t>(r) * kLaneKeys + v;
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(kNotReady) : "memory");
      }
    }
  }

  __syncthreads();
  uint64_t arrive_prev = 0ULL;
  if (tid == 0) {
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
  }

  // Step 3: poll all `NRanks` lanes in parallel (including self loopback so every `multimem.st`
  // from `seq` has landed locally before `seq + 1` resets this ring), reduce max, and write
  // `out_tok`.
  auto poll_all_ranks_max = [&](int64_t key_offset) -> uint64_t {
    const uint64_t* poll_p[NRanks];
    uint64_t vals[NRanks];
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      poll_p[r] = uc_slot + static_cast<int64_t>(r) * kLaneKeys + key_offset;
    }
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(vals[r]) : "l"(poll_p[r]));
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (vals[r] == kNotReady) {
        pending |= (1u << r);
      }
    }
    while (pending != 0u) {
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        if (pending & (1u << r)) {
          asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(vals[r]) : "l"(poll_p[r]));
        }
      }
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        if ((pending & (1u << r)) && vals[r] != kNotReady) {
          pending &= ~(1u << r);
        }
      }
    }
    uint64_t best = 0ULL;
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (vals[r] > best) {
        best = vals[r];
      }
    }
    return best;
  };

  if (splits > 1) {
    const int64_t row = static_cast<int64_t>(bid / splits);
    const int s = bid - static_cast<int>(row) * splits;
    if (s == 0 && tid < 32) {
      uint64_t key = (tid < splits) ? poll_all_ranks_max(row * splits + tid) : 0ULL;
#pragma unroll
      for (int d = kMaxSplits >> 1; d >= 1; d >>= 1) {
        const uint64_t other = shfl_xor_u64(key, d);
        if (other > key) {
          key = other;
        }
      }
      if (tid == 0) {
        const uint32_t winner = (key == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(key);
        out_tok[row] = (winner < vocab_u32) ? winner : 0u;
      }
    }
  } else {
    if (tid == 0) {
      for (int64_t row = bid; row < rows; row += nctas) {
        const uint64_t key = poll_all_ranks_max(row);
        const uint32_t winner = (key == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(key);
        out_tok[row] = (winner < vocab_u32) ? winner : 0u;
      }
    }
  }

  if (tid == 0 && arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(kArrivalStride)) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(n_keys))
                 : "memory");
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(lstate + 1), "l"(seq + 1ULL)
                 : "memory");
  }
}

// Distributed reduction of pre-computed per-rank `(f32_bits_val, global_idx)` I32 pairs
// (`[rows, 2]`) via ping-pong multicast `multimem.ld_reduce.max.u64` (non-2/4/8 rank fallback).
__global__ void __launch_bounds__(kThreads) evoserve_all_reduce_argmax_pairs_kernel(
    const int32_t* local_pairs,
    uint32_t* __restrict__ out_tok,
    uint64_t* __restrict__ uc_slot0,
    uint64_t* __restrict__ uc_slot1,
    uint64_t* __restrict__ mc_slot0,
    uint64_t* __restrict__ mc_slot1,
    uint64_t* __restrict__ mc_flag,
    uint64_t* __restrict__ local_flag,
    uint64_t* __restrict__ state_ptr,
    int64_t nranks,
    int64_t rows,
    int64_t vocab) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  uint64_t prev_seq = 0;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
               : "=l"(prev_seq)
               : "l"(state_ptr)
               : "memory");
  const uint64_t seq = prev_seq + 1ULL;
  uint64_t* uc_slot = (seq & 1ULL) ? uc_slot1 : uc_slot0;
  uint64_t* mc_slot = (seq & 1ULL) ? mc_slot1 : mc_slot0;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int nctas = static_cast<int>(gridDim.x);
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
  const int64_t stride = static_cast<int64_t>(nctas) * kThreads;

  for (int64_t row = static_cast<int64_t>(bid) * kThreads + tid; row < rows; row += stride) {
    const float v = __uint_as_float(static_cast<uint32_t>(local_pairs[row * 2 + 0]));
    const uint32_t idx = static_cast<uint32_t>(local_pairs[row * 2 + 1]);
    uc_slot[row] = (idx < vocab_u32) ? pack_argmax_key(v, idx) : 0ULL;
  }

  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(kArrivalStride - nctas) + 1ULL) : 1ULL;
  gpu_mc_barrier(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      arrive_inc,
      seq * static_cast<uint64_t>(kArrivalStride),
      seq * static_cast<uint64_t>(nranks));

  for (int64_t row = static_cast<int64_t>(bid) * kThreads + tid; row < rows; row += stride) {
    uint64_t key = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("multimem.ld_reduce.relaxed.sys.global.max.u64 %0, [%1];"
                 : "=l"(key)
                 : "l"(mc_slot + row)
                 : "memory");
#endif
    const uint32_t winner = (key == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(key);
    out_tok[row] = (winner < vocab_u32) ? winner : 0u;
  }
}

// Zero-barrier 3-ring Multimem Lamport reduction of pre-computed per-rank `(f32_bits_val,
// global_idx)` I32 pairs (`[rows, 2]`): replaces NCCL `all_gather` + `ReduceArgmax` in DSpark's
// Markov chain with one one-way 8-byte `multimem.st` per row + local L2 poll across `NRanks`.
// Shares the `builtin-kernels/all_reduce_argmax` Lamport ring state (`lstate`) with
// `evoserve_all_reduce_argmax_lamport_kernel`.
template <int NRanks>
__global__ void __launch_bounds__(kThreads) evoserve_all_reduce_argmax_pairs_lamport_kernel(
    const int32_t* local_pairs,
    uint32_t* __restrict__ out_tok,
    uint64_t* __restrict__ uc_lamport_base,
    uint64_t* __restrict__ mc_lamport_base,
    uint64_t* __restrict__ mc_init_flag,
    uint64_t* __restrict__ uc_init_flag,
    uint64_t* __restrict__ lstate,
    int64_t rank,
    int64_t rows,
    int64_t vocab) {
  constexpr int64_t kSlotKeys = static_cast<int64_t>(kLamportSlotBytes / sizeof(uint64_t));
  constexpr int64_t kLaneKeys = kSlotKeys / NRanks;

  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int nctas = static_cast<int>(gridDim.x);
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
  const uint64_t arrive_inc =
      (bid == 0) ? (static_cast<uint64_t>(kArrivalStride - nctas) + 1ULL) : 1ULL;
  const int64_t stride = static_cast<int64_t>(nctas) * kThreads;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  uint64_t init_done;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(init_done) : "l"(lstate + 0));
  if (init_done == 0ULL) {
    const int64_t total_keys = 3LL * kSlotKeys;
    for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < total_keys; v += stride) {
      uint64_t* p = uc_lamport_base + v;
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(kNotReady) : "memory");
    }
    gpu_mc_barrier(
        lstate + 3,
        lstate + 4,
        mc_init_flag,
        uc_init_flag,
        lstate + 0,
        1ULL,
        arrive_inc,
        static_cast<uint64_t>(kArrivalStride),
        static_cast<uint64_t>(NRanks));
  }

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(lstate + 1));
  const int slot = static_cast<int>(seq % 3ULL);
  const int clear_slot = static_cast<int>((seq + 2ULL) % 3ULL);

  uint64_t* uc_slot = uc_lamport_base + static_cast<int64_t>(slot) * kSlotKeys;
  uint64_t* mc_slot = mc_lamport_base + static_cast<int64_t>(slot) * kSlotKeys;
  uint64_t* uc_clear = uc_lamport_base + static_cast<int64_t>(clear_slot) * kSlotKeys;

  // Step 1: pack and broadcast each row's `(val, idx)` key once over NVSwitch.
  for (int64_t row = static_cast<int64_t>(bid) * kThreads + tid; row < rows; row += stride) {
    const float v = __uint_as_float(static_cast<uint32_t>(local_pairs[row * 2 + 0]));
    const uint32_t idx = static_cast<uint32_t>(local_pairs[row * 2 + 1]);
    const uint64_t local_key = (idx < vocab_u32) ? pack_argmax_key(v, idx) : 0ULL;
    uint64_t* dst_mc = mc_slot + rank * kLaneKeys + row;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;"
                 :: "l"(dst_mc), "l"(local_key)
                 : "memory");
#endif
  }

  // Step 2: clear `(seq + 2) % 3` during NVSwitch flight time.
  uint64_t clear_n_keys_raw;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_n_keys_raw)
               : "l"(lstate + 5 + clear_slot));
  const int64_t clear_n_keys = static_cast<int64_t>(clear_n_keys_raw);
  if (clear_n_keys > 0) {
    for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < clear_n_keys; v += stride) {
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        uint64_t* p = uc_clear + static_cast<int64_t>(r) * kLaneKeys + v;
        asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(kNotReady) : "memory");
      }
    }
  }

  __syncthreads();
  uint64_t arrive_prev = 0ULL;
  if (tid == 0) {
    asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;"
                 : "=l"(arrive_prev)
                 : "l"(lstate + 2), "l"(arrive_inc)
                 : "memory");
  }

  // Step 3: poll all `NRanks` lanes per row, reduce max, and write `out_tok`.
  for (int64_t row = static_cast<int64_t>(bid) * kThreads + tid; row < rows; row += stride) {
    const uint64_t* poll_p[NRanks];
    uint64_t vals[NRanks];
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      poll_p[r] = uc_slot + static_cast<int64_t>(r) * kLaneKeys + row;
    }
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(vals[r]) : "l"(poll_p[r]));
    }
    uint32_t pending = 0u;
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (vals[r] == kNotReady) {
        pending |= (1u << r);
      }
    }
    while (pending != 0u) {
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        if (pending & (1u << r)) {
          asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(vals[r]) : "l"(poll_p[r]));
        }
      }
#pragma unroll
      for (int r = 0; r < NRanks; ++r) {
        if ((pending & (1u << r)) && vals[r] != kNotReady) {
          pending &= ~(1u << r);
        }
      }
    }
    uint64_t best = 0ULL;
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      if (vals[r] > best) {
        best = vals[r];
      }
    }
    const uint32_t winner = (best == 0ULL) ? 0xFFFFFFFFu : ~static_cast<uint32_t>(best);
    out_tok[row] = (winner < vocab_u32) ? winner : 0u;
  }

  __syncthreads();
  if (tid == 0 && arrive_prev + arrive_inc == (seq + 1ULL) * static_cast<uint64_t>(kArrivalStride)) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(lstate + 5 + slot), "l"(static_cast<uint64_t>(rows))
                 : "memory");
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                 :: "l"(lstate + 1), "l"(seq + 1ULL)
                 : "memory");
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

int refuse(evoserve_all_reduce_argmax_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

int cached_sm_count() {
  static std::atomic<int> cached{0};
  int count = cached.load(std::memory_order_relaxed);
  if (count > 0) {
    return count;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
      count > 0) {
    cached.store(count, std::memory_order_relaxed);
    return count;
  }
  return 64;
}

template <typename T>
cudaError_t launch_typed(
    const evoserve_all_reduce_argmax_call* call,
    int grid,
    int32_t splits,
    cudaStream_t stream) {
  auto* uc_bytes = static_cast<uint8_t*>(call->unicast);
  auto* mc_bytes = static_cast<uint8_t*>(call->multicast);
  auto* local_bytes = static_cast<uint8_t*>(call->local);

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned int>(grid));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;

  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;

  const int64_t n_keys = (splits > 1) ? (call->rows * static_cast<int64_t>(splits)) : call->rows;
  const int64_t slot_keys = static_cast<int64_t>(kLamportSlotBytes / sizeof(uint64_t));
  if ((call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
      n_keys * call->ranks <= slot_keys) {
    auto* uc_lamport = reinterpret_cast<uint64_t*>(uc_bytes + kLamportOffset);
    auto* mc_lamport = reinterpret_cast<uint64_t*>(mc_bytes + kLamportOffset);
    auto* mc_init_flag = reinterpret_cast<uint64_t*>(mc_bytes + kLamportInitFlagOffset);
    auto* uc_init_flag = reinterpret_cast<uint64_t*>(uc_bytes + kLamportInitFlagOffset);
    auto* lstate = reinterpret_cast<uint64_t*>(local_bytes + kLamportLocalOffset);
    auto kernel = call->ranks == 2
                      ? evoserve_all_reduce_argmax_lamport_kernel<T, 2>
                      : (call->ranks == 4 ? evoserve_all_reduce_argmax_lamport_kernel<T, 4>
                                          : evoserve_all_reduce_argmax_lamport_kernel<T, 8>);
    return cudaLaunchKernelEx(
        &config,
        kernel,
        static_cast<const T*>(call->local_logits),
        static_cast<uint32_t*>(call->out_tok),
        uc_lamport,
        mc_lamport,
        mc_init_flag,
        uc_init_flag,
        lstate,
        call->rank,
        call->rows,
        call->shard_stride,
        call->valid_cols,
        call->rank_base,
        call->vocab,
        splits);
  }

  auto* uc_slot0 = reinterpret_cast<uint64_t*>(uc_bytes + kSlot0Offset);
  auto* uc_slot1 = reinterpret_cast<uint64_t*>(uc_bytes + kSlot1Offset);
  auto* mc_slot0 = reinterpret_cast<uint64_t*>(mc_bytes + kSlot0Offset);
  auto* mc_slot1 = reinterpret_cast<uint64_t*>(mc_bytes + kSlot1Offset);
  auto* mc_flag = reinterpret_cast<uint64_t*>(mc_bytes + kFlagOffset);
  auto* local_flag = reinterpret_cast<uint64_t*>(uc_bytes + kFlagOffset);
  auto* state_ptr = reinterpret_cast<uint64_t*>(local_bytes + kLocalStateOffset);

  return cudaLaunchKernelEx(
      &config,
      evoserve_all_reduce_argmax_kernel<T>,
      static_cast<const T*>(call->local_logits),
      static_cast<uint32_t*>(call->out_tok),
      uc_slot0,
      uc_slot1,
      mc_slot0,
      mc_slot1,
      mc_flag,
      local_flag,
      state_ptr,
      call->ranks,
      call->rows,
      call->shard_stride,
      call->valid_cols,
      call->rank_base,
      call->vocab,
      splits);
}

cudaError_t launch_pairs(
    const evoserve_all_reduce_argmax_call* call,
    int max_ctas,
    cudaStream_t stream) {
  auto* uc_bytes = static_cast<uint8_t*>(call->unicast);
  auto* mc_bytes = static_cast<uint8_t*>(call->multicast);
  auto* local_bytes = static_cast<uint8_t*>(call->local);

  const int64_t needed = (call->rows + kThreads - 1) / kThreads;
  const int grid = static_cast<int>(needed < max_ctas ? needed : max_ctas);

  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned int>(grid));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;

  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;

  const int64_t slot_keys = static_cast<int64_t>(kLamportSlotBytes / sizeof(uint64_t));
  if ((call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
      call->rows * call->ranks <= slot_keys) {
    auto* uc_lamport = reinterpret_cast<uint64_t*>(uc_bytes + kLamportOffset);
    auto* mc_lamport = reinterpret_cast<uint64_t*>(mc_bytes + kLamportOffset);
    auto* mc_init_flag = reinterpret_cast<uint64_t*>(mc_bytes + kLamportInitFlagOffset);
    auto* uc_init_flag = reinterpret_cast<uint64_t*>(uc_bytes + kLamportInitFlagOffset);
    auto* lstate = reinterpret_cast<uint64_t*>(local_bytes + kLamportLocalOffset);
    auto kernel = call->ranks == 2
                      ? evoserve_all_reduce_argmax_pairs_lamport_kernel<2>
                      : (call->ranks == 4 ? evoserve_all_reduce_argmax_pairs_lamport_kernel<4>
                                          : evoserve_all_reduce_argmax_pairs_lamport_kernel<8>);
    return cudaLaunchKernelEx(
        &config,
        kernel,
        static_cast<const int32_t*>(call->local_logits),
        static_cast<uint32_t*>(call->out_tok),
        uc_lamport,
        mc_lamport,
        mc_init_flag,
        uc_init_flag,
        lstate,
        call->rank,
        call->rows,
        call->vocab);
  }

  auto* uc_slot0 = reinterpret_cast<uint64_t*>(uc_bytes + kSlot0Offset);
  auto* uc_slot1 = reinterpret_cast<uint64_t*>(uc_bytes + kSlot1Offset);
  auto* mc_slot0 = reinterpret_cast<uint64_t*>(mc_bytes + kSlot0Offset);
  auto* mc_slot1 = reinterpret_cast<uint64_t*>(mc_bytes + kSlot1Offset);
  auto* mc_flag = reinterpret_cast<uint64_t*>(mc_bytes + kFlagOffset);
  auto* local_flag = reinterpret_cast<uint64_t*>(uc_bytes + kFlagOffset);
  auto* state_ptr = reinterpret_cast<uint64_t*>(local_bytes + kLocalStateOffset);

  return cudaLaunchKernelEx(
      &config,
      evoserve_all_reduce_argmax_pairs_kernel,
      static_cast<const int32_t*>(call->local_logits),
      static_cast<uint32_t*>(call->out_tok),
      uc_slot0,
      uc_slot1,
      mc_slot0,
      mc_slot1,
      mc_flag,
      local_flag,
      state_ptr,
      call->ranks,
      call->rows,
      call->vocab);
}

int launch_impl(evoserve_all_reduce_argmax_call* call, void* stream) {
  call->error[0] = '\0';
  if (call->rows <= 0) {
    return 0;
  }
  if (call->local_logits == nullptr || call->out_tok == nullptr || call->unicast == nullptr ||
      call->multicast == nullptr || call->local == nullptr) {
    return refuse(call, "all_reduce_argmax received a null device pointer");
  }
  if (static_cast<size_t>(call->region_bytes) < kMinRegionBytes ||
      static_cast<size_t>(call->local_bytes) < kMinLocalBytes) {
    return refuse(call, "all_reduce_argmax lays out 2.5 MiB + 256 bytes of its symmetric buffer and 512 bytes of the rank's own");
  }
  if (call->rows > kMaxSlotKeys) {
    return refuse(call, "all_reduce_argmax rows exceed 65536 multicast slot capacity");
  }
  if (call->ranks < 2) {
    return refuse(call, "all_reduce_argmax requires at least 2 ranks");
  }

  const int sm_count = cached_sm_count();
  const int max_ctas = (sm_count < kArrivalStride) ? sm_count : kArrivalStride;

  // Choose power-of-two `splits` in `[1, kMaxSplits]` for small batches so all SMs participate
  // in scanning the vocabulary shard while keeping `grid <= max_ctas` (strict co-residency for
  // the GPU-wide NVSwitch barrier).
  int32_t splits = 1;
  if (call->rows <= 64 && call->valid_cols >= 4096) {
    const int64_t budget = max_ctas / call->rows;
    while ((splits << 1) <= kMaxSplits && (splits << 1) <= budget &&
           call->rows * (splits << 1) <= kMaxSlotKeys) {
      splits <<= 1;
    }
  }
  const int grid = (splits > 1)
                       ? static_cast<int>(call->rows * splits)
                       : static_cast<int>(call->rows < max_ctas ? call->rows : max_ctas);

  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  cudaError_t err = cudaSuccess;
  switch (call->dtype) {
    case EVOSERVE_DTYPE_BF16:
      err = launch_typed<__nv_bfloat16>(call, grid, splits, cs);
      break;
    case EVOSERVE_DTYPE_F16:
      err = launch_typed<__half>(call, grid, splits, cs);
      break;
    case EVOSERVE_DTYPE_F32:
      err = launch_typed<float>(call, grid, splits, cs);
      break;
    case EVOSERVE_DTYPE_I32:
      err = launch_pairs(call, max_ctas, cs);
      break;
    default:
      return refuse(call, "all_reduce_argmax supports bf16, fp16, fp32 logits or i32 pairs");
  }
  if (err != cudaSuccess) {
    return refuse(call, cudaGetErrorString(err));
  }
  return 0;
}

}  // namespace

extern "C" int evoserve_launch(evoserve_all_reduce_argmax_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch_impl(call, stream);
  } catch (const std::exception& e) {
    return refuse(call, e.what());
  } catch (...) {
    return refuse(call, "all_reduce_argmax threw an unknown exception");
  }
}
