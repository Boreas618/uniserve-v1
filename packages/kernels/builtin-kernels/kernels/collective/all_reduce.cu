// SPDX-License-Identifier: Apache-2.0
//
// NVSwitch `multimem` All-Reduce module (`all_reduce`): in-place BF16 and FP32 sum reduction
// across an axis's ranks through a symmetric buffer of the axis (`collective::symmetric`), with
// single-packet GPU-aggregated NVSwitch barriers (`gpu_done` L2 broadcast), 256-bit `v4.u64`
// staging/writeback, full-duplex ping-pong `pipe2` two-shot Step 2, and Blackwell PDL.
//
// Symmetric buffer layout (`builtin-kernels/all_reduce`, `kRegionBytes` = 26 MiB + 256 B,
// `kLocalBytes` = 512 B):
//   region  [0, 1 MiB)        one-shot slot 0 (<= 1 MiB)
//           [1 MiB, 2 MiB)    one-shot slot 1 (<= 1 MiB)
//           [2 MiB, 26 MiB)   two-shot window (24 MiB, exit-barrier synchronized)
//           [26 MiB, +256)    barrier flags (+0 one-shot, +128 two-shot)
//   local   [0, 256)          one-shot state ([0] seq, [8] gpu_done, [16] CTA arrivals)
//           [256, 512)        two-shot state ([0] seq, [8] gpu_done, [16] CTA arrivals)
//
// `src` is written within the step and read after `griddepcontrol.wait` with ordinary coherent
// loads, so it is not `__restrict__`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "all_reduce.h"
#include "hlse_device.h"
#include "hlse_plan.h"

namespace {

// GPU-wide + NVSwitch single-packet barrier with L2 `gpu_done` broadcast so non-leader CTAs
// never saturate `.sys` polling traffic.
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
                   ::"l"(mc_flag)
                   : "memory");
      uint64_t v = 0;
      do {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(local_flag)
                     : "memory");
      } while (v < target_flag);
      asm volatile("st.release.gpu.global.u64 [%0], %1;"
                   ::"l"(gpu_done), "l"(target_flag)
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

__device__ __forceinline__ void copy_u4_256(
    uint4* dst, const uint4* src, int64_t n_u4, int32_t bid, int32_t tid, int32_t grid_x) {
  constexpr int kThreads = 512;
  const int64_t stride = static_cast<int64_t>(grid_x) * kThreads;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0u) &&
      ((n_u4 & 1LL) == 0LL)) {
    const int64_t n_u8 = n_u4 >> 1;
    int64_t v = static_cast<int64_t>(bid) * kThreads + tid;
    for (; v + stride < n_u8; v += 2 * stride) {
      uint64_t a0, b0, c0, d0, a1, b1, c1, d1;
      asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                   : "=l"(a0), "=l"(b0), "=l"(c0), "=l"(d0)
                   : "l"(src + (v << 1)));
      asm volatile("ld.global.v4.u64 {%0,%1,%2,%3}, [%4];"
                   : "=l"(a1), "=l"(b1), "=l"(c1), "=l"(d1)
                   : "l"(src + ((v + stride) << 1)));
      asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                   ::"l"(dst + (v << 1)), "l"(a0), "l"(b0), "l"(c0), "l"(d0)
                   : "memory");
      asm volatile("st.global.v4.u64 [%0], {%1,%2,%3,%4};"
                   ::"l"(dst + ((v + stride) << 1)), "l"(a1), "l"(b1), "l"(c1), "l"(d1)
                   : "memory");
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
  for (; v + stride < n_u4; v += 2 * stride) {
    uint4 x0 = src[v];
    uint4 x1 = src[v + stride];
    dst[v] = x0;
    dst[v + stride] = x1;
  }
  for (; v < n_u4; v += stride) {
    dst[v] = src[v];
  }
}

template <bool kBf16>
__device__ __forceinline__ void twoshot_reduce_broadcast_512(
    void* mc_buf, int64_t r_base, int64_t r_end, int32_t bid, int32_t tid, int32_t act) {
  constexpr int kThreads = 512;
  if (bid >= act) {
    return;
  }
  const int64_t stride = static_cast<int64_t>(act) * kThreads;
  for (int64_t v = r_base + static_cast<int64_t>(bid) * kThreads + tid; v < r_end; v += stride) {
    if constexpr (kBf16) {
      uint32_t* p = reinterpret_cast<uint32_t*>(mc_buf) + v * 4;
      uint32_t a, b, c, d;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(p));
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d));
    } else {
      float* p = reinterpret_cast<float*>(mc_buf) + v * 4;
      float fa, fb, fc, fd;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(fa), "=f"(fb), "=f"(fc), "=f"(fd)
                   : "l"(p));
      asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                   ::"l"(p), "f"(fa), "f"(fb), "f"(fc), "f"(fd));
    }
  }
}

}  // namespace

__global__ void __launch_bounds__(512) hlse_ar_oneshot_f32(
    const void* src_ptr,
    void* dst_ptr,
    void* uc_buf0,
    void* uc_buf1,
    void* mc_buf0,
    void* mc_buf1,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t nranks,
    int64_t n_elems,
    int32_t arrival_stride) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 512;
  const int64_t n_u4 = n_elems >> 2;

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;
  void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
  void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

  copy_u4_256(
      reinterpret_cast<uint4*>(uc_buf), reinterpret_cast<const uint4*>(src_ptr),
      n_u4, bid, tid, static_cast<int32_t>(gridDim.x));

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

  float* m = reinterpret_cast<float*>(mc_buf);
  float4* d = reinterpret_cast<float4*>(dst_ptr);
  int64_t v = static_cast<int64_t>(bid) * 512 + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    float x0, y0, z0, w0, x1, y1, z1, w1;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                 : "l"(m + v * 4));
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x1), "=f"(y1), "=f"(z1), "=f"(w1)
                 : "l"(m + (v + stride) * 4));
    d[v] = make_float4(x0, y0, z0, w0);
    d[v + stride] = make_float4(x1, y1, z1, w1);
  }
  if (v < n_u4) {
    float x0, y0, z0, w0;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x0), "=f"(y0), "=f"(z0), "=f"(w0)
                 : "l"(m + v * 4));
    d[v] = make_float4(x0, y0, z0, w0);
  }
}

__global__ void __launch_bounds__(512) hlse_ar_oneshot_bf16(
    const void* src_ptr,
    void* dst_ptr,
    void* uc_buf0,
    void* uc_buf1,
    void* mc_buf0,
    void* mc_buf1,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t nranks,
    int64_t n_elems,
    int32_t arrival_stride) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 512;
  const int64_t n_u4 = n_elems >> 3;

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;
  void* uc_buf = (seq & 1ULL) ? uc_buf1 : uc_buf0;
  void* mc_buf = (seq & 1ULL) ? mc_buf1 : mc_buf0;

  copy_u4_256(
      reinterpret_cast<uint4*>(uc_buf), reinterpret_cast<const uint4*>(src_ptr),
      n_u4, bid, tid, static_cast<int32_t>(gridDim.x));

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

  uint32_t* m = reinterpret_cast<uint32_t*>(mc_buf);
  uint4* d = reinterpret_cast<uint4*>(dst_ptr);
  int64_t v = static_cast<int64_t>(bid) * 512 + tid;
  for (; v + stride < n_u4; v += 2 * stride) {
    uint32_t a0, b0, c0, d0, a1, b1, c1, d1;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(m + v * 4));
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a1), "=r"(b1), "=r"(c1), "=r"(d1)
                 : "l"(m + (v + stride) * 4));
    d[v] = make_uint4(a0, b0, c0, d0);
    d[v + stride] = make_uint4(a1, b1, c1, d1);
  }
  if (v < n_u4) {
    uint32_t a0, b0, c0, d0;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(b0), "=r"(c0), "=r"(d0)
                 : "l"(m + v * 4));
    d[v] = make_uint4(a0, b0, c0, d0);
  }
}

template <bool kBf16>
__global__ void __launch_bounds__(512) hlse_ar_twoshot(
    const void* src_ptr,
    void* dst_ptr,
    void* uc_buf,
    void* mc_buf,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t r_base,
    int64_t r_end,
    int64_t nranks,
    int64_t n_elems,
    int32_t act) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t n_u4 = kBf16 ? (n_elems >> 3) : (n_elems >> 2);

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;

  uint4* u4 = reinterpret_cast<uint4*>(uc_buf);
  copy_u4_256(u4, reinterpret_cast<const uint4*>(src_ptr), n_u4, bid, tid,
              static_cast<int32_t>(gridDim.x));

  gpu_mc_barrier(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      1ULL,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

  twoshot_reduce_broadcast_512<kBf16>(mc_buf, r_base, r_end, bid, tid, act);

  const uint64_t arrive_inc2 =
      (bid == 0) ? (static_cast<uint64_t>(static_cast<int32_t>(gridDim.x) - act) + 1ULL) : 1ULL;
  gpu_mc_barrier_subset(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      act,
      arrive_inc2,
      (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  copy_u4_256(reinterpret_cast<uint4*>(dst_ptr), u4, n_u4, bid, tid,
              static_cast<int32_t>(gridDim.x));
}

namespace {

constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kOneShotOffset0 = 0;
constexpr int64_t kOneShotOffset1 = 2 * kMiB;
constexpr int64_t kOneShotMaxBytes = 1 * kMiB;
constexpr int64_t kTwoShotOffset = 4 * kMiB;
constexpr int64_t kTwoShotBytes = 24 * kMiB;
constexpr int64_t kFlagBaseOffset = 52 * kMiB;
constexpr int64_t kOneShotFlagOffset = 0;
constexpr int64_t kTwoShotFlagOffset = 128;
// Pooled `Fill::Zero` barrier buffer (`COLLECTIVE_BARRIER_BUFFER` in `core/collective.rs`).
constexpr int64_t kRegionBytes = kFlagBaseOffset + 384;
constexpr int64_t kLocalOneShotOffset = 0;
constexpr int64_t kLocalTwoShotOffset = 256;
constexpr int64_t kLocalBytes = 768;
constexpr unsigned kThreads = 512;
constexpr unsigned kBtThreads = 256;
constexpr int kMaxCtas = 128;

// Pooled `Fill::Bits16(0x8000)` 3-ring zero-barrier buffer (`COLLECTIVE_RING_BUFFER` in
// `core/collective.rs`, 3 x 20 MiB = 60 MiB region, 256 B local state):
//   [0, 60 MiB)     3 x 20 MiB slots (`slot = seq % 3`):
//                     - Lamport 1-shot uses `[0, 4 MiB)` (`NRanks` lanes, inline-cleared)
//                     - BT 2-shot uses `[0, 10 MiB)` Stage-1 + `[10 MiB, 20 MiB)` Stage-2 (inline-cleared)
//                     - Shared deferred-clear Lamport peers (`vocab_embedding`, `all_gather_rms_norm`)
//                       use `[0, 20 MiB - 1024)` payload + `[20 MiB - 1024, 20 MiB)` acks
//   local [0, 256)  shared ring state (`[0]` seq, `[1]` arrive, `[2..4]` deferred clear_n_u4)
constexpr int64_t kArLamportSlotBytes = 4LL * kMiB;
constexpr int64_t kArBtInBytes = 10LL * kMiB;
constexpr int64_t kArBtOutBytes = 10LL * kMiB;
constexpr int64_t kArBtSlotBytes = kArBtInBytes + kArBtOutBytes;  // 20 MiB
constexpr int64_t kArBtAckBytes = 1024LL;
constexpr int64_t kArBtPayloadBytes = kArBtSlotBytes - kArBtAckBytes;
constexpr int64_t kArBtOutOffsetU4 = kArBtInBytes >> 4;
constexpr int64_t kArBtRegionBytes = 3LL * kArBtSlotBytes;  // 60 MiB
constexpr int64_t kArBtLocalBytes = 256;

__device__ __forceinline__ uint32_t ar_scrub_nz_u32(uint32_t v) {
  const uint32_t lo = (v & 0xffffu) == 0x8000u ? 0u : (v & 0xffffu);
  const uint32_t hi = (v & 0xffff0000u) == 0x80000000u ? 0u : (v & 0xffff0000u);
  return lo | hi;
}

__device__ __forceinline__ uint4 ar_scrub_nz_u4(uint4 v) {
  return make_uint4(ar_scrub_nz_u32(v.x), ar_scrub_nz_u32(v.y),
                    ar_scrub_nz_u32(v.z), ar_scrub_nz_u32(v.w));
}

__device__ __forceinline__ uint64_t ar_scrub_nz_u64(uint64_t q) {
  constexpr uint64_t kSign = 0x8000800080008000ULL;
  constexpr uint64_t kLow = 0x7fff7fff7fff7fffULL;
  const uint64_t nz_mask = q & kSign & ~(((q & kLow) + kLow) & kSign);
  return q ^ nz_mask;
}

__device__ __forceinline__ bool ar_has_nz_u4(uint4 v) {
  const uint32_t m0 = (v.x ^ 0x80008000u);
  const uint32_t m1 = (v.y ^ 0x80008000u);
  const uint32_t m2 = (v.z ^ 0x80008000u);
  const uint32_t m3 = (v.w ^ 0x80008000u);
  const uint32_t z = ((m0 & 0xffffu) == 0u) | ((m0 >> 16) == 0u) |
                     ((m1 & 0xffffu) == 0u) | ((m1 >> 16) == 0u) |
                     ((m2 & 0xffffu) == 0u) | ((m2 >> 16) == 0u) |
                     ((m3 & 0xffffu) == 0u) | ((m3 >> 16) == 0u);
  return z != 0u;
}

__device__ __forceinline__ uint4 ar_ld_cs_u4(const uint4* p) {
  uint32_t a, b, c, d;
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(p));
  return make_uint4(a, b, c, d);
}

__device__ __forceinline__ uint4 ar_ld_relaxed_sys_u4(const uint4* p) {
  uint32_t a, b, c, d;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(p));
  return make_uint4(a, b, c, d);
}

__device__ __forceinline__ void ar_st_relaxed_sys_u4(uint4* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void ar_st_relaxed_gpu_nz_u4(uint4* p) {
  const uint32_t nz = 0x80008000u;
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
               ::"l"(p), "r"(nz)
               : "memory");
}

__device__ __forceinline__ void ar_multimem_st_u4(uint4* mc_p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
               ::"l"(mc_p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}

__device__ __forceinline__ void ar_push_256b_scrubbed(const uint4* src, uint4* dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t q0, q1, q2, q3;
  asm volatile("ld.global.cs.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
               : "l"(src));
  q0 = ar_scrub_nz_u64(q0);
  q1 = ar_scrub_nz_u64(q1);
  q2 = ar_scrub_nz_u64(q2);
  q3 = ar_scrub_nz_u64(q3);
  asm volatile("st.relaxed.sys.global.v4.u64 [%0], {%1,%2,%3,%4};"
               ::"l"(dst), "l"(q0), "l"(q1), "l"(q2), "l"(q3)
               : "memory");
#else
  ar_st_relaxed_sys_u4(dst, ar_scrub_nz_u4(ar_ld_cs_u4(src)));
  ar_st_relaxed_sys_u4(dst + 1, ar_scrub_nz_u4(ar_ld_cs_u4(src + 1)));
#endif
}

__device__ __forceinline__ void ar_add_bf16x8_to_f32(uint4 packed, float acc[8]) {
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p2[i]);
    acc[2 * i + 0] += f.x;
    acc[2 * i + 1] += f.y;
  }
}

__device__ __forceinline__ uint4 ar_pack_bf16x8(const float in[8]) {
  uint4 packed;
  __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p2[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
  }
  return packed;
}

template <int NRanks>
__device__ __forceinline__ uint4 ar_poll_reduce_canonical(
    uint4 x_self,
    const uint4* uc_slot,
    int32_t rank,
    int64_t lane_u4,
    int64_t off,
    bool scrub_out) {
  if constexpr (NRanks <= 4) {
    uint4 peers[NRanks - 1];
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      const int pr = (rank + 1 + i) & (NRanks - 1);
      peers[i] = ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(pr) * lane_u4 + off);
      if (ar_has_nz_u4(peers[i])) {
        pending |= (1u << i);
      }
    }
    while (pending != 0u) {
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          const int pr = (rank + 1 + i) & (NRanks - 1);
          peers[i] = ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(pr) * lane_u4 + off);
        }
      }
#pragma unroll
      for (int i = 0; i < NRanks - 1; ++i) {
        if ((pending & (1u << i)) && !ar_has_nz_u4(peers[i])) {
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
      ar_add_bf16x8_to_f32(v, acc);
    }
    const uint4 out = ar_pack_bf16x8(acc);
    return scrub_out ? ar_scrub_nz_u4(out) : out;
  } else {
    uint32_t pending = (1u << (NRanks - 1)) - 1u;
    while (pending != 0u) {
#pragma unroll 1
      for (int i = 0; i < NRanks - 1; ++i) {
        if (pending & (1u << i)) {
          const int pr = (rank + 1 + i) & (NRanks - 1);
          const uint4 v =
              ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(pr) * lane_u4 + off);
          if (!ar_has_nz_u4(v)) {
            pending &= ~(1u << i);
          }
        }
      }
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int r = 0; r < NRanks; ++r) {
      const uint4 v =
          (r == rank) ? x_self
                      : ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(r) * lane_u4 + off);
      ar_add_bf16x8_to_f32(v, acc);
    }
    const uint4 out = ar_pack_bf16x8(acc);
    return scrub_out ? ar_scrub_nz_u4(out) : out;
  }
}

// Zero-barrier 3-ring Multimem Lamport 1-shot BF16 All-Reduce (`NRanks * bytes <= 4 MiB`,
// pre-filled with `-0.0bf16` via `Fill::Bits16(0x8000)`, zero init barrier, canonical `0..NRanks-1`
// FP32 reduction, 256-bit GPU-scope prior-ring peer clears overlapped with NVSwitch transit).
template <int NRanks>
__global__ void __launch_bounds__(kBtThreads, 1) hlse_ar_lamport_bf16(
    void* x_ptr,
    void* bt_unicast,
    void* bt_multicast,
    uint64_t* bt_lstate,
    int64_t rank,
    int64_t n_u4) {
  constexpr int64_t kLaneU4 = (kArLamportSlotBytes / NRanks) >> 4;
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t rank32 = static_cast<int32_t>(rank);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBtThreads;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(bt_lstate + 0));
  const int slot = static_cast<int>(seq % 3ULL);
  const int clear_slot = (slot == 0) ? 2 : (slot - 1);

  uint4* x_u4 = reinterpret_cast<uint4*>(x_ptr);
  uint4* uc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(bt_unicast) + static_cast<int64_t>(slot) * kArBtSlotBytes);
  uint4* mc_slot = reinterpret_cast<uint4*>(
      static_cast<char*>(bt_multicast) + static_cast<int64_t>(slot) * kArBtSlotBytes);
  char* uc_clear_bytes =
      static_cast<char*>(bt_unicast) + static_cast<int64_t>(clear_slot) * kArBtSlotBytes;

  // Phase 1: broadcast all scrubbed vectors via `multimem.st` upfront; cache first vector in reg.
  const int64_t v0 = static_cast<int64_t>(bid) * kBtThreads + tid;
  uint4 x0_self = make_uint4(0u, 0u, 0u, 0u);
  if (v0 < n_u4) {
    x0_self = ar_scrub_nz_u4(x_u4[v0]);
    ar_multimem_st_u4(mc_slot + rank * kLaneU4 + v0, x0_self);
  }
  for (int64_t v = v0 + stride; v < n_u4; v += stride) {
    const uint4 xv = ar_scrub_nz_u4(x_u4[v]);
    ar_multimem_st_u4(mc_slot + rank * kLaneU4 + v, xv);
  }

  // Phase 2: if the preceding call on the shared ring used deferred clearing (`vocab_embedding` /
  // `all_gather_rms_norm`), clear its contiguous payload + per-rank acks in `clear_slot` during
  // NVSwitch transit; otherwise a single cached load sees 0 and skips immediately.
  uint64_t clear_n_u4_raw;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_n_u4_raw)
               : "l"(bt_lstate + 2 + clear_slot));
  const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
  if (clear_n_u4 > 0) {
    uint4* uc_clear = reinterpret_cast<uint4*>(uc_clear_bytes);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint64_t nz64 = 0x8000800080008000ULL;
    const int64_t clear_n_u8 = clear_n_u4 >> 1;
    for (int64_t v = v0; v < clear_n_u8; v += stride) {
      asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                   ::"l"(uc_clear + (v << 1)), "l"(nz64)
                   : "memory");
    }
    if ((clear_n_u4 & 1LL) != 0LL && bid == 0 && tid == 0) {
      ar_st_relaxed_gpu_nz_u4(uc_clear + (clear_n_u4 - 1));
    }
#else
    for (int64_t v = v0; v < clear_n_u4; v += stride) {
      ar_st_relaxed_gpu_nz_u4(uc_clear + v);
    }
#endif
    if (bid == 0 && tid < NRanks) {
      uint4* clear_ack = reinterpret_cast<uint4*>(uc_clear_bytes + kArBtPayloadBytes);
      ar_st_relaxed_gpu_nz_u4(clear_ack + tid);
    }
  }

  // Phase 3: poll peers, reduce canonically in FP32, write in-place, and inline-clear ALL `NRanks`
  // lanes (polling self's loopback lane first so NVSwitch self-loopback cannot land after clear).
  if (v0 < n_u4) {
    x_u4[v0] = ar_poll_reduce_canonical<NRanks>(x0_self, uc_slot, rank32, kLaneU4, v0, false);
    uint4 self_v = ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(rank32) * kLaneU4 + v0);
    while (ar_has_nz_u4(self_v)) {
      self_v = ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(rank32) * kLaneU4 + v0);
    }
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      ar_st_relaxed_gpu_nz_u4(uc_slot + static_cast<int64_t>(r) * kLaneU4 + v0);
    }
  }
  for (int64_t v = v0 + stride; v < n_u4; v += stride) {
    const uint4 xv = ar_scrub_nz_u4(x_u4[v]);
    x_u4[v] = ar_poll_reduce_canonical<NRanks>(xv, uc_slot, rank32, kLaneU4, v, false);
    uint4 self_v = ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(rank32) * kLaneU4 + v);
    while (ar_has_nz_u4(self_v)) {
      self_v = ar_ld_relaxed_sys_u4(uc_slot + static_cast<int64_t>(rank32) * kLaneU4 + v);
    }
#pragma unroll
    for (int r = 0; r < NRanks; ++r) {
      ar_st_relaxed_gpu_nz_u4(uc_slot + static_cast<int64_t>(r) * kLaneU4 + v);
    }
  }

  __syncthreads();
  if (tid == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(prev)
                 : "l"(bt_lstate + 1)
                 : "memory");
    if (prev + 1ULL == static_cast<uint64_t>(gridDim.x)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(bt_lstate + 1) : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(bt_lstate + 2 + clear_slot)
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(bt_lstate + 2 + slot) : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(bt_lstate + 0), "l"(seq + 1ULL)
                   : "memory");
    }
  }
}

// Zero-barrier 3-ring Peer-Unicast BT Two-Shot BF16 All-Reduce (`bytes <= 8 MiB`, `NRanks` in
// `{2, 4, 8}`): 256-bit `v4.u64` Stage-1 peer-unicast push into contiguous rank-owned slices ->
// canonical `0..NRanks-1` FP32 reduce + `multimem.st` Stage-2 broadcast + inline Stage-1 clears ->
// zero-barrier Stage-3 in-place writeback + inline Stage-2 clears.
template <int NRanks>
__global__ void __launch_bounds__(kBtThreads) hlse_ar_bt_twoshot_bf16(
    void* x_ptr,
    void* bt_unicast,
    void* bt_multicast,
    void* bt_peers,
    uint64_t* bt_lstate,
    int64_t bt_region_bytes,
    int64_t rank,
    int64_t n_u4,
    int64_t slice_u4) {
  constexpr int64_t kBtInLaneU4 = (kArBtInBytes / NRanks) >> 4;
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t rank32 = static_cast<int32_t>(rank);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kBtThreads;
  const int64_t v0 = static_cast<int64_t>(bid) * kBtThreads + tid;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  uint64_t seq;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(seq) : "l"(bt_lstate + 0));
  const int slot = static_cast<int>(seq % 3ULL);
  const int clear_slot = (slot == 0) ? 2 : (slot - 1);
  const int64_t slot_off = static_cast<int64_t>(slot) * kArBtSlotBytes;

  uint4* x_u4 = reinterpret_cast<uint4*>(x_ptr);
  uint4* uc_slot = reinterpret_cast<uint4*>(static_cast<char*>(bt_unicast) + slot_off);
  uint4* mc_stage2 =
      reinterpret_cast<uint4*>(static_cast<char*>(bt_multicast) + slot_off) + kArBtOutOffsetU4;
  uint4* uc_stage2 = uc_slot + kArBtOutOffsetU4;
  char* peers_slot = static_cast<char*>(bt_peers) + slot_off;

  // Clear any deferred-clear slot left by a preceding `vocab_embedding` / `all_gather_rms_norm`
  // call on the shared ring (zero work when the prior call cleared inline).
  uint64_t clear_n_u4_raw;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
               : "=l"(clear_n_u4_raw)
               : "l"(bt_lstate + 2 + clear_slot));
  const int64_t clear_n_u4 = static_cast<int64_t>(clear_n_u4_raw);
  if (clear_n_u4 > 0) {
    char* uc_clear_bytes =
        static_cast<char*>(bt_unicast) + static_cast<int64_t>(clear_slot) * kArBtSlotBytes;
    uint4* uc_clear = reinterpret_cast<uint4*>(uc_clear_bytes);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint64_t nz64 = 0x8000800080008000ULL;
    const int64_t clear_n_u8 = clear_n_u4 >> 1;
    for (int64_t v = v0; v < clear_n_u8; v += stride) {
      asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                   ::"l"(uc_clear + (v << 1)), "l"(nz64)
                   : "memory");
    }
    if ((clear_n_u4 & 1LL) != 0LL && bid == 0 && tid == 0) {
      ar_st_relaxed_gpu_nz_u4(uc_clear + (clear_n_u4 - 1));
    }
#else
    for (int64_t v = v0; v < clear_n_u4; v += stride) {
      ar_st_relaxed_gpu_nz_u4(uc_clear + v);
    }
#endif
    if (bid == 0 && tid < NRanks) {
      uint4* clear_ack = reinterpret_cast<uint4*>(uc_clear_bytes + kArBtPayloadBytes);
      ar_st_relaxed_gpu_nz_u4(clear_ack + tid);
    }
  }

  // Stage 1: push all remote peers' slices upfront via 256-bit `v4.u64` peer-unicast stores.
  const bool aligned_32 = ((reinterpret_cast<uintptr_t>(x_u4) & 31u) == 0u) && ((slice_u4 & 1LL) == 0LL);
  for (int i = 0; i < NRanks - 1; ++i) {
    const int pr = (rank32 + 1 + i) & (NRanks - 1);
    const int64_t p_start = static_cast<int64_t>(pr) * slice_u4;
    const int64_t p_end = (p_start + slice_u4 < n_u4) ? (p_start + slice_u4) : n_u4;
    const int64_t p_len = p_end - p_start;
    if (p_len <= 0) {
      continue;
    }
    uint4* dst_base =
        reinterpret_cast<uint4*>(peers_slot + static_cast<int64_t>(pr) * bt_region_bytes) +
        rank * kBtInLaneU4;
    if (aligned_32) {
      const int64_t p_u8 = p_len >> 1;
      for (int64_t v = v0; v < p_u8; v += stride) {
        const int64_t off = v << 1;
        ar_push_256b_scrubbed(x_u4 + p_start + off, dst_base + off);
      }
      if ((p_len & 1LL) != 0LL && bid == 0 && tid == 0) {
        const int64_t last = p_len - 1;
        ar_st_relaxed_sys_u4(dst_base + last, ar_scrub_nz_u4(ar_ld_cs_u4(x_u4 + p_start + last)));
      }
    } else {
      for (int64_t off = v0; off < p_len; off += stride) {
        ar_st_relaxed_sys_u4(dst_base + off, ar_scrub_nz_u4(ar_ld_cs_u4(x_u4 + p_start + off)));
      }
    }
  }

  // Stage 2: reduce own rank's slice canonically, broadcast via `multimem.st`, inline-clear Stage 1.
  const int64_t my_start = rank * slice_u4;
  const int64_t my_end = (my_start + slice_u4 < n_u4) ? (my_start + slice_u4) : n_u4;
  const int64_t my_len = my_end - my_start;
  for (int64_t off = v0; off < my_len; off += stride) {
    const uint4 x_self = ar_scrub_nz_u4(ar_ld_cs_u4(x_u4 + my_start + off));
    const uint4 rf =
        ar_poll_reduce_canonical<NRanks>(x_self, uc_slot, rank32, kBtInLaneU4, off, true);
    ar_multimem_st_u4(mc_stage2 + my_start + off, rf);
#pragma unroll
    for (int i = 0; i < NRanks - 1; ++i) {
      const int pr = (rank32 + 1 + i) & (NRanks - 1);
      ar_st_relaxed_gpu_nz_u4(uc_slot + static_cast<int64_t>(pr) * kBtInLaneU4 + off);
    }
  }

  // Stage 3: poll Stage-2 sums, inline-clear Stage 2, and write in-place (race-free: `uc_stage2[v]`
  // is produced only after every rank, including this one, has read `x_u4[v]` in Stage 1/2).
  for (int64_t v = v0; v < n_u4; v += stride) {
    uint4* p2 = uc_stage2 + v;
    uint4 xv = ar_ld_relaxed_sys_u4(p2);
    while (ar_has_nz_u4(xv)) {
      xv = ar_ld_relaxed_sys_u4(p2);
    }
    ar_st_relaxed_gpu_nz_u4(p2);
    x_u4[v] = xv;
  }

  __syncthreads();
  if (tid == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(prev)
                 : "l"(bt_lstate + 1)
                 : "memory");
    if (prev + 1ULL == static_cast<uint64_t>(gridDim.x)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(bt_lstate + 1) : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(bt_lstate + 2 + clear_slot)
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], 0;" ::"l"(bt_lstate + 2 + slot) : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(bt_lstate + 0), "l"(seq + 1ULL)
                   : "memory");
    }
  }
}

hlse::SmCountCache& sm_cache() {
  static hlse::SmCountCache cache;
  return cache;
}

int sms_count() {
  const int multiprocessors = sm_cache().current();
  if (multiprocessors <= 0) {
    return 0;
  }
  return multiprocessors < 256 ? multiprocessors : 256;
}

template <typename... Args>
cudaError_t launch_pdl_block(
    void (*kernel)(Args...), int grid, unsigned block, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(block, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t refuse(hlse_all_reduce_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

bool aligned(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; }

int ctas() {
  const int multiprocessors = sm_cache().current();
  if (multiprocessors <= 0) {
    return 0;
  }
  return multiprocessors < kMaxCtas ? multiprocessors : kMaxCtas;
}

template <typename... Args>
cudaError_t launch_pdl(void (*kernel)(Args...), int grid, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(grid), 1, 1);
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, args...);
}

int32_t launch(hlse_all_reduce_call* call, cudaStream_t stream) {
  if (call->count <= 0) {
    return 0;
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(call, "all_reduce lays out 52 MiB + 384 bytes of its symmetric buffer and 768 bytes of local state");
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "all_reduce meets two or more ranks");
  }
  if (!aligned(call->x)) {
    return refuse(call, "all_reduce requires 16-byte aligned operand storage");
  }

  bool is_bf16 = false;
  int64_t elem_bytes = 0;
  if (call->dtype == HLSE_DTYPE_BF16 && call->count % 8 == 0) {
    is_bf16 = true;
    elem_bytes = 2;
  } else if (call->dtype == HLSE_DTYPE_F32 && call->count % 4 == 0) {
    is_bf16 = false;
    elem_bytes = 4;
  } else {
    return refuse(call, "all_reduce multicast supports 16-byte-aligned BF16 or FP32 buffers");
  }

  const int grid = ctas();
  if (grid <= 0) {
    return refuse(call, "all_reduce cannot read the device's multiprocessors");
  }

  char* uc = static_cast<char*>(call->unicast);
  char* mc = static_cast<char*>(call->multicast);
  char* local = static_cast<char*>(call->local);
  const int64_t bytes = call->count * elem_bytes;

  // Zero-barrier 3-ring BF16 paths (`Fill::Bits16(0x8000)`, `NRanks in {2, 4, 8}`):
  // - 1-shot Multimem Lamport when `NRanks * bytes <= 4 MiB` (eliminates global barrier on decode)
  // - 2-shot peer-unicast BT when `bytes <= 8 MiB` (eliminates all 3 global barriers on large steps)
  if (is_bf16 &&
      (call->ranks == 2 || call->ranks == 4 || call->ranks == 8) &&
      call->bt_unicast != nullptr &&
      call->bt_multicast != nullptr &&
      call->bt_peers != nullptr &&
      call->bt_local != nullptr &&
      call->bt_region_bytes >= kArBtRegionBytes &&
      call->bt_local_bytes >= kArBtLocalBytes) {
    const int sms = sms_count();
    const int64_t n_u4 = call->count >> 3;
    if (sms > 0 && bytes * call->ranks <= kArLamportSlotBytes) {
      const int64_t needed = (n_u4 + kBtThreads - 1) / kBtThreads;
      const int lgrid = needed < 1 ? 1 : (needed < sms ? static_cast<int>(needed) : sms);
      auto* lstate = reinterpret_cast<uint64_t*>(call->bt_local);
      auto kernel = call->ranks == 2
                        ? hlse_ar_lamport_bf16<2>
                        : (call->ranks == 4 ? hlse_ar_lamport_bf16<4>
                                            : hlse_ar_lamport_bf16<8>);
      cudaError_t status = launch_pdl_block(
          kernel, lgrid, kBtThreads, stream, call->x, call->bt_unicast, call->bt_multicast,
          lstate, call->rank, n_u4);
      return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
    }
    if (sms > 0 && bytes <= kArBtOutBytes) {
      const int64_t slice_u4 = (((n_u4 + call->ranks - 1) / call->ranks) + 1LL) & ~1LL;
      if (slice_u4 <= ((kArBtInBytes / call->ranks) >> 4)) {
        const int64_t needed = (n_u4 + kBtThreads - 1) / kBtThreads;
        const int bgrid = needed < 1 ? 1 : (needed < sms ? static_cast<int>(needed) : sms);
        auto* lstate = reinterpret_cast<uint64_t*>(call->bt_local);
        auto kernel = call->ranks == 2
                          ? hlse_ar_bt_twoshot_bf16<2>
                          : (call->ranks == 4 ? hlse_ar_bt_twoshot_bf16<4>
                                              : hlse_ar_bt_twoshot_bf16<8>);
        cudaError_t status = launch_pdl_block(
            kernel, bgrid, kBtThreads, stream, call->x, call->bt_unicast, call->bt_multicast,
            call->bt_peers, lstate, call->bt_region_bytes, call->rank, n_u4, slice_u4);
        return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
      }
    }
  }

  if (bytes <= kOneShotMaxBytes) {
    auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagBaseOffset + kOneShotFlagOffset);
    auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagBaseOffset + kOneShotFlagOffset);
    auto* state = reinterpret_cast<uint64_t*>(local + kLocalOneShotOffset);
    auto kernel = is_bf16 ? hlse_ar_oneshot_bf16 : hlse_ar_oneshot_f32;
    const int64_t n_u4 = is_bf16 ? (call->count >> 3) : (call->count >> 2);
    const int64_t needed_ctas = (n_u4 + kThreads - 1) / kThreads;
    int oneshot_grid = needed_ctas < 1 ? 1 : (needed_ctas < grid ? static_cast<int>(needed_ctas) : grid);
    cudaError_t status = launch_pdl(
        kernel, oneshot_grid, stream, static_cast<const void*>(call->x), call->x,
        static_cast<void*>(uc + kOneShotOffset0), static_cast<void*>(uc + kOneShotOffset1),
        static_cast<void*>(mc + kOneShotOffset0), static_cast<void*>(mc + kOneShotOffset1),
        mc_flag, uc_flag, state, call->ranks, call->count, static_cast<int32_t>(grid));
    return status == cudaSuccess ? 0 : refuse(call, cudaGetErrorString(status));
  }

  auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagBaseOffset + kTwoShotFlagOffset);
  auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagBaseOffset + kTwoShotFlagOffset);
  auto* state = reinterpret_cast<uint64_t*>(local + kLocalTwoShotOffset);
  auto kernel = is_bf16 ? hlse_ar_twoshot<true> : hlse_ar_twoshot<false>;
  const int64_t chunk_elems = kTwoShotBytes / elem_bytes;
  for (int64_t offset_elems = 0; offset_elems < call->count; offset_elems += chunk_elems) {
    const int64_t this_elems =
        call->count - offset_elems < chunk_elems ? call->count - offset_elems : chunk_elems;
    const int64_t n_u4 = is_bf16 ? (this_elems >> 3) : (this_elems >> 2);
    const int64_t r_base = (call->rank * n_u4) / call->ranks;
    const int64_t r_end = ((call->rank + 1) * n_u4) / call->ranks;
    const int64_t max_len = (n_u4 + call->ranks - 1) / call->ranks;
    const int64_t waves = (max_len + kThreads - 1) / kThreads;
    const int32_t max_act = 64 < grid ? 64 : grid;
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
    const int64_t byte_offset = offset_elems * elem_bytes;
    char* slice = static_cast<char*>(call->x) + byte_offset;
    cudaError_t status = launch_pdl(
        kernel, grid, stream, static_cast<const void*>(slice), static_cast<void*>(slice),
        static_cast<void*>(uc + kTwoShotOffset), static_cast<void*>(mc + kTwoShotOffset),
        mc_flag, uc_flag, state, r_base, r_end, call->ranks, this_elems, act);
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_all_reduce_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch(call, static_cast<cudaStream_t>(stream));
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "all_reduce's launch failed without stating why");
  }
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch does first on the current
/// device, done before any capture of a launch. The module is issued as a collective, so the
/// entry runs nothing on the device (`plan->runs` stays 0); it reads the multiprocessor counts
/// every launch path sizes its grid by into their per-device caches, whatever the call's shape.
extern "C" int32_t hlse_plan(
    const hlse_all_reduce_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  (void)stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_all_reduce_call*>(call);
  if (ctas() <= 0 || sms_count() <= 0) {
    return refuse(reported, "all_reduce cannot read the device's multiprocessors");
  }
  return 0;
}
