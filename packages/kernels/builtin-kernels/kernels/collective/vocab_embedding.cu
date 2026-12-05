// SPDX-License-Identifier: Apache-2.0
//
// Sparse-owner 1-shot NVSwitch multicast vocabulary-parallel embedding (`vocab_embedding`):
// For each token `t`, only the single rank owning `ids[t] in [first, first + table_rows)` reads
// its embedding row (converting F32 <-> BF16 on the fly if `out_dtype != table_dtype`) and
// broadcasts it directly via `multimem.st` into `mc_buf[t, :]`; the other `nranks - 1` ranks do
// zero HBM reads and zero NVLink writes. Out-of-range IDs are zero-filled by rank 0.
//
// Shares `builtin-kernels/all_reduce`'s 24 MiB two-shot symmetric window (`[2 MiB, 26 MiB)`),
// `mc_flag2`/`uc_flag2` (`+26 MiB + 128`), and `state2` (`local + 256`) using the exact same
// per-call monotonic barrier protocol (`grid = ctas()`, `arrive += 2 * grid`, `flag += 2 * nranks`,
// `state2[0] = seq` written by Barrier 2's leader once all `grid` CTAs have arrived), requiring
// zero extra symmetric GPU memory and staying 100% hot-update safe.
//
// PDL safety: `ids` and `table` omit `__restrict__`/`__ldg` and are read only after
// `griddepcontrol.wait`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>

#include "vocab_embedding.h"
#include "hlse_plan.h"
#include "hlse_pdl.h"

namespace {

constexpr int64_t kMiB = 1024LL * 1024LL;
constexpr int64_t kTwoShotOffset = 2LL * kMiB;
constexpr int64_t kTwoShotBytes = 24LL * kMiB;
constexpr int64_t kFlagBaseOffset = kTwoShotOffset + kTwoShotBytes;
constexpr int64_t kTwoShotFlagOffset = 128;
constexpr int64_t kRegionBytes = kFlagBaseOffset + 256;
constexpr int64_t kLocalTwoShotOffset = 256;
constexpr int64_t kLocalBytes = 512;
constexpr int kThreads = 512;
constexpr int kMaxCtas = 128;

// Shared 3-ring zero-barrier Lamport buffer (`builtin-kernels/collective_lamport`,
// `Fill::Bits16(0x8000)`): three 10 MiB slots (payload `[0, 10 MiB - 1024)` + per-rank 16-byte
// acks `[10 MiB - 1024, 10 MiB)`) and 256 B local state, shared seamlessly with
// `all_gather_rms_norm` under identical `grid = ctas() <= 128` arrival strides.
constexpr int64_t kLamportSlotBytes = 10LL * kMiB;
constexpr int64_t kLamportAckBytes = 1024LL;
constexpr int64_t kLamportPayloadBytes = kLamportSlotBytes - kLamportAckBytes;
constexpr int64_t kLamportRegionBytes = 3LL * kLamportSlotBytes;
constexpr int64_t kLamportLocalBytes = 256LL;
constexpr int64_t kLamportMaxRanks = kLamportAckBytes / 16LL;

__device__ __forceinline__ void pin_before_wait(uint32_t dep, uint64_t never) {
#if __CUDA_ARCH__ >= 900
  asm volatile(
      "{ .reg .pred a, b; setp.eq.u64 a, %1, 0; setp.eq.u32 b, %0, 1; "
      "and.pred a, a, b; @a trap; }"
      ::"r"(dep), "l"(never)
      : "memory");
#else
  (void)dep;
  (void)never;
#endif
}

template <typename T>
__device__ __forceinline__ uint64_t launder_addr(const T* p) {
  uint64_t addr = reinterpret_cast<uint64_t>(p);
  asm volatile("" : "+l"(addr));
  return addr;
}

__device__ __forceinline__ uint64_t ld_global_u64(uint64_t addr) {
  uint64_t v;
  asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory");
  return v;
}

template <typename IndexT>
__device__ __forceinline__ int64_t ld_global_index(const IndexT* ptr) {
  const uint64_t addr = launder_addr(ptr);
  if constexpr (sizeof(IndexT) == 8) {
    int64_t v;
    asm("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(addr));
    return v;
  } else if constexpr (static_cast<IndexT>(-1) < static_cast<IndexT>(0)) {
    int32_t v;
    asm("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(addr));
    return static_cast<int64_t>(v);
  } else {
    uint32_t v;
    asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(addr));
    return static_cast<int64_t>(v);
  }
}

__device__ __forceinline__ uint4 ld_global_u4(const uint4* ptr) {
  const uint64_t addr = launder_addr(ptr);
  uint4 v;
  asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(addr));
  return v;
}

__device__ __forceinline__ float4 ld_global_f4(const float4* ptr) {
  const uint64_t addr = launder_addr(ptr);
  float4 v;
  asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
      : "l"(addr));
  return v;
}

__device__ __forceinline__ uint2 ld_global_u2(const uint2* ptr) {
  const uint64_t addr = launder_addr(ptr);
  uint2 v;
  asm("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(addr));
  return v;
}

__device__ __forceinline__ uint4 ld_volatile_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u4(uint4* ptr, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};"
               ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

template <bool kOutBf16>
__device__ __forceinline__ uint32_t scrub_sentinel_u32(uint32_t v) {
  if constexpr (kOutBf16) {
    const uint32_t lo = ((v & 0xFFFFu) == 0x8000u) ? 0u : (v & 0xFFFFu);
    const uint32_t hi = ((v & 0xFFFF0000u) == 0x80000000u) ? 0u : (v & 0xFFFF0000u);
    return lo | hi;
  } else {
    return (v == 0x80008000u) ? 0u : v;
  }
}

template <bool kOutBf16>
__device__ __forceinline__ uint4 scrub_sentinel_u4(uint4 v) {
  v.x = scrub_sentinel_u32<kOutBf16>(v.x);
  v.y = scrub_sentinel_u32<kOutBf16>(v.y);
  v.z = scrub_sentinel_u32<kOutBf16>(v.z);
  v.w = scrub_sentinel_u32<kOutBf16>(v.w);
  return v;
}

template <bool kOutBf16>
__device__ __forceinline__ bool has_sentinel_u4(uint4 v) {
  if constexpr (kOutBf16) {
    auto has_nz = [](uint32_t x) -> bool {
      return ((x & 0xFFFFu) == 0x8000u) || ((x & 0xFFFF0000u) == 0x80000000u);
    };
    return has_nz(v.x) || has_nz(v.y) || has_nz(v.z) || has_nz(v.w);
  } else {
    return (v.x == 0x80008000u) || (v.y == 0x80008000u) ||
           (v.z == 0x80008000u) || (v.w == 0x80008000u);
  }
}

__device__ __forceinline__ void gpu_mc_barrier_cta0(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t target_arrive,
    uint64_t target_flag) {
  if (threadIdx.x == 0) {
    if (blockIdx.x == 0) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(local_arrive), "l"(target_arrive)
                   : "memory");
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

__device__ __forceinline__ void gpu_mc_barrier_all(
    uint64_t* local_arrive,
    uint64_t* gpu_done,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* seq_update_ptr,
    uint64_t new_seq,
    uint64_t target_arrive,
    uint64_t target_flag) {
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(prev)
                 : "l"(local_arrive)
                 : "memory");
    if (prev + 1ULL == target_arrive) {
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

__device__ __forceinline__ void copy_u4_256(
    uint4* dst, const uint4* src, int64_t n_u4, int32_t bid, int32_t tid, int32_t grid_x) {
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

__device__ __forceinline__ void mc_store_u4(uint32_t* dst, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               ::"l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

}  // namespace

// Modes:
//   kTableBf16 = false, kOutBf16 = false -> F32 -> F32  (row_u4 = hidden / 4)
//   kTableBf16 = false, kOutBf16 = true  -> F32 -> BF16 (row_u4 = hidden / 8)
//   kTableBf16 = true,  kOutBf16 = true  -> BF16 -> BF16 (row_u4 = hidden / 8)
//   kTableBf16 = true,  kOutBf16 = false -> BF16 -> F32 (row_u4 = hidden / 4)
template <typename IndexT, bool kTableBf16, bool kOutBf16>
__global__ void __launch_bounds__(kThreads) hlse_vocab_embedding_kernel(
    const IndexT* ids,
    const void* table_ptr,
    void* out_ptr,
    void* uc_buf,
    void* mc_buf,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t tokens,
    int64_t hidden,
    int64_t first,
    int64_t table_rows,
    int64_t vocab,
    int32_t tiles_per_row) {
  // The embedding table is a model parameter, which no kernel of a step writes.
  HLSE_PDL_CONSTANT(table_ptr);
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row_u4 = kOutBf16 ? (hidden >> 3) : (hidden >> 2);
  const int64_t total_u4 = tokens * row_u4;

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint64_t seq = state_ptr[0] + 1ULL;

  // Barrier 1 (CTA-0 immediate): ensures every peer finished reading `kTwoShotOffset` from any
  // preceding `all_reduce` or `vocab_embedding` call.
  gpu_mc_barrier_cta0(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL - 1ULL) * static_cast<uint64_t>(nranks));

  // Step 1: Only the owning rank broadcasts each token's row into `mc_buf`; rank 0 zeros OOB IDs.
  uint32_t* mc_u32 = reinterpret_cast<uint32_t*>(mc_buf);
  const int64_t total_tiles = tokens * static_cast<int64_t>(tiles_per_row);
  const int64_t tile_u4 = (row_u4 + tiles_per_row - 1) / tiles_per_row;

  for (int64_t work = bid; work < total_tiles; work += gridDim.x) {
    const int64_t tok = work / tiles_per_row;
    const int64_t sub = work - tok * tiles_per_row;
    const int64_t raw_id = static_cast<int64_t>(ids[tok]);
    const int64_t local = raw_id - first;
    const bool owned = (local >= 0) && (local < table_rows);
    const bool oob_zero = (!owned) && (rank == 0) && (raw_id < 0 || raw_id >= vocab);
    if (!owned && !oob_zero) {
      continue;
    }

    const int64_t u_start = sub * tile_u4;
    const int64_t u_end = (u_start + tile_u4 < row_u4) ? (u_start + tile_u4) : row_u4;
    const int64_t dst_row_u4 = tok * row_u4;

    if (oob_zero) {
      const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        mc_store_u4(mc_u32 + (dst_row_u4 + u) * 4, zero);
      }
    } else if constexpr (kTableBf16 == kOutBf16) {
      const uint4* src_row = reinterpret_cast<const uint4*>(table_ptr) + local * row_u4;
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        mc_store_u4(mc_u32 + (dst_row_u4 + u) * 4, src_row[u]);
      }
    } else if constexpr (!kTableBf16 && kOutBf16) {
      // F32 table -> BF16 output (each uint4 output = 8 BF16 from 2 float4 inputs).
      const float4* src_row = reinterpret_cast<const float4*>(table_ptr) + local * (hidden >> 2);
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        const float4 f0 = src_row[u << 1];
        const float4 f1 = src_row[(u << 1) + 1];
        uint4 packed;
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
        p2[0] = __floats2bfloat162_rn(f0.x, f0.y);
        p2[1] = __floats2bfloat162_rn(f0.z, f0.w);
        p2[2] = __floats2bfloat162_rn(f1.x, f1.y);
        p2[3] = __floats2bfloat162_rn(f1.z, f1.w);
        mc_store_u4(mc_u32 + (dst_row_u4 + u) * 4, packed);
      }
    } else {
      // BF16 table -> F32 output (each uint4 output = 4 F32 from 1 uint2 BF16x4 input).
      const uint2* src_row = reinterpret_cast<const uint2*>(table_ptr) + local * (hidden >> 2);
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        const uint2 bv = src_row[u];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const uint4 out_v = make_uint4(
            __float_as_uint(f0.x), __float_as_uint(f0.y),
            __float_as_uint(f1.x), __float_as_uint(f1.y));
        mc_store_u4(mc_u32 + (dst_row_u4 + u) * 4, out_v);
      }
    }
  }

  // Barrier 2: all `gridDim.x` CTAs arrive, advancing `state_ptr[0] = seq` once every CTA has
  // read the prior `state_ptr[0]` and every rank's rows have landed in `uc_buf`.
  gpu_mc_barrier_all(
      state_ptr + 16,
      state_ptr + 8,
      mc_flag,
      local_flag,
      state_ptr,
      seq,
      (seq * 2ULL) * static_cast<uint64_t>(gridDim.x),
      (seq * 2ULL) * static_cast<uint64_t>(nranks));

  // Step 2: 256-bit copy from L2-hot `uc_buf` into `out_ptr`.
  copy_u4_256(
      reinterpret_cast<uint4*>(out_ptr), reinterpret_cast<const uint4*>(uc_buf),
      total_u4, bid, tid, static_cast<int32_t>(gridDim.x));
}

// Zero-barrier 3-ring Lamport sparse-owner NVSwitch vocabulary-parallel embedding:
// eliminates both global NVSwitch barriers by scrubbing the `0x8000` (BF16) / `0x80008000` (F32)
// sentinel on `multimem.st` publish, emitting a 16-byte per-rank arrival ack in CTA 0 so even
// ranks that own zero tokens in a step synchronize ring slot reuse safely, and polling local
// unicast memory directly into `out`.
template <typename IndexT, bool kTableBf16, bool kOutBf16>
__global__ void __launch_bounds__(kThreads) hlse_vocab_embedding_lamport_kernel(
    const IndexT* ids,
    const void* table_ptr,
    void* out_ptr,
    void* uc_base,
    void* mc_base,
    uint64_t* lamport_state,
    int64_t rank,
    int64_t nranks,
    int64_t tokens,
    int64_t hidden,
    int64_t first,
    int64_t table_rows,
    int64_t vocab,
    int32_t tiles_per_row) {
  // The embedding table is a model parameter, which no kernel of a step writes.
  HLSE_PDL_CONSTANT(table_ptr);
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row_u4 = kOutBf16 ? (hidden >> 3) : (hidden >> 2);
  const int64_t total_u4 = tokens * row_u4;

  // Pin one read-only static table word above `griddepcontrol.wait` for PDL overlap.
  const uint32_t table_probe =
      (table_rows > 0) ? __ldg(reinterpret_cast<const uint32_t*>(table_ptr)) : 0u;
  pin_before_wait(table_probe, reinterpret_cast<uint64_t>(table_ptr));

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const uint64_t seq = ld_global_u64(launder_addr(lamport_state + 0));
  const int32_t slot = static_cast<int32_t>(seq % 3ULL);
  const int32_t clear_slot = static_cast<int32_t>((seq + 2ULL) % 3ULL);
  const int64_t prev_n_u4 =
      static_cast<int64_t>(ld_global_u64(launder_addr(lamport_state + 2 + clear_slot)));

  char* mc_slot_bytes = static_cast<char*>(mc_base) + static_cast<int64_t>(slot) * kLamportSlotBytes;
  char* uc_slot_bytes = static_cast<char*>(uc_base) + static_cast<int64_t>(slot) * kLamportSlotBytes;
  char* uc_clear_bytes =
      static_cast<char*>(uc_base) + static_cast<int64_t>(clear_slot) * kLamportSlotBytes;

  // Publish this rank's 16-byte arrival ack immediately in CTA 0 so peers know this rank has
  // exited call `seq - 1` (and cleared `seq - 2`) even when this rank owns zero tokens in `seq`.
  if (bid == 0 && tid == 0) {
    uint32_t* mc_ack =
        reinterpret_cast<uint32_t*>(mc_slot_bytes + kLamportPayloadBytes) + rank * 4;
    mc_store_u4(mc_ack, make_uint4(1u, 1u, 1u, 1u));
  }

  // Step 1: Only the owning rank broadcasts each token's scrubbed row into `mc_slot`; rank 0
  // broadcasts zeros for OOB IDs.
  uint32_t* mc_u32 = reinterpret_cast<uint32_t*>(mc_slot_bytes);
  const int64_t total_tiles = tokens * static_cast<int64_t>(tiles_per_row);
  const int64_t tile_u4 = (row_u4 + tiles_per_row - 1) / tiles_per_row;

  for (int64_t work = bid; work < total_tiles; work += gridDim.x) {
    const int64_t tok = work / tiles_per_row;
    const int64_t sub = work - tok * tiles_per_row;
    const int64_t raw_id = ld_global_index(ids + tok);
    const int64_t local = raw_id - first;
    const bool owned = (local >= 0) && (local < table_rows);
    const bool oob_zero = (!owned) && (rank == 0) && (raw_id < 0 || raw_id >= vocab);
    if (!owned && !oob_zero) {
      continue;
    }

    const int64_t u_start = sub * tile_u4;
    const int64_t u_end = (u_start + tile_u4 < row_u4) ? (u_start + tile_u4) : row_u4;
    const int64_t dst_row_u4 = tok * row_u4;

    if (oob_zero) {
      const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        mc_store_u4(mc_u32 + (dst_row_u4 + u) * 4, zero);
      }
    } else if constexpr (kTableBf16 == kOutBf16) {
      const uint4* src_row = reinterpret_cast<const uint4*>(table_ptr) + local * row_u4;
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        mc_store_u4(
            mc_u32 + (dst_row_u4 + u) * 4, scrub_sentinel_u4<kOutBf16>(ld_global_u4(src_row + u)));
      }
    } else if constexpr (!kTableBf16 && kOutBf16) {
      const float4* src_row = reinterpret_cast<const float4*>(table_ptr) + local * (hidden >> 2);
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        const float4 f0 = ld_global_f4(src_row + (u << 1));
        const float4 f1 = ld_global_f4(src_row + (u << 1) + 1);
        uint4 packed;
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
        p2[0] = __floats2bfloat162_rn(f0.x, f0.y);
        p2[1] = __floats2bfloat162_rn(f0.z, f0.w);
        p2[2] = __floats2bfloat162_rn(f1.x, f1.y);
        p2[3] = __floats2bfloat162_rn(f1.z, f1.w);
        mc_store_u4(mc_u32 + (dst_row_u4 + u) * 4, scrub_sentinel_u4<true>(packed));
      }
    } else {
      const uint2* src_row = reinterpret_cast<const uint2*>(table_ptr) + local * (hidden >> 2);
      for (int64_t u = u_start + tid; u < u_end; u += kThreads) {
        const uint2 bv = ld_global_u2(src_row + u);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const uint4 out_v = make_uint4(
            __float_as_uint(f0.x), __float_as_uint(f0.y),
            __float_as_uint(f1.x), __float_as_uint(f1.y));
        mc_store_u4(mc_u32 + (dst_row_u4 + u) * 4, scrub_sentinel_u4<false>(out_v));
      }
    }
  }

  // Step 2: Reset `clear_slot` payload + ack entries to `0x80008000` during NVSwitch transit
  // (256-bit GPU-scope L2 stores on sm_100a). Safe before polling `slot`: this rank already
  // observed every payload word and every rank's `uc_ack` in `clear_slot` before exiting `seq - 1`.
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  if (prev_n_u4 > 0) {
    uint4* clear_u4 = reinterpret_cast<uint4*>(uc_clear_bytes);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint64_t s64 = 0x8000800080008000ULL;
    const int64_t prev_n_u8 = prev_n_u4 >> 1;
    for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < prev_n_u8; v += stride) {
      asm volatile("st.relaxed.gpu.global.v4.u64 [%0], {%1,%1,%1,%1};"
                   ::"l"(clear_u4 + (v << 1)), "l"(s64)
                   : "memory");
    }
    if ((prev_n_u4 & 1LL) != 0LL && bid == 0 && tid == 0) {
      st_relaxed_gpu_u4(
          clear_u4 + (prev_n_u4 - 1), make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u));
    }
#else
    const uint4 sentinel = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
    for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < prev_n_u4; v += stride) {
      st_relaxed_gpu_u4(clear_u4 + v, sentinel);
    }
#endif
  }
  if (bid == 0 && tid < nranks) {
    uint4* clear_ack = reinterpret_cast<uint4*>(uc_clear_bytes + kLamportPayloadBytes);
    st_relaxed_gpu_u4(
        clear_ack + tid, make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u));
  }

  // Step 3: Zero-barrier poll from local `uc_slot` straight into `out_ptr`.
  const uint4* uc_u4 = reinterpret_cast<const uint4*>(uc_slot_bytes);
  uint4* out_u4 = reinterpret_cast<uint4*>(out_ptr);
  for (int64_t v = static_cast<int64_t>(bid) * kThreads + tid; v < total_u4; v += stride) {
    uint4 val;
    do {
      val = ld_volatile_u4(uc_u4 + v);
    } while (has_sentinel_u4<kOutBf16>(val));
    out_u4[v] = val;
  }

  // Wait for every rank's arrival ack in CTA 0 so `seq + 1` cannot reset `uc_clear_ack` before
  // all ranks' `mc_ack` writes for `slot` have landed.
  if (bid == 0 && tid < nranks) {
    const uint4* uc_ack = reinterpret_cast<const uint4*>(uc_slot_bytes + kLamportPayloadBytes);
    uint4 ack;
    do {
      ack = ld_volatile_u4(uc_ack + tid);
    } while (has_sentinel_u4<false>(ack));
  }

  // Step 4: Local GPU-only arrival advances `seq` once every CTA has read the old `seq` and
  // finished clearing `clear_slot`.
  __syncthreads();
  if (tid == 0) {
    uint64_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;"
                 : "=l"(prev)
                 : "l"(lamport_state + 1)
                 : "memory");
    if (prev + 1ULL == (seq + 1ULL) * static_cast<uint64_t>(gridDim.x)) {
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(lamport_state + 2 + slot), "l"(static_cast<uint64_t>(total_u4))
                   : "memory");
      asm volatile("st.relaxed.gpu.global.u64 [%0], %1;"
                   ::"l"(lamport_state + 0), "l"(seq + 1ULL)
                   : "memory");
    }
  }
}

namespace {

int32_t refuse(hlse_vocab_embedding_call* call, const char* message) {
  std::snprintf(call->error, sizeof(call->error), "%s", message);
  return 1;
}

bool aligned(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) % 16 == 0; }

int ctas() {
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
    cached = multiprocessors < kMaxCtas ? multiprocessors : kMaxCtas;
    counts[device].store(cached, std::memory_order_relaxed);
  }
  return cached;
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

template <typename IndexT>
cudaError_t dispatch_dtypes(
    bool table_bf16,
    bool out_bf16,
    int grid,
    cudaStream_t stream,
    const IndexT* ids,
    const void* table_ptr,
    void* out_ptr,
    void* uc_buf,
    void* mc_buf,
    uint64_t* mc_flag,
    uint64_t* uc_flag,
    uint64_t* state,
    int64_t rank,
    int64_t nranks,
    int64_t tokens,
    int64_t hidden,
    int64_t first,
    int64_t table_rows,
    int64_t vocab,
    int32_t tiles_per_row) {
  auto kernel =
      (!table_bf16 && !out_bf16)
          ? hlse_vocab_embedding_kernel<IndexT, false, false>
          : ((!table_bf16 && out_bf16)
                 ? hlse_vocab_embedding_kernel<IndexT, false, true>
                 : ((table_bf16 && out_bf16)
                        ? hlse_vocab_embedding_kernel<IndexT, true, true>
                        : hlse_vocab_embedding_kernel<IndexT, true, false>));
  return launch_pdl(
      kernel, grid, stream, ids, table_ptr, out_ptr, uc_buf, mc_buf, mc_flag, uc_flag, state,
      rank, nranks, tokens, hidden, first, table_rows, vocab, tiles_per_row);
}

template <typename IndexT>
cudaError_t dispatch_dtypes_lamport(
    bool table_bf16,
    bool out_bf16,
    int grid,
    cudaStream_t stream,
    const IndexT* ids,
    const void* table_ptr,
    void* out_ptr,
    void* uc_base,
    void* mc_base,
    uint64_t* lamport_state,
    int64_t rank,
    int64_t nranks,
    int64_t tokens,
    int64_t hidden,
    int64_t first,
    int64_t table_rows,
    int64_t vocab,
    int32_t tiles_per_row) {
  auto kernel =
      (!table_bf16 && !out_bf16)
          ? hlse_vocab_embedding_lamport_kernel<IndexT, false, false>
          : ((!table_bf16 && out_bf16)
                 ? hlse_vocab_embedding_lamport_kernel<IndexT, false, true>
                 : ((table_bf16 && out_bf16)
                        ? hlse_vocab_embedding_lamport_kernel<IndexT, true, true>
                        : hlse_vocab_embedding_lamport_kernel<IndexT, true, false>));
  return launch_pdl(
      kernel, grid, stream, ids, table_ptr, out_ptr, uc_base, mc_base, lamport_state, rank, nranks,
      tokens, hidden, first, table_rows, vocab, tiles_per_row);
}

int32_t launch(hlse_vocab_embedding_call* call, cudaStream_t stream) {
  if (call->tokens <= 0) {
    return 0;
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "vocab_embedding requires two or more ranks");
  }
  if (call->hidden <= 0 || call->hidden % 8 != 0) {
    return refuse(call, "vocab_embedding requires hidden a positive multiple of 8");
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(
        call, "vocab_embedding requires all_reduce's 26 MiB + 256 B symmetric buffer and 512 B local state");
  }
  if (!aligned(call->table) || !aligned(call->out)) {
    return refuse(call, "vocab_embedding requires 16-byte aligned table and out");
  }
  bool table_bf16 = false;
  if (call->table_dtype == HLSE_DTYPE_BF16) {
    table_bf16 = true;
  } else if (call->table_dtype != HLSE_DTYPE_F32) {
    return refuse(call, "vocab_embedding supports F32 or BF16 table");
  }
  bool out_bf16 = false;
  int64_t out_elem_bytes = 4;
  if (call->out_dtype == HLSE_DTYPE_BF16) {
    out_bf16 = true;
    out_elem_bytes = 2;
  } else if (call->out_dtype != HLSE_DTYPE_F32) {
    return refuse(call, "vocab_embedding supports F32 or BF16 output");
  }
  int64_t id_bytes = 0;
  if (call->ids_dtype == HLSE_DTYPE_U32 || call->ids_dtype == HLSE_DTYPE_I32) {
    id_bytes = 4;
  } else if (call->ids_dtype == HLSE_DTYPE_I64) {
    id_bytes = 8;
  } else {
    return refuse(call, "vocab_embedding supports U32, I32, or I64 token ids");
  }

  const int grid = ctas();
  if (grid <= 0) {
    return refuse(call, "vocab_embedding cannot read device multiprocessor count");
  }

  char* uc = static_cast<char*>(call->unicast);
  char* mc = static_cast<char*>(call->multicast);
  char* local = static_cast<char*>(call->local);
  auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagBaseOffset + kTwoShotFlagOffset);
  auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagBaseOffset + kTwoShotFlagOffset);
  auto* state = reinterpret_cast<uint64_t*>(local + kLocalTwoShotOffset);

  const int64_t out_row_bytes = call->hidden * out_elem_bytes;
  const int64_t row_u4 = out_row_bytes >> 4;
  const int32_t max_tiles = static_cast<int32_t>((row_u4 / kThreads) > 0 ? (row_u4 / kThreads) : 1);

  const bool use_lamport =
      call->lamport_unicast != nullptr &&
      call->lamport_multicast != nullptr &&
      call->lamport_local != nullptr &&
      call->lamport_region_bytes >= kLamportRegionBytes &&
      call->lamport_local_bytes >= kLamportLocalBytes &&
      call->ranks <= kLamportMaxRanks;
  if (use_lamport) {
    const int64_t chunk_rows =
        kLamportPayloadBytes / out_row_bytes > 0 ? kLamportPayloadBytes / out_row_bytes : 1;
    auto* lamport_state = static_cast<uint64_t*>(call->lamport_local);
    for (int64_t first_tok = 0; first_tok < call->tokens; first_tok += chunk_rows) {
      const int64_t chunk =
          call->tokens - first_tok < chunk_rows ? (call->tokens - first_tok) : chunk_rows;
      int32_t tiles_per_row = 1;
      if (chunk < grid && max_tiles > 1) {
        const int32_t want = static_cast<int32_t>((grid + chunk - 1) / chunk);
        tiles_per_row = want < max_tiles ? want : max_tiles;
      }
      const char* ids_slice = static_cast<const char*>(call->ids) + first_tok * id_bytes;
      void* out_slice =
          static_cast<void*>(static_cast<char*>(call->out) + first_tok * out_row_bytes);

      cudaError_t status = cudaSuccess;
      if (call->ids_dtype == HLSE_DTYPE_U32) {
        status = dispatch_dtypes_lamport<uint32_t>(
            table_bf16, out_bf16, grid, stream, reinterpret_cast<const uint32_t*>(ids_slice),
            call->table, out_slice, call->lamport_unicast, call->lamport_multicast, lamport_state,
            call->rank, call->ranks, chunk, call->hidden, call->first, call->table_rows,
            call->vocab, tiles_per_row);
      } else if (call->ids_dtype == HLSE_DTYPE_I32) {
        status = dispatch_dtypes_lamport<int32_t>(
            table_bf16, out_bf16, grid, stream, reinterpret_cast<const int32_t*>(ids_slice),
            call->table, out_slice, call->lamport_unicast, call->lamport_multicast, lamport_state,
            call->rank, call->ranks, chunk, call->hidden, call->first, call->table_rows,
            call->vocab, tiles_per_row);
      } else {
        status = dispatch_dtypes_lamport<int64_t>(
            table_bf16, out_bf16, grid, stream, reinterpret_cast<const int64_t*>(ids_slice),
            call->table, out_slice, call->lamport_unicast, call->lamport_multicast, lamport_state,
            call->rank, call->ranks, chunk, call->hidden, call->first, call->table_rows,
            call->vocab, tiles_per_row);
      }
      if (status != cudaSuccess) {
        return refuse(call, cudaGetErrorString(status));
      }
    }
    return 0;
  }

  const int64_t chunk_rows =
      kTwoShotBytes / out_row_bytes > 0 ? kTwoShotBytes / out_row_bytes : 1;

  for (int64_t first_tok = 0; first_tok < call->tokens; first_tok += chunk_rows) {
    const int64_t chunk =
        call->tokens - first_tok < chunk_rows ? (call->tokens - first_tok) : chunk_rows;
    int32_t tiles_per_row = 1;
    if (chunk < grid && max_tiles > 1) {
      const int32_t want = static_cast<int32_t>((grid + chunk - 1) / chunk);
      tiles_per_row = want < max_tiles ? want : max_tiles;
    }
    const char* ids_slice = static_cast<const char*>(call->ids) + first_tok * id_bytes;
    void* out_slice =
        static_cast<void*>(static_cast<char*>(call->out) + first_tok * out_row_bytes);

    cudaError_t status = cudaSuccess;
    if (call->ids_dtype == HLSE_DTYPE_U32) {
      status = dispatch_dtypes<uint32_t>(
          table_bf16, out_bf16, grid, stream, reinterpret_cast<const uint32_t*>(ids_slice),
          call->table, out_slice, static_cast<void*>(uc + kTwoShotOffset),
          static_cast<void*>(mc + kTwoShotOffset), mc_flag, uc_flag, state, call->rank,
          call->ranks, chunk, call->hidden, call->first, call->table_rows, call->vocab,
          tiles_per_row);
    } else if (call->ids_dtype == HLSE_DTYPE_I32) {
      status = dispatch_dtypes<int32_t>(
          table_bf16, out_bf16, grid, stream, reinterpret_cast<const int32_t*>(ids_slice),
          call->table, out_slice, static_cast<void*>(uc + kTwoShotOffset),
          static_cast<void*>(mc + kTwoShotOffset), mc_flag, uc_flag, state, call->rank,
          call->ranks, chunk, call->hidden, call->first, call->table_rows, call->vocab,
          tiles_per_row);
    } else {
      status = dispatch_dtypes<int64_t>(
          table_bf16, out_bf16, grid, stream, reinterpret_cast<const int64_t*>(ids_slice),
          call->table, out_slice, static_cast<void*>(uc + kTwoShotOffset),
          static_cast<void*>(mc + kTwoShotOffset), mc_flag, uc_flag, state, call->rank,
          call->ranks, chunk, call->hidden, call->first, call->table_rows, call->vocab,
          tiles_per_row);
    }
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t hlse_launch(hlse_vocab_embedding_call* call, void* stream) {
  if (call == nullptr) {
    return 1;
  }
  try {
    return launch(call, static_cast<cudaStream_t>(stream));
  } catch (std::exception const& thrown) {
    return refuse(call, thrown.what());
  } catch (...) {
    return refuse(call, "vocab_embedding's launch failed without stating why");
  }
}

/// The module's plan entry (`hlse_plan.h`): the host work a launch does first on the current
/// device, done before any capture of a launch. The module is issued as a collective, so the
/// entry runs nothing on the device (`plan->runs` stays 0); it reads the multiprocessor count the launch sizes its grid by into its per-device
/// cache, whatever the call's shape.
extern "C" int32_t hlse_plan(
    const hlse_vocab_embedding_call* call, struct hlse_plan* plan, void* stream) {
  (void)plan;
  (void)stream;
  if (call == nullptr) {
    return 1;
  }
  // The call structure is the caller's writable one; only its message is written.
  auto* reported = const_cast<hlse_vocab_embedding_call*>(call);
  if (ctas() <= 0) {
    return refuse(reported, "vocab_embedding cannot read the device's multiprocessors");
  }
  return 0;
}
