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
__device__ __forceinline__ void twoshot_pipe2_512(
    void* mc_buf, int64_t r_base, int64_t r_end, int32_t bid, int32_t tid, int32_t act) {
  constexpr int kThreads = 512;
  constexpr int kU = 4;
  const int64_t r_len = r_end - r_base;
  if (bid >= act || r_len <= 0) {
    return;
  }
  const int64_t per_cta =
      (((r_len + static_cast<int64_t>(act) - 1) / static_cast<int64_t>(act)) + 31LL) & ~31LL;
  const int64_t c_start = r_base + static_cast<int64_t>(bid) * per_cta;
  if (c_start >= r_end) {
    return;
  }
  const int64_t c_end = (c_start + per_cta < r_end) ? (c_start + per_cta) : r_end;
  const int64_t step = static_cast<int64_t>(kU) * kThreads;
  int64_t v = c_start + tid;

  auto ld_op = [&](int64_t idx, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    if constexpr (kBf16) {
      uint32_t* p = reinterpret_cast<uint32_t*>(mc_buf) + idx * 4;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                   : "l"(p));
    } else {
      float* p = reinterpret_cast<float*>(mc_buf) + idx * 4;
      float fa, fb, fc, fd;
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(fa), "=f"(fb), "=f"(fc), "=f"(fd)
                   : "l"(p));
      a = __float_as_uint(fa);
      b = __float_as_uint(fb);
      c = __float_as_uint(fc);
      d = __float_as_uint(fd);
    }
  };
  auto st_op = [&](int64_t idx, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    if constexpr (kBf16) {
      uint32_t* p = reinterpret_cast<uint32_t*>(mc_buf) + idx * 4;
      asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};"
                   ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d));
    } else {
      float* p = reinterpret_cast<float*>(mc_buf) + idx * 4;
      asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                   ::"l"(p), "f"(__uint_as_float(a)), "f"(__uint_as_float(b)),
                     "f"(__uint_as_float(c)), "f"(__uint_as_float(d)));
    }
  };

  if (v + static_cast<int64_t>(kU - 1) * kThreads < c_end) {
    uint32_t a0[kU], b0[kU], c0[kU], d0[kU];
    uint32_t a1[kU], b1[kU], c1[kU], d1[kU];
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      ld_op(v + u * kThreads, a0[u], b0[u], c0[u], d0[u]);
    }
    int64_t vp = v;
    v += step;
    for (; v + step + static_cast<int64_t>(kU - 1) * kThreads < c_end; v += 2 * step) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        ld_op(v + u * kThreads, a1[u], b1[u], c1[u], d1[u]);
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        st_op(vp + u * kThreads, a0[u], b0[u], c0[u], d0[u]);
      }
      vp = v;
      const int64_t v2 = v + step;
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        ld_op(v2 + u * kThreads, a0[u], b0[u], c0[u], d0[u]);
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        st_op(vp + u * kThreads, a1[u], b1[u], c1[u], d1[u]);
      }
      vp = v2;
    }
    if (v + static_cast<int64_t>(kU - 1) * kThreads < c_end) {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        ld_op(v + u * kThreads, a1[u], b1[u], c1[u], d1[u]);
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        st_op(vp + u * kThreads, a0[u], b0[u], c0[u], d0[u]);
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        st_op(v + u * kThreads, a1[u], b1[u], c1[u], d1[u]);
      }
      v += step;
    } else {
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        st_op(vp + u * kThreads, a0[u], b0[u], c0[u], d0[u]);
      }
    }
  }
  for (; v < c_end; v += kThreads) {
    uint32_t a, b, c, d;
    ld_op(v, a, b, c, d);
    st_op(v, a, b, c, d);
  }
}

}  // namespace

__global__ void __launch_bounds__(512) evoserve_ar_oneshot_f32(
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

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__global__ void __launch_bounds__(512) evoserve_ar_oneshot_bf16(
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

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <bool kBf16>
__global__ void __launch_bounds__(512) evoserve_ar_twoshot(
    const void* src_ptr,
    void* dst_ptr,
    void* uc_buf,
    void* mc_buf,
    uint64_t* mc_flag,
    uint64_t* local_flag,
    uint64_t* state_ptr,
    int64_t rank,
    int64_t nranks,
    int64_t n_elems) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t n_u4 = kBf16 ? (n_elems >> 3) : (n_elems >> 2);

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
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

  const int64_t r_base = (rank * n_u4) / nranks;
  const int64_t r_end = ((rank + 1) * n_u4) / nranks;
  const int64_t r_len = r_end - r_base;
  int32_t act = static_cast<int32_t>(r_len / (3LL * 4LL * 512LL));
  if (act < 8) {
    act = 8;
  }
  if (act > 16) {
    act = 16;
  }
  if (act > static_cast<int32_t>(gridDim.x)) {
    act = static_cast<int32_t>(gridDim.x);
  }

  twoshot_pipe2_512<kBf16>(mc_buf, r_base, r_end, bid, tid, act);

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

#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

namespace {

constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kOneShotOffset0 = 0;
constexpr int64_t kOneShotOffset1 = 1 * kMiB;
constexpr int64_t kOneShotMaxBytes = 1 * kMiB;
constexpr int64_t kTwoShotOffset = 2 * kMiB;
constexpr int64_t kTwoShotBytes = 24 * kMiB;
constexpr int64_t kFlagBaseOffset = kTwoShotOffset + kTwoShotBytes;
constexpr int64_t kOneShotFlagOffset = 0;
constexpr int64_t kTwoShotFlagOffset = 128;
// The bytes of every rank's memory the layout takes (`ALL_REDUCE_BUFFER` in `core.rs`).
constexpr int64_t kRegionBytes = kFlagBaseOffset + 256;
constexpr int64_t kLocalOneShotOffset = 0;
constexpr int64_t kLocalTwoShotOffset = 256;
constexpr int64_t kLocalBytes = 512;
constexpr unsigned kThreads = 512;
constexpr int kMaxCtas = 128;

int32_t refuse(evoserve_all_reduce_call* call, const char* message) {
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

int32_t launch(evoserve_all_reduce_call* call, cudaStream_t stream) {
  if (call->count <= 0) {
    return 0;
  }
  if (call->region_bytes < kRegionBytes || call->local_bytes < kLocalBytes) {
    return refuse(call, "all_reduce lays out 26 MiB + 256 bytes of its symmetric buffer and 512 bytes of local state");
  }
  if (call->ranks < 2 || call->rank < 0 || call->rank >= call->ranks) {
    return refuse(call, "all_reduce meets two or more ranks");
  }
  if (!aligned(call->x)) {
    return refuse(call, "all_reduce requires 16-byte aligned operand storage");
  }

  bool is_bf16 = false;
  int64_t elem_bytes = 0;
  if (call->dtype == EVOSERVE_DTYPE_BF16 && call->count % 8 == 0) {
    is_bf16 = true;
    elem_bytes = 2;
  } else if (call->dtype == EVOSERVE_DTYPE_F32 && call->count % 4 == 0) {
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

  if (bytes <= kOneShotMaxBytes) {
    auto* mc_flag = reinterpret_cast<uint64_t*>(mc + kFlagBaseOffset + kOneShotFlagOffset);
    auto* uc_flag = reinterpret_cast<uint64_t*>(uc + kFlagBaseOffset + kOneShotFlagOffset);
    auto* state = reinterpret_cast<uint64_t*>(local + kLocalOneShotOffset);
    auto kernel = is_bf16 ? evoserve_ar_oneshot_bf16 : evoserve_ar_oneshot_f32;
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
  auto kernel = is_bf16 ? evoserve_ar_twoshot<true> : evoserve_ar_twoshot<false>;
  const int64_t chunk_elems = kTwoShotBytes / elem_bytes;
  for (int64_t offset_elems = 0; offset_elems < call->count; offset_elems += chunk_elems) {
    const int64_t this_elems =
        call->count - offset_elems < chunk_elems ? call->count - offset_elems : chunk_elems;
    const int64_t byte_offset = offset_elems * elem_bytes;
    char* slice = static_cast<char*>(call->x) + byte_offset;
    cudaError_t status = launch_pdl(
        kernel, grid, stream, static_cast<const void*>(slice), static_cast<void*>(slice),
        static_cast<void*>(uc + kTwoShotOffset), static_cast<void*>(mc + kTwoShotOffset),
        mc_flag, uc_flag, state, call->rank, call->ranks, this_elems);
    if (status != cudaSuccess) {
      return refuse(call, cudaGetErrorString(status));
    }
  }
  return 0;
}

}  // namespace

extern "C" int32_t evoserve_launch(evoserve_all_reduce_call* call, void* stream) {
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
