// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA kernel for copying recurrent-state pages inside the device arena (`copy_pages`):
//
//   arena[into[f, r] ..][.. sizes[f]] = arena[source[f, s] ..][.. sizes[f]]
//       for every row r with s = pick[r] in [0, sources), every field f,
//       where both byte offsets are non-negative and distinct.
//
// Every arena page is normally 256-byte aligned, so each 256-thread CTA streams contiguous
// cacheline-aligned slices with 4x-unrolled 256-bit loads/streaming stores on sm_100+ (128-bit
// `uint4` on earlier architectures), falling back to a byte loop for unaligned offsets and
// copying any trailing `size % vec_bytes` bytes on lane 0 without touching bytes past `sizes[f]`.
// Grid: `(rows, fields, lanes)`, Block: `(256, 1, 1)`, `pdl = True`.
//
// The pages are step data (state the step's kernels wrote) and the page columns are written within
// the step too, so everything is read after `griddepcontrol.wait`, with ordinary coherent loads:
// a read-only-path (`ld.global.nc`) load may be served from a non-coherent line fetched before the
// predecessor's writes. The index arguments are therefore not `__restrict__` either.

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
struct alignas(32) u64x4 {
  uint64_t a;
  uint64_t b;
  uint64_t c;
  uint64_t d;
};

__device__ __forceinline__ u64x4 load_256_stream(const u64x4* p) {
  u64x4 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void store_256_stream(u64x4* p, u64x4 v) {
  asm volatile("st.global.cs.v4.u64 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d)
               : "memory");
}
#endif

__device__ __forceinline__ uint4 load_128_stream(const uint4* p) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
#else
  v = *p;
#endif
  return v;
}

__device__ __forceinline__ void store_128_stream(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads) copy_pages(
    uint8_t* arena,
    const int64_t* into,
    const int64_t* source,
    const int32_t* pick,
    const int64_t* sizes,
    int64_t rows,
    int64_t sources) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t field = static_cast<int64_t>(blockIdx.y);
  const int64_t lane = static_cast<int64_t>(blockIdx.z);
  const int64_t lanes = static_cast<int64_t>(gridDim.z);

  const int64_t col = static_cast<int64_t>(pick[row]);
  if (col < 0 || col >= sources) {
    return;
  }
  const int64_t target = into[field * rows + row];
  const int64_t origin = source[field * sources + col];
  if (target < 0 || origin < 0 || target == origin) {
    return;
  }
  const int64_t size = sizes[field];
  if (size <= 0) {
    return;
  }

  uint8_t* __restrict__ dst_b = arena + target;
  const uint8_t* __restrict__ src_b = arena + origin;
  const uintptr_t align_mask =
      reinterpret_cast<uintptr_t>(dst_b) | reinterpret_cast<uintptr_t>(src_b);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  if ((align_mask & 31u) == 0u) {
    const int64_t total_vecs = size >> 5;
    // Align each lane's slice to 4 x 32B = 128B cache lines for coalesced HBM3e bursts.
    const int64_t vecs_per_lane = ((total_vecs + lanes - 1) / lanes + 3) & ~int64_t(3);
    const int64_t v_start = lane * vecs_per_lane;
    const int64_t v_end =
        (v_start + vecs_per_lane < total_vecs) ? (v_start + vecs_per_lane) : total_vecs;

    u64x4* __restrict__ dst = reinterpret_cast<u64x4*>(dst_b);
    const u64x4* __restrict__ src = reinterpret_cast<const u64x4*>(src_b);

    int64_t i = v_start + static_cast<int64_t>(threadIdx.x);
    constexpr int64_t kStep = kThreads;
    for (; i + 3 * kStep < v_end; i += 4 * kStep) {
      const u64x4 v0 = load_256_stream(src + i);
      const u64x4 v1 = load_256_stream(src + i + kStep);
      const u64x4 v2 = load_256_stream(src + i + 2 * kStep);
      const u64x4 v3 = load_256_stream(src + i + 3 * kStep);
      store_256_stream(dst + i, v0);
      store_256_stream(dst + i + kStep, v1);
      store_256_stream(dst + i + 2 * kStep, v2);
      store_256_stream(dst + i + 3 * kStep, v3);
    }
    for (; i < v_end; i += kStep) {
      store_256_stream(dst + i, load_256_stream(src + i));
    }

    if (lane == 0) {
      const int64_t tail_idx = (total_vecs << 5) + static_cast<int64_t>(threadIdx.x);
      if (tail_idx < size) {
        dst_b[tail_idx] = src_b[tail_idx];
      }
    }
    return;
  }
#endif

  if ((align_mask & 15u) == 0u) {
    const int64_t total_vecs = size >> 4;
    const int64_t vecs_per_lane = ((total_vecs + lanes - 1) / lanes + 7) & ~int64_t(7);
    const int64_t v_start = lane * vecs_per_lane;
    const int64_t v_end =
        (v_start + vecs_per_lane < total_vecs) ? (v_start + vecs_per_lane) : total_vecs;

    uint4* __restrict__ dst = reinterpret_cast<uint4*>(dst_b);
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(src_b);

    int64_t i = v_start + static_cast<int64_t>(threadIdx.x);
    constexpr int64_t kStep = kThreads;
    for (; i + 3 * kStep < v_end; i += 4 * kStep) {
      const uint4 v0 = load_128_stream(src + i);
      const uint4 v1 = load_128_stream(src + i + kStep);
      const uint4 v2 = load_128_stream(src + i + 2 * kStep);
      const uint4 v3 = load_128_stream(src + i + 3 * kStep);
      store_128_stream(dst + i, v0);
      store_128_stream(dst + i + kStep, v1);
      store_128_stream(dst + i + 2 * kStep, v2);
      store_128_stream(dst + i + 3 * kStep, v3);
    }
    for (; i < v_end; i += kStep) {
      store_128_stream(dst + i, load_128_stream(src + i));
    }

    if (lane == 0) {
      const int64_t tail_idx = (total_vecs << 4) + static_cast<int64_t>(threadIdx.x);
      if (tail_idx < size) {
        dst_b[tail_idx] = src_b[tail_idx];
      }
    }
    return;
  }

  // General byte fallback for offsets not aligned to 16 bytes.
  const int64_t per_lane = (size + lanes - 1) / lanes;
  const int64_t b_start = lane * per_lane;
  const int64_t b_end = (b_start + per_lane < size) ? (b_start + per_lane) : size;
  for (int64_t i = b_start + static_cast<int64_t>(threadIdx.x); i < b_end; i += kThreads) {
    dst_b[i] = src_b[i];
  }
}
