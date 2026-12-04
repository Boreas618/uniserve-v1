// SPDX-License-Identifier: Apache-2.0
//
// Native 256-bit Blackwell PDL CUDA kernel for `vocab_unpad`: copies each row's unpadded
// vocabulary `[rows, vocabulary]` out of rank-gathered padded shards `[ranks, rows, padded/ranks]`,
// converting between BF16, F16, and F32 in a single streaming pass.
//
// Grid: `(rows * tiles_per_shard, ranks, 1)`, block: `256` threads (8 warps).
// Each thread processes `16` elements (32 bytes) for 16-bit sources or `8` elements (32 bytes) for
// 32-bit sources using `ld.global.L1::no_allocate.L2::256B.v4.u64` + `st.global.cs.v4.u64` on
// SM100a when 32-byte aligned, with an exact scalar fallback for unaligned or tail columns.
//
// PDL contract: `gathered` is produced within the step (`all_gather`), so no loads or stores occur
// before `griddepcontrol.wait`, `gathered` is not `__restrict__`, and `launch_dependents` fires
// directly after the wait.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

struct alignas(32) U64x4 {
  uint64_t a, b, c, d;
};

struct alignas(16) U64x2 {
  uint64_t a, b;
};

__device__ __forceinline__ U64x4 load_256b(const void* ptr) {
  U64x4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u64 {%0,%1,%2,%3}, [%4];"
               : "=l"(out.a), "=l"(out.b), "=l"(out.c), "=l"(out.d)
               : "l"(ptr));
#else
  const uint64_t* p = static_cast<const uint64_t*>(ptr);
  const ulonglong2 lo = reinterpret_cast<const ulonglong2*>(p)[0];
  const ulonglong2 hi = reinterpret_cast<const ulonglong2*>(p)[1];
  out.a = lo.x;
  out.b = lo.y;
  out.c = hi.x;
  out.d = hi.y;
#endif
  return out;
}

__device__ __forceinline__ void store_256b(void* ptr, U64x4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("st.global.cs.v4.u64 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "l"(v.a), "l"(v.b), "l"(v.c), "l"(v.d)
               : "memory");
#else
  auto* p = reinterpret_cast<ulonglong2*>(ptr);
  p[0] = make_ulonglong2(v.a, v.b);
  p[1] = make_ulonglong2(v.c, v.d);
#endif
}

__device__ __forceinline__ void store_128b(void* ptr, U64x2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("st.global.cs.v2.u64 [%0], {%1,%2};"
               :: "l"(ptr), "l"(v.a), "l"(v.b)
               : "memory");
#else
  *reinterpret_cast<ulonglong2*>(ptr) = make_ulonglong2(v.a, v.b);
#endif
}

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f32(float x) { return x; }

template <typename DstT>
__device__ __forceinline__ DstT from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
  return x;
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}
template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
  return __float2half_rn(x);
}

template <typename SrcT, typename DstT>
__device__ __forceinline__ void convert_and_store_32b(const SrcT* src, DstT* dst);

// Same-type 32B copy (`bf16->bf16`, `f16->f16`, `f32->f32`).
template <>
__device__ __forceinline__ void convert_and_store_32b<__nv_bfloat16, __nv_bfloat16>(
    const __nv_bfloat16* src, __nv_bfloat16* dst) {
  store_256b(dst, load_256b(src));
}
template <>
__device__ __forceinline__ void convert_and_store_32b<__half, __half>(
    const __half* src, __half* dst) {
  store_256b(dst, load_256b(src));
}
template <>
__device__ __forceinline__ void convert_and_store_32b<float, float>(
    const float* src, float* dst) {
  store_256b(dst, load_256b(src));
}

// Primary hot path: 16 BF16 (32B) -> 16 FP32 (64B).
template <>
__device__ __forceinline__ void convert_and_store_32b<__nv_bfloat16, float>(
    const __nv_bfloat16* src, float* dst) {
  const U64x4 raw = load_256b(src);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  U64x4 out0, out1;
  float2* f0 = reinterpret_cast<float2*>(&out0);
  float2* f1 = reinterpret_cast<float2*>(&out1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f0[i] = __bfloat1622float2(pairs[i]);
    f1[i] = __bfloat1622float2(pairs[i + 4]);
  }
  store_256b(dst, out0);
  store_256b(dst + 8, out1);
}

// 16 F16 (32B) -> 16 FP32 (64B).
template <>
__device__ __forceinline__ void convert_and_store_32b<__half, float>(
    const __half* src, float* dst) {
  const U64x4 raw = load_256b(src);
  const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
  U64x4 out0, out1;
  float2* f0 = reinterpret_cast<float2*>(&out0);
  float2* f1 = reinterpret_cast<float2*>(&out1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f0[i] = __half22float2(pairs[i]);
    f1[i] = __half22float2(pairs[i + 4]);
  }
  store_256b(dst, out0);
  store_256b(dst + 8, out1);
}

// 8 FP32 (32B) -> 8 BF16 (16B).
template <>
__device__ __forceinline__ void convert_and_store_32b<float, __nv_bfloat16>(
    const float* src, __nv_bfloat16* dst) {
  const U64x4 raw = load_256b(src);
  const float2* pairs = reinterpret_cast<const float2*>(&raw);
  U64x2 out;
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b2[i] = __floats2bfloat162_rn(pairs[i].x, pairs[i].y);
  }
  store_128b(dst, out);
}

// 8 FP32 (32B) -> 8 F16 (16B).
template <>
__device__ __forceinline__ void convert_and_store_32b<float, __half>(
    const float* src, __half* dst) {
  const U64x4 raw = load_256b(src);
  const float2* pairs = reinterpret_cast<const float2*>(&raw);
  U64x2 out;
  __half2* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h2[i] = __floats2half2_rn(pairs[i].x, pairs[i].y);
  }
  store_128b(dst, out);
}

// Cross 16-bit conversions (`bf16 <-> f16`).
template <>
__device__ __forceinline__ void convert_and_store_32b<__nv_bfloat16, __half>(
    const __nv_bfloat16* src, __half* dst) {
  const U64x4 raw = load_256b(src);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  U64x4 out;
  __half2* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f = __bfloat1622float2(pairs[i]);
    h2[i] = __floats2half2_rn(f.x, f.y);
  }
  store_256b(dst, out);
}

template <>
__device__ __forceinline__ void convert_and_store_32b<__half, __nv_bfloat16>(
    const __half* src, __nv_bfloat16* dst) {
  const U64x4 raw = load_256b(src);
  const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
  U64x4 out;
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 f = __half22float2(pairs[i]);
    b2[i] = __floats2bfloat162_rn(f.x, f.y);
  }
  store_256b(dst, out);
}

template <typename SrcT, typename DstT>
__device__ __forceinline__ void vocab_unpad_impl(
    const SrcT* gathered,
    DstT* __restrict__ out,
    int64_t rows,
    int32_t padded,
    int32_t vocabulary,
    int32_t ranks,
    int32_t tiles_per_shard) {
  constexpr int64_t kElemsPerThread = (sizeof(SrcT) == 2) ? 16 : 8;
  constexpr int64_t kTileElems = 256 * kElemsPerThread;
  constexpr uintptr_t kDstAlignMask = (kElemsPerThread * sizeof(DstT) >= 32) ? 31u : 15u;

  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t row = bid / tiles_per_shard;
  const int64_t tile = bid - row * tiles_per_shard;
  const int64_t rank = static_cast<int64_t>(blockIdx.y);
  if (row >= rows || rank >= ranks) {
    return;
  }

  const int64_t width = static_cast<int64_t>(padded / ranks);
  const int64_t shard = (static_cast<int64_t>(vocabulary) + ranks - 1) / ranks;
  const int64_t rank_base = rank * shard;
  const int64_t remaining = static_cast<int64_t>(vocabulary) - rank_base;
  const int64_t copy_elems = remaining <= 0 ? 0 : (remaining < shard ? remaining : shard);
  const int64_t col = tile * kTileElems + static_cast<int64_t>(threadIdx.x) * kElemsPerThread;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  if (col < copy_elems) {
    const SrcT* src = gathered + (rank * rows + row) * width + col;
    DstT* dst = out + row * static_cast<int64_t>(vocabulary) + rank_base + col;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 31u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & kDstAlignMask) == 0u);
    if (aligned && col + kElemsPerThread <= copy_elems) {
      convert_and_store_32b<SrcT, DstT>(src, dst);
    } else {
      const int64_t n =
          (copy_elems - col < kElemsPerThread) ? (copy_elems - col) : kElemsPerThread;
      for (int64_t i = 0; i < n; ++i) {
        dst[i] = from_f32<DstT>(to_f32(src[i]));
      }
    }
  }
}

}  // namespace

#define DEFINE_VOCAB_UNPAD(NAME, SRC_T, DST_T)                                                    \
  extern "C" __global__ void __launch_bounds__(256) NAME(                                         \
      const SRC_T* gathered,                                                                      \
      DST_T* __restrict__ out,                                                                    \
      int64_t rows,                                                                               \
      int32_t padded,                                                                             \
      int32_t vocabulary,                                                                         \
      int32_t ranks,                                                                              \
      int32_t tiles_per_shard) {                                                                  \
    vocab_unpad_impl<SRC_T, DST_T>(gathered, out, rows, padded, vocabulary, ranks,                \
                                   tiles_per_shard);                                              \
  }

DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_bf16_to_f32, __nv_bfloat16, float)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_f16_to_f32, __half, float)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_f32_to_f32, float, float)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_bf16_to_bf16, __nv_bfloat16, __nv_bfloat16)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_f16_to_f16, __half, __half)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_f32_to_bf16, float, __nv_bfloat16)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_f32_to_f16, float, __half)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_bf16_to_f16, __nv_bfloat16, __half)
DEFINE_VOCAB_UNPAD(hlse_vocab_unpad_f16_to_bf16, __half, __nv_bfloat16)

#undef DEFINE_VOCAB_UNPAD
