// SPDX-License-Identifier: Apache-2.0
//
// Fused Blackwell PDL CUDA kernel for quantizing E4M3 KV-cache writes (`kv_write_scaled`).
//
// Writes both key (`blockIdx.y == 0`) and value (`blockIdx.y == 1`) planes in one launch, with
// one 256-thread CTA per `(token, plane)`. Exactly one owner CTA per unique target page (the
// first token of the launch targeting that page) computes the page's proposed E4M3 scale,
// re-encodes existing rows in parallel across all 256 threads when the scale grows, writes all
// incoming rows in launch order, and commits `(scale, initialized)` last.
//
// PDL contract: every input may be step-produced, so the kernel reads and writes nothing before
// `griddepcontrol.wait`, uses ordinary coherent loads (no `const __restrict__`), and signals
// `griddepcontrol.launch_dependents` after all writes complete.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr float kE4m3Max = 448.0f;
constexpr float kScaleFloor = 1e-12f;

__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f32(float v) { return v; }

__device__ __forceinline__ uint8_t encode_e4m3(float x) {
  const float clamped = fminf(fmaxf(x, -kE4m3Max), kE4m3Max);
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint16_t encode_e4m3x2(float a, float b) {
  const float2 pair = make_float2(
      fminf(fmaxf(a, -kE4m3Max), kE4m3Max),
      fminf(fmaxf(b, -kE4m3Max), kE4m3Max));
  return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float decode_e4m3(uint8_t raw) {
  __nv_fp8_e4m3 f;
  f.__x = raw;
  return static_cast<float>(f);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ int64_t warp_max_i64(int64_t v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int64_t other = __shfl_xor_sync(0xffffffffu, v, offset);
    if (other > v) {
      v = other;
    }
  }
  return v;
}

__device__ __forceinline__ uint32_t reencode_lut_u32(
    uint32_t packed,
    const uint8_t* __restrict__ lut) {
  const uint32_t b0 = lut[packed & 0xffu];
  const uint32_t b1 = lut[(packed >> 8) & 0xffu];
  const uint32_t b2 = lut[(packed >> 16) & 0xffu];
  const uint32_t b3 = lut[packed >> 24];
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <typename T>
__device__ __forceinline__ void kv_write_scaled_impl(
    const T* key_src,
    const T* value_src,
    const int32_t* slots,
    float* key_scales,
    float* value_scales,
    uint8_t* key_cache,
    uint8_t* value_cache,
    uint8_t* key_initialized,
    uint8_t* value_initialized,
    int64_t tokens,
    int64_t key_row_stride,
    int64_t value_row_stride,
    int32_t page,
    int64_t key_pages,
    int64_t value_pages,
    int64_t key_page_stride,
    int64_t value_page_stride,
    int32_t row_width) {
  // Wait for any predecessor on the stream before reading step-produced slots or KV projections.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const bool is_value = (blockIdx.y != 0u);

  const T* source = is_value ? value_src : key_src;
  const int64_t source_row_stride = is_value ? value_row_stride : key_row_stride;
  float* scales = is_value ? value_scales : key_scales;
  uint8_t* cache = is_value ? value_cache : key_cache;
  uint8_t* initialized = is_value ? value_initialized : key_initialized;
  const int64_t pages = is_value ? value_pages : key_pages;
  const int64_t page_stride = is_value ? value_page_stride : key_page_stride;
  const int64_t max_slot = pages * static_cast<int64_t>(page);
  const bool pow2_page = (page > 0) && ((page & (page - 1)) == 0);
  const int page_shift = pow2_page ? (__ffs(page) - 1) : 0;
  auto slot_to_page = [&](int64_t s) __attribute__((always_inline)) -> int64_t {
    return pow2_page ? (s >> page_shift) : (s / page);
  };

  __shared__ int64_t s_last[8];
  __shared__ float s_max[8];
  __shared__ uint32_t s_hit_mask;
  __shared__ uint8_t s_lut[256];

  bool is_owner = false;
  int64_t page_of = -1;

  if (token < tokens && page > 0) {
    const int64_t slot = static_cast<int64_t>(slots[token]);
    if (slot >= 0 && slot < max_slot) {
      page_of = slot_to_page(slot);
      bool prev_same = false;
      if (token > 0) {
        const int64_t prev = static_cast<int64_t>(slots[token - 1]);
        prev_same = (prev >= 0 && prev < max_slot && slot_to_page(prev) == page_of);
      }
      if (!prev_same) {
        // Confirm no earlier token in `[0, token)` targets `page_of` in parallel across all 256
        // threads (1 iteration for `tokens <= 256`).
        bool earlier_hit = false;
        for (int64_t i = tid; i < token; i += 256) {
          const int64_t oi = static_cast<int64_t>(slots[i]);
          if (oi >= 0 && oi < max_slot && slot_to_page(oi) == page_of) {
            earlier_hit = true;
            break;
          }
        }
        is_owner = (__syncthreads_or(earlier_hit) == 0);
      }
    }
  }

  if (is_owner) {
    // Locate the last token targeting `page_of` in `[token, tokens)` and simultaneously collect
    // warp 0's 32-token hit ballot for the decode/verify fast path in a single CTA barrier.
    int64_t local_last = token;
    bool hit0 = false;
    for (int64_t i = token + tid; i < tokens; i += 256) {
      const int64_t oi = static_cast<int64_t>(slots[i]);
      const bool hit = (oi >= 0 && oi < max_slot && slot_to_page(oi) == page_of);
      if (hit) {
        local_last = i;
      }
      if (warp == 0 && i == token + lane) {
        hit0 = hit;
      }
    }
    const uint32_t mask0 = (warp == 0) ? __ballot_sync(0xffffffffu, hit0) : 0u;
    const int64_t wlast = warp_max_i64(local_last);
    if (lane == 0) {
      s_last[warp] = wlast;
      if (warp == 0) {
        s_hit_mask = mask0;
      }
    }
    __syncthreads();

    int64_t last = s_last[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_last[w] > last) {
        last = s_last[w];
      }
    }

    // Fast path for decode/verify (`row_width <= 256`, span `<= 32`, at most 4 tokens on this
    // page): keep each thread's incoming values in registers so `source` is read only once.
    const int64_t span = last - token + 1;
    const uint32_t hit_mask = (span <= 32) ? s_hit_mask : 0u;
    const int32_t fast_count = (span <= 32 && row_width <= 256) ? __popc(hit_mask) : 0;
    const bool use_fast = (fast_count >= 1 && fast_count <= 4);

    float cached_vals[4];
    int32_t cached_off[4];
    float local_max = 0.0f;

    // 1. Proposed page scale: maximum |value| over all incoming rows for `page_of`.
    if (use_fast) {
      uint32_t rem = hit_mask;
      for (int32_t m = 0; m < fast_count; ++m) {
        const int32_t delta = __ffs(rem) - 1;
        rem &= (rem - 1u);
        const int64_t pos = token + delta;
        const int64_t oi = static_cast<int64_t>(slots[pos]);
        cached_off[m] = static_cast<int32_t>(oi - page_of * page);
        if (tid < row_width) {
          const float v = to_f32(source[pos * source_row_stride + tid]);
          cached_vals[m] = v;
          local_max = fmaxf(local_max, fabsf(v));
        }
      }
    } else {
      for (int64_t pos = token; pos <= last; ++pos) {
        const int64_t oi = static_cast<int64_t>(slots[pos]);
        if (oi >= 0 && oi < max_slot && slot_to_page(oi) == page_of) {
          const T* row_ptr = source + pos * source_row_stride;
          for (int32_t col = tid; col < row_width; col += 256) {
            local_max = fmaxf(local_max, fabsf(to_f32(row_ptr[col])));
          }
        }
      }
    }

    const float wmax = warp_max_f32(local_max);
    if (lane == 0) {
      s_max[warp] = wmax;
    }
    __syncthreads();

    float proposal = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      proposal = fmaxf(proposal, s_max[w]);
    }
    const float proposed = fmaxf(proposal, kScaleFloor) / kE4m3Max;

    // 2. Effective page scale (never shrinks on an already initialized page).
    const uint8_t flag = initialized[page_of];
    const float stored = scales[page_of];
    const float scale = (flag != 0u) ? fmaxf(stored, proposed) : proposed;

    const int64_t base = page_of * page_stride;

    // 3. Re-encode existing rows of the page in parallel when the scale grew. Because E4M3 has
    //    only 256 distinct byte encodings and the CTA has 256 threads, each thread evaluates one
    //    exact `(decode_e4m3(b) * stored) / scale` lookup entry in SMEM, eliminating all per-byte
    //    FP32 divisions in the page sweep while remaining bit-exact over all 256 byte values.
    if (flag != 0u && scale > stored) {
      s_lut[tid] = encode_e4m3((decode_e4m3(static_cast<uint8_t>(tid)) * stored) / scale);
      __syncthreads();

      const bool zero_identity = (s_lut[0] == 0u);
      const int64_t total_elems = static_cast<int64_t>(page) * row_width;
      uint8_t* page_ptr = cache + base;
      if (((reinterpret_cast<uintptr_t>(page_ptr) & 15u) == 0u) && ((total_elems & 15) == 0)) {
        uint4* page_u4 = reinterpret_cast<uint4*>(page_ptr);
        const int64_t total_u4 = total_elems >> 4;
        for (int64_t idx = tid; idx < total_u4; idx += 256) {
          const uint4 z = page_u4[idx];
          if (zero_identity && (z.x | z.y | z.z | z.w) == 0u) {
            continue;
          }
          uint4 out;
          out.x = reencode_lut_u32(z.x, s_lut);
          out.y = reencode_lut_u32(z.y, s_lut);
          out.z = reencode_lut_u32(z.z, s_lut);
          out.w = reencode_lut_u32(z.w, s_lut);
          page_u4[idx] = out;
        }
      } else if (((reinterpret_cast<uintptr_t>(page_ptr) & 3u) == 0u) && ((total_elems & 3) == 0)) {
        uint32_t* page_u32 = reinterpret_cast<uint32_t*>(page_ptr);
        const int64_t total_u32 = total_elems >> 2;
        for (int64_t idx = tid; idx < total_u32; idx += 256) {
          const uint32_t packed = page_u32[idx];
          if (zero_identity && packed == 0u) {
            continue;
          }
          page_u32[idx] = reencode_lut_u32(packed, s_lut);
        }
      } else {
        for (int64_t idx = tid; idx < total_elems; idx += 256) {
          const uint8_t b = page_ptr[idx];
          if (zero_identity && b == 0u) {
            continue;
          }
          page_ptr[idx] = s_lut[b];
        }
      }
      __syncthreads();
    }

    // 4. Write incoming rows in launch order so duplicate slots retain the later token.
    if (use_fast) {
      if (tid < row_width) {
        for (int32_t m = 0; m < fast_count; ++m) {
          const int64_t dst = base + static_cast<int64_t>(cached_off[m]) * row_width + tid;
          cache[dst] = encode_e4m3(cached_vals[m] / scale);
        }
      }
    } else {
      for (int64_t pos = token; pos <= last; ++pos) {
        const int64_t oi = static_cast<int64_t>(slots[pos]);
        if (oi >= 0 && oi < max_slot && slot_to_page(oi) == page_of) {
          const int64_t offset = oi - page_of * page;
          const T* row_ptr = source + pos * source_row_stride;
          uint8_t* dst_ptr = cache + base + offset * row_width;
          for (int32_t col = tid; col < row_width; col += 256) {
            dst_ptr[col] = encode_e4m3(to_f32(row_ptr[col]) / scale);
          }
        }
      }
    }

    // 5. Commit scale and initialized flag after all row stores are visible.
    __syncthreads();
    if (tid == 0) {
      scales[page_of] = scale;
      initialized[page_of] = 1u;
    }
  }

  __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) evoserve_kv_write_scaled_bf16(
    const __nv_bfloat16* key_src,
    const __nv_bfloat16* value_src,
    const int32_t* slots,
    float* key_scales,
    float* value_scales,
    uint8_t* key_cache,
    uint8_t* value_cache,
    uint8_t* key_initialized,
    uint8_t* value_initialized,
    int64_t tokens,
    int64_t key_row_stride,
    int64_t value_row_stride,
    int32_t page,
    int64_t key_pages,
    int64_t value_pages,
    int64_t key_page_stride,
    int64_t value_page_stride,
    int32_t row_width) {
  kv_write_scaled_impl<__nv_bfloat16>(
      key_src,
      value_src,
      slots,
      key_scales,
      value_scales,
      key_cache,
      value_cache,
      key_initialized,
      value_initialized,
      tokens,
      key_row_stride,
      value_row_stride,
      page,
      key_pages,
      value_pages,
      key_page_stride,
      value_page_stride,
      row_width);
}

extern "C" __global__ void __launch_bounds__(256) evoserve_kv_write_scaled_f32(
    const float* key_src,
    const float* value_src,
    const int32_t* slots,
    float* key_scales,
    float* value_scales,
    uint8_t* key_cache,
    uint8_t* value_cache,
    uint8_t* key_initialized,
    uint8_t* value_initialized,
    int64_t tokens,
    int64_t key_row_stride,
    int64_t value_row_stride,
    int32_t page,
    int64_t key_pages,
    int64_t value_pages,
    int64_t key_page_stride,
    int64_t value_page_stride,
    int32_t row_width) {
  kv_write_scaled_impl<float>(
      key_src,
      value_src,
      slots,
      key_scales,
      value_scales,
      key_cache,
      value_cache,
      key_initialized,
      value_initialized,
      tokens,
      key_row_stride,
      value_row_stride,
      page,
      key_pages,
      value_pages,
      key_page_stride,
      value_page_stride,
      row_width);
}
