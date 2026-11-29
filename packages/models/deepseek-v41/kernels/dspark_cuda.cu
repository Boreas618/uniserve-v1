// SPDX-License-Identifier: Apache-2.0
//
// Blackwell sm_100a PDL CUDA kernels for DeepSeek-V4.1 DSpark drafter and distributed argmax:
//   - dsv41_dspark_local_argmax[_part] / dsv41_local_argmax_f32[_part] / dsv41_argmax_reduce_parts
//     / dsv41_dspark_reduce_argmax: PDL-enabled local top-1 + split-N multi-CTA argmax for
//     low-BS SM saturation (100% bit-exact tie-breaking by lowest global token id).
//   - dsv41_stream_mean_cat_sm100: PDL vectorized HC-stream mean + 3-layer concat.
//   - dsv41_dspark_write_context_sm100: PDL fused KV RMSNorm + warp-parallel pre-wait RoPE +
//     per-32 MXFP8 quantization into the draft KV plane (3x/step).
//   - dsv41_dspark_build_block_sm100 / dsv41_dspark_pack_drafts_sm100 /
//     dsv41_dspark_pop_draft_sm100: zero-spill PDL CUDA replacements for Triton draft control ops.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef EVOSERVE_SWIZZLE_SCALES
#define EVOSERVE_SWIZZLE_SCALES 0
#endif

// Programmatic dependent launch. A grid may start as soon as its predecessor releases it, while
// that predecessor and earlier kernels of the step still run; only the wait guarantees that every
// earlier kernel of the step has completed and its writes are visible. Before the wait a kernel
// reads only weights and constants; every buffer a kernel of the step writes (activations,
// indices, routing, positions, slots, workspaces, flags) is read or written only after it. Every
// grid executes the wait before it completes, so its completion implies that of all earlier
// kernels of the step. An address-only `prefetch.global.L2` returns no data and only warms the
// coherent L2, so it may name a step-written buffer before the wait. After the wait, step-written
// data is read with ordinary coherent loads, never `__ldg` or `ld.global.nc`: a read-only load may
// be served from an L1 line fetched before the predecessor's writes, and `ptxas` may hoist it above
// the wait. Weights and constants may use the read-only path.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define DSV41_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define DSV41_PDL_RELEASE() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define DSV41_PDL_WAIT()
#define DSV41_PDL_RELEASE()
#endif

namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;  // 256

__device__ __forceinline__ bool better_pair(float v_a, uint32_t i_a, float v_b, uint32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

// Coherent `asm volatile` global loads: cannot be hoisted above `DSV41_PDL_WAIT()` (`ACQBULK`)
// by `ptxas`, unlike `__ldg` / `LDG.E.CONSTANT`.
__device__ __forceinline__ float dsv41_ld_f32(const void* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ float4 dsv41_ld_f32x4(const void* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ int32_t dsv41_ld_i32(const void* p) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t dsv41_ld_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 dsv41_ld_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 dsv41_ld_nc_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint8_t dsv41_e8m0_pow2_ceil(float x) {
  uint32_t bits = __float_as_uint(x);
  uint32_t exp = (bits >> 23) & 0xFFu;
  exp += ((bits & 0x7FFFFFu) != 0u) ? 1u : 0u;
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint16_t dsv41_pack_e4m3x2(float a, float b) {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
               : "=h"(out)
               : "f"(a), "f"(b));
  return out;
}

// Branchless 0-stack exact FP64-reduced sincosf for IEEE-754 FP32 RoPE angles up to 1M+ context,
// eliminating libdevice's 32 B stack frame, 5 LDL/STL spills, and `|theta| > 48039` divergence.
[[maybe_unused]] __device__ __forceinline__ void dsv41_sincosf(
    float theta, float* __restrict__ s_out, float* __restrict__ c_out) {
  const double td = static_cast<double>(theta);
  const double q = rint(td * 0.63661977236758134307553505349006);
  double r = fma(q, -1.5707963267948965579989817342721, td);
  r = fma(q, -6.123233995736766035868820147292e-17, r);
  const double r2 = r * r;

  double s = -2.505210838544172e-8;
  s = fma(r2, s, 2.755731922398589e-6);
  s = fma(r2, s, -1.984126984126984e-4);
  s = fma(r2, s, 8.333333333333333e-3);
  s = fma(r2, s, -1.6666666666666666e-1);
  s = fma(r * r2, s, r);

  double c = -2.755731922398589e-7;
  c = fma(r2, c, 2.48015873015873e-5);
  c = fma(r2, c, -1.388888888888889e-3);
  c = fma(r2, c, 4.1666666666666664e-2);
  c = fma(r2, c, -0.5);
  c = fma(r2, c, 1.0);

  const uint32_t qi = static_cast<uint32_t>(static_cast<int64_t>(q)) & 3u;
  const float sf = static_cast<float>(s);
  const float cf = static_cast<float>(c);
  const float raw_s = (qi & 1u) ? cf : sf;
  const float raw_c = (qi & 1u) ? sf : cf;
  *s_out = (qi & 2u) ? -raw_s : raw_s;
  *c_out = ((qi + 1u) & 2u) ? -raw_c : raw_c;
}

// NVIDIA sm_100a VEC32_UE8M0 128x4 swizzle index within one [ceil128(m), ceil4(k_sf)] group.
[[maybe_unused]] __device__ __forceinline__ size_t dsv41_sf_swizzle_idx(
    int r, int c, int k_sf_tiles) {
  const int r_tile = r >> 7;
  const int c_tile = c >> 2;
  const int r_in_32 = r & 31;
  const int r_sub = (r >> 5) & 3;
  const int c_in_4 = c & 3;
  return (static_cast<size_t>(r_tile) * k_sf_tiles + c_tile) * 512ULL +
         (static_cast<size_t>(r_in_32) * 16ULL + r_sub * 4ULL + c_in_4);
}

// Writes one UE8M0 scale byte in 128x4 swizzled layout and distributes mandatory 127u (`1.0`)
// padding across all rows in [n_rows, ceil128(n_rows)) and all cols in [k_sf, ceil4(k_sf)).
[[maybe_unused]] __device__ __forceinline__ void dsv41_store_sf_swizzled(
    uint8_t* __restrict__ scales_ptr,
    int r,
    int c,
    int n_rows,
    int k_sf,
    uint8_t exp_code) {
  const int k_sf_tiles = (k_sf + 3) >> 2;
  const int k_sf_pad = k_sf_tiles << 2;
  scales_ptr[dsv41_sf_swizzle_idx(r, c, k_sf_tiles)] = exp_code;
  if (c == k_sf - 1) {
    for (int pc = k_sf; pc < k_sf_pad; ++pc) {
      scales_ptr[dsv41_sf_swizzle_idx(r, pc, k_sf_tiles)] = 127u;
    }
  }
  if (n_rows & 127) {
    const int m_pad = (n_rows + 127) & ~127;
    for (int pr = n_rows + r; pr < m_pad; pr += n_rows) {
      scales_ptr[dsv41_sf_swizzle_idx(pr, c, k_sf_tiles)] = 127u;
      if (c == k_sf - 1) {
        for (int pc = k_sf; pc < k_sf_pad; ++pc) {
          scales_ptr[dsv41_sf_swizzle_idx(pr, pc, k_sf_tiles)] = 127u;
        }
      }
    }
  }
}

__device__ __forceinline__ void cta_reduce_and_store_pair(
    float best_v,
    uint32_t best_i,
    int tid,
    int32_t* __restrict__ out_pair) {
  const int lane = tid & 31;
  const int warp = tid >> 5;

#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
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

  if (warp == 0) {
    best_v = (lane < kWarps) ? s_val[lane] : -__int_as_float(0x7F800000);
    best_i = (lane < kWarps) ? s_idx[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int d = kWarps >> 1; d >= 1; d >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
      uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
      if (better_pair(ov, oi, best_v, best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      out_pair[0] = static_cast<int32_t>(__float_as_uint(best_v));
      out_pair[1] = static_cast<int32_t>(best_i);
    }
  }
}

}  // namespace

// Grid: (rows, 1, 1), Block: (256, 1, 1).
// Computes local `(max_val_bits, global_idx)` over `local_base[row*drafts + step, 0..valid_cols)`
// + `local_mk[row, 0..valid_cols)` and writes `[rows, 2]` I32 (bitcast f32 val, u32 global idx).
extern "C" __global__ void __launch_bounds__(256) dsv41_dspark_local_argmax(
    const float* __restrict__ local_base,
    const float* __restrict__ local_mk,
    int32_t* __restrict__ out_best,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;

  const float* __restrict__ base_row = local_base + (row * drafts + step) * shard_stride;
  const float* __restrict__ mk_row = local_mk + row * shard_stride;

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const int64_t vec_cols = valid_cols >> 2;
  const float4* __restrict__ b4 = reinterpret_cast<const float4*>(base_row);
  const float4* __restrict__ m4 = reinterpret_cast<const float4*>(mk_row);
  for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
    float4 bv = dsv41_ld_f32x4(b4 + vi);
    float4 mv = dsv41_ld_f32x4(m4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    float s0 = bv.x + mv.x;
    float s1 = bv.y + mv.y;
    float s2 = bv.z + mv.z;
    float s3 = bv.w + mv.w;
    if (better_pair(s0, c0 + 0u, best_v, best_i)) { best_v = s0; best_i = c0 + 0u; }
    if (better_pair(s1, c0 + 1u, best_v, best_i)) { best_v = s1; best_i = c0 + 1u; }
    if (better_pair(s2, c0 + 2u, best_v, best_i)) { best_v = s2; best_i = c0 + 2u; }
    if (better_pair(s3, c0 + 3u, best_v, best_i)) { best_v = s3; best_i = c0 + 3u; }
  }
  for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
    float s = dsv41_ld_f32(base_row + c) + dsv41_ld_f32(mk_row + c);
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(s, gi, best_v, best_i)) { best_v = s; best_i = gi; }
  }

  cta_reduce_and_store_pair(best_v, best_i, tid, out_best + row * 2);
  DSV41_PDL_RELEASE();
}

// Grid: (rows, parts, 1), Block: (256, 1, 1).
// Split-N partner of `dsv41_dspark_local_argmax` saturating SMs when `rows` is small.
extern "C" __global__ void __launch_bounds__(256) dsv41_dspark_local_argmax_part(
    const float* __restrict__ local_base,
    const float* __restrict__ local_mk,
    int32_t* __restrict__ out_partial,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts,
    int64_t parts) {
  const int64_t row = blockIdx.x;
  const int64_t part = blockIdx.y;
  const int tid = threadIdx.x;

  const float* __restrict__ base_row = local_base + (row * drafts + step) * shard_stride;
  const float* __restrict__ mk_row = local_mk + row * shard_stride;

  const int64_t vec_cols = valid_cols >> 2;
  const int64_t vec_per = (vec_cols + parts - 1) / parts;
  const int64_t v_start = part * vec_per;
  const int64_t v_end = min(v_start + vec_per, vec_cols);

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const float4* __restrict__ b4 = reinterpret_cast<const float4*>(base_row);
  const float4* __restrict__ m4 = reinterpret_cast<const float4*>(mk_row);
  for (int64_t vi = v_start + tid; vi < v_end; vi += kThreads) {
    float4 bv = dsv41_ld_f32x4(b4 + vi);
    float4 mv = dsv41_ld_f32x4(m4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    float s0 = bv.x + mv.x;
    float s1 = bv.y + mv.y;
    float s2 = bv.z + mv.z;
    float s3 = bv.w + mv.w;
    if (better_pair(s0, c0 + 0u, best_v, best_i)) { best_v = s0; best_i = c0 + 0u; }
    if (better_pair(s1, c0 + 1u, best_v, best_i)) { best_v = s1; best_i = c0 + 1u; }
    if (better_pair(s2, c0 + 2u, best_v, best_i)) { best_v = s2; best_i = c0 + 2u; }
    if (better_pair(s3, c0 + 3u, best_v, best_i)) { best_v = s3; best_i = c0 + 3u; }
  }
  if (part == parts - 1) {
    for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
      float s = dsv41_ld_f32(base_row + c) + dsv41_ld_f32(mk_row + c);
      uint32_t gi = static_cast<uint32_t>(rank_base + c);
      if (better_pair(s, gi, best_v, best_i)) { best_v = s; best_i = gi; }
    }
  }

  cta_reduce_and_store_pair(best_v, best_i, tid, out_partial + (row * parts + part) * 2);
  DSV41_PDL_RELEASE();
}

// Grid: (rows, 1, 1), Block: (256, 1, 1).
// Computes local `(max_val_bits, global_idx)` over a single FP32 logit shard
// `local_logits[row, 0..valid_cols)` and writes `[rows, 2]` I32 for TP all-gather reduction.
extern "C" __global__ void __launch_bounds__(256) dsv41_local_argmax_f32(
    const float* __restrict__ local_logits,
    int32_t* __restrict__ out_best,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;

  const float* __restrict__ row_ptr = local_logits + row * shard_stride;
  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const int64_t vec_cols = valid_cols >> 2;
  const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row_ptr);
  for (int64_t vi = tid; vi < vec_cols; vi += kThreads) {
    float4 v = dsv41_ld_f32x4(r4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    if (better_pair(v.x, c0 + 0u, best_v, best_i)) { best_v = v.x; best_i = c0 + 0u; }
    if (better_pair(v.y, c0 + 1u, best_v, best_i)) { best_v = v.y; best_i = c0 + 1u; }
    if (better_pair(v.z, c0 + 2u, best_v, best_i)) { best_v = v.z; best_i = c0 + 2u; }
    if (better_pair(v.w, c0 + 3u, best_v, best_i)) { best_v = v.w; best_i = c0 + 3u; }
  }
  for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
    float v = dsv41_ld_f32(row_ptr + c);
    uint32_t gi = static_cast<uint32_t>(rank_base + c);
    if (better_pair(v, gi, best_v, best_i)) { best_v = v; best_i = gi; }
  }

  cta_reduce_and_store_pair(best_v, best_i, tid, out_best + row * 2);
  DSV41_PDL_RELEASE();
}

// Grid: (rows, parts, 1), Block: (256, 1, 1).
// Split-N partner of `dsv41_local_argmax_f32` saturating SMs when `rows` is small.
extern "C" __global__ void __launch_bounds__(256) dsv41_local_argmax_f32_part(
    const float* __restrict__ local_logits,
    int32_t* __restrict__ out_partial,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t parts) {
  const int64_t row = blockIdx.x;
  const int64_t part = blockIdx.y;
  const int tid = threadIdx.x;

  const float* __restrict__ row_ptr = local_logits + row * shard_stride;
  const int64_t vec_cols = valid_cols >> 2;
  const int64_t vec_per = (vec_cols + parts - 1) / parts;
  const int64_t v_start = part * vec_per;
  const int64_t v_end = min(v_start + vec_per, vec_cols);

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row_ptr);
  for (int64_t vi = v_start + tid; vi < v_end; vi += kThreads) {
    float4 v = dsv41_ld_f32x4(r4 + vi);
    uint32_t c0 = static_cast<uint32_t>(rank_base + (vi << 2));
    if (better_pair(v.x, c0 + 0u, best_v, best_i)) { best_v = v.x; best_i = c0 + 0u; }
    if (better_pair(v.y, c0 + 1u, best_v, best_i)) { best_v = v.y; best_i = c0 + 1u; }
    if (better_pair(v.z, c0 + 2u, best_v, best_i)) { best_v = v.z; best_i = c0 + 2u; }
    if (better_pair(v.w, c0 + 3u, best_v, best_i)) { best_v = v.w; best_i = c0 + 3u; }
  }
  if (part == parts - 1) {
    for (int64_t c = (vec_cols << 2) + tid; c < valid_cols; c += kThreads) {
      float v = dsv41_ld_f32(row_ptr + c);
      uint32_t gi = static_cast<uint32_t>(rank_base + c);
      if (better_pair(v, gi, best_v, best_i)) { best_v = v; best_i = gi; }
    }
  }

  cta_reduce_and_store_pair(best_v, best_i, tid, out_partial + (row * parts + part) * 2);
  DSV41_PDL_RELEASE();
}

// Grid: (rows, 1, 1), Block: (32, 1, 1).
// Reduces `[rows, parts, 2]` I32 partial pairs -> `[rows, 2]` I32 in a single warp.
extern "C" __global__ void __launch_bounds__(32) dsv41_argmax_reduce_parts(
    const int32_t* __restrict__ partial_best,
    int32_t* __restrict__ out_best,
    int64_t parts) {
  const int64_t row = blockIdx.x;
  const int lane = threadIdx.x;

  float best_v = -__int_as_float(0x7F800000);
  uint32_t best_i = 0xFFFFFFFFu;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const int32_t* __restrict__ row_part = partial_best + row * parts * 2;
  for (int64_t p = lane; p < parts; p += 32) {
    float v = __uint_as_float(static_cast<uint32_t>(dsv41_ld_i32(row_part + p * 2 + 0)));
    uint32_t idx = static_cast<uint32_t>(dsv41_ld_i32(row_part + p * 2 + 1));
    if (better_pair(v, idx, best_v, best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, d);
    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, d);
    if (better_pair(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    out_best[row * 2 + 0] = static_cast<int32_t>(__float_as_uint(best_v));
    out_best[row * 2 + 1] = static_cast<int32_t>(best_i);
  }
  DSV41_PDL_RELEASE();
}

// Grid: (ceil(rows / 32), 1, 1), Block: (32, 1, 1).
// Reduces rank-major `all_best` `[ranks, rows, 2]` I32 -> `out_tok` `[rows]` U32.
// Guards against out-of-range/NaN entries (e.g. rehearsal buffers where `all_gather` is a no-op).
extern "C" __global__ void __launch_bounds__(32) dsv41_dspark_reduce_argmax(
    const int32_t* __restrict__ all_best,
    uint32_t* __restrict__ out_tok,
    int64_t rows,
    int64_t ranks,
    int64_t vocab) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (row < rows) {
    const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
    float best_v = -__int_as_float(0x7F800000);
    uint32_t best_i = 0xFFFFFFFFu;
    for (int64_t r = 0; r < ranks; ++r) {
      int64_t off = (r * rows + row) * 2;
      float v = __uint_as_float(static_cast<uint32_t>(dsv41_ld_i32(all_best + off + 0)));
      uint32_t idx = static_cast<uint32_t>(dsv41_ld_i32(all_best + off + 1));
      if (idx < vocab_u32 && better_pair(v, idx, best_v, best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    out_tok[row] = (best_i < vocab_u32) ? best_i : 0u;
  }
  DSV41_PDL_RELEASE();
}

// Grid: (tokens, ceil(dim / 1024), 1), Block: (128, 1, 1) (8 BF16s/thread = 1024 cols/CTA).
// Computes `cat([mean(h0, dim=1), mean(h1, dim=1), mean(h2, dim=1)])` for `HC = 4`, `dim % 8 == 0`.
extern "C" __global__ void __launch_bounds__(128) dsv41_stream_mean_cat_sm100(
    const __nv_bfloat16* __restrict__ h0_ptr,
    const __nv_bfloat16* __restrict__ h1_ptr,
    const __nv_bfloat16* __restrict__ h2_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t dim) {
  const int64_t tok = blockIdx.x;
  const int64_t c8 = static_cast<int64_t>(blockIdx.y) * 1024 + static_cast<int64_t>(threadIdx.x) * 8;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (c8 < dim) {
    const __nv_bfloat16* hs[3] = {h0_ptr, h1_ptr, h2_ptr};
    __nv_bfloat16* dst_base = out_ptr + tok * (3 * dim);
#pragma unroll
    for (int src = 0; src < 3; ++src) {
      const __nv_bfloat16* base = hs[src] + tok * 4 * dim + c8;
      const uint4 r0 = dsv41_ld_u4(base + 0 * dim);
      const uint4 r1 = dsv41_ld_u4(base + 1 * dim);
      const uint4 r2 = dsv41_ld_u4(base + 2 * dim);
      const uint4 r3 = dsv41_ld_u4(base + 3 * dim);
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
      const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
      __nv_bfloat162 out2[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(b0[j]);
        const float2 f1 = __bfloat1622float2(b1[j]);
        const float2 f2 = __bfloat1622float2(b2[j]);
        const float2 f3 = __bfloat1622float2(b3[j]);
        out2[j] = __floats2bfloat162_rn(
            0.25f * ((f0.x + f1.x) + (f2.x + f3.x)),
            0.25f * ((f0.y + f1.y) + (f2.y + f3.y)));
      }
      *reinterpret_cast<uint4*>(dst_base + src * dim + c8) = *reinterpret_cast<const uint4*>(out2);
    }
  }
  DSV41_PDL_RELEASE();
}

// Grid: (tokens, 1, 1), Block: (64, 1, 1) (2 warps, 8 channels/thread for `DIM = 512`, `ROPE = 64`).
// Preloads `slot`, `kv_norm`, `positions`, and warp-0 parallel 32-pair plain RoPE before
// `DSV41_PDL_WAIT()`, hiding all metadata/trig overhead behind the preceding `wkv` GEMM tail.
extern "C" __global__ void __launch_bounds__(64) dsv41_dspark_write_context_sm100(
    const __nv_bfloat16* __restrict__ kv_ptr,
    const __nv_bfloat16* __restrict__ kv_norm_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    const int32_t* __restrict__ slots_ptr,
    __nv_bfloat16* __restrict__ plane_ptr,
    int64_t width,
    int64_t page,
    int64_t page_stride,
    int64_t stage_off,
    float eps) {
  const int64_t tok = blockIdx.x;
  const int tid = threadIdx.x;  // 0..63
  const int warp = tid >> 5;    // 0..1
  const int lane = tid & 31;
  const int c8 = tid * 8;

  __shared__ float s_sq[2];
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];

  // Preload ONLY immutable checkpoint weights (`kv_norm_ptr`, `freq_ptr`) before `DSV41_PDL_WAIT()`,
  // reading dynamic `slots_ptr` and mutable `positions_ptr` strictly coherently after `ACQBULK`.
  const uint4 rg_pre = dsv41_ld_nc_u4(kv_norm_ptr + c8);
  const float freq_pre = (tid < 32) ? __ldg(freq_ptr + tid) : 0.0f;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const int32_t slot = dsv41_ld_i32(slots_ptr + tok);
  if (slot >= 0) {
    const uint4 rx = dsv41_ld_u4(kv_ptr + tok * 512 + c8);
    if (tid < 32) {
      const float pos = static_cast<float>(dsv41_ld_i32(positions_ptr + tok));
      float s, c;
      dsv41_sincosf(pos * freq_pre, &s, &c);
      s_cos[tid] = c;
      s_sin[tid] = s;
    }
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(bx[j]);
      v[2 * j] = f.x;
      v[2 * j + 1] = f.y;
      sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) s_sq[warp] = sq;
    // Synchronizes both `s_sq` and warp-0's precomputed `s_cos`/`s_sin`.
    __syncthreads();
    const float rms = rsqrtf((s_sq[0] + s_sq[1]) * (1.0f / 512.0f) + eps);

    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
    float y[8];
    float amax = 1e-4f;
    if (tid >= 56) {
      const int pair_base = (tid - 56) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(bg[j]);
        const float x0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
        const float x1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
        const float c = s_cos[pair_base + j];
        const float s = s_sin[pair_base + j];
        const float r0 = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
        const float r1 = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
        y[2 * j] = r0;
        y[2 * j + 1] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(bg[j]);
        const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
        const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
        y[2 * j] = y0;
        y[2 * j + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
    uint16_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
    }

    // The slot's row (`page · page + offset`) of the draft plane: a field of the context's pages
    // in the device arena, whose pages lie `page_stride` elements apart, a page's rows `width`.
    const int64_t row = (static_cast<int64_t>(slot) / page) * page_stride +
                        (static_cast<int64_t>(slot) % page) * width;
    uint8_t* dst = reinterpret_cast<uint8_t*>(plane_ptr + row + stage_off);
    *reinterpret_cast<uint2*>(dst + c8) = *reinterpret_cast<const uint2*>(pk);
    if ((tid & 3) == 0) {
      dst[512 + (tid >> 2)] = ec;
    }
  }
  DSV41_PDL_RELEASE();
}

// Grid: (ceil(rows / 32), 1, 1), Block: (32, 1, 1).
// Builds `[anchor, noise, ..., noise]` token IDs and positions for each request's draft block.
extern "C" __global__ void __launch_bounds__(32) dsv41_dspark_build_block_sm100(
    const uint32_t* __restrict__ ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const uint32_t* __restrict__ last_ptr,
    uint32_t* __restrict__ anchor_ids_ptr,
    int32_t* __restrict__ anchor_pos_ptr,
    uint32_t* __restrict__ block_ids_ptr,
    int32_t* __restrict__ block_pos_ptr,
    int64_t rows,
    int64_t noise_id,
    int64_t drafts) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (row < rows) {
    const int64_t idx = static_cast<int64_t>(dsv41_ld_u32(last_ptr + row));
    const uint32_t anchor = dsv41_ld_u32(ids_ptr + idx);
    const int32_t pos0 = dsv41_ld_i32(positions_ptr + idx) + 1;
    const uint32_t noise_u32 = static_cast<uint32_t>(noise_id);
    anchor_ids_ptr[row] = anchor;
    anchor_pos_ptr[row] = pos0;
    for (int64_t j = 0; j < drafts; ++j) {
      block_ids_ptr[row * drafts + j] = (j == 0) ? anchor : noise_u32;
      block_pos_ptr[row * drafts + j] = pos0 + static_cast<int32_t>(j);
    }
  }
  DSV41_PDL_RELEASE();
}

// Grid: (ceil(rows / 32), 1, 1), Block: (32, 1, 1).
// Packs remaining drafts `(d1, d2)` as U32 words into `carry[last[r]]`.
extern "C" __global__ void __launch_bounds__(32) dsv41_dspark_pack_drafts_sm100(
    const uint32_t* __restrict__ d1_ptr,
    const uint32_t* __restrict__ d2_ptr,
    const uint32_t* __restrict__ last_ptr,
    __nv_bfloat16* __restrict__ carry_ptr,
    int64_t rows,
    int64_t hidden_bf16) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (row < rows) {
    const int64_t dst_idx = static_cast<int64_t>(dsv41_ld_u32(last_ptr + row));
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(carry_ptr + dst_idx * hidden_bf16);
    dst_u32[0] = dsv41_ld_u32(d1_ptr + row);
    dst_u32[1] = dsv41_ld_u32(d2_ptr + row);
  }
  DSV41_PDL_RELEASE();
}

// Grid: (ceil(rows / 32), 1, 1), Block: (32, 1, 1).
// Pops next packed draft from `carry_in[r, 0]` and shifts `carry_in[r, 1]` to `carry_out[r, 0]`.
extern "C" __global__ void __launch_bounds__(32) dsv41_dspark_pop_draft_sm100(
    const __nv_bfloat16* __restrict__ carry_in_ptr,
    uint32_t* __restrict__ out_token_ptr,
    __nv_bfloat16* __restrict__ carry_out_ptr,
    int64_t rows,
    int64_t hidden_bf16) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (row < rows) {
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(carry_in_ptr + row * hidden_bf16);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(carry_out_ptr + row * hidden_bf16);
    out_token_ptr[row] = dsv41_ld_u32(src_u32 + 0);
    dst_u32[0] = dsv41_ld_u32(src_u32 + 1);
  }
  DSV41_PDL_RELEASE();
}

// Grid: (tokens, 3 * (dim / 1024), 1), Block: (128, 1, 1).
// Fused HC-4 stream mean across 3 target layers + direct per-32 MXFP8 quantization into
// `(codes [tokens, 3 * dim], scales [tokens, 3 * dim / 32])`, eliminating the `[tokens, 15360]`
// BF16 intermediate round-trip and standalone `quantize` launch before `main_proj`.
extern "C" __global__ void __launch_bounds__(128) dsv41_stream_mean_cat_quant_sm100(
    const __nv_bfloat16* __restrict__ h0_ptr,
    const __nv_bfloat16* __restrict__ h1_ptr,
    const __nv_bfloat16* __restrict__ h2_ptr,
    uint8_t* __restrict__ codes_ptr,
    uint8_t* __restrict__ scales_ptr,
    int64_t dim) {
  const int64_t tok = blockIdx.x;
  const int64_t blocks_per_src = (dim + 1023) >> 10;
  const int64_t src_idx = static_cast<int64_t>(blockIdx.y) / blocks_per_src;
  const int64_t blk = static_cast<int64_t>(blockIdx.y) - src_idx * blocks_per_src;
  const int64_t c8 = blk * 1024 + static_cast<int64_t>(threadIdx.x) * 8;
  const __nv_bfloat16* src = (src_idx == 0) ? h0_ptr : ((src_idx == 1) ? h1_ptr : h2_ptr);

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (c8 < dim) {
    const __nv_bfloat16* base = src + tok * 4 * dim + c8;
    const uint4 r0 = dsv41_ld_u4(base + 0 * dim);
    const uint4 r1 = dsv41_ld_u4(base + 1 * dim);
    const uint4 r2 = dsv41_ld_u4(base + 2 * dim);
    const uint4 r3 = dsv41_ld_u4(base + 3 * dim);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
    float v[8];
    float amax = 1e-4f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f0 = __bfloat1622float2(b0[j]);
      const float2 f1 = __bfloat1622float2(b1[j]);
      const float2 f2 = __bfloat1622float2(b2[j]);
      const float2 f3 = __bfloat1622float2(b3[j]);
      const __nv_bfloat162 m2 = __floats2bfloat162_rn(
          (f0.x + f1.x + f2.x + f3.x) * 0.25f,
          (f0.y + f1.y + f2.y + f3.y) * 0.25f);
      const float2 mf = __bfloat1622float2(m2);
      v[2 * j + 0] = mf.x;
      v[2 * j + 1] = mf.y;
      amax = fmaxf(amax, fmaxf(fabsf(mf.x), fabsf(mf.y)));
    }
    const unsigned mask = __activemask();
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 4));
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
    uint16_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      pk[j] = dsv41_pack_e4m3x2(v[2 * j] * inv, v[2 * j + 1] * inv);
    }
    const int64_t out_col = src_idx * dim + c8;
    *reinterpret_cast<uint2*>(codes_ptr + tok * 3 * dim + out_col) =
        *reinterpret_cast<const uint2*>(pk);
    if ((threadIdx.x & 3) == 0) {
      const int k_sf = static_cast<int>((3 * dim) >> 5);
      const int c = static_cast<int>(out_col >> 5);
      if constexpr (EVOSERVE_SWIZZLE_SCALES != 0) {
        dsv41_store_sf_swizzled(
            scales_ptr, static_cast<int>(tok), c, static_cast<int>(gridDim.x), k_sf, ec);
      } else {
        scales_ptr[tok * k_sf + c] = ec;
      }
    }
  }
  DSV41_PDL_RELEASE();
}

// Grid: (tokens, 3, 1), Block: (64, 1, 1).
// Fused 3-stage `DsparkWriteContext`: reads the 3 retained stage `wkv` outputs and `kv_norm`
// weights directly (zero new `Weights::concat` keys for live hot-update safety), precomputes
// RoPE `sincosf` before `DSV41_PDL_WAIT()`, reads dynamic `slots_ptr` via coherent `dsv41_ld_i32`
// after wait, and writes packed MXFP8 context keys at each slot's row of `plane_ptr`, `stage * stage_stride` into it.
extern "C" __global__ void __launch_bounds__(64) dsv41_dspark_write_context_all_sm100(
    const __nv_bfloat16* __restrict__ kv0_ptr,
    const __nv_bfloat16* __restrict__ kv1_ptr,
    const __nv_bfloat16* __restrict__ kv2_ptr,
    const __nv_bfloat16* __restrict__ kv_norm0_ptr,
    const __nv_bfloat16* __restrict__ kv_norm1_ptr,
    const __nv_bfloat16* __restrict__ kv_norm2_ptr,
    const int32_t* __restrict__ positions_ptr,
    const float* __restrict__ freq_ptr,
    const int32_t* __restrict__ slots_ptr,
    __nv_bfloat16* __restrict__ plane_ptr,
    int64_t width,
    int64_t page,
    int64_t page_stride,
    int64_t stage_stride,
    float eps) {
  const int64_t tok = blockIdx.x;
  const int64_t stage = blockIdx.y;
  const int tid = threadIdx.x;  // 0..63
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c8 = tid * 8;

  const __nv_bfloat16* kv_ptr =
      (stage == 0) ? kv0_ptr : ((stage == 1) ? kv1_ptr : kv2_ptr);
  const __nv_bfloat16* kv_norm_ptr =
      (stage == 0) ? kv_norm0_ptr : ((stage == 1) ? kv_norm1_ptr : kv_norm2_ptr);

  __shared__ float s_sq[2];
  __shared__ float s_cos[32];
  __shared__ float s_sin[32];

  // Preload ONLY immutable checkpoint weights (`kv_norm`, `freq_ptr`) before `DSV41_PDL_WAIT()`,
  // reading dynamic `slots_ptr` and mutable `positions_ptr` strictly coherently after `ACQBULK`.
  const uint4 rg_pre = dsv41_ld_nc_u4(kv_norm_ptr + c8);
  const float freq_pre = (tid < 32) ? __ldg(freq_ptr + tid) : 0.0f;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const int32_t slot = dsv41_ld_i32(slots_ptr + tok);
  if (slot >= 0) {
    const uint4 rx = dsv41_ld_u4(kv_ptr + tok * 512 + c8);
    if (tid < 32) {
      const float pos = static_cast<float>(dsv41_ld_i32(positions_ptr + tok));
      float s, c;
      dsv41_sincosf(pos * freq_pre, &s, &c);
      s_cos[tid] = c;
      s_sin[tid] = s;
    }
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&rx);
    float v[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(bx[j]);
      v[2 * j] = f.x;
      v[2 * j + 1] = f.y;
      sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, d);
    }
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    const float rms = rsqrtf((s_sq[0] + s_sq[1]) * (1.0f / 512.0f) + eps);

    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg_pre);
    float y[8];
    float amax = 1e-4f;
    if (tid >= 56) {
      const int pair_base = (tid - 56) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(bg[j]);
        const float x0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
        const float x1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
        const float c = s_cos[pair_base + j];
        const float s = s_sin[pair_base + j];
        const float r0 = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
        const float r1 = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
        y[2 * j] = r0;
        y[2 * j + 1] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(bg[j]);
        const float y0 = __bfloat162float(__float2bfloat16(v[2 * j] * rms * fg.x));
        const float y1 = __bfloat162float(__float2bfloat16(v[2 * j + 1] * rms * fg.y));
        y[2 * j] = y0;
        y[2 * j + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      }
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    const uint8_t ec = dsv41_e8m0_pow2_ceil(amax * (1.0f / 448.0f));
    const float inv = __uint_as_float(static_cast<uint32_t>(254u - ec) << 23);
    uint16_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      pk[j] = dsv41_pack_e4m3x2(y[2 * j] * inv, y[2 * j + 1] * inv);
    }
    // The slot's row (`page · page + offset`) of the draft plane, as in
    // `dsv41_dspark_write_context_sm100`.
    const int64_t row = (static_cast<int64_t>(slot) / page) * page_stride +
                        (static_cast<int64_t>(slot) % page) * width;
    uint8_t* dst = reinterpret_cast<uint8_t*>(plane_ptr + row + stage * stage_stride);
    *reinterpret_cast<uint2*>(dst + c8) = *reinterpret_cast<const uint2*>(pk);
    if ((tid & 3) == 0) {
      dst[512 + (tid >> 2)] = ec;
    }
  }
  DSV41_PDL_RELEASE();
}

// Grid: (rows, 1, 1), Block: (64, 1, 1).
// PDL CUDA replacement for Triton `dspark_prepare_entries` (rev 271): computes `next_ids`,
// `last_idx`, and resolves `draft_slots` directly from `draft_tables`, `positions`, `max_pages`,
// and `page_size` (storing `NO_SLOT = 0xFFFFFFFFu` on rejected/pad/unmapped tokens).
extern "C" __global__ void __launch_bounds__(64) dsv41_dspark_prepare_entries_sm100(
    const uint32_t* __restrict__ ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    const uint32_t* __restrict__ offsets_ptr,
    const uint32_t* __restrict__ tables_ptr,
    const uint32_t* __restrict__ chosen_ptr,
    const uint32_t* __restrict__ commit_ptr,
    uint32_t* __restrict__ next_ids_ptr,
    uint32_t* __restrict__ last_idx_ptr,
    uint32_t* __restrict__ draft_slots_ptr,
    int64_t rows,
    int64_t tokens,
    int64_t vocab_cap,
    int64_t max_pages,
    int64_t page_size,
    int64_t is_verify) {
  constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..63
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ int32_t s_last[2];

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (row < rows) {
    const int64_t start = static_cast<int64_t>(dsv41_ld_u32(offsets_ptr + row));
    const int64_t end = static_cast<int64_t>(dsv41_ld_u32(offsets_ptr + row + 1));
    const int64_t count = end - start;
    const uint32_t cap_u32 = static_cast<uint32_t>(vocab_cap);
    const int32_t page_i32 = static_cast<int32_t>(page_size);
    const int32_t max_pg_i32 = static_cast<int32_t>(max_pages);
    const uint32_t* table_base = tables_ptr + row * max_pages;

    if (is_verify != 0) {
      int32_t local_last = 0;
      for (int64_t j = tid; j < count; j += 64) {
        const int64_t pos = start + j;
        const uint32_t c = dsv41_ld_u32(commit_ptr + pos);
        const uint32_t comm = min(dsv41_ld_u32(chosen_ptr + pos), cap_u32);
        next_ids_ptr[pos] = comm;
        const bool stands = (c != 0u);
        uint32_t slot_val = kNoSlot;
        if (stands) {
          const int32_t kv_pos = dsv41_ld_i32(positions_ptr + pos);
          if (kv_pos >= 0) {
            const int32_t pg = kv_pos / page_i32;
            const int32_t page_off = kv_pos - pg * page_i32;
            if (pg >= 0 && pg < max_pg_i32) {
              const uint32_t unit = dsv41_ld_u32(table_base + pg);
              if (unit != 0u) {
                slot_val = static_cast<uint32_t>(
                    static_cast<int64_t>(unit) * page_size + static_cast<int64_t>(page_off));
              }
            }
          }
          if (static_cast<int32_t>(j) > local_last) {
            local_last = static_cast<int32_t>(j);
          }
        }
        draft_slots_ptr[pos] = slot_val;
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        local_last = max(local_last, __shfl_xor_sync(0xFFFFFFFFu, local_last, d));
      }
      if (lane == 0) s_last[warp] = local_last;
      __syncthreads();
      if (tid == 0) {
        const int64_t best = static_cast<int64_t>(max(s_last[0], s_last[1]));
        last_idx_ptr[row] = (count > 0) ? static_cast<uint32_t>(start + best) : 0u;
      }
    } else {
      const uint32_t row_chosen = dsv41_ld_u32(chosen_ptr + row);
      for (int64_t j = tid; j < count; j += 64) {
        const int64_t pos = start + j;
        const bool is_last = (j + 1 == count);
        const uint32_t nxt_raw = is_last ? row_chosen : dsv41_ld_u32(ids_ptr + pos + 1);
        next_ids_ptr[pos] = min(nxt_raw, cap_u32);
        uint32_t slot_val = kNoSlot;
        const int32_t kv_pos = dsv41_ld_i32(positions_ptr + pos);
        if (kv_pos >= 0) {
          const int32_t pg = kv_pos / page_i32;
          const int32_t page_off = kv_pos - pg * page_i32;
          if (pg >= 0 && pg < max_pg_i32) {
            const uint32_t unit = dsv41_ld_u32(table_base + pg);
            if (unit != 0u) {
              slot_val = static_cast<uint32_t>(
                  static_cast<int64_t>(unit) * page_size + static_cast<int64_t>(page_off));
            }
          }
        }
        draft_slots_ptr[pos] = slot_val;
      }
      if (tid == 0) {
        last_idx_ptr[row] = (count > 0) ? static_cast<uint32_t>(end - 1) : 0u;
      }
    }

    if (row == rows - 1) {
      for (int64_t idx = end + tid; idx < tokens; idx += 64) {
        next_ids_ptr[idx] = 0u;
        draft_slots_ptr[idx] = kNoSlot;
      }
    }
  }
  DSV41_PDL_RELEASE();
}

// Grid: (ceil(rows / 32), 1, 1), Block: (32, 1, 1).
// Single-launch PDL CUDA replacement for the 3-iteration Triton `dspark_pack_proposal` loop.
extern "C" __global__ void __launch_bounds__(32) dsv41_dspark_pack_proposal3_sm100(
    const uint32_t* __restrict__ d0_ptr,
    const uint32_t* __restrict__ d1_ptr,
    const uint32_t* __restrict__ d2_ptr,
    uint32_t* __restrict__ tokens_out_ptr,
    int32_t* __restrict__ parents_out_ptr,
    int64_t rows,
    int64_t vocab_cap) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  if (row < rows) {
    const uint32_t cap = static_cast<uint32_t>(vocab_cap);
    uint32_t* tok_row = tokens_out_ptr + row * 3;
    int32_t* par_row = parents_out_ptr + row * 3;
    tok_row[0] = min(dsv41_ld_u32(d0_ptr + row), cap);
    tok_row[1] = min(dsv41_ld_u32(d1_ptr + row), cap);
    tok_row[2] = min(dsv41_ld_u32(d2_ptr + row), cap);
    par_row[0] = -1;
    par_row[1] = 0;
    par_row[2] = 1;
  }
  DSV41_PDL_RELEASE();
}

// Grid: (n_parts, 1, 1), Block: (256, 1, 1).
// Fused Markov embed lookup + BF16->FP32 GEMV (`K = 256`) + `local_base` add + local argmax
// for `rows <= 4`: unpacks each lane's `8` embedding channels into FP32 registers once and
// streams `markov_weight` ONCE across all `rows` (16.5 MB total), eliminating `IndexSelect`,
// cuBLASLt `Gemm`, and `[rows, 32320]` FP32 `local_mk` HBM round-trips.
extern "C" __global__ void __launch_bounds__(256) dsv41_dspark_markov_argmax_gemv_sm100(
    const __nv_bfloat16* __restrict__ markov_embed_ptr,
    const uint32_t* __restrict__ prev_ids_ptr,
    const __nv_bfloat16* __restrict__ markov_weight_ptr,
    const float* __restrict__ local_base_ptr,
    int32_t* __restrict__ out_partial_ptr,
    int64_t rows,
    int64_t shard_stride,
    int64_t valid_cols,
    int64_t rank_base,
    int64_t step,
    int64_t drafts,
    int64_t vocab,
    int64_t parts) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31
  const int64_t part = blockIdx.x;
  const int64_t c_start = (part * valid_cols) / parts;
  const int64_t c_end = ((part + 1) * valid_cols) / parts;

  __shared__ __nv_bfloat16 s_emb[4][256];
  __shared__ float s_wv[8][4];
  __shared__ uint32_t s_wi[8][4];

  // Warm the first 2 static `markov_weight` rows per warp into L2 before `DSV41_PDL_WAIT()`.
  if (c_start + warp < c_end) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(markov_weight_ptr + (c_start + warp) * 256 + lane * 8));
  }
  if (c_start + warp + 8 < c_end) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(markov_weight_ptr + (c_start + warp + 8) * 256 + lane * 8));
  }

  // Dependency wait: read only weights/constants above; touch step-written buffers only below.
  DSV41_PDL_WAIT();

  const int rows_i32 = static_cast<int>(rows);
  const uint32_t vocab_u32 = static_cast<uint32_t>(vocab);
  if (warp < rows_i32) {
    uint32_t tok_id = dsv41_ld_u32(prev_ids_ptr + warp);
    if (tok_id >= vocab_u32) tok_id = vocab_u32 - 1u;
    const uint4 ev = __ldg(reinterpret_cast<const uint4*>(
        markov_embed_ptr + static_cast<int64_t>(tok_id) * 256 + lane * 8));
    *reinterpret_cast<uint4*>(&s_emb[warp][lane * 8]) = ev;
  }
  __syncthreads();

  // Pre-unpack this lane's 8 embedding channels for all `rows <= 4` into FP32 registers once.
  float ef[4][8];
  float best_v[4];
  uint32_t best_i[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    best_v[r] = -INFINITY;
    best_i[r] = 0xFFFFFFFFu;
    if (r < rows_i32) {
      const uint4 e4 = *reinterpret_cast<const uint4*>(&s_emb[r][lane * 8]);
      const __nv_bfloat162* be = reinterpret_cast<const __nv_bfloat162*>(&e4);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fe = __bfloat1622float2(be[j]);
        ef[r][2 * j + 0] = fe.x;
        ef[r][2 * j + 1] = fe.y;
      }
    }
  }

  for (int64_t c = c_start + warp; c < c_end; c += 8) {
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(markov_weight_ptr + c * 256 + lane * 8));
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fw = __bfloat1622float2(bw[j]);
      wf[2 * j + 0] = fw.x;
      wf[2 * j + 1] = fw.y;
    }
    const uint32_t gidx = static_cast<uint32_t>(rank_base + c);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rows_i32) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          dot = fmaf(wf[j], ef[r][j], dot);
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
        }
        if (lane == 0) {
          const float base =
              dsv41_ld_f32(local_base_ptr + (static_cast<int64_t>(r) * drafts + step) * shard_stride + c);
          const float score = dot + base;
          if (better_pair(score, gidx, best_v[r], best_i[r])) {
            best_v[r] = score;
            best_i[r] = gidx;
          }
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (r < rows_i32) {
        s_wv[warp][r] = best_v[r];
        s_wi[warp][r] = best_i[r];
      }
    }
  }
  __syncthreads();

  if (tid < rows_i32) {
    float bv = s_wv[0][tid];
    uint32_t bi = s_wi[0][tid];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (better_pair(s_wv[w][tid], s_wi[w][tid], bv, bi)) {
        bv = s_wv[w][tid];
        bi = s_wi[w][tid];
      }
    }
    const int64_t out_off = (static_cast<int64_t>(tid) * parts + part) * 2;
    out_partial_ptr[out_off + 0] = __float_as_int(bv);
    out_partial_ptr[out_off + 1] = static_cast<int32_t>(bi);
  }
  DSV41_PDL_RELEASE();
}
