// SPDX-License-Identifier: Apache-2.0
//
// PDL-enabled CUDA kernels for hash-based n-gram embeddings and PLE layers
// (`layers::nn::ngram`):
//
// - `hlse_ngram_context`: builds each token's `[tokens, width + 1]` U32 n-gram context
//   from the step's token ids, per-entry preceding history, and step columns.
// - `hlse_ngram_embed_{bf16,f32}`: hashes each token's n-gram context (stopping at EOS),
//   gathers this rank's owned E4M3 table rows, decodes via the exact E4M3 LUT, scales, and
//   zeros unowned rows for sharded all-reduce.
// - `hlse_ple_gate_pre_conv_{bf16,f32}`: fuses per-stream zero-centred RMSNorm of keys
//   and streams, signed-sqrt agreement gating against value, and pre-convolution RMSNorm.
// - `hlse_ple_post_conv_add_{bf16,f32}`: fuses SiLU of the convolved output, addition
//   with the gated value, and optional residual addition into the streams.
//
// Step-produced inputs carry no `__restrict__` and are read only after `griddepcontrol.wait`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include "hlse_pdl.h"

namespace {

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f32(float x) { return x; }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
  return x;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  v = warp_sum(v);
  // Ensure every warp has finished reading `smem` from any preceding reduction before overwriting.
  __syncthreads();
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  const float partial = (lane < 8) ? smem[lane] : 0.0f;
  return warp_sum(partial);
}

template <typename T>
__device__ __forceinline__ void ngram_embed_impl(
    const uint32_t* context,
    const int64_t* multipliers,
    const int64_t* vocab_sizes,
    const int64_t* offsets,
    const uint8_t* table,
    const T* lut,
    const T* weight_scale,
    T* __restrict__ out,
    int32_t tokens,
    int32_t order,
    int32_t heads_per_ngram,
    int32_t heads,
    int32_t head_dim,
    int64_t first,
    int64_t rows,
    int64_t eos,
    int32_t sharded) {
  // The n-gram tables and their scale, model parameters no kernel of a step writes:
  // read before the wait.
  HLSE_PDL_CONSTANT(multipliers);
  HLSE_PDL_CONSTANT(vocab_sizes);
  HLSE_PDL_CONSTANT(offsets);
  HLSE_PDL_CONSTANT(table);
  HLSE_PDL_CONSTANT(lut);
  HLSE_PDL_CONSTANT(weight_scale);
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  // Preload immutable parameters before `griddepcontrol.wait`.
  int64_t vocab = 1;
  int64_t offset = 0;
  float scale = 1.0f;
  if (t < tokens && h < heads) {
    vocab = vocab_sizes[h];
    offset = offsets[h];
    scale = to_f32(weight_scale[0]);
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (t < tokens && h < heads) {
    const int32_t shift_target = (h / heads_per_ngram) + 1;
    const uint32_t* ctx_row = context + static_cast<int64_t>(t) * order;

    uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(ctx_row[order - 1]))
                   * static_cast<uint64_t>(multipliers[0]);
    bool ended = false;
    for (int32_t shift = 1; shift <= shift_target; ++shift) {
      int64_t cand = static_cast<int64_t>(ctx_row[order - 1 - shift]);
      if (ended) {
        cand = eos;
      }
      ended = (cand == eos);
      mixed ^= static_cast<uint64_t>(cand) * static_cast<uint64_t>(multipliers[shift]);
    }

    // Floored non-negative remainder matching `torch.remainder`.
    int64_t rem = static_cast<int64_t>(mixed) % vocab;
    if (rem < 0) {
      rem += vocab;
    }
    const int64_t local = (rem + offset) - first;
    const bool owned = (sharded == 0) || (local >= 0 && local < rows);
    int64_t clamped = local;
    if (clamped < 0) {
      clamped = 0;
    }
    if (clamped >= rows) {
      clamped = rows - 1;
    }

    const uint8_t* src_row = table + clamped * head_dim;
    T* dst_row = out + (static_cast<int64_t>(t) * heads + h) * head_dim;
    for (int32_t d = tid; d < head_dim; d += 128) {
      if (owned) {
        const uint8_t byte = src_row[d];
        dst_row[d] = from_f32<T>(to_f32(lut[byte]) * scale);
      } else {
        dst_row[d] = from_f32<T>(0.0f);
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void ple_gate_pre_conv_impl(
    const T* projected,
    const T* streams,
    const T* norm_key,
    const T* norm_query,
    const T* norm_conv,
    T* __restrict__ gated_out,
    T* __restrict__ normed_out,
    int32_t tokens,
    int32_t count,
    int32_t hidden,
    float eps) {
  // The RMSNorm gains, model parameters no kernel of a step writes.
  HLSE_PDL_CONSTANT(norm_key);
  HLSE_PDL_CONSTANT(norm_query);
  HLSE_PDL_CONSTANT(norm_conv);
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t total_blocks = tokens * count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  // Before `griddepcontrol.wait` this grid reads and writes nothing of step tensors.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  __shared__ float smem[8];

  if (b < total_blocks) {
    const int32_t t = b / count;
    const int32_t c = b % count;
    const int64_t proj_base = static_cast<int64_t>(t) * (count + 1) * hidden;
    const T* key_row = projected + proj_base + static_cast<int64_t>(c) * hidden;
    const T* val_row = projected + proj_base + static_cast<int64_t>(count) * hidden;
    const T* qry_row = streams + static_cast<int64_t>(b) * hidden;
    const T* nk_row = norm_key + static_cast<int64_t>(c) * hidden;
    const T* nq_row = norm_query + static_cast<int64_t>(c) * hidden;
    const T* nc_row = norm_conv + static_cast<int64_t>(c) * hidden;
    T* g_row = gated_out + static_cast<int64_t>(b) * hidden;
    T* n_row = normed_out + static_cast<int64_t>(b) * hidden;

    const float hidden_f = static_cast<float>(hidden);

    // 1. Key and query RMS denominators (non-FMA division matches `rms_norm.py`).
    float sum_k2 = 0.0f;
    float sum_q2 = 0.0f;
    for (int32_t d = tid; d < hidden; d += 256) {
      const float k = to_f32(key_row[d]);
      const float q = to_f32(qry_row[d]);
      sum_k2 = __fadd_rn(sum_k2, __fmul_rn(k, k));
      sum_q2 = __fadd_rn(sum_q2, __fmul_rn(q, q));
    }
    const float inv_k = rsqrtf(__fadd_rn(__fdiv_rn(block_sum_256(sum_k2, smem), hidden_f), eps));
    const float inv_q = rsqrtf(__fadd_rn(__fdiv_rn(block_sum_256(sum_q2, smem), hidden_f), eps));

    // 2. Normalized key * query agreement, matching per-step `rounded(...)` casts.
    float sum_prod = 0.0f;
    for (int32_t d = tid; d < hidden; d += 256) {
      const float kn = to_f32(from_f32<T>(
          __fmul_rn(__fmul_rn(to_f32(key_row[d]), inv_k), __fadd_rn(1.0f, to_f32(nk_row[d])))));
      const float qn = to_f32(from_f32<T>(
          __fmul_rn(__fmul_rn(to_f32(qry_row[d]), inv_q), __fadd_rn(1.0f, to_f32(nq_row[d])))));
      const float prod = to_f32(from_f32<T>(__fmul_rn(kn, qn)));
      sum_prod = __fadd_rn(sum_prod, prod);
    }
    const float total_prod = block_sum_256(sum_prod, smem);
    const float agreement = to_f32(from_f32<T>(total_prod));
    const float scaled = to_f32(from_f32<T>(__fdiv_rn(agreement, sqrtf(hidden_f))));
    const float mag = to_f32(from_f32<T>(sqrtf(fmaxf(fabsf(scaled), 1.0e-6f))));
    const float sgn = (scaled > 0.0f) ? 1.0f : ((scaled < 0.0f) ? -1.0f : 0.0f);
    const float gate = to_f32(
        from_f32<T>(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fmul_rn(sgn, mag))))));

    // 3. Gated value and its RMS denominator.
    float sum_g2 = 0.0f;
    for (int32_t d = tid; d < hidden; d += 256) {
      const T gv = from_f32<T>(__fmul_rn(gate, to_f32(val_row[d])));
      g_row[d] = gv;
      const float gf = to_f32(gv);
      sum_g2 = __fadd_rn(sum_g2, __fmul_rn(gf, gf));
    }
    const float inv_g = rsqrtf(__fadd_rn(__fdiv_rn(block_sum_256(sum_g2, smem), hidden_f), eps));

    // 4. Pre-convolution zero-centred RMSNorm.
    for (int32_t d = tid; d < hidden; d += 256) {
      const float gf = to_f32(g_row[d]);
      n_row[d] = from_f32<T>(
          __fmul_rn(__fmul_rn(gf, inv_g), __fadd_rn(1.0f, to_f32(nc_row[d]))));
    }
  }
}

template <typename T>
__device__ __forceinline__ void ple_post_conv_add_impl(
    const T* gated,
    const T* convolved,
    const T* streams,
    T* __restrict__ out,
    int64_t elements,
    int32_t add_streams) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (i < elements) {
    const float c = to_f32(convolved[i]);
    const float act = to_f32(from_f32<T>(c / (1.0f + expf(-c))));
    const float delta = to_f32(from_f32<T>(to_f32(gated[i]) + act));
    out[i] = (add_streams != 0) ? from_f32<T>(to_f32(streams[i]) + delta) : from_f32<T>(delta);
  }
}

}  // namespace

// Grid: `(ceil(tokens / 128), 1, 1)`, Block: `(128, 1, 1)` (4 warps).
extern "C" __global__ void __launch_bounds__(128) hlse_ngram_context(
    const uint32_t* ids,
    const uint32_t* before,
    const uint32_t* entry,
    const int32_t* index,
    uint32_t* __restrict__ out,
    int32_t tokens,
    int32_t width) {
  const int32_t t = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // Release the dependents as soon as this grid's own wait returns: they become resident and
  // load their weights while it runs; their wait still orders every read of what it writes.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif

  if (t < tokens) {
    const int32_t idx = index[t];
    const int64_t ent_base = static_cast<int64_t>(entry[t]) * width;
    const int32_t order = width + 1;
    uint32_t* dst = out + static_cast<int64_t>(t) * order;
    for (int32_t col = 0; col < width; ++col) {
      const int32_t back = width - col;
      if (idx >= back) {
        const int32_t src = (t >= back) ? (t - back) : 0;
        dst[col] = ids[src];
      } else {
        dst[col] = before[ent_base + idx + col];
      }
    }
    dst[width] = ids[t];
  }
}

// Grid: `(tokens, heads, 1)`, Block: `(128, 1, 1)` (4 warps).
extern "C" __global__ void __launch_bounds__(128) hlse_ngram_embed_bf16(
    const uint32_t* context,
    const int64_t* multipliers,
    const int64_t* vocab_sizes,
    const int64_t* offsets,
    const uint8_t* table,
    const __nv_bfloat16* lut,
    const __nv_bfloat16* weight_scale,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t order,
    int32_t heads_per_ngram,
    int32_t heads,
    int32_t head_dim,
    int64_t first,
    int64_t rows,
    int64_t eos,
    int32_t sharded) {
  ngram_embed_impl<__nv_bfloat16>(
      context, multipliers, vocab_sizes, offsets, table, lut, weight_scale, out,
      tokens, order, heads_per_ngram, heads, head_dim, first, rows, eos, sharded);
}

// Grid: `(tokens, heads, 1)`, Block: `(128, 1, 1)` (4 warps).
extern "C" __global__ void __launch_bounds__(128) hlse_ngram_embed_f32(
    const uint32_t* context,
    const int64_t* multipliers,
    const int64_t* vocab_sizes,
    const int64_t* offsets,
    const uint8_t* table,
    const float* lut,
    const float* weight_scale,
    float* __restrict__ out,
    int32_t tokens,
    int32_t order,
    int32_t heads_per_ngram,
    int32_t heads,
    int32_t head_dim,
    int64_t first,
    int64_t rows,
    int64_t eos,
    int32_t sharded) {
  ngram_embed_impl<float>(
      context, multipliers, vocab_sizes, offsets, table, lut, weight_scale, out,
      tokens, order, heads_per_ngram, heads, head_dim, first, rows, eos, sharded);
}

// Grid: `(tokens * count, 1, 1)`, Block: `(256, 1, 1)` (8 warps).
extern "C" __global__ void __launch_bounds__(256) hlse_ple_gate_pre_conv_bf16(
    const __nv_bfloat16* projected,
    const __nv_bfloat16* streams,
    const __nv_bfloat16* norm_key,
    const __nv_bfloat16* norm_query,
    const __nv_bfloat16* norm_conv,
    __nv_bfloat16* __restrict__ gated_out,
    __nv_bfloat16* __restrict__ normed_out,
    int32_t tokens,
    int32_t count,
    int32_t hidden,
    float eps) {
  ple_gate_pre_conv_impl<__nv_bfloat16>(
      projected, streams, norm_key, norm_query, norm_conv, gated_out, normed_out,
      tokens, count, hidden, eps);
}

// Grid: `(tokens * count, 1, 1)`, Block: `(256, 1, 1)` (8 warps).
extern "C" __global__ void __launch_bounds__(256) hlse_ple_gate_pre_conv_f32(
    const float* projected,
    const float* streams,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ normed_out,
    int32_t tokens,
    int32_t count,
    int32_t hidden,
    float eps) {
  ple_gate_pre_conv_impl<float>(
      projected, streams, norm_key, norm_query, norm_conv, gated_out, normed_out,
      tokens, count, hidden, eps);
}

// Grid: `(ceil(elements / 256), 1, 1)`, Block: `(256, 1, 1)` (8 warps).
extern "C" __global__ void __launch_bounds__(256) hlse_ple_post_conv_add_bf16(
    const __nv_bfloat16* gated,
    const __nv_bfloat16* convolved,
    const __nv_bfloat16* streams,
    __nv_bfloat16* __restrict__ out,
    int64_t elements,
    int32_t add_streams) {
  ple_post_conv_add_impl<__nv_bfloat16>(gated, convolved, streams, out, elements, add_streams);
}

// Grid: `(ceil(elements / 256), 1, 1)`, Block: `(256, 1, 1)` (8 warps).
extern "C" __global__ void __launch_bounds__(256) hlse_ple_post_conv_add_f32(
    const float* gated,
    const float* convolved,
    const float* streams,
    float* __restrict__ out,
    int64_t elements,
    int32_t add_streams) {
  ple_post_conv_add_impl<float>(gated, convolved, streams, out, elements, add_streams);
}
